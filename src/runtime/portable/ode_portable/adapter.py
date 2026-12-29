"""Single-process OpenDDE 2.x adapter. No global Torch or stock source edits."""

import ast
import inspect
import textwrap
import math
import re
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from types import FunctionType, MethodType

import torch
from torch.nn import functional as F


def head_table():
    path = (
        Path(__file__).resolve().parents[2]
        / "a800/native/core/model/shared/recycle.hpp"
    )
    data = path.read_bytes()
    masks = [int(m, 16) for m in re.findall(rb"0x[0-9a-f]+", data)]
    if len(masks) != 96 or sum(v.bit_count() for v in masks) != 1204:
        raise RuntimeError("invalid mask inventory")
    return [tuple(i for i in range(16) if v >> i & 1) for v in masks]


class Recycles:
    def __init__(self, early, compression=False):
        self.compression = compression
        self.last_strict = 0
        self.limit = 10
        self.early = early
        self.previous = None
        self.stable = False
        self.samples = []
        self.step = 0

    @property
    def compression_window(self):
        """One-based cycles 3 through 7, excluding the scheduled final pass."""
        return 3 <= self.step <= 7 and self.step < self.limit

    @staticmethod
    def converged(single, pair):
        return max(single, pair) <= 0.02 or (single <= 0.001 and pair <= 0.04)

    def iterations(self, count):
        if count != 10 or self.step:
            raise ValueError("expected one ten-cycle inference")
        while self.step < self.limit:
            self.step += 1
            yield self.step - 1
            if len(self.samples) != self.step:
                raise RuntimeError("missing stack return")

    def observe(self, s, z):
        if self.step != len(self.samples) + 1:
            raise RuntimeError("unexpected stack call")
        drift = None
        if self.early and self.step >= 2:
            stride = (z.shape[0] + 63) // 64
            now = tuple(
                F.layer_norm(x.float(), (x.size(-1),), eps=1e-5)
                for x in (s, z[::stride, ::stride])
            )
            if self.previous is not None:
                drift = torch.stack(
                    [(x - y).square().mean() for x, y in zip(now, self.previous)]
                ).tolist()
                if not all(map(math.isfinite, drift)):
                    raise RuntimeError("nonfinite recycle drift")
                terminal = self.step == self.limit
                strict = 0.015 if terminal and self.step < 10 and not self.compression else 0.02
                if max(drift) <= strict:
                    self.last_strict = self.step
                stable = (
                    self.last_strict == self.step
                    or (self.compression and self.converged(*drift)
                        and (not terminal or self.last_strict >= self.step - 2))
                )
                if terminal and not stable:
                    # A tentative final pass used every head. If it failed,
                    # require a fresh two-pass streak before trying again.
                    self.limit = 10
                elif stable and self.stable:
                    self.limit = min(self.limit, self.step + 1)
                self.stable = stable
            self.previous = now
        self.samples.append(drift)


@contextmanager
def replace(obj, key, method):
    """Scoped instance overrides. Preserve pre-existing instance attributes."""
    existed = key in vars(obj)
    old = vars(obj).get(key)
    setattr(obj, key, method)
    try:
        yield
    finally:
        if existed:
            setattr(obj, key, old)
        else:
            delattr(obj, key)


class Adapter:
    """One immutable model instance, one seed at a time, on its current stream."""

    def __init__(self, model, ops, compression, early, cuda_core=None):
        self.cuda_core = cuda_core
        self.model = model
        self.ops = ops
        self.compression = compression
        self.early = early
        self.cache = {}
        self.indices = {}
        self.records = []
        self.heads = head_table()
        self.schedule = None

    def weights(self, *parts, interleave=False, quantized=True):
        # Only hold packed weights across cycles. Never cache activations.
        if torch.is_grad_enabled() or any(
            p.training or p.bias is not None for p in parts
        ):
            raise RuntimeError("expected inference with bias-free projections")
        stamp = tuple(
            (id(p.weight), p.weight._version, p.weight.data_ptr()) for p in parts
        )
        slot = (parts, interleave, quantized)
        if slot not in self.cache:
            w = (
                parts[0].weight
                if len(parts) == 1
                else torch.cat([p.weight for p in parts])
            )
            if interleave:
                w = self.kvqg(w)
            self.cache[slot] = (
                stamp,
                (self.ops.pack(w) if quantized else (w.bfloat16(), None)),
            )
        previous, packed = self.cache[slot]
        if previous != stamp:
            raise RuntimeError("model changed after packing")
        return packed

    @staticmethod
    def kvqg(weight):
        # Stack rows per head as key, value, query, gate before quantizing.
        q, k, v, g = weight.reshape(4, 16, 32, -1).unbind()
        return torch.stack((k, v, q, g), dim=1).reshape_as(weight)

    def multiply(self, key, module, z, mask=None, triangle_multiplicative="torch"):
        if mask is not None or triangle_multiplicative != "torch" or z.ndim != 3:
            raise RuntimeError("expected unmasked pair multiplication")
        y = module.layer_norm_in(z)
        packed = self.weights(
            module.linear_a_g,
            module.linear_b_g,
            module.linear_a_p,
            module.linear_b_p,
            quantized=key is not None,
        )
        ab = self.ops.gated(y, packed, triangle_mode=True)
        mid = self.ops.contract(ab, z.size(0), module._outgoing, module.layer_norm_out)
        del ab
        if key is None:
            self.aux_tm += 1
        else:
            self.used.add(key)
            self.projections += 1
        out = module.linear_z(mid)
        del mid
        return out.mul_(module.linear_g(y).sigmoid_())

    def transition(self, key, module, x):
        packed = self.weights(
            module.linear_no_bias_a, module.linear_no_bias_b, quantized=key is not None
        )
        flat = x.flatten(0, -2)
        # Bound expansion independently of sequence length and factor.
        limit = max(1, (1 << 30) // (2 * module.linear_no_bias_a.weight.shape[0]))
        out = flat.new_empty(flat.shape, dtype=torch.bfloat16)
        for start in range(0, flat.size(0), limit):
            y = module.layernorm1(flat[start : start + limit])
            hidden = self.ops.gated(y, packed, triangle_mode=False)
            out[start : start + limit].copy_(module.linear_no_bias(hidden))
            del y, hidden
            if key is not None:
                self.projections += 1
        if key is None:
            self.aux_pt += 1
        else:
            self.used.add(key)
        return out.view_as(x)

    def aux_product(
        self, module, original, z, mask=None, triangle_multiplicative="torch"
    ):
        if (
            mask is not None
            or z.ndim != 3
            or z.dtype != torch.bfloat16
            or triangle_multiplicative != "torch"
            or z.shape[0] != z.shape[1]
        ):
            return original(
                z, mask=mask, triangle_multiplicative=triangle_multiplicative
            )
        return self.multiply(None, module, z)

    def aux_transition(self, module, original, x):
        if x.ndim != 3 or x.dtype != torch.bfloat16:
            return original(x)
        return self.transition(None, module, x)

    def confidence(self, original, s, z, *args, **kwargs):
        # Preserve FP32 coordinates and public heads. Only the Pairformer
        # within confidence uses BF16 as in the native inference runner.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.confidence_calls += 1
            return original(s.bfloat16(), z.bfloat16(), *args, **kwargs)

    def condition(self, original, relp_feature, z_trunk):
        if (
            torch.is_grad_enabled()
            or z_trunk.ndim != 3
            or relp_feature.shape[:2] != z_trunk.shape[:2]
            or z_trunk.numel() == 0
        ):
            return original(relp_feature, z_trunk)
        # Conditioning has no interactions across pairs. Bound scratch
        # before concatenation, both norms, and the two transitions.
        rows = max(1, 262144 // z_trunk.size(1))
        for start in range(0, z_trunk.size(0), rows):
            part = original(
                relp_feature[start : start + rows], z_trunk[start : start + rows]
            )
            if start == 0:
                result = part.new_empty((*z_trunk.shape[:2], part.shape[-1]))
            result[start : start + rows].copy_(part)
            self.condition_slabs += 1
            del part
        return result

    @staticmethod
    def phase(original, *args, **kwargs):
        # Return idle cached blocks at a lifetime boundary only.
        torch.cuda.empty_cache()
        return original(*args, **kwargs)

    def auxiliary(
        self,
        module,
        original,
        x,
        mask=None,
        chunk_size=None,
        triangle_attention="torch",
    ):
        # Preserve masked, batched or unfamiliar attention via its original method.
        if (
            mask is not None
            or not module.starting
            or triangle_attention != "torch"
            or x.ndim != 3
            or x.shape[0] != x.shape[1]
            or module.mha.c_hidden != 32
            or not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != torch.bfloat16
        ):
            return original(
                x,
                mask=mask,
                chunk_size=chunk_size,
                triangle_attention=triangle_attention,
            )
        return self.attention(None, module, x, mask, chunk_size, triangle_attention)

    def attention(
        self, key, module, x, mask=None, chunk_size=None, triangle_attention="torch"
    ):
        if mask is not None or not module.starting or triangle_attention != "torch":
            raise RuntimeError("expected stock unmasked, oriented pair input")
        if x.ndim != 3 or x.shape[0] != x.shape[1] or module.mha.c_hidden != 32:
            raise ValueError("unexpected pair geometry")
        n = x.shape[0]
        mha = module.mha
        if key is not None and mha.no_heads != 16:
            raise ValueError("expected checkpoint with sixteen heads")
        compressed = (
            key is not None
            and self.compression
            and self.schedule.compression_window
        )
        selected = self.heads[key] if compressed else tuple(range(mha.no_heads))
        if selected not in self.indices:
            self.indices[selected] = torch.tensor(
                selected, device=x.device, dtype=torch.int32
            )
        ids = self.indices[selected]
        y = module.layer_norm(x)
        bias = module.linear(y).permute(2, 0, 1).contiguous().permute(1, 2, 0)
        cuda = (
            self.cuda_core is not None
            and mha.no_heads == 16
            and len(selected) == 16
            and bias.dtype == torch.bfloat16
        )
        if cuda:
            tiles = self.cuda_core.bias(bias.permute(2, 0, 1))
        parts = (mha.linear_q, mha.linear_k, mha.linear_v, mha.linear_g)
        if key is not None:
            packed = self.weights(*parts, interleave=cuda)
        else:
            if any(p.bias is not None for p in parts):
                raise ValueError("expected bias-free auxiliary projection")
            combined = torch.cat([p.weight.bfloat16() for p in parts])
            if cuda:
                combined = self.kvqg(combined)
            self.auxiliary_calls += 1
        # Bound packed QKVG workspace independently of odd lengths and tails.
        rows = min(
            chunk_size or n, max(1, (1024 << 20) // (n * 4 * mha.no_heads * 32 * 2))
        )
        out = bias.new_empty(x.shape)
        for start in range(0, n, rows):
            slab = y[start : start + rows]
            if key is not None:
                qkvg = self.ops.linear(slab, packed)
                self.projections += 1
            else:
                qkvg = F.linear(slab, combined)
            core = (
                self.cuda_core.run(qkvg, tiles)
                if cuda
                else self.ops.attend(qkvg, bias, ids)
            )
            out[start : start + rows].copy_(mha.linear_o(core))
            del core, qkvg
        if key is not None:
            self.used.add(("ta", key))
            self.executed += len(selected)
        return out

    def stack_call(self, original, *args, **kwargs):
        self.used = set()
        self.executed = 0
        s, z = original(*args, **kwargs)
        partial_cycle = self.compression and self.schedule.compression_window
        if self.used != self.expected or self.executed != (
            1204 if partial_cycle else 1536
        ):
            raise RuntimeError("incomplete projection or attention coverage")
        self.schedule.observe(s, z)
        self.coverage.append(self.executed)
        return s, z

    @contextmanager
    def seed(self, seed):
        model = self.model
        stack = model.pairformer_stack
        if self.schedule is not None or model.training or len(stack.blocks) != 48:
            raise RuntimeError("expected an idle OpenDDE v2 inference instance")
        fn = model.get_pairformer_output.__func__
        # Only the recycle loop may use the instance-local range replacement.
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "range"]
        if len(uses) != 1 or not any(
            isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
            and n.iter.func is uses[0] and len(n.iter.args) == 1 and not n.iter.keywords
            and isinstance(n.iter.args[0], ast.Name) and n.iter.args[0].id == "N_cycle"
            for n in ast.walk(tree)
        ):
            raise RuntimeError("Expected a single range(N_cycle) recycle loop")
        current = Recycles(self.early, self.compression)
        # Keep its bytecode and all other globals; bind an instance-private iterator.
        bound = FunctionType(
            fn.__code__,
            dict(fn.__globals__, range=current.iterations),
            fn.__name__,
            fn.__defaults__,
            fn.__closure__,
        )
        bound.__kwdefaults__ = fn.__kwdefaults__
        self.expected = set()
        self.coverage = []
        self.projections = 0
        self.auxiliary_calls = 0
        self.aux_tm = self.aux_pt = self.confidence_calls = self.condition_slabs = 0
        before = self.cuda_core.calls if self.cuda_core else 0
        with ExitStack() as scope:
            self.schedule = current
            scope.callback(setattr, self, "schedule", None)
            scope.enter_context(
                replace(model, "get_pairformer_output", MethodType(bound, model))
            )
            scope.enter_context(
                replace(stack, "forward", partial(self.stack_call, stack.forward))
            )
            if self.cuda_core:
                from . import templates

                templates.install(model)
                scope.callback(templates.uninstall, model)
                confidence = model.confidence_head.pairformer_stack
                scope.enter_context(
                    replace(
                        confidence,
                        "forward",
                        partial(self.confidence, confidence.forward),
                    )
                )
                cond = model.diffusion_module.diffusion_conditioning
                scope.enter_context(
                    replace(
                        cond,
                        "prepare_cache",
                        partial(self.condition, cond.prepare_cache),
                    )
                )
                for name in (
                    "expand_to_structural_tokens",
                    "prepare_diffusion_cache",
                    "run_confidence_head_stage",
                ):
                    scope.enter_context(
                        replace(model, name, partial(self.phase, getattr(model, name)))
                    )
            members = set(stack.modules())
            for module in model.modules():
                if (
                    self.cuda_core
                    and module not in members
                    and type(module) is type(stack.blocks[0])
                    and module.tri_mul_out.c_z == 512
                    and module.tri_mul_out.c_hidden == 512
                ):
                    for tm in (module.tri_mul_out, module.tri_mul_in):
                        scope.enter_context(
                            replace(
                                tm, "forward", partial(self.aux_product, tm, tm.forward)
                            )
                        )
                    pt = module.pair_transition
                    scope.enter_context(
                        replace(
                            pt, "forward", partial(self.aux_transition, pt, pt.forward)
                        )
                    )
                if module not in members and type(module) is type(
                    stack.blocks[0].tri_att_start
                ):
                    scope.enter_context(
                        replace(
                            module,
                            "forward",
                            partial(self.auxiliary, module, module.forward),
                        )
                    )
            for i, b in enumerate(stack.blocks):
                for direction, tm in enumerate((b.tri_mul_out, b.tri_mul_in)):
                    key = ("tm", i, direction)
                    self.expected.add(key)
                    scope.enter_context(
                        replace(tm, "forward", partial(self.multiply, key, tm))
                    )
                key = ("pt", i)
                self.expected.add(key)
                scope.enter_context(
                    replace(
                        b.pair_transition,
                        "forward",
                        partial(self.transition, key, b.pair_transition),
                    )
                )
                for d, ta in enumerate((b.tri_att_start, b.tri_att_end)):
                    key = 2 * i + d
                    self.expected.add(("ta", key))
                    scope.enter_context(
                        replace(ta, "forward", partial(self.attention, key, ta))
                    )
            yield
            if len(current.samples) != current.limit or self.coverage[-1] != 1536:
                raise RuntimeError("missing full final cycle; disable any trunk cache")
            self.records.append(
                {
                    "seed": seed,
                    "cycles": current.limit,
                    "drift": current.samples,
                    "heads": self.coverage,
                    "linear_calls": self.projections,
                    "packed_weights": sum(k[-1] for k in self.cache),
                    "auxiliary_weights": sum(not k[-1] for k in self.cache),
                    "aux_tm": self.aux_tm,
                    "aux_pt": self.aux_pt,
                    "confidence_calls": self.confidence_calls,
                    "templates": templates.stats(model) if self.cuda_core else {},
                    "conditioning_slabs": self.condition_slabs,
                    "auxiliary_bf16_calls": self.auxiliary_calls,
                    "cuda_attention_slabs": self.cuda_core.calls - before
                    if self.cuda_core
                    else 0,
                    "cuda_attention_image": self.cuda_core.sha
                    if self.cuda_core
                    else None,
                }
            )
