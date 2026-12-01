"""Instance-local OpenDDE diffusion fusions shared by training and inference.

Token-level ``DiffusionTransformer`` forwards are replaced (without editing OpenDDE) by a forward that

* projects the pair bias of ALL layers at once -- one bf16 GEMM ``[L*H, C] x [C, N*N]`` straight into the head-major
  ``[L, H, N, N]`` layout the attention kernels consume (OpenDDE's own "efficient fusion" runs one 1x1 convolution per
  layer per step and re-casts the whole normalised pair tensor to bf16 24 times per step);
* keeps that projection for the WHOLE sampling run: the pair conditioning does not depend on the noise level, so the
  biases of the 200 denoising steps are identical.  A hook on ``DiffusionConditioning.forward`` tracks the identity and
  version of the pair tensor it hands out; the cache is rebuilt whenever that changes (new job, new sample batch, in-place
  edit), never from a content hash, and never needs a device synchronisation;
* runs the attention core directly in the autocast dtype: OpenDDE's ``_attention`` casts q/k/v/bias to fp32 and autocast
  immediately casts them back to bf16 -- six full copies per call that carry no information.

Local (atom) transformers keep the original forward (they pass ``n_queries``/``n_keys``).  Under autograd the previous
(differentiable, uncached) formulation is kept so training is unchanged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from operator import attrgetter
from types import MethodType
from typing import Any

from opendde_kernel.ops.diffusion_pair_bias import diffusion_pair_bias_projection


@dataclass
class DiffusionFusionStatus:
    installed: int = 0
    calls: int = 0
    fallbacks: int = 0
    conditioning_hooks: int = 0        # DiffusionConditioning forwards tracked (enables the per-run bias cache)
    normalize_hooks: int = 0           # DiffusionModule.normalize wrapped (its output is reused across the steps too)
    merged_weights: int = 0            # token blocks whose projections run as merged pre-cast GEMMs
    local_calls: int = 0               # atom (local-window) transformer calls served by the Triton local-attention kernel
    graphs_captured: int = 0           # CUDA graphs captured (one per transformer x input shape x pair epoch)
    graph_replays: int = 0
    graph_failures: int = 0            # captures that failed (that transformer then runs eagerly)
    eager_calls: int = 0               # fused calls run without a graph (first sighting of a shape/epoch, or graphs off)
    bias_builds: int = 0               # how many times the all-layer pair bias was (re)computed
    bias_cache_hits: int = 0           # steps served from the cached projection
    bias_cache_bytes: int = 0          # size of the live cache

    @property
    def scope(self) -> str:
        # Keep the existing default dataclass fields/repr unchanged for reports.
        return getattr(self, "_scope", "model")


_NATIVE_METADATA_TYPES = None


def _tensor_cache_signature(value: Any) -> Any:
    """Host metadata only; no tensor hashing, copying or device sync.

    Strong references prevent identity reuse but not same-object .data
    rebinding. Same-storage .data writes that also bypass _version remain
    unsupported; metadata cannot detect arbitrary hidden content mutations.
    """
    if value is None:
        return None
    global _NATIVE_METADATA_TYPES
    native_types = _NATIVE_METADATA_TYPES
    value_type = type(value)
    if native_types is None and value_type.__module__ in {"torch", "torch.nn.parameter"}:
        # Keep dependency-free/custom callers lazy. Retain only native class
        # objects, never a tensor, parameter, device allocation or module.
        try:
            import torch

            if issubclass(torch.Tensor, torch._C.TensorBase):
                native_types = _NATIVE_METADATA_TYPES = (torch.Tensor, torch.nn.Parameter)
        except (ImportError, AttributeError, TypeError):
            pass
    if native_types is not None and value_type in native_types:
        # Device and Size are immutable/hashable. All eight identity fields
        # remain checked every call; only temporary representation work goes.
        return (id(value), value.data_ptr(), value._version, value.device,
                value.dtype, value.shape, value.stride(), value.storage_offset())
    return (id(value), value.data_ptr(), int(value._version), str(value.device),
            value.dtype, tuple(value.shape), tuple(value.stride()), value.storage_offset())


def _normalization_cache_signature(module: Any) -> tuple:
    return (float(module.eps), _tensor_cache_signature(getattr(module, "weight", None)),
            _tensor_cache_signature(getattr(module, "bias", None)))


class _PairEpoch:
    """Identity/version of the pair tensor the diffusion conditioning currently hands out."""

    def __init__(self) -> None:
        self.epoch = 0
        self._last: tuple[Any, ...] | None = None
        self._normalization: tuple | None = None
        self._pair: Any = None             # strong reference: the id above cannot be recycled while we hold it

    def release(self) -> None:
        """Drop the pair reference; the next observed pair starts a new epoch (ids may then be recycled safely)."""
        self._pair = None
        self._last = None
        self._normalization = None
        self.epoch += 1

    def observe(self, pair: Any) -> None:
        if pair is None or not hasattr(pair, "_version"):
            return
        key = _tensor_cache_signature(pair)
        if key != self._last:
            self._last = key
            self._pair = pair
            self.epoch += 1

    def observe_normalization(self, signature: tuple) -> None:
        # The projected-bias cache also depends on the parent's normalized
        # pair values. Propagate affine/eps changes without keying each fresh
        # per-step z.float() allocation and defeating normal cache reuse.
        if signature != self._normalization:
            self._normalization = signature
            self.epoch += 1


def _local_kernel_enabled() -> bool:
    return os.environ.get("LIFERNEL_DIFFUSION_LOCAL_ATTENTION", "1").strip().lower() not in ("0", "off", "false", "no")


def _graphs_enabled() -> bool:
    return os.environ.get("LIFERNEL_DIFFUSION_CUDA_GRAPH", "1").strip().lower() not in ("0", "off", "false", "no")


class _GraphRunner:
    """A captured CUDA graph of one fused transformer forward for fixed input shapes.

    The whole 24-block step is ~400 small kernels; eager PyTorch/Triton launch overhead is longer than the GPU work, so the
    step is replayed as a graph: inputs are copied into static buffers, the output is cloned out.  Captured after two warm-up
    runs on a side stream (Triton compilation, cuDNN plans); everything referenced from the graph (cached biases, merged
    weights) is held by the owner, so its addresses stay valid.
    """

    def __init__(self, fn: Any, inputs: tuple) -> None:
        import torch

        self.static_in = tuple(t.detach().clone().contiguous() for t in inputs)
        stream = torch.cuda.Stream(device=inputs[0].device)
        stream.wait_stream(torch.cuda.current_stream(inputs[0].device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                fn(*self.static_in)
        torch.cuda.current_stream(inputs[0].device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_out = fn(*self.static_in)

    def __call__(self, *inputs: Any) -> Any:
        for dst, src in zip(self.static_in, inputs):
            dst.copy_(src)
        self.graph.replay()
        return self.static_out.clone()


def _graph_key(*tensors: Any) -> tuple:
    import torch

    return tuple((tuple(t.shape), t.dtype, str(t.device)) for t in tensors) + (
        bool(torch.is_autocast_enabled("cuda")), torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None)


def _graph_weights_epoch(graphs: dict, signature: tuple) -> None:
    """Drop captures before their owner's merged parameter buffers change."""
    previous = graphs.get("_block_signature")
    if previous is not None and previous != signature:
        disabled = graphs.get("disabled")
        graphs.clear()
        if disabled:
            graphs["disabled"] = True
    graphs["_block_signature"] = signature


def _run_graphed(graphs: dict, status: Any, key: tuple, fn: Any, inputs: tuple) -> Any:
    """Replay (or capture, or -- after a failure -- run eagerly) ``fn(*inputs)``; at most 8 graphs are kept per transformer."""
    import torch

    from opendde_kernel.ops import diffusion_block_elementwise as ew

    if graphs.get("disabled") or not _graphs_enabled() or not inputs[0].is_cuda or not ew.enabled():
        status.eager_calls += 1                             # graphs wrap only the fused stages (no model modules inside a capture)
        return fn(*inputs)
    runner = graphs.get(key)
    if runner is None:
        seen = graphs.setdefault("_seen", {})
        seen[key] = seen.get(key, 0) + 1
        if seen[key] < 2:                                   # capture only a shape/epoch that recurs (never thrash on one-offs)
            status.eager_calls += 1
            return fn(*inputs)
        try:
            runner = _GraphRunner(fn, inputs)
        except Exception:                                   # capture refused (an op that is not capturable): eager from now on
            graphs["disabled"] = True
            status.graph_failures += 1
            status.eager_calls += 1
            torch.cuda.synchronize(inputs[0].device)
            return fn(*inputs)
        if sum(1 for k in graphs if isinstance(k, tuple)) >= 8:
            graphs.pop(next(k for k in graphs if isinstance(k, tuple)))
        graphs[key] = runner
        status.graphs_captured += 1
    status.graph_replays += 1
    return runner(*inputs)


def _cache_mode() -> str:
    return os.environ.get("LIFERNEL_DIFFUSION_PAIR_BIAS_CACHE", "auto").strip().lower()


def _project_all_biases(
    module: Any,
    pair: Any,
    *,
    pair_is_normalized: bool,
) -> Any:
    import torch

    projection_weights = torch.stack(
        [
            block.attention_pair_bias.linear_nobias_z.weight
            for block in module.blocks
        ],
        dim=0,
    )
    norm_weights = torch.stack(
        [block.attention_pair_bias.layernorm_z.weight for block in module.blocks],
        dim=0,
    )
    eps_values = {
        float(block.attention_pair_bias.layernorm_z.eps)
        for block in module.blocks
    }
    if len(eps_values) != 1:
        raise ValueError("diffusion pair LayerNorm eps must be shared")
    return diffusion_pair_bias_projection(
        pair,
        projection_weights,
        norm_weights,
        eps=eps_values.pop(),
        pair_is_normalized=pair_is_normalized,
    )


def _layer_bias(all_biases: Any, layer_index: int, batch_dims: int) -> Any:
    # Primitive layout is [L, H, *batch, Q, K].  Attention consumes
    # [*batch, H, Q, K].
    bias = all_biases[layer_index]
    if batch_dims:
        bias = bias.movedim(0, batch_dims)
    return bias


def _bias_dtype(z: Any) -> Any:
    """The dtype OpenDDE's own path produces for the pair bias: the autocast dtype when autocast is on, else z's."""
    import torch

    if z.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return z.dtype


def _inference_token_biases(module: Any, z: Any, *, efficient: bool, extra_attn_bias: Any) -> Any:
    """All-layer pair bias ``[L, H, N, N]`` (contiguous, bias dtype) for a token-level call without batch dims.

    ``efficient`` (OpenDDE ``enable_efficient_fusion``): ``z`` is the scale-free normalised pair tensor, channels first
    ``[C, N, N]`` fp32; each layer's LayerNorm scale is folded into its projection exactly as OpenDDE folds it before its
    1x1 convolution, and the L*H projections run as ONE GEMM whose result is already head-major.  Otherwise ``z`` is the
    raw pair tensor ``[N, N, C]`` and each layer's own LayerNorm + projection modules are run once (the per-step formula,
    evaluated once per run).  ``extra_attn_bias`` (``[N, N]`` / ``[1, N, N]``) is added in the bias dtype as OpenDDE does.
    """
    import torch

    blocks = module.blocks
    dtype = _bias_dtype(z)
    heads = blocks[0].attention_pair_bias.n_heads
    if efficient:
        channels, n_q, n_k = z.shape
        weight = torch.cat(
            [
                (block.attention_pair_bias.linear_nobias_z.weight * block.attention_pair_bias.layernorm_z.weight[None, :])
                for block in blocks
            ],
            dim=0,
        )                                                           # [L*H, C] fp32, folded like F.conv2d(z, weight) in OpenDDE
        with torch.autocast("cuda", enabled=False):
            pair = z.reshape(channels, n_q * n_k).to(dtype)         # one cast of the normalised pair tensor (OpenDDE: one per layer)
            biases = torch.matmul(weight.to(dtype), pair)           # [L*H, N*N] bf16 x bf16 -> fp32 accumulate -> bias dtype
        biases = biases.view(len(blocks), heads, n_q, n_k)
    else:
        n_q, n_k, _ = z.shape
        biases = torch.empty(len(blocks), heads, n_q, n_k, dtype=dtype, device=z.device)
        for index, block in enumerate(blocks):
            apb = block.attention_pair_bias
            layer = apb.linear_nobias_z(apb.layernorm_z(z))          # [N, N, H] in the bias dtype (autocast) -- OpenDDE's per-step op
            biases[index].copy_(layer.permute(2, 0, 1))
    if extra_attn_bias is not None:
        extra = extra_attn_bias
        while extra.dim() < 2:
            extra = extra.unsqueeze(0)
        extra = extra.reshape(-1, n_q, n_k)
        if extra.shape[0] != 1:
            raise ValueError("extra_attn_bias with batch dims")
        biases.add_(extra.to(dtype=dtype, device=biases.device).unsqueeze(0))   # bf16 add, as `bias + extra.to(bias.dtype)`
    return biases


class _TokenBlockWeights:
    """Merged projection weights of one token DiffusionTransformerBlock in the GEMM dtype.

    Autocast re-casts every fp32 weight to bf16 on every call in inference (its cast cache only covers leaves that require
    grad), ~500 extra kernels per step; and the four attention projections, the two adaLN projections, the two gates and
    the two transition projections each read the same activation.  The weights are cast once and concatenated so one GEMM
    serves each group; column j of a merged GEMM is the same bf16 x bf16 -> fp32 dot product as the separate Linear.
    """

    __slots__ = ("dtype", "c_a", "H", "D", "cross", "w_qkvg", "b_qkvg", "w_qg", "b_qg", "w_kv", "w_adakv", "b_adakv", "w_o",
                 "w_ada1", "b_ada1", "w_ada2", "b_ada2", "w_gate", "b_gate", "w_ff", "w_ffo", "n_ff", "signature", "source_parameters")

    def __init__(self, block: Any, dtype: Any) -> None:
        import torch

        apb = block.attention_pair_bias
        attn = apb.attention
        ctb = block.conditioned_transition_block
        ada1, ada2 = apb.layernorm_a, ctb.adaln
        self.dtype = dtype
        self.H, self.D = attn.num_heads, attn.c_hidden
        self.c_a = attn.linear_q.weight.shape[1]
        hd = self.H * self.D
        zeros = lambda n: torch.zeros(n, dtype=torch.float32, device=attn.linear_q.weight.device)  # noqa: E731
        cast = lambda t: t.detach().to(dtype).contiguous()  # noqa: E731
        self.cross = bool(getattr(apb, "cross_attention_mode", False))
        self.w_qkvg = self.b_qkvg = self.w_qg = self.b_qg = self.w_kv = self.w_adakv = self.b_adakv = None
        with torch.no_grad():
            if self.cross:
                self.w_qg = cast(torch.cat([attn.linear_q.weight, attn.linear_g.weight], 0))
                self.b_qg = cast(torch.cat([attn.linear_q.bias, zeros(hd)]))
                self.w_kv = cast(torch.cat([attn.linear_k.weight, attn.linear_v.weight], 0))
                adakv = apb.layernorm_kv
                self.w_adakv = cast(torch.cat([adakv.linear_s.weight, adakv.linear_nobias_s.weight], 0))
                self.b_adakv = cast(torch.cat([adakv.linear_s.bias, zeros(self.c_a)]))
            else:
                self.w_qkvg = cast(torch.cat([attn.linear_q.weight, attn.linear_k.weight, attn.linear_v.weight, attn.linear_g.weight], 0))
                self.b_qkvg = cast(torch.cat([attn.linear_q.bias, zeros(3 * hd)]))
            self.w_o = cast(attn.linear_o.weight)
            self.w_ada1 = cast(torch.cat([ada1.linear_s.weight, ada1.linear_nobias_s.weight], 0))
            self.b_ada1 = cast(torch.cat([ada1.linear_s.bias, zeros(self.c_a)]))
            self.w_ada2 = cast(torch.cat([ada2.linear_s.weight, ada2.linear_nobias_s.weight], 0))
            self.b_ada2 = cast(torch.cat([ada2.linear_s.bias, zeros(self.c_a)]))
            self.w_gate = cast(torch.cat([apb.linear_a_last.weight, ctb.linear_s.weight], 0))
            self.b_gate = cast(torch.cat([apb.linear_a_last.bias, ctb.linear_s.bias]))
            self.w_ff = cast(torch.cat([ctb.linear_nobias_a1.weight, ctb.linear_nobias_a2.weight], 0))
            self.w_ffo = cast(ctb.linear_nobias_b.weight)
        self.n_ff = ctb.linear_nobias_a1.weight.shape[0]
        # Detached/cat buffers need not retain the original Parameter objects.
        # Keep them alive until this packed owner is rebuilt, so Python ids and
        # allocator addresses cannot both be recycled into the stored key.
        self.source_parameters = tuple(block.parameters())
        self.signature = _block_param_signature(block)


_TOKEN_BLOCK_PARAMS = (
    "attention_pair_bias.attention.linear_q", "attention_pair_bias.attention.linear_k", "attention_pair_bias.attention.linear_v",
    "attention_pair_bias.attention.linear_g", "attention_pair_bias.attention.linear_o", "attention_pair_bias.layernorm_a.linear_s",
    "attention_pair_bias.layernorm_a.linear_nobias_s", "attention_pair_bias.linear_a_last", "conditioned_transition_block.adaln.linear_s",
    "conditioned_transition_block.adaln.linear_nobias_s", "conditioned_transition_block.linear_nobias_a1",
    "conditioned_transition_block.linear_nobias_a2", "conditioned_transition_block.linear_nobias_b", "conditioned_transition_block.linear_s",
)
_TOKEN_BLOCK_NORMS = (
    "attention_pair_bias.layernorm_a.layernorm_a", "attention_pair_bias.layernorm_a.layernorm_s",
    "conditioned_transition_block.adaln.layernorm_a", "conditioned_transition_block.adaln.layernorm_s",
)
# Compile only the attribute paths, never their resolved modules. Each call
# still traverses the current block (including custom properties and module
# replacement), with the same getattr semantics as the previous Python loop.
_TOKEN_BLOCK_PARAM_GETTERS = tuple(attrgetter(path) for path in _TOKEN_BLOCK_PARAMS)
_TOKEN_BLOCK_CROSS_PARAM_GETTERS = _TOKEN_BLOCK_PARAM_GETTERS + (
    attrgetter("attention_pair_bias.layernorm_kv.linear_s"),
    attrgetter("attention_pair_bias.layernorm_kv.linear_nobias_s"),
)
_TOKEN_BLOCK_NORM_GETTERS = tuple(attrgetter(path) for path in _TOKEN_BLOCK_NORMS)
_TOKEN_BLOCK_CROSS_NORM_GETTERS = _TOKEN_BLOCK_NORM_GETTERS + (
    attrgetter("attention_pair_bias.layernorm_kv.layernorm_a"),
    attrgetter("attention_pair_bias.layernorm_kv.layernorm_s"),
)


@lru_cache(maxsize=1)
def _signature_native_types() -> tuple:
    # Only class objects are retained. Never retain resolved modules/parameters.
    from opendde.model.modules.primitives import AdaptiveLayerNorm, Attention
    from opendde.model.modules.transformer import AttentionPairBias, ConditionedTransitionBlock, DiffusionTransformerBlock

    return DiffusionTransformerBlock, AttentionPairBias, ConditionedTransitionBlock, Attention, AdaptiveLayerNorm


def _block_signature_modules(block: Any) -> Any:
    # Unknown/custom classes retain the generic path's exact getattr traversal.
    if type(block).__name__ != "DiffusionTransformerBlock" or type(block).__module__ != "opendde.model.modules.transformer":
        return None
    block_type, apb_type, ctb_type, attn_type, ada_type = _signature_native_types()
    if type(block) is not block_type:
        return None
    apb, ctb = block.attention_pair_bias, block.conditioned_transition_block
    if type(apb) is not apb_type or type(ctb) is not ctb_type:
        return None
    attn, ada1, ada2 = apb.attention, apb.layernorm_a, ctb.adaln
    if type(attn) is not attn_type or type(ada1) is not ada_type or type(ada2) is not ada_type:
        return None
    cross = getattr(apb, "cross_attention_mode", False)
    if type(cross) is not bool:
        return None
    modules = (attn.linear_q, attn.linear_k, attn.linear_v, attn.linear_g, attn.linear_o,
               ada1.linear_s, ada1.linear_nobias_s, apb.linear_a_last, ada2.linear_s, ada2.linear_nobias_s,
               ctb.linear_nobias_a1, ctb.linear_nobias_a2, ctb.linear_nobias_b, ctb.linear_s)
    norms = (ada1.layernorm_a, ada1.layernorm_s, ada2.layernorm_a, ada2.layernorm_s)
    if cross:
        adakv = apb.layernorm_kv
        if type(adakv) is not ada_type:
            return None
        modules += (adakv.linear_s, adakv.linear_nobias_s)
        norms += (adakv.layernorm_a, adakv.layernorm_s)
    return modules, norms, attn, cross


def _block_param_signature(block: Any) -> tuple:
    resolved = _block_signature_modules(block)
    if resolved is not None:
        modules, norms, attention, cross = resolved
        sig = tuple(_tensor_cache_signature(t) for mod in modules
                    for t in (mod.weight, getattr(mod, "bias", None)) if t is not None)
        return (cross, attention.num_heads, attention.c_hidden, sig,
                tuple(_normalization_cache_signature(norm) for norm in norms))
    sig = []
    getters = _TOKEN_BLOCK_PARAM_GETTERS
    if getattr(block.attention_pair_bias, "cross_attention_mode", False):
        getters = _TOKEN_BLOCK_CROSS_PARAM_GETTERS
    for get_module in getters:
        mod = get_module(block)
        for t in (mod.weight, getattr(mod, "bias", None)):
            if t is not None:
                sig.append(_tensor_cache_signature(t))
    norm_getters = _TOKEN_BLOCK_NORM_GETTERS
    if getattr(block.attention_pair_bias, "cross_attention_mode", False):
        norm_getters = _TOKEN_BLOCK_CROSS_NORM_GETTERS
    norms = []
    for get_norm in norm_getters:
        norm = get_norm(block)
        norms.append(_normalization_cache_signature(norm))
    attention = block.attention_pair_bias.attention
    return (bool(getattr(block.attention_pair_bias, "cross_attention_mode", False)), attention.num_heads,
            attention.c_hidden, tuple(sig), tuple(norms))


def _block_graph_signature(block: Any, *, fusable: bool) -> tuple:
    if fusable:
        parameters = _block_param_signature(block)
    else:
        # Unexpected layouts use their own module forwards, not merged weights.
        parameters = (tuple((n, _tensor_cache_signature(p)) for n, p in block.named_parameters()),
                      tuple((n, _tensor_cache_signature(b)) for n, b in block.named_buffers()),
                      tuple((n, float(m.eps)) for n, m in block.named_modules() if hasattr(m, "eps")))
    residual = block.residual_path
    return (parameters, id(residual), type(residual).__module__, type(residual).__qualname__,
            bool(getattr(residual, "training", False)), getattr(residual, "p", None))


def _token_block_fusable(block: Any) -> bool:
    apb = getattr(block, "attention_pair_bias", None)
    ctb = getattr(block, "conditioned_transition_block", None)
    if apb is None or ctb is None or not getattr(apb, "has_s", False):
        return False
    try:
        attn = apb.attention
        if getattr(apb, "cross_attention_mode", False) and apb.layernorm_kv.linear_nobias_s.bias is not None:
            return False
        return (attn.linear_q.bias is not None and attn.linear_g is not None and attn.linear_k.bias is None
                and attn.linear_v.bias is None and attn.linear_g.bias is None and attn.linear_o.bias is None
                and apb.layernorm_a.linear_nobias_s.bias is None and ctb.adaln.linear_nobias_s.bias is None
                and ctb.linear_nobias_a1.bias is None and ctb.linear_nobias_a2.bias is None and ctb.linear_nobias_b.bias is None
                and apb.linear_a_last.bias is not None and ctb.linear_s.bias is not None)
    except AttributeError:
        return False


def _token_block_weights(block: Any, dtype: Any) -> _TokenBlockWeights:
    cached = getattr(block, "_lifernel_fused_weights", None)
    if cached is None or cached.dtype != dtype or cached.signature != _block_param_signature(block):
        cached = _TokenBlockWeights(block, dtype)
        object.__setattr__(block, "_lifernel_fused_weights", cached)
    return cached


def _gemm_dtype(a: Any) -> Any:
    import torch

    if a.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return a.dtype


def _adaln(ada: Any, a: Any, s: Any, w_s: Any, b_s: Any, dtype: Any, out_dtype: Any = None) -> Any:
    """AdaptiveLayerNorm: sigmoid(linear_s(LN(s))) * LN(a) + linear_nobias_s(LN(s)), the two s-projections as one GEMM.

    Returns the result in ``out_dtype`` (default: the GEMM dtype, since its usual consumers are projections; OpenDDE's own
    value is fp32 -- ask for it when the result feeds another LayerNorm).  With the fused element-wise stages the two
    LayerNorms and the gate/shift chain are three Triton kernels; otherwise the model's own LayerNorm modules run.
    """
    import torch
    import torch.nn.functional as F

    from opendde_kernel.ops import diffusion_block_elementwise as ew

    out_dtype = dtype if out_dtype is None else out_dtype
    if ew.enabled() and a.is_cuda:
        ln_s = ada.layernorm_s
        y = F.linear(ew.layernorm_cast(s, ln_s.weight, float(ln_s.eps), dtype), w_s, b_s)
        return ew.adaln(a, y, float(ada.layernorm_a.eps), out_dtype)
    x = ada.layernorm_a(a)
    y = F.linear(ada.layernorm_s(s).to(dtype), w_s, b_s)
    c = y.shape[-1] // 2
    return (torch.sigmoid(y[..., :c]) * x + y[..., c:]).to(out_dtype)


def _projections(block: Any, w: Any, a: Any, s: Any) -> tuple:
    """(q, k, v, g) rows ``[.., N, H*D]`` of one block: one GEMM, or two in cross-attention mode (separate k/v AdaLN)."""
    import torch
    import torch.nn.functional as F

    apb = block.attention_pair_bias
    hd = w.H * w.D
    if w.cross:
        # OpenDDE: a = layernorm_a(a, s); kv = layernorm_kv(a, s) -- the k/v AdaLN normalises the ALREADY normalised stream (fp32)
        x32 = _adaln(apb.layernorm_a, a, s, w.w_ada1, w.b_ada1, w.dtype, out_dtype=torch.float32)
        xkv = _adaln(apb.layernorm_kv, x32, s, w.w_adakv, w.b_adakv, w.dtype)
        qg = F.linear(x32.to(w.dtype), w.w_qg, w.b_qg)
        kv = F.linear(xkv, w.w_kv)
        return qg[..., :hd], kv[..., :hd], kv[..., hd:], qg[..., hd:]
    x = _adaln(apb.layernorm_a, a, s, w.w_ada1, w.b_ada1, w.dtype)
    qkvg = F.linear(x, w.w_qkvg, w.b_qkvg)
    return qkvg[..., :hd], qkvg[..., hd:2 * hd], qkvg[..., 2 * hd:3 * hd], qkvg[..., 3 * hd:]


def _block_tail(block: Any, w: Any, a: Any, s: Any, o: Any, g: Any) -> Any:
    """Gating, output projection, adaLN-Zero gate + residual, ConditionedTransitionBlock -- shared by both block kinds.
    ``o``: attention output rows ``[.., N, H*D]``; ``g``: the gate projection rows (a slice of the merged GEMM output)."""
    import torch
    import torch.nn.functional as F

    from opendde_kernel.ops import diffusion_block_elementwise as ew

    ctb = block.conditioned_transition_block
    dtype, c_a = w.dtype, w.c_a
    identity = type(block.residual_path).__name__ == "Identity"
    fused = ew.enabled() and a.is_cuda and identity
    gates = F.linear(s.to(dtype), w.w_gate, w.b_gate)                           # [*, N, 2*c_a]: linear_a_last | transition.linear_s
    if fused:
        o = F.linear(ew.gated(o, g), w.w_o)
        attention_output = ew.gate_residual(gates[..., :c_a], o, a)
        x = _adaln(ctb.adaln, attention_output, s, w.w_ada2, w.b_ada2, dtype)
        b = ew.swiglu(F.linear(x, w.w_ff))
        return ew.gate_residual(gates[..., c_a:], F.linear(b, w.w_ffo), attention_output)
    o = F.linear(o * torch.sigmoid(g), w.w_o)
    update = torch.sigmoid(gates[..., :c_a]) * o
    attention_output = block.residual_path(update) + a
    x = _adaln(ctb.adaln, attention_output, s, w.w_ada2, w.b_ada2, dtype)
    ff = F.linear(x, w.w_ff)
    b = F.silu(ff[..., :w.n_ff]) * ff[..., w.n_ff:]
    transition = torch.sigmoid(gates[..., c_a:]) * F.linear(b, w.w_ffo)
    return block.residual_path(transition) + attention_output


_SDPA_ENV = "LIFERNEL_DIFFUSION_SDPA"
_SDPA_CHOICE: dict = {}


def _sdpa_context(device: Any):
    """The SDPA backend context for the token-level pair-biased attention (bf16 q/k/v, [1, H, N, N] bias, scale 1.0).

    PyTorch's default picks the memory-efficient (cutlass FMHA) kernel for a bf16 attention with an additive mask; on the A100 / A800
    (cc 8.0) cuDNN's fused kernel runs the 7ait shape (N=1211, 16 heads, D=48) in 0.18 ms against 0.32 ms (0.5 ms inside the model),
    4800 calls per 200-step job.  Both are flash-style bf16 tensor-core kernels with fp32 accumulation (same numerics class), but
    the two kernels differ at the bf16-ulp level and 200 denoising steps amplify that into per-sample drift: on the A800 the 45-job
    set ran 3124 s (PyTorch's choice) vs 3141 s (cuDNN) -- no end-to-end gain at 5 samples -- while 7ait's per-sample CA RMSD to the
    stock run went from 0.04 A to 0.08-0.7 A.  So the default keeps PyTorch's choice on every part and cuDNN is opt-in.
    ``LIFERNEL_DIFFUSION_SDPA`` = ``default`` (PyTorch's choice; ``auto`` is the same) | ``cudnn`` | ``efficient`` | ``math``.
    Returns a context manager (``contextlib.nullcontext`` for the default choice)."""
    import contextlib
    import os

    import torch

    key = (str(device), os.environ.get(_SDPA_ENV, "default").strip().lower())
    hit = _SDPA_CHOICE.get(key)
    if hit is None:
        mode = key[1]
        if mode == "auto":
            mode = "default"
        backends = None
        if mode != "default":
            try:
                from torch.nn.attention import SDPBackend

                table = {"cudnn": [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
                         "efficient": [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], "math": [SDPBackend.MATH]}
                backends = table.get(mode)
            except ImportError:  # pragma: no cover - older torch without the attention namespace
                backends = None
        hit = _SDPA_CHOICE[key] = (mode, backends)
    mode, backends = hit
    if backends is None:
        return contextlib.nullcontext()
    from torch.nn.attention import sdpa_kernel

    try:
        return sdpa_kernel(backends, set_priority=True)
    except TypeError:  # pragma: no cover - torch < 2.6: no priority order, the first backend that serves wins
        return sdpa_kernel(backends)


def _run_block_inference(block: Any, a: Any, s: Any, bias: Any) -> Any:
    """One token-level DiffusionTransformerBlock: OpenDDE's math with merged projections and no fp32 round trips.

    Mixed precision follows autocast exactly: LayerNorms run through the model's own modules (fp32), every projection is a
    bf16 x bf16 -> fp32-accumulate GEMM of the bf16-rounded activation, gates/products/residuals keep PyTorch's promotion
    (the residual stream ``a`` stays fp32).
    """
    import math

    import torch
    import torch.nn.functional as F

    apb = block.attention_pair_bias
    ctb = block.conditioned_transition_block
    w = _token_block_weights(block, _gemm_dtype(a))
    dtype, c_a, H, D = w.dtype, w.c_a, w.H, w.D
    hd = H * D
    q, k, v, g = _projections(block, w, a, s)                                     # [*, N, H*D] rows of the merged GEMM(s)
    lead = q.shape[:-1]
    q = q.view(*lead, H, D).transpose(-2, -3) / math.sqrt(D)                      # Attention._prep_qkv: bf16(q / sqrt(D))
    k = k.view(*lead, H, D).transpose(-2, -3)
    v = v.view(*lead, H, D).transpose(-2, -3)
    attn_bias = apb._align_bias_to_query(bias, a, n_pair_dims=2)                     # [1, H, N, N] shared by the samples
    if attn_bias.dtype != q.dtype:
        attn_bias = attn_bias.to(q.dtype)
    with _sdpa_context(q.device):
        o = F.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=attn_bias, scale=1.0)
    o = o.transpose(-2, -3).reshape(*lead, hd)                                   # [*, N, H*D]
    return _block_tail(block, w, a, s, o, g)


def _local_block_fusable(block: Any) -> bool:
    if not _token_block_fusable(block):
        return False
    apb = block.attention_pair_bias
    ln = getattr(apb, "layernorm_z", None)
    lin = getattr(apb, "linear_nobias_z", None)
    return (ln is not None and lin is not None and getattr(lin, "bias", None) is None
            and getattr(ln, "bias", None) is None and not getattr(ln, "create_offset", False)
            and getattr(ln, "weight", None) is not None and lin.weight.dim() == 2)


def _run_block_inference_local(block: Any, a: Any, s: Any, p: Any, n_queries: int, n_keys: int) -> Any:
    """One AtomTransformer block (local windows, pair bias from the dense atom-pair tensor ``p``) -- see
    :mod:`opendde_kernel.ops.local_pair_bias_attention`.  ``a, s: [NS, N_atom, c]``, ``p: [NS | 1, n_blocks, nq, nk, C]``."""
    import torch
    import torch.nn.functional as F

    from opendde_kernel.ops.local_pair_bias_attention import local_pair_bias_attention

    apb = block.attention_pair_bias
    ctb = block.conditioned_transition_block
    w = _token_block_weights(block, _gemm_dtype(a))
    dtype, c_a, H, D = w.dtype, w.c_a, w.H, w.D
    hd = H * D
    ns, n_atom = a.shape[0], a.shape[1]
    q, k, v, g = _projections(block, w, a, s)
    o = local_pair_bias_attention(q.view(ns, n_atom, H, D), k.view(ns, n_atom, H, D), v.view(ns, n_atom, H, D), p,
                                  apb.linear_nobias_z.weight, apb.layernorm_z.weight, eps=float(apb.layernorm_z.eps),
                                  n_queries=n_queries, n_keys=n_keys)                   # [NS, N_atom, H, D] (q scaled in-kernel)
    return _block_tail(block, w, a, s, o.reshape(ns, n_atom, hd), g)


def _run_block_inference_modules(block: Any, a: Any, s: Any, bias: Any) -> Any:
    """Same as :func:`_run_block_inference` through the model's own Linear modules (blocks with an unexpected layout)."""
    import torch
    import torch.nn.functional as F

    apb = block.attention_pair_bias
    if apb.has_s:
        query = apb.layernorm_a(a=a, s=s)
    else:
        query = apb.layernorm_a(a)
    if apb.cross_attention_mode:
        if apb.has_s:
            key_value = apb.layernorm_kv(a=query, s=s)
        else:
            key_value = apb.layernorm_kv(query)
    else:
        key_value = query
    attention = apb.attention
    q, k, v = attention._prep_qkv(q_x=query, kv_x=key_value, apply_scale=True)
    attn_bias = apb._align_bias_to_query(bias, query, n_pair_dims=2)
    if attn_bias.dtype != q.dtype:
        attn_bias = attn_bias.to(q.dtype)
    with _sdpa_context(q.device):
        o = F.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=attn_bias, scale=1.0)
    update = attention._wrap_up(o.transpose(-2, -3), query)
    if apb.has_s:
        update = torch.sigmoid(apb.linear_a_last(s)) * update
    attention_output = block.residual_path(update) + a
    transition = block.conditioned_transition_block(a=attention_output, s=s)
    return block.residual_path(transition) + attention_output


def _run_block(
    block: Any,
    a: Any,
    s: Any,
    bias: Any,
    extra_attn_bias: Any,
) -> Any:
    apb = block.attention_pair_bias
    if apb.has_s:
        query = apb.layernorm_a(a=a, s=s)
    else:
        query = apb.layernorm_a(a)
    if apb.cross_attention_mode:
        if apb.has_s:
            key_value = apb.layernorm_kv(a=query, s=s)
        else:
            key_value = apb.layernorm_kv(query)
    else:
        key_value = query

    if extra_attn_bias is not None:
        extra = extra_attn_bias
        while len(extra.shape) < len(bias.shape) - 1:
            extra = extra.unsqueeze(0)
        if len(extra.shape) == len(bias.shape) - 1:
            extra = extra.unsqueeze(-3)
        bias = bias + extra.to(dtype=bias.dtype, device=bias.device)
    bias = apb._align_bias_to_query(bias, query, n_pair_dims=2)
    update = apb.attention(q_x=query, kv_x=key_value, attn_bias=bias)
    if apb.has_s:
        import torch

        update = torch.sigmoid(apb.linear_a_last(s)) * update
    attention_output = block.residual_path(update) + a
    transition = block.conditioned_transition_block(a=attention_output, s=s)
    return block.residual_path(transition) + attention_output


def _weights_signature(module: Any) -> tuple:
    return tuple(
        (_tensor_cache_signature(block.attention_pair_bias.linear_nobias_z.weight),
         _tensor_cache_signature(getattr(block.attention_pair_bias.linear_nobias_z, "bias", None)),
         _normalization_cache_signature(block.attention_pair_bias.layernorm_z))
        for block in module.blocks
    )


def _cache_allowed(bytes_needed: int, device: Any) -> bool:
    import torch

    mode = _cache_mode()
    if mode in ("0", "off", "false", "no"):
        return False
    if mode in ("1", "on", "true", "yes"):
        return True
    if device.type != "cuda":
        return True
    total = torch.cuda.get_device_properties(device).total_memory
    return bytes_needed <= total // 4                               # auto: at most a quarter of the device


def install_opendde_diffusion_pair_bias_fusion(model: Any, *, scope: str = "model") -> DiffusionFusionStatus:
    """Replace compatible token-transformer forwards without editing OpenDDE.

    Local atom transformers retain their original forward because they pass
    ``n_queries``/``n_keys``.  The token path is accepted only when every block
    exposes the exact semantic components used below; otherwise it fails
    closed to the original implementation. ``scope="diffusion"`` limits module
    traversal to ``model.diffusion_module`` but retains root-forward request
    cleanup; input embedding and other trunk modules are left untouched.
    """

    import torch
    from torch.utils.checkpoint import checkpoint

    if scope not in ("model", "diffusion"):
        raise ValueError("diffusion fusion scope must be 'model' or 'diffusion'")
    scan_model = model if scope == "model" else getattr(model, "diffusion_module", None)
    if scan_model is None or not callable(getattr(scan_model, "modules", None)):
        raise ValueError("scope='diffusion' requires a diffusion_module subtree")
    if hasattr(model, "_lifernel_diffusion_pair_bias_status_v1"):
        raise RuntimeError("diffusion fusion is already installed; uninstall it first")
    status = DiffusionFusionStatus()
    if scope != "model":
        status._scope = scope
    patches: list[tuple[Any, Any]] = []
    restore_slots: list[tuple[Any, bool, Any, Any]] = []

    def set_forward(module: Any, function: Any) -> None:
        had = "forward" in module.__dict__
        previous = module.__dict__.get("forward")
        original = module.forward
        installed = MethodType(function, module)
        module.forward = installed
        patches.append((module, original))
        restore_slots.append((module, had, previous, installed))

    epoch = _PairEpoch()
    stores: list[dict[Any, Any]] = []     # every per-run cache dict below (normalize view, all-layer biases, CUDA graphs)
    # the pair tensor every denoising step derives its pair bias from: track its identity so the bias can be reused
    for module in scan_model.modules():
        if type(module).__name__ != "DiffusionConditioning":
            continue
        original_cond = module.forward

        def cond_forward(module_self: Any, *args: Any, _original=original_cond, _epoch=epoch, **kwargs: Any):
            out = _original(*args, **kwargs)
            if isinstance(out, tuple) and len(out) == 2:
                _epoch.observe(out[1])
            return out

        set_forward(module, cond_forward)
        status.conditioning_hooks += 1

    # OpenDDE's f_forward recomputes `normalize(z_pair.float())` and its channels-first copy every step.  normalize is only
    # called there; hand back the previous result (as a view whose channels-first permutation is already contiguous, so the
    # following `.contiguous()` is free) while the pair epoch, shape and dtype are unchanged.
    for module in scan_model.modules():
        if type(module).__name__ != "DiffusionModule" or status.conditioning_hooks == 0:
            continue
        norm = getattr(module, "normalize", None)
        if norm is None or not callable(getattr(norm, "forward", None)):
            continue
        original_norm = norm.forward
        norm_cache: dict[str, Any] = {}
        stores.append(norm_cache)

        def norm_forward(norm_self: Any, z: Any, *, _original=original_norm, _epoch=epoch, _cache=norm_cache, _status=status):
            if torch.is_grad_enabled() or z.dim() != 3:
                return _original(z)
            normalization = _normalization_cache_signature(_original.__self__)
            _epoch.observe_normalization(normalization)
            key = (_epoch.epoch, tuple(z.shape), z.dtype, str(z.device),
                   normalization)
            if _cache.get("key") == key:
                return _cache["view"]
            out = _original(z)                                               # [N, N, C] fp32
            if _cache_allowed(out.numel() * out.element_size(), out.device):
                channels_first = out.permute(2, 0, 1).contiguous()           # what f_forward builds next
                _cache.clear()
                _cache.update(key=key, view=channels_first.permute(1, 2, 0),
                              source_parameters=tuple(t for t in (_original.__self__.weight, _original.__self__.bias)
                                                      if t is not None))  # parameter ids cannot be recycled while keyed
                return _cache["view"]
            return out

        set_forward(norm, norm_forward)
        status.normalize_hooks += 1

    for module in scan_model.modules():
        if type(module).__name__ != "DiffusionTransformer":
            continue
        blocks = tuple(getattr(module, "blocks", ()))
        if not blocks:
            continue
        compatible = all(
            hasattr(block, "attention_pair_bias")
            and hasattr(block, "conditioned_transition_block")
            and hasattr(block.attention_pair_bias, "linear_nobias_z")
            and hasattr(block.attention_pair_bias, "layernorm_z")
            for block in blocks
        )
        if not compatible:
            continue
        original = module.forward
        cache: dict[str, Any] = {}
        graphs: dict[Any, Any] = {}
        stores += [cache, graphs]
        fusable = all(_token_block_fusable(block) for block in blocks)
        local_fusable = fusable and all(_local_block_fusable(block) for block in blocks) and _local_kernel_enabled()

        def forward(
            module_self: Any,
            a: Any,
            s: Any,
            z: Any,
            n_queries: int | None = None,
            n_keys: int | None = None,
            chunk_size: int | None = None,
            enable_efficient_fusion: bool = False,
            extra_attn_bias: Any = None,
            *,
            _original=original,
            _status=status,
            _cache=cache,
            _graphs=graphs,
            _epoch=epoch,
            _fusable=fusable,
            _local_fusable=local_fusable,
        ):
            if n_queries is not None or n_keys is not None:
                if (_local_fusable and not torch.is_grad_enabled() and a.dim() == 3 and s.dim() == 3 and z.dim() == 5
                        and z.shape[0] in (1, a.shape[0]) and z.shape[-3] == n_queries and z.shape[-2] == n_keys
                        and extra_attn_bias is None):
                    def local_blocks(a_in: Any, s_in: Any, p_in: Any) -> Any:
                        for block in module_self.blocks:
                            a_in = _run_block_inference_local(block, a_in, s_in, p_in, n_queries, n_keys)
                        return a_in

                    sig = tuple(_block_graph_signature(block, fusable=True) for block in module_self.blocks)
                    _graph_weights_epoch(_graphs, sig)
                    a = _run_graphed(_graphs, _status, ("local", n_queries, n_keys, sig) + _graph_key(a, s, z), local_blocks, (a, s, z))
                    _status.local_calls += 1
                    return a
                _status.fallbacks += 1
                return _original(
                    a,
                    s,
                    z,
                    n_queries=n_queries,
                    n_keys=n_keys,
                    chunk_size=chunk_size,
                    enable_efficient_fusion=enable_efficient_fusion,
                    extra_attn_bias=extra_attn_bias,
                )
            if not torch.is_grad_enabled() and z.dim() == 3 and (extra_attn_bias is None or extra_attn_bias.dim() <= 3):
                # ---- inference: all-layer projection, reused across the denoising steps of one pair tensor
                key = None
                if _status.conditioning_hooks:
                    key = (
                        _epoch.epoch, tuple(z.shape), z.dtype, str(z.device), bool(enable_efficient_fusion), _bias_dtype(z),
                        _tensor_cache_signature(extra_attn_bias),
                        _weights_signature(module_self),
                    )
                if key is not None and _cache.get("key") == key:
                    biases = _cache["biases"]
                    _status.bias_cache_hits += 1
                else:
                    _cache.clear()
                    _graphs.clear()
                    biases = _inference_token_biases(module_self, z, efficient=bool(enable_efficient_fusion), extra_attn_bias=extra_attn_bias)
                    _status.bias_builds += 1
                    if key is not None and _cache_allowed(biases.numel() * biases.element_size(), biases.device):
                        _cache.update(key=key, biases=biases, extra=extra_attn_bias,
                                      source_parameters=tuple(module_self.parameters()))
                        # The non-fusable path has no _TokenBlockWeights owner;
                        # retain its source parameters here as well as `extra`.
                        _status.bias_cache_bytes = biases.numel() * biases.element_size()
                run = _run_block_inference if _fusable else _run_block_inference_modules

                def token_blocks(a_in: Any, s_in: Any, _biases=biases, _run=run) -> Any:
                    for index, block in enumerate(module_self.blocks):
                        a_in = _run(block, a_in, s_in, _biases[index])
                    return a_in

                if key is not None and _cache.get("key") == key:
                    block_signature = tuple(_block_graph_signature(block, fusable=_fusable)
                                            for block in module_self.blocks)
                    _graph_weights_epoch(_graphs, block_signature)
                    a = _run_graphed(_graphs, _status, ("token", key, block_signature) + _graph_key(a, s), token_blocks, (a, s))
                else:
                    _status.eager_calls += 1
                    a = token_blocks(a, s)
                _status.calls += 1
                return a
            pair = z.movedim(-3, -1) if enable_efficient_fusion else z
            all_biases = _project_all_biases(
                module_self,
                pair,
                pair_is_normalized=enable_efficient_fusion,
            )
            batch_dims = pair.ndim - 3

            def run_range(value: Any, start: int, stop: int) -> Any:
                for index in range(start, stop):
                    value = _run_block(
                        module_self.blocks[index],
                        value,
                        s,
                        _layer_bias(all_biases, index, batch_dims),
                        extra_attn_bias,
                    )
                return value

            blocks_per_ckpt = getattr(module_self, "blocks_per_ckpt", None)
            if torch.is_grad_enabled() and blocks_per_ckpt:
                for start in range(0, len(module_self.blocks), blocks_per_ckpt):
                    stop = min(start + blocks_per_ckpt, len(module_self.blocks))

                    def run(value: Any, *, _start=start, _stop=stop):
                        return run_range(value, _start, _stop)

                    a = checkpoint(run, a, use_reentrant=False)
            else:
                a = run_range(a, 0, len(module_self.blocks))
            _status.calls += 1
            return a

        set_forward(module, forward)
        status.installed += 1
        if fusable:
            status.merged_weights += len(blocks)
    def release_caches() -> None:
        """Free everything kept for one sampling run.  The caches are keyed by the identity of the pair tensor of that run,
        so a later forward (next seed / job) can never hit them; holding them only shifts their ~7 N^2 C footprint
        (e.g. 26 GiB at 3338 structural tokens) onto the next forward's trunk and refiner, where the peak is."""
        epoch.release()
        for store in stores:
            disabled = store.get("disabled")
            store.clear()
            if disabled:
                store["disabled"] = True          # a refused capture stays eager
        status.bias_cache_bytes = 0

    if status.installed and os.environ.get("LIFERNEL_DIFFUSION_RELEASE_AFTER_FORWARD", "1") == "1":
        original_model_forward = model.forward

        def model_forward(model_self: Any, *args: Any, _original=original_model_forward, **kwargs: Any):
            try:
                return _original(*args, **kwargs)
            finally:
                if not torch.is_grad_enabled():
                    release_caches()

        set_forward(model, model_forward)
    object.__setattr__(model, "_lifernel_diffusion_release_caches_v1", release_caches)
    object.__setattr__(model, "_lifernel_diffusion_pair_bias_patches_v1", patches)
    object.__setattr__(model, "_lifernel_diffusion_restore_slots_v1", restore_slots)
    object.__setattr__(model, "_lifernel_diffusion_pair_bias_status_v1", status)
    return status


def uninstall_opendde_diffusion_pair_bias_fusion(model: Any) -> None:
    slots = getattr(model, "_lifernel_diffusion_restore_slots_v1", None)
    if slots is not None:
        # Root may itself be a DiffusionTransformer: its fused forward is
        # then wrapped again by this installer's request-cleanup wrapper.
        # Validate only each module's topmost owned slot, atomically, while
        # retaining every internal layer for reverse-order restoration below.
        owners = {id(module): (module, installed)
                  for module, _, _, installed in slots}
        if any(module.__dict__.get("forward") is not installed
               for module, installed in owners.values()):
            raise RuntimeError("diffusion fusion ownership changed; restore later wrappers first")
        for module, had, previous, _ in reversed(slots):
            if had:
                module.forward = previous
            else:
                module.__dict__.pop("forward", None)
    else:
        # Keep compatibility with bindings created by an earlier source.
        for module, original in getattr(model, "_lifernel_diffusion_pair_bias_patches_v1", ()):
            module.forward = original
    for attribute in (
        "_lifernel_diffusion_release_caches_v1",
        "_lifernel_diffusion_pair_bias_patches_v1",
        "_lifernel_diffusion_restore_slots_v1",
        "_lifernel_diffusion_pair_bias_status_v1",
    ):
        if hasattr(model, attribute):
            delattr(model, attribute)
