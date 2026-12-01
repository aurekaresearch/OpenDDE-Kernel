"""Optional BioNeMo Inference Runtime Triangle Attention bridge.

The bridge reuses BioIR through its public Apache-2.0 Python backend API.  It
does not copy BioIR kernels and deliberately keeps BioIR optional.  Projected
Q/K/V tensors remain owned by the caller; OpenDDE-Kernel only adapts layouts, masks,
and backend selection.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from opendde_kernel.policy import NumericalMode


@lru_cache(maxsize=32)
def _backend(name: str, heads: int, head_dim: int) -> Any:
    from bionemo_ir._torch.attention_backend import AttentionType, create_attention

    return create_attention(
        name,
        layer_idx=0,
        num_heads=heads,
        head_dim=head_dim,
        num_kv_heads=heads,
        attention_type=AttentionType.TRIANGLE,
    )


@lru_cache(maxsize=16)
def _pairwise_backend(name: str, heads: int, head_dim: int) -> Any:
    from bionemo_ir._torch.attention_backend import AttentionType, create_attention

    return create_attention(
        name,
        layer_idx=0,
        num_heads=heads,
        head_dim=head_dim,
        num_kv_heads=heads,
        attention_type=AttentionType.PAIRWISE,
    )


def _canonical_inputs(query, key, value, mask, triangle_bias):
    """Convert OpenDDE-Kernel ``[..., I, H, J, D]`` projections to BioIR layouts."""

    import torch

    if query.ndim not in (4, 5):
        raise ValueError("BioIR bridge supports [I,H,J,D] or [B,I,H,J,D]")
    if key.ndim != query.ndim or value.ndim != query.ndim:
        raise ValueError("projected Q/K/V must have the same rank")
    if key.shape != value.shape:
        raise ValueError("projected K/V must have identical shapes")
    # A real arbitrary-P Ring has rectangular local Q x K blocks whenever N
    # is not divisible by P. BioIR accepts distinct query/key sequence widths;
    # batch/row/head/channel dimensions must still agree.
    query_contract = query.shape[:-2] + query.shape[-1:]
    key_contract = key.shape[:-2] + key.shape[-1:]
    if query_contract != key_contract:
        raise ValueError(
            "projected Q/K/V may differ only in their sequence width"
        )

    if query.ndim == 4:
        # OpenDDE's unbatched path is [I,H,J,D]. Keep I as BioIR's triangle
        # row multiplicity rather than pretending each row is a separate
        # batch; BioIR uses I*J when selecting a tuned kernel bucket.
        rows = query.shape[0]
        q = query.transpose(-2, -3).unsqueeze(0).contiguous()
        k = key.transpose(-2, -3).unsqueeze(0).contiguous()
        v = value.transpose(-2, -3).unsqueeze(0).contiguous()
        mask = mask.reshape(1, rows, mask.shape[-1])
        while triangle_bias.ndim > 4 and triangle_bias.shape[-4] == 1:
            triangle_bias = triangle_bias.squeeze(-4)
        if triangle_bias.ndim == 3:
            triangle_bias = triangle_bias.unsqueeze(0)
        if triangle_bias.shape[0] != 1:
            raise ValueError("unbatched Q/K/V require one shared triangle bias")
        restore = lambda out: out.squeeze(0).transpose(-2, -3)
    else:
        batch, rows = query.shape[:2]
        # BioIR's compiled kernel ABI does not carry arbitrary Q/K/V strides.
        # Always materialize its documented [B,I,J,H,D] layout at the bridge;
        # callers may legitimately provide contiguous OpenDDE-Kernel [B,I,H,J,D]
        # tensors after Ring padding or communication.
        q = query.transpose(-2, -3).contiguous()
        k = key.transpose(-2, -3).contiguous()
        v = value.transpose(-2, -3).contiguous()
        mask = mask.reshape(batch, rows, mask.shape[-1])
        if triangle_bias.ndim == 5 and triangle_bias.shape[-4] == 1:
            triangle_bias = triangle_bias.squeeze(-4)
        if triangle_bias.ndim == 3:
            triangle_bias = triangle_bias.unsqueeze(0)
        if triangle_bias.shape[0] == 1 and batch != 1:
            triangle_bias = triangle_bias.expand(batch, *triangle_bias.shape[1:])
        if triangle_bias.shape[0] != batch:
            raise ValueError("triangle bias batch is incompatible with Q/K/V")
        restore = lambda out: out.transpose(-2, -3)

    if not all(t.is_cuda for t in (q, k, v, mask, triangle_bias)):
        raise ValueError("BioIR bridge tensors must all be CUDA tensors")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"unsupported projected dtype {q.dtype}")
    return q, k, v, mask, triangle_bias, restore


def _is_differentiable_call(*tensors) -> bool:
    from opendde_kernel.execution_mode import explicit_inference_enabled

    # Non-reentrant activation checkpointing executes the original forward
    # and its recomputation under different ambient grad-mode states.  Grad
    # mode therefore cannot select the operator family: doing so makes the
    # two checkpoint passes save a different graph.  Tensor requirements are
    # stable across both passes; explicit inference is the only supported
    # opt-out from backward state.
    return (
        not explicit_inference_enabled()
        and any(t.requires_grad for t in tensors)
    )


def _torch_projected_attention_canonical(
    q,
    k,
    v,
    mask,
    pair_bias,
    inf: float,
):
    """Preserve the public Torch core for unsupported self-hosted shapes.

    Inputs use OpenDDE-Kernel's canonical ``[B, I, J, H, D]`` layout.  Keeping this
    fallback here makes a self-hosted engine selection closed over all valid
    projected shapes: an unsupported fast-path geometry may be slower, but it
    must not silently acquire a BioIR runtime dependency.
    """

    from opendde_kernel.reference.triangle_attention import _softmax_no_cast

    query = q.transpose(-2, -3)
    key = k.transpose(-2, -3).transpose(-2, -1)
    value = v.transpose(-2, -3)
    query = query / math.sqrt(q.shape[-1])
    attention = query @ key
    mask_bias = (float(inf) * (mask.to(dtype=q.dtype) - 1))[..., None, None, :]
    attention += mask_bias
    attention += pair_bias
    attention = _softmax_no_cast(attention, -1)
    return (attention @ value).transpose(-2, -3)


def fused_gated_linear(query_input, gate_weight, attention_output):
    """Apply the inference gate while reusing the dead attention buffer.

    BioIR EA's SM80 fused kernel returned non-finite values for a valid real
    OpenDDE shape (M=20,000, N=K=64), while its documented vanilla path and
    OpenDDE agree.  The vanilla fallback, however, retains both the projected
    gate and attention output and allocates a third output-sized tensor for
    their product.  At expanded P4/N2000 this unnecessary allocation is
    3.65 GiB.  Attention output is dead after gating in every inference call
    site, so use the same public Linear -> sigmoid -> multiply arithmetic and
    write the product back into that owned buffer.
    """

    if _is_differentiable_call(query_input, gate_weight, attention_output):
        raise RuntimeError("BioIR fused gated linear is inference-only")
    import torch.nn.functional as F

    gate = F.linear(query_input, gate_weight)
    gate.sigmoid_()
    if gate.numel() == attention_output.numel():
        # Cropping sequence padding leaves a valid non-contiguous view.
        # Flattening that destination can allocate a copy, so an in-place
        # multiply on the flattened result would silently discard the gate.
        # Reshape the contiguous gate instead and write to the owned output.
        attention_output.mul_(gate.reshape(attention_output.shape))
    else:
        attention_output.mul_(gate)
    return attention_output


_TRAINING_GATED_SIGMOID_RECOMPUTE_APPLY = None


def fused_gated_linear_training_recompute(
    query_input, gate_weight, attention_output
):
    """Research upper bound for a trainable fused gate projection.

    BioIR exposes an Apache-2.0 CuTe kernel for ``sigmoid(XW) * A`` but no
    derivative or auxiliary sigmoid output.  This bridge uses that fused
    forward and deliberately recomputes ``XW`` in backward.  It is *not* a
    product path: its purpose is to measure whether a OpenDDE-Kernel-owned variant
    that emits the sigmoid state can clear the complete-module performance
    gate before we implement that larger CUDA boundary.
    """

    import torch
    import torch.nn.functional as F

    global _TRAINING_GATED_SIGMOID_RECOMPUTE_APPLY
    if _TRAINING_GATED_SIGMOID_RECOMPUTE_APPLY is None:
        class _TrainingGatedSigmoidRecompute(torch.autograd.Function):
            @staticmethod
            def forward(ctx, source, weight, attention):
                from bionemo_ir._torch.custom_ops.gated_sigmoid import (
                    get_gated_sigmoid_op,
                )

                op = get_gated_sigmoid_op(
                    source.dtype, int(weight.shape[0]), int(weight.shape[1])
                )
                result = op(source, weight, attention)
                ctx.save_for_backward(source, weight, attention)
                return result

            @staticmethod
            def backward(ctx, grad_output):
                source, weight, attention = ctx.saved_tensors
                rows = source.numel() // source.shape[-1]
                source_2d = source.reshape(rows, source.shape[-1])
                attention_2d = attention.reshape(rows, attention.shape[-1])
                grad_2d = grad_output.reshape(rows, grad_output.shape[-1])

                # The product implementation will save the sigmoid state from
                # the fused epilogue.  Recompute it here so this experiment
                # pessimistically includes the full cost of the missing ABI.
                logits = F.linear(source_2d, weight)
                gate = torch.sigmoid(logits)
                grad_attention = grad_2d * gate
                grad_logits = torch.ops.aten.sigmoid_backward(
                    grad_2d * attention_2d, gate
                )
                grad_source = F.linear(grad_logits, weight.t())
                grad_weight = torch.mm(grad_logits.transpose(0, 1), source_2d)
                return (
                    grad_source.reshape_as(source),
                    grad_weight.to(weight.dtype),
                    grad_attention.reshape_as(attention),
                )

        _TRAINING_GATED_SIGMOID_RECOMPUTE_APPLY = (
            _TrainingGatedSigmoidRecompute.apply
        )
    return _TRAINING_GATED_SIGMOID_RECOMPUTE_APPLY(
        query_input, gate_weight, attention_output
    )


@dataclass(frozen=True)
class BioIRAttentionBlock:
    """One local attention block plus its FP32 log-sum-exp statistics.

    ``output`` and ``lse`` use BioIR's canonical layouts ``[B,I,J,H,D]`` and
    ``[B,I,J,H,1]``.  OpenDDE-Kernel owns the cross-rank merge; BioIR remains an
    optional local compute backend and never owns process groups.
    """

    output: Any
    lse: Any


_TORCH_BLOCK_WORKSPACE_BYTES = 64 * 1024**2


def _torch_attention_block_canonical(q, k, v, mask, pair_bias) -> BioIRAttentionBlock:
    """FP32 block fallback for bias dtypes unsupported by current CuTe.

    Keep the bias in FP32, return mergeable natural-log LSE, and bound the
    forward logits workspace by outer-row chunks. The uncommon differentiable
    fallback uses ordinary non-reentrant recomputation, never the derivative
    of a different CuTe forward. Same-dtype native paths do not enter here.
    """
    import torch

    batch, rows, queries, heads, head_dim = q.shape
    keys = k.shape[-3]
    if mask.shape != (batch, rows, keys):
        raise ValueError("block mask must be [B,I,Sk]")
    if pair_bias.shape != (batch, heads, queries, keys):
        raise ValueError("block pair bias must be [B,H,Sq,Sk]")
    differentiable = torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (q, k, v, pair_bias)
    )
    # Logits/probabilities are FP32; at least one outer row must fit. This
    # budget is workspace only, not a promise about the full model peak.
    chunk = max(1, min(rows, _TORCH_BLOCK_WORKSPACE_BYTES // max(1, batch * heads * queries * keys * 12)))

    def compute(query, key, value, key_mask, bias):
        with torch.autocast(device_type=q.device.type, enabled=False):
            logits = torch.matmul(
                query.float().transpose(-2, -3),
                key.float().transpose(-2, -3).transpose(-2, -1),
            ) / math.sqrt(head_dim)
            logits = logits + bias.float().unsqueeze(1)
            valid = key_mask.to(dtype=torch.bool)
            logits = logits.masked_fill(~valid[:, :, None, None, :], float("-inf"))
            has_keys = valid.any(dim=-1)[:, :, None, None, None]
            safe_logits = torch.where(has_keys, logits, torch.zeros_like(logits))
            probabilities = torch.softmax(safe_logits, dim=-1)
            probabilities = torch.where(has_keys, probabilities, torch.zeros_like(probabilities))
            output = torch.matmul(probabilities, value.float().transpose(-2, -3))
            lse = torch.logsumexp(safe_logits, dim=-1, keepdim=True)
            lse = torch.where(has_keys, lse, torch.full_like(lse, float("-inf")))
            return output.transpose(-2, -3).to(query.dtype), lse.transpose(-2, -3)

    outputs, statistics = [], []
    if not differentiable:
        output = torch.empty_like(q)
        lse = torch.empty(batch, rows, queries, heads, 1, dtype=torch.float32, device=q.device)
    for start in range(0, rows, chunk):
        stop = min(rows, start + chunk)
        inputs = (q[:, start:stop], k[:, start:stop], v[:, start:stop],
                  mask[:, start:stop], pair_bias)
        if differentiable:
            from torch.utils.checkpoint import checkpoint

            local_output, local_lse = checkpoint(compute, *inputs, use_reentrant=False,
                                                  preserve_rng_state=False)
            outputs.append(local_output)
            statistics.append(local_lse)
        else:
            local_output, local_lse = compute(*inputs)
            output[:, start:stop].copy_(local_output)
            lse[:, start:stop].copy_(local_lse)
    if differentiable:
        output, lse = torch.cat(outputs, dim=1), torch.cat(statistics, dim=1)
    return BioIRAttentionBlock(output=output, lse=lse)


_CONVERGED_PRO_LSE_FALLBACKS = 0


def _bioir_triangle_attention_block_canonical(
    q,
    k,
    v,
    mask,
    pair_bias,
) -> BioIRAttentionBlock:
    """Launch CuTeDSL from already-canonical contiguous BioIR tensors."""

    import torch

    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("BioIR CuTeDSL requires square, equal-shape Q/K/V")
    if q.ndim != 5 or not all(t.is_contiguous() for t in (q, k, v)):
        raise ValueError("canonical BioIR Q/K/V must be contiguous [B,I,J,H,D]")
    if not (q.dtype == k.dtype == v.dtype):
        raise TypeError("canonical BioIR Q/K/V must have the same dtype")
    if q.dtype not in (torch.float16, torch.bfloat16) or pair_bias.dtype != q.dtype:
        # CuTe's direct ABI interprets bias with the QKV element type. A
        # mixed-bias launch may return NaN rather than reject the contract.
        # Preserve FP32 bias arithmetic; do not silently downcast the bias.
        return _torch_attention_block_canonical(q, k, v, mask, pair_bias)
    from opendde_kernel.integrations.converged_runner import current_plan

    plan = current_plan()
    if plan is not None and plan.backend == "bioir" and plan.cc == (12, 0):
        # BioIR 0.2.1 has no SM120 config for the adapter's direct CuTe LSE
        # ABI. The whole-module BioIR delegates remain enabled. Only this
        # compatibility boundary uses the reviewed bounded FP32 LSE fallback.
        global _CONVERGED_PRO_LSE_FALLBACKS
        if _CONVERGED_PRO_LSE_FALLBACKS == 0:
            import atexit

            atexit.register(lambda: print(
                "CONVERGED_PRO_BIOIR_LSE_FALLBACKS=" + str(_CONVERGED_PRO_LSE_FALLBACKS)))
        _CONVERGED_PRO_LSE_FALLBACKS += 1
        return _torch_attention_block_canonical(q, k, v, mask, pair_bias)
    batch, rows, queries, heads, head_dim = q.shape
    actual_s_kv = (mask > 0.5).sum(dim=-1, dtype=torch.int32).detach()
    lse = torch.empty(
        batch * rows,
        queries,
        heads,
        1,
        dtype=torch.float32,
        device=q.device,
    )
    from bionemo_ir._torch.attention_backend import (
        TriangleAttentionCuTeLeftMaskMetadata,
    )

    metadata = TriangleAttentionCuTeLeftMaskMetadata()
    metadata.qkv_packed = False
    rounded_scale = os.environ.get("LIFERNEL_BIOIR_ROUNDED_QUERY_SCALE", "0")
    if rounded_scale not in {"0", "1"}:
        raise ValueError("LIFERNEL_BIOIR_ROUNDED_QUERY_SCALE must be 0 or 1")
    if rounded_scale == "1":
        # OpenDDE scales Q in BF16 before QK, whereas BioIR's normal contract
        # applies the mathematical scale inside CuTe.  Keep the identical
        # executable/dataflow but make that rounding point explicit.  This is
        # an opt-in numerical experiment until the real E2E seed gate passes.
        backend = _backend("CuTeDSL", heads, head_dim)
        required = ("_prepare_launch_inputs", "_get_executable")
        if not all(hasattr(backend, name) for name in required):
            raise RuntimeError(
                "installed BioIR lacks the rounded-query compatibility ABI"
            )
        from bionemo_ir._torch.attention_backend.triangle_attention.cutedsl import (
            _LOG2_E,
        )
        from bionemo_ir._torch.utils.kernel import launch_compiled_kernel

        q_scaled = q / math.sqrt(head_dim)
        launch = backend._prepare_launch_inputs(
            q_scaled,
            k,
            v,
            actual_s_kv,
            pair_bias,
            False,
            None,
            lse,
        )
        executable = backend._get_executable(
            launch.variant,
            launch.ct_dtype,
            launch.align_elems,
            1.0,
            launch.i_dim,
        )
        launch_compiled_kernel(
            executable,
            launch.q,
            launch.k,
            launch.v,
            launch.bias,
            launch.actual_s_kv,
            launch.output,
            launch.lse,
            _LOG2_E,
            1.0,
            launch.i_dim,
        )
        output_shape = (batch, rows, queries, heads, launch.variant.head_dim)
        return BioIRAttentionBlock(
            output=launch.output.view(output_shape)[..., :head_dim],
            lse=launch.lse.view(batch, rows, queries, heads, 1),
        )
    output = _backend("CuTeDSL", heads, head_dim).forward(
        q,
        k,
        v,
        biases=[actual_s_kv, pair_bias],
        metadata=metadata,
        output_lse=lse,
    )
    return BioIRAttentionBlock(
        output=output,
        lse=lse.view(batch, rows, queries, heads, 1),
    )


def _bioir_rectangular_triangle_attention_block_canonical(
    q,
    k,
    v,
    mask,
    pair_bias,
) -> BioIRAttentionBlock:
    """Use BioIR's rectangular Pairwise CuTe ABI for triangle rows.

    Pairwise CuTe supports distinct query/key widths and a multiplicity whose
    batches share one pair-bias matrix. Triangle Attention's independent I
    rows match that contract. This adapter is valid only when every row in a
    batch has the same prefix-mask length.
    """

    import torch

    if q.ndim != 5 or k.ndim != 5 or v.ndim != 5:
        raise ValueError("rectangular BioIR Q/K/V must be [B,I,S,H,D]")
    if k.shape != v.shape:
        raise ValueError("rectangular BioIR K/V must have identical shapes")
    if q.shape[:2] != k.shape[:2] or q.shape[-2:] != k.shape[-2:]:
        raise ValueError("rectangular BioIR Q/K may differ only in sequence width")
    if not all(t.is_contiguous() for t in (q, k, v)):
        raise ValueError("rectangular BioIR Q/K/V must be contiguous")
    batch, rows, queries, heads, head_dim = q.shape
    keys = k.shape[-3]
    if mask.shape != (batch, rows, keys):
        raise ValueError("rectangular BioIR mask must be [B,I,Sk]")
    if pair_bias.shape != (batch, heads, queries, keys):
        raise ValueError("rectangular BioIR pair bias must be [B,H,Sq,Sk]")
    if not (q.dtype == k.dtype == v.dtype):
        raise TypeError("rectangular BioIR Q/K/V must have the same dtype")
    if q.dtype not in (torch.float16, torch.bfloat16) or pair_bias.dtype != q.dtype:
        return _torch_attention_block_canonical(q, k, v, mask, pair_bias)
    row_lengths = (mask > 0.5).sum(dim=-1, dtype=torch.int32)
    batch_lengths = row_lengths[:, :1]
    if not bool(torch.equal(row_lengths, batch_lengths.expand_as(row_lengths))):
        raise ValueError(
            "BioIR Pairwise multiplicity requires one prefix length per batch"
        )

    from bionemo_ir._torch.attention_backend import (
        PairwiseAttentionCuTeLeftMaskMetadata,
    )

    metadata = PairwiseAttentionCuTeLeftMaskMetadata()
    metadata.kv_packed = False
    lse = torch.empty(
        batch * rows,
        queries,
        heads,
        1,
        dtype=torch.float32,
        device=q.device,
    )
    output = _pairwise_backend("CuTeDSL", heads, head_dim).forward(
        q.flatten(0, 1),
        k.flatten(0, 1),
        v.flatten(0, 1),
        biases=[batch_lengths.reshape(batch), pair_bias],
        metadata=metadata,
        output_lse=lse,
    )
    return BioIRAttentionBlock(
        output=output.view(batch, rows, queries, heads, head_dim),
        lse=lse.view(batch, rows, queries, heads, 1),
    )


def bioir_triangle_attention_block(
    query,
    key,
    value,
    mask,
    triangle_bias,
    *,
    mask_is_left_aligned: bool,
) -> BioIRAttentionBlock:
    """Run one forward-only BioIR block and expose mergeable LSE state.

    This is the primitive required by a OpenDDE-Kernel-owned arbitrary-P Ring.  It
    intentionally rejects autograd rather than silently detaching a training
    graph: BioIR's public CuTeDSL Triangle Attention API currently provides a
    forward kernel only.
    """

    import torch

    q, k, v, mask, pair_bias, _ = _canonical_inputs(
        query, key, value, mask, triangle_bias
    )
    if _is_differentiable_call(q, k, v, pair_bias):
        raise RuntimeError(
            "BioIR CuTeDSL block is forward-only; use the differentiable SDPA "
            "path until a OpenDDE-Kernel backward kernel is available"
        )
    if not mask_is_left_aligned:
        raise ValueError("BioIR CuTeDSL block requires a left-aligned prefix mask")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("BioIR CuTeDSL block supports FP16/BF16 projections")

    return _bioir_triangle_attention_block_canonical(
        q, k, v, mask.contiguous(), pair_bias.contiguous()
    )


def projected_triangle_attention(
    query,
    key,
    value,
    mask,
    triangle_bias,
    inf: float,
    *,
    numerical_mode: NumericalMode,
    mask_is_left_aligned: bool,
):
    """Execute a projected Triangle Attention core through BioIR.

    Training and compatibility mode use BioIR's differentiable SDPA backend.
    No-grad BF16/FP16 fast mode may use the CuTeDSL left-mask kernel when the
    caller explicitly guarantees a prefix mask.  This separation prevents a
    forward-only kernel from silently breaking autograd.
    """

    import torch

    numerical_mode = NumericalMode(numerical_mode)
    differentiable = _is_differentiable_call(
        query, key, value, triangle_bias
    )
    # Select the engine before canonicalising layouts.  The self-hosted SM80
    # member natively accepts OpenDDE-Kernel's projected [I,H,S,D] representation;
    # inference can therefore skip the four large layout copies that the
    # generic BioIR ABI requires.
    engine_key = (
        "LIFERNEL_TRAINING_FORWARD_ENGINE"
        if differentiable
        else "LIFERNEL_INFERENCE_FORWARD_ENGINE"
    )
    forward_engine = os.environ.get(engine_key, "bioir").strip().lower()
    if forward_engine not in {"bioir", "native", "two-pass"}:
        raise ValueError(
            f"{engine_key} must be 'bioir', 'native', or 'two-pass'"
        )
    from opendde_kernel.ops.flashpairformer_attention import (
        flashpairformer_available,
        flashpairformer_requested,
    )

    # The member is selected per device (sm80 vendored / sm90 Gluon); a device
    # without a member keeps the canonical two-pass route below.
    flashpairformer_wanted = flashpairformer_requested() and flashpairformer_available(
        query.device
    )
    direct_flashpairformer_sm80 = (
        not differentiable
        and forward_engine == "two-pass"
        and flashpairformer_wanted
        and os.environ.get("LIFERNEL_FLASHPAIRFORMER_PROJECTED_LAYOUT", "1") == "1"
        and numerical_mode in (NumericalMode.CANONICAL, NumericalMode.FAST)
        and mask_is_left_aligned
        and query.ndim == 4
        and key.shape == query.shape
        and value.shape == query.shape
        and query.dtype is torch.bfloat16
        and triangle_bias.ndim >= 3
        and query.shape[1] == triangle_bias.shape[-3]
        and query.shape[-2] == key.shape[-2]
        and query.shape[-1] == 32
    )
    if direct_flashpairformer_sm80:
        from opendde_kernel.ops.flashpairformer_attention import (
            flashpairformer_attention_projected,
        )

        return flashpairformer_attention_projected(
            query,
            key,
            value,
            mask,
            triangle_bias,
        )
    q, k, v, mask, pair_bias, restore = _canonical_inputs(
        query, key, value, mask, triangle_bias
    )
    # OpenDDE's public inference runner uses ``torch.no_grad`` rather than
    # OpenDDE-Kernel's private inference context.  Engine selection must therefore
    # follow the actual derivative contract of this call.  Conversely,
    # checkpoint's no-grad first pass still carries requires-grad tensors, so
    # ``differentiable`` keeps both checkpoint passes on the training engine.
    two_pass_derivative_available = True
    if forward_engine == "two-pass" and differentiable:
        from opendde_kernel.ops.flash_pair_bias_backward import (
            flash_pair_bias_available,
        )

        two_pass_derivative_available = flash_pair_bias_available()
    flashpairformer_sm80 = (
        forward_engine == "two-pass"
        and flashpairformer_wanted
        and numerical_mode in (NumericalMode.CANONICAL, NumericalMode.FAST)
        and mask_is_left_aligned
        and q.dtype is torch.bfloat16
        and q.shape[0] == 1
        and q.shape[2] == k.shape[2]
        and q.shape[-1] == 32
        and two_pass_derivative_available
    )
    if (
        os.environ.get("LIFERNEL_FLASHPAIRFORMER_SM80_STRICT", "0") == "1"
        and flashpairformer_requested()
        and not flashpairformer_sm80
    ):
        raise RuntimeError(
            "FlashPairformer was requested but its projected-input "
            "contract was not met: "
            f"member_available={flashpairformer_available(query.device)}, "
            f"engine={forward_engine}, mode={numerical_mode.value}, "
            f"left_aligned={mask_is_left_aligned}, dtype={q.dtype}, "
            f"shape={tuple(q.shape)}, differentiable={differentiable}, "
            f"derivative_available={two_pass_derivative_available}"
        )
    if flashpairformer_sm80:
        from opendde_kernel.ops.flashpairformer_attention import (
            flashpairformer_attention,
        )

        output = flashpairformer_attention(
            q,
            k,
            v,
            mask.to(dtype=torch.bool).contiguous(),
            pair_bias.contiguous(),
            save_backward_state=differentiable,
        )
        return restore(output)
    if (
        forward_engine == "two-pass"
        and numerical_mode in (NumericalMode.CANONICAL, NumericalMode.FAST)
        and mask_is_left_aligned
        and q.dtype is torch.bfloat16
        and q.shape[-1] == 32
        and two_pass_derivative_available
    ):
        from opendde_kernel.ops.two_pass_attention import (
            two_pass_attention_split,
            two_pass_attention_training,
        )

        lengths = (mask > 0.5).sum(
            dim=-1, dtype=torch.int32
        ).contiguous()
        if differentiable:
            output = two_pass_attention_training(
                q,
                k,
                v,
                pair_bias.contiguous(),
                lengths,
                query_scale=1.0 / math.sqrt(q.shape[-1]),
            )
        else:
            output = two_pass_attention_split(
                q,
                k,
                v,
                pair_bias.contiguous(),
                lengths,
                query_scale=1.0 / math.sqrt(q.shape[-1]),
                block_n=32,
            )
        return restore(output)
    if (
        forward_engine == "native"
        and numerical_mode in (NumericalMode.CANONICAL, NumericalMode.FAST)
        and mask_is_left_aligned
        and q.dtype is torch.bfloat16
        and q.shape[0] == 1
        and q.shape[-1] == 32
        and 0 < q.shape[2] <= 16384
        and 32 <= k.shape[2] <= 2048
        and q.shape[1] * q.shape[3] <= 65535
    ):
        from opendde_kernel.ops.native_triangle_attention import (
            native_triangle_attention_canonical,
        )

        output = native_triangle_attention_canonical(
            q,
            k,
            v,
            mask.contiguous(),
            pair_bias.contiguous(),
            save_backward_state=differentiable,
        )
        return restore(output)
    if forward_engine in {"native", "two-pass"}:
        # The public self-hosted contract never changes backend families just
        # because a dtype, head width, or mask shape misses a tuned kernel.
        # Preserve correctness through the Torch reference and leave the
        # unsupported geometry visible to capability/performance reporting.
        return restore(
            _torch_projected_attention_canonical(
                q, k, v, mask, pair_bias, inf
            )
        )
    use_cute_inference = (
        not differentiable
        and numerical_mode is NumericalMode.FAST
        and mask_is_left_aligned
        and q.dtype in (torch.float16, torch.bfloat16)
    )
    use_cute_training = (
        differentiable
        and numerical_mode in (NumericalMode.CANONICAL, NumericalMode.FAST)
        and mask_is_left_aligned
        and q.dtype in (torch.float16, torch.bfloat16)
        and os.environ.get("LIFERNEL_BIOIR_LOCAL_TRAINING_CUTE", "1") == "1"
    )

    heads, head_dim = q.shape[-2:]
    if use_cute_training:
        # Reuse the same CuTe forward and output/LSE-consistent derivative as
        # the distributed Ring path.  This is the bounded-memory default;
        # setting LIFERNEL_BIOIR_LOCAL_TRAINING_CUTE=0 retains the previous
        # differentiable SDPA route as an explicit compatibility diagnostic.
        from opendde_kernel.distributed.bioir_ring import (
            _bioir_attention_with_consistent_backward,
        )

        output = _bioir_attention_with_consistent_backward(
            q,
            k,
            v,
            mask.contiguous(),
            pair_bias.contiguous(),
        )
    elif use_cute_inference:
        # Call the canonical block primitive so local and future Ring paths
        # exercise the same kernel and mask contract.
        block = bioir_triangle_attention_block(
            query,
            key,
            value,
            mask,
            triangle_bias,
            mask_is_left_aligned=mask_is_left_aligned,
        )
        output = block.output
    else:
        mask_bias = (float(inf) * (mask.to(dtype=q.dtype) - 1))[..., None, None, :]
        output = _backend("SDPA", heads, head_dim).forward(
            q.flatten(-2),
            k.flatten(-2),
            v.flatten(-2),
            biases=[mask_bias, pair_bias],
        )
    return restore(output)
