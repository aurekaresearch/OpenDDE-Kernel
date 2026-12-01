"""OpenDDE-Kernel-owned fused Triangle Attention forward/backward core."""

from __future__ import annotations

import math
from functools import lru_cache

from opendde_kernel.ops.cuda_library import load_cuda_library


def _validate(query, key, value, mask, pair_bias) -> None:
    import torch

    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("native Triangle Attention expects Q/K/V [outer,H,S,D]")
    if key.shape != value.shape:
        raise ValueError("native Triangle Attention K/V shapes differ")
    if query.shape[:2] != key.shape[:2] or query.shape[-1] != key.shape[-1]:
        raise ValueError("native Triangle Attention Q/K batch, heads, or D differ")
    if query.dtype is not torch.bfloat16 or key.dtype is not query.dtype:
        raise TypeError("native Triangle Attention initial release is BF16")
    if value.dtype is not query.dtype or pair_bias.dtype is not query.dtype:
        raise TypeError("native Triangle Attention V and pair bias must be BF16")
    if mask.dtype is not torch.bool or mask.shape != (query.shape[0], key.shape[2]):
        raise ValueError("native Triangle Attention mask must be bool [outer,K]")
    if pair_bias.shape != (query.shape[1], query.shape[2], key.shape[2]):
        raise ValueError("native Triangle Attention bias must be [H,Q,K]")
    if query.shape[-1] != 32:
        raise ValueError("native Triangle Attention requires head dimension 32")
    if not (0 < query.shape[2] <= 16384 and 32 <= key.shape[2] <= 2048):
        raise ValueError(
            "native Triangle Attention requires 1<=Q<=16384 and 32<=K<=2048"
        )
    if query.shape[0] * query.shape[1] > 65535:
        raise ValueError(
            "native Triangle Attention requires outer*heads<=65535"
        )
    if not all(t.is_cuda and t.device == query.device for t in (key, value, mask, pair_bias)):
        raise ValueError("native Triangle Attention inputs must share one CUDA device")


def _forward_operator(query, key, value, mask, pair_bias, *, strategy: int, save_lse: bool):
    import torch

    load_cuda_library()
    query_scaled = query / math.sqrt(query.shape[-1])
    mask_bias = torch.where(
        mask[:, None, None, :],
        query.new_zeros(()),
        query.new_full((), -1.0e9),
    )
    return torch.ops.lifernel_native_triangle.forward(
        query_scaled.contiguous(),
        key.contiguous(),
        value.contiguous(),
        mask_bias,
        pair_bias.contiguous(),
        strategy,
        save_lse,
    )


class _NativeTriangleAttentionMethods:
    @staticmethod
    def forward(ctx, query, key, value, mask, pair_bias, strategy):
        output, lse = _forward_operator(
            query,
            key,
            value,
            mask,
            pair_bias,
            strategy=int(strategy),
            save_lse=True,
        )
        ctx.scale = 1.0 / math.sqrt(query.shape[-1])
        ctx.save_for_backward(query, key, value, pair_bias, mask, output, lse)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        import torch

        if torch.is_grad_enabled():
            raise RuntimeError("native Triangle Attention supports first-order gradients only")
        query, key, value, pair_bias, mask, output, lse = ctx.saved_tensors
        from opendde_kernel.ops.bioir_backward import bioir_attention_backward_dual_mainloop

        query_grad, key_grad, value_grad, bias_grad = (
            bioir_attention_backward_dual_mainloop(
                query,
                key,
                value,
                pair_bias.float(),
                mask,
                lse,
                output,
                grad_output.contiguous(),
                ctx.scale,
            )
        )
        return (
            query_grad,
            key_grad,
            value_grad,
            None,
            bias_grad.to(dtype=pair_bias.dtype),
            None,
        )


@lru_cache(maxsize=1)
def _autograd_function():
    import torch

    class _NativeTriangleAttention(torch.autograd.Function):
        forward = staticmethod(_NativeTriangleAttentionMethods.forward)
        backward = staticmethod(_NativeTriangleAttentionMethods.backward)

    return _NativeTriangleAttention


def native_triangle_attention(
    query,
    key,
    value,
    mask,
    pair_bias,
    *,
    strategy: int = 2,
    save_backward_state: bool = True,
):
    """Run OpenDDE-Kernel's BF16 fused core in training or state-free inference mode.

    Inputs use ``[outer, heads, sequence, head_dim]``.  The current initial
    release supports D=32 and left-aligned masks, matching OpenDDE's Triangle
    Attention core.  ``save_backward_state=False`` returns a plain forward
    tensor and never retains Q/K/V/output/LSE for autograd.
    """

    _validate(query, key, value, mask, pair_bias)
    if strategy not in (0, 1, 2, 3):
        raise ValueError("native Triangle Attention strategy must be 0, 1, 2, or 3")
    if save_backward_state:
        return _autograd_function().apply(
            query, key, value, mask, pair_bias, strategy
        )
    import torch

    from opendde_kernel.execution_mode import explicit_inference_mode

    # This is a real state-free contract, not merely a custom operator without
    # a registered derivative.  In particular, scaling Q must not leave a
    # Python autograd edge that retains the input when callers forget no_grad.
    with explicit_inference_mode(), torch.no_grad():
        output, _ = _forward_operator(
            query,
            key,
            value,
            mask,
            pair_bias,
            strategy=strategy,
            save_lse=False,
        )
    return output


def native_triangle_attention_canonical(
    query,
    key,
    value,
    mask,
    pair_bias,
    *,
    strategy: int = 2,
    save_backward_state: bool = True,
):
    """Run the native core on canonical ``[1,I,S,H,D]`` OpenDDE tensors.

    The first training release deliberately accepts one real model batch: the
    Triangle rows remain the kernel's independent ``outer`` dimension and all
    rows share the model's ``[H,Q,K]`` pair bias without materializing a copy.
    """

    import torch

    if query.ndim != 5 or key.ndim != 5 or value.ndim != 5:
        raise ValueError("canonical native Triangle Attention expects rank-5 Q/K/V")
    if query.shape[0] != 1 or key.shape[0] != 1 or value.shape[0] != 1:
        raise ValueError("the initial native Triangle Attention release requires B=1")
    if mask.shape[:2] != query.shape[:2] or mask.shape[-1] != key.shape[2]:
        raise ValueError("canonical native Triangle Attention mask must be [1,I,K]")
    if pair_bias.shape != (1, query.shape[3], query.shape[2], key.shape[2]):
        raise ValueError("canonical native Triangle Attention bias must be [1,H,Q,K]")
    q = query[0].permute(0, 2, 1, 3).contiguous()
    k = key[0].permute(0, 2, 1, 3).contiguous()
    v = value[0].permute(0, 2, 1, 3).contiguous()
    output = native_triangle_attention(
        q,
        k,
        v,
        mask[0].to(dtype=torch.bool),
        pair_bias[0],
        strategy=strategy,
        save_backward_state=save_backward_state,
    )
    return output.permute(0, 2, 1, 3).unsqueeze(0).contiguous()


def native_triangle_attention_forward_state_canonical(
    query,
    key,
    value,
    mask,
    pair_bias,
    *,
    strategy: int = 2,
):
    """Return forward output and LSE for OpenDDE-Kernel-owned Ring/autograd bridges."""

    import torch

    if query.ndim != 5 or query.shape[0] != 1:
        raise ValueError("native forward state requires canonical [1,I,S,H,D]")
    q = query[0].permute(0, 2, 1, 3).contiguous()
    k = key[0].permute(0, 2, 1, 3).contiguous()
    v = value[0].permute(0, 2, 1, 3).contiguous()
    output, lse = _forward_operator(
        q,
        k,
        v,
        mask[0].to(dtype=torch.bool),
        pair_bias[0],
        strategy=strategy,
        save_lse=True,
    )
    return (
        output.permute(0, 2, 1, 3).unsqueeze(0).contiguous(),
        lse.permute(0, 2, 1).unsqueeze(0).unsqueeze(-1).contiguous(),
    )
