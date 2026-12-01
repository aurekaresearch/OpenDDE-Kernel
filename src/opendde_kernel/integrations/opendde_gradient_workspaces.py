"""Bounded FP32 affine-gradient reductions for distributed replay."""

from __future__ import annotations

from typing import Any


def layer_norm_parameter_gradients(
    activation: Any,
    gradient: Any,
    eps: float,
    *,
    workspace_bytes: int = 256 * 2**20,
    full_path_limit_bytes: int = 1024 * 2**20,
):
    """Compute FP32 dWeight/dBias without full-pair FP32 temporaries.

    Each LayerNorm row is independent. Only the final affine-gradient sum is
    tiled; no dInput formula or parameter ownership/collective changes. Keep
    the old reduction on small tensors. Narrow views avoid a hidden full copy
    for noncontiguous captures. Four FP32 tile buffers are budgeted, including
    conversion/normalization/product lifetimes.
    """
    import torch
    import torch.nn.functional as functional

    if activation.shape != gradient.shape or activation.ndim < 1:
        raise ValueError("LayerNorm affine replay requires matching channel-last tensors")
    channels = activation.shape[-1]
    if channels < 1 or workspace_bytes < 1 or full_path_limit_bytes < 0:
        raise ValueError("Invalid LayerNorm affine replay workspace")

    def reduce_part(a, g):
        normalized = functional.layer_norm(a.float(), (channels,), eps=eps)
        g32 = g.float()
        weight = g32 * normalized
        axes = tuple(range(g.ndim - 1))
        if axes:
            return weight.sum(dim=axes), g32.sum(dim=axes)
        return weight, g32

    if activation.numel() * 16 <= full_path_limit_bytes:
        return reduce_part(activation, gradient)
    max_elements = max(channels, workspace_bytes // 16)

    def chunks(a, g):
        if a.numel() <= max_elements:
            yield a, g
            return
        axis = next(i for i, size in enumerate(a.shape[:-1]) if size > 1)
        stride_elements = a.numel() // a.shape[axis]
        width = max(1, max_elements // stride_elements)
        for start in range(0, a.shape[axis], width):
            count = min(width, a.shape[axis] - start)
            yield from chunks(a.narrow(axis, start, count), g.narrow(axis, start, count))

    weight = torch.zeros(channels, device=activation.device, dtype=torch.float32)
    bias = torch.zeros_like(weight)
    for a, g in chunks(activation, gradient):
        dw, db = reduce_part(a, g)
        weight.add_(dw)
        bias.add_(db)
    return weight, bias
