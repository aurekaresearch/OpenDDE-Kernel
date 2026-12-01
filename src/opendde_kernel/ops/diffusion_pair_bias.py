"""Shared pair-bias projection for diffusion transformer layers.

The pair representation is identical for every token-transformer layer.  A
naive implementation repeats LayerNorm and launches one projection per layer.
This primitive normalizes once, folds each layer's scale into its projection
weight, and executes one large GEMM.  It is composed from differentiable Torch
operators deliberately: inference and training use the same forward math and
autograd supplies a first correct backward before a native epilogue replaces
the remaining layout work.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def diffusion_pair_bias_projection(
    pair: torch.Tensor,
    projection_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    pair_is_normalized: bool = False,
) -> torch.Tensor:
    """Project all diffusion-layer pair biases with one normalization/GEMM.

    Args:
        pair: ``[..., Q, K, D]`` pair representation.
        projection_weight: ``[L, H, D]`` per-layer/head weights.
        norm_weight: ``[L, D]`` scale-only LayerNorm weights.
        eps: LayerNorm epsilon shared by all layers.
        pair_is_normalized: skip the shared scale-free normalization when the
            caller already produced that exact boundary.

    Returns:
        A view-compatible tensor ``[L, H, ..., Q, K]``.  Selecting one layer
        produces ``[H, ..., Q, K]`` without copying.
    """

    if pair.ndim < 3:
        raise ValueError("pair must have shape [..., Q, K, D]")
    if projection_weight.ndim != 3:
        raise ValueError("projection_weight must have shape [L, H, D]")
    if norm_weight.ndim != 2:
        raise ValueError("norm_weight must have shape [L, D]")
    layers, heads, channels = projection_weight.shape
    if tuple(norm_weight.shape) != (layers, channels):
        raise ValueError("norm_weight shape must match [L, D]")
    if pair.shape[-1] != channels:
        raise ValueError("pair channels must match projection weights")
    if pair.device != projection_weight.device or pair.device != norm_weight.device:
        raise ValueError("pair and weights must be on the same device")
    if pair.dtype != projection_weight.dtype or pair.dtype != norm_weight.dtype:
        raise ValueError("pair and weights must have the same dtype")

    if pair_is_normalized:
        # ``pair`` is the scale-free normalization emitted by OpenDDE's
        # efficient-fusion boundary.  Apply each layer's scale before GEMM;
        # folding it into the projection changes BF16 rounding.
        layer_scale = norm_weight.float().reshape(
            (layers,) + (1,) * (pair.ndim - 1) + (channels,)
        )
        normalized = (pair.float().unsqueeze(0) * layer_scale).to(pair.dtype)
    else:
        # LayerNorm statistics are identical for all diffusion layers.  Reuse
        # them, but preserve PyTorch's `(x-mean)*rstd*weight -> BF16` boundary
        # exactly before the packed GEMM.  Folding ``weight`` into the GEMM is
        # much faster but produced max_abs=3.125e-2 at crop384.
        # Reuse the differentiable scale-free LayerNorm output.  Rebuilding it
        # from ``native_layer_norm``'s saved mean/rstd happens to reproduce the
        # forward values, but mean/rstd are implementation auxiliaries rather
        # than a public autograd boundary; differentiating through that
        # reconstruction produced an incorrect input gradient on CUDA and CPU.
        scale_free = F.layer_norm(pair, (channels,), weight=None, bias=None, eps=eps)
        layer_scale = norm_weight.float().reshape(
            (layers,) + (1,) * (pair.ndim - 1) + (channels,)
        )
        normalized = (scale_free.float().unsqueeze(0) * layer_scale).to(pair.dtype)
    records = normalized.numel() // channels
    records_per_layer = records // layers
    projected = torch.bmm(
        normalized.reshape(layers, records_per_layer, channels),
        projection_weight.transpose(1, 2),
    )
    return projected.reshape(layers, *pair.shape[:-1], heads).movedim(-1, 1)


def reference_diffusion_pair_bias_projection(
    pair: torch.Tensor,
    projection_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Unfused reference used by correctness and integration gates."""

    outputs = []
    for layer_weight, layer_norm_weight in zip(
        projection_weight, norm_weight, strict=True
    ):
        normalized = F.layer_norm(
            pair,
            (pair.shape[-1],),
            weight=layer_norm_weight,
            bias=None,
            eps=eps,
        )
        output = F.linear(normalized, layer_weight)
        # [..., Q, K, H] -> [H, ..., Q, K]
        output = output.movedim(-1, 0)
        outputs.append(output)
    return torch.stack(outputs, dim=0)
