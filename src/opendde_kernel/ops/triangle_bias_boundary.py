"""Fast P=1 training boundary for Triangle-Attention pair bias.

OpenDDE's normalized pair state fans out to Q/K/V/gate and pair-bias
projection.  Keeping the latter inside an explicit autograd boundary lets its
head-major gradient be materialized once in GEMM-friendly row-major order and
then merged with the other normalized-state gradients before one native
LayerNorm derivative.  Forward arithmetic remains the original Torch
LayerNorm and BF16 linear projection.
"""

from __future__ import annotations

import torch


class _TriangleBiasBoundary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, norm_weight, norm_bias, projection_weight, eps):
        if source.ndim not in (3, 4) or not source.is_contiguous():
            raise ValueError(
                "Triangle bias boundary requires contiguous [..., I, J, C]"
            )
        weight_compute = norm_weight.to(dtype=source.dtype)
        bias_compute = norm_bias.to(dtype=source.dtype)
        with torch.autocast(device_type=source.device.type, enabled=False):
            normalized, mean, rstd = torch.native_layer_norm(
                source,
                (source.shape[-1],),
                weight_compute,
                bias_compute,
                float(eps),
            )
            projection = torch.nn.functional.linear(
                normalized,
                projection_weight.to(dtype=normalized.dtype),
            )
        # The attention consumer expects [..., 1, H, I, J].  A contiguous
        # head-major output also gives backward one canonical row-major view.
        triangle_bias = projection.movedim(-1, -3).contiguous().unsqueeze(-4)
        ctx.save_for_backward(
            source,
            norm_weight,
            norm_bias,
            weight_compute,
            bias_compute,
            mean,
            rstd,
            normalized,
            projection_weight,
        )
        ctx.norm_weight_dtype = norm_weight.dtype
        ctx.norm_bias_dtype = norm_bias.dtype
        return normalized, triangle_bias

    @staticmethod
    def backward(ctx, grad_normalized, grad_triangle_bias):
        (
            source,
            norm_weight,
            norm_bias,
            weight_compute,
            bias_compute,
            mean,
            rstd,
            normalized,
            projection_weight,
        ) = ctx.saved_tensors
        del norm_weight, norm_bias
        grad_projected = grad_triangle_bias.squeeze(-4).movedim(-3, -1)
        rows = source.numel() // source.shape[-1]
        grad_2d = grad_projected.reshape(rows, projection_weight.shape[0])
        normalized_2d = normalized.reshape(rows, source.shape[-1])
        projection_compute = projection_weight.to(dtype=source.dtype)
        grad_from_bias = torch.nn.functional.linear(
            grad_2d, projection_compute.t()
        ).reshape_as(source)
        combined_grad = grad_normalized + grad_from_bias
        grad_projection_weight = torch.matmul(
            grad_2d.transpose(0, 1), normalized_2d
        )
        grad_source, grad_norm_weight, grad_norm_bias = (
            torch.ops.aten.native_layer_norm_backward.default(
                combined_grad,
                source,
                (source.shape[-1],),
                mean,
                rstd,
                weight_compute,
                bias_compute,
                (True, True, True),
            )
        )
        return (
            grad_source,
            grad_norm_weight.to(ctx.norm_weight_dtype),
            grad_norm_bias.to(ctx.norm_bias_dtype),
            grad_projection_weight.to(projection_weight.dtype),
            None,
        )


def triangle_bias_with_normalized(
    source,
    norm_weight,
    norm_bias,
    projection_weight,
    eps,
):
    """Return normalized pair state and broadcastable head-major bias."""

    return _TriangleBiasBoundary.apply(
        source,
        norm_weight,
        norm_bias,
        projection_weight,
        float(eps),
    )
