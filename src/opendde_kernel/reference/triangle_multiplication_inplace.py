# SPDX-License-Identifier: Apache-2.0
"""Bounded-storage inference update with the public chunk/writeback contract.

The half-cache schedule and operation ordering follow public OpenDDE ddfa1df;
see docs/SOURCE_MANIFEST.md. Parameters remain caller-owned. This is not the
non-in-place training algorithm: its projection multiplication order, GEMM
chunks, output dtype and alias behavior are intentionally distinct.
"""

import torch

from opendde_kernel.reference.triangle_multiplication import _layer_norm, _linear


def triangle_multiplicative_update_inplace(
    z, mask, weights, *, direction, chunk_size=256, with_add=True, eps=1e-5,
    projection_epilogue=None, compact_projection_storage=False,
):
    """Overwrite and return z. Inference only; preserve caller-selected chunks."""
    if torch.is_grad_enabled():
        raise RuntimeError("in-place triangle update requires disabled autograd")
    if direction not in ("incoming", "outgoing"):
        raise ValueError("invalid triangle multiplication direction")
    if chunk_size is None or chunk_size <= 0:
        raise ValueError("in-place triangle update needs a positive chunk size")
    if z.ndim < 3 or z.shape[-3] != z.shape[-2]:
        raise ValueError("expected [..., N, N, C] pair tensor")
    if mask is None:
        mask = z.new_ones(z.shape[:-1])
    if mask.shape != z.shape[:-1]:
        raise ValueError("mask shape must match the pair spatial dimensions")
    mask = mask.unsqueeze(-1)
    outgoing = direction == "outgoing"
    n, channels = z.shape[-2], weights.g_a_weight.shape[0]
    half = (n + 1) // 2

    def project(pair, local_mask, first):
        normalized = _layer_norm(pair, weights.norm_in_weight, weights.norm_in_bias, eps)
        wg = weights.g_a_weight if first else weights.g_b_weight
        wp = weights.p_a_weight if first else weights.p_b_weight
        logits = _linear(normalized, wg)
        values = _linear(normalized, wp)
        if projection_epilogue is None:
            logits.sigmoid_()
            logits.mul_(values)
            logits.mul_(local_mask)
        else:
            logits = projection_epilogue(logits, values, local_mask)
        result = logits.movedim(-1, -3)
        return result.transpose(-1, -2) if outgoing != first else result

    # Public storage is FP32 even though autocast projections are BF16. In the
    # compact opt-in path, omit this lossless BF16->FP32->BF16 round trip only.
    # The contiguous contraction input values, strides and GEMM shapes remain
    # identical. FP32 computation and the default reference path are unchanged.
    a_dtype = z.dtype
    if (compact_projection_storage and z.is_cuda and z.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16):
        a_dtype = torch.bfloat16
    a = z.new_zeros((*z.shape[:-3], channels, n, n), dtype=a_dtype)
    for start in range(0, n, chunk_size):
        block = project(z[..., start:start+chunk_size, :, :],
                        mask[..., start:start+chunk_size, :, :], True)
        if outgoing:
            a[..., start:start+chunk_size, :] = block
        else:
            a[..., start:start+chunk_size] = block
        del block

    cache = z[..., :, :half, :].clone(memory_format=torch.contiguous_format)
    rotated = False
    # Splitting at half is numerical as well as a memory-lifetime requirement.
    intervals = [(s, min(chunk_size, half-s)) for s in range(0, half, chunk_size)]
    intervals += [(s, chunk_size) for s in range(half, n, chunk_size)]
    for start, width in intervals:
        if not rotated and start >= half:
            quadrant = cache[..., half:, :, :]
            cache = cache.transpose(-3, -2)[..., :n//2, :, :]
            cache[..., :half, :] = quadrant
            cache[..., half:, :] = z[..., half:, half:, :]
            rotated = True

        if outgoing:
            pair = z[..., start:start+width, :, :].clone()
            local_mask = mask[..., start:start+width, :, :]
            if rotated:
                pair = cache[..., start-half:start-half+width, :, :]
            else:
                pair[..., :half, :] = cache[..., start:start+width, :, :]
        else:
            pair = z[..., :, start:start+width, :]
            local_mask = mask[..., :, start:start+width, :]
        b = project(pair, local_mask, False)
        del pair
        update = torch.matmul(a, b).movedim(-3, -1)
        update = _layer_norm(update, weights.norm_out_weight, weights.norm_out_bias, eps)
        update = _linear(update, weights.p_out_weight)
        destination = z[..., :, start:start+width, :]
        gate = _linear(_layer_norm(destination, weights.norm_in_weight,
                                   weights.norm_in_bias, eps), weights.g_out_weight)
        gate.sigmoid_()
        update.mul_(gate)
        if with_add:
            destination.add_(update)
        else:
            destination.copy_(update)
    return z
