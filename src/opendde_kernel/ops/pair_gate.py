"""Autograd facade for the first OpenDDE-Kernel CUDA fusion primitive."""

from __future__ import annotations

from opendde_kernel.ops.cuda_library import load_cuda_library


_AUTOGRAD_REGISTERED = False


def _register_autograd() -> None:
    global _AUTOGRAD_REGISTERED
    if _AUTOGRAD_REGISTERED:
        return
    import torch

    def setup_context(ctx, inputs, output) -> None:
        del output
        ctx.save_for_backward(*inputs)

    def backward(ctx, grad_a, grad_b):
        mask, gate_a, projection_a, gate_b, projection_b = ctx.saved_tensors
        if (
            not ctx.needs_input_grad[0]
            and not torch.is_grad_enabled()
            and (grad_a.is_contiguous() or grad_a.ndim <= 8)
            and (grad_b.is_contiguous() or grad_b.ndim <= 8)
        ):
            grads = torch.ops.lifernel.pair_gate_backward(
                mask, gate_a, projection_a, gate_b, projection_b, grad_a, grad_b
            )
            return (None, *grads)
        grad_first_a = grad_a * projection_a
        grad_gate_a = (grad_first_a * mask).to(dtype=gate_a.dtype)
        first_a = mask * gate_a
        grad_projection_a = (grad_a * first_a).to(dtype=projection_a.dtype)
        del first_a
        grad_mask_a = None
        if ctx.needs_input_grad[0]:
            grad_mask_a = (
                (grad_first_a * gate_a)
                .sum_to_size(mask.shape)
                .to(dtype=mask.dtype)
            )
        del grad_first_a

        grad_first_b = grad_b * projection_b
        grad_gate_b = (grad_first_b * mask).to(dtype=gate_b.dtype)
        first_b = mask * gate_b
        grad_projection_b = (grad_b * first_b).to(dtype=projection_b.dtype)
        del first_b
        grad_mask = None
        if ctx.needs_input_grad[0]:
            grad_mask_b = (
                (grad_first_b * gate_b)
                .sum_to_size(mask.shape)
                .to(dtype=mask.dtype)
            )
            grad_mask = grad_mask_a + grad_mask_b
        del grad_first_b
        return (
            grad_mask,
            grad_gate_a,
            grad_projection_a,
            grad_gate_b,
            grad_projection_b,
        )

    torch.library.register_autograd(
        "lifernel::pair_gate",
        backward,
        setup_context=setup_context,
    )

    def fake(mask, gate_a, projection_a, gate_b, projection_b):
        del projection_a, projection_b
        dtype = torch.promote_types(mask.dtype, gate_a.dtype)
        return (
            torch.empty_like(gate_a, dtype=dtype),
            torch.empty_like(gate_b, dtype=dtype),
        )

    torch.library.register_fake("lifernel::pair_gate", fake)

    def fake_backward(mask, gate_a, projection_a, gate_b, projection_b, grad_a, grad_b):
        del mask
        return (
            torch.empty_like(grad_a, dtype=gate_a.dtype),
            torch.empty_like(grad_a, dtype=projection_a.dtype),
            torch.empty_like(grad_b, dtype=gate_b.dtype),
            torch.empty_like(grad_b, dtype=projection_b.dtype),
        )

    torch.library.register_fake("lifernel::pair_gate_backward", fake_backward)

    if hasattr(torch.ops.lifernel, "pair_gate_packed"):
        def packed_setup(ctx, inputs, output):
            del output
            ctx.save_for_backward(*inputs[:-1])

        def packed_backward(ctx, grad_a, grad_b):
            return (*backward(ctx, grad_a, grad_b), None)

        def packed_fake(mask, ga, pa, gb, pb, incoming):
            del pa, pb
            dtype = torch.promote_types(mask.dtype, ga.dtype)
            def make(x, swapped):
                strides = list(x.stride())
                strides[-1] = x.shape[-3] * x.shape[-2]
                strides[-2] = x.shape[-3] if swapped else 1
                strides[-3] = 1 if swapped else x.shape[-2]
                return torch.empty_strided(x.shape, strides, dtype=dtype, device=x.device)
            return make(ga, incoming), make(gb, not incoming)

        torch.library.register_autograd(
            "lifernel::pair_gate_packed", packed_backward, setup_context=packed_setup
        )
        torch.library.register_fake("lifernel::pair_gate_packed", packed_fake)

    def masked_backward(ctx, grad):
        mask, gate, projection = ctx.saved_tensors
        grad_first = grad * projection
        grad_gate = (grad_first * mask).to(gate.dtype)
        grad_projection = (grad * (mask * gate)).to(projection.dtype)
        grad_mask = None
        if ctx.needs_input_grad[0]:
            grad_mask = (grad_first * gate).sum_to_size(mask.shape).to(mask.dtype)
        return grad_mask, grad_gate, grad_projection

    torch.library.register_autograd(
        "lifernel::masked_gate", masked_backward, setup_context=setup_context
    )

    def masked_fake(mask, gate, projection):
        del projection
        return torch.empty_like(gate, dtype=torch.promote_types(mask.dtype, gate.dtype))

    torch.library.register_fake("lifernel::masked_gate", masked_fake)
    if hasattr(torch.ops.lifernel, "masked_gate_packed"):
        def masked_packed_backward(ctx, grad):
            return (*masked_backward(ctx, grad), None)

        def masked_packed_fake(mask, gate, projection, swapped):
            return packed_fake(mask, gate, projection, gate, projection, swapped)[0]

        torch.library.register_autograd(
            "lifernel::masked_gate_packed", masked_packed_backward,
            setup_context=packed_setup,
        )
        torch.library.register_fake("lifernel::masked_gate_packed", masked_packed_fake)
    _AUTOGRAD_REGISTERED = True


def pair_gate(
    mask,
    gate_a,
    projection_a,
    gate_b,
    projection_b,
    *,
    library_path=None,
):
    """Fuse two ordered ``(mask * gate) * projection`` chains."""

    import torch

    load_cuda_library(library_path)
    _register_autograd()
    return torch.ops.lifernel.pair_gate(
        mask,
        gate_a,
        projection_a,
        gate_b,
        projection_b,
    )


def masked_gate(mask, gate, projection, *, library_path=None):
    """Fuse one ordered chain; useful for bounded-lifetime inference projections."""
    import torch

    load_cuda_library(library_path)
    _register_autograd()
    return torch.ops.lifernel.masked_gate(mask, gate, projection)


def pair_gate_packed(mask, gate_a, projection_a, gate_b, projection_b, *,
                     incoming=False, library_path=None):
    """Experimental gate with direct contraction-layout writes, logical [..., I, J, C]."""
    import torch
    load_cuda_library(library_path)
    _register_autograd()
    return torch.ops.lifernel.pair_gate_packed(
        mask, gate_a, projection_a, gate_b, projection_b, incoming
    )


def masked_gate_packed(mask, gate, projection, *, swapped=False, library_path=None):
    """One packed branch without retaining or computing the other projection."""
    import torch
    load_cuda_library(library_path)
    _register_autograd()
    return torch.ops.lifernel.masked_gate_packed(mask, gate, projection, swapped)
