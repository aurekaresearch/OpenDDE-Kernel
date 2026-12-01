"""Inference projection/gate epilogues that preserve native GEMM semantics."""

from __future__ import annotations

from opendde_kernel.ops.cuda_library import load_cuda_library


_REGISTERED = False


def _register() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    import torch

    torch.library.register_fake("lifernel::packed_dual_projection")(
        lambda x, packed_weight, mask: torch.empty(
            (x.shape[0], packed_weight.shape[0] // 2),
            device=x.device,
            dtype=torch.promote_types(x.dtype, mask.dtype),
        )
    )
    def layout_fake(x, packed_weight, mask, swapped):
        sizes = list(x.shape)
        sizes[-1] = packed_weight.shape[0] // 2
        spatial = sizes[-3] * sizes[-2]
        strides = [0] * len(sizes)
        strides[-1] = spatial
        strides[-2] = sizes[-3] if swapped else 1
        strides[-3] = 1 if swapped else sizes[-2]
        batch_stride = spatial * sizes[-1]
        for dimension in range(len(sizes) - 4, -1, -1):
            strides[dimension] = batch_stride
            batch_stride *= sizes[dimension]
        return torch.empty_strided(
            sizes,
            strides,
            device=x.device,
            dtype=torch.promote_types(x.dtype, mask.dtype),
        )
    torch.library.register_fake("lifernel::packed_dual_projection_layout")(
        layout_fake
    )
    def dual_layout_fake(
        x, gate_weight, projection_weight, mask, swapped, narrow_bf16_output
    ):
        value = layout_fake(
            x, torch.empty(
                (gate_weight.shape[0] * 2, gate_weight.shape[1]),
                device=gate_weight.device,
                dtype=gate_weight.dtype,
            ), mask, swapped
        )
        return value.to(dtype=x.dtype) if narrow_bf16_output else value

    torch.library.register_fake("lifernel::dual_projection_layout")(
        dual_layout_fake
    )
    _REGISTERED = True


def pack_weights(gate_weight, projection_weight):
    """Create immutable inference packing ``[gate; projection]``."""
    import torch

    return torch.cat((gate_weight, projection_weight), dim=0).contiguous()


def packed_dual_projection(x, packed_weight, mask, *, library_path=None):
    """Run one packed projection and fused FP32/BF16 gate/mask epilogue."""
    load_cuda_library(library_path)
    _register()
    import torch

    if torch.is_grad_enabled() and (x.requires_grad or packed_weight.requires_grad):
        raise RuntimeError("packed dual projection is inference-only")
    return torch.ops.lifernel.packed_dual_projection(x, packed_weight, mask)


def packed_dual_projection_layout(
    x, packed_weight, mask, *, swapped=False, library_path=None
):
    """Also write the channel-major contraction layout without another copy."""
    load_cuda_library(library_path)
    _register()
    import torch

    if torch.is_grad_enabled() and (x.requires_grad or packed_weight.requires_grad):
        raise RuntimeError("packed dual projection layout is inference-only")
    return torch.ops.lifernel.packed_dual_projection_layout(
        x, packed_weight, mask, swapped
    )


def dual_projection_layout(
    x, gate_weight, projection_weight, mask, *, swapped=False,
    narrow_bf16_output=False, library_path=None
):
    """Fuse one native gate/projection pair directly into contraction layout."""
    load_cuda_library(library_path)
    _register()
    import torch

    if torch.is_grad_enabled() and (
        x.requires_grad or gate_weight.requires_grad or projection_weight.requires_grad
    ):
        raise RuntimeError("dual projection layout is inference-only")
    return torch.ops.lifernel.dual_projection_layout(
        x, gate_weight, projection_weight, mask, swapped, narrow_bf16_output
    )
