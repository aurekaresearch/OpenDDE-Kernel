"""OpenDDE-Kernel-owned LayerNorm for a logical BIJD view in physical BDIJ storage."""

from __future__ import annotations

import types

import torch

from opendde_kernel.ops.cuda_library import load_cuda_library


_CHANNEL_MAJOR_HITS = 0


class _ChannelMajorLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor, weight, bias, eps):
        load_cuda_library()
        output, mean, rstd = torch.ops.lifernel.channel_major_layer_norm_forward(
            input_tensor, weight, bias, float(eps)
        )
        ctx.save_for_backward(input_tensor, weight, mean, rstd)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input_tensor, weight, mean, rstd = ctx.saved_tensors
        grad_input, grad_weight, grad_bias = (
            torch.ops.lifernel.channel_major_layer_norm_backward(
                grad_output.contiguous(), input_tensor, weight, mean, rstd
            )
        )
        return grad_input, grad_weight, grad_bias, None


def channel_major_layer_norm(input_tensor, weight, bias, eps):
    """Consume the accepted packed-TriMul layout without an N²C copy.

    Callers must fall back for ordinary contiguous tensors.  This narrow
    contract keeps the original Torch P=1 path unchanged unless the Fast
    adapter has already selected packed TriMul storage.
    """

    rows = input_tensor.shape[-3] * input_tensor.shape[-2]
    if not (
        input_tensor.dtype is torch.bfloat16
        and input_tensor.is_cuda
        and input_tensor.ndim == 4
        and input_tensor.stride(-2) == 1
        and input_tensor.stride(-1) == rows
    ):
        return torch.nn.functional.layer_norm(
            input_tensor,
            (input_tensor.shape[-1],),
            weight.to(dtype=input_tensor.dtype),
            bias.to(dtype=input_tensor.dtype),
            float(eps),
        )
    global _CHANNEL_MAJOR_HITS
    _CHANNEL_MAJOR_HITS += 1
    return _ChannelMajorLayerNorm.apply(
        input_tensor, weight, bias, float(eps)
    )


def install_channel_major_layer_norms(model):
    """Install the layout-aware product path on one prepared model instance.

    OpenDDE's CP block owns its local LayerNorm modules and can bypass the
    single-GPU Triangle-Multiplication injection boundary.  This instance-
    local wrapper lets the same operator compose with that existing CP graph;
    it performs no communication and falls back for every ordinary layout.
    """

    patched = []
    for module in model.modules():
        is_torch_layer_norm = isinstance(module, torch.nn.LayerNorm)
        is_opendde_layer_norm = (
            module.__class__.__name__ == "OpenFoldLayerNorm"
            and hasattr(module, "c_in")
            and hasattr(module, "eps")
        )
        if not (is_torch_layer_norm or is_opendde_layer_norm):
            continue
        normalized_shape = (
            module.normalized_shape
            if is_torch_layer_norm
            else module.c_in
        )
        if len(normalized_shape) != 1:
            continue
        had_instance_forward = "forward" in module.__dict__
        previous_instance_forward = module.__dict__.get("forward")
        original = module.forward

        def forward(module_self, input_tensor, _original=original):
            if (
                input_tensor.dtype is torch.bfloat16
                and input_tensor.is_cuda
                and input_tensor.ndim == 4
                and input_tensor.stride(-2) == 1
                and input_tensor.stride(-1)
                == input_tensor.shape[-3] * input_tensor.shape[-2]
            ):
                return channel_major_layer_norm(
                    input_tensor,
                    module_self.weight,
                    module_self.bias,
                    module_self.eps,
                )
            return _original(input_tensor)

        module.forward = types.MethodType(forward, module)
        patched.append(
            (module, had_instance_forward, previous_instance_forward)
        )
    return patched


def restore_channel_major_layer_norms(patched) -> None:
    for module, had_instance_forward, previous_instance_forward in patched:
        if had_instance_forward:
            module.forward = previous_instance_forward
        else:
            module.__dict__.pop("forward", None)


def channel_major_layer_norm_hits() -> int:
    return _CHANNEL_MAJOR_HITS
