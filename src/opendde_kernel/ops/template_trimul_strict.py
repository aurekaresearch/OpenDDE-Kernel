# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
"""Explicit candidate member: source-ordered BF16 template TriMul.

Component evidence is not whole-template/E2E qualification. The affine cuEq
installer selects this member only when explicitly requested; default is off.
"""
from __future__ import annotations

from typing import Any

import torch

_LINEARS = ("linear_a_g", "linear_b_g", "linear_a_p", "linear_b_p", "linear_z", "linear_g")


def _consumer_types():
    from opendde.model.triangular.layers import OpenfoldLinear, OpenFoldLayerNorm
    from opendde.model.triangular.triangular import (
        BaseTriangleMultiplicativeUpdate, TriangleMultiplicationIncoming, TriangleMultiplicationOutgoing,
    )
    return OpenfoldLinear, OpenFoldLayerNorm, BaseTriangleMultiplicativeUpdate, (TriangleMultiplicationOutgoing, TriangleMultiplicationIncoming)


def _metadata(tensor: Any) -> tuple:
    # Arbitrary same-storage .data writes that bypass _version are outside the
    # contract, as in the shared cache. No tensor content hash/sync is added.
    return (id(tensor), tensor.data_ptr(), tensor.untyped_storage().data_ptr(), tensor._version,
            tensor.device, tensor.dtype, tensor.shape, tensor.stride(), tensor.storage_offset())


def _parameter_signature(module: Any) -> tuple:
    # Keep strong refs together with this key in the member; id reuse cannot
    # make a replacement parameter look like an old cache entry.
    return tuple((name, _metadata(parameter)) for name, parameter in module.named_parameters())


def _native_norm_forward_owned(norm: Any, norm_type: Any) -> bool:
    if "forward" not in norm.__dict__:
        return True
    owned = norm.__dict__["forward"]
    from .row_layer_norm import _ROW_LN_WRAPPER_TOKEN

    function = getattr(owned, "__func__", None)
    original = getattr(function, "_opendde_row_ln_original", None)
    return (getattr(owned, "__self__", None) is norm
            and getattr(function, "_opendde_row_ln_token", None) is _ROW_LN_WRAPPER_TOKEN
            and getattr(function, "_opendde_row_ln_function", None) is function
            and getattr(function, "_opendde_row_ln_round_affine", False) is True
            and getattr(original, "__self__", None) is norm
            and getattr(original, "__func__", None) is norm_type.forward)


def strict_decline_reason(module: Any, z: Any, mask: Any) -> str | None:
    if module.training or torch.is_grad_enabled() or any(child.training for child in module.modules()):
        return "training_or_grad"
    # Direct native forwards/fused children bypass nn.Module.__call__. Global
    # observation hooks must retain the original consumer execution contract.
    hook_state = torch.nn.modules.module
    if (getattr(hook_state, "_global_forward_hooks", None)
            or getattr(hook_state, "_global_forward_pre_hooks", None)):
        return "global_forward_hooks"
    if any(child._forward_hooks or child._forward_pre_hooks for child in module.modules()):
        return "forward_hooks"
    if (not isinstance(z, torch.Tensor) or not z.is_cuda or z.dtype != torch.bfloat16
            or z.ndim != 3 or z.shape[0] != z.shape[1] or not z.shape[0]
            or z.shape[-1] != 64 or not z.is_contiguous()):
        return "input_layout_dtype"
    if module.c_z != 64 or module.c_hidden != 64:
        return "width"
    if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return "autocast"
    linear_type, norm_type, base_type, classes = _consumer_types()
    if type(module) not in classes:
        return "module_class"
    if (type(module.sigmoid) is not torch.nn.Sigmoid or "forward" in module.sigmoid.__dict__
            or getattr(module._combine_projections, "__func__", None) is not base_type._combine_projections):
        return "source_operations"
    for norm in (module.layer_norm_in, module.layer_norm_out):
        if (type(norm) is not norm_type or norm.eps != 1e-5 or norm.c_in != (64,)
                or not _native_norm_forward_owned(norm, norm_type)):
            return "normalization"
        for tensor in (norm.weight, norm.bias):
            if (not isinstance(tensor, torch.nn.Parameter) or tensor.device != z.device
                    or tensor.dtype not in (torch.float32, torch.bfloat16) or tensor.shape != (64,)
                    or not tensor.is_contiguous()):
                return "affine"
    for name in _LINEARS:
        layer = getattr(module, name)
        if (type(layer) is not linear_type or layer.bias is not None or layer.precision is not None
                or "forward" in layer.__dict__ or not isinstance(layer.weight, torch.nn.Parameter)
                or layer.weight.device != z.device or layer.weight.dtype not in (torch.float32, torch.bfloat16)
                or layer.weight.shape != (64, 64) or not layer.weight.is_contiguous()):
            return "projection"
    if mask is not None and (not isinstance(mask, torch.Tensor) or mask.shape != z.shape[:-1]
                             or mask.device != z.device or mask.dtype not in (torch.bfloat16, torch.bool)
                             or not mask.is_contiguous()):
        return "mask"
    try:
        from . import template_trimul_strict_epilogue  # noqa: F401
    except ImportError:
        return "triton_unavailable"
    return None


class StrictTemplateTriMulMember:
    """Per-instance packed-weight owner; no teacher data or parameter mutation."""

    def __init__(self, module: Any):
        self.module = module
        self.signature = None
        self.parameters: tuple = ()
        self.packed = None
        self.builds = 0

    def _packed_weights(self):
        signature = _parameter_signature(self.module)
        if signature != self.signature:
            # Build before replacing references so errors leave the old owner
            # intact. No tensor values are hashed and no device sync is used.
            packed = torch.cat([getattr(self.module, name).weight.detach() for name in _LINEARS[:4]], 0)
            self.parameters = tuple(self.module.parameters())
            self.packed, self.signature = packed, signature
            self.builds += 1
        return self.packed

    def __call__(self, z, mask=None):
        # The installer has already checked eligibility; keep direct callers
        # fail-closed as well, without silently changing to whole-block Torch.
        reason = strict_decline_reason(self.module, z, mask)
        if reason is not None:
            raise ValueError("strict template TriMul declined: " + reason)
        return self._run_eligible(z, mask)

    def _run_eligible(self, z, mask=None):
        """Internal entry for the installer immediately after the same guard."""
        import triton
        from .template_trimul_strict_epilogue import gate_output, gate_pack

        module = self.module
        _, norm_type, base_type, _ = _consumer_types()
        if mask is None:
            mask = z.new_ones(z.shape[:-1])
        x = norm_type.forward(module.layer_norm_in, z)
        packed = torch.nn.functional.linear(x, self._packed_weights())
        n, width = z.shape[0], 64
        rows = n * n
        a = torch.empty((width, 1, n, n), device=z.device, dtype=z.dtype)
        b = torch.empty_like(a)
        gate_pack[(triton.cdiv(rows * width, 512),)](
            packed, mask, a, b, rows, width, 512, num_warps=4, enable_fp_fusion=False)
        del packed
        update = base_type._combine_projections(module, a.permute(1, 2, 3, 0)[0], b.permute(1, 2, 3, 0)[0])
        del a, b
        update = norm_type.forward(module.layer_norm_out, update)
        projected = torch.nn.functional.linear(update, module.linear_z.weight)
        del update
        logits = torch.nn.functional.linear(x, module.linear_g.weight)
        del x
        output = torch.empty_like(projected)
        gate_output[(triton.cdiv(output.numel(), 512),)](
            projected, logits, output, output.numel(), 512, num_warps=4, enable_fp_fusion=False)
        del projected, logits
        return output
