# SPDX-License-Identifier: Apache-2.0
# The compatibility operation order is derived from public OpenDDE v1.1.1;
# provenance is recorded in docs/SOURCE_MANIFEST.md.
"""PyTorch reference for Triangle Multiplicative Update."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Callable

import torch
import torch.nn.functional as F


def _permute_final_dims(tensor: torch.Tensor, order: tuple[int, ...]) -> torch.Tensor:
    leading = tuple(range(tensor.ndim - len(order)))
    final = tuple(tensor.ndim - len(order) + index for index in order)
    return tensor.permute(leading + final)


def _autocast_disabled(device_type: str):
    if device_type in {"cuda", "cpu"}:
        return torch.autocast(device_type=device_type, enabled=False)
    return nullcontext()


def _linear(input_tensor: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Match the common OpenFold convention: BF16 inputs use BF16 weights and
    # no implicit FP32 cast inside the linear call.
    if input_tensor.dtype is torch.bfloat16:
        with _autocast_disabled(input_tensor.device.type):
            return F.linear(input_tensor, weight.to(dtype=input_tensor.dtype))
    return F.linear(input_tensor, weight)


def _layer_norm(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if input_tensor.dtype is torch.bfloat16:
        if input_tensor.is_cuda and not torch.is_grad_enabled():
            # inference: the row LayerNorm kernel (same fp32 statistics and rounding points as F.layer_norm, bf16-ulp class;
            # 4.7x faster than torch's one-block-per-row kernel on the pair tensor; LIFERNEL_FAST_LAYERNORM=0 keeps F.layer_norm)
            from opendde_kernel.ops.row_layer_norm import admits, layer_norm_rows

            if admits(input_tensor):
                return layer_norm_rows(input_tensor, weight.to(dtype=input_tensor.dtype), bias.to(dtype=input_tensor.dtype), eps)
        with _autocast_disabled(input_tensor.device.type):
            return F.layer_norm(
                input_tensor,
                (input_tensor.shape[-1],),
                weight.to(dtype=input_tensor.dtype),
                bias.to(dtype=input_tensor.dtype),
                eps,
            )
    return F.layer_norm(
        input_tensor,
        (input_tensor.shape[-1],),
        weight,
        bias,
        eps,
    )


def _combine_projections(
    a: torch.Tensor,
    b: torch.Tensor,
    direction: str,
) -> torch.Tensor:
    if direction == "outgoing":
        a = _permute_final_dims(a, (2, 0, 1))
        b = _permute_final_dims(b, (2, 1, 0))
    elif direction == "incoming":
        a = _permute_final_dims(a, (2, 1, 0))
        b = _permute_final_dims(b, (2, 0, 1))
    else:
        raise ValueError("direction must be 'outgoing' or 'incoming'")
    return _permute_final_dims(torch.matmul(a, b), (1, 2, 0))


def _gate_projected_update(
    update: torch.Tensor, gate: torch.Tensor, *, fresh_linear_output: bool
) -> torch.Tensor:
    if (
        fresh_linear_output
        and not torch.is_grad_enabled()
        and update._base is None
        and not update.requires_grad
        and update.shape == gate.shape
        and torch.result_type(update, gate) == update.dtype
    ):
        # The internal F.linear owns this fresh, non-view output. No caller
        # or injected output producer can retain an alias. Preserve multiply
        # dtype/rounding while avoiding another N*N*C inference allocation.
        return update.mul_(gate)
    return update * gate


def triangle_multiplicative_update_torch(
    x: torch.Tensor,
    *,
    direction: str,
    mask: torch.Tensor | None,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_a_weight: torch.Tensor,
    g_a_weight: torch.Tensor,
    p_b_weight: torch.Tensor,
    g_b_weight: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    g_out_weight: torch.Tensor,
    eps: float = 1e-5,
    _pair_gate_impl: Callable | None = None,
    _masked_gate_impl: Callable | None = None,
    _masked_gate_b_impl: Callable | None = None,
    _sigmoid_multiply_impl: Callable | None = None,
    _projection_layout_impl: Callable | None = None,
    _projected_pair_impl: Callable | None = None,
    _projection_linear_factory: Callable | None = None,
    _input_projection_impl: Callable | None = None,
    _input_branches_impl: Callable | None = None,
    _input_contraction_impl: Callable | None = None,
    _combine_impl: Callable | None = None,
    _output_branches_impl: Callable | None = None,
    _layer_norm_impl: Callable | None = None,
) -> torch.Tensor:
    """Functional reference with no parameter or global-state ownership."""

    if direction not in {"outgoing", "incoming"}:
        raise ValueError("direction must be 'outgoing' or 'incoming'")
    if x.ndim < 3 or x.shape[-3] != x.shape[-2]:
        raise ValueError("x must have shape [..., N, N, C]")
    projection_weights = (p_a_weight, g_a_weight, p_b_weight, g_b_weight)
    if any(weight.ndim != 2 for weight in projection_weights):
        raise ValueError("input projection weights must be matrices")
    if len({tuple(weight.shape) for weight in projection_weights}) != 1:
        raise ValueError("a/b projection and gate weights must have equal shapes")
    if p_a_weight.shape[1] != x.shape[-1]:
        raise ValueError("input projection width must match x's channel dimension")
    if mask is None:
        mask = x.new_ones(x.shape[:-1])
    if mask.shape != x.shape[:-1]:
        raise ValueError("mask must match x without its channel dimension")

    layer_norm = _layer_norm_impl or _layer_norm
    normalized = layer_norm(x, norm_in_weight, norm_in_bias, eps)
    project = (
        _projection_linear_factory(normalized)
        if _projection_linear_factory is not None
        else lambda weight: _linear(normalized, weight)
    )
    expanded_mask = mask.unsqueeze(-1)
    projections_are_packed = False
    if _input_contraction_impl is not None:
        update = _input_contraction_impl(
            normalized,
            expanded_mask,
            g_a_weight,
            p_a_weight,
            g_b_weight,
            p_b_weight,
        )
    else:
        if _input_projection_impl is not None:
            gate_a, projection_a, gate_b, projection_b = _input_projection_impl(
                normalized,
                g_a_weight,
                p_a_weight,
                g_b_weight,
                p_b_weight,
            )
            if _pair_gate_impl is None:
                a = expanded_mask * gate_a
                a = a * projection_a
                b = expanded_mask * gate_b
                b = b * projection_b
            else:
                a, b = _pair_gate_impl(
                    expanded_mask,
                    gate_a,
                    projection_a,
                    gate_b,
                    projection_b,
                )
            del gate_a, projection_a, gate_b, projection_b
        elif _input_branches_impl is not None:
            a, b = _input_branches_impl(
                normalized,
                expanded_mask,
                g_a_weight,
                p_a_weight,
                g_b_weight,
                p_b_weight,
            )
        elif _projected_pair_impl is not None and not torch.is_grad_enabled():
            projection_input = normalized
            if (
                torch.is_autocast_enabled()
                and torch.get_autocast_dtype("cuda") is torch.bfloat16
                and normalized.dtype is torch.float32
            ):
                # Native autocast converts this same N^2*C tensor independently
                # before every Linear.  Materialize the identical BF16 values once
                # and reuse them without changing any GEMM shape or reduction.
                projection_input = normalized.to(dtype=torch.bfloat16)
                del normalized
            a, b = _projected_pair_impl(
                projection_input, mask,
                g_a_weight, p_a_weight, g_b_weight, p_b_weight,
                direction,
            )
            projections_are_packed = True
        elif _masked_gate_impl is not None and not torch.is_grad_enabled():
            a = _masked_gate_impl(
                expanded_mask,
                torch.sigmoid(_linear(normalized, g_a_weight)),
                _linear(normalized, p_a_weight),
            )
            b = (_masked_gate_b_impl or _masked_gate_impl)(
                expanded_mask,
                torch.sigmoid(_linear(normalized, g_b_weight)),
                _linear(normalized, p_b_weight),
            )
        elif _pair_gate_impl is None:
            a = expanded_mask * torch.sigmoid(project(g_a_weight))
            a = a * project(p_a_weight)
            b = expanded_mask * torch.sigmoid(project(g_b_weight))
            b = b * project(p_b_weight)
        else:
            gate_a = torch.sigmoid(project(g_a_weight))
            projection_a = project(p_a_weight)
            gate_b = torch.sigmoid(project(g_b_weight))
            projection_b = project(p_b_weight)
            a, b = _pair_gate_impl(
                expanded_mask,
                gate_a,
                projection_a,
                gate_b,
                projection_b,
            )
            del gate_a, projection_a, gate_b, projection_b

        if _projection_layout_impl is not None and not projections_are_packed:
            a, b = _projection_layout_impl(a, b, direction)

        # The pinned public P1 only promotes this contraction for FP16 autocast;
        # BF16 autocast deliberately keeps the original matmul launch and rounding.
        fp16_autocast = (
            torch.is_autocast_enabled()
            and torch.get_autocast_dtype("cuda") is torch.float16
        )
        if fp16_autocast:
            a_std = a.std()
            b_std = b.std()
            if a_std != 0.0 and b_std != 0.0:
                a = a / a.std()
                b = b / b.std()
            with _autocast_disabled(x.device.type):
                update = _combine_projections(a.float(), b.float(), direction)
        else:
            update = (
                _combine_impl(a, b)
                if _combine_impl is not None
                else _combine_projections(a, b, direction)
            )

    gate_input = projection_input if projections_are_packed else normalized
    if _output_branches_impl is not None:
        update, gate_logits = _output_branches_impl(
            update,
            gate_input,
            norm_out_weight,
            norm_out_bias,
            p_out_weight,
            g_out_weight,
            eps,
        )
    else:
        update = layer_norm(update, norm_out_weight, norm_out_bias, eps)
        update = _linear(update, p_out_weight)
        gate_logits = (
            project(g_out_weight) if _projection_linear_factory is not None
            else _linear(gate_input, g_out_weight)
        )
    if _sigmoid_multiply_impl is not None:
        return _sigmoid_multiply_impl(update, gate_logits)
    gate = torch.sigmoid(gate_logits)
    return _gate_projected_update(
        update, gate, fresh_linear_output=_output_branches_impl is None
    )
