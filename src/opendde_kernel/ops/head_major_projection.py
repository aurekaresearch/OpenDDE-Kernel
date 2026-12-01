"""Optional OpenDDE-Kernel-owned direct-layout BioIR projections."""

from __future__ import annotations

import os
import warnings
from collections import OrderedDict
from pathlib import Path

_LOADED_LIBRARIES: set[str] = set()
_PACKED_QKV: OrderedDict[tuple, object] = OrderedDict()
_PACKED_QKV_LIMIT = 256
_USABLE_LIBRARIES: dict[str, bool] = {}
_REPORTED_UNUSABLE_LIBRARIES: set[str] = set()


def _projection_library_path() -> Path:
    legacy = os.environ.get("LIFERNEL_BIOIR_QKV_LIBRARY")
    if legacy:
        return Path(legacy).expanduser()
    configured = os.environ.get("LIFERNEL_CUDA_LIBRARY")
    if configured:
        return Path(configured).expanduser().with_name(
            "lifernel_head_major_projection.so"
        )
    return (
        Path(__file__).resolve().parents[1]
        / "lib/lifernel_head_major_projection.so"
    )


def direct_bioir_qkv_enabled() -> bool:
    """Return whether the packaged or legacy projection artifact is available."""

    return _projection_library_path().is_file()


def direct_bioir_qkv_usable() -> bool:
    """Return whether the optional projection loads in this exact runtime.

    Native artifacts are tied to the PyTorch/CUDA C++ ABI.  A mismatched
    optional projection must not take down the portable OpenDDE-Kernel Attention/CP
    path; the ordinary projection boundary remains selected instead.  Release
    validation can set ``LIFERNEL_STRICT_NATIVE_PROJECTION=1`` to fail closed.
    """

    path = _projection_library_path()
    if not path.is_file():
        return False
    resolved = str(path.resolve())
    cached = _USABLE_LIBRARIES.get(resolved)
    if cached is not None:
        return cached
    try:
        _load_library()
    except RuntimeError as error:
        if os.environ.get("LIFERNEL_STRICT_NATIVE_PROJECTION", "0") == "1":
            raise
        _USABLE_LIBRARIES[resolved] = False
        if resolved not in _REPORTED_UNUSABLE_LIBRARIES:
            warnings.warn(
                f"OpenDDE-Kernel disabled the optional head-major projection: {error}. "
                "Attention/CP remains active with its portable projection.",
                RuntimeWarning,
                stacklevel=2,
            )
            _REPORTED_UNUSABLE_LIBRARIES.add(resolved)
        return False
    _USABLE_LIBRARIES[resolved] = True
    return True


def _load_library():
    from opendde_kernel.ops.cuda_library import load_torch_library_checked

    path = str(_projection_library_path().resolve())
    if path not in _LOADED_LIBRARIES:
        load_torch_library_checked(
            Path(path), component="head-major projection"
        )
        _LOADED_LIBRARIES.add(path)


def _packed_qkv_weight(q_weight, k_weight, v_weight, *, heads: int, head_dim: int):
    import torch

    weights = (q_weight, k_weight, v_weight)
    key = tuple(
        (
            value.device.type,
            value.device.index,
            value.dtype,
            tuple(value.shape),
            value.untyped_storage().data_ptr(),
            value._version,
        )
        for value in weights
    ) + (heads, head_dim)
    packed = _PACKED_QKV.get(key)
    if packed is None:
        channels = int(q_weight.shape[-1])
        packed = torch.stack(weights).reshape(3, heads, head_dim, channels)
        packed = packed.to(torch.bfloat16).contiguous()
        _PACKED_QKV[key] = packed
        if len(_PACKED_QKV) > _PACKED_QKV_LIMIT:
            _PACKED_QKV.popitem(last=False)
    else:
        _PACKED_QKV.move_to_end(key)
    return packed


def project_bioir_qkv_weights(
    normalized,
    q_weight,
    k_weight,
    v_weight,
    *,
    heads: int,
    head_dim: int,
):
    """Project local rows directly to contiguous ``[3,B,Q,H,D]`` BF16."""

    import torch

    _load_library()
    grouped_weight = _packed_qkv_weight(
        q_weight, k_weight, v_weight, heads=heads, head_dim=head_dim
    )
    return torch.ops.lifernel_head_major_projection.project_wide_bioir_qkv_bf16(
        normalized.to(torch.bfloat16).contiguous(), grouped_weight
    )


def project_bioir_qkv_weights_training(
    normalized,
    q_weight,
    k_weight,
    v_weight,
    *,
    heads: int,
    head_dim: int,
):
    """Direct-layout Q/K/V projection with a OpenDDE-Kernel-owned derivative.

    The CUDA forward is the already validated single wide CUTLASS GEMM that
    writes ``[3, B, Q, H, D]`` directly.  Its output is bit-identical to the
    three BF16 projection values on the accepted A800 geometries.  Backward
    deliberately keeps three independent weight-gradient GEMMs and combines
    the three input-gradient contributions in a fixed Q -> K -> V order.  This
    avoids making the optional BioIR forward responsible for projection
    training semantics and leaves each model parameter visible to autograd.

    This is a research path until the complete Triangle training gate passes;
    it is not selected merely because the shared library is installed.
    """

    import torch

    if normalized.ndim != 3:
        raise ValueError("training direct QKV expects [batch, query, channels]")
    if normalized.dtype is not torch.bfloat16:
        raise ValueError("training direct QKV currently requires BF16 input")

    class _DirectBioIRQKV(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, qw, kw, vw):
            _load_library()
            # Do not use the inference cache here: a cached concatenation
            # would retain stale parameter values or an autograd graph across
            # optimizer steps.  Packing is a small parameter-only copy and is
            # excluded later only if a versioned training cache is proven safe.
            grouped = torch.stack((qw, kw, vw)).reshape(
                3, heads, head_dim, value.shape[-1]
            )
            grouped = grouped.to(torch.bfloat16).contiguous()
            output = torch.ops.lifernel_head_major_projection.project_wide_bioir_qkv_bf16(
                value.contiguous(), grouped
            )
            ctx.save_for_backward(value, qw, kw, vw)
            return output

        @staticmethod
        def backward(ctx, grad_output):
            value, qw, kw, vw = ctx.saved_tensors
            if os.environ.get("LIFERNEL_DEBUG_TRAINING_QKV_STRIDES", "0") == "1":
                print(
                    "LIFERNEL_TRAINING_QKV_GRAD",
                    tuple(grad_output.shape), tuple(grad_output.stride()),
                    [
                        (tuple(item.stride()), item.is_contiguous())
                        for item in grad_output.unbind(0)
                    ],
                    flush=True,
                )
            rows = value.numel() // value.shape[-1]
            channels = value.shape[-1]
            width = heads * head_dim
            value_2d = value.reshape(rows, channels)
            # Do not materialize one [3,B,Q,H,D] contiguous gradient.  In the
            # complete Triangle graph each group is independently dense after
            # undoing the head transpose, while the leading group stack can
            # carry a non-dense autograd stride.  Copying the whole stack here
            # adds an O(3*N^2*C) HBM round trip and erased the forward gain.
            grad_groups = tuple(
                grad.reshape(rows, width)
                for grad in grad_output.unbind(0)
            )
            weights = (qw, kw, vw)

            input_parts = []
            weight_grads = []
            # Explicit BF16 GEMMs preserve the same public dtype boundary as
            # the three original Linear derivatives.  Keep their parameter
            # reductions independent; only dInput is reduced in a declared,
            # reproducible order.
            with torch.autocast(device_type=value.device.type, enabled=False):
                for grad, weight in zip(grad_groups, weights):
                    grad = grad.to(torch.bfloat16)
                    weight_bf16 = weight.to(torch.bfloat16)
                    input_parts.append(torch.mm(grad, weight_bf16))
                    weight_grads.append(torch.mm(grad.transpose(0, 1), value_2d))
                # The frozen public graph's autograd engine reduces the K/V
                # contributions first, then adds Q.  This association is
                # observably different in BF16 from ``(Q + K) + V``.
                grad_input = input_parts[0] + (input_parts[1] + input_parts[2])

            return (
                grad_input.reshape_as(value).to(value.dtype),
                weight_grads[0].to(qw.dtype),
                weight_grads[1].to(kw.dtype),
                weight_grads[2].to(vw.dtype),
            )

    return _DirectBioIRQKV.apply(normalized, q_weight, k_weight, v_weight)


def project_bioir_qkvg_weights_training(
    normalized,
    q_weight,
    k_weight,
    v_weight,
    gate_weight,
    *,
    heads: int,
    head_dim: int,
):
    """Direct-layout Q/K/V/G projection with fixed public gradient order.

    This research operator extends the validated wide projection to the gate
    branch.  It removes one full input read and one independent gate GEMM while
    returning four ordinary autograd outputs, so the Attention core and output
    projection remain unchanged.  Parameter gradients stay independent; only
    the four input-gradient contributions are associated explicitly.
    """

    import torch

    if normalized.ndim != 3:
        raise ValueError("training direct QKVG expects [batch, query, channels]")
    if normalized.dtype is not torch.bfloat16:
        raise ValueError("training direct QKVG currently requires BF16 input")

    class _DirectBioIRQKVG(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, qw, kw, vw, gw):
            _load_library()
            grouped = torch.stack((qw, kw, vw, gw)).reshape(
                4, heads, head_dim, value.shape[-1]
            )
            grouped = grouped.to(torch.bfloat16).contiguous()
            output = torch.ops.lifernel_head_major_projection.project_wide_bioir_bf16(
                value.contiguous(), grouped
            )
            ctx.save_for_backward(value, qw, kw, vw, gw)
            return tuple(output.unbind(0))

        @staticmethod
        def backward(ctx, dq, dk, dv, dg):
            value, qw, kw, vw, gw = ctx.saved_tensors
            rows = value.numel() // value.shape[-1]
            channels = value.shape[-1]
            width = heads * head_dim
            value_2d = value.reshape(rows, channels)
            grads = tuple(
                grad.reshape(rows, width).to(torch.bfloat16)
                for grad in (dq, dk, dv, dg)
            )
            weights = tuple(
                weight.to(torch.bfloat16) for weight in (qw, kw, vw, gw)
            )
            with torch.autocast(device_type=value.device.type, enabled=False):
                if os.environ.get(
                    "LIFERNEL_RESEARCH_TRAINING_QKVG_PACKED_INPUT_GRAD", "0"
                ) == "1":
                    # One wide contraction replaces four same-input GEMMs and
                    # three full [rows, channels] additions.  Parameter
                    # gradients remain independent below: this experiment
                    # changes only the normalized-input accumulation boundary,
                    # so any numerical movement can be attributed to that
                    # association instead of being mixed with weight-gradient
                    # reduction changes.
                    grad_input = torch.mm(
                        torch.cat(grads, dim=-1),
                        torch.cat(weights, dim=0),
                    )
                else:
                    input_parts = [
                        torch.mm(grad, weight)
                        for grad, weight in zip(grads, weights)
                    ]
                    grad_input = input_parts[0] + (
                        input_parts[1] + (input_parts[2] + input_parts[3])
                    )
                weight_grads = [
                    torch.mm(grad.transpose(0, 1), value_2d)
                    for grad in grads
                ]
            return (
                grad_input.reshape_as(value).to(value.dtype),
                weight_grads[0].to(qw.dtype),
                weight_grads[1].to(kw.dtype),
                weight_grads[2].to(vw.dtype),
                weight_grads[3].to(gw.dtype),
            )

    return _DirectBioIRQKVG.apply(
        normalized, q_weight, k_weight, v_weight, gate_weight
    )


def project_torch_qkvg_weights_training_packed_input(
    normalized,
    q_weight,
    k_weight,
    v_weight,
    gate_weight,
):
    """Keep four public projections but pack only their input derivative.

    This is the clean control for the training large-boundary hypothesis.  The
    forward intentionally retains four ordinary ``linear`` calls and their
    tensor layouts; only dNormalized is produced by one wide contraction.
    Each parameter gradient remains an independent GEMM.  It therefore avoids
    charging the input-gradient idea for the direct-layout CUTLASS projection
    cost measured by :func:`project_bioir_qkvg_weights_training`.
    """

    import torch
    import torch.nn.functional as F

    if normalized.ndim != 3:
        raise ValueError("training Torch QKVG expects [batch, query, channels]")

    class _TorchQKVGWithPackedInputGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, qw, kw, vw, gw):
            outputs = tuple(F.linear(value, weight) for weight in (qw, kw, vw, gw))
            ctx.save_for_backward(value, qw, kw, vw, gw)
            return outputs

        @staticmethod
        def backward(ctx, dq, dk, dv, dg):
            value, qw, kw, vw, gw = ctx.saved_tensors
            rows = value.numel() // value.shape[-1]
            channels = value.shape[-1]
            width = qw.shape[0]
            value_2d = value.reshape(rows, channels)
            grads = tuple(
                grad.reshape(rows, width).to(torch.bfloat16)
                for grad in (dq, dk, dv, dg)
            )
            weights = tuple(
                weight.to(torch.bfloat16) for weight in (qw, kw, vw, gw)
            )
            with torch.autocast(device_type=value.device.type, enabled=False):
                grad_input = torch.mm(
                    torch.cat(grads, dim=-1),
                    torch.cat(weights, dim=0),
                )
                weight_grads = tuple(
                    torch.mm(grad.transpose(0, 1), value_2d)
                    for grad in grads
                )
            return (
                grad_input.reshape_as(value).to(value.dtype),
                weight_grads[0].to(qw.dtype),
                weight_grads[1].to(kw.dtype),
                weight_grads[2].to(vw.dtype),
                weight_grads[3].to(gw.dtype),
            )

    return _TorchQKVGWithPackedInputGrad.apply(
        normalized, q_weight, k_weight, v_weight, gate_weight
    )


def project_bioir_qkv(normalized, weights, *, heads: int, head_dim: int):
    return project_bioir_qkv_weights(
        normalized,
        weights.q_weight,
        weights.k_weight,
        weights.v_weight,
        heads=heads,
        head_dim=head_dim,
    )
