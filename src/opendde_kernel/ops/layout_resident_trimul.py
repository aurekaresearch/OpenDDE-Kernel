"""Inference-only bridge to OpenDDE-Kernel's bundled FPF TriMul kernel.

Official wheels carry the kernel below ``opendde_kernel._vendor``; users do not
need a second checkout or a ``PYTHONPATH`` edit.  An explicit
``OPEN_DDE_KERNEL_FPF_TRIMUL_SOURCE`` remains available only as a development
override.  Unsupported shapes return ``None`` so the OpenDDE adapter can keep
its source implementation.  Kernel launch failures are deliberately not
swallowed: an asynchronous CUDA error must never be relabelled as a fallback.
"""

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LayoutResidentTriMulStats:
    mode: str = ""
    calls: int = 0
    fallback: int = 0
    import_error: str | None = None
    provider: str | None = None
    actual_source_member: str | None = None
    source_calls: int = 0
    source_declines: dict[str, int] = field(default_factory=dict)


STATS = LayoutResidentTriMulStats()
_MODULES: tuple[Any, Any] | None = None


def _load_modules() -> tuple[Any, Any] | None:
    global _MODULES
    if _MODULES is not None:
        return _MODULES
    source = os.environ.get("OPEN_DDE_KERNEL_FPF_TRIMUL_SOURCE")
    if source:
        resolved = str(Path(source).expanduser().resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
        module_root = "fpf_trimul"
        provider = f"development override: {resolved}"
    else:
        module_root = "opendde_kernel._vendor.fpf_trimul"
        provider = "bundled"
    try:
        kernels = importlib.import_module(f"{module_root}.kernels")
        trimul = importlib.import_module(f"{module_root}.trimul")
    except (ImportError, OSError) as error:
        STATS.import_error = f"{type(error).__name__}: {error}"
        STATS.provider = provider
        return None
    _MODULES = kernels, trimul
    STATS.import_error = None
    STATS.provider = provider
    return _MODULES


def _fpf_mode(mode: str, **extra):
    return lambda: {"mode": mode, **extra}


# The TriMul kernel family: the same FPF stages (LN -> dual gated projection GEMM -> contraction -> LN -> output GEMM + gate)
# in two numerics classes.  ``fast`` (default): planes padded to 16 so the contraction runs cuBLAS's aligned kernels and the
# package's own fp32 two-pass LayerNorm kernels -- one bf16 ulp from cuEq (max |d| 0.016 at |z| ~ 0.4, mean 3e-5).  ``exact``:
# pad-1 planes and the stock cuEq LayerNorm op, bitwise equal to cuEq's fused TriMul, but an odd N runs the contraction on the
# unaligned cuBLAS kernels (H200, C=384 bf16: N=1501 34.0 vs 19.7 ms, N=1204 15.1 vs 12.2 ms, N=495 2.36 vs 2.07 ms).
# ``LIFERNEL_TRIMUL_MEMBER=fpf-exact`` selects the bitwise class; the A'/C' tiles come from the vendored per-architecture table.
from opendde_kernel import arch as _arch

FAMILY = _arch.register_family(_arch.KernelFamily(
    "trimul",
    [
        _arch.Member("fpf-fast", load=_fpf_mode("fast"), supports=_arch.cc_at_least((8, 0), "bf16 tensor cores"), priority=20,
                     numerics="class", note="FPF Triton stages, pad-16 planes"),
        _arch.Member("fpf-exact", load=_fpf_mode("exact"), supports=_arch.cc_at_least((8, 0), "bf16 tensor cores"), priority=10,
                     numerics="bitwise", note="FPF Triton stages, pad-1 planes + stock cuEq LayerNorm"),
        _arch.Member("fpf-source-bf16", load=_fpf_mode("fast", native_math=True),
                     supports=_arch.cc_at_least((8, 0), "bf16 tensor cores"), priority=5,
                     numerics="class", note="opt-in C512 source-ordered BF16 math; E2E qualification pending"),
        # opt-in (LIFERNEL_FP8=1 / LIFERNEL_FP8=trimul): the fast member with the A' / C' dual gated GEMMs on e4m3 tensor cores
        # (per-row activation scales fused into the LayerNorm passes, per-channel weight scales; fp32 accumulation; the bf16
        # contraction and every rounding point unchanged).  Numerics class approx: 3-mantissa-bit operands.  2x the GEMM rate
        # where bf16 tensor throughput binds (H20).
        _arch.Member("fpf-fp8", load=_fpf_mode("fast", fp8=True), supports=_arch.cc_at_least((8, 9), "fp8 tensor cores"), priority=30,
                     numerics="approx", requested=lambda: _arch.fp8_requested("trimul"),
                     note="opt-in (LIFERNEL_FP8): FPF fast stages with e4m3 A'/C' GEMMs"),
    ],
    env="LIFERNEL_TRIMUL_MEMBER",
    description="triangle multiplicative update (c_z == c_hidden, one pair tensor, inference)",
))


def layout_resident_trimul_available() -> bool:
    """Return whether the internal inference kernel can be imported."""

    return _load_modules() is not None


def _parameter_signature(module: Any, compute_dtype: Any, native_math: bool = False) -> tuple[Any, ...]:
    tensors = (
        module.layer_norm_in.weight,
        module.layer_norm_in.bias,
        module.linear_a_p.weight,
        module.linear_b_p.weight,
        module.linear_a_g.weight,
        module.linear_b_g.weight,
        module.layer_norm_out.weight,
        module.layer_norm_out.bias,
        module.linear_z.weight,
        module.linear_g.weight,
    )
    # Version counters detect supported in-place updates; object/storage metadata
    # also detects replacement Parameters and .data storage rebinding. Writes
    # through .data that keep the same storage and bypass _version are unsupported.
    # These are host metadata reads: no device synchronization or tensor hashing.
    return (
        compute_dtype, native_math,
        *((id(value), value.data_ptr(), value.dtype, tuple(value.shape),
           tuple(value.stride()), value.device, getattr(value, "_version", 0), value.storage_offset())
          for value in tensors),
    )


def _packed_weights(module: Any, kernels: Any, compute_dtype: Any, native_math: bool = False) -> Any:
    import torch

    signature = _parameter_signature(module, compute_dtype, native_math)
    cached = getattr(module, "_opendde_kernel_layout_trimul_cache", None)
    if cached is not None and len(cached) == 3 and cached[0] == signature:
        return cached[1]

    def native(value: Any) -> Any:
        value = value.detach()
        return (value.to(torch.bfloat16) if native_math else value).contiguous()

    def compute(value: Any) -> Any:
        return value.detach().to(dtype=compute_dtype).contiguous()

    packed = kernels.pack_weights(
        native(module.layer_norm_in.weight),
        native(module.layer_norm_in.bias),
        compute(torch.cat((module.linear_a_p.weight, module.linear_b_p.weight))),
        compute(torch.cat((module.linear_a_g.weight, module.linear_b_g.weight))),
        native(module.layer_norm_out.weight),
        native(module.layer_norm_out.bias),
        compute(module.linear_z.weight),
        compute(module.linear_g.weight),
    )
    source_parameters = (module.layer_norm_in.weight, module.layer_norm_in.bias,
                         module.linear_a_p.weight, module.linear_b_p.weight,
                         module.linear_a_g.weight, module.linear_b_g.weight,
                         module.layer_norm_out.weight, module.layer_norm_out.bias,
                         module.linear_z.weight, module.linear_g.weight)
    module._opendde_kernel_layout_trimul_cache = (signature, packed, source_parameters)
    return packed


def _source_math_decline(module, z, mask, compute_dtype, config):
    import torch
    try:
        from opendde.model.triangular.layers import OpenfoldLinear, OpenFoldLayerNorm
        from opendde.model.triangular.triangular import (
            BaseTriangleMultiplicativeUpdate, TriangleMultiplicationIncoming, TriangleMultiplicationOutgoing,
        )
    except ImportError:
        return "consumer_unavailable"
    from opendde_kernel.ops.template_trimul_strict import _native_norm_forward_owned

    if type(module) not in (TriangleMultiplicationIncoming, TriangleMultiplicationOutgoing):
        return "module_class"
    if module.training or torch.is_grad_enabled() or any(child.training for child in module.modules()):
        return "training_or_grad"
    if (type(module.sigmoid) is not torch.nn.Sigmoid or "forward" in module.sigmoid.__dict__
            or getattr(module._combine_projections, "__func__", None) is not BaseTriangleMultiplicativeUpdate._combine_projections):
        return "source_operations"
    if (module.c_z != 512 or module.c_hidden != 512 or z.dtype != torch.bfloat16 or not z.is_contiguous()
            or z.data_ptr() % 16):
        return "input_geometry_dtype"
    if (compute_dtype != torch.bfloat16 or not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != torch.bfloat16):
        return "compute_policy"
    if (config["A"].get("v") not in (9, 14) or config["C"].get("v") != 9 or config.get("fp8")
            or config.get("contract", "cublas") != "cublas" or config.get("pad", 16) != 16):
        return "kernel_config"
    if any(child._forward_hooks or child._forward_pre_hooks for child in module.modules()):
        return "forward_hooks"
    for norm in (module.layer_norm_in, module.layer_norm_out):
        if (type(norm) is not OpenFoldLayerNorm or norm.c_in != (512,) or norm.eps != 1e-5
                or not _native_norm_forward_owned(norm, OpenFoldLayerNorm)):
            return "normalization"
        for value in (norm.weight, norm.bias):
            if (not isinstance(value, torch.nn.Parameter) or value.device != z.device
                    or value.dtype not in (torch.float32, torch.bfloat16)
                    or value.shape != (512,) or not value.is_contiguous()):
                return "affine"
    for name in ("linear_a_p", "linear_b_p", "linear_a_g", "linear_b_g", "linear_z", "linear_g"):
        linear = getattr(module, name)
        if (type(linear) is not OpenfoldLinear or linear.bias is not None or linear.precision is not None
                or "forward" in linear.__dict__ or not isinstance(linear.weight, torch.nn.Parameter) or linear.weight.device != z.device
                or linear.weight.dtype not in (torch.float32, torch.bfloat16)
                or linear.weight.shape != (512, 512) or not linear.weight.is_contiguous()):
            return "projection_policy"
    if mask is not None and (mask.shape != z.shape[:2] or mask.device != z.device
                             or mask.dtype not in (torch.bfloat16, torch.bool) or not mask.is_contiguous()):
        return "mask"
    return None


def layout_resident_trimul_forward(
    module: Any,
    z: Any,
    mask: Any | None,
    *,
    direction: str,
    residual: bool,
) -> Any | None:
    """Return the optimized update, or ``None`` for an unsupported call.

    This boundary is intentionally inference-only.  It also rejects batched
    or non-square tensors not covered by the current OpenDDE P1 evidence.
    """

    import torch

    if torch.is_grad_enabled():
        STATS.fallback += 1
        return None
    if direction not in {"outgoing", "incoming"}:
        STATS.fallback += 1
        return None
    if (
        not getattr(z, "is_cuda", False)
        or z.ndim != 3
        or z.shape[-3] != z.shape[-2]
        or z.shape[-3] <= 100
        or z.shape[-1] % 64 != 0
        or getattr(module, "c_z", z.shape[-1])
        != getattr(module, "c_hidden", z.shape[-1])
    ):
        STATS.fallback += 1
        return None
    modules = _load_modules()
    if modules is None:
        raise RuntimeError(
            "layout-resident FPF TriMul was selected but its implementation "
            f"could not be imported ({STATS.provider}: {STATS.import_error}). "
            "Reinstall the matching OpenDDE-Kernel wheel and run "
            "`opendde_kernel-doctor`; do not publish fallback timings as "
            "OpenDDE-Kernel results."
        )
    kernels, trimul = modules
    compute_dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled()
        else module.linear_a_p.weight.dtype
    )
    if compute_dtype not in {torch.bfloat16, torch.float32}:
        STATS.fallback += 1
        return None
    # The qualified fast path is BF16.  OpenDDE disables autocast inside its
    # confidence head, where a full FP32 N*N*C LayerNorm output is twice the
    # size and can consume the remaining capacity at P2/P4.  Do not silently
    # turn that unqualified call into a multi-GiB layout-resident allocation;
    # retain the established CP source path unless an explicit research run
    # opts in after proving its own memory budget.
    if (
        compute_dtype == torch.float32
        and os.environ.get("OPEN_DDE_KERNEL_LAYOUT_TRIMUL_ALLOW_FP32", "0")
        != "1"
    ):
        STATS.fallback += 1
        return None
    config = trimul._select_cfg(compute_dtype, z.shape[-3], z.shape[-1])
    member = FAMILY.resolve(z.device)
    if member.impl is not None and member.impl["mode"] != trimul._MODE:
        # The arch member decides the numerics class (see FAMILY): "fast" = pad-16 planes (aligned cuBLAS contraction) and
        # the package's own LayerNorm kernels; "exact" = pad-1 planes and the stock cuEq LayerNorm (bitwise vs cuEq, but an
        # odd N lands on cuBLAS's unaligned kernels: 1.7x slower at N=1501 on H200).
        config = dict(config, **trimul.MODES[member.impl["mode"]])
        if member.impl["mode"] == "fast":
            config.pop("ln_mode", None)          # the package's own LayerNorm kernels (MODES["fast"] carries pad/contract only)
        config = trimul._schedule_grid(config, z.shape[-3], 2 if compute_dtype == torch.bfloat16 else 4)
    if member.impl is not None and member.impl.get("fp8"):
        config = dict(config, fp8=True)
    native_math = bool(member.impl is not None and member.impl.get("native_math"))
    if native_math:
        # A development override may expose an older trimul_forward without
        # native_math, or unqualified arithmetic. Also reject an override
        # retained in _MODULES after its environment variable was cleared.
        reason = ("development_override_unqualified"
                  if os.environ.get("OPEN_DDE_KERNEL_FPF_TRIMUL_SOURCE") or STATS.provider != "bundled"
                  else _source_math_decline(module, z, mask, compute_dtype, config))
        if reason is not None:
            STATS.fallback += 1
            STATS.source_declines[reason] = STATS.source_declines.get(reason, 0) + 1
            return None
    packed = _packed_weights(module, kernels, compute_dtype, native_math)
    STATS.mode = member.impl["mode"] if member.impl is not None else trimul._MODE
    result = kernels.trimul_forward(
        z.contiguous(),
        direction,
        mask,
        packed,
        eps=module.layer_norm_in.eps,
        residual=residual,
        cfg=config,
        contract="cublas",
        cdt=compute_dtype,
        **({"native_math": True} if native_math else {}),
    )
    STATS.calls += 1
    STATS.actual_source_member = member.name
    if native_math:
        STATS.source_calls += 1
    return result
