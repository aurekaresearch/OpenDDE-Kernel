"""Row LayerNorm for the pair representation (portable Triton), with an optional fused fp8 row quantisation.

``torch.nn.functional.layer_norm`` on the ``[N*N, C]`` bf16 pair tensor runs one block per row and reaches ~0.7 TB/s on Hopper-class
parts (4.2 ms for N=1211, C=512 on the H20: 5x the copy floor).  This kernel normalises ``BM`` rows per program with a ``[BM, C]``
fp32 tile -- 0.9 ms for the same tensor, 3.4 TB/s -- and evaluates the same mathematical normalization using fp32 mean and biased variance,
``(x - mean) * rsqrt(var + eps) * w + b``, one rounding to the output dtype.  The fast two-pass statistics and fp32 expression association can differ from native Welford; this path is not bitwise equivalent.

The input may be a transposed pair tensor: rows are addressed as ``(i, j)`` with two strides, so ``LayerNorm(z.transpose(0, 1))``
needs no ``.contiguous()`` copy of ``z`` -- the normalised rows come out contiguous in the requested order.

With ``fp8=True`` the kernel also emits the normalised rows as e4m3 with one fp32 scale per row (``q = round(y_bf16 / s)``,
``s = rowmax|y_bf16| / 448``): the activation operand of the opt-in fp8 GEMM members, quantised from the same bf16 values the bf16
members consume, in the same pass.

    y = layer_norm_rows(x, weight, bias, eps)                       # [.., C] bf16 -> bf16 (contiguous rows)
    q, s = layer_norm_rows_fp8(x, weight, bias, eps)                # [rows, C] e4m3 + [rows] fp32 scales
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only installs
    triton = None

STATS = {"calls": 0, "fp8_calls": 0, "fallbacks": 0, "legacy_affine_calls": 0, "welford_calls": 0, "welford_declines": 0,
         "source_calls": 0, "source_welford_calls": 0, "source_torch_calls": 0}
_MAX_C = 4096
_FP8_MAX = 448.0
_ROW_LN_WRAPPER_TOKEN = object()


def enabled() -> bool:
    return os.environ.get("LIFERNEL_FAST_LAYERNORM", "1").strip().lower() not in ("0", "off", "false", "no")


if triton is not None:

    @triton.jit
    def _row_ln_kernel(X, W, B, O, S, M, N2, C, eps, sx0, sx1, so0,
                       HAS_W: tl.constexpr, HAS_B: tl.constexpr, OUT_FP8: tl.constexpr, BM: tl.constexpr, CK: tl.constexpr):
        # rows m = i * N2 + j of a logical [N1, N2, C] view; element (i, j, c) of X lives at X + i * sx0 + j * sx1 + c
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BM + tl.arange(0, BM)
        m_ok = offs_m < M
        i = offs_m // N2
        j = offs_m - i * N2
        offs_c = tl.arange(0, CK)
        c_ok = offs_c < C
        ok = m_ok[:, None] & c_ok[None, :]
        src = X + (i * sx0 + j * sx1)[:, None] + offs_c[None, :]
        x = tl.load(src, mask=ok, other=0.0).to(tl.float32)
        mean = tl.sum(x, 1) / C
        d = tl.where(ok, x - mean[:, None], 0.0)
        rstd = tl.rsqrt(tl.sum(d * d, 1) / C + eps)
        y = d * rstd[:, None]
        if HAS_W:
            y = y * tl.load(W + offs_c, mask=c_ok, other=0.0).to(tl.float32)[None, :]
        if HAS_B:
            y = y + tl.load(B + offs_c, mask=c_ok, other=0.0).to(tl.float32)[None, :]
        dst = O + offs_m[:, None] * so0 + offs_c[None, :]
        if OUT_FP8:
            yb = y.to(tl.bfloat16).to(tl.float32)                    # quantise the bf16 LayerNorm output the bf16 members see
            amax = tl.max(tl.where(ok, tl.abs(yb), 0.0), 1)
            s = tl.maximum(amax, 1e-12) / 448.0
            q = (yb / s[:, None]).to(tl.float8e4nv)
            tl.store(dst, q, mask=ok)
            tl.store(S + offs_m, s, mask=m_ok)
        else:
            tl.store(dst, y.to(O.dtype.element_ty), mask=ok)



if triton is not None:
    @triton.jit
    def _welford_combine(ma,va,ca,mb,vb,cb):
     # Torch cuWelfordCombine(dataB=current A, dataA=other B).
     count=ca+cb;delta=ma-mb;inv=1.0/count
     na=cb*inv;nb=ca*inv
     mean=na*mb+nb*ma
     variance=vb+va+delta*delta*cb*nb
     return mean,variance,count

    @triton.jit
    def _welford512(X,W,B,Y,Mean,Rstd,eps:tl.constexpr):
     row=tl.program_id(0).to(tl.int64);c=tl.arange(0,512)
     x=tl.load(X+row*512+c).to(tl.float32)
     # Each logical native thread t consumes adjacent x[4t:4t+4] sequentially.
     grid=tl.reshape(x,(128,2,2));a,b=tl.split(grid);x0,x2=tl.split(a);x1,x3=tl.split(b)
     mean=tl.full((128,),0,tl.float32);variance=tl.full((128,),0,tl.float32)
     for j in tl.static_range(4):
      value=tl.where(j==0,x0,tl.where(j==1,x1,tl.where(j==2,x2,x3)))
      delta=value-mean;new_mean=mean+delta*(1.0/(j+1));variance=variance+delta*(value-new_mean);mean=new_mean
     count=tl.full((128,),4,tl.float32)
     mean,variance,count=tl.reduce((mean,variance,count),0,_welford_combine)
     rs=tl.rsqrt(variance/512.0+eps)
     w=tl.load(W+c).to(tl.float32);b=tl.load(B+c).to(tl.float32)
     y=w*(rs*(x-mean))+b
     tl.store(Y+row*512+c,y);tl.store(Mean+row,mean);tl.store(Rstd+row,rs)

    @triton.jit
    def _welford512_strided(X,W,B,Y,Mean,Rstd,N2,S0,S1,eps:tl.constexpr):
     row=tl.program_id(0).to(tl.int64);c=tl.arange(0,512)
     x=tl.load(X+(row//N2)*S0+(row%N2)*S1+c).to(tl.float32)
     grid=tl.reshape(x,(128,2,2));a,b=tl.split(grid);x0,x2=tl.split(a);x1,x3=tl.split(b)
     mean=tl.full((128,),0,tl.float32);variance=tl.full((128,),0,tl.float32)
     for j in tl.static_range(4):
      value=tl.where(j==0,x0,tl.where(j==1,x1,tl.where(j==2,x2,x3)))
      delta=value-mean;new_mean=mean+delta*(1.0/(j+1));variance=variance+delta*(value-new_mean);mean=new_mean
     count=tl.full((128,),4,tl.float32)
     mean,variance,count=tl.reduce((mean,variance,count),0,_welford_combine)
     rs=tl.rsqrt(variance/512.0+eps)
     w=tl.load(W+c).to(tl.float32);b=tl.load(B+c).to(tl.float32)
     y=w*(rs*(x-mean))+b
     tl.store(Y+row*512+c,y);tl.store(Mean+row,mean);tl.store(Rstd+row,rs)



def _launch_cfg(C: int) -> tuple[int, int]:
    """(rows per program, warps): a [BM, next_pow2(C)] fp32 tile of ~16-64 registers per thread (H20 / H200 sweep at C=512:
    BM=8 / 2 warps 0.89 ms vs BM=64 / 4 warps 1.9 ms and torch 4.2 ms)."""
    ck = triton.next_power_of_2(C)
    if ck <= 256:
        return 16, 2
    if ck <= 512:
        return 8, 2
    if ck <= 1024:
        return 8, 4
    return 4, 4


def admits(x: torch.Tensor) -> bool:
    """Whether the Triton kernel serves ``x``: CUDA bf16/fp16/fp32 with a contiguous last dim, C <= 4096, at least two dims."""
    return (triton is not None and enabled() and x.is_cuda and x.dim() >= 2 and x.stride(-1) == 1
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32) and 0 < x.shape[-1] <= _MAX_C)


def _view3(x: torch.Tensor):
    """``x`` as a logical [N1, N2, C] with strides (sx0, sx1, 1): a 3-D input keeps its (possibly transposed) leading strides,
    any other rank is flattened to rows (a copy only when the leading dims are not dense)."""
    C = x.shape[-1]
    if x.dim() == 3:
        return x, x.shape[0], x.shape[1], x.stride(0), x.stride(1)
    flat = x.reshape(-1, C)
    return flat, 1, flat.shape[0], 0, flat.stride(0)


def _run(x: torch.Tensor, weight, bias, eps: float, *, out_dtype: torch.dtype, fp8: bool):
    C = x.shape[-1]
    x3, n1, n2, sx0, sx1 = _view3(x)
    M = n1 * n2
    if fp8:
        out = torch.empty(M, C, dtype=torch.float8_e4m3fn, device=x.device)
        scales = torch.empty(M, dtype=torch.float32, device=x.device)
    else:
        out = torch.empty(M, C, dtype=out_dtype, device=x.device)
        scales = out
    BM, warps = _launch_cfg(C)
    w = weight if weight is not None else out
    b = bias if bias is not None else out
    _row_ln_kernel[(triton.cdiv(M, BM),)](x3, w, b, out, scales, M, n2, C, float(eps), sx0, sx1, out.stride(0),
                                          HAS_W=weight is not None, HAS_B=bias is not None, OUT_FP8=fp8,
                                          BM=BM, CK=triton.next_power_of_2(C), num_warps=warps)
    return out, scales



def welford_enabled() -> bool:
    """Opt-in C512 native-order candidate; other inputs retain their existing path."""
    return os.environ.get("LIFERNEL_WELFORD512", "0").strip().lower() in ("1", "on", "true", "yes")


def source_norm_enabled() -> bool:
    """Explicit inference compatibility policy; never changes the default fast path."""
    return os.environ.get("LIFERNEL_SOURCE_NORM", "0").strip().lower() in ("1", "on", "true", "yes")


def welford_admits(x, weight, bias, eps, out_dtype=None) -> bool:
    """Validated BF16 affine policy only; never silently round FP32 affine."""
    import math

    return (triton is not None and enabled() and x.is_cuda and x.ndim >= 2
            and x.shape[-1] == 512 and x.numel() > 0
            and (x.is_contiguous() or (x.ndim in (2, 3) and x.stride(-1) == 1
                 and all(s > 0 and s % 8 == 0 for s in x.stride()[:-1])))
            and x.dtype == torch.bfloat16 and out_dtype in (None, torch.bfloat16)
            and not torch.is_grad_enabled() and math.isfinite(float(eps)) and eps > 0
            and x.data_ptr() % 16 == 0
            and all(t is not None and t.device == x.device and t.dtype == torch.bfloat16
                    and t.shape == (512,) and t.is_contiguous() and t.data_ptr() % 16 == 0
                    for t in (weight, bias)))


def _run_welford(x, weight, bias, eps):
    if not x.is_contiguous():
        return _run_welford_strided(x, weight, bias, eps)
    rows = x.numel() // 512
    out = torch.empty_like(x)
    # Retain prototype stores: changing code generation requires requalification.
    mean = torch.empty(rows, device=x.device, dtype=torch.float32)
    rstd = torch.empty_like(mean)
    _welford512[(rows,)](x, weight, bias, out, mean, rstd,
                        eps=float(eps), num_warps=4, enable_fp_fusion=True)
    return out


def _run_welford_strided(x, weight, bias, eps, *, return_stats=False):
    """Same BM1/four-warp reduction; only leading-row address changes.

    The public selector admits aligned 2-D/3-D BF16 rows with a contiguous
    channel dimension. Output is contiguous in logical input-row order.
    """
    rows = x.numel() // 512
    n2, s0, s1 = (x.shape[1], x.stride(0), x.stride(1)) if x.ndim == 3 else (x.shape[0], 0, x.stride(0))
    out = torch.empty(tuple(x.shape), device=x.device, dtype=x.dtype)
    mean = torch.empty(rows, device=x.device, dtype=torch.float32)
    rstd = torch.empty_like(mean)
    _welford512_strided[(rows,)](x, weight, bias, out, mean, rstd, n2, s0, s1,
                                eps=float(eps), num_warps=4, enable_fp_fusion=True)
    return (out, mean, rstd) if return_stats else out


def layer_norm_rows(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float,
                    out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """``F.layer_norm(x, (C,), weight, bias, eps)`` over the last dim, result in ``out_dtype`` (default: x's dtype) with contiguous
    rows in the order of ``x``'s leading dims.  fp32 statistics, one rounding (bf16-ulp class vs PyTorch).  Inputs the kernel does
    not admit take ``F.layer_norm``."""
    out_dtype = x.dtype if out_dtype is None else out_dtype
    if (source_norm_enabled() and x.dtype is torch.bfloat16
            and out_dtype is torch.bfloat16 and not torch.is_grad_enabled()):
        # Preserve the caller's effective affine dtype. OpenFold callers cast
        # explicitly; torch.nn.LayerNorm may legitimately supply FP32 affine.
        # Only the qualified C512/BF16-affine domain uses the native-order kernel.
        STATS["calls"] += 1
        STATS["source_calls"] += 1
        if welford_admits(x, weight, bias, eps, out_dtype):
            STATS["source_welford_calls"] += 1
            return _run_welford(x, weight, bias, eps)
        STATS["source_torch_calls"] += 1
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps)
    if welford_enabled():
        if welford_admits(x, weight, bias, eps, out_dtype):
            STATS["calls"] += 1
            STATS["welford_calls"] += 1
            return _run_welford(x, weight, bias, eps)
        # This selector replaces only its validated domain. Preserve the
        # existing fast/native route and affine policy everywhere else.
        STATS["welford_declines"] += 1
    if not admits(x):
        STATS["fallbacks"] += 1
        w = None if weight is None else weight.to(x.dtype)
        b = None if bias is None else bias.to(x.dtype)
        return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b, eps).to(out_dtype)
    STATS["calls"] += 1
    out, _ = _run(x, weight, bias, eps, out_dtype=out_dtype, fp8=False)
    return out.view(*x.shape)


def layer_norm_rows_fp8(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float):
    """``(q, s)``: the bf16 LayerNorm output of :func:`layer_norm_rows` quantised per row to e4m3 (``q [rows, C]``) with fp32
    scales ``s [rows]`` such that ``q * s`` reproduces it to e4m3 precision (3 mantissa bits).  Raises for inputs the kernel
    does not admit (the fp8 members are opt-in and fail closed)."""
    if not admits(x):
        raise NotImplementedError("fp8 row LayerNorm needs a CUDA bf16/fp16/fp32 tensor with C <= 4096 and a contiguous last dim")
    STATS["fp8_calls"] += 1
    return _run(x, weight, bias, eps, out_dtype=torch.float8_e4m3fn, fp8=True)


def quantize_rows_fp8(x: torch.Tensor):
    """``(q, s)`` per-row e4m3 quantisation of an existing ``[rows, C]`` tensor (used for the hidden operand of the fp8 members
    until the producing epilogue emits it): ``s = rowmax|x| / 448``."""
    if triton is None or not x.is_cuda or x.dim() != 2 or x.stride(1) != 1:
        raise NotImplementedError("quantize_rows_fp8 needs a CUDA [rows, C] tensor with contiguous rows")
    M, C = x.shape
    out = torch.empty(M, C, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(M, dtype=torch.float32, device=x.device)
    BM, warps = _launch_cfg(C)
    _quant_rows_kernel[(triton.cdiv(M, BM),)](x, out, scales, M, C, x.stride(0), out.stride(0), BM=BM, CK=triton.next_power_of_2(C), num_warps=warps)
    return out, scales


if triton is not None:

    @triton.jit
    def _quant_rows_kernel(X, Q, S, M, C, sx0, sq0, BM: tl.constexpr, CK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BM + tl.arange(0, BM)
        m_ok = offs_m < M
        offs_c = tl.arange(0, CK)
        c_ok = offs_c < C
        ok = m_ok[:, None] & c_ok[None, :]
        x = tl.load(X + offs_m[:, None] * sx0 + offs_c[None, :], mask=ok, other=0.0).to(tl.float32)
        amax = tl.max(tl.where(ok, tl.abs(x), 0.0), 1)
        s = tl.maximum(amax, 1e-12) / 448.0
        q = (x / s[:, None]).to(tl.float8e4nv)
        tl.store(Q + offs_m[:, None] * sq0 + offs_c[None, :], q, mask=ok)
        tl.store(S + offs_m, s, mask=m_ok)


# ---------------------------------------------------------------------------------------------------------------------------
# model-level installation: route the big bf16 pair LayerNorms of a prepared model through the kernel
# ---------------------------------------------------------------------------------------------------------------------------
_MIN_ROWS = 1 << 16


def _is_layer_norm_module(module) -> bool:
    if isinstance(module, torch.nn.LayerNorm):
        return len(module.normalized_shape) == 1
    return (module.__class__.__name__ in ("OpenFoldLayerNorm", "LayerNorm", "FusedLayerNorm") and hasattr(module, "eps")
            and hasattr(module, "weight") and hasattr(module, "bias"))


def install_row_layer_norms(model) -> list:
    """Patch every 1-D LayerNorm instance of ``model`` so a bf16 CUDA input with at least 65536 rows takes :func:`layer_norm_rows`
    (same fp32 statistics and rounding points as ``F.layer_norm``, bf16-ulp class); every other input keeps the module's own
    forward.  Returns the patch list for :func:`restore_row_layer_norms`."""
    import types
    from opendde_kernel.integrations.legacy_pairformer import legacy_pairformer_norm

    patched = []
    if triton is None or not enabled():
        return patched
    for name, module in model.named_modules():
        if not _is_layer_norm_module(module):
            continue
        had = "forward" in module.__dict__
        previous = module.__dict__.get("forward")
        original = module.forward
        # OpenDDE's native OpenFoldLayerNorm rounds its affine to a BF16
        # activation's dtype before normalization. Other normalization
        # modules keep their existing affine policy.
        round_affine = (type(module).__module__ == "opendde.model.triangular.layers"
                        and type(module).__name__ == "OpenFoldLayerNorm"
                        and not legacy_pairformer_norm(name))
        legacy_affine = (type(module).__module__ == "opendde.model.triangular.layers"
                         and type(module).__name__ == "OpenFoldLayerNorm"
                         and legacy_pairformer_norm(name))

        def forward(module_self, input_tensor, *args, _original=original,
                    _round_affine=round_affine, _legacy_affine=legacy_affine, **kwargs):
            if (not args and not kwargs and input_tensor.dtype is torch.bfloat16 and input_tensor.is_cuda
                    and input_tensor.dim() >= 2 and input_tensor.stride(-1) == 1 and input_tensor.numel() >= _MIN_ROWS * input_tensor.shape[-1]
                    and not torch.is_grad_enabled()):
                weight, bias = module_self.weight, module_self.bias
                if _round_affine:
                    weight = None if weight is None else weight.to(input_tensor.dtype)
                    bias = None if bias is None else bias.to(input_tensor.dtype)
                if _legacy_affine:
                    STATS["legacy_affine_calls"] += 1
                return layer_norm_rows(input_tensor, weight, bias, module_self.eps)
            return _original(input_tensor, *args, **kwargs)

        # Identity metadata only, not a numerical-policy change. The self
        # pointer prevents functools.wraps from making a later foreign wrapper
        # look like this exact owned function by copying its attribute dict.
        forward._opendde_row_ln_token = _ROW_LN_WRAPPER_TOKEN
        forward._opendde_row_ln_function = forward
        forward._opendde_row_ln_original = original
        forward._opendde_row_ln_round_affine = round_affine
        module.forward = types.MethodType(forward, module)
        patched.append((module, had, previous))
    return patched


def restore_row_layer_norms(patched) -> None:
    for module, had, previous in patched:
        if had:
            module.forward = previous
        else:
            module.__dict__.pop("forward", None)
