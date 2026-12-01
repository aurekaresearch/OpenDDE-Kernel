"""Fused element-wise stages of the diffusion transformer block (Triton, portable; PyTorch fallback on CPU).

Each PyTorch eager stage of OpenDDE's block (AdaptiveLayerNorm apply, output gating, gated residual, SwiGLU) is a chain of
3-5 memory-bound kernels, and once the projections are merged GEMMs the chains read strided column slices, which drops
PyTorch to its unvectorised kernels.  Each stage is one Triton kernel here, reading every operand once:

* ``adaln(a, y)``            = bf16( sigmoid(y[:, :C]) * LayerNorm(a) + y[:, C:] )          (AdaLN with its LN fused, y = [scale | shift] GEMM output)
* ``layernorm_cast(s, w)``   = bf16( LayerNorm(s) * w )                                      (the s-side LN feeding the AdaLN GEMM)
* ``gated(o, g)``            = o * sigmoid(g)                                                (attention output gating, [.., H*D] rows)
* ``gate_residual(g, u, a)`` = sigmoid(g) * u + a                                            (adaLN-Zero gate + fp32 residual)
* ``swiglu(ff)``             = silu(ff[:, :N]) * ff[:, N:]

All indexing is 64-bit (pair-sized operands, ``[N*N, 4C]`` at N ~ 1500, exceed 2^31 elements).  Math per element is the PyTorch formula in fp32 (sigmoid/silu via exp, LayerNorm with biased variance and ``eps`` inside
the sqrt); intermediate sigmoid/silu results retain their PyTorch operand dtype before the following operation.
LayerNorm statistics are computed in fp32 over the row like torch/apex; fused implementations still require
same-input numerical validation rather than an unconditional bitwise-equivalence claim.
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only installs
    triton = None


from opendde_kernel import arch

# One portable Triton member (row / flat kernels, one configuration for every cc >= 8.0 part) plus the PyTorch formulas; the family
# exists so the report names it and LIFERNEL_DIFFUSION_ELEMENTWISE_MEMBER=torch can force the eager path for A/B work.
FAMILY = arch.register_family(arch.KernelFamily(
    "diffusion_elementwise",
    [
        arch.Member("triton", load=lambda: "triton", supports=arch.cc_at_least((8, 0), "bf16 tensor cores") & arch.needs_triton((3, 0)),
                    priority=20, numerics="class", note="portable Triton member (AdaLN, LayerNorm, gating, gate+residual, SwiGLU)"),
        arch.Member("torch", load=lambda: "torch", priority=0, numerics="reference", note="PyTorch eager formulas"),
    ],
    description="fused element-wise stages of the diffusion transformer block",
))


def enabled() -> bool:
    return os.environ.get("LIFERNEL_DIFFUSION_FUSED_ELEMENTWISE", "1").strip().lower() not in ("0", "off", "false", "no")


def _use_triton(*tensors: torch.Tensor) -> bool:
    return triton is not None and all(t.is_cuda for t in tensors) and FAMILY.member(tensors[0].device)[0] == "triton"


def _rows(t: torch.Tensor) -> torch.Tensor:
    """``[.., C]`` -> ``[rows, C]`` with a unit last stride (row stride may be larger: column slices stay views)."""
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _rows_like(shape: tuple, *tensors: torch.Tensor) -> list[torch.Tensor]:
    """Broadcast operands to ``shape`` (materialising only those that need it) and present them as rows."""
    out = []
    for t in tensors:
        if tuple(t.shape) != tuple(shape):
            t = t.expand(shape).contiguous()
        out.append(_rows(t))
    return out


if triton is not None:

    @triton.jit
    def _sigmoid(x):
        return 1.0 / (1.0 + tl.exp(-x))

    @triton.jit
    def _adaln_kernel(A, Y, O, C: tl.constexpr, eps, sa, sy, so, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        m = offs < C
        a = tl.load(A + row * sa + offs, mask=m, other=0.0).to(tl.float32)
        mean = tl.sum(a, 0) / C
        xc = tl.where(m, a - mean, 0.0)
        var = tl.sum(xc * xc, 0) / C
        xn = xc * (1.0 / tl.sqrt(var + eps))
        scale = tl.load(Y + row * sy + offs, mask=m, other=0.0).to(tl.float32)
        shift = tl.load(Y + row * sy + C + offs, mask=m, other=0.0).to(tl.float32)
        # Eager sigmoid returns Y's dtype even when the following LayerNorm
        # product promotes to fp32. Preserve that rounding before the product.
        gate = _sigmoid(scale).to(Y.dtype.element_ty).to(tl.float32)
        out = gate * xn + shift
        tl.store(O + row * so + offs, out.to(O.dtype.element_ty), mask=m)

    @triton.jit
    def _layernorm_cast_kernel(X, W, B, O, C: tl.constexpr, eps, sx, so, HAS_W: tl.constexpr, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        m = offs < C
        x = tl.load(X + row * sx + offs, mask=m, other=0.0).to(tl.float32)
        mean = tl.sum(x, 0) / C
        xc = tl.where(m, x - mean, 0.0)
        var = tl.sum(xc * xc, 0) / C
        xn = xc * (1.0 / tl.sqrt(var + eps))
        if HAS_W:
            xn = xn * tl.load(W + offs, mask=m, other=0.0).to(tl.float32)
        if HAS_B:
            xn = xn + tl.load(B + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(O + row * so + offs, xn.to(O.dtype.element_ty), mask=m)

    @triton.jit
    def _gated_kernel(X, G, O, n_elem, C: tl.constexpr, sx, sg, so, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)                        # 64-bit element index: pair-sized operands exceed 2^31 elements
        idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = idx < n_elem
        row = idx // C
        col = idx % C
        x = tl.load(X + row * sx + col, mask=m, other=0.0).to(tl.float32)
        g = tl.load(G + row * sg + col, mask=m, other=0.0).to(tl.float32)
        gate = _sigmoid(g).to(O.dtype.element_ty).to(tl.float32)            # PyTorch: sigmoid rounded to bf16, then the product
        tl.store(O + row * so + col, (x * gate).to(O.dtype.element_ty), mask=m)

    @triton.jit
    def _gate_residual_kernel(G, U, A, O, n_elem, C: tl.constexpr, sg, su, sa, so, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)                        # 64-bit element index: pair-sized operands exceed 2^31 elements
        idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = idx < n_elem
        row = idx // C
        col = idx % C
        g = tl.load(G + row * sg + col, mask=m, other=0.0).to(tl.float32)
        u = tl.load(U + row * su + col, mask=m, other=0.0).to(tl.float32)
        a = tl.load(A + row * sa + col, mask=m, other=0.0).to(tl.float32)
        # PyTorch: bf16(sigmoid(g)) * bf16 u -> bf16, then + fp32 a -> fp32
        prod = (_sigmoid(g).to(U.dtype.element_ty).to(tl.float32) * u).to(U.dtype.element_ty).to(tl.float32)
        tl.store(O + row * so + col, (prod + a).to(O.dtype.element_ty), mask=m)

    @triton.jit
    def _swiglu_kernel(FF, O, n_elem, N: tl.constexpr, sf, so, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)                        # 64-bit element index: pair-sized operands exceed 2^31 elements
        idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = idx < n_elem
        row = idx // N
        col = idx % N
        h1 = tl.load(FF + row * sf + col, mask=m, other=0.0).to(tl.float32)
        h2 = tl.load(FF + row * sf + N + col, mask=m, other=0.0).to(tl.float32)
        silu = (h1 * _sigmoid(h1)).to(O.dtype.element_ty).to(tl.float32)      # PyTorch rounds silu to bf16 before the product
        tl.store(O + row * so + col, (silu * h2).to(O.dtype.element_ty), mask=m)


def adaln(a: torch.Tensor, y: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """a ``[.., C]`` (any float dtype), y ``[.., 2C]`` = [scale | shift] -> bf16/out_dtype ``[.., C]``."""
    C = a.shape[-1]
    if not _use_triton(a, y):
        x = torch.nn.functional.layer_norm(a.float(), (C,), None, None, eps)
        return (torch.sigmoid(y[..., :C]) * x + y[..., C:]).to(out_dtype)
    a2, y2 = _rows(a), _rows(y)
    if y2.shape[-1] != 2 * C or a2.shape[0] != y2.shape[0]:
        x = torch.nn.functional.layer_norm(a.float(), (C,), None, None, eps)
        return (torch.sigmoid(y[..., :C]) * x + y[..., C:]).to(out_dtype)
    out = torch.empty(a2.shape, dtype=out_dtype, device=a.device)
    BLOCK = triton.next_power_of_2(C)
    _adaln_kernel[(a2.shape[0],)](a2, y2, out, C, float(eps), a2.stride(0), y2.stride(0), out.stride(0), BLOCK=BLOCK,
                                  num_warps=4 if BLOCK <= 1024 else 8)
    return out.view(*a.shape[:-1], C)


def layernorm_cast(x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype: torch.dtype,
                   bias: torch.Tensor | None = None) -> torch.Tensor:
    """LayerNorm over the last dim with fp32 statistics, optional affine ``weight`` / ``bias``, result rounded once to ``out_dtype``
    (what ``F.layer_norm(x).to(out_dtype)`` computes, in one pass over ``x`` and without the fp32 intermediate)."""
    C = x.shape[-1]
    if not _use_triton(x):
        return torch.nn.functional.layer_norm(x.float(), (C,), None if weight is None else weight.float(),
                                              None if bias is None else bias.float(), eps).to(out_dtype)
    x2 = _rows(x)
    out = torch.empty(x2.shape, dtype=out_dtype, device=x.device)
    BLOCK = triton.next_power_of_2(C)
    w = weight if weight is not None else x2
    b = bias if bias is not None else x2
    _layernorm_cast_kernel[(x2.shape[0],)](x2, w, b, out, C, float(eps), x2.stride(0), out.stride(0), HAS_W=weight is not None,
                                           HAS_B=bias is not None, BLOCK=BLOCK, num_warps=4 if BLOCK <= 1024 else 8)
    return out.view(*x.shape)


def gated(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """x * sigmoid(g), both ``[.., C]`` rows (g may be a column slice of a wider tensor); result in x's dtype, contiguous."""
    if not _use_triton(x, g):
        return x * torch.sigmoid(g)
    shape = torch.broadcast_shapes(x.shape, g.shape)
    x2, g2 = _rows_like(shape, x, g)
    out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
    n = out.numel()
    BLOCK = 1024
    _gated_kernel[(triton.cdiv(n, BLOCK),)](x2, g2, out, n, x2.shape[1], x2.stride(0), g2.stride(0), out.stride(0), BLOCK=BLOCK)
    return out.view(*shape)


def gate_residual(g: torch.Tensor, u: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """sigmoid(g) * u + a with PyTorch's promotion (bf16 product, fp32 sum when ``a`` is fp32); result in a's dtype."""
    if not _use_triton(g, u, a):
        return torch.sigmoid(g) * u + a
    shape = torch.broadcast_shapes(g.shape, u.shape, a.shape)
    g2, u2, a2 = _rows_like(shape, g, u, a)
    out = torch.empty(a2.shape, dtype=a.dtype, device=a.device)
    n = out.numel()
    BLOCK = 1024
    _gate_residual_kernel[(triton.cdiv(n, BLOCK),)](g2, u2, a2, out, n, a2.shape[1], g2.stride(0), u2.stride(0), a2.stride(0), out.stride(0), BLOCK=BLOCK)
    return out.view(*shape)


def swiglu(ff: torch.Tensor) -> torch.Tensor:
    """silu(ff[.., :N]) * ff[.., N:] for ff ``[.., 2N]``; result in ff's dtype, contiguous."""
    N = ff.shape[-1] // 2
    if not _use_triton(ff):
        return torch.nn.functional.silu(ff[..., :N]) * ff[..., N:]
    f2 = _rows(ff)
    out = torch.empty(f2.shape[0], N, dtype=ff.dtype, device=ff.device)
    n = out.numel()
    BLOCK = 1024
    _swiglu_kernel[(triton.cdiv(n, BLOCK),)](f2, out, n, N, f2.stride(0), out.stride(0), BLOCK=BLOCK)
    return out.view(*ff.shape[:-1], N)
