"""Row LayerNorm of the pair representation fused with the triangle-bias projection (portable Triton, inference).

OpenDDE's ``TriangleAttention`` normalises ``z`` and projects the normalised rows to ``no_heads`` bias logits::

    x = LayerNorm(z)                       # [.., N, N, C] bf16
    bias = x @ Wb^T                        # [.., N, N, H] bf16, then permuted to [.., 1, H, N, N]

The projection is a GEMM with 16 output columns on a 1.5 GB operand (N=1211, C=512, H=16): on the RTX PRO 5000 cuBLAS serves it with
a 64x64 tile at a quarter of its MMA work useful (4 launches, 6.9 ms per direction), five times the 1.4 ms it takes to read the rows
once.  This kernel computes the bias while the normalised rows are still in registers -- one ``tl.dot`` of the ``[BM, C]`` bf16 tile
with ``Wb^T`` per program -- and writes both outputs: the normalised rows (bf16, contiguous in the requested row order) and the bias
head-major (``[H, N, N]``, the layout the attention members consume, so no permute copy follows).

Numerics: the LayerNorm is the same fp32 statistics / one bf16 rounding as ``F.layer_norm(z).to(bf16)`` (``layernorm_cast``);
the bias is an fp32-accumulated dot of the same bf16 rows and bf16 weight that cuBLAS multiplies, rounded once to bf16 -- the same
rounding points as the stock GEMM, only the K-summation order differs (bf16-ulp class).  A transposed input (the ending-node view
``z.transpose(-2, -3)``) is addressed with two row strides, so neither it nor its result is copied.

    normalized, bias = layer_norm_triangle_bias(x, norm_weight, norm_bias, eps, bias_weight)   # bias [H, N, N] (or [B, H, N, N])

Serves cc >= 8.0 CUDA bf16 inputs with 16 <= H <= 64 heads and 64 <= C <= 4096; anything else must take the unfused path
(:func:`admits`).  Sibling of ``ops.row_layer_norm`` (the H20 branch's row LayerNorm with fp8 row quantisation): same row addressing
and statistics; the two are meant to merge into one kernel with optional epilogues (bias projection, fp8 quantisation).
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only installs
    triton = None

STATS = {"calls": 0, "fallbacks": 0}
_MAX_C = 4096
_MAX_H = 64


def enabled() -> bool:
    """Opt-in (``LIFERNEL_FUSED_LN_BIAS=1``); see api.triangle_attention_update for why the default is the cuBLAS projection."""
    return os.environ.get("LIFERNEL_FUSED_LN_BIAS", "0").strip().lower() in ("1", "on", "true", "yes")


if triton is not None:

    @triton.jit
    def _ln_bias_kernel(X, W, B, O, WB, BIAS, M, N2, C, H, eps, sx0, sx1, so0, sbias_h,
                        HAS_W: tl.constexpr, HAS_B: tl.constexpr, BM: tl.constexpr, CK: tl.constexpr, HB: tl.constexpr):
        # rows m = i * N2 + j of a logical [N1, N2, C] view; element (i, j, c) of X lives at X + i * sx0 + j * sx1 + c
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BM + tl.arange(0, BM)
        m_ok = offs_m < M
        i = offs_m // N2
        j = offs_m - i * N2
        offs_c = tl.arange(0, CK)
        c_ok = offs_c < C
        ok = m_ok[:, None] & c_ok[None, :]
        x = tl.load(X + (i * sx0 + j * sx1)[:, None] + offs_c[None, :], mask=ok, other=0.0).to(tl.float32)
        mean = tl.sum(x, 1) / C
        d = tl.where(ok, x - mean[:, None], 0.0)
        var = tl.sum(d * d, 1) / C
        y = d * (1.0 / tl.sqrt(var + eps))[:, None]
        if HAS_W:
            y = y * tl.load(W + offs_c, mask=c_ok, other=0.0).to(tl.float32)[None, :]
        if HAS_B:
            y = y + tl.load(B + offs_c, mask=c_ok, other=0.0).to(tl.float32)[None, :]
        yb = y.to(tl.bfloat16)
        tl.store(O + offs_m[:, None] * so0 + offs_c[None, :], yb, mask=ok)
        # bias logits of these rows: the bf16 rows the projections read times the bf16 weight, fp32 accumulate, one bf16 rounding
        offs_h = tl.arange(0, HB)
        h_ok = offs_h < H
        wb = tl.load(WB + offs_h[None, :].to(tl.int64) * C + offs_c[:, None], mask=h_ok[None, :] & c_ok[:, None], other=0.0)   # [CK, HB]
        acc = tl.dot(yb, wb)                                                                                                     # [BM, HB] fp32
        tl.store(BIAS + offs_h[None, :].to(tl.int64) * sbias_h + offs_m[:, None], acc.to(BIAS.dtype.element_ty), mask=m_ok[:, None] & h_ok[None, :])


def _launch_cfg(C: int) -> tuple[int, int]:
    """(rows per program, warps): a [BM, next_pow2(C)] fp32 tile at ~64 registers per thread of tile; the dot wants BM >= 16."""
    ck = triton.next_power_of_2(C)
    if ck <= 512:
        return 32, 8
    if ck <= 1024:
        return 16, 8
    return 16, 16


def admits(x: torch.Tensor, bias_weight: torch.Tensor) -> bool:
    """CUDA bf16 ``x`` of rank 3 or 4 with a contiguous last dim, 64 <= C <= 4096 (a multiple of 8), 16 <= H <= 64 heads."""
    return (triton is not None and enabled() and x.is_cuda and x.dtype is torch.bfloat16 and x.dim() in (3, 4)
            and x.stride(-1) == 1 and 64 <= x.shape[-1] <= _MAX_C and x.shape[-1] % 8 == 0
            and bias_weight.dim() == 2 and bias_weight.shape[1] == x.shape[-1] and 16 <= bias_weight.shape[0] <= _MAX_H)


def layer_norm_triangle_bias(x: torch.Tensor, norm_weight, norm_bias, eps: float, bias_weight: torch.Tensor):
    """``(normalized, bias)`` for ``x [.., N1, N2, C]`` bf16: ``normalized`` [.., N1, N2, C] bf16 with contiguous rows in the
    order of ``x``'s leading dims (a transposed ``x`` is read in place), ``bias`` [.., H, N1, N2] bf16 = ``normalized @ Wb^T``
    head-major.  Raises for inputs :func:`admits` rejects (the caller keeps its unfused path)."""
    if not admits(x, bias_weight):
        raise NotImplementedError("fused LayerNorm + triangle bias needs a CUDA bf16 [.., N, N, C] tensor and a [H, C] weight, 16 <= H <= 64")
    C = x.shape[-1]
    H = int(bias_weight.shape[0])
    if x.dim() == 3:
        x3, lead, n1, n2 = x, (), x.shape[0], x.shape[1]
        sx0, sx1 = x.stride(0), x.stride(1)
    else:
        lead, n1, n2 = (x.shape[0],), x.shape[1], x.shape[2]
        if x.stride(0) != n1 * x.stride(1) and x.stride(0) != n2 * x.stride(2):
            x = x.contiguous()                                 # a batch of transposed planes with an unrelated batch stride: rare
        x3 = x.reshape(-1, n2, C) if x.stride(0) == n1 * x.stride(1) else x.transpose(1, 2).reshape(-1, n1, C).transpose(0, 1)
        # (the second form never happens for a 4-D contiguous-or-transposed pair tensor; kept for the stride contract)
        sx0, sx1 = x3.stride(0), x3.stride(1)
    M = x3.shape[0] * x3.shape[1]
    out = torch.empty(M, C, dtype=torch.bfloat16, device=x.device)
    bias = torch.empty(H, M, dtype=torch.bfloat16, device=x.device)
    BM, warps = _launch_cfg(C)
    w = norm_weight if norm_weight is not None else out
    b = norm_bias if norm_bias is not None else out
    wb = bias_weight.detach()
    if wb.dtype is not torch.bfloat16 or wb.stride(1) != 1:
        wb = wb.to(torch.bfloat16).contiguous()
    _ln_bias_kernel[(triton.cdiv(M, BM),)](x3, w, b, out, wb, bias, M, x3.shape[1], C, H, float(eps), sx0, sx1, out.stride(0), bias.stride(0),
                                           HAS_W=norm_weight is not None, HAS_B=norm_bias is not None,
                                           BM=BM, CK=triton.next_power_of_2(C), HB=max(16, triton.next_power_of_2(H)), num_warps=warps)
    STATS["calls"] += 1
    return out.view(*lead, n1, n2, C), bias.view(*lead, H, n1, n2) if lead else bias.view(H, n1, n2)


def reference(x: torch.Tensor, norm_weight, norm_bias, eps: float, bias_weight: torch.Tensor):
    """The stock arithmetic for tests: ``F.layer_norm`` (fp32 statistics) rounded to bf16, bf16 GEMM, head-major permute."""
    normalized = torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), None if norm_weight is None else norm_weight.float(),
                                                None if norm_bias is None else norm_bias.float(), eps).to(torch.bfloat16)
    bias = torch.nn.functional.linear(normalized, bias_weight.to(torch.bfloat16))
    return normalized, bias.movedim(-1, -3).contiguous()
