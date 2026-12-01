"""Opt-in e4m3 Triangle Attention projections with the quantisation fused into the passes that already touch the rows (Triton).

The first fp8 attention member (``ops.fp8_projection``, cuBLASLt ``_scaled_mm`` behind separate quantise passes) gains little on
parts whose memory passes are the expensive part: on the RTX PRO 5000 (1.1 TB/s) each quantise pass over the ``[N*N, 512]`` rows
is 2 ms, and the fp8 output projection loses the residual-in-epilogue fusion of the bf16 path.  This member keeps the same contract
(``LIFERNEL_FP8=1`` / ``LIFERNEL_FP8=triangle_attention``, numerics class approx: e4m3 operands with per-row activation and
per-output-channel weight scales, fp32 accumulation, the stock bf16 rounding points) but produces the e4m3 operands where their
bf16 values are made:

* ``_ln_fp8_bias_kernel``: the pair LayerNorm emits the normalised rows as e4m3 + one fp32 scale per row (``s = rowmax|y_bf16| / 448``,
  quantised from the bf16 values the bf16 path projects) and, from the same bf16 rows, the 16-head triangle bias (fp32 dot, bf16);
  reads a transposed input in place.  No bf16 copy of the normalised tensor is written.
* the packed ``q|k|v|gate`` projection: ``torch._scaled_mm`` on those rows (per-row / per-channel scales, bf16 result).
* ``_gated_fp8_kernel``: ``bf16(bf16(sigmoid(gate)) * out)`` (the stock gate arithmetic) emitted as e4m3 rows + scales.
* ``_fp8_residual_projection_kernel``: the output projection on e4m3 operands with the pair residual added in the epilogue
  (``bf16(bf16(acc * s_row * s_col) + z)``), writing a transposed problem back into the row-major layout like
  ``ops.residual_projection``.

``fp8_triangle_attention_hooks(weights, device, residual=..., starting=...)`` returns the ``triangle_attention_update_torch`` hooks.
Per-row scales travel beside the e4m3 tensors in a small registry keyed by storage address (row views of a registered tensor
resolve to the matching scale rows), because the reference re-views the tensors between hooks.
"""
from __future__ import annotations

import os

import torch

from opendde_kernel import arch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only installs
    triton = None

STATS = {"ln_calls": 0, "qkvg_calls": 0, "gate_calls": 0, "output_calls": 0}
FP8_MAX = 448.0
_WEIGHT_CACHE: dict = {}

# output-projection GEMM tiles (BM, BN, BK, warps, stages) per arch key; K = heads * head_dim (512 for OpenDDE v2)
OUT_TILES = {
    "*": dict(BM=128, BN=128, BK=64, num_warps=4, num_stages=3),
    "sm_120": dict(BM=64, BN=128, BK=64, num_warps=8, num_stages=4),     # RTX PRO 5000 sweep 2026-11-06 (N=1211, K=C=512): 5.4 ms vs bf16 fused 11.2 under the same clocks
    "sm_90": dict(BM=64, BN=256, BK=64, num_warps=8, num_stages=4),      # H20-3e sweep 2026-11-06 (N=1211, K=C=512): 3.08 ms (the "*" tile 3.38; cuBLAS _scaled_mm + add 4.01)
}
_LN_CFG = (32, 8)          # rows per program, warps (C <= 512)
_GATE_CFG = (32, 4)


def requested() -> bool:
    return arch.fp8_requested("triangle_attention") and os.environ.get("LIFERNEL_FP8_ATTENTION_FUSED", "1") == "1"


def supported(device) -> bool:
    prof = arch.profile(device)
    return triton is not None and prof is not None and prof.cc >= (8, 9) and hasattr(torch, "_scaled_mm")


# ---------------------------------------------------------------------------------------------------------------------------
# scale registry: e4m3 row tensors -> fp32 per-row scales (views of registered storage resolve by address)
# ---------------------------------------------------------------------------------------------------------------------------
class _Scales:
    def __init__(self):
        self.entries: list = []

    def register(self, q: torch.Tensor, scales: torch.Tensor, rows: int, C: int) -> None:
        self.entries = [e for e in self.entries if e[0] != q.data_ptr()][-8:]
        self.entries.append((q.data_ptr(), rows, C, scales))

    def lookup(self, view: torch.Tensor, C: int) -> torch.Tensor:
        ptr = view.data_ptr()
        n = view.numel() // C
        for base, rows, c, scales in reversed(self.entries):
            if c == C and base <= ptr < base + rows * C and (ptr - base) % C == 0:
                r0 = (ptr - base) // C
                if r0 + n <= rows:
                    return scales[r0:r0 + n]
        raise RuntimeError("fp8 attention: no row scales registered for this tensor (the hooks must run in the reference order)")


_SCALES = _Scales()


def quantized_weight(w: torch.Tensor):
    """``(w_q, s)``: ``w [N, K]`` quantised per output row to e4m3 with fp32 scales (``rowmax|w| / 448``), cached by identity/version."""
    key = (w.data_ptr(), tuple(w.shape), str(w.device), getattr(w, "_version", 0))
    hit = _WEIGHT_CACHE.get(key)
    if hit is not None and hit[0]() is not None:
        return hit[1], hit[2]
    import weakref

    wf = w.detach().float()
    s = wf.abs().amax(dim=1).clamp_min(1e-12) / FP8_MAX
    w_q = (wf / s[:, None]).to(torch.float8_e4m3fn).contiguous()
    if len(_WEIGHT_CACHE) > 256:
        _WEIGHT_CACHE.clear()
    _WEIGHT_CACHE[key] = (weakref.ref(w), w_q, s.contiguous())
    return w_q, s.contiguous()


if triton is not None:

    @triton.jit
    def _ln_fp8_bias_kernel(X, W, B, Q, S, WB, BIAS, M, N2, C, H, eps, sx0, sx1, sq0, sbias_h,
                            HAS_W: tl.constexpr, HAS_B: tl.constexpr, BM: tl.constexpr, CK: tl.constexpr, HB: tl.constexpr):
        # rows m = i * N2 + j of a logical [N1, N2, C] view of X (element (i, j, c) at X + i * sx0 + j * sx1 + c)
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
        yb = y.to(tl.bfloat16)                                                   # the bf16 rows the bf16 path projects
        # triangle bias from the bf16 rows (fp32 accumulate, one bf16 rounding -- the stock GEMM's rounding points)
        offs_h = tl.arange(0, HB)
        h_ok = offs_h < H
        wb = tl.load(WB + offs_h[None, :].to(tl.int64) * C + offs_c[:, None], mask=h_ok[None, :] & c_ok[:, None], other=0.0)
        acc = tl.dot(yb, wb)
        tl.store(BIAS + offs_h[None, :].to(tl.int64) * sbias_h + offs_m[:, None], acc.to(BIAS.dtype.element_ty), mask=m_ok[:, None] & h_ok[None, :])
        # e4m3 rows + per-row scale of the same bf16 values
        yf = yb.to(tl.float32)
        amax = tl.max(tl.where(ok, tl.abs(yf), 0.0), 1)
        s = tl.maximum(amax, 1e-12) / 448.0
        q = (yf / s[:, None]).to(tl.float8e4nv)
        tl.store(Q + offs_m[:, None] * sq0 + offs_c[None, :], q, mask=ok)
        tl.store(S + offs_m, s, mask=m_ok)

    @triton.jit
    def _gated_fp8_kernel(O, G, Q, S, M, C, so0, sg0, sq0, BM: tl.constexpr, CK: tl.constexpr):
        # h[m, :] = bf16(bf16(sigmoid(g)) * o) (the stock gate arithmetic), emitted as e4m3 + per-row scale
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BM + tl.arange(0, BM)
        m_ok = offs_m < M
        offs_c = tl.arange(0, CK)
        c_ok = offs_c < C
        ok = m_ok[:, None] & c_ok[None, :]
        o = tl.load(O + offs_m[:, None] * so0 + offs_c[None, :], mask=ok, other=0.0).to(tl.float32)
        g = tl.load(G + offs_m[:, None] * sg0 + offs_c[None, :], mask=ok, other=0.0).to(tl.float32)
        gate = (1.0 / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
        h = (o * gate).to(tl.bfloat16).to(tl.float32)
        amax = tl.max(tl.where(ok, tl.abs(h), 0.0), 1)
        s = tl.maximum(amax, 1e-12) / 448.0
        q = (h / s[:, None]).to(tl.float8e4nv)
        tl.store(Q + offs_m[:, None] * sq0 + offs_c[None, :], q, mask=ok)
        tl.store(S + offs_m, s, mask=m_ok)

    @triton.jit
    def _fp8_residual_projection_kernel(H, SH, W, SW, Z, O, M, N2, K, C, stride_hm, stride_wn, sz0, sz1, so0, so1,
                                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # H [M, K] e4m3 rows (row m = i * N2 + j) with scales SH [M]; W [C, K] e4m3 with scales SW [C]; Z / O element (i, j, c) at
        # base + i * s0 + j * s1 + c.  out = bf16(bf16(acc * sh * sw) + z): the stock GEMM-then-add rounding points.
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        m_ok = offs_m < M
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            ht = tl.load(H + offs_m[:, None] * stride_hm + offs_k[None, :], mask=m_ok[:, None], other=0.0)
            wt = tl.load(W + offs_n[None, :].to(tl.int64) * stride_wn + offs_k[:, None])
            acc = tl.dot(ht, wt, acc)
        sh = tl.load(SH + offs_m, mask=m_ok, other=0.0)
        sw = tl.load(SW + offs_n)
        upd = (acc * sh[:, None] * sw[None, :]).to(tl.bfloat16).to(tl.float32)
        i = offs_m // N2
        j = offs_m - i * N2
        z = tl.load(Z + (i * sz0 + j * sz1)[:, None] + offs_n[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
        s = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=r,r,r", [upd, z], dtype=tl.float32, is_pure=True, pack=1)
        tl.store(O + (i * so0 + j * so1)[:, None] + offs_n[None, :], s.to(O.dtype.element_ty), mask=m_ok[:, None])


def _out_tiles(device) -> dict:
    override = os.environ.get("LIFERNEL_FP8_ATTENTION_OUT_TILES", "").strip()
    if override:
        bm, bn, bk, w, s = (int(v) for v in override.split(","))
        return dict(BM=bm, BN=bn, BK=bk, num_warps=w, num_stages=s)
    prof = arch.profile(device)
    return dict(OUT_TILES.get(prof.arch_key if prof is not None else "*", OUT_TILES["*"]))


# ---------------------------------------------------------------------------------------------------------------------------
# the passes
# ---------------------------------------------------------------------------------------------------------------------------
def layer_norm_fp8_bias(x: torch.Tensor, norm_weight, norm_bias, eps: float, bias_weight: torch.Tensor):
    """``(q, scales, bias)``: e4m3 rows of ``LayerNorm(x)`` [N1, N2, C] (contiguous in x's row order, a transposed view read in
    place) with fp32 per-row scales, and the triangle bias [H, N1, N2] bf16 from the same bf16 rows."""
    if x.dim() != 3 or x.stride(-1) != 1 or x.dtype is not torch.bfloat16:
        raise NotImplementedError("fp8 attention LayerNorm needs a bf16 [N1, N2, C] tensor with a unit channel stride")
    n1, n2, C = x.shape
    H = int(bias_weight.shape[0])
    if not (16 <= H <= 64) or C > 4096 or C % 8:
        raise NotImplementedError(f"fp8 attention LayerNorm: H={H}, C={C} outside the served range")
    M = n1 * n2
    q = torch.empty(M, C, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(M, dtype=torch.float32, device=x.device)
    bias = torch.empty(H, M, dtype=torch.bfloat16, device=x.device)
    wb = bias_weight.detach()
    if wb.dtype is not torch.bfloat16 or wb.stride(1) != 1:
        wb = wb.to(torch.bfloat16).contiguous()
    w = norm_weight if norm_weight is not None else q
    b = norm_bias if norm_bias is not None else q
    BM, warps = _LN_CFG if C <= 512 else (16, 8)
    _ln_fp8_bias_kernel[(triton.cdiv(M, BM),)](x, w, b, q, scales, wb, bias, M, n2, C, H, float(eps), x.stride(0), x.stride(1), q.stride(0), bias.stride(0),
                                               HAS_W=norm_weight is not None, HAS_B=norm_bias is not None,
                                               BM=BM, CK=triton.next_power_of_2(C), HB=max(16, triton.next_power_of_2(H)), num_warps=warps)
    STATS["ln_calls"] += 1
    q3 = q.view(n1, n2, C)
    _SCALES.register(q, scales, M, C)
    return q3, scales, bias.view(H, n1, n2)


def scaled_mm_rows(q: torch.Tensor, scales: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``dequant(q) @ weight^T`` on cuBLASLt's e4m3 GEMM: ``q [rows, K]`` e4m3 with per-row ``scales``, ``weight [N, K]`` (quantised per
    output channel, cached); bf16 result ``[rows, N]``."""
    w_q, s_w = quantized_weight(weight)
    return torch._scaled_mm(q, w_q.t(), scale_a=scales[:, None], scale_b=s_w[None, :], out_dtype=torch.bfloat16)


def gated_fp8(out: torch.Tensor, gate: torch.Tensor):
    """``bf16(bf16(sigmoid(gate)) * out)`` for ``[rows, C]`` operands (gate may be a column slice of a wider tensor), as e4m3 rows + scales."""
    M, C = out.shape
    if out.stride(1) != 1 or gate.stride(1) != 1 or gate.shape != out.shape:
        raise NotImplementedError("gated_fp8 needs [rows, C] operands with unit channel strides")
    q = torch.empty(M, C, dtype=torch.float8_e4m3fn, device=out.device)
    scales = torch.empty(M, dtype=torch.float32, device=out.device)
    BM, warps = _GATE_CFG
    _gated_fp8_kernel[(triton.cdiv(M, BM),)](out, gate, q, scales, M, C, out.stride(0), gate.stride(0), q.stride(0), BM=BM, CK=triton.next_power_of_2(C), num_warps=warps)
    STATS["gate_calls"] += 1
    _SCALES.register(q, scales, M, C)
    return q, scales


def output_projection_fp8(h_q: torch.Tensor, scales: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """``bf16(bf16(dequant(h_q) @ weight^T) + residual)`` in one launch; ``h_q [N1, N2, K]`` e4m3 rows, ``residual [N1, N2, C]`` bf16
    with any (unit-channel) strides; the result has residual's shape and the row layout of a fresh tensor of its storage order."""
    N1, N2, K = h_q.shape
    C = weight.shape[0]
    M = N1 * N2
    w_q, s_w = quantized_weight(weight)
    if residual.stride(0) >= residual.stride(1):
        out = torch.empty(N1, N2, C, dtype=torch.bfloat16, device=h_q.device)
    else:
        out = torch.empty(N2, N1, C, dtype=torch.bfloat16, device=h_q.device).transpose(0, 1)
    cfg = _out_tiles(h_q.device)
    if K % cfg["BK"] or C % cfg["BN"]:
        raise NotImplementedError(f"fp8 output projection: K={K}, C={C} not multiples of the tiles {cfg}")
    grid = (triton.cdiv(M, cfg["BM"]), C // cfg["BN"])
    _fp8_residual_projection_kernel[grid](h_q, scales, w_q, s_w, residual, out, M, N2, K, C, h_q.stride(1), w_q.stride(0),
                                          residual.stride(0), residual.stride(1), out.stride(0), out.stride(1),
                                          BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    STATS["output_calls"] += 1
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# the hooks
# ---------------------------------------------------------------------------------------------------------------------------
def fp8_triangle_attention_hooks(weights, device, *, residual=None, starting: bool = True) -> dict | None:
    """``triangle_attention_update_torch`` hooks of this member, or ``None`` when not requested / not supported.  With ``residual``
    (the pair tensor the update is added to, in the caller's layout) the output projection adds it in its epilogue; the caller must
    then treat the result as ``residual + update``."""
    if not requested() or not supported(device):
        return None
    from opendde_kernel.api import _research_packed_qkvg_weight

    packed = _research_packed_qkvg_weight(weights)
    width = int(weights.q_weight.shape[0])
    gate_cache: list = [None]
    residual_rows = None if residual is None else (residual if starting else residual.transpose(-2, -3))

    def normalized_bias(value, norm_weight, norm_bias, bias_weight, eps):
        q3, _scales, bias = layer_norm_fp8_bias(value, norm_weight, norm_bias, eps, bias_weight)
        return q3, bias.unsqueeze(-4)                                  # [.., 1, H, I, J]

    def qkvg_projection(query_input, _q_weight, _k_weight, _v_weight):
        STATS["qkvg_calls"] += 1
        C = query_input.shape[-1]
        rows = query_input.reshape(-1, C)
        projected = scaled_mm_rows(rows, _SCALES.lookup(rows, C), packed).view(*query_input.shape[:-1], 4 * width)
        query, key, value, gate = projected.split((width,) * 4, dim=-1)
        gate_cache[0] = gate
        return query, key, value

    def gate(_query_input, _gate_weight, attention_output):
        g = gate_cache[0]
        gate_cache[0] = None
        if g is None:
            raise RuntimeError("fp8 QKVG projection did not populate the gate")
        rows = attention_output.reshape(-1, attention_output.shape[-1])
        if rows.stride(1) != 1:
            rows = rows.contiguous()
        q, _scales = gated_fp8(rows, g.reshape(-1, g.shape[-1]))
        return q.view(attention_output.shape)

    def output_projection(update, output_weight):
        STATS["output_calls"] += 0
        K = update.shape[-1]
        rows = update.reshape(-1, K)
        scales = _SCALES.lookup(rows, K)
        if residual_rows is not None and update.dim() == 3 and residual_rows.shape[:2] == update.shape[:2]:
            return output_projection_fp8(update, scales, output_weight, residual_rows)
        out = scaled_mm_rows(rows, scales, output_weight).view(*update.shape[:-1], output_weight.shape[0])
        return out if residual_rows is None else residual_rows + out

    return {"_normalized_triangle_bias_impl": normalized_bias, "_qkv_projection_impl": qkvg_projection,
            "_gated_linear_impl": gate, "_output_projection_impl": output_projection}
