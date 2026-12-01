"""fpf_trimul.fp8_stages -- the opt-in e4m3 variants of the two GEMM stages (A' / C') and the LayerNorm passes that feed them.

Same pipeline as kernels.trimul_forward (S_in -> A' -> B -> S_out -> C'), but the two dual gated GEMMs run on fp8 tensor cores:
    S_in : x_in = LN_in(z) rounded to the compute dtype (bf16), then quantised per row:  q_in = round(x_in / s_in), s_in = rowmax|x_in| / 448
    A'   : ab = sigmoid(q_in . g_q) * (q_in . p_q) * s_in * s_w  -> the bf16 planes (unchanged layout); the contraction B stays bf16 cuBLAS
    S_out: x_out = LN_out(x)^T rounded to bf16, quantised per (i, j) row:  q_out, s_out
    C'   : out = sigmoid((q_in . g_out_q) s_in s_g) * ((q_out . p_out_q) s_out s_p)  (+ z residual, the stock double rounding)
Weights are quantised once per output channel (row of W: s = rowmax|w| / 448) and cached in the packed weight dict.  fp32 accumulation,
the bf16 rounding points of the bf16 stages: the only change is the e4m3 operand precision (3 mantissa bits; numerics class "approx").
Measured on the H20-3e (bf16 dense ~148 TFLOPS, fp8 ~296): A' 21.8 -> ~11.5 ms, C' 10.8 -> ~6 ms at N=1211, C=512.
"""
import torch, triton, triton.language as tl

FP8_MAX = 448.0
# tiles per architecture key (DeviceProfile.tuning_keys order: variant key, arch key, then "*"); other sessions add rows, the kernels
# are shared.  sm_90: H20-3e sweep 2026-11-06 at N=1211 C=512 (A' 10.9 ms vs bf16 21.8, C' 5.7 vs 10.8); sm_120: RTX PRO 5000 (sm120 branch).
TILES_BY_ARCH = {
    "*": {"A": dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=3), "C": dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=3)},
    "sm_90": {"A": dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=3), "C": dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=3)},
    "sm_120": {"A": dict(BM=128, BN=128, BK=64, num_warps=4, num_stages=3), "C": dict(BM=64, BN=128, BK=64, num_warps=4, num_stages=3)},
}
LN_TILES = {"LN": dict(BM=8, num_warps=2), "LNO": dict(BM=64, num_warps=8)}
TILES = dict(TILES_BY_ARCH["*"], **LN_TILES)          # the shipped defaults (kept for callers that read TILES directly)


def _tile(stage: str, device=None) -> dict:
    """The ``stage`` ("A" | "C") tile for the device: the first of its tuning keys with a row, else the default."""
    try:
        from opendde_kernel.arch.device import profile as _profile

        prof = _profile(device)
        keys = tuple(prof.tuning_keys) if prof is not None else ()
    except Exception:  # noqa: BLE001 - the vendored kernels stay usable without the arch package
        keys = ()
    for key in keys:
        row = TILES_BY_ARCH.get(key)
        if row and stage in row:
            return dict(row[stage])
    return dict(TILES_BY_ARCH["*"][stage])


@triton.jit
def _k_ln_rows_fp8(z_ptr, lnw_ptr, lnb_ptr, xq_ptr, sx_ptr, M, C, eps, BM: tl.constexpr, CK: tl.constexpr):
    # q[m, :], s[m] = quantise(LN(z[m, :]) rounded to z.dtype) -- the e4m3 form of kernels._k_ln_rows' x_in
    pid = tl.program_id(0)
    offs_m = pid.to(tl.int64) * BM + tl.arange(0, BM)
    m_ok = offs_m < M
    offs_c = tl.arange(0, CK)
    c_ok = offs_c < C
    ok = m_ok[:, None] & c_ok[None, :]
    zt = tl.load(z_ptr + offs_m[:, None] * C + offs_c[None, :], mask=ok, other=0.0)
    zf = zt.to(tl.float32)
    mean = tl.sum(zf, 1) / C
    d = tl.where(ok, zf - mean[:, None], 0.0)
    rstd = tl.rsqrt(tl.sum(d * d, 1) / C + eps)
    w = tl.load(lnw_ptr + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    b = tl.load(lnb_ptr + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    x = ((zf - mean[:, None]) * rstd[:, None] * w[None, :] + b[None, :]).to(zt.dtype).to(tl.float32)
    amax = tl.max(tl.where(ok, tl.abs(x), 0.0), 1)
    s = tl.maximum(amax, 1e-12) / 448.0
    q = (x / s[:, None]).to(tl.float8e4nv)
    tl.store(xq_ptr + offs_m[:, None] * C + offs_c[None, :], q, mask=ok)
    tl.store(sx_ptr + offs_m, s, mask=m_ok)


@triton.jit
def _k_ln_cols_T_fp8(x_ptr, lnw_ptr, lnb_ptr, xq_ptr, sx_ptr, N, Np, C, NJT, eps, BM: tl.constexpr, CK: tl.constexpr):
    # q[i*N + j, d], s[i*N + j] = quantise(LN_d(x[d, i, j]) rounded to x.dtype) -- the e4m3 form of kernels._k_ln_cols_T's x_out
    pid = tl.program_id(0)
    i = pid // NJT
    jt = pid - i * NJT
    offs_j = jt * BM + tl.arange(0, BM)
    j_ok = offs_j < N
    offs_c = tl.arange(0, CK)
    c_ok = offs_c < C
    ok = c_ok[:, None] & j_ok[None, :]
    xt = tl.load(x_ptr + offs_c[:, None].to(tl.int64) * (Np * Np) + i.to(tl.int64) * Np + offs_j[None, :], mask=ok, other=0.0)   # [CK, BM]
    xf = xt.to(tl.float32)
    mean = tl.sum(xf, 0) / C
    d = tl.where(ok, xf - mean[None, :], 0.0)
    rstd = tl.rsqrt(tl.sum(d * d, 0) / C + eps)
    w = tl.load(lnw_ptr + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    b = tl.load(lnb_ptr + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    xo = ((xf - mean[None, :]) * rstd[None, :] * w[:, None] + b[:, None]).to(xt.dtype).to(tl.float32)   # [CK, BM]
    amax = tl.max(tl.where(ok, tl.abs(xo), 0.0), 0)
    s = tl.maximum(amax, 1e-12) / 448.0
    q = (xo / s[None, :]).to(tl.float8e4nv)
    offs_m = i.to(tl.int64) * N + offs_j
    tl.store(xq_ptr + offs_m[None, :] * C + offs_c[:, None], q, mask=ok)
    tl.store(sx_ptr + offs_m, s, mask=j_ok)


@triton.jit(do_not_specialize=["XSA"])
def _k_proj14_fp8(xq_ptr, sx_ptr, wq_ptr, sw_ptr, mask_ptr, ab_ptr, N, XSA, NKT,
                  C: tl.constexpr, HAS_MASK: tl.constexpr, ALIGNED: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # kernels._k_proj14 on e4m3 operands: X [N*N, C] e4m3 + per-row scales, W [4C, C] e4m3 row-interleaved (p, g) + per-row scales
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NKT
    kt = pid - i * NKT
    if ALIGNED:
        XS = XSA * 8
    else:
        XS = XSA
    PLANE = XS * XS
    offs_k = kt * BM + tl.arange(0, BM)
    k_ok = offs_k < N
    rows = (i * N + offs_k).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        offs_c = k0 + tl.arange(0, BK)
        xt = tl.load(xq_ptr + rows[:, None] * C + offs_c[None, :], mask=k_ok[:, None], other=0.0)     # [BM, BK] e4m3
        wt = tl.load(wq_ptr + offs_n[None, :] * C + offs_c[:, None])                                 # [BK, BN] e4m3
        acc = tl.dot(xt, wt, acc)
    sx = tl.load(sx_ptr + rows, mask=k_ok, other=0.0)
    sw = tl.load(sw_ptr + offs_n)
    acc = acc * sx[:, None] * sw[None, :]
    pg = tl.reshape(acc, (BM, BN // 2, 2))
    p, gg = tl.split(pg)
    g = 1.0 / (1.0 + tl.exp(-gg))
    o = g * p
    if HAS_MASK:
        mk = tl.load(mask_ptr + rows, mask=k_ok, other=0.0).to(tl.float32)
        o = o * mk[:, None]
    offs_no = pid_n * (BN // 2) + tl.arange(0, BN // 2)
    if ALIGNED:
        oT = tl.trans(o.to(ab_ptr.dtype.element_ty))
        dst = ab_ptr + offs_no[:, None].to(tl.int64) * PLANE + i.to(tl.int64) * XS + offs_k[None, :]
        if (kt + 1) * BM <= N:
            tl.store(dst, oT)
        else:
            tl.store(dst, oT, mask=k_ok[None, :])
    else:
        dst = ab_ptr + offs_no[None, :].to(tl.int64) * PLANE + i.to(tl.int64) * XS + offs_k[:, None].to(tl.int64)
        tl.store(dst, o.to(ab_ptr.dtype.element_ty), mask=k_ok[:, None])


@triton.jit
def _k_out9_fp8(xoq_ptr, so_ptr, xinq_ptr, si_ptr, z_ptr, wpoq_ptr, spo_ptr, wgoq_ptr, sgo_ptr, out_ptr, M,
                C: tl.constexpr, RESIDUAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # kernels._k_out9 on e4m3 operands: x_out / x_in rows with per-row scales, p_out / g_out [C, C] with per-row (output channel) scales
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    m_ok = offs_m < M
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc_p = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        offs_c = k0 + tl.arange(0, BK)
        xo = tl.load(xoq_ptr + offs_m[:, None] * C + offs_c[None, :], mask=m_ok[:, None], other=0.0)
        xi = tl.load(xinq_ptr + offs_m[:, None] * C + offs_c[None, :], mask=m_ok[:, None], other=0.0)
        wpo = tl.load(wpoq_ptr + offs_n[None, :] * C + offs_c[:, None])
        wgo = tl.load(wgoq_ptr + offs_n[None, :] * C + offs_c[:, None])
        acc_p = tl.dot(xo, wpo, acc_p)
        acc_g = tl.dot(xi, wgo, acc_g)
    so = tl.load(so_ptr + offs_m, mask=m_ok, other=0.0)
    si = tl.load(si_ptr + offs_m, mask=m_ok, other=0.0)
    acc_p = acc_p * so[:, None] * tl.load(spo_ptr + offs_n)[None, :]
    acc_g = acc_g * si[:, None] * tl.load(sgo_ptr + offs_n)[None, :]
    g = 1.0 / (1.0 + tl.exp(-acc_g))
    o = (g * acc_p).to(tl.bfloat16)
    if RESIDUAL:
        zr = tl.load(z_ptr + offs_m[:, None] * C + offs_n[None, :], mask=m_ok[:, None], other=0.0)
        o = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=r,r,r", [o.to(tl.float32), zr.to(tl.float32)], dtype=tl.float32, is_pure=True, pack=1).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * C + offs_n[None, :], o.to(out_ptr.dtype.element_ty), mask=m_ok[:, None])


# ----------------------------------------------------------------------------------------------------------------------
# host side
# ----------------------------------------------------------------------------------------------------------------------
def quantized_weight(w: dict, name: str, source: torch.Tensor):
    """``(w_q, s)`` for the 2-D weight ``source`` quantised per output row to e4m3, cached in the packed weight dict under ``name``."""
    kq, ks = name + "_q8", name + "_s8"
    if kq not in w:
        wf = source.detach().float()
        s = wf.abs().amax(dim=1).clamp_min(1e-12) / FP8_MAX
        w[kq] = (wf / s[:, None]).to(torch.float8_e4m3fn).contiguous()
        w[ks] = s.contiguous()
    return w[kq], w[ks]


CUDA_GRID_Y_MAX = 65535


def _fit_grid_y(cfg: dict, programs_for_bm) -> dict:
    """The tile at the smallest height (BM, then 2x, 4x) whose launch grid axis 1 (``programs_for_bm(BM)``) stays within CUDA's
    limit -- the fp8 form of trimul._schedule_grid: the arithmetic of every output element is unchanged, only the blocking."""
    cfg = dict(cfg)
    while programs_for_bm(cfg["BM"]) > CUDA_GRID_Y_MAX and cfg["BM"] < 512:
        cfg["BM"] *= 2
        if cfg["BM"] >= 256:
            cfg["num_warps"] = max(cfg["num_warps"], 8)
    if programs_for_bm(cfg["BM"]) > CUDA_GRID_Y_MAX:
        raise ValueError(f"fp8 TriMul stage: no tile height keeps the launch grid within CUDA's limit ({cfg})")
    return cfg


def ln_rows(z: torch.Tensor, w: dict, M: int, C: int, eps: float, cfg: dict | None = None):
    cfg = cfg or LN_TILES["LN"]
    xq = torch.empty(M, C, dtype=torch.float8_e4m3fn, device=z.device)
    sx = torch.empty(M, dtype=torch.float32, device=z.device)
    _k_ln_rows_fp8[(triton.cdiv(M, cfg["BM"]),)](z, w["ln_in_w"], w["ln_in_b"], xq, sx, M, C, eps, BM=cfg["BM"], CK=triton.next_power_of_2(C), num_warps=cfg["num_warps"])
    return xq, sx


def ln_cols_T(x: torch.Tensor, w: dict, N: int, Np: int, C: int, eps: float, cfg: dict | None = None):
    cfg = cfg or LN_TILES["LNO"]
    M = N * N
    xq = torch.empty(M, C, dtype=torch.float8_e4m3fn, device=x.device)
    sx = torch.empty(M, dtype=torch.float32, device=x.device)
    njt = triton.cdiv(N, cfg["BM"])
    _k_ln_cols_T_fp8[(N * njt,)](x, w["ln_out_w"], w["ln_out_b"], xq, sx, N, Np, C, njt, eps, BM=cfg["BM"], CK=triton.next_power_of_2(C), num_warps=cfg["num_warps"])
    return xq, sx


def proj14(xq, sx, w: dict, wpg: torch.Tensor, mask_flat, ab: torch.Tensor, N: int, Np: int, nkt: int, C: int, cfg: dict | None = None):
    cfg = _fit_grid_y(cfg or _tile("A", xq.device), lambda bm: N * triton.cdiv(N, bm))
    nkt = triton.cdiv(N, cfg["BM"])
    wq, sw = quantized_weight(w, "pg_in_I", wpg)
    aligned = (Np % 8 == 0)
    assert (4 * C) % cfg["BN"] == 0 and C % cfg["BK"] == 0
    _k_proj14_fp8[((4 * C) // cfg["BN"], N * nkt)](xq, sx, wq, sw, mask_flat if mask_flat is not None else sx, ab, N, Np // 8 if aligned else Np, nkt,
                                                   C=C, HAS_MASK=mask_flat is not None, ALIGNED=aligned,
                                                   BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])


def out9(xoq, so, xinq, si, z: torch.Tensor, w: dict, out: torch.Tensor, M: int, C: int, residual: bool, cfg: dict | None = None):
    cfg = _fit_grid_y(cfg or _tile("C", xoq.device), lambda bm: triton.cdiv(M, bm))
    wpo, spo = quantized_weight(w, "p_out", w["p_out"])
    wgo, sgo = quantized_weight(w, "g_out", w["g_out"])
    assert C % cfg["BN"] == 0 and C % cfg["BK"] == 0
    try:
        _k_out9_fp8[(C // cfg["BN"], triton.cdiv(M, cfg["BM"]))](xoq, so, xinq, si, z, wpo, spo, wgo, sgo, out, M,
                                                                C=C, RESIDUAL=residual, BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"],
                                                                num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    except Exception as error:
        desc = {k: (tuple(v.shape), str(v.dtype), tuple(v.stride())) for k, v in dict(xoq=xoq, so=so, xinq=xinq, si=si, z=z, wpo=wpo, spo=spo, wgo=wgo, sgo=sgo, out=out).items()}
        raise RuntimeError(f"fp8 C' launch failed: M={M} C={C} residual={residual} grid={(C // cfg['BN'], triton.cdiv(M, cfg['BM']))} cfg={cfg} {desc}") from error
