# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
"""Research-only copies of own FPF epilogues; never installed automatically.

Original bundled FPF attribution is retained in NOTICE and PROTENIX_LICENSE.
No NVIDIA implementation source is included. All dot/layout/residual code is
unchanged; only the BF16 projection/sigmoid/masked-gate rounding chain changes.
"""
import triton
import triton.language as tl
import torch
from triton.language.extra.cuda import libdevice
from .kernels import _dot
from opendde_kernel.ops.row_layer_norm import _welford_combine


def source_ln_rows(z, weight, bias, eps):
    from opendde_kernel.ops.row_layer_norm import _run_welford
    return _run_welford(z, weight, bias, eps).reshape(-1, 512)


def source_ln_cols(x, weight, bias, n, padded_n, eps):
    rows = n * n
    output = torch.empty((rows, 512), device=x.device, dtype=torch.bfloat16)
    mean = torch.empty(rows, device=x.device, dtype=torch.float32)
    rstd = torch.empty_like(mean)
    _welford512_cols[(rows,)](x, weight, bias, output, mean, rstd, n, padded_n,
                              eps=float(eps), num_warps=4, enable_fp_fusion=True)
    return output

# Frozen own source SHA256: 6c4603f9281d7d2456d5265470f5ea2bc51d9a6a9feade4aa43fb20295506369

@triton.jit(do_not_specialize=["XS", "PLANE"])
def native_round_proj9(xin_ptr, wp_ptr, wg_ptr, mask_ptr, ab_ptr, N, XS, PLANE, NKT,
             C: tl.constexpr, HAS_MASK: tl.constexpr, PREC: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid = tl.program_id(1)
    i = pid // NKT
    kt = pid - i * NKT
    offs_k = kt * BM + tl.arange(0, BM)
    k_ok = offs_k < N
    rows = (i * N + offs_k).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc_p = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        offs_c = k0 + tl.arange(0, BK)
        xt = tl.load(xin_ptr + rows[:, None] * C + offs_c[None, :], mask=k_ok[:, None], other=0.0)     # [BM, BK]
        wp = tl.load(wp_ptr + offs_n[None, :] * C + offs_c[:, None])                                 # [BK, BN] (transposed addressing)
        wg = tl.load(wg_ptr + offs_n[None, :] * C + offs_c[:, None])
        acc_p = _dot(xt, wp, acc_p, PREC)
        acc_g = _dot(xt, wg, acc_g, PREC)
    acc_p = acc_p.to(tl.bfloat16).to(tl.float32)
    acc_g = acc_g.to(tl.bfloat16).to(tl.float32)
    g = tl.div_rn(1.0, 1.0 + libdevice.exp(-acc_g)).to(tl.bfloat16).to(tl.float32)
    if HAS_MASK:
        mk = tl.load(mask_ptr + rows, mask=k_ok, other=0.0).to(tl.float32)
        g = (mk[:, None] * g).to(tl.bfloat16).to(tl.float32)
    o = (g * acc_p).to(tl.bfloat16)
    dst = ab_ptr + offs_n[None, :].to(tl.int64) * PLANE + i.to(tl.int64) * XS + offs_k[:, None].to(tl.int64)
    tl.store(dst, o.to(ab_ptr.dtype.element_ty), mask=k_ok[:, None])

@triton.jit(do_not_specialize=["XSA"])
def native_round_proj14(xin_ptr, wpg_ptr, mask_ptr, ab_ptr, N, XSA, NKT,
              C: tl.constexpr, HAS_MASK: tl.constexpr, PREC: tl.constexpr, ALIGNED: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Interleaved single-accumulator A' (0.86 ms GEMM @705 = 302 TF/s): the weight is the row-interleaved [4C, C] matrix
    # (row 2n = p_in[n], row 2n+1 = g_in[n]; a pure layout copy), so ONE tl.dot per K step with N = BN covers BN/2 output channels and the
    # (p, g) pair of each channel lands in adjacent accumulator columns (tl.reshape + tl.split).  Same arithmetic as _k_proj9: every output
    # column is the same K-ordered dot product, fp32 accumulate, fp32 sigmoid, one rounding to the plane dtype.
    # ALIGNED (FAST planes, XS % 8 == 0): XSA = XS // 8, transposed 16-byte-aligned store; else (EXACT planes, XS = N): XSA = XS, _k_proj9 store.
    # grid: (4C/BN, N*NKT)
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
        xt = tl.load(xin_ptr + rows[:, None] * C + offs_c[None, :], mask=k_ok[:, None], other=0.0)     # [BM, BK]
        wt = tl.load(wpg_ptr + offs_n[None, :] * C + offs_c[:, None])                                # [BK, BN] interleaved (p, g) columns
        acc = _dot(xt, wt, acc, PREC)
    pg = tl.reshape(acc, (BM, BN // 2, 2))
    p, gg = tl.split(pg)
    p = p.to(tl.bfloat16).to(tl.float32)
    gg = gg.to(tl.bfloat16).to(tl.float32)
    g = tl.div_rn(1.0, 1.0 + libdevice.exp(-gg)).to(tl.bfloat16).to(tl.float32)
    if HAS_MASK:
        mk = tl.load(mask_ptr + rows, mask=k_ok, other=0.0).to(tl.float32)
        g = (mk[:, None] * g).to(tl.bfloat16).to(tl.float32)
    o = (g * p).to(tl.bfloat16)
    offs_no = pid_n * (BN // 2) + tl.arange(0, BN // 2)
    if ALIGNED:
        oT = tl.trans(o.to(ab_ptr.dtype.element_ty))                                                 # [BN/2, BM], k contiguous
        dst = ab_ptr + offs_no[:, None].to(tl.int64) * PLANE + i.to(tl.int64) * XS + offs_k[None, :]
        if (kt + 1) * BM <= N:
            tl.store(dst, oT)
        else:
            tl.store(dst, oT, mask=k_ok[None, :])
    else:
        dst = ab_ptr + offs_no[None, :].to(tl.int64) * PLANE + i.to(tl.int64) * XS + offs_k[:, None].to(tl.int64)
        tl.store(dst, o.to(ab_ptr.dtype.element_ty), mask=k_ok[:, None])

@triton.jit
def native_round_out9(xo_ptr, xin_ptr, z_ptr, wpo_ptr, wgo_ptr, out_ptr, M,
            C: tl.constexpr, RESIDUAL: tl.constexpr, PREC: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    m_ok = offs_m < M
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc_p = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        offs_c = k0 + tl.arange(0, BK)
        xo = tl.load(xo_ptr + offs_m[:, None] * C + offs_c[None, :], mask=m_ok[:, None], other=0.0)
        xi = tl.load(xin_ptr + offs_m[:, None] * C + offs_c[None, :], mask=m_ok[:, None], other=0.0)
        wpo = tl.load(wpo_ptr + offs_n[None, :] * C + offs_c[:, None])                                # [BK, BN] from row-major [C, C]
        wgo = tl.load(wgo_ptr + offs_n[None, :] * C + offs_c[:, None])
        acc_p = _dot(xo, wpo, acc_p, PREC)
        acc_g = _dot(xi, wgo, acc_g, PREC)
    acc_p = acc_p.to(tl.bfloat16).to(tl.float32)
    acc_g = acc_g.to(tl.bfloat16).to(tl.float32)
    g = tl.div_rn(1.0, 1.0 + libdevice.exp(-acc_g)).to(tl.bfloat16).to(tl.float32)
    o = (g * acc_p).to(xo_ptr.dtype.element_ty)
    if RESIDUAL:
        zr = tl.load(z_ptr + offs_m[:, None] * C + offs_n[None, :], mask=m_ok[:, None], other=0.0)
        # the residual add as an explicit round-to-nearest PTX add (never contracted into an FMA with the g*p product): the launch keeps fp fusion ON
        o = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=r,r,r", [o.to(tl.float32), zr.to(tl.float32)], dtype=tl.float32, is_pure=True, pack=1).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * C + offs_n[None, :], o.to(out_ptr.dtype.element_ty), mask=m_ok[:, None])

@triton.jit(do_not_specialize=["N","Np"])
def _welford512_cols(X,W,B,Y,Mean,Rstd,N,Np,eps:tl.constexpr):
 row=tl.program_id(0).to(tl.int64);c=tl.arange(0,512)
 x=tl.load(X+c.to(tl.int64)*(Np.to(tl.int64)*Np)+(row//N)*Np+row%N).to(tl.float32)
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
