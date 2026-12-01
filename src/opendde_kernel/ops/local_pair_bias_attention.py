"""Windowed (local) attention with an atom-pair bias computed in-kernel: the AtomTransformer member of the kernel family.

OpenDDE's atom transformer (AF3 Algorithm 7, 24 with local windows) attends each block of ``n_queries`` atoms to the
``n_keys`` atoms centred on it, with a per-pair bias ``linear_nobias_z(layernorm_z(p))`` from the dense atom-pair tensor
``p [..., n_blocks, n_queries, n_keys, c_pair]``.  The PyTorch path materialises the bias (a LayerNorm over 16 channels plus
a ``[3M, 16] x [16, H]`` GEMM), pads and unfolds K/V into ``[.., H, n_blocks, n_keys, D]`` copies, builds a -inf pad bias,
and runs chunked SDPA -- some 30 kernels per block.  This Triton kernel does it in one launch:

    out[n, b*nq + i, h, :] = softmax_j( q[n, b*nq+i, h, :] . k[n, j, h, :] + bias[n, b, i, j-j0, h] ) @ v[n, j, h, :]
    bias = bf16( bf16(LayerNorm_c(p[n, b, i, jj, :])) . W[h, :] ),   j = j0 + jj,  j0 = b*nq - (nk - nq) // 2

Keys outside ``[0, N_atom)`` (OpenDDE's zero padding with a -inf bias) are masked; queries past ``N_atom`` are not computed.
``q`` is pre-scaled exactly like ``Attention._prep_qkv`` (``bf16(q / sqrt(D))``).  q/k/v are read in place from the packed
projection ``[.., N_atom, W]`` (any row width, e.g. the merged ``[q | k | v | g]`` GEMM output) through strides; the output is
written ``[.., N_atom, H, D]`` in the input dtype.  Numerics: fp32 accumulation everywhere, probabilities rounded to the input
dtype before PV like every flash kernel; the pair bias is rounded to bf16 exactly where OpenDDE rounds it.

Portable Triton (``tl.dot`` on mma.sync / wgmma / tcgen05 as Triton selects), one code path for every architecture.
"""
from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # Optional accelerator; the reference remains importable.
    triton = None
    tl = None

from opendde_kernel import arch

# One portable member (every cc >= 8.0 part, one configuration: BK=32 key chunks, 4 warps, 2 stages) plus the PyTorch reference
# (CPU, or forced with LIFERNEL_LOCAL_PAIR_BIAS_ATTENTION_MEMBER=reference).
FAMILY = arch.register_family(arch.KernelFamily(
    "local_pair_bias_attention",
    [
        arch.Member("triton", load=lambda: "triton", supports=arch.cc_at_least((8, 0), "bf16 tensor cores") & arch.needs_triton((3, 0)),
                    priority=20, numerics="class", note="portable Triton member (windowed attention, bias LayerNorm + projection in-kernel)"),
        arch.Member("reference", load=lambda: "reference", priority=0, numerics="reference", note="PyTorch reference"),
    ],
    description="atom-transformer local attention with the atom-pair bias computed in-kernel (diffusion module)",
))


_local_pair_bias_attention_kernel = None
if triton is not None:
    @triton.jit
    def _local_pair_bias_attention_kernel(
        Q, K, V, P, W, LNW, O,
        N_atom, n_blocks, eps, sqrt_d,
        sq_n, sq_t, sq_h,                   # q strides: sample, token, head (element stride 1 within a head)
        sk_n, sk_t, sk_h,
        sv_n, sv_t, sv_h,
        sp_n, sp_b, sp_i, sp_j,             # p strides: sample, block, query, key (channel stride 1)
        so_n, so_t, so_h,
        H: tl.constexpr, D: tl.constexpr, NQ: tl.constexpr, NK: tl.constexpr, C: tl.constexpr, BK: tl.constexpr,
        HAS_LNW: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        h = pid % H
        b = (pid // H) % n_blocks
        n = pid // (H * n_blocks)
        q0 = b * NQ
        j0 = q0 - (NK - NQ) // 2
        offs_i = tl.arange(0, NQ).to(tl.int64)
        offs_d = tl.arange(0, D).to(tl.int64)
        offs_c = tl.arange(0, C).to(tl.int64)
        offs_jj = tl.arange(0, BK).to(tl.int64)
        qi = q0 + offs_i
        q_ok = qi < N_atom
        q = tl.load(Q + n * sq_n + qi[:, None] * sq_t + h * sq_h + offs_d[None, :], mask=q_ok[:, None], other=0.0)
        q = (q.to(tl.float32) / sqrt_d).to(q.dtype)                                    # Attention._prep_qkv: bf16(q / sqrt(D))
        w = tl.load(W + h * C + offs_c).to(tl.float32)                                # projection row of this head (bf16 values)
        if HAS_LNW:
            lnw = tl.load(LNW + offs_c).to(tl.float32)
        m_i = tl.full([NQ], float("-inf"), tl.float32)
        l_i = tl.zeros([NQ], tl.float32)
        acc = tl.zeros([NQ, D], tl.float32)
        for kb in range(0, NK, BK):
            jj = kb + offs_jj
            j = j0 + jj
            k_ok = (j >= 0) & (j < N_atom)
            k = tl.load(K + n * sk_n + j[:, None] * sk_t + h * sk_h + offs_d[None, :], mask=k_ok[:, None], other=0.0)
            v = tl.load(V + n * sv_n + j[:, None] * sv_t + h * sv_h + offs_d[None, :], mask=k_ok[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k), out_dtype=tl.float32)                           # [NQ, BK]
            # pair bias: LayerNorm over the C channels of p[n, b, i, jj, :], then the dot with this head's projection row
            pp = tl.load(P + n * sp_n + b * sp_b + offs_i[:, None, None] * sp_i + jj[None, :, None] * sp_j + offs_c[None, None, :],
                         mask=q_ok[:, None, None] & k_ok[None, :, None], other=0.0).to(tl.float32)      # [NQ, BK, C]
            mean = tl.sum(pp, 2) / C
            xc = pp - mean[:, :, None]
            var = tl.sum(xc * xc, 2) / C
            xn = xc * (1.0 / tl.sqrt(var + eps))[:, :, None]
            if HAS_LNW:
                xn = xn * lnw[None, None, :]
            xn = xn.to(tl.bfloat16).to(tl.float32)                                      # LayerNorm output stored in bf16 by OpenDDE
            bias = tl.sum(xn * w[None, None, :], 2).to(tl.bfloat16).to(tl.float32)      # bf16 GEMM output
            s = s + bias
            s = tl.where(k_ok[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)                      # a key chunk entirely outside the atoms
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(s - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_new
        out = acc / l_i[:, None]
        tl.store(O + n * so_n + qi[:, None] * so_t + h * so_h + offs_d[None, :], out.to(O.dtype.element_ty), mask=q_ok[:, None])


def local_pair_bias_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, p: torch.Tensor, proj_weight: torch.Tensor,
                              norm_weight: torch.Tensor | None, *, eps: float, n_queries: int, n_keys: int,
                              out: torch.Tensor | None = None) -> torch.Tensor:
    """q, k, v: ``[NS, N_atom, H, D]`` views (last dim contiguous); p: ``[NS, n_blocks, n_queries, n_keys, C]`` (C contiguous);
    proj_weight ``[H, C]``; norm_weight ``[C]`` or None.  Returns ``[NS, N_atom, H, D]`` in q's dtype."""
    if __import__('os').environ.get('LIFERNEL_COMPACT_NATIVE_LOCAL_ATTENTION') == '1':
        from opendde_kernel.ops.compact_native_local_attention import run
        return run(q,k,v,p,proj_weight,norm_weight,eps=eps,n_queries=n_queries,n_keys=n_keys,out=out)
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("local attention requires equal [NS,N,H,D] Q/K/V")
    if n_queries <= 0 or n_keys < n_queries or (n_keys - n_queries) % 2:
        raise ValueError("local attention requires positive symmetric query/key windows")
    if q.shape[1] == 0 or eps <= 0:
        raise ValueError("local attention requires nonempty atoms and positive epsilon")
    NS, N_atom, H, D = q.shape
    n_blocks = (N_atom + n_queries - 1) // n_queries
    if p.shape != (NS, n_blocks, n_queries, n_keys, proj_weight.shape[1]) and p.shape[0] == 1:
        p = p.expand(NS, *p.shape[1:])
    if p.shape != (NS, n_blocks, n_queries, n_keys, proj_weight.shape[1]):
        raise ValueError("local pair tensor does not match the declared window geometry")
    if proj_weight.shape[0] != H:
        raise ValueError("pair projection head count does not match QKV")
    C = proj_weight.shape[1]
    from opendde_kernel.execution_mode import explicit_training_enabled

    tensors = (q, k, v, p, proj_weight) + (() if norm_weight is None else (norm_weight,))
    accelerated = (
        triton is not None and q.is_cuda and q.dtype is torch.bfloat16
        and not explicit_training_enabled()
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        and all(t.device == q.device for t in tensors)
        and k.dtype == q.dtype and v.dtype == q.dtype
        and all(t.stride(-1) == 1 for t in (q, k, v, p))
        and D >= 16 and n_queries >= 16
        and not D & (D - 1) and C > 0 and not C & (C - 1)
        and not n_queries & (n_queries - 1) and n_keys % 32 == 0
    )
    # Separate opt-in source-math member. Unsupported contracts keep the existing route.
    import os
    if accelerated and os.environ.get("LIFERNEL_SOURCE_NATIVE_PV_LOCAL", "0") == "1":
        from .source_native_pv_local_attention import STATS as source_local_stats, supports, source_native_pv_local_attention
        if supports(q,k,v,p,proj_weight,norm_weight,eps=eps,n_queries=n_queries,n_keys=n_keys,out=out):
            return source_native_pv_local_attention(q,k,v,p,proj_weight,norm_weight,
                eps=eps,n_queries=n_queries,n_keys=n_keys,out=out)
        source_local_stats["declines"] += 1
    if not accelerated or FAMILY.member(q.device)[0] != "triton":
        result = reference_local_pair_bias_attention(q, k, v, p, proj_weight, norm_weight,
                                                     eps=eps, n_queries=n_queries, n_keys=n_keys)
        if out is not None:
            if out.shape != result.shape or out.dtype != result.dtype or out.device != result.device:
                raise ValueError("output buffer must match the local attention output")
            out.copy_(result)
            return out
        return result
    if out is None:
        out = torch.empty(NS, N_atom, H, D, dtype=q.dtype, device=q.device)
    elif out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise ValueError("output buffer must match the local attention output")
    if out.stride(-1) != 1:
        raise ValueError("accelerated output requires contiguous head elements")
    w = proj_weight.detach().to(q.dtype).contiguous()                               # the bf16 weight autocast would feed the GEMM
    lnw = norm_weight.detach().float().contiguous() if norm_weight is not None else w
    BK = 32
    grid = (NS * n_blocks * H,)
    _local_pair_bias_attention_kernel[grid](
        q, k, v, p, w, lnw, out, N_atom, n_blocks, float(eps), math.sqrt(D),
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
        p.stride(0), p.stride(1), p.stride(2), p.stride(3), out.stride(0), out.stride(1), out.stride(2),
        H=H, D=D, NQ=n_queries, NK=n_keys, C=C, BK=BK, HAS_LNW=norm_weight is not None, num_warps=4, num_stages=2,
    )
    return out


def reference_local_pair_bias_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, p: torch.Tensor, proj_weight: torch.Tensor,
                                        norm_weight: torch.Tensor | None, *, eps: float, n_queries: int, n_keys: int) -> torch.Tensor:
    """Plain-PyTorch reference of :func:`local_pair_bias_attention` (any device; fp32 math, bf16 rounding where the kernel rounds)."""
    import torch.nn.functional as F

    NS, N_atom, H, D = q.shape
    n_blocks = (N_atom + n_queries - 1) // n_queries
    if p.shape[0] == 1 and NS != 1:
        p = p.expand(NS, *p.shape[1:])
    pn = F.layer_norm(p.float(), (p.shape[-1],), None if norm_weight is None else norm_weight.float(), None, eps)
    pn = pn.to(torch.bfloat16).float()
    bias = (pn @ proj_weight.to(q.dtype).float().t()).to(torch.bfloat16).float()          # [NS, NB, NQ, NK, H]
    qs = (q.float() / math.sqrt(D)).to(q.dtype).float()
    pad_left = (n_keys - n_queries) // 2
    out = torch.zeros(NS, n_blocks * n_queries, H, D, dtype=torch.float32, device=q.device)
    for b in range(n_blocks):
        q0 = b * n_queries
        j = torch.arange(q0 - pad_left, q0 - pad_left + n_keys, device=q.device)
        ok = (j >= 0) & (j < N_atom)
        jc = j.clamp(0, N_atom - 1)
        qi = min(n_queries, N_atom - q0)
        qb = qs[:, q0:q0 + qi]                                                              # [NS, qi, H, D]
        kb, vb = k[:, jc].float(), v[:, jc].float()                                        # [NS, NK, H, D]
        s = torch.einsum("nihd,njhd->nhij", qb, kb) + bias[:, b, :qi].permute(0, 3, 1, 2)
        s = s.masked_fill(~ok[None, None, None, :], float("-inf"))
        pr = torch.softmax(s, -1).to(q.dtype).float()
        out[:, q0:q0 + qi] = torch.einsum("nhij,njhd->nihd", pr, vb)
    return out[:, :N_atom].to(q.dtype)
