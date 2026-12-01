"""Output projection with the residual add in the epilogue (portable Triton, inference).

The Pairformer updates its pair representation as ``z = z + Module(z)`` and every module ends in a ``[rows, K] x [K, C]`` output GEMM
(triangle attention: K = heads * head_dim; pair transition: K = 4C).  Stock inference issues the GEMM, writes the bf16 update, then
reads it back with ``z`` for the add: three N*N*C passes -- 4.1 ms per module at N=1211, C=512 on the RTX PRO 5000, whose 1.1 TB/s
make them 11 % of a Pairformer block.  This GEMM adds ``z`` in its epilogue with the stock rounding points -- ``bf16(bf16(h . W^T) + z)``,
the fp32 accumulator rounded to bf16 first, then the fp32 add of two bf16 values rounded once, exactly ``F.linear(h, W) + z`` -- and
writes the sum once.

Rows are addressed as ``(i, j)`` pairs with two strides for ``z`` and for the output, so the ending-node attention, which computes in
the transposed pair layout, writes its result straight back into the original layout (no transpose copy either way)::

    out = projection_with_residual(h, w, z)                      # h [N1, N2, K] bf16 (contiguous rows), w [C, K], z [N1, N2, C] (any strides)
    out = projection_with_residual(h, w, z.transpose(0, 1))      # out has z.transpose(0, 1)'s shape and the strides of a fresh row-major
                                                                 # tensor of z's layout: out.transpose(0, 1) is contiguous

Numerics: bf16-ulp class (K-summation order of the GEMM; the rounding points are the stock ones).  Tiles come from a small
per-architecture table (``TILES``; ``LIFERNEL_RESIDUAL_PROJECTION_TILES="BM,BN,BK,warps,stages"`` overrides).
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only installs
    triton = None

STATS = {"calls": 0}

# (BM, BN, BK, warps, stages) per (arch key, K class): K=512 (attention output, C=512) and K=2048 (pair transition output, 4C).
TILES = {
    # RTX PRO 5000 sweep 2026-11-06 (N=1211, C=512): K=512 5.21 ms vs cuBLAS GEMM 5.3-5.7 + add 3.7 ms; K=2048 17.6 ms vs 15.4 + 2.7 (not served)
    "sm_120": {512: dict(BM=128, BN=256, BK=32, num_warps=8, num_stages=4), 2048: dict(BM=128, BN=256, BK=32, num_warps=8, num_stages=3)},
    # H20-3e sweep 2026-11-06 (N=1211, C=512): K=512 5.47 ms (the default tile 5.49; cuBLAS addmm 6.23, GEMM + add 6.56); 72 candidates within 2 %
    "sm_90": {512: dict(BM=64, BN=128, BK=64, num_warps=4, num_stages=3)},
    # A800-SXM4-80GB sweep 2026-11-06 (N=1211, C=512, 84 tiles each): K=512 5.5 ms row-major / 4.5 ms on the transposed (ending-node)
    # residual vs the default tile 5.8 ms and cuBLAS GEMM 4.0 + add 2.5 ms; K=2048 13.1 ms vs cuBLAS GEMM 12.5 + add 2.4 ms (served:
    # the pair transition's residual).  Bitwise equal to the default tile.
    "sm_80": {512: dict(BM=64, BN=256, BK=64, num_warps=4, num_stages=3), 2048: dict(BM=128, BN=256, BK=64, num_warps=8, num_stages=3)},
}
_DEFAULT = dict(BM=128, BN=128, BK=64, num_warps=4, num_stages=3)


def _tiles(K: int, device) -> dict:
    override = os.environ.get("LIFERNEL_RESIDUAL_PROJECTION_TILES", "").strip()
    if override:
        bm, bn, bk, w, s = (int(v) for v in override.split(","))
        return dict(BM=bm, BN=bn, BK=bk, num_warps=w, num_stages=s)
    from opendde_kernel import arch

    prof = arch.profile(device)
    sub = TILES.get(prof.arch_key if prof is not None else "", {})
    return dict(sub.get(K, sub.get(512, _DEFAULT)))


if triton is not None:

    @triton.jit
    def _residual_projection_kernel(H, W, Z, O, M, N2, K, C, stride_hm, stride_wn, sz0, sz1, so0, so1,
                                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # H [M, K] rows (row m = i * N2 + j); W [C, K]; Z / O element (i, j, c) at Z + i * sz0 + j * sz1 + c (same for O)
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        m_ok = offs_m < M
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            ht = tl.load(H + offs_m[:, None] * stride_hm + offs_k[None, :], mask=m_ok[:, None], other=0.0)      # [BM, BK]
            wt = tl.load(W + offs_n[None, :].to(tl.int64) * stride_wn + offs_k[:, None])                          # [BK, BN]
            acc = tl.dot(ht, wt, acc)
        i = offs_m // N2
        j = offs_m - i * N2
        zrow = i * sz0 + j * sz1
        orow = i * so0 + j * so1
        z = tl.load(Z + zrow[:, None] + offs_n[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
        upd = acc.to(tl.bfloat16).to(tl.float32)                                                                   # the stock GEMM output is bf16
        # the add as an explicit round-to-nearest fp32 add (never contracted into an FMA with the accumulator)
        s = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=r,r,r", [upd, z], dtype=tl.float32, is_pure=True, pack=1)
        tl.store(O + orow[:, None] + offs_n[None, :], s.to(O.dtype.element_ty), mask=m_ok[:, None])


def admits(h: torch.Tensor, w: torch.Tensor, z: torch.Tensor) -> bool:
    """CUDA bf16 ``h [N1, N2, K]`` with contiguous rows, ``w [C, K]`` bf16, ``z [N1, N2, C]`` bf16 with a unit channel stride and
    16-byte aligned row strides; K and C multiples of the tiles."""
    if triton is None or not (h.is_cuda and w.is_cuda and z.is_cuda):
        return False
    if h.dtype is not torch.bfloat16 or w.dtype is not torch.bfloat16 or z.dtype is not torch.bfloat16:
        return False
    if h.dim() != 3 or z.dim() != 3 or w.dim() != 2 or h.shape[:2] != z.shape[:2] or w.shape[1] != h.shape[2] or w.shape[0] != z.shape[2]:
        return False
    if h.stride(2) != 1 or h.stride(1) != h.shape[2] or h.stride(0) != h.shape[1] * h.shape[2] or z.stride(2) != 1 or w.stride(1) != 1:
        return False
    if z.stride(0) % 8 or z.stride(1) % 8:
        return False
    cfg = _tiles(int(h.shape[2]), h.device)
    return h.shape[2] % cfg["BK"] == 0 and z.shape[2] % cfg["BN"] == 0


def projection_with_residual(h: torch.Tensor, w: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """``bf16(bf16(h @ w^T) + z)`` as one launch; the result has ``z``'s shape and the row layout of a fresh contiguous tensor of
    ``z``'s *storage* order (a transposed ``z`` gives a transposed view of a contiguous result).  Raises for inputs :func:`admits`
    rejects (callers keep the unfused GEMM + add)."""
    if not admits(h, w, z):
        raise NotImplementedError("projection_with_residual: unsupported layout/dtype (see admits)")
    N1, N2, K = h.shape
    C = w.shape[0]
    M = N1 * N2
    if z.stride(0) >= z.stride(1):                       # z row-major (i outer): the output is a fresh contiguous [N1, N2, C]
        out = torch.empty(N1, N2, C, dtype=torch.bfloat16, device=h.device)
    else:                                                # z is a transposed view (j outer): the output is the transposed view of a fresh [N2, N1, C]
        out = torch.empty(N2, N1, C, dtype=torch.bfloat16, device=h.device).transpose(0, 1)
    cfg = _tiles(K, h.device)
    grid = (triton.cdiv(M, cfg["BM"]), C // cfg["BN"])
    _residual_projection_kernel[grid](h, w, z, out, M, N2, K, C, h.stride(1), w.stride(0), z.stride(0), z.stride(1), out.stride(0), out.stride(1),
                                      BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    STATS["calls"] += 1
    return out


def reference(h: torch.Tensor, w: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """The stock arithmetic: bf16 GEMM, then the bf16 add (for tests)."""
    return torch.nn.functional.linear(h, w) + z
