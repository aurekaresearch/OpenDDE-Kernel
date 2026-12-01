"""Fused pair transition for inference (portable Triton; one member of the ``pair_transition`` kernel family).

OpenDDE's ``Transition`` (AF3 algorithm 11) on the pair representation is, per row of ``[N*N, C]``::

    x = LayerNorm(z); a = x Wa^T; b = x Wb^T; h = silu(a) * b; out = h Wo^T          (C=384, hidden 4C=1536)

Stock inference issues this as LayerNorm, two GEMMs, an in-place SiLU, an in-place multiply and the output GEMM, materialising
``a`` and ``b`` (each ``[N*N, 4C]``: 4.5 GB at N=1204) and reading them back three times.  The fused member computes ``h`` in
one Triton GEMM whose weight is the row-interleaved ``[Wa; Wb]`` (row 2n = Wa[n], row 2n+1 = Wb[n]), so each ``tl.dot`` yields
the (a, b) pair of a hidden channel in adjacent accumulator columns; the SiLU-gate epilogue rounds exactly where PyTorch does
(``a`` and ``b`` to bf16, ``silu(a)`` to bf16, the product to bf16) and stores ``h`` once.  The LayerNorm stays the module's own
(apex / torch, its bits unchanged) and the output GEMM is cuBLAS, so the only arithmetic difference from the stock path is the
K-summation order of the two input GEMMs (fp32 accumulation either way: bf16-ulp class).

    h = swiglu_projection(x, w_a, w_b)                     # [rows, C] bf16 -> [rows, 4C] bf16
    out = pair_transition_forward(z, layernorm, w_a, w_b, w_o, chunk_rows=...)   # the whole module forward, row-chunked

Tiles come from a per-architecture table (``TABLE``; ``LIFERNEL_PAIR_TRANSITION_TILES="BM,BN,BK,warps,stages"`` overrides) and
can be swept on an unseen device with :func:`tune` (``LIFERNEL_TUNE=sweep`` at warm-up, or ``python -m opendde_kernel.arch --tune``).
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os

import torch

from opendde_kernel import arch
from opendde_kernel.arch.tuning import AUTOTUNER, TuningTable

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only installs
    triton = None

STATS = {"calls": 0, "rows": 0, "fallbacks": 0}
_CONVERGED_PROJECTION = ContextVar("lifernel_converged_swiglu_projection", default=None)


@contextmanager
def converged_projection_scope(hits):
    """Apply the screened SM120 tile only inside the owned main-stack call."""
    token = _CONVERGED_PROJECTION.set(hits)
    try:
        yield
    finally:
        _CONVERGED_PROJECTION.reset(token)

# (BM rows x BN interleaved output columns = BN/2 hidden channels) x BK of C per step.  Memory per pipelined stage:
# (BM*BK + BK*BN) * 2 bytes.  Seeds: the FPF TriMul A' sweeps (same dual-GEMM shape) on H100/H200, A100 and B200; sm_120 from the
# RTX PRO 5000's 101 KB shared-memory class; everything else the default, which fits every cc >= 8.0 part.
TILES = {
    "sm_80": dict(BM=128, BN=256, BK=64, num_warps=8, num_stages=3),     # A800 sweep 2026-11-06, N=1211 C=512: 32.1 ms (192 TF/s) vs 43.1 ms (143 TF/s) with the A100 C=384 tile 64x128x64 w4 s3
    "sm_86": dict(BM=64, BN=128, BK=32, num_warps=4, num_stages=2),
    "sm_89": dict(BM=64, BN=128, BK=32, num_warps=4, num_stages=2),
    "sm_90": dict(BM=128, BN=128, BK=64, num_warps=4, num_stages=3),
    "sm_100": dict(BM=128, BN=128, BK=64, num_warps=4, num_stages=3),
    "sm_120": dict(BM=64, BN=128, BK=64, num_warps=4, num_stages=2),
}
_DEFAULT = dict(BM=64, BN=128, BK=32, num_warps=4, num_stages=2)
_SAFE = dict(BM=64, BN=64, BK=32, num_warps=4, num_stages=2)


def _smem_estimate(cfg: dict, shape_class: str = "*") -> int:
    return cfg["num_stages"] * (cfg["BM"] * cfg["BK"] + cfg["BK"] * cfg["BN"]) * 2 + 1024


TABLE = TuningTable(
    "pair_transition", "*", keys=("BM", "BN", "BK", "num_warps", "num_stages"), default=_DEFAULT,
    table={k: {"*": dict(v)} for k, v in TILES.items()},
    provenance={"sm_90": "H200 C=384 sweep 2026-11-05 (FPF A' geometry)", "sm_80": "A800 C=512 sweep 2026-11-06 (72 tiles; 148 KB of the 163 KB budget)",
                "sm_100": "B200 FPF A' sweep 2026-08-28", "sm_120": "RTX PRO 5000 shared-memory class (untuned)"},
    smem_bytes=_smem_estimate, fallback=_SAFE,
)
_TILE_CACHE: dict = {}


def _tiles(prof: arch.DeviceProfile) -> dict:
    if os.environ.get(TABLE.env, "").strip():
        return TABLE.lookup(prof)[0]
    key = (prof.index, prof.cc)
    hit = _TILE_CACHE.get(key)
    if hit is None:
        hit = _TILE_CACHE[key] = AUTOTUNER.resolve(TABLE, prof)
    return hit[0]


if triton is not None:

    @triton.jit
    def _swiglu_projection_kernel(X, W, H, M, C, stride_xm, stride_wn, stride_hm,
                                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # X [M, C] bf16 rows (LayerNorm output); W [4C*2, C] row-interleaved (a, b); H [M, 4C] bf16.
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        m_ok = offs_m < M
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, C, BK):
            offs_k = k0 + tl.arange(0, BK)
            xt = tl.load(X + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :], mask=m_ok[:, None], other=0.0)   # [BM, BK]
            wt = tl.load(W + offs_n[None, :].to(tl.int64) * stride_wn + offs_k[:, None])                                  # [BK, BN]
            acc = tl.dot(xt, wt, acc)
        pairs = tl.reshape(acc, (BM, BN // 2, 2))
        a, b = tl.split(pairs)
        a = a.to(tl.bfloat16).to(tl.float32)                                 # the stock GEMM outputs are bf16
        b = b.to(tl.bfloat16).to(tl.float32)
        sa = (a / (1.0 + tl.exp(-a))).to(tl.bfloat16).to(tl.float32)         # silu_ in place on the bf16 tensor
        h = (sa * b).to(H.dtype.element_ty)                                  # b *= a, rounded once
        offs_h = pid_n * (BN // 2) + tl.arange(0, BN // 2)
        tl.store(H + offs_m[:, None].to(tl.int64) * stride_hm + offs_h[None, :], h, mask=m_ok[:, None])


    @triton.jit
    def _swiglu_projection_fp8_kernel(X, SX, W, SW, H, M, C, stride_xm, stride_wn, stride_hm,
                                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # X [M, C] e4m3 rows with per-row scales SX [M]; W [4C*2, C] e4m3 row-interleaved (a, b) with per-row scales SW [8C];
        # acc = (x_q . w_q) * sx * sw reproduces the bf16 GEMM to e4m3 precision; the SwiGLU epilogue is the bf16 member's.
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        m_ok = offs_m < M
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, C, BK):
            offs_k = k0 + tl.arange(0, BK)
            xt = tl.load(X + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :], mask=m_ok[:, None], other=0.0)
            wt = tl.load(W + offs_n[None, :].to(tl.int64) * stride_wn + offs_k[:, None])
            acc = tl.dot(xt, wt, acc)
        sx = tl.load(SX + offs_m, mask=m_ok, other=0.0)
        sw = tl.load(SW + offs_n)
        acc = acc * sx[:, None] * sw[None, :]
        pairs = tl.reshape(acc, (BM, BN // 2, 2))
        a, b = tl.split(pairs)
        a = a.to(tl.bfloat16).to(tl.float32)
        b = b.to(tl.bfloat16).to(tl.float32)
        sa = (a / (1.0 + tl.exp(-a))).to(tl.bfloat16).to(tl.float32)
        h = (sa * b).to(H.dtype.element_ty)
        offs_h = pid_n * (BN // 2) + tl.arange(0, BN // 2)
        tl.store(H + offs_m[:, None].to(tl.int64) * stride_hm + offs_h[None, :], h, mask=m_ok[:, None])


# ---------------------------------------------------------------------------------------------------------------------------
# opt-in fp8 member (LIFERNEL_FP8=1 or LIFERNEL_FP8=pair_transition[,...]): both GEMMs on e4m3 tensor cores, 2x the bf16 rate on
# parts whose bf16 tensor throughput binds (H20: 279 vs 142 TFLOPS measured).  NUMERICS CHANGE: the LayerNorm output and the hidden
# activation are quantised per row to e4m3 (3 mantissa bits, scale = rowmax/448), the weights per output channel; fp32 accumulation
# and the bf16 rounding points of the stock path are kept.  On random N(0,1) data the hidden tensor differs from the bf16 member by
# ~5 % RMS; the e2e structure effect is what the accuracy guardrail measures -- this member is never selected unless requested.
# ---------------------------------------------------------------------------------------------------------------------------
# per-architecture tiles of the fp8 SwiGLU GEMM, keyed like the tuning tables (DeviceProfile.tuning_keys: variant key, then arch
# key, then "*"); other sessions add rows here (sm_120: RTX PRO 5000 sweep by the sm120 branch), the kernel is shared.
FP8_TILES = {
    "*": dict(BM=128, BN=128, BK=64, num_warps=4, num_stages=3),
    "sm_90": dict(BM=128, BN=128, BK=64, num_warps=4, num_stages=3),       # H20-3e sweep 2026-11-06, N=1211 C=512: 22.1 ms (279 TF/s)
    "sm_120": dict(BM=64, BN=256, BK=64, num_warps=4, num_stages=3),       # RTX PRO 5000 (6.5 ms vs 9.7 ms with the sm_90 tile)
}
_FP8_ENV = "LIFERNEL_FP8"
_FP8_WEIGHT_CACHE: dict = {}


def fp8_requested(family: str = "pair_transition") -> bool:
    return arch.fp8_requested(family)


def _fp8_tiles(device=None) -> dict:
    override = os.environ.get("LIFERNEL_PAIR_TRANSITION_FP8_TILES", "").strip()
    if override:
        from opendde_kernel.arch.tuning import parse_override

        return parse_override(override, ("BM", "BN", "BK", "num_warps", "num_stages"))
    prof = arch.profile(device)
    for key in (prof.tuning_keys if prof is not None else ()):
        if key in FP8_TILES:
            return dict(FP8_TILES[key])
    return dict(FP8_TILES["*"])


def quantize_weight_fp8(w: torch.Tensor):
    """``(w_q, s)``: ``w [N, K]`` quantised per output row to e4m3 with fp32 scales ``s [N] = rowmax|w| / 448``, cached by identity."""
    key = (w.data_ptr(), tuple(w.shape), str(w.dtype), str(w.device), getattr(w, "_version", 0))
    hit = _FP8_WEIGHT_CACHE.get(key)
    if hit is not None and hit[0]() is not None:
        return hit[1], hit[2]
    import weakref

    wf = w.detach().float()
    s = wf.abs().amax(dim=1).clamp_min(1e-12) / 448.0
    w_q = (wf / s[:, None]).to(torch.float8_e4m3fn).contiguous()
    if len(_FP8_WEIGHT_CACHE) > 64:
        _FP8_WEIGHT_CACHE.clear()
    _FP8_WEIGHT_CACHE[key] = (weakref.ref(w), w_q, s)
    return w_q, s


def swiglu_projection_fp8_quantized(x_q: torch.Tensor, s_x: torch.Tensor, w_ab: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """``silu(x Wa^T) * (x Wb^T)`` from the e4m3 rows ``x_q`` with per-row scales ``s_x`` and the interleaved bf16 weight (quantised
    per output channel, cached); the SwiGLU epilogue rounds where the bf16 member does."""
    rows, C = x_q.shape
    hidden = w_ab.shape[0] // 2
    if out is None:
        out = torch.empty(rows, hidden, dtype=torch.bfloat16, device=x_q.device)
    w_q, s_w = quantize_weight_fp8(w_ab)
    cfg = _fp8_tiles(x_q.device)
    if C % cfg["BK"] or (2 * hidden) % cfg["BN"]:
        raise arch.Unsupported(f"fp8 pair transition C={C}, hidden={hidden}: not a multiple of the tiles {cfg}")
    grid = (triton.cdiv(rows, cfg["BM"]), (2 * hidden) // cfg["BN"])
    _swiglu_projection_fp8_kernel[grid](x_q, s_x, w_q, s_w, out, rows, C, x_q.stride(0), w_q.stride(0), out.stride(0),
                                        BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    STATS["calls"] += 1
    STATS["rows"] += rows
    return out


def swiglu_projection_fp8(x: torch.Tensor, w_ab: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """The projection-only entry (bench / warm): quantises the bf16 rows of ``x`` first."""
    from opendde_kernel.ops.row_layer_norm import quantize_rows_fp8

    x_q, s_x = quantize_rows_fp8(x if x.stride(1) == 1 else x.contiguous())
    return swiglu_projection_fp8_quantized(x_q, s_x, w_ab, out=out)


def output_projection_fp8(h: torch.Tensor, w_o: torch.Tensor) -> torch.Tensor:
    """``h Wo^T`` on cuBLAS's e4m3 GEMM with per-row (``h``) and per-output-channel (``Wo``) scales, bf16 result."""
    from opendde_kernel.ops.row_layer_norm import quantize_rows_fp8

    h_q, s_h = quantize_rows_fp8(h)
    wo_q, s_wo = quantize_weight_fp8(w_o)
    return torch._scaled_mm(h_q, wo_q.t(), scale_a=s_h[:, None], scale_b=s_wo[None, :], out_dtype=torch.bfloat16)


class _Fp8Transition:
    """The fp8 member: callable with the projection signature, plus the whole module forward (``fused_transition``) that
    quantises inside the LayerNorm pass and runs the output GEMM in fp8 as well."""

    name = "triton-fp8"

    def __call__(self, x, w_ab, *, out=None):
        return swiglu_projection_fp8(x, w_ab, out=out)

    def fused_transition(self, x: torch.Tensor, layernorm, w_ab: torch.Tensor, w_o: torch.Tensor, *, chunk_rows: int = 0,
                         residual: torch.Tensor | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
        from opendde_kernel.ops import row_layer_norm

        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        if flat.stride(1) != 1:
            flat = flat.contiguous()
        flat_res = None if residual is None else residual.reshape(-1, shape[-1])
        out = torch.empty_like(flat) if out is None else _out_rows(out, x)      # a caller's buffer is written in place
        params = _layer_norm_params(layernorm)
        w_o = w_o.detach()
        with torch.no_grad():
            step = chunk_rows if chunk_rows > 0 else flat.shape[0]
            for start in range(0, flat.shape[0], step):
                rows = flat[start:start + step]
                if params is not None and row_layer_norm.admits(rows):
                    weight, bias, eps = params
                    x_q, s_x = row_layer_norm.layer_norm_rows_fp8(rows, None if weight is None else weight.to(rows.dtype),
                                                                  None if bias is None else bias.to(rows.dtype), eps)
                else:
                    normalized = layernorm(rows).to(x.dtype)
                    x_q, s_x = row_layer_norm.quantize_rows_fp8(normalized)
                hidden = swiglu_projection_fp8_quantized(x_q, s_x, w_ab)
                del x_q, s_x
                projected = output_projection_fp8(hidden, w_o)
                del hidden
                if flat_res is not None:
                    projected.add_(flat_res[start:start + rows.shape[0]])
                out[start:start + rows.shape[0]] = projected
        return out.reshape(shape)


FP8_MEMBER = _Fp8Transition()


def interleaved_weight(w_a: torch.Tensor, w_b: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``[2 * 4C, C]`` with row 2n = w_a[n], row 2n+1 = w_b[n], in the compute dtype (a layout copy of the two weights)."""
    return torch.stack([w_a.detach().to(dtype), w_b.detach().to(dtype)], dim=1).reshape(-1, w_a.shape[1]).contiguous()


def swiglu_projection(x: torch.Tensor, w_ab: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """``silu(x @ w_a^T) * (x @ w_b^T)`` for ``x [rows, C]`` bf16 with the interleaved weight from :func:`interleaved_weight`.

    One Triton launch; ``rows`` is any size, ``C`` and the hidden width must be multiples of the tile sizes (C=384 / 4C=1536 with
    every table entry).  Inputs outside that (CPU, other dtypes) take the PyTorch formula with the same rounding points."""
    rows, C = x.shape
    hidden = w_ab.shape[0] // 2
    if out is None:
        out = torch.empty(rows, hidden, dtype=x.dtype, device=x.device)
    prof = arch.profile(x.device) if x.is_cuda else None
    if triton is None or prof is None or x.dtype is not torch.bfloat16 or w_ab.dtype is not torch.bfloat16:
        a = (x.float() @ w_ab[0::2].float().t()).to(torch.bfloat16)
        b = (x.float() @ w_ab[1::2].float().t()).to(torch.bfloat16)
        out.copy_(torch.nn.functional.silu(a) * b)
        STATS["fallbacks"] += 1
        return out
    hits = _CONVERGED_PROJECTION.get()
    use_converged = False
    if hits is not None:
        from opendde_kernel.integrations.converged_policy import PRO_PROJECTION_ROWS, PRO_PROJECTION_TILE

        use_converged = (
            prof.cc == (12, 0) and rows in PRO_PROJECTION_ROWS and C == 512
            and tuple(w_ab.shape) == (4096, 512) and tuple(out.shape) == (rows, 2048)
            and x.stride(1) == w_ab.stride(1) == out.stride(1) == 1
            and x.device == w_ab.device == out.device and out.dtype == x.dtype
            and not torch.is_grad_enabled() and prof.fits_smem(_smem_estimate(PRO_PROJECTION_TILE))
        )
    cfg = PRO_PROJECTION_TILE if use_converged else _tiles(prof)
    if C % cfg["BK"] or (2 * hidden) % cfg["BN"]:
        cfg = dict(_SAFE)
        if C % cfg["BK"] or (2 * hidden) % cfg["BN"]:
            raise arch.Unsupported(f"pair transition C={C}, hidden={hidden}: not a multiple of the tiles {cfg}")
    if x.stride(1) != 1:
        x = x.contiguous()
    grid = (triton.cdiv(rows, cfg["BM"]), (2 * hidden) // cfg["BN"])
    _swiglu_projection_kernel[grid](x, w_ab, out, rows, C, x.stride(0), w_ab.stride(0), out.stride(0),
                                    BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    STATS["calls"] += 1
    STATS["rows"] += rows
    if use_converged:
        hits[rows] = hits.get(rows, 0) + 1
    return out


def swiglu_projection_cublas(x: torch.Tensor, w_ab: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """The same ``silu(x Wa^T) * (x Wb^T)`` as :func:`swiglu_projection` on two cuBLAS GEMMs issued as one ``[rows, 8C]`` GEMM on the
    de-interleaved ``[Wa; Wb]`` weight, followed by the Triton SwiGLU of ``ops.diffusion_block_elementwise`` (one read of the packed
    projection, one write of ``h``).  Same rounding points; it writes and re-reads the ``8C`` projection but runs the GEMM at
    cuBLAS's per-architecture efficiency -- which member wins is measured per device (``FAMILY``, ``choose="bench"``)."""
    from opendde_kernel.ops.diffusion_block_elementwise import swiglu

    w_packed = _packed_from_interleaved(w_ab)
    projected = torch.nn.functional.linear(x, w_packed)
    h = swiglu(projected)
    if out is None:
        return h
    out.copy_(h)
    return out


_PACKED_CACHE: dict = {}


def _packed_from_interleaved(w_ab: torch.Tensor) -> torch.Tensor:
    """``[Wa; Wb]`` (a rows, then b rows) from the interleaved weight, cached by the interleaved tensor's identity."""
    key = (w_ab.data_ptr(), tuple(w_ab.shape), str(w_ab.dtype), str(w_ab.device), getattr(w_ab, "_version", 0))
    hit = _PACKED_CACHE.get(key)
    if hit is None or hit[0]() is None:
        import weakref

        packed = torch.cat([w_ab[0::2], w_ab[1::2]], dim=0).contiguous()
        _PACKED_CACHE.clear()
        _PACKED_CACHE[key] = (weakref.ref(w_ab), packed)
        return packed
    return hit[1]


def pair_transition_forward(x: torch.Tensor, layernorm, w_ab: torch.Tensor, w_o: torch.Tensor, *, chunk_rows: int = 524288,
                            projection=None, residual: torch.Tensor | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
    """The module forward for ``x [.., C]`` bf16: LayerNorm (the module's own) -> SwiGLU projection (the family's member for this
    device, or ``projection``) -> output GEMM, in row chunks of ``chunk_rows`` so the hidden tensor stays bounded
    (``[chunk_rows, 4C]`` bf16 = 1.6 GB at the default).  With ``residual`` (same shape as ``x``) the result is
    ``residual + transition(x)`` with the add in the output GEMM's epilogue (cuBLAS addmm: fp32 accumulator + residual, one
    rounding -- bf16-ulp class versus the separate add).  ``out`` (same shape as ``x``, contiguous rows) receives the result in
    place; every member honours it."""
    if projection is None:
        projection = FAMILY.impl(x.device) if x.is_cuda else None
        projection = swiglu_projection if projection is None else projection
    fused = getattr(projection, "fused_transition", None)
    if fused is not None:                        # a member that owns the whole forward (the fp8 member: LayerNorm+quantise, two fp8 GEMMs)
        return fused(x, layernorm, w_ab, w_o, chunk_rows=chunk_rows, residual=residual, out=out)
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    flat_res = None if residual is None else residual.reshape(-1, shape[-1])
    out = torch.empty_like(flat) if out is None else _out_rows(out, x)
    hidden = None
    with torch.no_grad():                       # inference member: the adapter routes training through the module's own forward
        w_o = w_o.detach().to(x.dtype)
        step = chunk_rows if chunk_rows > 0 else flat.shape[0]
        for start in range(0, flat.shape[0], step):
            rows = flat[start:start + step]
            normalized = _layer_norm(layernorm, rows)
            if normalized.dtype is not x.dtype:      # torch's LayerNorm promotes to fp32 under autocast; the stock GEMM would cast back
                normalized = normalized.to(x.dtype)
            if hidden is None or hidden.shape[0] != rows.shape[0]:
                hidden = torch.empty(rows.shape[0], w_ab.shape[0] // 2, dtype=x.dtype, device=x.device)
            projection(normalized, w_ab, out=hidden)
            del normalized
            if flat_res is None:
                torch.matmul(hidden, w_o.t(), out=out[start:start + rows.shape[0]])
            else:
                torch.addmm(flat_res[start:start + rows.shape[0]], hidden, w_o.t(), out=out[start:start + rows.shape[0]])
    return out.reshape(shape)


def _out_rows(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The caller's ``out`` as ``[rows, C]`` with contiguous rows, checked against ``x`` (shape, dtype, device)."""
    if out.shape != x.shape or out.dtype is not x.dtype or out.device != x.device:
        raise ValueError(f"pair transition out: expected {tuple(x.shape)} {x.dtype} on {x.device}, got {tuple(out.shape)} {out.dtype} on {out.device}")
    rows = out.reshape(-1, x.shape[-1])
    if rows.stride(1) != 1 or (rows.shape[0] > 1 and rows.stride(0) != x.shape[-1]):
        raise ValueError("pair transition out must have contiguous rows")
    return rows


def _layer_norm_params(layernorm):
    """``(weight, bias, eps)`` of a LayerNorm module (torch or OpenDDE's), or ``None`` for a callable without them."""
    if not isinstance(layernorm, torch.nn.Module) or not hasattr(layernorm, "eps"):
        return None
    weight, bias = getattr(layernorm, "weight", None), getattr(layernorm, "bias", None)
    return weight, bias, float(layernorm.eps)


def _layer_norm(layernorm, rows: torch.Tensor) -> torch.Tensor:
    """The module's LayerNorm of ``rows``: the row kernel of :mod:`opendde_kernel.ops.row_layer_norm` when it admits the input
    (bf16 CUDA, inference; same fp32 statistics and rounding points, bf16-ulp class; OpenDDE's module rounds its affine
    parameters to the input dtype first, as done here), else the module's own forward."""
    params = _layer_norm_params(layernorm)
    if params is not None and rows.dtype is torch.bfloat16 and rows.is_cuda and not torch.is_grad_enabled():
        from opendde_kernel.ops import row_layer_norm

        if row_layer_norm.admits(rows):
            weight, bias, eps = params
            return row_layer_norm.layer_norm_rows(rows, None if weight is None else weight.to(rows.dtype),
                                                  None if bias is None else bias.to(rows.dtype), eps)
    return layernorm(rows)


def module_interleaved_weight(module, dtype: torch.dtype) -> torch.Tensor:
    """The interleaved ``[Wa; Wb]`` of an OpenDDE ``Transition`` module, cached on the module and rebuilt when its weights change."""
    a, b = module.linear_no_bias_a.weight, module.linear_no_bias_b.weight
    key = (a.data_ptr(), b.data_ptr(), getattr(a, "_version", 0), getattr(b, "_version", 0), str(dtype), str(a.device))
    cached = getattr(module, "_lifernel_pair_transition_w_ab", None)
    if cached is None or cached[0] != key:
        cached = (key, interleaved_weight(a, b, dtype))
        module._lifernel_pair_transition_w_ab = cached
    return cached[1]


def reference_pair_transition(x: torch.Tensor, layernorm, w_a: torch.Tensor, w_b: torch.Tensor, w_o: torch.Tensor) -> torch.Tensor:
    """The stock arithmetic (LayerNorm, two bf16 GEMMs, silu_, mul_, GEMM) for tests."""
    import torch.nn.functional as F

    y = layernorm(x)
    a = F.linear(y, w_a.to(y.dtype))
    a = F.silu(a)
    b = F.linear(y, w_b.to(y.dtype))
    b = b * a
    return F.linear(b, w_o.to(y.dtype))


# ---------------------------------------------------------------------------------------------------------------------------
# tuning
# ---------------------------------------------------------------------------------------------------------------------------
def candidates() -> list[dict]:
    return [dict(BM=bm, BN=bn, BK=bk, num_warps=w, num_stages=st)
            for bm in (64, 128) for bn in (64, 128, 256) for bk in (32, 64) for w in (4, 8) for st in (2, 3, 4)
            if not (bm == 64 and bn == 64 and w == 8)]


def tune(device=None, *, rows: int = 262144, C: int = 384) -> dict:
    """Sweep :func:`candidates` for ``[rows, C] -> [rows, 4C]`` on ``device`` and persist the winner (see :mod:`opendde_kernel.arch.tuning`)."""
    prof = arch.profile(device)
    if prof is None:
        raise arch.Unsupported("CUDA device required")
    dev = torch.device("cuda", prof.index)
    # Tuning may run lazily inside inference. Never reseed the model's RNG:
    # later MSA sampling must not depend on whether this device cache was warm.
    generator = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(rows, C, device=dev, dtype=torch.bfloat16, generator=generator)
    w_ab = interleaved_weight(torch.randn(4 * C, C, device=dev, generator=generator) * 0.05,
                              torch.randn(4 * C, C, device=dev, generator=generator) * 0.05, torch.bfloat16)
    out = torch.empty(rows, 4 * C, device=dev, dtype=torch.bfloat16)
    ref = _run_with(TABLE.lookup(prof)[0], x, w_ab, out).clone()

    def bench(cfg):
        _run_with(cfg, x, w_ab, out)
        torch.cuda.synchronize(dev)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(5):
            _run_with(cfg, x, w_ab, out)
        e1.record(); torch.cuda.synchronize(dev)
        return e0.elapsed_time(e1) / 5

    def validate(cfg):
        got = _run_with(cfg, x, w_ab, out)
        return bool(((got.float() - ref.float()).abs().max() <= 0.0625).item()) and not torch.isnan(got).any().item()

    cfg, source = AUTOTUNER.resolve(TABLE, prof, candidates=candidates, bench=bench, validate=validate)
    _TILE_CACHE.pop((prof.index, prof.cc), None)
    return {"tiles": cfg, "source": source, "device": prof.name}


def _run_with(cfg, x, w_ab, out):
    saved = os.environ.get(TABLE.env)
    os.environ[TABLE.env] = ",".join(str(cfg[k]) for k in TABLE.keys)
    try:
        return swiglu_projection(x, w_ab, out=out)
    finally:
        if saved is None:
            os.environ.pop(TABLE.env, None)
        else:
            os.environ[TABLE.env] = saved


def warm(device=None) -> None:
    prof = arch.profile(device)
    if prof is None or triton is None:
        return
    if arch.tune_mode() == "sweep" and AUTOTUNER.stored(TABLE, prof, "*") is None:
        tune(device)
    dev = torch.device("cuda", prof.index)
    x = torch.zeros(64, 384, device=dev, dtype=torch.bfloat16)
    swiglu_projection(x, torch.zeros(2 * 1536, 384, device=dev, dtype=torch.bfloat16))


def _describe(impl, prof):
    cfg, source = TABLE.lookup(prof) if os.environ.get(TABLE.env, "").strip() else AUTOTUNER.resolve(TABLE, prof)
    return dict(cfg, source=source)


def _bench_member(projection, rows: int = 262144, C: int = 384):
    """Milliseconds of one ``[rows, C] -> [rows, 4C]`` projection on the current device (the family's member benchmark)."""
    def bench(impl, index):
        dev = torch.device("cuda", index)
        generator = torch.Generator(device=dev).manual_seed(0)
        x = torch.randn(rows, C, device=dev, dtype=torch.bfloat16, generator=generator)
        w_ab = interleaved_weight(torch.randn(4 * C, C, device=dev, generator=generator) * 0.05,
                                  torch.randn(4 * C, C, device=dev, generator=generator) * 0.05, torch.bfloat16)
        out = torch.empty(rows, 4 * C, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            projection(x, w_ab, out=out); projection(x, w_ab, out=out)
            torch.cuda.synchronize(dev)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(5):
                projection(x, w_ab, out=out)
            e1.record(); torch.cuda.synchronize(dev)
        return e0.elapsed_time(e1) / 5
    return bench


FAMILY = arch.register_family(arch.KernelFamily(
    "pair_transition",
    [
        arch.Member("triton-fused", load=lambda: swiglu_projection,
                    supports=arch.cc_at_least((8, 0), "bf16 tensor cores") & arch.needs_triton((3, 0)), priority=20, numerics="class",
                    tunable=True, bench=_bench_member(swiglu_projection), warm=lambda impl, device: warm(device), describe=_describe,
                    note="one Triton GEMM with the SwiGLU epilogue"),
        arch.Member("triton-fp8", load=lambda: FP8_MEMBER, requested=fp8_requested,
                    supports=arch.cc_at_least((8, 9), "fp8 tensor cores") & arch.needs_triton((3, 0)), priority=30, numerics="approx",
                    bench=_bench_member(swiglu_projection_fp8), describe=lambda impl, prof: dict(_fp8_tiles(f"cuda:{prof.index}"), source="FP8_TILES"),
                    note="opt-in (LIFERNEL_FP8): e4m3 GEMMs with per-row activation / per-channel weight scales"),
        arch.Member("cublas-packed", load=lambda: swiglu_projection_cublas,
                    supports=arch.cc_at_least((8, 0), "bf16 tensor cores") & arch.needs_triton((3, 0)), priority=10, numerics="class",
                    bench=_bench_member(swiglu_projection_cublas), describe=lambda impl, prof: "cuBLAS [rows, 8C] GEMM + Triton SwiGLU",
                    note="cuBLAS packed GEMM + Triton SwiGLU"),
    ],
    description="pair transition (AF3 alg. 11) inference forward: LayerNorm, silu(x Wa^T) * (x Wb^T), output GEMM; the member is the "
                "faster of the two measured on the device (same rounding points, same numerics class)",
    choose="bench",
))


def enabled() -> bool:
    return os.environ.get("LIFERNEL_PAIR_TRANSITION_FUSED", "1").strip().lower() not in ("0", "off", "false", "no")
