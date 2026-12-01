"""Triangle-attention forward, the portable Triton member of the FlashPairformer kernel family (any CUDA GPU >= cc 8.0).

    out = triangle_attention_triton(q, k, v, bias, mask=None, scale=None)
    out, lse = triangle_attention_triton(q, k, v, bias, mask=None, scale=None, return_lse=True)

Same contract as the SM80 (``_vendor/flashpairformer_sm80``) and SM90 (``ops/triattn_sm90``) members: ``q, k, v`` ``[B, N, H, S, D]``
or ``[N, H, S, D]`` bf16 / fp16 CUDA tensors with any strides (``stride(-1) == 1``; read in place), ``D == 32``, ``bias``
``[B, 1, H, S, S]`` / ``[1, H, S, S]`` fp32 | bf16 | fp16 (fp32 used exactly, 16-bit upcast exactly), ``mask`` ``[B, N, 1, 1, S]``
True = attend or ``None`` (masked keys get the finite score ``-1e9``; a pair row with no attendable key attends uniformly),
``scale`` defaults to ``D ** -0.5``.  Returns ``[B, N, H, S, D]`` in ``q``'s dtype (``output_query_major=True``: a head-major view
of ``[B, N, S, H, D]`` storage) and with ``return_lse=True`` also ``lse [B, N, H, S]`` fp32 in log2 units (fully-masked row:
``log2(S)``).  Deterministic (fixed reduction order).  Inputs outside the contract raise :class:`Unsupported` before any work.

Design: one program = one head, R consecutive pair rows, one BM-query tile; the fp32 bias tile of a key block is loaded once and
shared by the R rows; ``tl.dot`` for QK^T and PV (Triton lowers it to mma.sync on cc 8.x / 12.x, wgmma on 9.0, tcgen05 on 10.x);
fp32 online softmax in the base-2 domain; per-row key mask applied as a select.  Tiles come from :data:`TILES` by compute
capability (``LIFERNEL_TRIATTN_TRITON_TILES="R,BM,BN,warps,stages"`` overrides); the kernel is compiled by the Triton JIT for the
device it first runs on.  This member is the one that runs on every architecture without its own hand-tuned member (A10/L40-class
cc 8.6/8.9, Blackwell data-center cc 10.0/10.3, RTX PRO Blackwell cc 12.x) and the fallback when a native member cannot be built.
Measured on H200 (cc 9.0, where the Gluon member is preferred): 3.1 ms at N=S=495, H=16 vs cuEq/cuDNN 4.16 ms.  NOT measured on
cc 8.x / 10.x / 12.x hardware (compiles for all of them: ``scripts/check_triattn_members.py``).
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch

from opendde_kernel import arch
from opendde_kernel.arch.tuning import AUTOTUNER, TuningTable
from opendde_kernel.ops.triattn_sm90 import _load_generated

__version__ = "1.0.0"
_LOG2E = 1.4426950408889634

# compute capability -> tiles.  R pair rows share one bias tile; BM queries x BN keys per block.
# Measured: (9, 0) on H200 (the Gluon member is preferred there) and (12, 0) on RTX PRO 5000 Blackwell (61-config sweep, N=S=495,
# H=16: R=2/64x64/4 warps/2 stages = 3.54 ms is the best; 3 stages exceed that part's 101 KB shared-memory limit).  The others are
# conservative choices by shared-memory class (cc 8.6/8.9/12.x ~100 KB per block, A100/Blackwell data-center ~228 KB); a launch
# that still exceeds the device's shared memory falls back to _SAFE_TILES once per device (see triangle_attention_triton).
TILES = {
    (8, 0): dict(R=2, BM=64, BN=64, num_warps=4, num_stages=3),
    (8, 6): dict(R=2, BM=64, BN=64, num_warps=4, num_stages=2),
    (8, 9): dict(R=2, BM=64, BN=64, num_warps=4, num_stages=2),
    (9, 0): dict(R=2, BM=64, BN=64, num_warps=4, num_stages=2),
    (10, 0): dict(R=2, BM=64, BN=64, num_warps=4, num_stages=3),
    (10, 3): dict(R=2, BM=64, BN=64, num_warps=4, num_stages=3),
    (12, 0): dict(R=2, BM=64, BN=64, num_warps=4, num_stages=2),
    (12, 1): dict(R=2, BM=64, BN=64, num_warps=4, num_stages=2),
}
_DEFAULT_TILES = dict(R=2, BM=64, BN=64, num_warps=4, num_stages=2)
_SAFE_TILES = dict(R=2, BM=64, BN=32, num_warps=4, num_stages=2)          # fits every cc >= 8.0 part (~40 KB)
_SMEM_FALLBACK: set = set()                                               # (device index, cc) that needed _SAFE_TILES
STATS = {"calls": 0, "lse_calls": 0, "smem_fallbacks": 0}


def _smem_estimate(cfg: dict, shape_class: str = "*") -> int:
    """Pipelined shared memory of one program: per stage a K and a V tile (bf16) plus the fp32 bias tile shared by the R rows,
    plus R query tiles -- the quantity the device's opt-in limit is compared with before a launch."""
    stage = 2 * cfg["BN"] * 32 * 2 + cfg["BM"] * cfg["BN"] * 4
    return cfg["num_stages"] * stage + cfg["R"] * cfg["BM"] * 32 * 2 + 1024


TABLE = TuningTable(
    "flashpairformer", "triton", keys=("R", "BM", "BN", "num_warps", "num_stages"), default=_DEFAULT_TILES,
    table={f"sm_{cc[0]}{cc[1]}": {"*": dict(t)} for cc, t in TILES.items()},
    provenance={"sm_90": "H200 N=S=495 H=16 (Gluon member preferred there)", "sm_120": "RTX PRO 5000 Blackwell 61-config sweep, N=S=495 H=16"},
    smem_bytes=_smem_estimate, fallback=_SAFE_TILES, env_name="LIFERNEL_TRIATTN_TRITON_TILES",
)
_TILE_CACHE: dict = {}                                                    # (device index, cc) -> (tiles, source)


class Unsupported(NotImplementedError):
    """Input outside what this member serves (typed refusal, raised before any work)."""


def tiles(device=None, *, with_source: bool = False):
    """Tiles this member uses on ``device`` (cc >= 8.0 required): the ``LIFERNEL_TRIATTN_TRITON_TILES`` override, else the winner of
    an earlier on-device sweep (``LIFERNEL_TUNE``, see :func:`tune`), else the per-architecture table, each checked against the
    device's shared memory; a launch that still fails for shared memory pins ``_SAFE_TILES`` for the device."""
    prof = arch.profile(device)
    if prof is None:
        raise Unsupported("CUDA device required")
    cc = prof.cc
    if cc < (8, 0):
        raise Unsupported(f"device cc {cc[0]}.{cc[1]}: bf16 tensor cores (compute capability >= 8.0) are required")
    key = (prof.index, cc)
    if key in _SMEM_FALLBACK:          # a table entry or override already exceeded this part's shared memory
        result = (dict(_SAFE_TILES), "shared-memory fallback")
    elif os.environ.get(TABLE.env, "").strip():
        result = TABLE.lookup(prof)
    else:
        result = _TILE_CACHE.get(key)
        if result is None:
            result = AUTOTUNER.resolve(TABLE, prof)          # table or a stored sweep winner; never sweeps inside a forward
            _TILE_CACHE[key] = result
    cfg, source = result
    return (dict(cfg), source) if with_source else dict(cfg)


def candidates() -> list[dict]:
    """The sweep space of :func:`tune`: R rows sharing a bias tile x query/key tiles x warps x pipeline depth."""
    return [dict(R=r, BM=bm, BN=bn, num_warps=w, num_stages=st)
            for r in (1, 2, 3) for bm in (32, 64, 128) for bn in (32, 64, 128) for w in (4, 8) for st in (2, 3)
            if not (bm == 128 and w == 4)]


def tune(device=None, *, N: int = 256, S: int = 256, H: int = 8) -> dict:
    """Sweep :func:`candidates` on ``device`` for a representative problem and persist the winner through the autotuner
    (``LIFERNEL_TUNE=sweep`` makes :func:`warm` call this; the CLI ``python -m opendde_kernel.arch --tune`` does too).  Every
    candidate is validated against the table tiles' result (same numerics class: the online softmax is fp32 in every tile)."""
    import triton

    prof = arch.profile(device)
    if prof is None:
        raise Unsupported("CUDA device required")
    dev = torch.device("cuda", prof.index)
    generator = torch.Generator(device=dev).manual_seed(0)
    q, k, v = (torch.randn(N, H, S, 32, device=dev, dtype=torch.bfloat16,
                           generator=generator) for _ in range(3))
    bias = torch.randn(1, H, S, S, device=dev, generator=generator)
    keep = torch.ones(S, dtype=torch.bool, device=dev); keep[-S // 8:] = False
    mask = (keep[:, None] & keep[None, :]).view(N, 1, 1, S)
    base, _ = TABLE.lookup(prof)
    ref = _run_with(base, q, k, v, bias, mask)

    def bench(cfg):
        _run_with(cfg, q, k, v, bias, mask)
        torch.cuda.synchronize(dev)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(5):
            _run_with(cfg, q, k, v, bias, mask)
        e1.record(); torch.cuda.synchronize(dev)
        return e0.elapsed_time(e1) / 5

    def validate(cfg):
        out = _run_with(cfg, q, k, v, bias, mask)
        return bool(((out.float() - ref.float()).abs().max() <= 2e-2).item()) and not torch.isnan(out).any().item()

    cfg, source = AUTOTUNER.resolve(TABLE, prof, candidates=candidates, bench=bench, validate=validate)
    _TILE_CACHE.pop((prof.index, prof.cc), None)
    return {"tiles": cfg, "source": source, "device": prof.name}


def _run_with(cfg, q, k, v, bias, mask):
    """One launch with explicit tiles (the sweep's probe; bypasses :func:`tiles`)."""
    saved = os.environ.get(TABLE.env)
    os.environ[TABLE.env] = ",".join(str(cfg[k]) for k in TABLE.keys)
    try:
        return triangle_attention_triton(q, k, v, bias, mask=mask)
    finally:
        if saved is None:
            os.environ.pop(TABLE.env, None)
        else:
            os.environ[TABLE.env] = saved


# --------------------------------------------------------------------------------------------------------------------------
# kernel source (generated per R: Triton has no lists of tensors)
# --------------------------------------------------------------------------------------------------------------------------
_SRC = '''
import triton
import triton.language as tl


@triton.jit
def triattn_triton_R{R}(Q, K, V, B, M, O, LSE, S,
                        sq_row, sq_h, sq_s, sk_row, sk_h, sk_s, sv_row, sv_h, sv_s,
                        sb_h, sb_q, sb_k, sm_row, so_row, so_h, so_s, sl_row, sl_h,
                        qk_scale, n_rows,
                        BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, HAS_MASK: tl.constexpr, HAS_LSE: tl.constexpr):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    rg = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    offs_n0 = tl.arange(0, BN)
    m_ok = offs_m < S
    row0 = rg * {R}
{load_q}
    b_ptrs = B + h.to(tl.int64) * sb_h + offs_m[:, None] * sb_q + offs_n0[None, :] * sb_k
    for n0 in range(0, S, BN):
        offs_n = n0 + offs_n0
        n_ok = offs_n < S
        # bias tile once per key block (shared by the R rows), in log2 units; tail keys -> -inf
        b = tl.load(b_ptrs + n0 * sb_k, mask=m_ok[:, None] & n_ok[None, :], other=float("-inf")).to(tl.float32) * {LOG2E}
{body}
{epilogue}
'''

_LOAD_Q = '''
    r{r} = row0 + {r}
    ok{r} = r{r} < n_rows
    q{r} = tl.load(Q + r{r}.to(tl.int64) * sq_row + h * sq_h + offs_m[:, None] * sq_s + offs_d[None, :],
                   mask=m_ok[:, None] & ok{r}, other=0.0)
    m_i{r} = tl.full([BM], float("-inf"), tl.float32)
    l_i{r} = tl.zeros([BM], tl.float32)
    acc{r} = tl.zeros([BM, D], tl.float32)
    kb{r} = K + r{r}.to(tl.int64) * sk_row + h * sk_h
    vb{r} = V + r{r}.to(tl.int64) * sv_row + h * sv_h
    mb{r} = M + r{r}.to(tl.int64) * sm_row
'''

_BODY = '''
        k = tl.load(kb{r} + offs_n[:, None] * sk_s + offs_d[None, :], mask=n_ok[:, None] & ok{r}, other=0.0)
        s = tl.dot(q{r}, tl.trans(k)) * qk_scale + b
        if HAS_MASK:
            mk = tl.load(mb{r} + offs_n, mask=n_ok & ok{r}, other=1)
            s = tl.where((mk != 0)[None, :], s, {NEG})
        m_new = tl.maximum(m_i{r}, tl.max(s, 1))
        alpha = tl.exp2(m_i{r} - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i{r} = l_i{r} * alpha + tl.sum(p, 1)
        v = tl.load(vb{r} + offs_n[:, None] * sv_s + offs_d[None, :], mask=n_ok[:, None] & ok{r}, other=0.0)
        acc{r} = acc{r} * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i{r} = m_new
'''

_EPI = '''
    o{r} = acc{r} / l_i{r}[:, None]
    tl.store(O + r{r}.to(tl.int64) * so_row + h * so_h + offs_m[:, None] * so_s + offs_d[None, :],
             o{r}.to(O.dtype.element_ty), mask=m_ok[:, None] & ok{r})
    if HAS_LSE:
        tl.store(LSE + r{r}.to(tl.int64) * sl_row + h * sl_h + offs_m, m_i{r} + tl.log2(l_i{r}), mask=m_ok & ok{r})
'''


def _gen_source(R: int) -> str:
    return _SRC.format(R=R, LOG2E=repr(_LOG2E),
                       load_q="".join(_LOAD_Q.format(r=r) for r in range(R)),
                       body="".join(_BODY.format(r=r, NEG=repr(-1e9 * _LOG2E)) for r in range(R)),
                       epilogue="".join(_EPI.format(r=r) for r in range(R)))


def _kernel(R: int):
    return getattr(_load_generated(f"triattn_triton_R{R}", _gen_source(R)), f"triattn_triton_R{R}")


# --------------------------------------------------------------------------------------------------------------------------
# host side
# --------------------------------------------------------------------------------------------------------------------------
def triangle_attention_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor,
                              mask: Optional[torch.Tensor] = None, scale: Optional[float] = None, return_lse: bool = False, *,
                              output_query_major: bool = False):
    import triton

    squeeze = q.dim() == 4
    if squeeze:
        q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        bias = bias.reshape(1, *bias.shape[-4:]) if bias.dim() >= 4 else bias
        if mask is not None:
            mask = mask.reshape(1, *mask.shape[-4:]) if mask.dim() >= 4 else mask.reshape(1, mask.shape[0], 1, 1, mask.shape[-1])
    if q.dim() != 5:
        raise Unsupported(f"q rank {q.dim()}: expect [B,N,H,S,D] or [N,H,S,D]")
    B, N, H, S, D = q.shape
    if B != 1:
        raise Unsupported(f"B={B}: this member serves one batch element per call")
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise Unsupported(f"q/k/v dtype {q.dtype}/{k.dtype}/{v.dtype}: bf16 or fp16 (identical) only")
    if D != 32:
        raise Unsupported(f"D={D}: head dim must be 32")
    if not (q.is_cuda and k.is_cuda and v.is_cuda and bias.is_cuda and (mask is None or mask.is_cuda)):
        raise Unsupported("CUDA tensors only")
    if k.shape != q.shape or v.shape != q.shape:
        raise Unsupported(f"q/k/v shapes {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}: expect identical [B,N,H,S,D]")
    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.stride(-1) != 1:
            raise Unsupported(f"{name}.stride(-1) = {t.stride(-1)} (must be 1)")
    if bias.dim() != 5 or bias.shape[0] != B or bias.shape[2] != H or bias.shape[3] != S or bias.shape[4] != S:
        raise Unsupported(f"bias shape {tuple(bias.shape)}: expect [B,1,H,S,S]")
    if bias.shape[1] != 1:
        raise Unsupported(f"bias shape {tuple(bias.shape)}: per-row biases are not triangle attention")
    if bias.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise Unsupported(f"bias dtype {bias.dtype}: fp32 | bf16 | fp16")
    if mask is not None and (mask.dim() != 5 or mask.shape[0] != B or mask.shape[1] != N or mask.shape[2] != 1
                             or mask.shape[3] != 1 or mask.shape[4] != S):
        raise Unsupported(f"mask shape {tuple(mask.shape)}: expect [B,N,1,1,S]")
    cfg = tiles(q.device)
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    dev = q.device
    q4, k4, v4, b3 = q[0], k[0], v[0], bias[0, 0]
    if mask is not None:
        mask2 = mask.reshape(N, S)
        mask_u8 = mask2.contiguous().view(torch.uint8) if mask2.dtype == torch.bool else (mask2 != 0).view(torch.uint8)
        sm_row = mask_u8.stride(0)
    else:
        mask_u8, sm_row = q4, 0
    if output_query_major:
        out = torch.empty(B, N, S, H, D, dtype=q.dtype, device=dev).transpose(2, 3)
    else:
        out = torch.empty(B, N, H, S, D, dtype=q.dtype, device=dev)
    lse = torch.empty(B, N, H, S, dtype=torch.float32, device=dev) if return_lse else None
    o4 = out[0]
    l3 = lse[0] if lse is not None else o4
    STATS["calls"] += 1
    STATS["lse_calls"] += int(return_lse)
    def launch(cfg):
        R, BM, BN = cfg["R"], cfg["BM"], cfg["BN"]
        grid = (triton.cdiv(S, BM), H, triton.cdiv(N, R))
        _kernel(R)[grid](q4, k4, v4, b3, mask_u8, o4, l3, S,
                         q4.stride(0), q4.stride(1), q4.stride(2), k4.stride(0), k4.stride(1), k4.stride(2),
                         v4.stride(0), v4.stride(1), v4.stride(2), b3.stride(0), b3.stride(1), b3.stride(2), sm_row,
                         o4.stride(0), o4.stride(1), o4.stride(2),
                         l3.stride(0) if lse is not None else 0, l3.stride(1) if lse is not None else 0,
                         float(scale * _LOG2E), N,
                         BM=BM, BN=BN, D=D, HAS_MASK=mask is not None, HAS_LSE=lse is not None,
                         num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])

    from triton.runtime.errors import OutOfResources

    try:
        launch(cfg)
    except OutOfResources:
        # the table entry (or an override) does not fit this part's shared memory: remember it for the device and use the
        # geometry that fits every cc >= 8.0 GPU; nothing was written to the output before the failed compile
        key = (dev.index if dev.index is not None else torch.cuda.current_device(), tuple(torch.cuda.get_device_capability(dev)))
        _SMEM_FALLBACK.add(key)
        STATS["smem_fallbacks"] += 1
        launch(dict(_SAFE_TILES))
    if squeeze:
        out = out[0]
        lse = lse[0] if lse is not None else None
    return (out, lse) if return_lse else out


triangle_attention = triangle_attention_triton        # family-style alias


def warm(device=None, return_lse: bool = True) -> None:
    """Compile this member for ``device`` (Triton JIT, seconds) ahead of the first model call."""
    device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if arch.tune_mode() == "sweep":
        prof = arch.profile(device)
        if prof is not None and AUTOTUNER.stored(TABLE, prof, "*") is None:
            tune(device)
    tiles(device)
    with torch.no_grad():
        N, H, S, D = 2, 1, 64, 32
        q = torch.zeros(N, H, S, D, device=device, dtype=torch.bfloat16)
        bias = torch.zeros(1, H, S, S, device=device, dtype=torch.float32)
        mask = torch.ones(N, 1, 1, S, device=device, dtype=torch.bool)
        triangle_attention_triton(q, q, q, bias, mask=mask, return_lse=return_lse)
        triangle_attention_triton(q, q, q, bias, mask=None)
        torch.cuda.synchronize(device)
