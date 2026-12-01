"""Triangle-attention forward for Hopper-class GPUs (sm_90a, cc 9.0): the Gluon member of the FlashPairformer kernel family.

    out = triangle_attention_sm90(q, k, v, bias, mask=None, scale=None)
    out, lse = triangle_attention_sm90(q, k, v, bias, mask=None, scale=None, return_lse=True)

Same contract as the vendored SM80 member (``_vendor/flashpairformer_sm80/triattn_sm80.py``):

* ``q, k, v``: ``[B, N, H, S, D]`` (or 4-D ``[N, H, S, D]``) bf16 CUDA tensors, ``D in {32, 48, 64}``, ``stride(-1) == 1`` and the other
  strides multiples of 8 elements.  Strided views are read IN PLACE through 2-D TMA descriptors: pair-tensor projection views
  ``(N*W, D, W, 1)`` with any packed width ``W`` (OpenDDE-Kernel's packed QKVG projection has ``W = 4*H*D``), ending-node
  transposed views ``(W, D, N*W, 1)`` and contiguous ``[N, H, S, D]``.  ``N`` (pair rows) may differ from ``S``.
* ``bias``: ``[B, 1, H, S, S]`` (or ``[1, H, S, S]``) fp32 | bf16 | fp16 with any strides, one pair bias shared by the ``N`` rows.
  fp32 is used exactly (staged once per call as ``bias * log2(e)`` with ``-inf`` on padded keys and on keys no row attends).
* ``mask``: ``[B, N, 1, 1, S]`` bool-like, True = attend, any pattern per pair row.  Masked keys get the finite score ``-1e9``
  (the cuequivariance_ops_torch convention); a pair row with no attendable key attends uniformly to all ``S`` keys.
* ``scale`` defaults to ``D ** -0.5``.  Returns a new ``[B, N, H, S, D]`` bf16 tensor (head-major storage, or with
  ``output_query_major=True`` a head-major VIEW of ``[B, N, S, H, D]`` storage so the consumer's transpose + flatten is free);
  with ``return_lse=True`` also ``lse [B, N, H, S]`` fp32 = per query row ``log2(sum_k 2^(x_k))`` with
  ``x = (scale * q.k + bias) * log2(e)`` (a fully-masked row: ``log2(S)``), exactly as the SM80 member.
* Deterministic run to run (fixed reduction order, no atomics).  Inputs outside this contract raise :class:`Unsupported`
  (a ``NotImplementedError``) BEFORE any work: non-bf16 q/k/v, ``D != 32``, ``S_q != S_kv``, per-query / per-head masks,
  per-row biases, unservable strides, a device that is not compute capability 9.0.

Design (one CTA = one head, R consecutive pair rows, one 64-query tile):

* one consumer warpgroup (4 warps) owns the 64 queries of the R rows; one producer warp streams key blocks of BN keys through a
  NUM_STAGES-deep shared-memory ring with TMA: the fp32 bias tile ``[64, BN]`` is loaded ONCE per key block and reused by the R
  rows (bias L2 traffic / R), plus K_r and V_r tiles ``[BN, 32]`` per row; the Q_r tiles are loaded once;
* QK^T and PV on wgmma (bf16 x bf16 -> fp32); the R QK MMAs of a key block are issued back to back and the softmax of row r
  overlaps the QK MMA of row r+1 and the PV MMA of row r-1 (P is fed from registers: the accumulator fragment is the A fragment);
* softmax in fp32 in the base-2 domain with ONE FFMA per logit (``acc * scale*log2e + staged_bias``), no per-logit mask work
  in the common case: row kinds (0: row mask == OR of all rows, 1: ragged, 2: fully masked) are computed on the device and only
  kind-1 rows take a per-key select, kind-2 rows take uniform logits -- no host synchronisation anywhere;
* geometry is chosen per device from :data:`GEOMETRY` by compute capability and checked against the device's shared-memory
  capacity so that two CTAs share an SM (the H100/H200/H20 configuration: R=3, BN=64, 2 stages, maxnreg=128 -> 94 KB per CTA).

Kernel source is generated per R (Gluon has no lists of tensors) into a writable cache directory
(``LIFERNEL_TRIATTN_GEN_DIR``, default ``<tempdir>/opendde_kernel_triattn_sm90_<uid>``) and compiled by Triton on first use
(seconds; :func:`warm` does it ahead of the first model call).
"""
from __future__ import annotations

import importlib.util
import math
import os
import tempfile
from typing import Optional

import torch

from opendde_kernel import arch
from opendde_kernel.arch.tuning import TuningTable

__version__ = "1.0.0"
BIAS_STAGING = "fp32 exact (bias*log2e, -inf on dead keys)"
NOTES = ("sm_90a member of the triangle-attention kernel family: TMA + wgmma (bf16->fp32) + mbarrier ring, 1 producer warp + "
         "1 consumer warpgroup, bias tile shared by R pair rows, base-2 fp32 softmax with one FFMA per logit, device-side row "
         "kinds (no host sync), strided views read in place, output with arbitrary strides.")

_LOG2E = 1.4426950408889634

# Per-compute-capability geometry: R pair rows per CTA, BN keys per block, ring depth, registers per thread at launch
# (maxnreg * 256 threads per CTA; the producer warp gives its registers to the consumer warpgroup).  Measured on H200
# (N=S=495, H=16): R=3/BN=64/2 stages/maxnreg=128 -> 1.56 ms vs cuEq/cuDNN 4.16 ms; 3 stages or R=4 exceed the budget for two
# CTAs per SM and lose 30-40 %.  LIFERNEL_TRIATTN_SM90_GEOMETRY="R,BN,STAGES,MAXNREG" overrides for research A/B.
GEOMETRY = {                                                      # (cc, D) -> geometry
    ((9, 0), 32): dict(R=3, BN=64, NUM_STAGES=2, maxnreg=128),    # pairformer triangle attention (H200: 1.56 ms @ N=S=495, H=16)
    ((9, 0), 48): dict(R=2, BN=64, NUM_STAGES=2, maxnreg=128),    # diffusion AttentionPairBias core (rows = diffusion samples)
    ((9, 0), 64): dict(R=2, BN=64, NUM_STAGES=2, maxnreg=128),
}
_SMALL_GEOMETRY = dict(R=2, BN=64, NUM_STAGES=2, maxnreg=128)      # for parts with less shared memory per SM
SUPPORTED_D = (32, 48, 64)

STATS = {"calls": 0, "lse_calls": 0, "compiles": 0}


class Unsupported(NotImplementedError):
    """Input outside what this member serves (typed refusal, raised before any work; callers route to another kernel)."""


# --------------------------------------------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------------------------------------------
def _smem_bytes(R: int, BN: int, NUM_STAGES: int, D: int = 32) -> int:
    stage = 64 * BN * 4 + R * 2 * (BN * D * 2)
    return NUM_STAGES * stage + R * 64 * D * 2 + 256


TABLE = TuningTable(
    "flashpairformer", "sm90", keys=("R", "BN", "NUM_STAGES", "maxnreg"), default=_SMALL_GEOMETRY,
    table={"sm_90": {f"D{d}": dict(g) for (cc, d), g in GEOMETRY.items() if cc == (9, 0)}},
    provenance={"sm_90": "H200 N=S=495 H=16 sweep (R=3/BN=64/2 stages/maxnreg=128: 1.56 ms vs cuDNN 4.16 ms)"},
    smem_bytes=lambda cfg, shape_class: _smem_bytes(cfg["R"], cfg["BN"], cfg["NUM_STAGES"], int(shape_class[1:]) if shape_class.startswith("D") else 32),
    ctas_per_sm=2, fallback=_SMALL_GEOMETRY, env_name="LIFERNEL_TRIATTN_SM90_GEOMETRY",
)


def geometry(device=None, D: int = 32) -> dict:
    """The geometry this member uses on ``device`` for head dim ``D`` (raises :class:`Unsupported` off compute capability 9.0):
    the ``LIFERNEL_TRIATTN_SM90_GEOMETRY`` override, else the table entry for ``D``, replaced by the small geometry when two CTAs
    of it would not fit the part's shared memory."""
    prof = arch.profile(device)
    if prof is None:
        raise Unsupported("CUDA device required")
    cc = prof.cc
    if (cc, D) not in GEOMETRY:
        if cc != (9, 0):
            raise Unsupported(f"device cc {cc[0]}.{cc[1]}: this member is built for compute capability 9.0 (Hopper) only")
        raise Unsupported(f"D={D}: head dim must be one of {SUPPORTED_D}")
    geo, _ = TABLE.lookup(prof, f"D{D}")
    return geo


# --------------------------------------------------------------------------------------------------------------------------
# layouts: [N, H, S, D] strided tensor -> 2-D view + coordinate coefficients for the TMA descriptor
# --------------------------------------------------------------------------------------------------------------------------
def _view2d(t: torch.Tensor, name: str):
    """Return ``(view2d, a, b)`` such that the tile (row, h, s0) sits at coords ``(row*a0 + s0*a1 + h*a2, row*b0 + s0*b1 + h*b2)``."""
    N, H, S, D = t.shape
    s0, s1, s2, s3 = (int(x) for x in t.stride())
    if s3 != 1:
        raise Unsupported(f"{name}.stride(-1) = {s3} (must be 1)")
    if t.data_ptr() % 16:
        raise Unsupported(f"{name} base address not 16-byte aligned")
    for d, s in enumerate((s0, s1, s2)):
        if s % 8 or s < 0:
            raise Unsupported(f"{name}.stride({d}) = {s} (must be a non-negative multiple of 8 elements)")
    # The 2-D view covers exactly the elements of ``t`` (TMA tiles never reach past the last head), so a view with a storage
    # offset -- e.g. the K slice of a packed QKVG projection -- stays inside its storage.
    if s1 == D and s2 >= H * D and s0 == S * s2:                       # projection view of a [N, S, W] pair tensor (heads adjacent)
        return torch.as_strided(t, (N * S, H * D), (s2, 1), t.storage_offset()), (S, 1, 0), (0, 0, D)
    if s1 == D and s0 >= H * D and s2 == N * s0:                       # the same, transposed (ending node): [S, N, W]
        return torch.as_strided(t, (S, (N - 1) * s0 + H * D), (s2, 1), t.storage_offset()), (0, 1, 0), (s0, 0, D)
    if s2 == D and s1 % D == 0 and s1 >= S * D and s0 == H * s1:       # contiguous [N, H, S, D] (S possibly padded to s1 / D)
        rows_per_head = s1 // D
        rows = (N * H - 1) * rows_per_head + S
        return torch.as_strided(t, (rows, D), (D, 1), t.storage_offset()), (H * rows_per_head, 1, rows_per_head), (0, 0, 0)
    raise Unsupported(f"{name} layout {tuple(t.shape)} strides {tuple(t.stride())}: not a projection view, its transpose, "
                      "or contiguous [N,H,S,D]")


# --------------------------------------------------------------------------------------------------------------------------
# prologue kernels (Triton): bias staging and row kinds
# --------------------------------------------------------------------------------------------------------------------------
def _triton():
    import triton
    import triton.language as tl
    return triton, tl


_STAGE_SRC = '''
import triton
import triton.language as tl


@triton.jit
def stage_bias_kernel(B, KA, OUT, S, SQP, SKP, sb_h, sb_q, sb_k, mult, HAS_KA: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    pid_k = tl.program_id(0)
    pid_q = tl.program_id(1)
    h = tl.program_id(2)
    offs_q = pid_q * BQ + tl.arange(0, BQ)
    offs_k = pid_k * BK + tl.arange(0, BK)
    q_ok = offs_q < S
    k_ok = offs_k < S
    if HAS_KA:
        k_ok = k_ok & (tl.load(KA + offs_k, mask=offs_k < S, other=0) != 0)
    b = tl.load(B + h.to(tl.int64) * sb_h + offs_q[:, None] * sb_q + offs_k[None, :] * sb_k,
                mask=q_ok[:, None] & k_ok[None, :], other=float("-inf")).to(tl.float32)
    b = tl.where(k_ok[None, :], b * mult, float("-inf"))
    tl.store(OUT + (h.to(tl.int64) * SQP + offs_q[:, None]) * SKP + offs_k[None, :], b,
             mask=(offs_q[:, None] < SQP) & (offs_k[None, :] < SKP))


@triton.jit
def keyany_kernel(M, KA, N, S, sm_row, BR: tl.constexpr, BS: tl.constexpr):
    # KA[k] = OR over rows of M[row, k]  (one program per key block, loop over row blocks)
    offs_k = tl.program_id(0) * BS + tl.arange(0, BS)
    k_ok = offs_k < S
    acc = tl.zeros([BS], dtype=tl.int32)
    for r0 in range(0, N, BR):
        offs_r = r0 + tl.arange(0, BR)
        m = tl.load(M + offs_r[:, None].to(tl.int64) * sm_row + offs_k[None, :], mask=(offs_r[:, None] < N) & k_ok[None, :], other=0)
        acc = acc | tl.sum((m != 0).to(tl.int32), 0)
    tl.store(KA + offs_k, (acc != 0).to(tl.int8), mask=k_ok)


@triton.jit
def row_kind_kernel(M, KA, KIND, N, S, sm_row, BS: tl.constexpr):
    # KIND[row] = 0 if M[row] == KA (as sets), 1 if ragged, 2 if the row attends no key
    row = tl.program_id(0)
    any_true = tl.zeros([BS], dtype=tl.int32)
    differs = tl.zeros([BS], dtype=tl.int32)
    for k0 in range(0, S, BS):
        offs_k = k0 + tl.arange(0, BS)
        k_ok = offs_k < S
        m = tl.load(M + row.to(tl.int64) * sm_row + offs_k, mask=k_ok, other=0) != 0
        ka = tl.load(KA + offs_k, mask=k_ok, other=0) != 0
        any_true = any_true | m.to(tl.int32)
        differs = differs | (m != ka).to(tl.int32)
    empty = tl.sum(any_true, 0) == 0
    ragged = tl.sum(differs, 0) != 0
    tl.store(KIND + row, tl.where(empty, 2, tl.where(ragged, 1, 0)).to(tl.int32))
'''

# --------------------------------------------------------------------------------------------------------------------------
# the Gluon kernel (source generated per R)
# --------------------------------------------------------------------------------------------------------------------------
_HEAD = '''
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import tma, mbarrier, warpgroup_mma, warpgroup_mma_wait

from opendde_kernel.runtime.triton_compatibility import hopper_tma_loader, gluon_cta_barrier

_tma_load = hopper_tma_loader(tma)
_cta_barrier = gluon_cta_barrier(gl)


@gluon.jit
def _producer(q_desc, k_desc, v_desc, b_desc, q_smem, k_smem, v_smem, b_smem, q_bar, ready, empty,
              row0, h, q0, SQP, n_rows, num_kb,
              qa0, qa1, qa2, qb0, qb1, qb2, ka0, ka1, ka2, kb0, kb1, kb2, va0, va1, va2, vb0, vb1, vb2,
              R: gl.constexpr, BN: gl.constexpr, NUM_STAGES: gl.constexpr):
    mbarrier.expect(q_bar, R * q_desc.block_type.nbytes)
    for r in gl.static_range(R):
        row = gl.minimum(row0 + r, n_rows - 1)
        _tma_load(q_desc, [row * qa0 + q0 * qa1 + h * qa2, row * qb0 + q0 * qb1 + h * qb2], q_bar, q_smem.index(r))
    bq = h * SQP + q0
    for j in range(num_kb):
        stage = j % NUM_STAGES
        phase = (j // NUM_STAGES) & 1
        mbarrier.wait(empty.index(stage), phase ^ 1)
        n0 = j * BN
        mbarrier.expect(ready.index(stage), b_desc.block_type.nbytes + R * (k_desc.block_type.nbytes + v_desc.block_type.nbytes))
        _tma_load(b_desc, [bq, n0], ready.index(stage), b_smem.index(stage))
        for r in gl.static_range(R):
            row = gl.minimum(row0 + r, n_rows - 1)
            _tma_load(k_desc, [row * ka0 + n0 * ka1 + h * ka2, row * kb0 + n0 * kb1 + h * kb2], ready.index(stage), k_smem.index(stage * R + r))
            _tma_load(v_desc, [row * va0 + n0 * va1 + h * va2, row * vb0 + n0 * vb1 + h * vb2], ready.index(stage), v_smem.index(stage * R + r))


@gluon.jit
def _consumer(O, LSE, KIND, MASK, q_smem, k_smem, v_smem, b_smem, q_bar, ready, empty,
              row0, h, q0, S, n_rows, num_kb, qk_scale, sm_row, so_row, so_h, so_s, sl_row, sl_h,
              R: gl.constexpr, BN: gl.constexpr, D: gl.constexpr, NUM_STAGES: gl.constexpr, HAS_LSE: gl.constexpr, num_warps: gl.constexpr):
    BM: gl.constexpr = 64
    s_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 16])
    o_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 16])
    p_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_layout, k_width=2)
    row_l: gl.constexpr = gl.SliceLayout(1, s_layout)
    col_l: gl.constexpr = gl.SliceLayout(0, s_layout)
    cols = gl.arange(0, BN, layout=col_l)
{init}
    mbarrier.wait(q_bar, 0)
    for j in range(num_kb):
        stage = j % NUM_STAGES
        phase = (j // NUM_STAGES) & 1
        mbarrier.wait(ready.index(stage), phase)
        n0 = j * BN
        col_ok = (n0 + cols) < S
{issue_qk}
        b = b_smem.index(stage).load(s_layout)
{rows}
{release}
        mbarrier.arrive(empty.index(stage), count=1)
{epilogue}


@gluon.jit
def triattn_sm90_R{R}(q_desc, k_desc, v_desc, b_desc, O, LSE, KIND, MASK, S, SQP, n_rows, num_kb, qk_scale,
                      qa0, qa1, qa2, qb0, qb1, qb2, ka0, ka1, ka2, kb0, kb1, kb2, va0, va1, va2, vb0, vb1, vb2,
                      sm_row, so_row, so_h, so_s, sl_row, sl_h,
                      R: gl.constexpr, BN: gl.constexpr, D: gl.constexpr, NUM_STAGES: gl.constexpr, HAS_LSE: gl.constexpr, num_warps: gl.constexpr):
    pid_m = gl.program_id(0)
    h = gl.program_id(1)
    rg = gl.program_id(2)
    q0 = pid_m * 64
    row0 = rg * R
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [R, 64, D], q_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NUM_STAGES * R, BN, D], k_desc.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NUM_STAGES * R, BN, D], v_desc.layout)
    b_smem = gl.allocate_shared_memory(gl.float32, [NUM_STAGES, 64, BN], b_desc.layout)
    q_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    ready = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], mbarrier.MBarrierLayout())
    mbarrier.init(q_bar, count=1)
    for i in gl.static_range(NUM_STAGES):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(empty.index(i), count=1)
    _cta_barrier()
    gl.warp_specialize([
        (_consumer, (O, LSE, KIND, MASK, q_smem, k_smem, v_smem, b_smem, q_bar, ready, empty,
                     row0, h, q0, S, n_rows, num_kb, qk_scale, sm_row, so_row, so_h, so_s, sl_row, sl_h,
                     R, BN, D, NUM_STAGES, HAS_LSE, num_warps)),
        (_producer, (q_desc, k_desc, v_desc, b_desc, q_smem, k_smem, v_smem, b_smem, q_bar, ready, empty,
                     row0, h, q0, SQP, n_rows, num_kb,
                     qa0, qa1, qa2, qb0, qb1, qb2, ka0, ka1, ka2, kb0, kb1, kb2, va0, va1, va2, vb0, vb1, vb2, R, BN, NUM_STAGES)),
    ], [1], [24])
    mbarrier.invalidate(q_bar)
    for i in gl.static_range(NUM_STAGES):
        mbarrier.invalidate(ready.index(i))
        mbarrier.invalidate(empty.index(i))
'''

_INIT = '''
    row{r} = row0 + {r}
    ok{r} = row{r} < n_rows
    kind{r} = gl.load(KIND + gl.minimum(row{r}, n_rows - 1))
    m{r} = gl.full([BM], float("-inf"), gl.float32, row_l)
    l{r} = gl.zeros([BM], gl.float32, row_l)
    acc{r} = gl.zeros([BM, D], gl.float32, o_layout)
'''

_ISSUE_QK = '''
        s{r} = warpgroup_mma(q_smem.index({r}), k_smem.index(stage * R + {r}).permute((1, 0)),
                             gl.zeros([BM, BN], gl.float32, s_layout), use_acc=False, is_async=True)
'''

# wgmma groups retire in order.  Waiting for s_r with R-1 outstanding groups retires s_r and everything older -- including the
# previous block's PV MMA into acc_r (so it may be rescaled) -- while the later QK MMAs and this block's earlier PV MMAs run on.
_ROW = '''
        s{r}, acc{r} = warpgroup_mma_wait({outstanding}, deps=[s{r}, acc{r}])
        s{r} = s{r} * qk_scale + b
        if kind{r} == 2:
            s{r} = gl.where(gl.expand_dims(col_ok, 0), gl.zeros_like(s{r}), float("-inf"))
        elif kind{r} == 1:
            mk = gl.load(MASK + row{r}.to(gl.int64) * sm_row + n0 + cols, mask=col_ok, other=1)
            s{r} = gl.where(gl.expand_dims(mk != 0, 0), s{r}, -1442695040.8889634)
        mnew = gl.maximum(m{r}, gl.max(s{r}, 1))
        alpha = gl.exp2(m{r} - mnew)
        p = gl.exp2(s{r} - gl.expand_dims(mnew, 1))
        l{r} = l{r} * alpha + gl.sum(p, 1)
        m{r} = mnew
        acc{r} = acc{r} * gl.expand_dims(gl.convert_layout(alpha, gl.SliceLayout(1, o_layout)), 1)
        acc{r} = warpgroup_mma(gl.convert_layout(p.to(gl.bfloat16), p_layout), v_smem.index(stage * R + {r}), acc{r}, use_acc=True, is_async=True)
'''

_EPI = '''
    o{r} = acc{r} / gl.expand_dims(gl.convert_layout(l{r}, gl.SliceLayout(1, o_layout)), 1)
    orow = q0 + gl.arange(0, BM, layout=gl.SliceLayout(1, o_layout))
    ocol = gl.arange(0, D, layout=gl.SliceLayout(0, o_layout))
    optr = O + row{r}.to(gl.int64) * so_row + h * so_h + gl.expand_dims(orow, 1) * so_s + gl.expand_dims(ocol, 0)
    gl.store(optr, o{r}.to(O.dtype.element_ty), mask=gl.expand_dims(orow < S, 1) & ok{r})
    if HAS_LSE:
        lrow = q0 + gl.arange(0, BM, layout=row_l)
        gl.store(LSE + row{r}.to(gl.int64) * sl_row + h * sl_h + lrow, m{r} + gl.log2(l{r}), mask=(lrow < S) & ok{r})
'''


def _gen_source(R: int) -> str:
    accs = ", ".join(f"acc{r}" for r in range(R))
    release = (f"        {accs} = warpgroup_mma_wait(0, deps=[{accs}])" if R > 1
               else "        acc0 = warpgroup_mma_wait(0, deps=[acc0])")
    return _HEAD.format(R=R,
                        init="".join(_INIT.format(r=r) for r in range(R)),
                        issue_qk="".join(_ISSUE_QK.format(r=r) for r in range(R)),
                        rows="".join(_ROW.format(r=r, outstanding=R - 1 - r) for r in range(R)),
                        release=release,
                        epilogue="".join(_EPI.format(r=r) for r in range(R)))


_MODULES: dict = {}


def _gen_dir() -> str:
    path = os.environ.get("LIFERNEL_TRIATTN_GEN_DIR") or os.path.join(
        tempfile.gettempdir(), f"opendde_kernel_triattn_sm90_{os.getuid() if hasattr(os, 'getuid') else 'u'}")
    os.makedirs(path, exist_ok=True)
    return path


def _load_generated(name: str, src: str):
    """Triton/Gluon @jit functions must live in a real file: write ``src`` to the cache dir and import it."""
    if name in _MODULES:
        return _MODULES[name]
    path = os.path.join(_gen_dir(), f"{name}.py")
    old = None
    if os.path.exists(path):
        with open(path) as f:
            old = f.read()
    if old != src:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(src)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"opendde_kernel_triattn_sm90_gen_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MODULES[name] = mod
    return mod


def _kernel(R: int):
    return getattr(_load_generated(f"triattn_sm90_R{R}", _gen_source(R)), f"triattn_sm90_R{R}")


def _stage_bias_kernel():
    return _load_generated("triattn_sm90_stage_bias", _STAGE_SRC).stage_bias_kernel


# --------------------------------------------------------------------------------------------------------------------------
# host side
# --------------------------------------------------------------------------------------------------------------------------
def stage_bias(bias3: torch.Tensor, S: int, SQP: int, SKP: int, keyany: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``[H, S, S]`` bias (any strides) -> ``[H, SQP, SKP]`` fp32 = ``bias * log2(e)``, ``-inf`` where ``k >= S`` or ``keyany[k] == 0``."""
    triton, _ = _triton()
    H = bias3.shape[0]
    out = torch.empty((H, SQP, SKP), dtype=torch.float32, device=bias3.device)
    grid = (triton.cdiv(SKP, 64), triton.cdiv(SQP, 64), H)
    _stage_bias_kernel()[grid](bias3, keyany if keyany is not None else out, out, S, SQP, SKP,
                               bias3.stride(0), bias3.stride(1), bias3.stride(2), _LOG2E,
                               HAS_KA=keyany is not None, BQ=64, BK=64, num_warps=4)
    return out


def row_kinds(mask_u8: torch.Tensor):
    """``[N, S]`` uint8/bool mask (key stride 1) -> ``keyany [S]`` uint8 (keys some row attends), ``kind [N]`` int32
    (0: row mask == keyany, 1: ragged, 2: the row attends no key).  Two small Triton launches, no host synchronisation."""
    triton, _ = _triton()
    N, S = mask_u8.shape
    mod = _load_generated("triattn_sm90_stage_bias", _STAGE_SRC)
    keyany = torch.empty(S, dtype=torch.uint8, device=mask_u8.device)
    kind = torch.empty(N, dtype=torch.int32, device=mask_u8.device)
    mod.keyany_kernel[(triton.cdiv(S, 256),)](mask_u8, keyany, N, S, mask_u8.stride(0), BR=16, BS=256, num_warps=4)
    mod.row_kind_kernel[(N,)](mask_u8, keyany, kind, N, S, mask_u8.stride(0), BS=512, num_warps=4)
    return keyany, kind


def triangle_attention_sm90(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor,
                            mask: Optional[torch.Tensor] = None, scale: Optional[float] = None, return_lse: bool = False, *,
                            output_query_major: bool = False):
    squeeze = q.dim() == 4                                         # [N,H,S,D] operands, [1,H,S,S] bias, [N,1,1,S] mask
    if squeeze:
        q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        bias = bias.reshape(1, *bias.shape[-4:]) if bias.dim() >= 4 else bias
        if mask is not None:
            mask = mask.reshape(1, *mask.shape[-4:]) if mask.dim() >= 4 else mask.reshape(1, mask.shape[0], 1, 1, mask.shape[-1])
    if q.dim() != 5:
        raise Unsupported(f"q rank {q.dim()}: expect [B,N,H,S,D] or [N,H,S,D]")
    B, N, H, S, D = q.shape
    # ---- typed refusals, before any work ----
    if B != 1:
        raise Unsupported(f"B={B}: this member serves one batch element per call")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise Unsupported(f"q/k/v dtype {q.dtype}/{k.dtype}/{v.dtype}: bf16 only")
    if D not in SUPPORTED_D:
        raise Unsupported(f"D={D}: head dim must be one of {SUPPORTED_D}")
    if not (q.is_cuda and k.is_cuda and v.is_cuda and bias.is_cuda and (mask is None or mask.is_cuda)):
        raise Unsupported("CUDA tensors only")
    if k.shape != q.shape or v.shape != q.shape:
        raise Unsupported(f"q/k/v shapes {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}: expect identical [B,N,H,S,D] (S_q == S_kv)")
    if bias.dim() != 5 or bias.shape[0] != B or bias.shape[2] != H or bias.shape[3] != S or bias.shape[4] != S:
        raise Unsupported(f"bias shape {tuple(bias.shape)}: expect [B,1,H,S,S] (one pair bias shared by the N rows)")
    if bias.shape[1] != 1:
        raise Unsupported(f"bias shape {tuple(bias.shape)}: per-row biases are not triangle attention; expect [B,1,H,S,S]")
    if bias.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise Unsupported(f"bias dtype {bias.dtype}: fp32 | bf16 | fp16")
    if mask is not None:
        if mask.dim() != 5 or mask.shape[0] != B or mask.shape[1] != N or mask.shape[4] != S:
            raise Unsupported(f"mask shape {tuple(mask.shape)}: expect [B,N,1,1,S] (one key mask per pair row)")
        if mask.shape[2] != 1 or mask.shape[3] != 1:
            raise Unsupported(f"mask shape {tuple(mask.shape)}: per-head / per-query masks are not served")
    geo = geometry(q.device, D)
    q4, k4, v4 = q[0], k[0], v[0]
    qv, qa, qb = _view2d(q4, "q")
    kv, ka, kb = _view2d(k4, "k")
    vv, va, vb = _view2d(v4, "v")
    # ---- work ----
    triton, _ = _triton()
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

    if scale is None:
        scale = 1.0 / math.sqrt(D)
    R, BN, NUM_STAGES, maxnreg = geo["R"], geo["BN"], geo["NUM_STAGES"], geo["maxnreg"]
    SQP = triton.cdiv(S, 64) * 64
    SKP = triton.cdiv(S, BN) * BN
    dev = q.device
    if mask is not None:
        mask2 = mask.reshape(N, S)
        if mask2.dtype == torch.bool:
            mask_u8 = mask2.contiguous().view(torch.uint8)
        elif mask2.dtype == torch.uint8:
            mask_u8 = mask2.contiguous()
        else:
            mask_u8 = (mask2 != 0).view(torch.uint8)
        keyany, kind = row_kinds(mask_u8)
        sm_row = mask_u8.stride(0)
    else:
        keyany, kind = None, torch.zeros(N, dtype=torch.int32, device=dev)
        mask_u8, sm_row = kind, 0
    bstaged = stage_bias(bias[0, 0], S, SQP, SKP, keyany).view(H * SQP, SKP)
    if output_query_major:
        out_storage = torch.empty(B, N, S, H, D, dtype=torch.bfloat16, device=dev)
        out = out_storage.transpose(2, 3)
    else:
        out = torch.empty(B, N, H, S, D, dtype=torch.bfloat16, device=dev)
    lse = torch.empty(B, N, H, S, dtype=torch.float32, device=dev) if return_lse else None
    o4 = out[0]
    lay_kv = gl.NVMMASharedLayout.get_default_for([BN, D], gl.bfloat16)
    lay_q = gl.NVMMASharedLayout.get_default_for([64, D], gl.bfloat16)
    lay_b = gl.NVMMASharedLayout.get_default_for([64, BN], gl.float32)
    q_desc = TensorDescriptor.from_tensor(qv, [64, D], lay_q)
    k_desc = TensorDescriptor.from_tensor(kv, [BN, D], lay_kv)
    v_desc = TensorDescriptor.from_tensor(vv, [BN, D], lay_kv)
    b_desc = TensorDescriptor.from_tensor(bstaged, [64, BN], lay_b)
    grid = (SQP // 64, H, triton.cdiv(N, R))
    STATS["calls"] += 1
    STATS["lse_calls"] += int(return_lse)
    _kernel(R)[grid](q_desc, k_desc, v_desc, b_desc, o4, lse[0] if lse is not None else o4, kind, mask_u8, S, SQP, N, SKP // BN,
                     float(scale * _LOG2E), *qa, *qb, *ka, *kb, *va, *vb, sm_row,
                     o4.stride(0), o4.stride(1), o4.stride(2),
                     lse[0].stride(0) if lse is not None else 0, lse[0].stride(1) if lse is not None else 0,
                     R=R, BN=BN, D=D, NUM_STAGES=NUM_STAGES, HAS_LSE=lse is not None, num_warps=4, maxnreg=maxnreg)
    if squeeze:
        out = out[0]
        lse = lse[0] if lse is not None else None
    return (out, lse) if return_lse else out


triangle_attention = triangle_attention_sm90        # family-style alias (the SM80 member exposes the same name)


def warm(device=None, return_lse: bool = True) -> None:
    """Compile this member for ``device`` ahead of the first model call (the Triton/Gluon JIT takes seconds)."""
    device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    geometry(device)
    with torch.no_grad():
        N, H, S, D = 2, 1, 64, 32
        base = torch.zeros(N, S, H * D, device=device, dtype=torch.bfloat16)
        q = base.view(N, S, H, D).permute(0, 2, 1, 3)
        bias = torch.zeros(1, H, S, S, device=device, dtype=torch.float32)
        mask = torch.ones(N, 1, 1, S, device=device, dtype=torch.bool)
        triangle_attention_sm90(q, q, q, bias, mask=mask, return_lse=return_lse)
        torch.cuda.synchronize(device)
    STATS["compiles"] += 1


def admits(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Optional[str]:
    """``None`` if this member would serve the call, else the refusal reason (no work is done)."""
    try:
        if q.dim() == 4:
            q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        if q.dim() != 5 or q.shape[0] != 1 or q.shape[-1] not in SUPPORTED_D or k.shape != q.shape or v.shape != q.shape:
            return f"shape {tuple(q.shape)}"
        if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
            return f"dtype {q.dtype}"
        geometry(q.device, q.shape[-1])
        for name, t in (("q", q[0]), ("k", k[0]), ("v", v[0])):
            _view2d(t, name)
    except Unsupported as error:
        return str(error)
    return None
