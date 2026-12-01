# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
"""Own ordered-BF16 epilogues, extracted from the H20 same-input prototype.

No vendor implementation is included. Rows/count are runtime scalars: changing
the input N does not create a new constexpr shape specialization.
"""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["M"])
def gate_pack(P, MASK, A, B, M, C: tl.constexpr, BLOCK: tl.constexpr):
    ids = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    rows = M.to(tl.int64)
    valid = ids < rows * C
    row, c = ids // C, ids % C
    ga = tl.load(P + row * (4 * C) + c, valid, other=0).to(tl.float32)
    gb = tl.load(P + row * (4 * C) + C + c, valid, other=0).to(tl.float32)
    pa = tl.load(P + row * (4 * C) + 2 * C + c, valid, other=0).to(tl.float32)
    pb = tl.load(P + row * (4 * C) + 3 * C + c, valid, other=0).to(tl.float32)
    mask = tl.load(MASK + row, valid, other=0).to(tl.float32)
    sa = tl.div_rn(1., 1. + libdevice.exp(-ga)).to(tl.bfloat16).to(tl.float32)
    sb = tl.div_rn(1., 1. + libdevice.exp(-gb)).to(tl.bfloat16).to(tl.float32)
    aa = (mask * sa).to(tl.bfloat16).to(tl.float32)
    bb = (mask * sb).to(tl.bfloat16).to(tl.float32)
    tl.store(A + c * rows + row, (aa * pa).to(tl.bfloat16), valid)
    tl.store(B + c * rows + row, (bb * pb).to(tl.bfloat16), valid)


@triton.jit(do_not_specialize=["N"])
def gate_output(P, G, O, N, BLOCK: tl.constexpr):
    ids = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    valid = ids < N.to(tl.int64)
    p = tl.load(P + ids, valid, other=0).to(tl.float32)
    g = tl.load(G + ids, valid, other=0).to(tl.float32)
    gate = tl.div_rn(1., 1. + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    tl.store(O + ids, (p * gate).to(tl.bfloat16), valid)
