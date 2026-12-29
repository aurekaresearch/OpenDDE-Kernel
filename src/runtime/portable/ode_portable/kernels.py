"""Portable, inference-only projections and unmasked triangle attention.

The two leading pair axes are independent outer rows and query/key positions.
All activation addresses use 64-bit offsets. There are no length profiles.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def quant_rows(X, Q, S, K: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, B)
    index = r * K + c
    x = tl.load(X + index, c < K, 0.0).to(tl.float32)
    peak = tl.max(tl.abs(x), 0)
    scale = tl.where(peak > 0.0, peak / 127.0, 1.0)
    # Preserve invalid rows as invalid output instead of silently quantizing NaNs.
    bad = tl.max((x != x).to(tl.int32), 0)  # noqa: PLR0124 - Triton NaN predicate
    tl.store(S + r, tl.where(bad != 0, float("nan"), scale))
    y = tl.minimum(tl.maximum(x / scale, -127.0), 127.0)
    base = tl.floor(y)
    fraction = y - base
    up = (fraction > 0.5) | ((fraction == 0.5) & ((base.to(tl.int32) & 1) != 0))
    tl.store(Q + index, (base + up.to(tl.float32)).to(tl.int8), c < K)


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def project(
    A,
    W,
    AS,
    WS,
    OUT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    rows = (tile // tl.cdiv(N, BN) * BM + tl.arange(0, BM)).to(tl.int64)
    cols = (tile % tl.cdiv(N, BN) * BN + tl.arange(0, BN)).to(tl.int64)
    acc = tl.full((BM, BN), 0, tl.int32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + tl.arange(0, BK)
        a = tl.load(
            A + rows[:, None] * K + k[None, :],
            (rows[:, None] < M) & (k[None, :] < K),
            0,
        )
        w = tl.load(
            W + cols[None, :] * K + k[:, None],
            (cols[None, :] < N) & (k[:, None] < K),
            0,
        )
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)
    ax = tl.load(AS + rows, rows < M, 0.0)
    wx = tl.load(WS + cols, cols < N, 0.0)
    value = acc.to(tl.float32) * ax[:, None] * wx[None, :]
    if OUT.dtype.element_ty == tl.bfloat16:
        value = value.to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(
        OUT + rows[:, None] * N + cols[None, :],
        value,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit(
    do_not_specialize=["N", "ACTIVE"], do_not_specialize_on_alignment=["N", "ACTIVE"]
)
def triangle(
    PACK,
    BIAS,
    IDS,
    OUT,
    N,
    ACTIVE,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # PACK is [outer,N,4,H,D]. BIAS is shared by all outer rows.
    tile = tl.program_id(0)
    head = tl.load(IDS + tile % ACTIVE)
    group = tile // ACTIVE
    outer = (group // tl.cdiv(N, BM)).to(tl.int64)
    pos = (group % tl.cdiv(N, BM) * BM + tl.arange(0, BM)).to(tl.int64)
    d = tl.arange(0, D)
    qaddr = ((outer * N + pos[:, None]) * 4 * H + head) * D + d[None, :]
    q = tl.load(PACK + qaddr, pos[:, None] < N, 0.0)
    peak = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.full((BM,), 0.0, tl.float32)
    acc = tl.full((BM, D), 0.0, tl.float32)
    for t in range(tl.cdiv(N, BN)):
        key = (t * BN + tl.arange(0, BN)).to(tl.int64)
        kaddr = ((outer * N + key[:, None]) * 4 * H + head + H) * D + d[None, :]
        k = tl.load(PACK + kaddr, key[:, None] < N, 0.0)
        v = tl.load(PACK + kaddr + H * D, key[:, None] < N, 0.0)
        bias = tl.load(
            BIAS + (head.to(tl.int64) * N + pos[:, None]) * N + key[None, :],
            (pos[:, None] < N) & (key[None, :] < N),
            0.0,
        )
        logits = tl.dot(q, tl.trans(k), input_precision="ieee") * (D**-0.5) + bias.to(
            tl.float32
        )
        logits = tl.where(key[None, :] < N, logits, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(logits, 1))
        adjust = tl.exp(peak - new_peak)
        prob = tl.exp(logits - new_peak[:, None])
        acc = acc * adjust[:, None] + tl.dot(
            prob.to(v.dtype), v, input_precision="ieee"
        )
        denom = denom * adjust + tl.sum(prob, 1)
        peak = new_peak
    g = tl.load(PACK + qaddr + 3 * H * D, pos[:, None] < N, 0.0)
    out = acc / denom[:, None] * tl.sigmoid(g.to(tl.float32))
    dest = ((outer * N + pos[:, None]) * H + head) * D + d[None, :]
    tl.store(OUT + dest, out, pos[:, None] < N)


def pack(x):
    x = x.contiguous()
    k = x.shape[-1]
    rows = x.numel() // k
    q = torch.empty((rows, k), dtype=torch.int8, device=x.device)
    scales = torch.empty(rows, dtype=torch.float32, device=x.device)
    quant_rows[(rows,)](x, q, scales, k, triton.next_power_of_2(k), num_warps=4)
    return q, scales


def linear(x, weights):
    w, ws = weights
    n, k = w.shape
    if x.shape[-1] != k or not 0 < k <= 65536:
        raise ValueError("invalid INT8 contraction")
    a, scales = pack(x)
    m = a.size(0)
    out = torch.empty((*x.shape[:-1], n), dtype=torch.bfloat16, device=x.device)
    project[(triton.cdiv(m, 128) * triton.cdiv(n, 128),)](
        a, w, scales, ws, out, m, n, k, 128, 128, 64, num_warps=4, num_stages=3
    )
    return out


def attend(packed, bias, ids):
    outer, n, _ = packed.shape
    h, active = bias.size(-1), ids.numel()
    if packed.shape[-1] != 4 * h * 32 or bias.shape != (n, n, h):
        raise ValueError("invalid attention geometry")
    out = packed.new_empty((outer, n, h * 32))
    if active != h:
        out.zero_()
    triangle[(outer * triton.cdiv(n, 64) * active,)](
        packed.contiguous(),
        bias.permute(2, 0, 1).contiguous(),
        ids,
        out,
        n,
        active,
        h,
        32,
        64,
        64,
        num_warps=4,
        num_stages=2,
    )
    return out


@triton.jit(
    do_not_specialize=["M", "N", "P"], do_not_specialize_on_alignment=["M", "N", "P"]
)
def paired(
    A,
    W,
    AS,
    WS,
    OUT,
    M,
    N,
    P,
    C: tl.constexpr,
    K: tl.constexpr,
    TM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Both accumulators reuse one quantized activation tile. TM output
    # is already laid out for channel-batched contraction.
    t = tl.program_id(0)
    tid = t // tl.cdiv(C, BN)
    if TM:
        row = tid // tl.cdiv(N, BM)
        col = tid % tl.cdiv(N, BM) * BM + tl.arange(0, BM)
        r = row * N + col
        valid_row = col < N
    else:
        r = tid * BM + tl.arange(0, BM)
        valid_row = r < M
    r = r.to(tl.int64)
    c = (t % tl.cdiv(C, BN) * BN + tl.arange(0, BN)).to(tl.int64)
    if A.dtype.element_ty == tl.int8:
        u = tl.full((BM, BN), 0, tl.int32)
        v = tl.full((BM, BN), 0, tl.int32)
    else:
        u = tl.full((BM, BN), 0.0, tl.float32)
        v = tl.full((BM, BN), 0.0, tl.float32)
    for b in range(tl.cdiv(K, BK)):
        k = b * BK + tl.arange(0, BK)
        a = tl.load(
            A + r[:, None] * K + k[None, :], valid_row[:, None] & (k[None, :] < K), 0
        )
        addr = c[None, :] * K + k[:, None]
        valid = (c[None, :] < C) & (k[:, None] < K)
        w0 = tl.load(W + addr, valid, 0)
        w1 = tl.load(W + addr + C * K, valid, 0)
        if A.dtype.element_ty == tl.int8:
            u = tl.dot(a, w0, u, out_dtype=tl.int32)
            v = tl.dot(a, w1, v, out_dtype=tl.int32)
        else:
            u = tl.dot(a, w0, u)
            v = tl.dot(a, w1, v)
    if A.dtype.element_ty == tl.int8:
        sx = tl.load(AS + r, valid_row, 0.0)
        s0 = tl.load(WS + c, c < C, 0.0)
        s1 = tl.load(WS + c + C, c < C, 0.0)
        x = (
            (u.to(tl.float32) * sx[:, None] * s0[None, :])
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        y = (
            (v.to(tl.float32) * sx[:, None] * s1[None, :])
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    else:
        x = u.to(tl.bfloat16).to(tl.float32)
        y = v.to(tl.bfloat16).to(tl.float32)
    if TM:
        z = tl.sigmoid(x).to(tl.bfloat16).to(tl.float32) * y
        dst = c[:, None] * P * P + row * P + col[None, :]
        tl.store(OUT + dst, tl.trans(z), (c[:, None] < C) & valid_row[None, :])
    else:
        z = (x * tl.sigmoid(x)).to(tl.bfloat16).to(tl.float32) * y
        dst = r[:, None] * C + c[None, :]
        tl.store(OUT + dst, z, valid_row[:, None] & (c[None, :] < C))


@triton.jit(do_not_specialize=["N", "P"], do_not_specialize_on_alignment=["N", "P"])
def column_norm(X, W, B, Y, N, P, C: tl.constexpr, EPS: tl.constexpr, BM: tl.constexpr):
    # Read neighboring columns of the contracted channels, normalize across
    # the channels and write compact rows, dropping the zero extension.
    t = tl.program_id(0)
    i = (t // tl.cdiv(N, BM)).to(tl.int64)
    j = (t % tl.cdiv(N, BM) * BM + tl.arange(0, BM)).to(tl.int64)
    c = tl.arange(0, C).to(tl.int64)
    x = tl.load(X + c[:, None] * P * P + i * P + j[None, :], j[None, :] < N, 0.0).to(
        tl.float32
    )
    w = tl.load(W + c).to(tl.float32)
    b = tl.load(B + c).to(tl.float32)
    d = x - tl.sum(x, 0)[None, :] / C
    s = tl.rsqrt(tl.sum(d * d, 0) / C + EPS)
    y = d * s[None, :] * w[:, None] + b[:, None]
    tl.store(Y + (i * N + j[None, :]) * C + c[:, None], y, j[None, :] < N)


def gated(x, weights, *, triangle_mode):
    w, ws = weights
    c, k = w.shape[0] // 2, w.shape[1]
    if x.shape[-1] != k or w.shape[0] != 2 * c or not 0 < k <= 65536:
        raise ValueError("invalid paired projection")
    if w.dtype == torch.bfloat16:
        if x.dtype != w.dtype or ws is not None or not w.is_contiguous():
            raise ValueError("invalid auxiliary weights")
        a = x.contiguous().view(-1, k)
        s = None
    else:
        a, s = pack(x)
    m = a.shape[0]
    n = p = 1
    if triangle_mode:
        n = x.shape[0]
        if x.ndim != 3 or x.shape[1] != n or c % 2:
            raise ValueError("invalid triangle operands")
        p = triton.cdiv(n, 16) * 16
        out = x.new_empty((2, c // 2, p, p), dtype=torch.bfloat16)
        if p != n:
            out[:, :, n:, :].zero_()
            out[:, :, :n, n:].zero_()
    else:
        out = x.new_empty((*x.shape[:-1], c), dtype=torch.bfloat16)
    bm = 128 if w.dtype == torch.int8 else 64
    blocks = n * triton.cdiv(n, bm) if triangle_mode else triton.cdiv(m, bm)
    paired[(blocks * triton.cdiv(c, 64),)](
        a,
        w,
        s,
        ws,
        out,
        m,
        n,
        p,
        c,
        k,
        triangle_mode,
        bm,
        64,
        32 if w.dtype == torch.bfloat16 else 64,
        num_warps=4,
        num_stages=3,
    )
    return out


def contract(ab, n, outgoing, norm):
    a, b = ab.unbind()
    c, p, _ = a.shape
    if c != triton.next_power_of_2(c) or c > 1024 or p < n:
        raise ValueError("invalid column normalization")
    y = torch.bmm(a, b.mT) if outgoing else torch.bmm(a.mT, b)
    out = y.new_empty((n, n, c))
    column_norm[(n * triton.cdiv(n, 16),)](
        y,
        norm.weight.bfloat16(),
        norm.bias.bfloat16(),
        out,
        n,
        p,
        c,
        norm.eps,
        16,
        num_warps=4,
        num_stages=2,
    )
    return out
