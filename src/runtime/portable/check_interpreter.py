"""Run the actual kernel bodies under TRITON_INTERPRET=1 using CPU tensors."""

import json
import os

import torch
from ode_portable import kernels


def qref(x):
    x = x.float()
    high = x.abs().amax(-1)
    scale = torch.where(high > 0, high / 127.0, 1.0)
    return torch.round(x / scale[:, None]).clamp(-127, 127).to(torch.int8), scale


def dot(qa, qw, raw, s1, s2):
    m, k = qa.shape
    n = qw.size(0)
    kernels.project[(((m + 63) // 64) * ((n + 63) // 64),)](
        qa, qw, s1, s2, raw, m, n, k, 64, 64, 64
    )


def run():
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("TRITON_INTERPRET=1 required")
    torch.manual_seed(773)
    rows = []
    for m, n, k in [(1, 512, 512), (65, 2048, 512), (127, 129, 193)]:
        a = torch.randn(m, k)
        if m > 1:
            a[0].zero_()
        w = torch.randn(n, k)
        qa, sa = qref(a)
        qw, sw = qref(w)
        for x, q, s in ((a, qa, sa), (w, qw, sw)):
            y, t = kernels.pack(x)
            torch.testing.assert_close(y, q, rtol=0, atol=0)
            torch.testing.assert_close(t, s, rtol=1.0e-6, atol=0)
        y = kernels.linear(a, (qw, sw))
        raw = torch.empty(m, n)

        dot(qa, qw, raw, torch.ones_like(sa), torch.ones_like(sw))
        integer = (qa.int() @ qw.int().T).float()
        torch.testing.assert_close(raw, integer, rtol=0, atol=0)
        dot(qa, qw, raw, sa, sw)
        expected = integer * sa[:, None] * sw[None, :]
        torch.testing.assert_close(raw, expected, rtol=0, atol=0)
        ref = expected.bfloat16()
        trunc = (expected.view(torch.int32) >> 16).to(torch.int16).view(torch.bfloat16)
        if not torch.equal(y, ref) and not torch.equal(y, trunc):
            raise AssertionError("neither BF16 rounding mode explains output")
        torch.testing.assert_close(y, ref, rtol=0.008, atol=1.0e-4)
        rows.append(
            {
                "op": "linear",
                "dims": [m, n, k],
                "int_diff": 0,
                "fp32_diff": 0,
                "diff_rn": int((y != ref).sum()),
                "diff_trunc": int((y != trunc).sum()),
            }
        )
    # FP32 interpreter covers tile order and address math independently of
    # the device's bfloat16 MMA. CPU tensors, no GPU speed or model claims.
    for n, keep in [(1, 16), (63, 8), (64, 12), (65, 16), (131, 8)]:
        x = torch.randn(2, n, 4, 16, 32)
        b = torch.randn(n, n, 16)
        ids = torch.randperm(16)[:keep].int().contiguous()
        y = kernels.attend(x.flatten(2), b, ids).view(2, n, 16, 32)
        q, k, v, g = [p.transpose(1, 2) for p in x.unbind(2)]
        scores = (q @ k.transpose(-1, -2)) / 32**0.5 + b.permute(2, 0, 1)
        ref = (scores.softmax(-1) @ v * g.sigmoid()).transpose(1, 2)
        ref[:, :, ~torch.isin(torch.arange(16), ids)] = 0.0
        torch.testing.assert_close(y, ref, rtol=1.0e-4, atol=3.0e-6)
        rows.append(
            {
                "op": "attention",
                "n": n,
                "active": keep,
                "maxabs": float((ref - y).abs().max()),
            }
        )
    print(json.dumps(rows))


if __name__ == "__main__":
    run()
