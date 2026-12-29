"""Explicit hardware smoke test. No downloads, checkpoint, or network access."""

import argparse
import json
import sys
from pathlib import Path

import torch


@torch.no_grad()
def smoke(ops, expected):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one CUDA device")
    props = torch.cuda.get_device_properties(0)
    if props.major * 10 + props.minor != expected:
        raise RuntimeError(f"wrong device {props.name}")
    rng = torch.Generator().manual_seed(12374)
    rows = []
    for m, n in ((1, 512), (63, 2048), (64, 512), (65, 2048), (131, 512)):
        a = torch.randn(m, 512, generator=rng, dtype=torch.bfloat16)
        w = torch.randn(n, 512, generator=rng)
        if m > 1:
            a[0].zero_()
        qw, sw = ops.pack(w.cuda())
        qa, sa = ops.pack(a.cuda())
        for x, q, s in ((a, qa, sa), (w, qw, sw)):
            scale = x.float().abs().amax(1) / 127
            scale[scale == 0.0] = 1.0
            torch.testing.assert_close(s.cpu(), scale, rtol=1e-5, atol=0)
            grid = x.float() / scale[:, None]
            if ((grid - q.cpu().float()).abs() > 0.5001).any():
                raise RuntimeError("unexpected row quantization error")
        y = ops.linear(a.cuda(), (qw, sw)).float().cpu()
        ref = (qa.cpu().int() @ qw.cpu().int().T).float() * sa.cpu()[:, None] * sw.cpu()
        torch.testing.assert_close(y, ref, atol=1e-5, rtol=0.004)
        rows.append(
            {"op": "int8", "m": m, "n": n, "maxabs": float((y - ref).abs().max())}
        )
    for n, heads in ((1, 8), (31, 12), (64, 16), (65, 8), (257, 12), (511, 16)):
        pack = torch.randn(2, n, 4, 16, 32, dtype=torch.bfloat16, generator=rng)
        bias = torch.randn(n, n, 16, dtype=torch.bfloat16, generator=rng)
        ids = torch.randperm(16, generator=rng)[:heads].int()
        y = ops.attend(pack.flatten(2).cuda(), bias.cuda(), ids.cuda()).cpu().float()
        q, k, v, g = [x.transpose(1, 2).float() for x in pack.unbind(2)]
        logit = q @ k.transpose(-1, -2) / 32**0.5 + bias.permute(2, 0, 1).float()
        ref = ((logit.softmax(-1) @ v) * g.sigmoid()).transpose(1, 2)
        inactive = ~torch.isin(torch.arange(16), ids)
        ref[:, :, inactive] = 0
        if y.reshape(2, n, 16, 32)[:, :, inactive].count_nonzero():
            raise RuntimeError("inactive head contributed")
        rel = float((y - ref.flatten(2)).norm() / ref.norm())
        if not rel < 0.01 or not torch.isfinite(y).all():
            raise RuntimeError(("triangle error", n, rel))
        rows.append({"op": "triangle", "n": n, "heads": heads, "relative_l2": rel})
    for n in (15, 16, 17, 65):
        x = torch.randn(n, n, 512, generator=rng, dtype=torch.bfloat16).cuda()
        norm = torch.nn.LayerNorm(512, dtype=torch.bfloat16, device=x.device)
        for tm in (True, False):
            c = 1024 if tm else 2048
            w = torch.randn(2 * c, 512, generator=rng).cuda() * 0.04
            packed = ops.pack(w)
            a, b = ops.linear(x, packed).float().chunk(2, dim=-1)
            test = ops.gated(x, packed, triangle_mode=tm)
            if not tm:
                target = (torch.nn.functional.silu(a).bfloat16().float() * b).bfloat16()
                checks = [("transition", test, target)]
            else:
                target = (a.sigmoid().bfloat16().float() * b).bfloat16()
                if test[:, :, n:].count_nonzero() or test[:, :, :, n:].count_nonzero():
                    raise AssertionError("nonzero padded channels")
                checks = [
                    (
                        "multiplication",
                        test[:, :, :n, :n].flatten(0, 1).permute(1, 2, 0),
                        target,
                    )
                ]
                aa, bb = test.unbind()
                for outgoing in (False, True):
                    raw = torch.bmm(aa, bb.mT) if outgoing else torch.bmm(aa.mT, bb)
                    want = norm(raw[:, :n, :n].permute(1, 2, 0).contiguous())
                    checks.append(
                        (
                            "contract_out" if outgoing else "contract_in",
                            ops.contract(test, n, outgoing, norm),
                            want,
                        )
                    )
            for name, val, ref in checks:
                rel = float((val.float() - ref.float()).norm() / ref.float().norm())
                if not rel < 0.01 or not torch.isfinite(val).all():
                    raise RuntimeError((name, n, rel))
                rows.append({"op": name, "n": n, "relative_l2": rel})
    for tm, c in ((True, 1024), (False, 1024), (False, 2048)):
        n = 33
        a = torch.randn((n, n, 512), generator=rng, dtype=torch.bfloat16).cuda()
        w = (torch.randn(2 * c, 512, generator=rng) * 0.04).bfloat16().cuda()
        gate, y = torch.nn.functional.linear(a, w).chunk(2, -1)
        got = ops.gated(a, (w, None), triangle_mode=tm)
        if tm:
            got = got[:, :, :n, :n].flatten(0, 1).permute(1, 2, 0)
        ref = (gate.sigmoid() if tm else torch.nn.functional.silu(gate)) * y
        rel = float((got.float() - ref.float()).norm() / ref.float().norm())
        if not rel < 0.01 or not got.isfinite().all():
            raise RuntimeError(("auxiliary", tm, c, rel))
        rows.append({"op": "aux_gated", "triangle": tm, "width": c, "relative_l2": rel})
    from ode_portable.cuda_attention import Attention
    from ode_portable.adapter import Adapter

    fused = Attention()
    for n in (1, 31, 63, 64, 65, 257, 511):
        x = torch.randn((3, n, 4, 16, 32), generator=rng, dtype=torch.bfloat16)
        bias = torch.randn((16, n, n), generator=rng, dtype=torch.bfloat16)
        # Exercise both ordinary and extreme-logit normalization.
        bias[:, 0, :] += 120
        q, k, v, g = [t.transpose(1, 2).float() for t in x.unbind(2)]
        ref = (
            ((q @ k.mT / 32**0.5 + bias.float()).softmax(-1) @ v) * g.sigmoid()
        ).transpose(1, 2)
        packed = torch.stack(
            (x[:, :, 1], x[:, :, 2], x[:, :, 0], x[:, :, 3]), dim=3
        ).contiguous()
        assert torch.equal(
            packed[0, 0].flatten(), Adapter.kvqg(x[0, 0].reshape(2048, 1)).flatten()
        )
        got = fused.run(packed.flatten(2).cuda(), fused.bias(bias.cuda())).cpu().float()
        rel = float((got - ref.flatten(2)).norm() / ref.norm())
        if not rel < 0.012 or not torch.isfinite(got).all():
            raise RuntimeError(("cuda attention", n, rel))
        rows.append(
            {"op": "cuda_attention", "n": n, "relative_l2": rel, "image": fused.sha}
        )
    torch.cuda.synchronize()
    return {
        "sm": expected,
        "device": props.name,
        "torch": torch.__version__,
        "rows": rows,
        "model_run": False,
    }


if __name__ == "__main__":
    import os

    p = argparse.ArgumentParser()
    p.add_argument("--installed", type=Path, required=True)
    p.add_argument("--expect-sm", type=int, choices=[80, 90, 100, 120], required=True)
    args = p.parse_args()
    if os.environ.get("TRITON_INTERPRET", "0") != "0":
        p.error("interpreter mode does not qualify a hardware run")
    root = args.installed.resolve(strict=True)
    sys.path.insert(0, str(root / "portable"))
    import hashlib

    from ode_portable import kernels

    key = "portable/ode_portable/kernels.py"
    file = Path(kernels.__file__).resolve()
    pin = json.loads((root / "inventory.json").read_text())[key]
    if file != root / key or hashlib.sha256(file.read_bytes()).hexdigest() != pin:
        raise RuntimeError("unexpected kernel source")
    print(
        json.dumps(
            dict(kernel_sha256=pin, **smoke(kernels, args.expect_sm)), allow_nan=False
        )
    )
