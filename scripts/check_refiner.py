"""Exercise the ARM tiled refiner against unmodified OpenDDE 2 modules."""
import argparse
import json
from types import SimpleNamespace

import torch
from opendde.model.modules.pairformer import PairformerStack
from opendde_kernel.ops import refiner_capacity as rc


def dense(q, k, v, mask, bias):
    assert mask is None
    logits = (q / q.shape[-1]**0.5) @ k.transpose(-2, -1)
    return (logits + bias).softmax(-1) @ v


@torch.no_grad()
def compare(n, c, dtype, device):
    torch.manual_seed(190)
    stack = PairformerStack(n_blocks=2, n_heads=4, c_z=c, c_s=64,
                            hidden_scale_up=True, num_intermediate_factor=2)
    stack.eval().requires_grad_(False)
    for p in stack.parameters():
        if p.ndim == 2:
            p.normal_(std=p.size(-1)**-0.5 * 0.35)
    stack.to(device)
    x = torch.randn(n, 64, dtype=dtype, device=device)
    z = torch.randn(n, n, c, dtype=dtype, device=device)
    extra = torch.randn(n, n, dtype=dtype, device=device)
    snapshot = [t.clone() for t in (x, z, extra)]
    core = dense
    if device == 'cuda':
        from opendde_kernel.ops.flashpairformer_attention import flashpairformer_attention_projected
        core = flashpairformer_attention_projected
    tiles = rc.Tiles(31, 5)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        s0, z0 = stack(x, z, None, extra_attn_bias=extra)
        steps = []
        s1, z1 = rc.refine(stack, x, z, extra, tiles, core, lambda i, *_: steps.append(i))
        assert steps == [0, 1]
        errors = []
        for a, b in ((s0, s1), (z0, z1)):
            assert a.dtype == b.dtype and b.shape == a.shape and b.is_contiguous()
            assert torch.isfinite(b).all()
            rel = ((a.float() - b.float()).norm() / a.float().norm()).item()
            errors.append(rel)
            if dtype == torch.float32:
                torch.testing.assert_close(a, b, atol=1e-5, rtol=2e-5)
            else:
                assert rel < 0.01, rel
        assert all(torch.equal(l, r) for l, r in zip((x, z, extra), snapshot))
        model = SimpleNamespace(structural_token_refiner=stack)
        assert rc.install(model)
        try:
            s2, z2 = stack(x, z, None, extra_attn_bias=extra)
            assert torch.equal(s0, s2) and torch.equal(z0, z2)
        finally:
            rc.uninstall(model)
        assert 'forward' not in vars(stack)
    data = z
    norm = torch.nn.LayerNorm(c, elementwise_affine=False).to(device)
    expect = norm(data.float()).permute(2, 0, 1).contiguous().bfloat16()
    got = rc.norm_for_projection(norm, data, torch.bfloat16, 3 * n * c * 4)
    assert got.permute(2, 0, 1).is_contiguous()
    assert torch.equal(got.permute(2, 0, 1), expect)
    return dict(n=n, c=c, dtype=str(dtype), relative_l2=errors)


def lifecycle():
    from opendde.model.opendde import OpenDDE
    from opendde.model.modules.diffusion import DiffusionModule
    # Allocate only Python module shells for the two outer bindings.
    model = OpenDDE.__new__(OpenDDE)
    torch.nn.Module.__init__(model)
    diffusion = DiffusionModule.__new__(DiffusionModule)
    torch.nn.Module.__init__(diffusion)
    model.diffusion_module = diffusion
    stack = PairformerStack(n_blocks=1, n_heads=4, c_z=64, c_s=64,
                            hidden_scale_up=True, num_intermediate_factor=2)
    model.structural_token_refiner = stack
    model.eval()
    # Exercise the installed integration and its real ownership checks.
    # Only the upstream preparation and device description are simulated.
    from unittest.mock import patch
    from opendde_kernel.integrations import opendde_runner as runner
    import os
    model.enable_structural_token_expansion = True
    instance = SimpleNamespace(model=model, device=torch.device('cuda'),
                               configs=SimpleNamespace(model_name='opendde_v2', dtype='bf16'))
    with (patch.object(runner, '_uses_nocp_opendde', return_value=True),
          patch.object(runner, '_runner_report')):
        for env, expected in [({}, True), ({'OPENDDE_KERNEL_P1_REFINER_TILES': '0'}, False)]:
            with patch.dict(os.environ, env, clear=True):
                runner._install_arm_capacity(
                    instance, selected_backend='opendde_kernel')
                assert hasattr(model, '_opendde_kernel_refiner_capacity') == expected
                if expected:
                    rc.uninstall(model)
                assert 'forward' not in vars(stack)
    slots = [(model, 'main_inference_loop'), (model, 'run_sample_diffusion_stage'),
             (stack, 'forward'), (diffusion, 'f_forward')]

    def reject(fn):
        try:
            fn(model)
        except RuntimeError:
            return
        raise AssertionError('foreign or duplicate binding accepted')

    for obj, name in slots:
        setattr(obj, name, lambda: None)
        reject(rc.install)
        delattr(obj, name)
        assert all(k not in vars(x) for x, k in slots)
    assert rc.install(model)
    reject(rc.install)
    for obj, name in slots:
        saved = vars(obj)[name]
        setattr(obj, name, lambda: None)
        reject(rc.uninstall)
        assert all(k in vars(x) for x, k in slots)
        setattr(obj, name, saved)
    rc.uninstall(model)
    assert all(k not in vars(x) for x, k in slots)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    dev = parser.parse_args().device
    lifecycle()
    assert rc.plan(800, 512, 40 << 30) is None
    assert rc.plan(3845, 512, 42 << 30).channels < 512
    assert rc.plan(3845, 512, 120 << 30) is None
    cases = [(11, 64), (13, 384), (19, 512), (65, 512)]
    dtypes = [torch.bfloat16] if dev == 'cuda' else [torch.float32, torch.bfloat16]
    print(json.dumps([compare(n, c, dtype, dev) for n, c in cases for dtype in dtypes]))
