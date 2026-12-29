"""Run the installed host variant directly, independent of CUDA and OpenDDE assets."""
from importlib.util import find_spec
import os
from pathlib import Path
import platform
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn


def route(rc):
    from opendde_kernel.integrations import opendde_runner as runner
    model = NS(enable_structural_token_expansion=True, structural_token_refiner=object())
    obj = NS(model=model, device=NS(type='cuda'), configs=NS(model_name='opendde_v2', dtype='bf16'))
    key = 'OPENDDE_KERNEL_P1_REFINER_TILES'
    with (patch.object(runner, '_runner_report') as report,
          patch.object(runner, '_uses_nocp_opendde', return_value=True),
          patch.object(runner, '_install_inference_diffusion_conditioning_rows') as rows,
          patch.object(runner, 'uninstall_inference_diffusion_conditioning_rows') as remove_rows,
          patch.object(rc, 'uninstall') as remove,
          patch.object(rc, 'install', return_value=True) as install):
        def prepare():
            runner._install_arm_capacity(
                obj, selected_backend='opendde_kernel')

        for flag, world, device, version, dtype, expected in (
                (None, '1', 'cuda', 'opendde_v2', 'bf16', True),
                ('0', '1', 'cuda', 'opendde_v2', 'bf16', False),
                ('1', '1', 'cuda', 'opendde_v2', 'bf16', True),
                (None, '2', 'cuda', 'opendde_v2', 'bf16', False),
                ('1', '2', 'cuda', 'opendde_v2', 'bf16', False),
                (None, '1', 'cpu', 'opendde_v2', 'bf16', False),
                (None, '1', 'cuda', 'opendde_v1', 'bf16', False),
                (None, '1', 'cuda', 'opendde_v2', 'fp32', False)):
            install.reset_mock()
            rows.reset_mock()
            obj.device.type, obj.configs.model_name, obj.configs.dtype = device, version, dtype
            env = {'WORLD_SIZE': world}
            if flag is not None:
                env[key] = flag
            with patch.dict(os.environ, env, clear=True):
                prepare()
            assert install.call_count == rows.call_count == int(expected)
            if expected:
                install.assert_called_once_with(model)
                assert rows.call_args.kwargs == {'single': True}
        obj.configs.dtype = 'bf16'
        report.side_effect = RuntimeError('diagnostic failure')
        with patch.dict(os.environ, {}, clear=True):
            try:
                prepare()
            except RuntimeError as exc:
                assert str(exc) == 'diagnostic failure'
            else:
                raise AssertionError('missing rollback')
        remove.assert_called_once_with(model)
        remove_rows.assert_called_once_with(model)


@torch.no_grad()
def arithmetic(rc):
    torch.manual_seed(117)
    for c in (64, 384, 512):
        n = 13
        z = torch.randn(n, n, c)
        original = z.clone()
        m = NS(c_hidden=c, layer_norm_in=nn.LayerNorm(c), layer_norm_out=nn.LayerNorm(c))
        for name in ('a_p', 'a_g', 'b_p', 'b_g', 'z', 'g'):
            setattr(m, 'linear_' + name, nn.Linear(c, c, bias=False))
        x = m.layer_norm_in(z)
        a = m.linear_a_g(x).sigmoid() * m.linear_a_p(x)
        b = m.linear_b_g(x).sigmoid() * m.linear_b_p(x)
        for m._outgoing in (True, False):
            eq = 'ikc,jkc->ijc' if m._outgoing else 'kic,kjc->ijc'
            product = torch.einsum(eq, a, b)
            expected = z + m.linear_z(m.layer_norm_out(product)) * m.linear_g(x).sigmoid()
            got = rc.triangle(m, z, rc.Tiles(31, 5))
            assert torch.isfinite(got).all() and torch.equal(z, original)
            torch.testing.assert_close(got, expected, atol=1e-5, rtol=2e-5)
        view = rc.norm_for_projection(m.layer_norm_in, z, torch.bfloat16, 3*n*c*4)
        assert torch.equal(view, x.bfloat16()) and view.permute(2, 0, 1).is_contiguous()
    assert rc.plan(800, 512, 40 << 30) is None
    assert rc.plan(3845, 512, 42 << 30) == rc.Tiles(48, 90)
    assert rc.plan(3845, 512, 120 << 30) is None


if __name__ == '__main__':
    host, = sys.argv[1:]
    assert __debug__ and platform.machine() == host
    module = find_spec("opendde_kernel.ops.refiner_capacity")
    if host == 'aarch64':
        assert module and Path(module.origin).resolve().is_relative_to(Path(sys.prefix).resolve())
        from opendde_kernel.ops import refiner_capacity
        route(refiner_capacity)
        arithmetic(refiner_capacity)
    else:
        assert host == 'x86_64' and module is None
    print("Installed capacity checks passed", host, "GPU execution: false")
