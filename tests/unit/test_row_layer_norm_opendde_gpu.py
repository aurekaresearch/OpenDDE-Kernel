"""Real installed-row-kernel contracts against the native consumer module."""
import pytest

torch=pytest.importorskip('torch')
pytest.importorskip('triton')
consumer=pytest.importorskip('opendde.model.triangular.layers')
from opendde_kernel.ops import row_layer_norm as row

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')

@pytest.mark.parametrize('channels',[32,128,512])
@pytest.mark.parametrize('native_kind',['opendde','torch'])
def test_installed_kernel_preserves_native_affine_policy(channels,native_kind):
    generator=torch.Generator(device='cuda').manual_seed(137)
    module=(consumer.OpenFoldLayerNorm(channels) if native_kind=='opendde'
            else torch.nn.LayerNorm(channels)).cuda().eval()
    if native_kind=='torch':
        module=module.bfloat16()
    with torch.no_grad():
        module.weight.copy_(torch.rand(channels,device='cuda',generator=generator)*1.4+.3)
        module.bias.copy_(torch.rand(channels,device='cuda',generator=generator)*1.4-.7)
        if native_kind=='opendde':
            assert (module.weight!=module.weight.bfloat16().float()).any()
        x=torch.randn((257,257,channels),device='cuda',generator=generator).bfloat16()
        expected=module(x)
        before=row.STATS['calls']
        patched=row.install_row_layer_norms(module)
        try:
            actual=module(x)
        finally:
            row.restore_row_layer_norms(patched)
        assert row.STATS['calls']==before+1,'must hit actual row Triton kernel'
        expected_dtype=torch.float32 if native_kind=='opendde' else torch.bfloat16
        assert module.weight.dtype==module.bias.dtype==expected_dtype
        error=(actual.float()-expected.float()).square().mean().sqrt().item()
        assert error<2e-5,error

@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_small_or_fp32_input_keeps_native_fallback(dtype):
    module=consumer.OpenFoldLayerNorm(128).cuda().eval()
    with torch.no_grad():
        x=torch.randn((16,128),device='cuda').to(dtype)
        expected=module(x)
        before=row.STATS['calls']
        patched=row.install_row_layer_norms(module)
        try:actual=module(x)
        finally:row.restore_row_layer_norms(patched)
        assert torch.equal(actual,expected)
        assert row.STATS['calls']==before
