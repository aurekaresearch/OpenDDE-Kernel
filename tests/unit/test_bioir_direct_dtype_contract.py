"""Direct square/rectangular CuTe ABI must not reinterpret mixed bias bytes."""
import pytest
import torch
from opendde_kernel.backends import bioir


@pytest.mark.parametrize('rectangular',[False,True])
def test_fp32_bias_keeps_fp32_arithmetic_and_never_launches_cute(monkeypatch,rectangular):
    torch.manual_seed(101)
    q=torch.randn(1,2,3,2,4,dtype=torch.bfloat16)
    width=5 if rectangular else 3
    k,v=[torch.randn(1,2,width,2,4,dtype=q.dtype) for _ in range(2)]
    mask=torch.ones(1,2,width,dtype=torch.bool)
    bias=torch.randn(1,2,3,width,dtype=torch.float32)
    def forbidden(*args,**kwargs):
        raise AssertionError('unsupported dtype reached native CuTe')
    monkeypatch.setattr(bioir,'_pairwise_backend',forbidden)
    fn=(bioir._bioir_rectangular_triangle_attention_block_canonical if rectangular
        else bioir._bioir_triangle_attention_block_canonical)
    actual=fn(q,k,v,mask,bias)
    expected=bioir._torch_attention_block_canonical(q,k,v,mask,bias)
    assert torch.isfinite(actual.output).all() and torch.isfinite(actual.lse).all()
    assert actual.output.dtype==q.dtype and actual.lse.dtype==torch.float32
    torch.testing.assert_close(actual.output,expected.output,rtol=0,atol=0)
    torch.testing.assert_close(actual.lse,expected.lse,rtol=0,atol=0)


def test_qkv_dtype_mismatch_is_rejected_before_native_dispatch():
    q=torch.zeros(1,2,3,2,4,dtype=torch.bfloat16)
    k=q.float();v=q.clone()
    mask=torch.ones(1,2,3);bias=torch.zeros(1,2,3,3,dtype=q.dtype)
    with pytest.raises(TypeError,match='same dtype'):
        bioir._bioir_rectangular_triangle_attention_block_canonical(q,k,v,mask,bias)
