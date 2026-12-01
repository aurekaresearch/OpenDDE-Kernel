"""Padded row ownership must not force a second complete GPU output plane."""
import pytest
from opendde_kernel.integrations import cp_full_key_attention as member


@pytest.mark.parametrize('valid,total',[(3,3),(3,4),(1,8),(6,7)])
@pytest.mark.parametrize('dtype_name',['float32','bfloat16'])
def test_padded_private_update_reused_without_modifying_input(valid,total,dtype_name):
    torch=pytest.importorskip('torch');dtype=getattr(torch,dtype_name)
    torch.manual_seed(101);z=torch.randn(total,7,4,dtype=dtype);saved=z.clone()
    host=torch.randn(valid,7,4,dtype=dtype);host_saved=host.clone()
    with torch.no_grad():
        update=member._materialize_update(host,'cpu',output_rows=total)
        expected=torch.zeros_like(z);expected[:valid]=z[:valid]+host
        result=member._residual_result(z[:valid],update,z,torch)
    assert result is update and torch.equal(result,expected)
    assert torch.equal(z,saved)
    if total>valid:assert torch.equal(host,host_saved)


def test_borrowed_update_must_not_be_consumed():
    torch=pytest.importorskip('torch');z=torch.ones(4,7,4);saved=z.clone()
    with torch.no_grad():result=member._residual_result(z[:3],z,z,torch)
    assert result is not z and torch.equal(z,saved)
    assert torch.equal(result[:3],z[:3]*2) and not bool(result[3:].any())


def test_private_padded_tail_is_cleared_before_public_return():
    torch=pytest.importorskip('torch');z=torch.ones(4,7,4);update=torch.full_like(z,2)
    with torch.no_grad():result=member._residual_result(z[:3],update,z,torch)
    assert result is update and torch.equal(result[:3],z[:3]+2)
    assert not bool(result[3:].any()) and bool((z==1).all())


def test_partial_storage_and_wrong_padding_retain_guards():
    torch=pytest.importorskip('torch');z=torch.ones(4,7,4)
    with pytest.raises(ValueError):member._materialize_update(z,'cpu',output_rows=3)
    with torch.no_grad():
        update=torch.ones(5,7,4)[:4]
        result=member._residual_result(z[:3],update,z,torch)
    assert result is not update and torch.equal(result[:3],z[:3]+1)
    assert not bool(result[3:].any())
