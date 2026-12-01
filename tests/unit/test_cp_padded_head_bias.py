"""Exact materialization of head-major FP32 attention bias with zero padding."""
import pytest
from opendde_kernel.integrations.cp_full_key_attention import _padded_head_bias


@pytest.mark.parametrize('n',[3,8,9,65])
def test_single_allocation_bias_matches_original(n):
    torch=pytest.importorskip('torch')
    torch.manual_seed(101)
    original=torch.randn(n,n,4,dtype=torch.bfloat16)
    saved=original.clone();width=((n+7)//8)*8
    raw=original.permute(2,0,1).unsqueeze(0).float()
    expected=torch.nn.functional.pad(raw,(0,width-n,0,width-n)).contiguous()
    actual=_padded_head_bias(original,width,torch)
    assert torch.equal(actual,expected) and torch.equal(original,saved)
    assert actual.is_contiguous() and actual.dtype==torch.float32


def test_bias_rejects_truncation():
    torch=pytest.importorskip('torch')
    with pytest.raises(ValueError):_padded_head_bias(torch.ones(9,9,4),8,torch)
