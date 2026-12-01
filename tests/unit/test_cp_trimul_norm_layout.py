"""The dense normalization kernel must not interpret a CP view as dense."""
import pytest

torch=pytest.importorskip('torch')
pytest.importorskip('triton')
from opendde_kernel.ops.cp_channel_trimul import norm_rows


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA row normalization')
@pytest.mark.parametrize('shape',[(3,37,128),(7,65,512),(257,257,512)])
@pytest.mark.parametrize('layout',['column','channel'])
def test_normalization_matches_same_value_dense_input(shape,layout):
    torch.manual_seed(101)
    rows=torch.randn(*shape,device='cuda',dtype=torch.bfloat16)
    value=(rows.transpose(0,1).contiguous().transpose(0,1) if layout=='column'
           else rows.permute(2,0,1).contiguous().permute(1,2,0))
    saved=value.clone()
    c=shape[-1]
    weights={'ln_in_w':torch.randn(c,device='cuda',dtype=rows.dtype),
             'ln_in_b':torch.randn(c,device='cuda',dtype=rows.dtype)}
    cfg={'LN':{'BM':16,'num_warps':4}}
    expected=norm_rows(rows,weights,cfg)
    actual=norm_rows(value,weights,cfg)
    assert actual.is_contiguous() and torch.equal(actual,expected)
    assert torch.isfinite(actual).all() and torch.equal(value,saved)
