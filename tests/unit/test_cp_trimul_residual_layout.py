import pytest
torch=pytest.importorskip('torch')
pytest.importorskip('triton')
from opendde_kernel.ops.cp_channel_trimul import residual_row_chunk

@pytest.mark.parametrize('layout',['contiguous','column','channel'])
def test_logical_residual_chunks_preserve_values_and_do_not_modify_input(layout):
    expected=torch.arange(3*7*4).reshape(3,7,4)
    x=(expected if layout=='contiguous' else expected.transpose(0,1).contiguous().transpose(0,1) if layout=='column'
        else expected.permute(2,0,1).contiguous().permute(1,2,0))
    saved=x.clone()
    for first,length in ((0,1),(1,8),(19,2)):
        actual=residual_row_chunk(x,first,length)
        assert actual.is_contiguous() and torch.equal(actual,expected.reshape(-1,4)[first:first+length])
    assert torch.equal(x,saved)

def test_invalid_residual_chunk_refused():
    with pytest.raises(ValueError):residual_row_chunk(torch.zeros(2,3,4),5,2)
