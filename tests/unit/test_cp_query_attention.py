from types import SimpleNamespace

import pytest
import torch

from opendde_kernel.integrations.cp_query_attention import query_sharded_attention, query_attention_context


@pytest.mark.parametrize('n', [1, 5, 19])
@pytest.mark.parametrize('size', [2, 3, 4, 8])
def test_ragged_query_rows_and_linear_gather(n, size):
    torch.manual_seed(41)
    heads, dim, batch, samples = 2, 4, 2, 3
    q, k, v = [torch.randn(batch, samples, n, heads*dim, dtype=torch.float64) for _ in range(3)]
    bias = torch.randn(batch, 1, heads, n, n, dtype=q.dtype)
    def attention(q, k, v, biases, metadata, buffers):
        width = q.shape[-2]
        qt = q.reshape(batch, samples, width, heads, dim).transpose(-3, -2)
        kt = k.reshape(batch, samples, n, heads, dim).transpose(-3, -2)
        vt = v.reshape(batch, samples, n, heads, dim).transpose(-3, -2)
        logits = qt @ kt.transpose(-1, -2) / dim**.5 + biases[-1]
        return (logits.softmax(-1) @ vt).transpose(-3, -2).contiguous().reshape(batch*samples, width, heads, dim)
    reference = attention(q, k, v, [bias], None, None)
    tile = (n+size-1)//size
    for rank in range(size):
        start, length = rank*tile, max(0, min(tile, n-rank*tile))
        class Gather:
            def all_gather_into_tensor(self, output, local, group):
                torch.testing.assert_close(local[:length], reference[:,start:start+length].transpose(0, 1))
                assert not local[length:].count_nonzero()
                assert output.numel() == size*tile*batch*samples*heads*dim
                output.zero_()
                output[:n].copy_(reference.transpose(0, 1))
        owner = SimpleNamespace(torch=torch, dist=Gather(), group=None, rank=rank, size=size,
            n=n, heads=heads, columns=n, start=start, length=length, tile=tile,
            query_calls=0, query_output_gather_bytes=0)
        with torch.no_grad():
            result = query_sharded_attention(attention,q,k,v,[bias[...,start:start+length,:]],None,{},owner)
        torch.testing.assert_close(result, reference)
        assert owner.query_calls == 1


def test_backend_hooks_are_restored_on_failure():
    class Attention:
        def _backend_attention(self, *args):return 'original'
    attention = Attention()
    transformer = SimpleNamespace(layers=[SimpleNamespace(pair_bias_attn=attention)])
    owner = SimpleNamespace()
    with pytest.raises(RuntimeError, match='sentinel'):
        with query_attention_context(transformer,owner):
            assert '_backend_attention' in attention.__dict__
            with pytest.raises(RuntimeError, match='nest'):
                with query_attention_context(transformer,owner):pass
            raise RuntimeError('sentinel')
    assert '_backend_attention' not in attention.__dict__
    assert not owner._query_context_active
    assert attention._backend_attention() == 'original'
