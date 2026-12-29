from unittest.mock import patch

import pytest
import torch

from opendde_kernel.integrations.cp_owned_pair_cache import PairRows, gather_atom_window, mark, selected


@pytest.mark.parametrize('n,size', [(5,8),(19,3),(23,4)])
def test_atom_windows_only_reduce_owned_values(n,size):
    full=torch.arange(n*n*3,dtype=torch.float64).reshape(n,n,3)
    q=torch.tensor([[0,-1,1],[n//2,0,n-1]])
    k=torch.tensor([[-1,0],[1,n//2]])
    expected=full[q[...,None],k[:,None,:],:]
    tile=(n+size-1)//size
    for rank in range(size):
        start=rank*tile;length=max(0,min(tile,n-start))
        local=full[start:start+length].clone()
        mark(local,PairRows(n,start,length,rank,size,None))
        def reduce(values,**kwargs):
            wrapped=torch.where(q<0,q+n,q)
            mask=(wrapped>=start)&(wrapped<start+length)
            torch.testing.assert_close(values,expected.masked_fill(~mask[...,None,None],0))
            # Real all_reduce adds the unique owners of the other queries.
            values.copy_(expected)
        with torch.no_grad(),patch('torch.distributed.all_reduce',side_effect=reduce):
            actual=gather_atom_window(local,q,k)
        torch.testing.assert_close(actual,expected)
        assert local.numel()<=tile*n*3


def test_owned_pair_requires_query_attention(monkeypatch):
    monkeypatch.setenv('LIFERNEL_CP_OWNED_DIFFUSION_PAIR','1')
    monkeypatch.delenv('LIFERNEL_CP_DIFFUSION_QUERY_SHARD',raising=False)
    with pytest.raises(ValueError,match='requires query'):
        selected()
    monkeypatch.setenv('LIFERNEL_CP_DIFFUSION_QUERY_SHARD','1')
    assert selected()


def test_out_of_range_query_is_not_silently_dropped():
    local=torch.ones(2,4,3)
    mark(local,PairRows(4,0,2,0,2,None))
    with torch.no_grad(),pytest.raises(RuntimeError,match='outside global pair'):
        gather_atom_window(local,torch.tensor([[4]]),torch.tensor([[0]]))


@pytest.mark.parametrize("n, empty", [(4, False), (5, True), (6, True), (7, False), (8, False), (9, True)])
def test_ceil_cp4_tail(n, empty):
    from opendde_kernel.integrations.cp_owned_pair_cache import padded_cp_has_empty_rank
    assert padded_cp_has_empty_rank(n, 4) is empty
    assert not padded_cp_has_empty_rank(n, 1)
