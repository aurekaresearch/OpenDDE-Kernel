"""CPU math/layout tests without importing the GPU-only projection module."""
import ast
from pathlib import Path

import pytest
import torch


def function():
    path=Path(__file__).parents[2]/'src/opendde_kernel/ops/cp_channel_trimul.py'
    source=path.read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)
        and n.name=='contract_owned_planes')
    namespace={'torch':torch}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace['contract_owned_planes']


@pytest.mark.parametrize('outgoing',[False,True])
@pytest.mark.parametrize('n,channels',[(13,7),(16,8),(17,9)])
def test_canonical_complete_k_actual_n_orientation_and_channel_tail(n,channels,outgoing,monkeypatch):
    original=torch.matmul
    calls=[]
    def measured(a,b,*args,**kwargs):
        calls.append((tuple(a.shape),a.is_contiguous(),b.is_contiguous(),kwargs))
        return original(a,b,*args,**kwargs)
    # Integers make the independent expected GEMM exact on CPU as well.
    operands=torch.arange(2*channels*32*32).reshape(2,channels,32,32).remainder(5).float()-2
    operands[:,:,n:]=0;operands[:,:,:,n:]=0
    expected=original(operands[0,:,:n,:n],operands[1,:,:n,:n].transpose(-1,-2)) if outgoing else original(
        operands[0,:,:n,:n].transpose(-1,-2),operands[1,:,:n,:n])
    monkeypatch.setattr(torch,'matmul',measured)
    result=function()(operands,outgoing,n,canonical=True)
    assert torch.equal(result[:,:n,:n],expected)
    assert not result[:,n:].count_nonzero() and not result[:,:,n:].count_nonzero()
    assert len(calls)==(channels+3)//4
    assert all(shape[-2:]==(n,n) and shape[0]<=4 and a and b and not kwargs
        for shape,a,b,kwargs in calls)


@pytest.mark.parametrize('outgoing',[False,True])
@pytest.mark.parametrize('n,channels',[(13,7),(16,8),(17,9)])
def test_actual_n_view_uses_one_actual_length_GEMM_without_materialization(n,channels,outgoing,monkeypatch):
    original=torch.matmul;calls=[]
    def measured(a,b,*args,**kwargs):
        calls.append((a.shape,b.shape,a.stride(),b.stride(),kwargs))
        return original(a,b,*args,**kwargs)
    # Poison padding: accidentally contracting the padded K must be visible.
    operands=torch.full((2,channels,32,32),float('nan'))
    operands[:,:,:n,:n]=torch.arange(2*channels*n*n).reshape(2,channels,n,n).remainder(5).float()-2
    a,b=operands[0,:,:n,:n],operands[1,:,:n,:n]
    expected=original(a,b.transpose(-1,-2)) if outgoing else original(a.transpose(-1,-2),b)
    monkeypatch.setattr(torch,'matmul',measured)
    result=function()(operands,outgoing,n,actual_n_view=True)
    assert torch.equal(result[:,:n,:n],expected)
    assert not result[:,n:].count_nonzero() and not result[:,:,n:].count_nonzero()
    assert len(calls)==1 and calls[0][0]==calls[0][1]==(channels,n,n)
    assert calls[0][2][-2:] == ((32,1) if outgoing else (1,32))
    assert not calls[0][-1]


def test_contraction_geometries_cannot_be_combined():
    with pytest.raises(ValueError,match='one contraction'):
        function()(torch.ones(2,4,16,16),True,13,canonical=True,actual_n_view=True)
