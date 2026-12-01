"""Completed peer send storage must die before staging the next peer slab."""
from types import SimpleNamespace
import weakref
import torch
import importlib.util
import pytest

if importlib.util.find_spec('opendde') is None:
    pytest.skip('requires the optional fixed OpenDDE consumer',allow_module_level=True)


def test_actual_peer_loop_releases_tensor_and_work_owners(monkeypatch):
    from opendde_kernel._vendor.opendde_foldcp import pairformer as p
    monkeypatch.setattr(p.dist,'get_world_size',lambda *a:3)
    monkeypatch.setattr(p.dist,'get_rank',lambda *a:0)
    monkeypatch.setattr(p.dist,'get_global_rank',lambda group,rank:rank)
    monkeypatch.setattr(p.dist,'P2POp',lambda op,tensor,*a:SimpleNamespace(op=op,tensor=tensor))
    class Work:
        def __init__(self,op):self.tensor=op.tensor
        def wait(self):assert self.tensor.numel()>0
    monkeypatch.setattr(p.dist,'batch_isend_irecv',lambda ops:[Work(op) for op in ops])
    original=torch.Tensor.contiguous;references=[]
    def contiguous(value,*a,**kw):
        if references:assert references[-1]() is None,'previous completed send remains live'
        result=original(value,*a,**kw)
        references.append(weakref.ref(result));return result
    monkeypatch.setattr(torch.Tensor,'contiguous',contiguous)
    source=torch.arange(2*18*17,dtype=torch.float32).reshape(2,18,17)
    with torch.no_grad():
        result=p._redistribute_contraction_channels_to_rows_low_memory(
            source,channels=6,spec=SimpleNamespace(local_size=6),group=None)
    assert len(references)==2 and all(ref() is None for ref in references)
    assert result is not None
