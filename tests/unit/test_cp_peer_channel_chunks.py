"""Transport staging bounds, ragged channels and no retained send ownership."""
from types import SimpleNamespace
import os
import weakref
import torch
import importlib.util
import pytest

if importlib.util.find_spec('opendde') is None:
    pytest.skip('requires the optional fixed OpenDDE consumer',allow_module_level=True)

def test_channel_tiles_preserve_transport_identity_and_bound(monkeypatch):
    from opendde_kernel._vendor.opendde_foldcp import pairformer as p
    monkeypatch.setattr(p.dist,'get_world_size',lambda *a:3)
    monkeypatch.setattr(p.dist,'get_rank',lambda *a:0)
    monkeypatch.setattr(p.dist,'get_global_rank',lambda group,rank:rank)
    monkeypatch.setenv('FOLDCP_ROW_REDISTRIBUTION_CHUNK_BYTES',str(2*6*17*4))
    refs=[];sent=[]
    monkeypatch.setattr(p.dist,'P2POp',lambda op,tensor,peer,*args:SimpleNamespace(op=op,tensor=tensor,peer=peer))
    class Work:
        def __init__(self,op):self.tensor=op.tensor
        def wait(self): pass
    def exchange(ops):
        send,recv=ops
        assert all(ref() is None for ref in refs),'completed send still retained'
        assert send.tensor.is_contiguous() and recv.tensor.is_contiguous()
        assert send.tensor.numel()*send.tensor.element_size()<=2*6*17*4
        sent.append((send.peer,send.tensor.clone()))
        refs.append(weakref.ref(send.tensor))
        recv.tensor.copy_(send.tensor)
        return [Work(op) for op in ops]
    monkeypatch.setattr(p.dist,'batch_isend_irecv',exchange)
    value=torch.arange(5*18*17,dtype=torch.float32).reshape(5,18,17)
    with torch.no_grad():
        p._redistribute_contraction_channels_to_rows_low_memory(value,channels=15,
            spec=SimpleNamespace(local_size=6),group=None)
    assert len(sent)==6 and all(ref() is None for ref in refs)
    for peer in (1,2):
        reconstructed=torch.cat([v for dst,v in sent if dst==peer],dim=0)
        assert torch.equal(reconstructed,value[:,peer*6:(peer+1)*6])
