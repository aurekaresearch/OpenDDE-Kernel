from types import SimpleNamespace
import importlib.util
from pathlib import Path
import pytest

path=Path(__file__).resolve().parents[2]/'src/opendde_kernel/distributed/streamed_ring_update.py'
spec=importlib.util.spec_from_file_location('ring_projection_policy_test',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
projection_rows=module.projection_rows

def tensor(n,local,c,bytes=2):
    return SimpleNamespace(shape=(n,local,c),element_size=lambda:bytes,numel=lambda:n*local*c)

def test_legacy_and_small_shapes_unchanged(monkeypatch):
    monkeypatch.delenv('LIFERNEL_CP_RING_PROJECTION_ROWS',raising=False)
    monkeypatch.delenv('LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY',raising=False)
    assert projection_rows(tensor(7998,2000,512))==0
    monkeypatch.setenv('LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY','1')
    assert projection_rows(tensor(257,65,512))==0

@pytest.mark.parametrize('n,local,c,bytes',[(7998,2000,512,2),(7998,1000,512,2),(30000,3750,512,4)])
def test_owned_projection_chunk_is_bounded(monkeypatch,n,local,c,bytes):
    monkeypatch.delenv('LIFERNEL_CP_RING_PROJECTION_ROWS',raising=False)
    monkeypatch.setenv('LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY','1')
    rows=projection_rows(tensor(n,local,c,bytes))
    assert 0<rows<=256 and rows*local*c*bytes<=512*1024**2

def test_explicit_control_and_invalid(monkeypatch):
    x=tensor(7998,2000,512)
    for value in ('0','64'):
        monkeypatch.setenv('LIFERNEL_CP_RING_PROJECTION_ROWS',value)
        assert projection_rows(x)==int(value)
    monkeypatch.setenv('LIFERNEL_CP_RING_PROJECTION_ROWS','-1')
    with pytest.raises(ValueError):projection_rows(x)

def test_ragged_ring_peers_use_the_same_padded_geometry(monkeypatch):
    monkeypatch.delenv('LIFERNEL_CP_RING_PROJECTION_ROWS',raising=False)
    monkeypatch.setenv('LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY','1')
    shape=(30000,3750,512)
    assert projection_rows(tensor(30000,3748,512),shape=shape)==projection_rows(tensor(*shape),shape=shape)

def test_exchange_budget_matches_ragged_rows_and_columns(monkeypatch):
    monkeypatch.setenv('LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY','1')
    execution=SimpleNamespace(shard_spec=SimpleNamespace(global_size=7998,padded_local_size=1000))
    for shape in ((998,7998,512),(7998,998,512),(1000,7998,512)):
        value=SimpleNamespace(shape=shape,element_size=lambda:2)
        assert module.owned_exchange_budget(value,execution)==256*1024**2
