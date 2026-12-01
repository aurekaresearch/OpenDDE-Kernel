from types import SimpleNamespace
import gc,weakref
import pytest
from opendde_kernel.integrations._capacity import v040_residue_trunk_offload as member

def test_disabled_staging_does_not_read_tensor(monkeypatch):
    monkeypatch.delenv('LIFERNEL_CP_OFFLOAD_RESIDUE_AROUND_REFINER',raising=False)
    assert member.stage(None,'inference',None,None) is None

def test_invalid_staging_flag_rejected(monkeypatch):
    monkeypatch.setenv('LIFERNEL_CP_OFFLOAD_RESIDUE_AROUND_REFINER','bad')
    with pytest.raises(ValueError):member.stage(None,'inference',None,None)

def test_consuming_call_releases_outer_argument():
    class Value:pass
    value=Value();reference=weakref.ref(value)
    values=[{},None,None,value];del value
    def expand(*,input_feature_dict,s_inputs,s,z,chunk_size):
        z=None;gc.collect()
        assert reference() is None
        return chunk_size
    assert member.expand_consuming(SimpleNamespace(expand_to_structural_tokens=expand),values,17)==17
    assert values==[]
