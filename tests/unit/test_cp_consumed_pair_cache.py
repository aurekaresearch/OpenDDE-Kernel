"""Ownership admission is separate from the GPU storage/arithmetic tests."""
from types import SimpleNamespace
import pytest
from opendde_kernel.integrations._capacity import v040_pair_cache_rows_candidate as member


def fixture():
    model = SimpleNamespace(training=False, enable_structural_token_expansion=True,
                            pair_output_space='residue')
    z = SimpleNamespace(is_cuda=True, requires_grad=False)
    other = object()
    torch = SimpleNamespace(is_grad_enabled=lambda: False,
                            _C=SimpleNamespace(_overlaps=lambda a,b: a is b))
    return model,z,other,torch


def test_default_off(monkeypatch):
    monkeypatch.delenv('LIFERNEL_CP_CONSUME_STRUCTURAL_PAIR_CACHE', raising=False)
    model,z,other,torch = fixture()
    with member.consume_structural_pair(model,'inference',z,other,torch):
        assert member._CONSUMED_PAIR.get() is None


def test_permission_scoped_and_exception_safe(monkeypatch):
    monkeypatch.setenv('LIFERNEL_CP_CONSUME_STRUCTURAL_PAIR_CACHE','1')
    model,z,other,torch = fixture()
    with pytest.raises(RuntimeError):
        with member.consume_structural_pair(model,'inference',z,other,torch):
            assert member._CONSUMED_PAIR.get() == (model,z)
            raise RuntimeError('consumer failed')
    assert member._CONSUMED_PAIR.get() is None


@pytest.mark.parametrize('case', ['training','grad','no_expansion','structural_public',
                                'alias','cpu','value_grad','wrong_mode'])
def test_unsafe_ownership_denied(monkeypatch,case):
    monkeypatch.setenv('LIFERNEL_CP_CONSUME_STRUCTURAL_PAIR_CACHE','1')
    model,z,other,torch = fixture(); mode='inference'
    if case=='training':model.training=True
    elif case=='grad':torch.is_grad_enabled=lambda: True
    elif case=='no_expansion':model.enable_structural_token_expansion=False
    elif case=='structural_public':model.pair_output_space='structural'
    elif case=='alias':other=z
    elif case=='cpu':z.is_cuda=False
    elif case=='value_grad':z.requires_grad=True
    else:mode='train'
    with member.consume_structural_pair(model,mode,z,other,torch):
        assert member._CONSUMED_PAIR.get() is None


def test_invalid_flag_rejected(monkeypatch):
    monkeypatch.setenv('LIFERNEL_CP_CONSUME_STRUCTURAL_PAIR_CACHE','maybe')
    with pytest.raises(ValueError):member.reuse_enabled()
