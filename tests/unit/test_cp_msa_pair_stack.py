"""Fail-closed admission for the fixed consumer's MSA pair block."""
import os
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from opendde_kernel.integrations import cp_msa_pair_stack as member

def test_default_disabled_does_not_inspect_or_patch_model():
    with patch.dict(os.environ,{},clear=True):
        assert member.install(None,None,None,None)==0

def test_invalid_flag_is_rejected():
    with patch.dict(os.environ,{'LIFERNEL_CP_MSA_PAIR_STACK_ROWS':'bad'}),pytest.raises(ValueError):
        member.requested()

def test_unknown_msa_block_is_not_rewritten():
    class PairformerBlock:c_s=0
    class MSABlock:pair_stack=PairformerBlock()
    model=SimpleNamespace(modules=lambda:[MSABlock()])
    with patch.dict(os.environ,{'LIFERNEL_CP_MSA_PAIR_STACK_ROWS':'1'}),pytest.raises(RuntimeError,match='pair-stack interface'):
        member.install(None,model,None,None)

def test_local_msa_scope_does_not_unwrap_owned_cp_block(monkeypatch):
    from opendde_kernel.integrations.cp_msa_local import CPMSALocalControl
    sentinel=lambda: None
    child=SimpleNamespace(forward=sentinel)
    msa=SimpleNamespace(modules=lambda:iter([child]))
    parent=SimpleNamespace(_local_adapter=None,_patched=[(child,lambda:None)])
    model=SimpleNamespace(training=False,msa_module=msa,_lifernel_nocp_pairformer_adapter=parent)
    def forbidden(*args):raise AssertionError('local adapter must not replace CP rows')
    control=CPMSALocalControl(None,factory=forbidden)
    monkeypatch.setenv('LIFERNEL_CP_MSA_PAIR_STACK_ROWS','1')
    monkeypatch.setitem(member.STATS,'calls',0)
    with control.context(model):
        assert child.forward is sentinel
        member.STATS['calls']+=3
    assert child.forward is sentinel and not control.active
    assert control.report()['row_owned_block_calls']==3

def test_row_owned_scope_requires_actual_execution(monkeypatch):
    from opendde_kernel.integrations.cp_msa_local import CPMSALocalControl
    msa=SimpleNamespace(modules=lambda:iter([]))
    parent=SimpleNamespace(_local_adapter=None,_patched=[])
    model=SimpleNamespace(training=False,msa_module=msa,_lifernel_nocp_pairformer_adapter=parent)
    control=CPMSALocalControl(None,factory=lambda *args:None)
    monkeypatch.setenv('LIFERNEL_CP_MSA_PAIR_STACK_ROWS','1')
    with pytest.raises(RuntimeError,match='did not execute'):
        with control.context(model):pass
    assert not control.active and control.scopes==control.restored_scopes
