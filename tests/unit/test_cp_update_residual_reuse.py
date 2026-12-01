from types import SimpleNamespace
from contextvars import ContextVar
from opendde_kernel.integrations._capacity import v040_update_residual_reuse as member

def test_default_disabled_does_not_touch_inputs(monkeypatch):
    monkeypatch.delenv('LIFERNEL_CP_STREAM_HOST_PRODUCT_OUTPUT',raising=False)
    assert member.reuse(None,None,None,False) is None
    monkeypatch.delenv('LIFERNEL_CP_REUSE_TRANSITION_UPDATE',raising=False)
    assert member.reuse_transition(None,None,False) is None

def test_active_update_cache_is_not_consumed(monkeypatch):
    monkeypatch.setenv('LIFERNEL_CP_STREAM_HOST_PRODUCT_OUTPUT','1')
    pair=SimpleNamespace(_PAIR_UPDATE_RECOMPUTE_CACHE=ContextVar('cache',default=object()))
    # The active cache rejects before examining tensor/device metadata.
    import sys
    from unittest.mock import patch
    torch=SimpleNamespace(is_grad_enabled=lambda:False)
    with patch.dict(sys.modules,{'torch':torch}):
        assert member.reuse(pair,None,None,False) is None
