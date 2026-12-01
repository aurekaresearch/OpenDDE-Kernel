import pytest
from opendde_kernel.integrations._capacity import v040_host_product_output as member

def test_host_output_is_explicit_opt_in(monkeypatch):
    monkeypatch.delenv('LIFERNEL_CP_STREAM_HOST_PRODUCT_OUTPUT',raising=False)
    assert not member.requested()
    monkeypatch.setenv('LIFERNEL_CP_STREAM_HOST_PRODUCT_OUTPUT','1')
    assert member.requested()

def test_invalid_host_output_flag_rejected(monkeypatch):
    monkeypatch.setenv('LIFERNEL_CP_STREAM_HOST_PRODUCT_OUTPUT','auto')
    with pytest.raises(ValueError):member.requested()
