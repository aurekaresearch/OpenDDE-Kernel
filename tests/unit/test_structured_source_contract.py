"""Public integration compatibility is based on interfaces."""
import pytest
import opendde_kernel
from opendde_kernel.integrations import consumer_contract


@pytest.mark.parametrize("name", [
    "SemanticFingerprint", "callable_semantic_fingerprint", "require_semantic_fingerprint",
])
def test_source_fingerprint_api_removed(name):
    assert name not in opendde_kernel.__all__
    assert not hasattr(opendde_kernel, name)


def test_contract_error_remains_public():
    assert opendde_kernel.SemanticContractError is consumer_contract.SemanticContractError
    assert issubclass(opendde_kernel.SemanticContractError, RuntimeError)
