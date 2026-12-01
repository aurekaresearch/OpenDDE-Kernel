"""CPU-only failure lifecycle tests; no operator or GPU execution."""
from types import MethodType
import traceback

import pytest
import torch

from opendde_kernel import model_api
from opendde_kernel.integrations import AdapterMetadata


class MutatingAdapter:
    metadata = AdapterMetadata("prepare-rollback-test")

    def __init__(self, failure, rollback_failure=None):
        self.failure = failure
        self.rollback_failure = rollback_failure
        self.restored = 0
        self.model = None

    def can_handle(self, model):
        return True

    def prepare(self, model, plan):
        self.model = model
        model.forward = MethodType(lambda self, x: x + 1, model)
        if self.failure is not None:
            raise self.failure
        return model

    def restore(self):
        self.restored += 1
        if self.rollback_failure is not None:
            raise self.rollback_failure
        self.model.__dict__.pop("forward", None)


@pytest.mark.parametrize("failure", [ValueError("late mutation"), KeyboardInterrupt("cancelled")])
def test_late_failure_restores_and_retry_publishes_state_only_on_success(failure):
    model = torch.nn.Linear(2, 2).eval()
    parameters = tuple(model.parameters())
    saved = [p.detach().clone() for p in parameters]
    original = model.forward.__func__
    adapter = MutatingAdapter(failure)
    with pytest.raises(type(failure)) as caught:
        model_api.prepare(model, adapter=adapter, environment={})
    assert caught.value is failure
    assert traceback.extract_tb(caught.value.__traceback__)[-1].name == "prepare"
    assert adapter.restored == 1 and model.forward.__func__ is original
    assert model_api.prepared_state(model) is None
    assert "_lifernel_prepared_state_v1" not in model.__dict__
    assert all(a is b for a, b in zip(parameters, model.parameters()))
    assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(saved, model.parameters()))
    adapter.failure = None
    assert model_api.prepare(model, adapter=adapter, environment={}) is model
    assert model_api.prepared_state(model).adapter is adapter
    with pytest.raises(RuntimeError, match="already prepared"):
        model_api.prepare(model, adapter=adapter, environment={})
    assert adapter.restored == 1
    model_api.unprepare(model)
    assert adapter.restored == 2 and model.forward.__func__ is original
    assert model_api.prepared_state(model) is None
    assert not torch.cuda.is_initialized()


def test_failed_rollback_keeps_original_error_traceback_and_explicit_note():
    error = ValueError("prepare root cause")
    adapter = MutatingAdapter(error, RuntimeError("rollback boom"))
    model = torch.nn.Identity().eval()
    with pytest.raises(ValueError) as caught:
        model_api.prepare(model, adapter=adapter, environment={})
    assert caught.value is error
    assert traceback.extract_tb(error.__traceback__)[-1].name == "prepare"
    assert adapter.restored == 1 and "forward" in model.__dict__
    assert model_api.prepared_state(model) is None
    assert any("rollback failed: RuntimeError: rollback boom" in note for note in error.__notes__)
    assert any("may remain partially prepared" in note for note in error.__notes__)


def test_unavailable_rollback_is_explicit_and_does_not_publish_state():
    error = ValueError("prepare root cause")
    adapter = MutatingAdapter(error)
    adapter.restore = None
    model = torch.nn.Identity().eval()
    with pytest.raises(ValueError) as caught:
        model_api.prepare(model, adapter=adapter, environment={})
    assert caught.value is error and model_api.prepared_state(model) is None
    assert any("rollback unavailable: no callable restore" in note for note in error.__notes__)


def test_actual_adapter_late_metadata_failure_is_restored_and_retryable(monkeypatch):
    from opendde_kernel.integrations.opendde_v1_1_1 import OpenDDEV111Adapter
    from opendde_kernel.policy import ExecutionPolicy

    class PairformerStack(torch.nn.Module):
        def forward(self, s, z, pair_mask, triangle_multiplicative="torch", triangle_attention="torch"):
            return s, z

    PairformerStack.__module__ = "opendde.model.modules.pairformer"
    model = torch.nn.Module()
    model.pairformer_stack = PairformerStack()
    model.eval()
    monkeypatch.setenv("LIFERNEL_COMPONENT_PROFILE", "pairformer")
    monkeypatch.setenv("LIFERNEL_BIOIR_COMPONENTS", "attention")
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER_SM80", "0")
    monkeypatch.delenv("LIFERNEL_RESEARCH_SOURCE_ATTENTION_SCOPE", raising=False)
    adapter = OpenDDEV111Adapter(ExecutionPolicy(backend="bioir", numerical_mode="fast"))
    monkeypatch.setattr(adapter, "_check_version", lambda: None)
    original_directions = adapter._logical_attention_directions

    def fault(*args):
        raise RuntimeError("late metadata fault")

    monkeypatch.setattr(adapter, "_logical_attention_directions", fault)
    with pytest.raises(RuntimeError, match="late metadata fault"):
        model_api.prepare(model, adapter=adapter, environment={})
    assert not adapter._patched and "forward" not in model.pairformer_stack.__dict__
    assert model_api.prepared_state(model) is None
    monkeypatch.setattr(adapter, "_logical_attention_directions", original_directions)
    assert model_api.prepare(model, adapter=adapter, environment={}) is model
    model_api.unprepare(model)
    assert not adapter._patched and "forward" not in model.pairformer_stack.__dict__
