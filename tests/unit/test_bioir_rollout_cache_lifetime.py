import gc
import weakref

import pytest
import torch

from opendde_kernel.integrations.bioir_rollout_cache_lifetime import (
    CACHE, FLAG, install_rollout_cache_lifetime, uninstall_rollout_cache_lifetime,
)


class Owner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cache = {"key": None, "value": None, "metadata": object()}
        object.__setattr__(self, CACHE, self.cache)
        self.metadata = {"preserve": object()}
        self.graphs = {"preserve": object()}
        self.stats = {"builds": 0, "hits": 0}

    def step(self, x):
        if self.cache["value"] is None:
            self.cache.update(key=id(x), value=x * 2, inputs=(x,))
            self.stats["builds"] += 1
        else:
            self.stats["hits"] += 1
        return self.cache["value"]


class Model(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.owner = Owner()
        self.fail = fail

    def forward(self, x):
        for _ in range(200):
            value = self.owner.step(x)
        self.last_version = value._version
        if self.fail:
            raise RuntimeError("original forward failure")
        return value


@pytest.fixture(autouse=True)
def enable(monkeypatch):
    monkeypatch.setenv(FLAG, "1")


def test_default_off_does_not_install(monkeypatch):
    monkeypatch.delenv(FLAG)
    model = Model().eval()
    assert not install_rollout_cache_lifetime(model, model.owner)
    assert not model._forward_hooks


def test_one_rollout_per_forward_preserves_outputs_metadata_and_hit_counts():
    model = Model().eval()
    install_rollout_cache_lifetime(model, model.owner)
    cache = model.owner.cache
    metadata, graphs, extra = model.owner.metadata, model.owner.graphs, cache["metadata"]
    with torch.no_grad():
        for x in (torch.randn(3, 4), torch.randn(3, 4), torch.randn(7, 4)):
            out = model(x)
            assert torch.equal(out, x * 2)
            assert out._version == model.last_version
            assert cache["key"] is None and cache["value"] is None and "inputs" not in cache
    assert model.owner.stats == {"builds": 3, "hits": 597}
    state = getattr(model, "_lifernel_bioir_rollout_cache_lifetime_v1")
    assert (state.inference_forwards, state.released_rollouts) == (3, 3)
    assert model.owner.metadata is metadata and model.owner.graphs is graphs
    assert cache["metadata"] is extra


def test_exception_releases_owner_without_masking_original_error():
    model = Model(fail=True).eval()
    install_rollout_cache_lifetime(model, model.owner)
    with torch.no_grad(), pytest.raises(RuntimeError, match="^original forward failure$"):
        model(torch.ones(2))
    assert model.owner.cache["value"] is None


@pytest.mark.parametrize("training,grad", [(True, False), (False, True)])
def test_training_or_grad_mode_is_untouched(training, grad):
    model = Model().train(training)
    install_rollout_cache_lifetime(model, model.owner)
    x = torch.ones(3, requires_grad=grad)
    with torch.set_grad_enabled(grad):
        out = model(x)
        if grad:
            out.sum().backward()
            assert torch.equal(x.grad, torch.full_like(x, 2))
    assert model.owner.cache["value"] is out


def test_install_is_idempotent_and_uninstall_only_removes_its_owner():
    model = Model().eval()
    second = Owner()
    for _ in range(2):
        install_rollout_cache_lifetime(model, model.owner)
    install_rollout_cache_lifetime(model, second)
    assert len(model._forward_hooks) == 1
    uninstall_rollout_cache_lifetime(model.owner)
    with torch.no_grad():
        second.step(torch.ones(3))
        model(torch.ones(3))
    assert second.cache["value"] is None
    assert model.owner.cache["value"] is not None
    uninstall_rollout_cache_lifetime(second)
    assert not model._forward_hooks
    uninstall_rollout_cache_lifetime(second)


def test_models_are_isolated():
    first, second = Model().eval(), Model().eval()
    install_rollout_cache_lifetime(first, first.owner)
    install_rollout_cache_lifetime(second, second.owner)
    sentinel = torch.ones(8)
    second.owner.cache["value"] = sentinel
    with torch.no_grad():
        first(torch.ones(2))
    assert second.owner.cache["value"] is sentinel


def test_weak_owner_and_root_lifetimes_do_not_leak():
    model = torch.nn.Identity().eval()
    owner = Owner()
    install_rollout_cache_lifetime(model, owner)
    ref = weakref.ref(owner)
    del owner
    gc.collect()
    assert ref() is None and not model._forward_hooks
    owner = Owner()
    install_rollout_cache_lifetime(model, owner)
    model_ref = weakref.ref(model)
    del model
    gc.collect()
    assert model_ref() is None
    uninstall_rollout_cache_lifetime(owner)


def test_owner_cannot_be_stolen_from_another_live_model():
    first, second = Model(), Model()
    install_rollout_cache_lifetime(first, first.owner)
    with pytest.raises(ValueError, match="another live root"):
        install_rollout_cache_lifetime(second, first.owner)


def test_invalid_flag_and_absent_root(monkeypatch):
    owner = Owner()
    assert not install_rollout_cache_lifetime(None, owner)
    monkeypatch.setenv(FLAG, "maybe")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        install_rollout_cache_lifetime(torch.nn.Identity(), owner)
