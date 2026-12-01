"""CPU regressions for mask cache identity and inference-mode tensors."""
import pytest
import torch

from opendde_kernel.ops import flashpairformer_attention as fpa


@pytest.fixture(autouse=True)
def clear_cache():
    fpa._DENSE_MASK_CACHE.clear()
    yield
    fpa._DENSE_MASK_CACHE.clear()


def count_reductions(monkeypatch):
    calls = []
    original = torch.all

    def counted(mask):
        calls.append(mask)
        return original(mask)

    monkeypatch.setattr(torch, "all", counted)
    return calls


def test_versioned_mask_keeps_cache_and_invalidates_on_mutation(monkeypatch):
    calls = count_reductions(monkeypatch)
    mask = torch.ones(3, 3, dtype=torch.bool)
    assert fpa._mask_is_dense(mask)
    assert fpa._mask_is_dense(mask)
    assert len(calls) == 1
    mask[0, 1] = False
    assert not fpa._mask_is_dense(mask)
    assert len(calls) == 2


def test_unversioned_inference_mask_is_rechecked_after_mutation(monkeypatch):
    calls = count_reductions(monkeypatch)
    with torch.inference_mode():
        mask = torch.ones(3, 3, dtype=torch.bool)
        with pytest.raises(RuntimeError, match="version counter"):
            _ = mask._version
        assert fpa._mask_is_dense(mask)
        assert fpa._mask_is_dense(mask)
        mask[1, 2] = False
        assert not fpa._mask_is_dense(mask)
        mask.fill_(True)
        assert fpa._mask_is_dense(mask)
    assert len(calls) == 4
    assert not fpa._DENSE_MASK_CACHE


def test_inference_mask_created_inside_mode_is_safe_after_exit():
    with torch.inference_mode():
        mask = torch.zeros(3, 3, dtype=torch.bool)
    assert not fpa._mask_is_dense(mask)
    assert not fpa._DENSE_MASK_CACHE


def test_distinct_masks_do_not_share_a_decision():
    dense = torch.ones(3, 3, dtype=torch.bool)
    sparse = torch.ones_like(dense)
    sparse[0, 0] = False
    assert fpa._mask_is_dense(dense)
    assert not fpa._mask_is_dense(sparse)
