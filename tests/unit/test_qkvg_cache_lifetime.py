from __future__ import annotations

import gc
from types import SimpleNamespace

import torch

from opendde_kernel.api import _RESEARCH_QKVG_CACHE, _research_packed_qkvg_weight


def _weights(*, requires_grad: bool):
    values = [
        torch.randn(8, 8, requires_grad=requires_grad) for _ in range(4)
    ]
    return SimpleNamespace(
        q_weight=values[0],
        k_weight=values[1],
        v_weight=values[2],
        gate_weight=values[3],
    )


def test_training_packed_qkvg_is_owned_by_each_forward_graph():
    _RESEARCH_QKVG_CACHE.clear()
    weights = _weights(requires_grad=True)

    first = _research_packed_qkvg_weight(weights)
    first.square().sum().backward()
    second = _research_packed_qkvg_weight(weights)
    second.square().sum().backward()

    assert first is not second
    assert len(_RESEARCH_QKVG_CACHE) == 0
    assert all(
        value.grad is not None
        for value in (
            weights.q_weight,
            weights.k_weight,
            weights.v_weight,
            weights.gate_weight,
        )
    )


def test_inference_packed_qkvg_cache_dies_with_model():
    _RESEARCH_QKVG_CACHE.clear()
    weights = _weights(requires_grad=False)
    with torch.no_grad():
        first = _research_packed_qkvg_weight(weights)
        second = _research_packed_qkvg_weight(weights)

    assert first is second
    assert len(_RESEARCH_QKVG_CACHE) == 1
    del weights, first, second
    gc.collect()
    assert len(_RESEARCH_QKVG_CACHE) == 0
