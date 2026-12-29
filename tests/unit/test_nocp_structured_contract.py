"""Validate the method surface, independently of implementation text."""
import sys
from types import SimpleNamespace

import pytest
import torch

from opendde_kernel import SemanticContractError
from opendde_kernel.integrations.opendde_stage2_pairformer import (
    OpenDDEStage2PairformerAdapter,
    _forward_contract,
)


def standard(self, s, z, pair_mask, triangle_multiplicative, triangle_attention,
             chunk_size=None, extra_attn_bias=None):
    return s, z


def test_forward_uses_signature_without_access_to_source():
    scope = {}
    exec("def alternate(self, s, z, pair_mask, triangle_multiplicative, "
         "triangle_attention, chunk_size=None, extra_attn_bias=None): return (s, z)", scope)
    assert _forward_contract(scope["alternate"]) == _forward_contract(standard)


def test_legacy_inplace_safe_parameter_is_supported():
    def legacy(self, s, z, pair_mask, triangle_multiplicative, triangle_attention,
               inplace_safe, chunk_size, extra_attn_bias):
        return s, z

    assert "inplace_safe" in _forward_contract(legacy)


def test_missing_mask_argument_is_rejected():
    def incompatible(self, s, z):
        return s, z

    with pytest.raises(SemanticContractError, match="signature"):
        _forward_contract(incompatible)


def test_stack_preserves_positional_chunk_and_bias(monkeypatch):
    class Stack:
        def forward(self, s, z, pair_mask, triangle_multiplicative="torch",
                    triangle_attention="torch", chunk_size=None, extra_attn_bias=None):
            return chunk_size, extra_attn_bias

    # A batched input takes the fallback before any checkpoint or GPU work.
    monkeypatch.setitem(sys.modules, "opendde.model.utils", SimpleNamespace(checkpoint_blocks=None))
    stack = Stack()
    adapter = OpenDDEStage2PairformerAdapter()
    args = (None, torch.zeros(1, 2, 2, 3), None, "torch", "torch")
    bias = object()
    adapter._patch_stack(stack, None)
    try:
        assert stack.forward(*args, 64, bias) == (64, bias)
        assert stack.forward(*args, chunk_size=64, extra_attn_bias=bias) == (64, bias)
    finally:
        adapter.restore()
    assert "forward" not in vars(stack)
