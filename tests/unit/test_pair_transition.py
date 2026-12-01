"""CPU contracts of the fused pair transition member: the PyTorch fallback path reproduces the stock arithmetic, weight caching, family."""

from __future__ import annotations

import pytest
import torch

from opendde_kernel import arch
from opendde_kernel.ops import pair_transition as pt


class _Transition(torch.nn.Module):
    def __init__(self, c=32, n=4):
        super().__init__()
        self.c_in = c
        self.layernorm1 = torch.nn.LayerNorm(c)
        self.linear_no_bias_a = torch.nn.Linear(c, n * c, bias=False)
        self.linear_no_bias_b = torch.nn.Linear(c, n * c, bias=False)
        self.linear_no_bias = torch.nn.Linear(n * c, c, bias=False)


def test_fallback_matches_stock_arithmetic():
    torch.manual_seed(0)
    m = _Transition()
    with torch.no_grad():
        m.layernorm1.weight.normal_(1, 0.1)
        m.layernorm1.bias.normal_(0, 0.1)
    x = torch.randn(7, 9, 32).to(torch.bfloat16)
    w_ab = pt.module_interleaved_weight(m, torch.bfloat16)
    assert w_ab.shape == (2 * 128, 32) and torch.equal(w_ab[0::2], m.linear_no_bias_a.weight.to(torch.bfloat16))
    assert torch.equal(w_ab[1::2], m.linear_no_bias_b.weight.to(torch.bfloat16))
    with torch.no_grad():
        got = pt.pair_transition_forward(x, lambda t: m.layernorm1(t.float()).to(torch.bfloat16), w_ab, m.linear_no_bias.weight, chunk_rows=16)
        ref = pt.reference_pair_transition(x, lambda t: m.layernorm1(t.float()).to(torch.bfloat16), m.linear_no_bias_a.weight,
                                           m.linear_no_bias_b.weight, m.linear_no_bias.weight)
    assert got.shape == x.shape and got.dtype == torch.bfloat16
    assert (got.float() - ref.float()).abs().max() <= 0.02 * ref.float().abs().max()
    assert pt.STATS["fallbacks"] > 0


def test_interleaved_weight_is_cached_until_the_weights_change():
    m = _Transition()
    first = pt.module_interleaved_weight(m, torch.bfloat16)
    assert pt.module_interleaved_weight(m, torch.bfloat16) is first
    with torch.no_grad():
        m.linear_no_bias_a.weight.add_(1.0)
    assert pt.module_interleaved_weight(m, torch.bfloat16) is not first


def test_family_registered_and_switch(monkeypatch):
    fam = arch.family("pair_transition")
    assert fam.member_names() == ["triton-fp8", "triton-fused", "cublas-packed"]   # priority order; triton-fp8 is opt-in
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fam.available() is False
    monkeypatch.setenv("LIFERNEL_PAIR_TRANSITION_FUSED", "0")
    assert pt.enabled() is False
    assert pt.TABLE.env == "LIFERNEL_PAIR_TRANSITION_TILES"
    assert all(pt._smem_estimate(c) < 227 * 1024 for c in pt.TILES.values())


def test_forward_writes_into_a_caller_buffer():
    torch.manual_seed(0)
    m = _Transition()
    x = torch.randn(5, 6, 32).to(torch.bfloat16)
    w_ab = pt.module_interleaved_weight(m, torch.bfloat16)
    ln = lambda t: m.layernorm1(t.float()).to(torch.bfloat16)
    with torch.no_grad():
        ref = pt.pair_transition_forward(x, ln, w_ab, m.linear_no_bias.weight, chunk_rows=0)
        out = torch.empty_like(x)
        got = pt.pair_transition_forward(x, ln, w_ab, m.linear_no_bias.weight, chunk_rows=0, out=out)
    assert got.data_ptr() == out.data_ptr() and torch.equal(out, ref)
    with torch.no_grad(), pytest.raises(ValueError):
        pt.pair_transition_forward(x, ln, w_ab, m.linear_no_bias.weight, chunk_rows=0, out=torch.empty(5, 6, 16, dtype=torch.bfloat16))
