"""CPU contracts of the fused LayerNorm + triangle-bias projection: reference arithmetic, admission rules, the switch."""

from __future__ import annotations

import pytest
import torch

from opendde_kernel.ops import triangle_bias_layernorm as tb


def test_reference_matches_layer_norm_then_bf16_linear_head_major():
    torch.manual_seed(0)
    x = torch.randn(6, 6, 64).to(torch.bfloat16)
    w = torch.randn(64) * 0.1 + 1
    b = torch.randn(64) * 0.1
    wb = (torch.randn(16, 64) * 0.05).to(torch.bfloat16)
    normalized, bias = tb.reference(x, w, b, 1e-5, wb)
    expect_n = torch.nn.functional.layer_norm(x.float(), (64,), w, b, 1e-5).to(torch.bfloat16)
    expect_b = torch.nn.functional.linear(expect_n, wb).movedim(-1, -3)
    assert torch.equal(normalized, expect_n)
    assert bias.shape == (16, 6, 6) and bias.is_contiguous() and torch.equal(bias, expect_b)


def test_cpu_inputs_are_not_admitted_and_fail_closed(monkeypatch):
    x = torch.randn(6, 6, 64).to(torch.bfloat16)
    wb = (torch.randn(16, 64) * 0.05).to(torch.bfloat16)
    assert not tb.admits(x, wb)
    with pytest.raises(NotImplementedError):
        tb.layer_norm_triangle_bias(x, None, None, 1e-5, wb)
    monkeypatch.delenv("LIFERNEL_FUSED_LN_BIAS", raising=False)
    assert not tb.enabled()                                           # opt-in
    monkeypatch.setenv("LIFERNEL_FUSED_LN_BIAS", "1")
    assert tb.enabled()
