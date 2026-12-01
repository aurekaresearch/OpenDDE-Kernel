"""CPU contracts of the fused fp8 Triangle Attention member: opt-in switch, weight quantisation, the scale registry."""

from __future__ import annotations

import pytest
import torch

from opendde_kernel.ops import fp8_attention as fa


def test_opt_in_switch(monkeypatch):
    monkeypatch.delenv("LIFERNEL_FP8", raising=False)
    assert not fa.requested()
    monkeypatch.setenv("LIFERNEL_FP8", "triangle_attention")
    assert fa.requested()
    monkeypatch.setenv("LIFERNEL_FP8_ATTENTION_FUSED", "0")
    assert not fa.requested()                                         # falls back to ops.fp8_projection's hooks
    monkeypatch.setenv("LIFERNEL_FP8", "pair_transition")
    monkeypatch.delenv("LIFERNEL_FP8_ATTENTION_FUSED", raising=False)
    assert not fa.requested()


def test_quantized_weight_is_per_output_channel_and_cached():
    torch.manual_seed(0)
    w = torch.randn(16, 64) * 0.1
    w[3, 5] = 4.0
    w_q, s = fa.quantized_weight(w)
    assert w_q.dtype is torch.float8_e4m3fn and s.shape == (16,) and s[3].item() == pytest.approx(4.0 / 448.0)
    back = w_q.float() * s[:, None]
    assert (back - w).abs().max() <= (w.abs().amax(dim=1) / 448.0 * 0.5)[:, None].max() * 8   # e4m3: 3 mantissa bits
    assert fa.quantized_weight(w)[0] is w_q


def test_scale_registry_resolves_row_views():
    reg = fa._Scales()
    q = torch.empty(10, 8, dtype=torch.float8_e4m3fn)
    scales = torch.arange(10, dtype=torch.float32)
    reg.register(q, scales, 10, 8)
    assert torch.equal(reg.lookup(q, 8), scales)
    assert torch.equal(reg.lookup(q[3:7], 8), scales[3:7])
    with pytest.raises(RuntimeError):
        reg.lookup(torch.empty(4, 8, dtype=torch.float8_e4m3fn), 8)


def test_cpu_inputs_fail_closed():
    assert not fa.supported(torch.device("cpu"))
    with pytest.raises(NotImplementedError):
        fa.layer_norm_fp8_bias(torch.randn(4, 4, 64), None, None, 1e-5, torch.randn(16, 64))          # fp32 / CPU rows are refused
