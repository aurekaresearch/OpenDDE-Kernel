"""Explicit-admission GPU graph negative control; never runs by default.

Owner command after CPU gate and GPU admission:
OPEN_DDE_KERNEL_TEST_CACHE_GPU=1 PYTHONPATH=src python -m pytest -q -s \
    tests/unit/test_diffusion_cache_graph_gpu.py
Uses only tiny Torch GEMMs, not model weights, input fixtures or E2E claims.
"""
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from opendde_kernel.integrations import opendde_diffusion_fusion as fusion
from opendde_kernel.ops import diffusion_block_elementwise as ew


@pytest.mark.skipif(os.environ.get("OPEN_DDE_KERNEL_TEST_CACHE_GPU") != "1",
                    reason="requires explicit owner GPU admission")
def test_real_cuda_graph_old_token_key_stales_and_parameter_epoch_repairs(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    c = 8

    def linear(out=c, bias=False):
        return torch.nn.Linear(c, out, bias=bias, device=device)

    def ada():
        return SimpleNamespace(linear_s=linear(bias=True), linear_nobias_s=linear(),
                               layernorm_a=torch.nn.LayerNorm(c, elementwise_affine=False, device=device),
                               layernorm_s=torch.nn.LayerNorm(c, bias=False, device=device))

    attention = SimpleNamespace(num_heads=2, c_hidden=4, linear_q=linear(bias=True),
                                linear_k=linear(), linear_v=linear(), linear_g=linear(), linear_o=linear())
    apb = SimpleNamespace(attention=attention, cross_attention_mode=False, layernorm_a=ada(),
                           linear_a_last=linear(bias=True), linear_nobias_z=linear(out=2),
                           layernorm_z=torch.nn.LayerNorm(c, bias=False, device=device))
    ctb = SimpleNamespace(adaln=ada(), linear_s=linear(bias=True), linear_nobias_a1=linear(out=16),
                          linear_nobias_a2=linear(out=16), linear_nobias_b=torch.nn.Linear(16, c, bias=False, device=device))
    block = SimpleNamespace(attention_pair_bias=apb, conditioned_transition_block=ctb, residual_path=torch.nn.Identity())
    status = fusion.DiffusionFusionStatus()
    graphs = {}
    monkeypatch.setenv("LIFERNEL_DIFFUSION_CUDA_GRAPH", "1")
    monkeypatch.setattr(ew, "enabled", lambda: True)  # graph gate only; all executed arithmetic is Torch
    x, s = torch.ones(32, c, device=device), torch.zeros(32, c, device=device)

    def forward(a, condition):
        weights = fusion._token_block_weights(block, torch.float32)
        return F.linear(a, weights.w_qkvg[:c], weights.b_qkvg[:c]) + condition

    with torch.no_grad():
        signature = (fusion._block_graph_signature(block, fusable=True),)
        fusion._graph_weights_epoch(graphs, signature)
        bias_key = fusion._weights_signature(SimpleNamespace(blocks=[block]))
        legacy_key = ("token", bias_key) + fusion._graph_key(x, s)
        for _ in range(3):
            original = fusion._run_graphed(graphs, status, legacy_key, forward, (x, s))
        assert status.graphs_captured == 1
        old_packed = block._lifernel_fused_weights
        attention.linear_q.weight.add_(0.25)
        # Frozen baseline key omitted these projection parameters.
        assert fusion._weights_signature(SimpleNamespace(blocks=[block])) == bias_key
        stale = fusion._run_graphed(graphs, status, legacy_key, forward, (x, s))
        expected = attention.linear_q(x)
        assert torch.equal(stale, original) and not torch.allclose(stale, expected)
        changed = (fusion._block_graph_signature(block, fusable=True),)
        fusion._graph_weights_epoch(graphs, changed)
        assert legacy_key not in graphs
        new_key = ("token", bias_key, changed) + fusion._graph_key(x, s)
        for _ in range(3):
            corrected = fusion._run_graphed(graphs, status, new_key, forward, (x, s))
        assert block._lifernel_fused_weights is not old_packed
        torch.testing.assert_close(corrected, expected, rtol=1e-5, atol=1e-5)
        assert status.graphs_captured == 2
        print("DIFFUSION_CACHE_GPU_PROOF=" + json.dumps({
            "finite": bool(torch.isfinite(corrected).all()), "baseline_stale": True,
            "graph_rebuilt": True, "merged_weights_rebuilt": True,
            "graphs_captured": status.graphs_captured, "model_precision_claim": False,
        }, sort_keys=True))
