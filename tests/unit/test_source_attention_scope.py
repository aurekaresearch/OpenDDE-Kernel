from concurrent.futures import ThreadPoolExecutor

import pytest

from opendde_kernel.ops.source_attention_scope import (
    active_site, msa_attention_site, research_scope, selected_site, source_attention_scope,
)

MSA = "msa_module.blocks.0.pair_stack.tri_att_start"


def test_scope_default_and_validation():
    assert research_scope({}) == ""
    assert research_scope({"LIFERNEL_RESEARCH_SOURCE_ATTENTION_SCOPE": "msa"}) == "msa"
    for invalid in ("all", "main", "template", "typo"):
        with pytest.raises(ValueError):
            research_scope({"LIFERNEL_RESEARCH_SOURCE_ATTENTION_SCOPE": invalid})
    with pytest.raises(ValueError):
        research_scope({"LIFERNEL_RESEARCH_SOURCE_ATTENTION_SCOPE": "msa", "LIFERNEL_SOURCE_ATTENTION": "1"})
    with pytest.raises(ValueError):
        research_scope({"LIFERNEL_RESEARCH_SOURCE_ATTENTION_SCOPE": "msa", "LIFERNEL_SOURCE_WARP_SOFTMAX": "1"})


@pytest.mark.parametrize("site", [
    "pairformer_stack.blocks.0.tri_att_start",
    "template_embedder.pairformer_stack.blocks.0.tri_att_start",
    "confidence_head.msa_module.blocks.0.pair_stack.tri_att_start",
    "msa_module.blocks.0.pair_stack.tri_mul_out",
    "msa_module.blocks.bad.pair_stack.tri_att_start",
])
def test_other_sites_never_selected(site):
    assert not msa_attention_site(site)
    assert not selected_site(site, "msa")
    with pytest.raises(ValueError):
        with source_attention_scope(site):
            pass


def test_nested_and_exception_reset():
    assert active_site() is None
    assert selected_site(MSA, "msa") and not selected_site(MSA, "")
    with source_attention_scope(MSA):
        assert active_site() == MSA
        with pytest.raises(RuntimeError):
            with source_attention_scope("msa_module.blocks.3.pair_stack.tri_att_end"):
                raise RuntimeError("test")
        assert active_site() == MSA
    assert active_site() is None


def test_thread_context_isolation():
    with source_attention_scope(MSA):
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(active_site).result() is None
        assert active_site() == MSA
    assert active_site() is None


def test_adapter_msa_context_excludes_main_and_template_and_restores(monkeypatch):
    import torch
    from torch import nn
    from opendde_kernel.integrations import opendde_v1_1_1 as integration
    from opendde_kernel.parallel import ParallelMode, ResourcePlan
    from opendde_kernel.policy import ExecutionPolicy

    class TriangleAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_norm = nn.LayerNorm(4)
            self.linear = nn.Linear(4, 2, bias=False)
            self.mha = nn.Module()
            for key in ("linear_q", "linear_k", "linear_v", "linear_o", "linear_g"):
                setattr(self.mha, key, nn.Linear(4, 4, bias=False))
            self.starting = True
            self.inf = 1e9

        def forward(self, x, **kwargs):
            return x

    TriangleAttention.__module__ = "opendde.model.triangular.triangular"

    def pair():
        result = nn.Module()
        result.tri_att_start = TriangleAttention()
        result.tri_att_end = TriangleAttention()
        return result

    model = nn.Module()
    model.msa_module = nn.Module()
    model.msa_module.blocks = nn.ModuleList()
    for _ in range(4):
        block = nn.Module()
        block.pair_stack = pair()
        model.msa_module.blocks.append(block)
    model.pairformer_stack = nn.Module()
    model.pairformer_stack.blocks = nn.ModuleList([pair()])
    model.template_embedder = nn.Module()
    model.template_embedder.pairformer_stack = nn.Module()
    model.template_embedder.pairformer_stack.blocks = nn.ModuleList([pair()])
    model.eval()
    settings = {
        "LIFERNEL_RESEARCH_SOURCE_ATTENTION_SCOPE": "msa",
        "LIFERNEL_SOURCE_ATTENTION": "0", "LIFERNEL_SOURCE_TEMPLATE_ATTENTION": "0",
        "LIFERNEL_SOURCE_WARP_SOFTMAX": "0", "LIFERNEL_FLASHPAIRFORMER_SM80": "0",
        "LIFERNEL_COMPONENT_PROFILE": "pairformer",
        "LIFERNEL_PAIRFORMER_AUXILIARY_SCOPE": "msa",
        "LIFERNEL_BIOIR_COMPONENTS": "attention", "LIFERNEL_BIOIR_MODULE_SCOPE": "trunk",
        "LIFERNEL_BIOIR_ATTENTION_DIRECTIONS": "both",
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    seen = []

    def observe(x, *_args, **_kwargs):
        seen.append(active_site())
        return x

    monkeypatch.setattr(integration, "triangle_attention_update", observe)
    adapter = integration.OpenDDEV111Adapter(ExecutionPolicy(backend="bioir", numerical_mode="fast"))
    monkeypatch.setattr(adapter, "_check_version", lambda: None)
    plan = ResourcePlan(mode=ParallelMode.SINGLE, worker_count=1, devices=None, dp_size=1, cp_size=1)
    adapter.prepare(model, plan)
    x = torch.zeros(2, 2, 4)
    with torch.no_grad():
        for block in model.msa_module.blocks:
            block.pair_stack.tri_att_start(x)
            block.pair_stack.tri_att_end(x)
        model.pairformer_stack.blocks[0].tri_att_start(x)
        model.template_embedder.pairformer_stack.blocks[0].tri_att_start(x)
    assert seen[:8] == [f"msa_module.blocks.{i}.pair_stack.tri_att_{direction}"
                        for i in range(4) for direction in ("start", "end")]
    assert all(site is None for site in seen[8:])
    assert active_site() is None
    adapter.restore()
    previous = len(seen)
    model.msa_module.blocks[0].pair_stack.tri_att_start(x)
    assert len(seen) == previous
