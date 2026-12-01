from contextlib import nullcontext

import pytest

from opendde_kernel.integrations import opendde_bioir_pairformer
from opendde_kernel.integrations.opendde_bioir_modules import bioir_module_report
from opendde_kernel.integrations.opendde_v1_1_1 import (
    OpenDDEV111Adapter,
    _call_versioned_opendde_method,
    _pairformer_profile_operator_route,
    bioir_main_block_selected,
    bioir_module_site_selected,
    pairformer_capacity_attention_site_selected,
    pairformer_profile_site_selected,
    selected_bioir_main_blocks,
    selected_bioir_module_scope,
    selected_exact_main_blocks,
)
from opendde_kernel.parallel import ParallelMode, ResourcePlan
from opendde_kernel.policy import ExecutionPolicy

TriangleAttention = type("TriangleAttention", (), {})
TriangleAttention.__module__ = "opendde.model.triangular.triangular"


def test_versioned_source_fallback_ignores_removed_lifecycle_keyword():
    def current(z, *, triangle_multiplicative="torch"):
        return z, triangle_multiplicative

    assert _call_versioned_opendde_method(
        current,
        "pair",
        triangle_multiplicative="cuequivariance",
        inplace_safe=True,
    ) == ("pair", "cuequivariance")


def test_versioned_source_fallback_preserves_extensible_contract():
    def extensible(z, **kwargs):
        return z, kwargs

    assert _call_versioned_opendde_method(
        extensible,
        "pair",
        inplace_safe=True,
    ) == ("pair", {"inplace_safe": True})


def test_pairformer_attributes_define_logical_attention_direction():
    start = TriangleAttention()
    end = TriangleAttention()
    # OpenDDE v1.1.1 keeps both children in the starting-local contract and
    # transposes around the ending child in PairformerBlock.forward_source.
    start.starting = True
    end.starting = True
    parent = type("Pairformer", (), {})()
    parent.tri_att_start = start
    parent.tri_att_end = end

    assert OpenDDEV111Adapter._logical_attention_directions((parent, start, end)) == {
        id(start): "starting",
        id(end): "ending",
    }
    assert OpenDDEV111Adapter._logical_attention_sites((parent, start, end)) == {
        id(start): ("starting", 0),
        id(end): ("ending", 0),
    }


def test_attention_sites_preserve_pairformer_block_order():
    first_start = TriangleAttention()
    first_end = TriangleAttention()
    second_start = TriangleAttention()
    second_end = TriangleAttention()
    first = type("Pairformer", (), {})()
    second = type("Pairformer", (), {})()
    first.tri_att_start = first_start
    first.tri_att_end = first_end
    second.tri_att_start = second_start
    second.tri_att_end = second_end

    assert OpenDDEV111Adapter._logical_attention_sites(
        (first, first_start, first_end, second, second_start, second_end)
    ) == {
        id(first_start): ("starting", 0),
        id(first_end): ("ending", 0),
        id(second_start): ("starting", 1),
        id(second_end): ("ending", 1),
    }


def test_shared_attention_child_is_rejected():
    shared = TriangleAttention()
    parent = type("Pairformer", (), {})()
    parent.tri_att_start = shared
    parent.tri_att_end = shared

    with pytest.raises(RuntimeError, match="shared by both"):
        OpenDDEV111Adapter._logical_attention_directions((parent, shared))

    with pytest.raises(RuntimeError, match="shared by multiple"):
        OpenDDEV111Adapter._logical_attention_sites((parent, shared))


def test_bioir_module_scope_is_structural_not_shape_specific():
    assert selected_bioir_module_scope("all") == "all"
    assert bioir_module_site_selected(
        "structural_token_refiner.blocks.0.tri_att_start", "all"
    )
    assert bioir_module_site_selected(
        "template_embedder.pairformer_stack.blocks.0.tri_att_start", "trunk"
    )
    assert bioir_module_site_selected(
        "msa_module.blocks.0.pair_stack.tri_att_start", "trunk"
    )
    assert bioir_module_site_selected(
        "pairformer_stack.blocks.0.tri_att_start", "trunk"
    )
    assert not bioir_module_site_selected(
        "structural_token_refiner.blocks.0.tri_att_start", "trunk"
    )
    assert not bioir_module_site_selected(
        "confidence_head.pairformer_stack.blocks.0.tri_att_start", "trunk"
    )
    assert bioir_module_site_selected("pairformer_stack.blocks.47.tri_att_end", "main")
    assert bioir_module_site_selected(
        "model.pairformer_stack.blocks.47.tri_att_end", "main"
    )
    assert not bioir_module_site_selected(
        "msa_module.blocks.0.pair_stack.tri_att_start", "main"
    )
    assert not bioir_module_site_selected(
        "model.confidence_head.pairformer_stack.blocks.0.tri_att_start", "main"
    )
    with pytest.raises(ValueError, match="must be all, trunk, or main"):
        selected_bioir_module_scope("unknown")


def test_native_pairformer_profile_excludes_auxiliary_stacks(monkeypatch):
    assert pairformer_profile_site_selected(
        "pairformer_stack.blocks.0.tri_mul_out", standalone=False
    )
    assert pairformer_profile_site_selected(
        "pairformer.blocks.0.tri_mul_out", standalone=False
    )
    assert pairformer_profile_site_selected(
        "model.pairformer_stack.blocks.0.tri_att_start", standalone=False
    )
    assert pairformer_profile_site_selected(
        "module.model.pairformer.blocks.0.tri_att_end", standalone=False
    )
    monkeypatch.setenv("LIFERNEL_PAIRFORMER_MAIN_ROUTE", "source")
    assert not pairformer_profile_site_selected(
        "model.pairformer_stack.blocks.0.tri_att_start", standalone=False
    )
    monkeypatch.setenv("LIFERNEL_PAIRFORMER_MAIN_ROUTE", "opendde_kernel")
    assert pairformer_profile_site_selected(
        "model.pairformer_stack.blocks.0.tri_att_start", standalone=False
    )
    monkeypatch.setenv("LIFERNEL_PAIRFORMER_MAIN_ROUTE", "lifernel")
    assert pairformer_profile_site_selected(
        "model.pairformer_stack.blocks.0.tri_att_start", standalone=False
    )
    assert not pairformer_profile_site_selected(
        "template_embedder.pairformer_stack.blocks.0.tri_mul_out",
        standalone=False,
    )
    assert not pairformer_profile_site_selected(
        "model.template_embedder.pairformer_stack.blocks.0.tri_att_start",
        standalone=False,
    )
    assert not pairformer_profile_site_selected(
        "msa_module.blocks.0.pair_stack.tri_att_start", standalone=False
    )
    monkeypatch.setenv("LIFERNEL_PAIRFORMER_AUXILIARY_SCOPE", "msa")
    assert pairformer_profile_site_selected(
        "msa_module.blocks.0.pair_stack.tri_att_start", standalone=False
    )
    assert not pairformer_profile_site_selected(
        "template_embedder.pairformer_stack.blocks.0.tri_att_start",
        standalone=False,
    )
    assert not pairformer_profile_site_selected(
        "model.structural_token_refiner.blocks.0.tri_mul_out",
        standalone=False,
    )
    monkeypatch.setenv("LIFERNEL_PAIRFORMER_AUXILIARY_SCOPE", "structural")
    assert pairformer_profile_site_selected(
        "model.structural_token_refiner.blocks.0.tri_mul_out",
        standalone=False,
    )
    monkeypatch.setenv("LIFERNEL_PAIRFORMER_AUXILIARY_SCOPE", "unknown")
    with pytest.raises(ValueError, match="currently supports only msa and structural"):
        pairformer_profile_site_selected(
            "msa_module.blocks.0.pair_stack.tri_att_start", standalone=False
        )
    monkeypatch.delenv("LIFERNEL_PAIRFORMER_AUXILIARY_SCOPE")
    assert pairformer_profile_site_selected("", standalone=True)
    assert not pairformer_capacity_attention_site_selected(
        "model.structural_token_refiner.blocks.0.tri_att_end"
    )
    monkeypatch.setenv("LIFERNEL_OPENDDE_AUXILIARY_CAPACITY_PATHS", "1")
    assert pairformer_capacity_attention_site_selected(
        "model.structural_token_refiner.blocks.0.tri_att_end"
    )
    assert not pairformer_capacity_attention_site_selected(
        "model.template_embedder.pairformer_stack.blocks.0.tri_att_end"
    )


def test_main_block_filter_parses_ranges_without_n_or_p_dispatch():
    selected = selected_bioir_main_blocks("0-2,7,11-12")
    assert selected == frozenset((0, 1, 2, 7, 11, 12))
    assert bioir_main_block_selected(
        "pairformer_stack.blocks.2.tri_att_start", selected
    )
    assert not bioir_main_block_selected(
        "pairformer_stack.blocks.3.tri_att_end", selected
    )
    assert bioir_main_block_selected(
        "msa_module.blocks.0.pair_stack.tri_att_start", selected
    )
    assert selected_bioir_main_blocks("") is None
    with pytest.raises(ValueError, match="invalid"):
        selected_bioir_main_blocks("4-2")


def test_exact_main_block_filter_uses_the_same_structural_contract():
    assert selected_exact_main_blocks("0,7-8,47") == frozenset((0, 7, 8, 47))
    assert selected_exact_main_blocks("") is None
    with pytest.raises(ValueError, match="LIFERNEL_EXACT_MAIN_BLOCKS"):
        selected_exact_main_blocks("bad")


def test_pairformer_stack_recognition_is_exact():
    PairformerStack = type("PairformerStack", (), {})
    PairformerStack.__module__ = "opendde.model.modules.pairformer"
    PairformerBlock = type("PairformerBlock", (), {})
    PairformerBlock.__module__ = "opendde.model.modules.pairformer"
    assert OpenDDEV111Adapter._is_pairformer_stack(PairformerStack())
    assert not OpenDDEV111Adapter._is_pairformer_stack(PairformerBlock())


def test_structural_refiner_ending_sites_are_selected_by_identity():
    ending = TriangleAttention()
    block = type("Block", (), {"tri_att_end": ending})()
    stack = type("Stack", (), {"blocks": (block,)})()
    model = type("Model", (), {"structural_token_refiner": stack})()

    assert OpenDDEV111Adapter._structural_refiner_ending_module_ids(model) == {
        id(ending)
    }
    assert OpenDDEV111Adapter._structural_refiner_block_ids(model) == {id(block)}
    assert OpenDDEV111Adapter._structural_refiner_ending_module_ids(object()) == set()
    assert OpenDDEV111Adapter._structural_refiner_block_ids(object()) == set()


def test_wrapped_structural_refiner_ending_site_uses_named_module_path():
    ending = TriangleAttention()

    class WrappedModel:
        def named_modules(self):
            return (
                ("", self),
                ("module.structural_token_refiner.blocks.0.tri_att_end", ending),
            )

    assert OpenDDEV111Adapter._structural_refiner_ending_module_ids(WrappedModel()) == {
        id(ending)
    }
    # The synthetic fixture omits the owning block from named_modules, so the
    # adapter correctly declines to invent a block identity.
    assert OpenDDEV111Adapter._structural_refiner_block_ids(WrappedModel()) == set()


def test_pairformer_profile_keeps_cueq_fallback_outside_main_stack(monkeypatch):
    PairformerStack = type("PairformerStack", (), {})
    PairformerStack.__module__ = "opendde.model.modules.pairformer"

    def forward(
        self,
        s,
        z,
        pair_mask,
        triangle_multiplicative="cuequivariance",
        triangle_attention="cuequivariance",
    ):
        return triangle_multiplicative, triangle_attention

    PairformerStack.forward = forward
    stack = PairformerStack()

    class Model:
        def modules(self):
            return (self, stack)

        def named_modules(self):
            return (("", self), ("pairformer_stack", stack))

    model = Model()
    adapter = OpenDDEV111Adapter(
        ExecutionPolicy(backend="bioir", numerical_mode="fast")
    )
    monkeypatch.setenv("LIFERNEL_COMPONENT_PROFILE", "pairformer")
    monkeypatch.setenv("LIFERNEL_BIOIR_COMPONENTS", "attention")
    monkeypatch.setenv("LIFERNEL_BIOIR_MODULE_SCOPE", "main")
    monkeypatch.setattr(adapter, "_check_version", lambda: None)
    plan = ResourcePlan(
        mode=ParallelMode.SINGLE,
        worker_count=1,
        devices=None,
        dp_size=1,
        cp_size=1,
    )

    adapter.prepare(model, plan)

    assert stack.forward(None, None, None) == ("torch", "torch")
    assert stack.forward(
        None,
        None,
        None,
        triangle_multiplicative="cuequivariance",
        triangle_attention="cuequivariance",
    ) == ("torch", "torch")
    adapter.restore()
    assert stack.forward(None, None, None) == (
        "cuequivariance",
        "cuequivariance",
    )


def test_pairformer_profile_can_keep_source_trimul(monkeypatch):
    PairformerStack = type("PairformerStack", (), {})
    PairformerStack.__module__ = "opendde.model.modules.pairformer"

    def forward(
        self,
        s,
        z,
        pair_mask,
        triangle_multiplicative="cuequivariance",
        triangle_attention="cuequivariance",
    ):
        return triangle_multiplicative, triangle_attention

    PairformerStack.forward = forward
    stack = PairformerStack()

    class Model:
        def modules(self):
            return (self, stack)

        def named_modules(self):
            return (("", self), ("pairformer_stack", stack))

    adapter = OpenDDEV111Adapter(
        ExecutionPolicy(backend="bioir", numerical_mode="fast")
    )
    monkeypatch.setenv("LIFERNEL_COMPONENT_PROFILE", "pairformer")
    monkeypatch.setenv("LIFERNEL_BIOIR_COMPONENTS", "attention")
    monkeypatch.setenv("LIFERNEL_BIOIR_MODULE_SCOPE", "main")
    monkeypatch.setenv("LIFERNEL_PAIRFORMER_TRIMUL_ROUTE", "source")
    monkeypatch.setattr(adapter, "_check_version", lambda: None)
    plan = ResourcePlan(
        mode=ParallelMode.SINGLE,
        worker_count=1,
        devices=None,
        dp_size=1,
        cp_size=1,
    )

    adapter.prepare(Model(), plan)

    assert stack.forward(None, None, None) == ("cuequivariance", "torch")
    assert stack.forward(
        None,
        None,
        None,
        triangle_multiplicative="torch",
    ) == ("torch", "torch")


def test_pairformer_profile_operator_route_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv("LIFERNEL_PAIRFORMER_TRIMUL_ROUTE", "mystery")
    with pytest.raises(ValueError, match="LIFERNEL_PAIRFORMER_TRIMUL_ROUTE"):
        _pairformer_profile_operator_route("trimul")


def test_pairformer_profile_accepts_layout_resident_trimul(monkeypatch):
    monkeypatch.setenv("LIFERNEL_PAIRFORMER_TRIMUL_ROUTE", "layout_resident")
    assert _pairformer_profile_operator_route("trimul") == "layout_resident"


def test_msa_and_template_recognition_are_exact():
    MSAModule = type("MSAModule", (), {})
    MSAModule.__module__ = "opendde.model.modules.pairformer"
    TemplateEmbedder = type("TemplateEmbedder", (), {})
    TemplateEmbedder.__module__ = "opendde.model.modules.pairformer"
    OtherMSA = type("MSAModule", (), {})
    OtherMSA.__module__ = "another.model"
    assert OpenDDEV111Adapter._is_msa_module(MSAModule())
    assert OpenDDEV111Adapter._is_template_embedder(TemplateEmbedder())
    assert not OpenDDEV111Adapter._is_msa_module(OtherMSA())


def test_confidence_head_recognition_is_exact():
    ConfidenceHead = type("ConfidenceHead", (), {})
    ConfidenceHead.__module__ = "opendde.model.modules.confidence"
    OtherConfidence = type("ConfidenceHead", (), {})
    OtherConfidence.__module__ = "another.model"
    assert OpenDDEV111Adapter._is_confidence_head(ConfidenceHead())
    assert not OpenDDEV111Adapter._is_confidence_head(OtherConfidence())


def test_diffusion_module_recognition_is_exact():
    DiffusionModule = type("DiffusionModule", (), {})
    DiffusionModule.__module__ = "opendde.model.modules.diffusion"
    OtherDiffusion = type("DiffusionModule", (), {})
    OtherDiffusion.__module__ = "another.model"
    assert OpenDDEV111Adapter._is_diffusion_module(DiffusionModule())
    assert not OpenDDEV111Adapter._is_diffusion_module(OtherDiffusion())


def test_input_embedder_and_distogram_recognition_are_exact():
    InputFeatureEmbedder = type("InputFeatureEmbedder", (), {})
    InputFeatureEmbedder.__module__ = "opendde.model.modules.embedders"
    DistogramHead = type("DistogramHead", (), {})
    DistogramHead.__module__ = "opendde.model.modules.head"
    WrongInput = type("InputFeatureEmbedder", (), {})
    WrongInput.__module__ = "another.model"
    assert OpenDDEV111Adapter._is_input_embedder(InputFeatureEmbedder())
    assert OpenDDEV111Adapter._is_distogram_head(DistogramHead())
    assert not OpenDDEV111Adapter._is_input_embedder(WrongInput())


def test_completed_cp_model_call_is_visible_as_mixed_execution(monkeypatch):
    class Model:
        def forward(self, value):
            return value + 1

    model = Model()
    adapter = OpenDDEV111Adapter(
        ExecutionPolicy(backend="bioir", numerical_mode="fast")
    )
    monkeypatch.setenv("LIFERNEL_BIOIR_COMPONENTS", "pairformer")
    monkeypatch.setattr(adapter, "_check_version", lambda: None)
    monkeypatch.setattr(
        opendde_bioir_pairformer,
        "opendde_foldcp_environment",
        lambda _plan: nullcontext(),
    )
    monkeypatch.setattr(
        opendde_bioir_pairformer,
        "opendde_bioir_runtime_pairformer_scope",
        lambda _policy, **_kwargs: nullcontext(),
    )
    plan = ResourcePlan(
        mode=ParallelMode.CP,
        worker_count=2,
        devices=None,
        dp_size=1,
        cp_size=2,
    )

    adapter.prepare(model, plan)
    assert model.forward(7) == 8
    report = {row["site"]: row for row in bioir_module_report(model)}
    assert report["pairformer_stack"]["active"] == "mixed"
    assert report["pairformer_stack"]["calls"] == 1
