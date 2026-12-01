from __future__ import annotations

from types import SimpleNamespace

import pytest

from opendde_kernel.integrations.opendde_bioir_modules import (
    _DELEGATE_CONTRACT_FALLBACK,
    BioIRModuleStatus,
    _call_delegate_fail_closed,
    _call_with_supported_kwargs,
    _install_structural_pair_bias_bridge,
    _merge_structural_pair_bias,
    _normalize_opendde_cached_p_lm,
    _refresh_delegate_after_checkpoint,
    _require_tensor_shape,
    bioir_module_coverage,
    bioir_module_report,
    record_disabled_component,
    record_foldcp_components,
    record_missing_component,
    record_unavailable_components,
    selected_bioir_components,
)


def test_versioned_opendde_call_filters_only_removed_keyword_arguments():
    def current(value, *, chunk_size=None):
        return value, chunk_size

    assert _call_with_supported_kwargs(
        current,
        "pair",
        chunk_size=128,
        inplace_safe=True,
    ) == ("pair", 128)


def test_versioned_opendde_call_preserves_var_keyword_contract():
    def extensible(value, **kwargs):
        return value, kwargs

    assert _call_with_supported_kwargs(
        extensible,
        "pair",
        z_token_dim=300,
    ) == ("pair", {"z_token_dim": 300})


class _ShapeOnlyTensor:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.squeeze_dim = None

    def squeeze(self, *, dim):
        self.squeeze_dim = dim
        return _ShapeOnlyTensor(self.shape[:dim] + self.shape[dim + 1 :])


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("pairformer", frozenset({"pairformer"})),
        (" pairformer, msa,template ", frozenset({"pairformer", "msa", "template"})),
        (
            "all",
            frozenset(
                {
                    "attention",
                    "input",
                    "pairformer",
                    "msa",
                    "template",
                    "diffusion",
                    "distogram",
                    "confidence",
                }
            ),
        ),
    ],
)
def test_selected_bioir_components(value, expected):
    assert selected_bioir_components(value) == expected


def test_selected_bioir_components_rejects_unknown_names():
    with pytest.raises(ValueError, match="unsupported names"):
        selected_bioir_components("pairformer,magic")


def test_selected_bioir_components_defaults_to_all(monkeypatch):
    monkeypatch.delenv("LIFERNEL_BIOIR_COMPONENTS", raising=False)
    assert selected_bioir_components() == selected_bioir_components("all")


def test_delegate_contract_errors_fail_closed_and_are_reported():
    status = BioIRModuleStatus("pairformer", "bioir", "bioir", "ready")

    result = _call_delegate_fail_closed(
        status=status,
        label="pairformer",
        call=lambda: (_ for _ in ()).throw(ValueError("unsupported shape")),
    )

    assert result is _DELEGATE_CONTRACT_FALLBACK
    assert status.fallbacks == 1
    assert status.last_fallback == (
        "delegate_contract_error:pairformer:ValueError:unsupported shape"
    )


def test_delegate_runtime_errors_are_not_hidden():
    status = BioIRModuleStatus("pairformer", "bioir", "bioir", "ready")

    with pytest.raises(RuntimeError, match="CUDA failure"):
        _call_delegate_fail_closed(
            status=status,
            label="pairformer",
            call=lambda: (_ for _ in ()).throw(RuntimeError("CUDA failure")),
        )

    assert status.fallbacks == 0


def test_delegate_return_contract_errors_fail_closed():
    status = BioIRModuleStatus("template", "bioir", "bioir", "ready")

    result = _call_delegate_fail_closed(
        status=status,
        label="template",
        call=lambda: object().squeeze(0),
    )

    assert result is _DELEGATE_CONTRACT_FALLBACK
    assert status.fallbacks == 1
    assert "AttributeError" in status.last_fallback


def test_delegate_tensor_shape_contract_is_explicit():
    value = _ShapeOnlyTensor((3, 4))
    assert _require_tensor_shape(value, (3, 4), "pairformer.z") is value
    with pytest.raises(ValueError, match=r"expected \(4, 3\)"):
        _require_tensor_shape(value, (4, 3), "pairformer.z")


def test_report_is_stable_and_serialisable():
    model = SimpleNamespace()
    model._lifernel_bioir_module_status_v1 = {
        "pairformer_stack": BioIRModuleStatus(
            site="pairformer_stack",
            requested="bioir",
            active="bioir",
            reason="full_pairformer_delegate_ready",
            calls=3,
        )
    }
    assert bioir_module_report(model) == (
        {
            "site": "pairformer_stack",
            "requested": "bioir",
            "active": "bioir",
            "reason": "full_pairformer_delegate_ready",
            "calls": 3,
            "fallbacks": 0,
            "last_fallback": None,
        },
    )


def test_coverage_distinguishes_hits_fallbacks_and_readiness():
    model = SimpleNamespace()
    model._lifernel_bioir_module_status_v1 = {
        "confidence_head": BioIRModuleStatus(
            site="confidence_head",
            requested="bioir",
            active="bioir",
            reason="ready",
            calls=3,
            fallbacks=1,
        ),
        "diffusion_module": BioIRModuleStatus(
            site="diffusion_module",
            requested="bioir",
            active="bioir",
            reason="ready",
            calls=5,
            fallbacks=5,
        ),
        "input.*": BioIRModuleStatus(
            site="input.*",
            requested="bioir",
            active="torch",
            reason="e2e_numerical_gate_failed",
        ),
        "pairformer_stack": BioIRModuleStatus(
            site="pairformer_stack",
            requested="bioir",
            active="mixed",
            reason="foldcp_bioir_triangle_attention_with_opendde_ring",
        ),
        "template_embedder": BioIRModuleStatus(
            site="template_embedder",
            requested="bioir",
            active="bioir",
            reason="ready",
        ),
    }

    assert bioir_module_coverage(model) == {
        "requested_sites": 5,
        "bioir_executed": ("confidence_head",),
        "fallback_only": ("diffusion_module",),
        "partial_fallback": ("confidence_head",),
        "mixed_routes": ("pairformer_stack",),
        "torch_routes": ("input.*",),
        "not_called": ("input.*", "pairformer_stack", "template_embedder"),
        "calls": 8,
        "fallbacks": 6,
    }


def test_requested_unavailable_components_are_not_silently_claimed(monkeypatch):
    monkeypatch.setenv("LIFERNEL_BIOIR_COMPONENTS", "pairformer,msa,diffusion")
    model = SimpleNamespace()
    record_unavailable_components(model, {"attention", "pairformer"})
    report = bioir_module_report(model)
    assert {item["site"] for item in report} == {"diffusion.*", "msa.*"}
    assert {item["active"] for item in report} == {"torch"}


def test_foldcp_report_does_not_claim_full_pairformer(monkeypatch):
    monkeypatch.setenv("LIFERNEL_BIOIR_COMPONENTS", "pairformer,msa")
    model = SimpleNamespace()
    status = record_foldcp_components(model)
    report = {item["site"]: item for item in bioir_module_report(model)}
    assert status is not None
    assert status is model._lifernel_bioir_module_status_v1["pairformer_stack"]
    assert report["pairformer_stack"]["active"] == "mixed"
    assert "triangle_attention" in report["pairformer_stack"]["reason"]
    assert report["msa.*"]["active"] == "torch"


def test_requested_but_absent_component_is_reported():
    model = SimpleNamespace()
    record_missing_component(model, "template")
    assert bioir_module_report(model) == (
        {
            "site": "template.*",
            "requested": "bioir",
            "active": "torch",
            "reason": "opendde_component_not_found",
            "calls": 0,
            "fallbacks": 0,
            "last_fallback": None,
        },
    )


def test_disabled_component_is_visible_as_torch_route():
    model = SimpleNamespace()
    record_disabled_component(model, "input", "e2e_numerical_gate_failed")
    assert bioir_module_report(model) == (
        {
            "site": "input.*",
            "requested": "bioir",
            "active": "torch",
            "reason": "e2e_numerical_gate_failed",
            "calls": 0,
            "fallbacks": 0,
            "last_fallback": None,
        },
    )


def test_diffusion_cache_removes_real_opendde_singleton_sample_axis():
    p_lm = _ShapeOnlyTensor((1, 4, 32, 128, 16))
    c_l = _ShapeOnlyTensor((128, 128))

    normalized = _normalize_opendde_cached_p_lm(p_lm, c_l)

    assert p_lm.squeeze_dim == -5
    assert normalized.shape == (4, 32, 128, 16)


def test_diffusion_cache_preserves_sample_independent_layout():
    p_lm = _ShapeOnlyTensor((4, 32, 128, 16))
    c_l = _ShapeOnlyTensor((128, 128))

    assert _normalize_opendde_cached_p_lm(p_lm, c_l) is p_lm


def test_diffusion_cache_rejects_non_singleton_cached_sample_axis():
    p_lm = _ShapeOnlyTensor((2, 4, 32, 128, 16))
    c_l = _ShapeOnlyTensor((128, 128))

    with pytest.raises(ValueError, match="non_singleton"):
        _normalize_opendde_cached_p_lm(p_lm, c_l)


def test_structural_pair_bias_merges_after_projection_and_preserves_padding():
    torch = pytest.importorskip("torch")
    projected = [torch.zeros(1, 2, 3, 8)]
    structural = torch.arange(15, dtype=torch.float32).reshape(3, 5)

    merged = _merge_structural_pair_bias(projected, structural)

    assert merged[0].shape == projected[0].shape
    assert torch.equal(merged[0][0, 0, :, :5], structural)
    assert torch.equal(merged[0][0, 1, :, :5], structural)
    assert torch.count_nonzero(merged[0][..., 5:]) == 0


def test_structural_pair_bias_bridge_scopes_bias_per_call():
    torch = pytest.importorskip("torch")

    class Transformer:
        def _precompute_all_biases(self, z):
            return [z]

    transformer = Transformer()
    context = _install_structural_pair_bias_bridge(transformer)
    projected = torch.zeros(1, 2, 3, 4)
    structural = torch.ones(3, 4)

    assert torch.equal(transformer._precompute_all_biases(projected)[0], projected)
    token = context.set(structural)
    try:
        observed = transformer._precompute_all_biases(projected)[0]
    finally:
        context.reset(token)
    assert torch.equal(observed, torch.ones_like(projected))
    assert torch.equal(transformer._precompute_all_biases(projected)[0], projected)


def test_delegate_refreshes_after_root_checkpoint_load():
    torch = pytest.importorskip("torch")
    root = torch.nn.Module()
    root.source = torch.nn.Linear(3, 2)
    delegate = torch.nn.Linear(3, 2)
    with torch.no_grad():
        delegate.weight.fill_(float("nan"))
        delegate.bias.fill_(float("nan"))

    status = BioIRModuleStatus(
        site="source",
        requested="bioir",
        active="bioir",
        reason="delegate_build_pending",
    )

    def convert(_config, source_state, *, prefix):
        assert prefix == ""
        return source_state

    _refresh_delegate_after_checkpoint(
        root_model=root,
        source=root.source,
        delegate=delegate,
        config=object(),
        converter=convert,
        label="test",
        status=status,
    )
    checkpoint = {
        "source.weight": torch.full_like(root.source.weight, 2.0),
        "source.bias": torch.full_like(root.source.bias, -1.0),
    }
    root.load_state_dict(checkpoint, strict=True)

    assert torch.isfinite(delegate.weight).all()
    assert torch.equal(delegate.weight, checkpoint["source.weight"])
    assert torch.equal(delegate.bias, checkpoint["source.bias"])
    assert status.reason == "test_delegate_checkpoint_ready"
