from __future__ import annotations

import sys
import types

import pytest

from opendde_kernel.integrations.opendde import _enable_optimal_launcher_route, infer_task
from opendde_kernel.integrations.opendde_config import (
    configure_opendde_component_profile,
    configure_opendde_environment,
    configure_opendde_task_kernels,
    configure_opendde_triangle_kernels,
    ensure_cueq_legacy_triangle_api,
    resolve_opendde_compute_engine,
    resolve_opendde_launch_config,
    selected_component_fallback_backend,
    selected_task_backend,
)


def test_cueq_011_legacy_triangle_api_is_completed(monkeypatch):
    root = types.ModuleType("cuequivariance_torch")
    current = types.ModuleType("cuequivariance_ops_torch")
    attention = object()
    multiplication = object()
    current.triangle_attention = attention
    current.triangle_multiplicative_update = multiplication
    monkeypatch.setitem(sys.modules, "cuequivariance_torch", root)
    monkeypatch.setitem(sys.modules, "cuequivariance_ops_torch", current)
    monkeypatch.delitem(sys.modules, "cuequivariance_torch.primitives", raising=False)
    monkeypatch.delitem(
        sys.modules,
        "cuequivariance_torch.primitives.triangle",
        raising=False,
    )

    ensure_cueq_legacy_triangle_api()

    triangle = sys.modules["cuequivariance_torch.primitives.triangle"]
    assert triangle.triangle_attention is attention
    assert triangle.triangle_multiplicative_update is multiplication
    assert root.primitives.triangle is triangle


@pytest.mark.parametrize(
    ("environment", "enabled", "mode", "backend", "numerical_mode"),
    [
        ({}, False, "auto", "torch", "compatibility"),
        ({"LIFERNEL_ENABLE": "1"}, True, "auto", "torch", "compatibility"),
        ({"LIFERNEL_MODE": "exact"}, True, "exact", "torch", "compatibility"),
        ({"LIFERNEL_MODE": "fast"}, True, "fast", "bioir", "fast"),
        (
            {"LIFERNEL_MODE": "optimal"},
            True,
            "optimal",
            "torch",
            "compatibility",
        ),
        (
            {"LIFERNEL_MODE": "fast", "LIFERNEL_ENABLE": "0"},
            False,
            "fast",
            "torch",
            "compatibility",
        ),
    ],
)
def test_public_mode_resolution(
    environment, enabled, mode, backend, numerical_mode, monkeypatch
):
    # A source checkout may or may not have release binaries staged.  The
    # generic public-mode table describes the fail-closed source case; the
    # packaged artifact pair is tested separately below.
    monkeypatch.setattr(
        "opendde_kernel.ops.exact_attention.exact_attention_available",
        lambda *_args, **_kwargs: False,
    )
    config = resolve_opendde_launch_config(environment)
    assert config.enabled is enabled
    assert config.mode == mode
    assert config.backend == backend
    assert config.numerical_mode == numerical_mode


def test_legacy_backend_override_wins():
    config = resolve_opendde_launch_config(
        {"LIFERNEL_BACKEND": "bioir", "LIFERNEL_MODE": "exact"}
    )
    assert config.explicit_backend
    assert config.backend == "bioir"


def test_configure_records_task_and_resolved_values():
    environment = {"LIFERNEL_MODE": "fast"}
    config = configure_opendde_environment("training", environment)
    assert config.backend == "bioir"
    assert environment["LIFERNEL_BACKEND"] == "bioir"
    assert environment["LIFERNEL_NUMERICAL_MODE"] == "fast"
    assert environment["LIFERNEL_TRAINING_FORWARD_ENGINE"] == "two-pass"
    assert environment["LIFERNEL_INFERENCE_FORWARD_ENGINE"] == "two-pass"
    assert environment["LIFERNEL_UNIFIED_API"] == "1"
    assert environment["LIFERNEL_UNIFIED_TASK"] == "training"
    assert environment["LIFERNEL_ADAPTER"] == "opendde"
    assert environment["LIFERNEL_COMPUTE_ENGINE"] == "opendde_kernel-two-pass"


def test_public_engine_identity_is_not_legacy_adapter_family():
    environment = {"LIFERNEL_MODE": "fast"}
    config = configure_opendde_environment("inference", environment)
    assert config.backend == "bioir"
    assert config.adapter == "opendde"
    assert (
        resolve_opendde_compute_engine(config, task="inference", environ=environment)
        == "opendde_kernel-two-pass"
    )


def test_explicit_native_bioir_remains_distinguishable():
    environment = {
        "LIFERNEL_MODE": "fast",
        "LIFERNEL_BACKEND": "bioir",
        "LIFERNEL_INFERENCE_FORWARD_ENGINE": "bioir",
    }
    configure_opendde_environment("inference", environment)
    assert environment["LIFERNEL_COMPUTE_ENGINE"] == "bioir"


def test_legacy_exact_artifacts_are_reported_as_exact():
    environment = {
        "LIFERNEL_BACKEND": "bioir",
        "LIFERNEL_NUMERICAL_MODE": "exact",
        "LIFERNEL_INFERENCE_FORWARD_ENGINE": "two-pass",
        "LIFERNEL_EXACT_ENDING_LIBRARY": "/tmp/exact.so",
        "LIFERNEL_EXACT_METADATA_LIBRARY": "/tmp/metadata.so",
    }
    configure_opendde_environment("inference", environment)
    assert environment["LIFERNEL_COMPUTE_ENGINE"] == "opendde_kernel-exact"


def test_explicit_backend_exact_mode_is_reported_as_exact():
    """Legacy benchmark launchers keep a valid policy enum but label Exact."""

    environment = {
        "LIFERNEL_MODE": "exact",
        "LIFERNEL_BACKEND": "bioir",
        # ``exact`` is a public route, not an ExecutionPolicy enum value.
        "LIFERNEL_NUMERICAL_MODE": "fast",
        "LIFERNEL_INFERENCE_FORWARD_ENGINE": "two-pass",
        "LIFERNEL_EXACT_ENDING_LIBRARY": "/tmp/exact.so",
        "LIFERNEL_EXACT_METADATA_LIBRARY": "/tmp/metadata.so",
    }
    configure_opendde_environment("inference", environment)
    assert environment["LIFERNEL_COMPUTE_ENGINE"] == "opendde_kernel-exact"


def test_exact_mode_uses_complete_prebuilt_artifact_pair(tmp_path):
    core = tmp_path / "exact.so"
    metadata = tmp_path / "metadata.so"
    core.touch()
    metadata.touch()
    environment = {
        "LIFERNEL_MODE": "exact",
        "LIFERNEL_EXACT_ENDING_LIBRARY": str(core),
        "LIFERNEL_EXACT_METADATA_LIBRARY": str(metadata),
    }
    config = configure_opendde_environment("inference", environment)
    assert config.backend == "bioir"
    assert config.numerical_mode == "compatibility"
    assert environment["LIFERNEL_EXACT_ATTENTION_DIRECTIONS"] == "both"


def test_unified_launcher_infers_original_opendde_task(monkeypatch):
    monkeypatch.delenv("LIFERNEL_OPENDDE_TASK", raising=False)
    assert infer_task(["pred", "-i", "input.json"]) == "inference"
    assert infer_task(["--config", "train.yaml"]) == "training"


def test_optimal_launcher_resolves_dependencies_before_dispatch(monkeypatch):
    calls = []
    monkeypatch.setenv("LIFERNEL_MODE", "optimal")
    monkeypatch.setenv("LIFERNEL_CP_SIZE", "1")
    monkeypatch.setattr(
        "opendde_kernel.activation.activation_state",
        lambda: types.SimpleNamespace(enabled=False),
    )
    monkeypatch.setattr(
        "opendde_kernel.activation.enable",
        lambda **kwargs: calls.append(kwargs),
    )

    _enable_optimal_launcher_route()

    assert calls == [{"mode": "optimal", "cp_size": 1}]


def test_explicit_task_override_is_validated(monkeypatch):
    monkeypatch.setenv("LIFERNEL_OPENDDE_TASK", "other")
    with pytest.raises(ValueError, match="must be inference or training"):
        infer_task([])


def test_task_backends_and_triangle_kernel_mapping():
    environment = {
        "LIFERNEL_INFERENCE_BACKEND": "bioir",
        "LIFERNEL_TRAINING_BACKEND": "cueq",
    }
    assert selected_task_backend("inference", environment) == "bioir"
    assert selected_task_backend("training", environment) == "cueq"
    assert selected_task_backend(
        "inference", {"LIFERNEL_INFERENCE_BACKEND": "lifernel"}
    ) == "opendde_kernel"

    class Config:
        triangle_attention = "torch"
        triangle_multiplicative = "torch"

    configs = Config()
    assert configure_opendde_triangle_kernels(configs, "cueq") == "cuequivariance"
    assert configs.triangle_attention == "cuequivariance"
    assert configs.triangle_multiplicative == "cuequivariance"
    configure_opendde_environment("training", environment)
    assert environment["LIFERNEL_COMPUTE_ENGINE"] == "cueq"


def test_optimal_applies_task_specific_inference_and_training_routes():
    inference_environment = {
        "LIFERNEL_ENABLE": "1",
        "LIFERNEL_MODE": "optimal",
        "LIFERNEL_RESOLVED_MODE": "optimal",
        "LIFERNEL_INFERENCE_BACKEND": "bioir",
        "LIFERNEL_COMPONENT_PROFILE": "pairformer",
        "LIFERNEL_FALLBACK_BACKEND": "torch",
    }
    configure_opendde_environment("inference", inference_environment)
    assert "LIFERNEL_COMPONENT_PROFILE" not in inference_environment
    assert inference_environment["LIFERNEL_INFERENCE_FORWARD_ENGINE"] == "bioir"

    training_environment = {
        "LIFERNEL_ENABLE": "1",
        "LIFERNEL_MODE": "optimal",
        "LIFERNEL_RESOLVED_MODE": "optimal",
        "LIFERNEL_TRAINING_BACKEND": "opendde_kernel",
        "LIFERNEL_COMPONENT_PROFILE": "pairformer",
        "LIFERNEL_FALLBACK_BACKEND": "torch",
    }
    configure_opendde_environment("training", training_environment)
    assert training_environment["LIFERNEL_PAIRFORMER_MAIN_ROUTE"] == "opendde_kernel"
    assert (
        training_environment["LIFERNEL_PAIRFORMER_AUXILIARY_SCOPE"]
        == "structural"
    )
    assert training_environment["LIFERNEL_FLASHPAIRFORMER_SM80"] == "1"
    assert (
        training_environment["LIFERNEL_OPENDDE_FAST_PACKED_PAIR_TRANSITION"]
        == "1"
    )
    assert (
        training_environment["LIFERNEL_OPENDDE_FAST_PACKED_TRIMUL_BACKWARD"]
        == "1"
    )

    lifernel_inference_environment = {
        "LIFERNEL_ENABLE": "1",
        "LIFERNEL_MODE": "fast",
        "LIFERNEL_INFERENCE_BACKEND": "opendde_kernel",
        "LIFERNEL_COMPONENT_PROFILE": "pairformer",
        "LIFERNEL_FALLBACK_BACKEND": "cueq",
    }
    configure_opendde_environment("inference", lifernel_inference_environment)
    assert (
        lifernel_inference_environment["LIFERNEL_PAIRFORMER_MAIN_ROUTE"]
        == "opendde_kernel"
    )
    # The MSA pair stack is admitted to the native members since 2026-11-05 (8-job E2E gate, RESULT §11).
    assert (
        lifernel_inference_environment["LIFERNEL_PAIRFORMER_AUXILIARY_SCOPE"]
        == "msa,structural"
    )
    assert (
        lifernel_inference_environment["LIFERNEL_PAIRFORMER_TRIMUL_ROUTE"]
        == "layout_resident"
    )
    # The pair transition has a fused inference member since 2026-11-05 (ops/pair_transition, opendde_kernel.arch family);
    # the route falls back to the source module where that member is unavailable.
    assert (
        lifernel_inference_environment["LIFERNEL_PAIRFORMER_TRANSITION_ROUTE"]
        == "opendde_kernel"
    )
    # The training path keeps its independently qualified OpenDDE-Kernel backward.
    assert "LIFERNEL_PAIRFORMER_TRIMUL_ROUTE" not in training_environment
    assert "LIFERNEL_PAIRFORMER_TRANSITION_ROUTE" not in training_environment


def test_environment_only_bioir_route_selects_native_forward_engine():
    environment = {
        "LIFERNEL_INFERENCE_BACKEND": "bioir",
    }

    configure_opendde_environment("inference", environment)

    assert environment["LIFERNEL_INFERENCE_FORWARD_ENGINE"] == "bioir"
    assert environment["LIFERNEL_BIOIR_ATTENTION_DIRECTIONS"] == "both"
    assert environment["LIFERNEL_BIOIR_MODULE_SCOPE"] == "all"
    assert environment["LIFERNEL_BIOIR_COMPONENTS"] == "all"
    assert environment["LIFERNEL_BACKEND"] == "bioir"
    assert environment["LIFERNEL_NUMERICAL_MODE"] == "fast"
    assert environment["LIFERNEL_COMPUTE_ENGINE"] == "bioir"


def test_environment_only_bioir_preserves_explicit_numerical_mode():
    environment = {
        "LIFERNEL_INFERENCE_BACKEND": "bioir",
        "LIFERNEL_NUMERICAL_MODE": "compatibility",
    }

    configure_opendde_environment("inference", environment)

    assert environment["LIFERNEL_NUMERICAL_MODE"] == "compatibility"


def test_native_lifernel_task_backend_uses_torch_model_shell():
    environment = {
        "LIFERNEL_BACKEND": "bioir",
        "LIFERNEL_INFERENCE_BACKEND": "opendde_kernel",
        "LIFERNEL_TRAINING_BACKEND": "opendde_kernel",
        "LIFERNEL_INFERENCE_FORWARD_ENGINE": "two-pass",
        "LIFERNEL_TRAINING_FORWARD_ENGINE": "two-pass",
    }
    assert selected_task_backend("inference", environment) == "opendde_kernel"
    assert selected_task_backend("training", environment) == "opendde_kernel"

    class Config:
        triangle_attention = "cuequivariance"
        triangle_multiplicative = "cuequivariance"

    configs = Config()
    assert configure_opendde_triangle_kernels(configs, "opendde_kernel") == "torch"
    assert configs.triangle_attention == "torch"
    assert configs.triangle_multiplicative == "torch"
    configure_opendde_environment("training", environment)
    assert environment["LIFERNEL_COMPUTE_ENGINE"] == "opendde_kernel-two-pass"


def test_lifernel_task_keeps_unselected_sites_on_cueq_fallback():
    configs = types.SimpleNamespace()

    kernel = configure_opendde_task_kernels(configs, "opendde_kernel", "cueq")

    assert kernel == "cuequivariance"
    assert configs.triangle_attention == "cuequivariance"
    assert configs.triangle_multiplicative == "cuequivariance"


def test_pairformer_component_profile_reports_explicit_fallback(monkeypatch):
    monkeypatch.setattr(
        "opendde_kernel.integrations.opendde_config.find_spec", lambda _name: object()
    )
    environment = {
        "LIFERNEL_COMPONENT_PROFILE": "pairformer",
        "LIFERNEL_FALLBACK_BACKEND": "cueq",
    }
    assert selected_component_fallback_backend("opendde_kernel", environment) == "cueq"
    assert selected_component_fallback_backend("cueq", environment) is None
    assert selected_component_fallback_backend(environ={}) is None

    assert configure_opendde_component_profile("opendde_kernel", environment) == "cueq"
    assert environment["LIFERNEL_BIOIR_MODULE_SCOPE"] == "main"
    assert environment["LIFERNEL_BIOIR_COMPONENTS"] == "attention"
    assert environment["LIFERNEL_UNSELECTED_TRIANGLE_ATTENTION"] == "cuequivariance"


def test_optimal_pairformer_profile_uses_bioir_only_for_auxiliary_modules(monkeypatch):
    monkeypatch.setattr(
        "opendde_kernel.integrations.opendde_config.find_spec", lambda _name: object()
    )
    environment = {
        "LIFERNEL_COMPONENT_PROFILE": "pairformer",
        "LIFERNEL_FALLBACK_BACKEND": "cueq",
        "LIFERNEL_RESOLVED_MODE": "optimal",
        "LIFERNEL_OPENDDE_KERNEL_AUX_BIOIR": "1",
    }

    assert configure_opendde_component_profile("opendde_kernel", environment) == "cueq"
    assert environment["LIFERNEL_BIOIR_MODULE_SCOPE"] == "all"
    assert environment["LIFERNEL_BIOIR_COMPONENTS"] == (
        "attention,msa,template,diffusion,distogram,confidence"
    )


def test_pairformer_component_profile_does_not_leak_into_unselected_task():
    environment = {
        "LIFERNEL_COMPONENT_PROFILE": "pairformer",
        "LIFERNEL_FALLBACK_BACKEND": "cueq",
    }

    assert selected_component_fallback_backend(None, environment) is None
    assert configure_opendde_component_profile(None, environment) is None
    assert "LIFERNEL_BIOIR_COMPONENTS" not in environment
    assert "LIFERNEL_UNSELECTED_TRIANGLE_ATTENTION" not in environment


def test_bioir_task_restores_requested_components_after_lifernel_task(monkeypatch):
    monkeypatch.setattr(
        "opendde_kernel.integrations.opendde_config.find_spec", lambda _name: object()
    )
    environment = {
        "LIFERNEL_COMPONENT_PROFILE": "pairformer",
        "LIFERNEL_FALLBACK_BACKEND": "cueq",
        "LIFERNEL_REQUESTED_BIOIR_COMPONENTS": "all",
        "LIFERNEL_REQUESTED_BIOIR_MODULE_SCOPE": "trunk",
    }
    configure_opendde_component_profile("opendde_kernel", environment)
    assert environment["LIFERNEL_BIOIR_COMPONENTS"] == "attention"

    assert configure_opendde_component_profile("bioir", environment) is None
    assert environment["LIFERNEL_BIOIR_COMPONENTS"] == "all"
    assert environment["LIFERNEL_BIOIR_MODULE_SCOPE"] == "trunk"
    assert "LIFERNEL_UNSELECTED_TRIANGLE_ATTENTION" not in environment


def test_pairformer_component_profile_rejects_unknown_fallback():
    with pytest.raises(ValueError, match="must be auto, torch, or cueq"):
        selected_component_fallback_backend(
            "opendde_kernel",
            {
                "LIFERNEL_COMPONENT_PROFILE": "pairformer",
                "LIFERNEL_FALLBACK_BACKEND": "bioir",
            },
        )


def test_pairformer_component_profile_auto_falls_back_to_torch(monkeypatch):
    monkeypatch.setattr(
        "opendde_kernel.integrations.opendde_config.find_spec", lambda _name: None
    )
    environment = {
        "LIFERNEL_COMPONENT_PROFILE": "pairformer",
        "LIFERNEL_FALLBACK_BACKEND": "auto",
    }

    assert selected_component_fallback_backend("opendde_kernel", environment) == "torch"
    assert environment["LIFERNEL_FALLBACK_BACKEND"] == "torch"


def test_pairformer_component_profile_rejects_missing_explicit_cueq(monkeypatch):
    monkeypatch.setattr(
        "opendde_kernel.integrations.opendde_config.find_spec", lambda _name: None
    )
    with pytest.raises(ModuleNotFoundError, match="requires cuequivariance_torch"):
        selected_component_fallback_backend(
            "opendde_kernel",
            {
                "LIFERNEL_COMPONENT_PROFILE": "pairformer",
                "LIFERNEL_FALLBACK_BACKEND": "cueq",
            },
        )


def test_bioir_training_backend_is_rejected():
    with pytest.raises(ValueError, match="inference-only"):
        selected_task_backend("training", {"LIFERNEL_TRAINING_BACKEND": "bioir"})
