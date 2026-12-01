from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace

import pytest

import opendde_kernel


class _InferenceRunner:
    def init_model(self):
        return "inference"


class _AF3Trainer:
    def __init__(self):
        self.created = True

    def run(self):
        return "training"


@pytest.fixture
def fake_opendde(monkeypatch):
    runner = types.ModuleType("runner")
    inference = types.ModuleType("runner.inference")
    train = types.ModuleType("runner.train")
    inference.InferenceRunner = _InferenceRunner
    train.AF3Trainer = _AF3Trainer
    monkeypatch.setitem(sys.modules, "runner", runner)
    monkeypatch.setitem(sys.modules, "runner.inference", inference)
    monkeypatch.setitem(sys.modules, "runner.train", train)
    yield
    opendde_kernel.disable()


def test_enable_installs_reversible_hooks_without_a_launcher(fake_opendde):
    original_inference = _InferenceRunner.init_model
    original_training_init = _AF3Trainer.__init__
    original_training_run = _AF3Trainer.run

    state = opendde_kernel.enable(True, mode="fast")

    assert state.enabled
    assert state.mode == "fast"
    assert os.environ["LIFERNEL_BACKEND"] == "bioir"
    assert os.environ["LIFERNEL_TRAINING_FORWARD_ENGINE"] == "two-pass"
    assert os.environ["LIFERNEL_INFERENCE_FORWARD_ENGINE"] == "two-pass"
    assert os.environ["LIFERNEL_ADAPTER"] == "opendde"
    assert os.environ["LIFERNEL_COMPUTE_ENGINE"] == "opendde_kernel-two-pass"
    assert _InferenceRunner.init_model is not original_inference
    assert _AF3Trainer.__init__ is not original_training_init
    assert _AF3Trainer.run is not original_training_run

    state = opendde_kernel.disable()

    assert not state.enabled
    assert "LIFERNEL_TRAINING_FORWARD_ENGINE" not in os.environ
    assert "LIFERNEL_INFERENCE_FORWARD_ENGINE" not in os.environ
    assert "LIFERNEL_ADAPTER" not in os.environ
    assert "LIFERNEL_COMPUTE_ENGINE" not in os.environ
    assert _InferenceRunner.init_model is original_inference
    assert _AF3Trainer.__init__ is original_training_init
    assert _AF3Trainer.run is original_training_run


def test_enable_uses_a_persistent_kernel_cache(fake_opendde, monkeypatch, tmp_path):
    cache_root = tmp_path / "kernel-cache"
    monkeypatch.setenv("OPEN_DDE_KERNEL_CACHE_DIR", str(cache_root))
    monkeypatch.delenv("BIOIR_KERNEL_CACHE_DIR", raising=False)
    monkeypatch.delenv("BIOIR_TRITON_CACHE_DIR", raising=False)

    opendde_kernel.enable(mode="fast")

    assert os.environ["BIOIR_KERNEL_CACHE_DIR"] == str(cache_root / "bioir")
    assert os.environ["BIOIR_TRITON_CACHE_DIR"] == str(
        cache_root / "bioir" / "triton"
    )
    assert (cache_root / "bioir" / "triton").is_dir()

    opendde_kernel.disable()
    assert "BIOIR_KERNEL_CACHE_DIR" not in os.environ
    assert "BIOIR_TRITON_CACHE_DIR" not in os.environ


def test_enable_supports_latest_constructor_owned_inference_model(
    fake_opendde, monkeypatch
):
    class Model:
        def __init__(self):
            self.requires_grad = True

        def requires_grad_(self, enabled):
            self.requires_grad = enabled
            return self

    class ConstructorRunner:
        def __init__(self, configs):
            self.configs = configs
            self.model = Model()

    inference = sys.modules["runner.inference"]
    inference.InferenceRunner = ConstructorRunner
    original_init = ConstructorRunner.__init__
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: None)

    opendde_kernel.enable(mode="optimal")
    runner = ConstructorRunner(
        SimpleNamespace(
            triangle_attention="torch",
            triangle_multiplicative="torch",
        )
    )

    assert ConstructorRunner.__init__ is not original_init
    assert runner.model.requires_grad is False
    opendde_kernel.disable()
    assert ConstructorRunner.__init__ is original_init


def test_enable_is_idempotent(fake_opendde, monkeypatch):
    # Keep this test independent of whether the checkout has staged release
    # artifacts under ``opendde_kernel/lib``.  The packaged-Exact case has its own
    # explicit test in test_opendde_unified_api.py.
    monkeypatch.setattr(
        "opendde_kernel.ops.exact_attention.exact_attention_available",
        lambda *_args, **_kwargs: False,
    )
    first = opendde_kernel.enable(mode="exact")
    inference_hook = _InferenceRunner.init_model
    second = opendde_kernel.enable(mode="exact")

    assert first == second
    assert _InferenceRunner.init_model is inference_hook
    assert os.environ["LIFERNEL_BACKEND"] == "torch"


def test_fast_mode_preserves_explicit_attention_engine(fake_opendde, monkeypatch):
    monkeypatch.setenv("LIFERNEL_TRAINING_FORWARD_ENGINE", "native")

    opendde_kernel.enable(mode="fast")

    assert os.environ["LIFERNEL_TRAINING_FORWARD_ENGINE"] == "native"
    opendde_kernel.disable()
    assert os.environ["LIFERNEL_TRAINING_FORWARD_ENGINE"] == "native"


def test_enable_false_is_disable(fake_opendde):
    opendde_kernel.enable(mode="fast")
    state = opendde_kernel.enable(False)

    assert not state.enabled


def test_enable_publishes_generic_dpcp_topology(fake_opendde, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    state = opendde_kernel.enable(mode="fast", cp_size=2)

    assert state.cp_size == 2
    assert state.dp_size is None
    assert os.environ["LIFERNEL_CP_SIZE"] == "2"
    assert "LIFERNEL_DP_SIZE" not in os.environ


def test_enable_rejects_inconsistent_explicit_dpcp(fake_opendde, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    with pytest.raises(ValueError, match="must equal WORLD_SIZE"):
        opendde_kernel.enable(mode="fast", dp_size=3, cp_size=2)


def test_enable_can_publish_one_static_workload_plan(fake_opendde, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "160")

    state = opendde_kernel.enable(
        mode="fast",
        workload="training",
        problem_size=768,
        target_global_batch_size=160,
    )

    assert (state.dp_size, state.cp_size) == (40, 4)
    assert state.workload_plan is not None
    assert state.workload_plan.gradient_accumulation_steps == 4
    assert os.environ["LIFERNEL_DP_SIZE"] == "40"
    assert os.environ["LIFERNEL_CP_SIZE"] == "4"
    assert os.environ["LIFERNEL_GRADIENT_ACCUMULATION_STEPS"] == "4"
    assert os.environ["LIFERNEL_PLAN_EVIDENCE"] == "crop<=768/P4"


def test_workload_plan_rejects_explicit_topology_mix(fake_opendde, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    with pytest.raises(ValueError, match="cannot be combined"):
        opendde_kernel.enable(
            workload="training",
            problem_size=544,
            cp_size=2,
        )


def test_enable_selects_bioir_inference_and_cueq_training(
    fake_opendde, monkeypatch
):
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: object())
    state = opendde_kernel.enable(
        mode="fast",
        inference_backend="bioir",
        training_backend="cueq",
    )

    assert state.inference_backend == "bioir"
    assert state.training_backend == "cueq"
    assert os.environ["LIFERNEL_INFERENCE_BACKEND"] == "bioir"
    assert os.environ["LIFERNEL_TRAINING_BACKEND"] == "cueq"
    assert os.environ["LIFERNEL_INFERENCE_FORWARD_ENGINE"] == "bioir"
    assert os.environ["LIFERNEL_BIOIR_MODULE_SCOPE"] == "all"
    assert os.environ["LIFERNEL_BIOIR_COMPONENTS"] == "all"
    assert state.bioir_components == ("all",)


def test_optimal_p1_selects_fastest_current_qualified_task_routes(
    fake_opendde, monkeypatch
):
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: object())

    state = opendde_kernel.enable(mode="optimal")

    assert state.inference_backend == "opendde_kernel"
    assert state.training_backend == "opendde_kernel"
    assert state.profile == "pairformer"
    assert state.optimal_plan is not None
    assert state.optimal_plan.policy == "opendde-dd23-optimal-v3"
    assert os.environ["LIFERNEL_OPTIMAL_INFERENCE_ROUTE"] == (
        "opendde_kernel:pairformer-native+bioir-aux"
    )
    assert os.environ["LIFERNEL_OPENDDE_KERNEL_AUX_BIOIR"] == "1"
    assert os.environ["LIFERNEL_OPTIMAL_TRAINING_ROUTE"] == (
        "opendde_kernel:pairformer-native-p1"
    )


def test_optimal_p1_fails_closed_without_optional_backends(
    fake_opendde, monkeypatch
):
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: None)

    state = opendde_kernel.enable(mode="optimal")

    assert state.inference_backend == "torch"
    assert state.training_backend == "torch"
    assert os.environ["LIFERNEL_OPTIMAL_INFERENCE_ROUTE"] == "torch:e2e"
    assert os.environ["LIFERNEL_OPTIMAL_TRAINING_ROUTE"] == "torch:e2e"


def test_optimal_cp_preserves_lifernel_sharding_route(fake_opendde, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: object())

    state = opendde_kernel.enable(mode="optimal", cp_size=4)

    assert state.inference_backend == "opendde_kernel"
    assert state.training_backend == "opendde_kernel"
    assert state.profile == "pairformer"
    assert state.fallback_backend == "cueq"
    assert os.environ["LIFERNEL_OPTIMAL_INFERENCE_ROUTE"] == (
        "opendde_kernel:pairformer+cp"
    )


def test_optimal_rejects_manual_backend_selection(fake_opendde):
    with pytest.raises(ValueError, match="owns backend/profile selection"):
        opendde_kernel.enable(mode="optimal", inference_backend="bioir")


def test_enable_selects_native_lifernel_without_optional_dependencies(
    fake_opendde, monkeypatch
):
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: None)
    state = opendde_kernel.enable(
        mode="fast",
        inference_backend="opendde_kernel",
        training_backend="opendde_kernel",
    )

    assert state.inference_backend == "opendde_kernel"
    assert state.training_backend == "opendde_kernel"
    assert os.environ["LIFERNEL_INFERENCE_BACKEND"] == "opendde_kernel"
    assert os.environ["LIFERNEL_TRAINING_BACKEND"] == "opendde_kernel"
    assert os.environ["LIFERNEL_INFERENCE_FORWARD_ENGINE"] == "two-pass"
    assert os.environ["LIFERNEL_TRAINING_FORWARD_ENGINE"] == "two-pass"
    assert os.environ["LIFERNEL_COMPUTE_ENGINE"] == "opendde_kernel-two-pass"


def test_pairformer_profile_routes_other_supported_ops_to_cueq(
    fake_opendde, monkeypatch
):
    monkeypatch.setattr(
        "opendde_kernel.activation.find_spec",
        lambda name: object() if name == "cuequivariance_torch" else None,
    )

    state = opendde_kernel.enable(profile="pairformer")

    assert state.inference_backend == "opendde_kernel"
    assert state.training_backend == "opendde_kernel"
    assert state.profile == "pairformer"
    assert state.fallback_backend == "cueq"
    assert state.bioir_components == ("all",)
    assert os.environ["LIFERNEL_COMPONENT_PROFILE"] == "pairformer"
    assert os.environ["LIFERNEL_PAIRFORMER_BACKEND"] == "opendde_kernel"
    assert os.environ["LIFERNEL_FALLBACK_BACKEND"] == "cueq"


def test_pairformer_profile_falls_back_to_torch_without_cueq(
    fake_opendde, monkeypatch
):
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: None)

    state = opendde_kernel.enable(profile="pairformer")

    assert state.fallback_backend == "torch"
    assert os.environ["LIFERNEL_FALLBACK_BACKEND"] == "torch"


def test_pairformer_profile_allows_independent_task_backends(
    fake_opendde, monkeypatch
):
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: object())

    state = opendde_kernel.enable(
        profile="pairformer",
        inference_backend="bioir",
        training_backend="opendde_kernel",
    )

    assert state.inference_backend == "bioir"
    assert state.training_backend == "opendde_kernel"
    assert state.profile == "pairformer"
    assert state.fallback_backend == "cueq"
    assert os.environ["LIFERNEL_INFERENCE_FORWARD_ENGINE"] == "bioir"
    assert os.environ["LIFERNEL_TRAINING_FORWARD_ENGINE"] == "two-pass"


def test_lifernel_task_backend_defaults_to_pairformer_profile(
    fake_opendde, monkeypatch
):
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: None)

    state = opendde_kernel.enable(
        inference_backend="cueq",
        training_backend="opendde_kernel",
        check_dependencies=False,
    )

    assert state.profile == "pairformer"
    assert state.fallback_backend == "torch"


def test_enable_accepts_structural_bioir_components(fake_opendde, monkeypatch):
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: object())
    state = opendde_kernel.enable(
        inference_backend="bioir",
        training_backend="cueq",
        bioir_components="pairformer,msa,template",
    )
    assert state.bioir_components == ("msa", "pairformer", "template")
    assert os.environ["LIFERNEL_BIOIR_COMPONENTS"] == "msa,pairformer,template"


def test_enable_rejects_unknown_bioir_component(fake_opendde, monkeypatch):
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: object())
    with pytest.raises(ValueError, match="unsupported names"):
        opendde_kernel.enable(
            inference_backend="bioir",
            bioir_components="pairformer,magic",
        )


def test_enable_rejects_bioir_training(fake_opendde):
    with pytest.raises(ValueError, match="inference-only"):
        opendde_kernel.enable(training_backend="bioir")


def test_enable_reports_missing_explicit_backend_dependency(
    fake_opendde, monkeypatch
):
    monkeypatch.setattr("opendde_kernel.activation.find_spec", lambda _name: None)
    with pytest.raises(ModuleNotFoundError, match="cuequivariance_torch"):
        opendde_kernel.enable(inference_backend="cueq")


def test_enable_supports_inference_only_opendde(fake_opendde, monkeypatch):
    original_inference = _InferenceRunner.init_model
    monkeypatch.delitem(sys.modules, "runner.train")

    state = opendde_kernel.enable(mode="fast")

    assert state.enabled
    assert _InferenceRunner.init_model is not original_inference
    opendde_kernel.disable()
    assert _InferenceRunner.init_model is original_inference


def test_enable_keeps_inference_when_training_optional_dependency_is_missing(
    fake_opendde, monkeypatch
):
    from opendde_kernel.integrations import opendde_train_runner

    original_inference = _InferenceRunner.init_model

    def missing_training_dependency():
        error = ModuleNotFoundError("No module named 'polars'")
        error.name = "polars"
        raise error

    monkeypatch.setattr(
        opendde_train_runner,
        "install_training_runner_hook",
        missing_training_dependency,
    )

    state = opendde_kernel.enable(mode="fast")

    assert state.enabled
    assert _InferenceRunner.init_model is not original_inference
    opendde_kernel.disable()
    assert _InferenceRunner.init_model is original_inference


def test_invalid_mode_has_no_side_effect(fake_opendde):
    with pytest.raises(ValueError, match="mode"):
        opendde_kernel.enable(mode="approximate")
    assert not opendde_kernel.activation_state().enabled


def test_missing_opendde_error_is_actionable_and_rolls_back(monkeypatch):
    from opendde_kernel.integrations import opendde_runner, opendde_train_runner

    monkeypatch.setattr(opendde_runner, "install_runner_hook", lambda: False)
    monkeypatch.setattr(
        opendde_train_runner, "install_training_runner_hook", lambda: False
    )

    with pytest.raises(ModuleNotFoundError, match="does not need to be imported"):
        opendde_kernel.enable(inference_backend="torch")

    assert not opendde_kernel.activation_state().enabled
    assert "LIFERNEL_ENABLE" not in os.environ


def test_failed_training_hook_rolls_back_inference_hook(fake_opendde, monkeypatch):
    original_inference = _InferenceRunner.init_model
    monkeypatch.delattr(_AF3Trainer, "run")

    with pytest.raises(AttributeError):
        opendde_kernel.enable(mode="fast")

    assert _InferenceRunner.init_model is original_inference
    assert not opendde_kernel.activation_state().enabled
