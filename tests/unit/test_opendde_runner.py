from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from opendde_kernel.integrations import opendde_runner
from opendde_kernel.integrations.opendde_bioir_modules import BioIRModuleStatus
from opendde_kernel.integrations.opendde_runner import (
    _configure_inference_model_boundary,
    _initialize_nocp_inference_process_group,
    _install_inference_diffusion_conditioning_rows,
    _install_inference_time_report,
    _install_nocp_inference_ownership,
    _isolate_nocp_preprocess_output_for_cp_rank,
    configure_lifernel_inference_topology,
    freeze_inference_model,
    register_bioir_exit_report,
    register_nocp_pairformer_exit_report,
    resolve_backend,
)


def test_cp_non_owner_uses_private_preprocess_output(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LIFERNEL_CP_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setattr(
        opendde_runner.sys,
        "argv",
        ["runner", "pred", "-o", "/results/job"],
    )

    _isolate_nocp_preprocess_output_for_cp_rank()

    assert opendde_runner.sys.argv[-1] == (
        "/results/job/.lifernel_cp_scratch/rank2"
    )


def test_cp_owner_preserves_canonical_preprocess_output(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LIFERNEL_CP_SIZE", "4")
    monkeypatch.setenv("RANK", "4")
    monkeypatch.setattr(
        opendde_runner.sys,
        "argv",
        ["runner", "pred", "--out_dir", "/results/job"],
    )

    _isolate_nocp_preprocess_output_for_cp_rank()

    assert opendde_runner.sys.argv[-1] == "/results/job"


def test_inference_time_report_separates_cycle_and_step(monkeypatch):
    messages = []

    class Model:
        N_cycle = 2
        configs = SimpleNamespace(sample_diffusion={"N_step": 5})

        def forward(self):
            return None, None, {"time": {
                    "pairformer": 4.0,
                    "diffusion": 10.0,
                    "confidence": 1.0,
                    "model_forward": 15.0,
                }
            }

    monkeypatch.setenv("LIFERNEL_REPORT_INFERENCE_TIMES", "1")
    model = Model()
    _install_inference_time_report(model, messages.append)

    model.forward()

    payload = json.loads(messages[0].split("=", 1)[1])
    assert payload["pairformer_per_cycle"] == 2.0
    assert payload["diffusion_per_step"] == 2.0
    assert payload["cycles"] == 2
    assert payload["diffusion_steps"] == 5


def test_optimal_bioir_uses_cueq_for_source_fallbacks(monkeypatch):
    monkeypatch.setenv("LIFERNEL_RESOLVED_MODE", "optimal")
    monkeypatch.setattr(
        opendde_runner, "selected_task_backend", lambda task: "bioir"
    )
    monkeypatch.setattr(
        opendde_runner,
        "configure_opendde_component_profile",
        lambda backend: None,
    )
    monkeypatch.setattr(
        opendde_runner.importlib.util,
        "find_spec",
        lambda module: object(),
    )
    monkeypatch.setattr(
        opendde_runner, "ensure_cueq_legacy_triangle_api", lambda: None
    )
    observed = {}

    def configure(configs, selected, fallback):
        observed.update(selected=selected, fallback=fallback)
        return "cuequivariance"

    monkeypatch.setattr(
        opendde_runner, "configure_opendde_task_kernels", configure
    )

    selected, fallback, kernel = _configure_inference_model_boundary(
        SimpleNamespace()
    )

    assert (selected, fallback, kernel) == (
        "bioir",
        "cueq",
        "cuequivariance",
    )
    assert observed == {"selected": "bioir", "fallback": "cueq"}


def test_explicit_bioir_keeps_reference_torch_fallback(monkeypatch):
    monkeypatch.setenv("LIFERNEL_RESOLVED_MODE", "auto")
    monkeypatch.setattr(
        opendde_runner, "selected_task_backend", lambda task: "bioir"
    )
    monkeypatch.setattr(
        opendde_runner,
        "configure_opendde_component_profile",
        lambda backend: None,
    )
    monkeypatch.setattr(
        opendde_runner,
        "configure_opendde_task_kernels",
        lambda configs, selected, fallback: "torch",
    )

    _, fallback, kernel = _configure_inference_model_boundary(SimpleNamespace())

    assert fallback is None
    assert kernel == "torch"


def test_lifernel_inference_keeps_attention_override_and_other_sites_on_fallback(
    monkeypatch,
):
    monkeypatch.setenv(
        "LIFERNEL_UNWRAPPED_AUXILIARY_TRIANGLE_ATTENTION", "torch"
    )
    monkeypatch.setattr(
        opendde_runner, "selected_task_backend", lambda task: "opendde_kernel"
    )
    monkeypatch.setattr(
        opendde_runner,
        "configure_opendde_component_profile",
        lambda backend: "cueq",
    )
    monkeypatch.setattr(
        opendde_runner, "ensure_cueq_legacy_triangle_api", lambda: None
    )
    configs = SimpleNamespace(
        triangle_attention="cuequivariance",
        triangle_multiplicative="cuequivariance",
    )

    selected, fallback, kernel = _configure_inference_model_boundary(configs)

    assert (selected, fallback, kernel) == (
        "opendde_kernel",
        "cueq",
        "cuequivariance",
    )
    assert configs.triangle_attention == "torch"
    assert configs.triangle_multiplicative == "cuequivariance"


def test_lifernel_inference_defaults_auxiliary_attention_to_cueq(monkeypatch):
    monkeypatch.setattr(
        opendde_runner, "selected_task_backend", lambda task: "opendde_kernel"
    )
    monkeypatch.setattr(
        opendde_runner,
        "configure_opendde_component_profile",
        lambda backend: "cueq",
    )
    monkeypatch.setattr(
        opendde_runner, "ensure_cueq_legacy_triangle_api", lambda: None
    )
    configs = SimpleNamespace(
        triangle_attention="torch",
        triangle_multiplicative="torch",
    )

    _configure_inference_model_boundary(configs)

    assert configs.triangle_attention == "cuequivariance"
    assert configs.triangle_multiplicative == "cuequivariance"


def test_single_process_latest_inference_does_not_import_removed_loader(
    monkeypatch,
):
    def fail_import(name):
        raise AssertionError(f"unexpected compatibility import: {name}")

    monkeypatch.setattr(opendde_runner.importlib, "import_module", fail_import)

    _install_nocp_inference_ownership(SimpleNamespace(cp_size=1))


def test_latest_nocp_inference_only_cp_owner_writes(monkeypatch):
    writes = []
    dumper = SimpleNamespace(dump=lambda value: writes.append(value))
    runner = SimpleNamespace(dumper=dumper)

    def missing_loader(name):
        error = ModuleNotFoundError(f"No module named {name!r}")
        error.name = name
        raise error

    monkeypatch.setattr(opendde_runner.importlib, "import_module", missing_loader)

    _install_nocp_inference_ownership(
        SimpleNamespace(cp_size=4, cp_rank=2),
        inference_runner=runner,
    )
    dumper.dump("duplicate")
    assert writes == []

    opendde_runner._restore_nocp_inference_ownership()
    dumper.dump("owner")
    assert writes == ["owner"]


def test_nocp_inference_initializes_nccl_and_exposes_dp_coordinates(monkeypatch):
    torch = pytest.importorskip("torch")
    wrapper = SimpleNamespace(rank=3, world_size=8, local_rank=3)
    initialized = []

    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setenv("LIFERNEL_CP_SIZE", "4")
    monkeypatch.setattr(opendde_runner, "_uses_nocp_opendde", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "set_device",
        lambda rank: initialized.append(("device", rank)),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(
        torch.distributed,
        "init_process_group",
        lambda **kwargs: initialized.append(("init", kwargs["backend"])),
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    original_import = opendde_runner.importlib.import_module
    monkeypatch.setattr(
        opendde_runner.importlib,
        "import_module",
        lambda name: SimpleNamespace(DIST_WRAPPER=wrapper)
        if name == "opendde.utils.distributed"
        else original_import(name),
    )

    _initialize_nocp_inference_process_group()

    assert initialized == [("device", 3), ("init", "nccl")]
    assert (wrapper.rank, wrapper.world_size) == (0, 2)


def test_inference_diffusion_row_tiling_preserves_output(monkeypatch):
    import copy

    torch = pytest.importorskip("torch")

    class Conditioning(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.c_z_pair_diffusion = 4
            self.compress_pair_z = False
            self.relpe = torch.nn.Linear(3, 4, bias=False)
            self.layernorm_z = torch.nn.LayerNorm(8)
            self.linear_no_bias_z = torch.nn.Linear(8, 4, bias=False)
            self.transition_z1 = torch.nn.Linear(4, 4, bias=False)
            self.transition_z2 = torch.nn.Linear(4, 4, bias=False)

        def _apply_pair_z_transitions(self, pair_z):
            pair_z = pair_z + self.transition_z1(pair_z)
            return pair_z + self.transition_z2(pair_z)

        def prepare_cache(self, relp_feature, z_trunk, inplace_safe=False):
            del inplace_safe
            pair_z = torch.cat((z_trunk, self.relpe(relp_feature)), dim=-1)
            pair_z = self.linear_no_bias_z(self.layernorm_z(pair_z))
            return self._apply_pair_z_transitions(pair_z)

    class Model(torch.nn.Module):
        def __init__(self, conditioning):
            super().__init__()
            self.diffusion_conditioning = conditioning

    torch.manual_seed(7)
    reference = Model(Conditioning()).eval()
    candidate = copy.deepcopy(reference)
    relp = torch.randn(11, 11, 3)
    z_trunk = torch.randn(11, 11, 4)
    expected = reference.diffusion_conditioning.prepare_cache(relp, z_trunk)

    monkeypatch.setenv("LIFERNEL_INFERENCE_DIFFUSION_CHUNK_THRESHOLD_BYTES", "0")
    monkeypatch.setenv("LIFERNEL_INFERENCE_DIFFUSION_TILE_BYTES", "704")
    _install_inference_diffusion_conditioning_rows(candidate)
    observed = candidate.diffusion_conditioning.prepare_cache(relp, z_trunk)

    assert torch.equal(observed, expected)


def test_inference_diffusion_wrapper_accepts_latest_prepare_cache_signature(
    monkeypatch,
):
    torch = pytest.importorskip("torch")

    class Conditioning(torch.nn.Module):
        c_z_pair_diffusion = 4

        def prepare_cache(self, relp_feature, z_trunk):
            return relp_feature + z_trunk

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_conditioning = Conditioning()

    model = Model()
    monkeypatch.setenv(
        "LIFERNEL_INFERENCE_DIFFUSION_CHUNK_THRESHOLD_BYTES", str(2**30)
    )
    _install_inference_diffusion_conditioning_rows(model)
    value = torch.randn(2, 3, 4)

    assert torch.equal(
        model.diffusion_conditioning.prepare_cache(value, value),
        value + value,
    )


@pytest.mark.parametrize(
    ("cp_enabled", "flash_sm80", "expected_directions", "expected_scope"),
    [
        (False, False, "starting", None),
        (True, False, "starting", "main"),
        (False, True, "both", None),
        (True, True, "both", "main"),
    ],
)
def test_lifernel_inference_topology_defaults(
    monkeypatch, cp_enabled, flash_sm80, expected_directions, expected_scope
):
    monkeypatch.setenv("LIFERNEL_INFERENCE_FORWARD_ENGINE", "two-pass")
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER_SM80", str(int(flash_sm80)))
    monkeypatch.delenv("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", raising=False)
    monkeypatch.delenv("LIFERNEL_BIOIR_MODULE_SCOPE", raising=False)

    configure_lifernel_inference_topology(
        cp_enabled=cp_enabled,
        selected_backend="opendde_kernel",
    )

    assert (
        os.environ["LIFERNEL_BIOIR_ATTENTION_DIRECTIONS"]
        == expected_directions
    )
    if expected_scope is None:
        assert "LIFERNEL_BIOIR_MODULE_SCOPE" not in os.environ
    else:
        assert os.environ["LIFERNEL_BIOIR_MODULE_SCOPE"] == expected_scope
    # The production helper intentionally mutates the process environment;
    # remove values that were absent before this isolated unit test.
    os.environ.pop("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", None)
    os.environ.pop("LIFERNEL_BIOIR_MODULE_SCOPE", None)


def test_lifernel_inference_topology_preserves_explicit_research_override(
    monkeypatch,
):
    monkeypatch.setenv("LIFERNEL_INFERENCE_FORWARD_ENGINE", "two-pass")
    monkeypatch.setenv("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", "both")
    monkeypatch.setenv("LIFERNEL_BIOIR_MODULE_SCOPE", "all")

    configure_lifernel_inference_topology(
        cp_enabled=True,
        selected_backend="opendde_kernel",
    )

    assert os.environ["LIFERNEL_BIOIR_ATTENTION_DIRECTIONS"] == "both"
    assert os.environ["LIFERNEL_BIOIR_MODULE_SCOPE"] == "all"


def test_bioir_inference_topology_is_not_rewritten(monkeypatch):
    monkeypatch.setenv("LIFERNEL_INFERENCE_FORWARD_ENGINE", "bioir")
    monkeypatch.delenv("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", raising=False)

    configure_lifernel_inference_topology(
        cp_enabled=True,
        selected_backend="bioir",
    )

    assert "LIFERNEL_BIOIR_ATTENTION_DIRECTIONS" not in os.environ


@pytest.mark.parametrize(
    ("dtype", "cp_enabled", "requested", "expected"),
    [
        ("fp32", False, "auto", None),
        ("fp32", True, "auto", None),
        ("bf16", False, "auto", None),
        ("bf16", True, "auto", None),
        ("bf16", False, "bioir", "bioir"),
        ("bf16", True, "bioir", "bioir"),
        ("bf16", True, "torch", None),
    ],
)
def test_resolve_backend(dtype, cp_enabled, requested, expected):
    assert (
        resolve_backend(
            dtype=dtype, cp_enabled=cp_enabled, requested=requested
        )
        == expected
    )


def test_explicit_bioir_rejects_unverified_fp32():
    with pytest.raises(ValueError, match="requires OpenDDE --dtype bf16"):
        resolve_backend(dtype="fp32", cp_enabled=True, requested="bioir")


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="must be one of"):
        resolve_backend(dtype="bf16", cp_enabled=True, requested="other")


def test_inference_runner_freezes_parameters_without_changing_values():
    class Model:
        def __init__(self):
            self.value = [1.0, 2.0]
            self.requested = None

        def requires_grad_(self, requested):
            self.requested = requested
            return self

    model = Model()
    value = list(model.value)

    freeze_inference_model(model)

    assert model.requested is False
    assert model.value == value


def test_bioir_exit_report_records_final_calls(monkeypatch):
    callbacks = []
    messages = []
    monkeypatch.setenv("LIFERNEL_REPORT_BIOIR_MODULES", "1")
    monkeypatch.setattr(opendde_runner.atexit, "register", callbacks.append)
    model = type("Model", (), {})()
    model._lifernel_bioir_module_status_v1 = {
        "pairformer_stack": BioIRModuleStatus(
            site="pairformer_stack",
            requested="bioir",
            active="bioir",
            reason="full_pairformer_delegate",
            calls=7,
        )
    }

    register_bioir_exit_report(model, messages.append)

    assert len(callbacks) == 1
    callbacks[0]()
    assert len(messages) == 2
    assert messages[0].startswith("LIFERNEL_BIOIR_MODULE_REPORT=")
    assert '"calls": 7' in messages[0]
    assert messages[1].startswith("LIFERNEL_BIOIR_COVERAGE=")
    assert '"bioir_executed": ["pairformer_stack"]' in messages[1]


def test_bioir_exit_report_can_be_disabled(monkeypatch):
    callbacks = []
    monkeypatch.setenv("LIFERNEL_REPORT_BIOIR_MODULES", "0")
    monkeypatch.setattr(opendde_runner.atexit, "register", callbacks.append)

    register_bioir_exit_report(object())

    assert callbacks == []


def test_bioir_exit_report_is_enabled_by_default(monkeypatch):
    callbacks = []
    monkeypatch.delenv("LIFERNEL_REPORT_BIOIR_MODULES", raising=False)
    monkeypatch.setattr(opendde_runner.atexit, "register", callbacks.append)

    register_bioir_exit_report(object())

    assert len(callbacks) == 1


def test_nocp_pairformer_report_distinguishes_local_install_from_cp_calls(
    monkeypatch,
):
    callbacks = []
    messages = []
    monkeypatch.setattr(opendde_runner.atexit, "register", callbacks.append)
    local = type(
        "LocalAdapter",
        (),
        {
            "_patched": {1: object(), 2: object()},
            "collect_pairformer_cuda_ms": lambda self: setattr(
                self, "pairformer_cuda_ms", [12.5]
            ),
        },
    )()
    adapter = type(
        "NoCPAdapter",
        (),
        {
            "metadata": type(
                "Metadata", (), {"adapter_id": "opendde-nocp-pairformer"}
            )(),
            "calls": 144,
            "stack_calls": 2,
            "auxiliary_attention_dispatch_counts": {"cuequivariance": 3},
            "_local_adapter": local,
        },
    )()
    model = type("Model", (), {})()
    model._lifernel_nocp_pairformer_adapter = adapter

    register_nocp_pairformer_exit_report(model, messages.append)
    callbacks[0]()

    assert len(messages) == 1
    prefix = "LIFERNEL_NOCP_PAIRFORMER_REPORT="
    assert messages[0].startswith(prefix)
    assert json.loads(messages[0].removeprefix(prefix)) == {
        "adapter": "opendde-nocp-pairformer",
        "auxiliary_attention_dispatch": {"cuequivariance": 3},
        "distributed_attention_calls": 144,
        "distributed_stack_calls": 2,
        "flashpairformer_sm80_calls": {"inference": 0, "training": 0, "member": None},
        "flashpairformer_calls": {"inference": 0, "training": 0, "member": None},
        "inference_cp_bypass_calls": 0,
        "inference_cp_bypass_attention_calls": 0,
        "installed_local_modules": 2,
        "layout_resident_trimul": {
            "calls": 0,
            "fallbacks": 0,
            "import_error": None,
            "provider": None,
        },
        "local_pairformer_cuda_ms": [12.5],
        "local_pairformer_stack_calls": 0,
        "local_triangle_attention_calls": {},
    }
