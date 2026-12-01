from __future__ import annotations

import copy
import os
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import opendde_kernel.integrations.opendde_train_runner as train_runner
from opendde_kernel.integrations.opendde_train_runner import (
    _apply_static_workload_plan,
    _install_acceptance_trace,
    _install_cueq_cp_parameter_grad_compatibility,
    _install_diffusion_conditioning_row_checkpoint,
    _install_diffusion_pair_transition_checkpoint,
    _install_nonfinite_gradient_guard,
    _install_shape_comp_capacity_path,
    _prepare_training_runner_imports,
    _preserve_process_rng_state,
    _restore_acceptance_trace,
    _restore_candidate_defaults,
    _restore_cueq_cp_parameter_grad_compatibility,
    _restore_diffusion_conditioning_row_checkpoint,
    _restore_diffusion_pair_transition_checkpoint,
    _restore_nonfinite_gradient_guard,
    _restore_shape_comp_capacity_path,
    _set_candidate_defaults,
    prepare_trainer,
    resolve_training_topology,
)


def test_static_workload_plan_updates_opendde_accumulation(monkeypatch):
    configs = SimpleNamespace(iters_to_accumulate=1)
    monkeypatch.setenv("LIFERNEL_GRADIENT_ACCUMULATION_STEPS", "4")

    assert _apply_static_workload_plan(configs) == 4
    assert configs.iters_to_accumulate == 4


def test_training_runner_installs_cueq_alias_before_opendde_import(monkeypatch):
    calls = []
    monkeypatch.setattr(
        train_runner,
        "selected_task_backend",
        lambda task: calls.append(("selected", task)) or "opendde_kernel",
    )
    monkeypatch.setattr(
        train_runner,
        "configure_opendde_component_profile",
        lambda backend: calls.append(("profile", backend)) or "cueq",
    )
    monkeypatch.setattr(
        train_runner,
        "ensure_cueq_legacy_triangle_api",
        lambda: calls.append(("alias", "cueq")),
    )

    _prepare_training_runner_imports()

    assert calls == [
        ("selected", "training"),
        ("profile", "opendde_kernel"),
        ("alias", "cueq"),
    ]


def test_diffusion_conditioning_row_checkpoint_bounds_replay_and_preserves_gradients(
    monkeypatch,
):
    class Conditioning(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.c_z = 4
            self.c_z_pair_diffusion = 3
            self.compress_pair_z = True
            self.layernorm_z_trunk = torch.nn.LayerNorm(4, elementwise_affine=False)
            self.linear_no_bias_z_trunk = torch.nn.Linear(4, 3, bias=False)
            self.relpe = torch.nn.Linear(5, 3, bias=False)
            self.layernorm_z = torch.nn.LayerNorm(6, elementwise_affine=False)
            self.linear_no_bias_z = torch.nn.Linear(6, 3, bias=False)
            self.transition_z1 = torch.nn.Sequential(
                torch.nn.Linear(3, 6), torch.nn.SiLU(), torch.nn.Linear(6, 3)
            )
            self.transition_z2 = torch.nn.Sequential(
                torch.nn.Linear(3, 6), torch.nn.SiLU(), torch.nn.Linear(6, 3)
            )

        def prepare_cache(self, relp_feature, z_trunk, inplace_safe=False):
            z_pair_trunk = self.linear_no_bias_z_trunk(
                self.layernorm_z_trunk(z_trunk)
            )
            relp_projected = self.relpe(relp_feature)
            pair_z = self.linear_no_bias_z(
                self.layernorm_z(torch.cat((z_pair_trunk, relp_projected), dim=-1))
            )
            if inplace_safe:
                pair_z += self.transition_z1(pair_z)
                pair_z += self.transition_z2(pair_z)
            else:
                pair_z = pair_z + self.transition_z1(pair_z)
                pair_z = pair_z + self.transition_z2(pair_z)
            return pair_z

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_conditioning = Conditioning()

    torch.manual_seed(17)
    reference_model = Model().double()
    candidate_model = copy.deepcopy(reference_model)
    relp_reference = torch.randn(2, 9, 7, 5, dtype=torch.float64, requires_grad=True)
    trunk_reference = torch.randn(2, 9, 7, 4, dtype=torch.float64, requires_grad=True)
    relp_candidate = relp_reference.detach().clone().requires_grad_(True)
    trunk_candidate = trunk_reference.detach().clone().requires_grad_(True)

    reference = reference_model.diffusion_conditioning.prepare_cache(
        relp_reference, trunk_reference
    )
    reference.square().sum().backward()

    monkeypatch.setenv("LIFERNEL_CHUNK_DIFFUSION_CONDITIONING", "1")
    monkeypatch.setenv("LIFERNEL_DIFFUSION_CONDITIONING_TILE_BYTES", "4096")
    monkeypatch.setenv("LIFERNEL_DIFFUSION_CONDITIONING_MIN_WORKSET_BYTES", "0")
    trainer = SimpleNamespace(raw_model=candidate_model)
    _install_diffusion_conditioning_row_checkpoint(trainer)
    candidate = candidate_model.diffusion_conditioning.prepare_cache(
        relp_candidate, trunk_candidate
    )
    candidate.square().sum().backward()

    torch.testing.assert_close(candidate, reference, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        relp_candidate.grad, relp_reference.grad, rtol=1e-11, atol=1e-11
    )
    torch.testing.assert_close(
        trunk_candidate.grad, trunk_reference.grad, rtol=1e-11, atol=1e-11
    )
    for candidate_parameter, reference_parameter in zip(
        candidate_model.parameters(), reference_model.parameters(), strict=True
    ):
        torch.testing.assert_close(
            candidate_parameter.grad,
            reference_parameter.grad,
            rtol=1e-11,
            atol=1e-11,
        )

    _restore_diffusion_conditioning_row_checkpoint(trainer)
    assert not hasattr(trainer, "_lifernel_diffusion_conditioning_original")


def test_diffusion_conditioning_wrapper_accepts_latest_prepare_cache_signature(
    monkeypatch,
):
    class Conditioning(torch.nn.Module):
        def prepare_cache(self, relp_feature, z_trunk):
            return relp_feature + z_trunk

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_conditioning = Conditioning()

    model = Model()
    trainer = SimpleNamespace(raw_model=model)
    monkeypatch.setenv("LIFERNEL_CHUNK_DIFFUSION_CONDITIONING", "1")
    monkeypatch.setenv("LIFERNEL_DIFFUSION_CONDITIONING_MIN_WORKSET_BYTES", "1")
    _install_diffusion_conditioning_row_checkpoint(trainer)

    value = torch.randn(2, 3, 4, requires_grad=True)
    observed = model.diffusion_conditioning.prepare_cache(value, value)

    torch.testing.assert_close(observed, value + value)
    _restore_diffusion_conditioning_row_checkpoint(trainer)


def test_diffusion_conditioning_row_checkpoint_handles_parameter_only_gradients(
    monkeypatch,
):
    class Conditioning(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.c_z_pair_diffusion = 4
            self.compress_pair_z = False
            self.relpe = torch.nn.Linear(4, 4, bias=False)
            self.layernorm_z = torch.nn.LayerNorm(8, elementwise_affine=False)
            self.linear_no_bias_z = torch.nn.Linear(8, 4, bias=False)
            self.transition_z1 = torch.nn.Linear(4, 4, bias=False)
            self.transition_z2 = torch.nn.Linear(4, 4, bias=False)

        def prepare_cache(self, relp_feature, z_trunk):
            pair_z = torch.cat((z_trunk, self.relpe(relp_feature)), dim=-1)
            pair_z = self.linear_no_bias_z(self.layernorm_z(pair_z))
            pair_z = pair_z + self.transition_z1(pair_z)
            return pair_z + self.transition_z2(pair_z)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_conditioning = Conditioning()

    torch.manual_seed(23)
    reference_model = Model().double()
    candidate_model = copy.deepcopy(reference_model)
    # This is the stage3-noCP corner case: inputs are constants at this
    # boundary, while the conditioning parameters still require gradients.
    relp = torch.randn(1, 8, 8, 4, dtype=torch.float64)
    trunk = torch.randn(1, 8, 8, 4, dtype=torch.float64)
    reference = reference_model.diffusion_conditioning.prepare_cache(relp, trunk)
    reference.square().sum().backward()

    monkeypatch.setenv("LIFERNEL_CHUNK_DIFFUSION_CONDITIONING", "auto")
    monkeypatch.setenv("LIFERNEL_DIFFUSION_CONDITIONING_TILE_BYTES", "1024")
    monkeypatch.setenv("LIFERNEL_DIFFUSION_CONDITIONING_MIN_WORKSET_BYTES", "0")
    monkeypatch.setenv(
        "LIFERNEL_DIFFUSION_CONDITIONING_AUTO_MIN_WORKSET_BYTES", "0"
    )
    monkeypatch.setenv("LIFERNEL_DIFFUSION_CONDITIONING_AUTO_MIN_ROWS", "1")
    trainer = SimpleNamespace(raw_model=candidate_model)
    _install_diffusion_conditioning_row_checkpoint(trainer)
    candidate = candidate_model.diffusion_conditioning.prepare_cache(relp, trunk)
    candidate.square().sum().backward()

    torch.testing.assert_close(candidate, reference, rtol=1e-12, atol=1e-12)
    for candidate_parameter, reference_parameter in zip(
        candidate_model.parameters(), reference_model.parameters(), strict=True
    ):
        torch.testing.assert_close(
            candidate_parameter.grad,
            reference_parameter.grad,
            rtol=1e-11,
            atol=1e-11,
        )

    _restore_diffusion_conditioning_row_checkpoint(trainer)


def test_diffusion_pair_transition_checkpoint_preserves_values_and_gradients(
    monkeypatch,
):
    class Conditioning(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transition_z1 = torch.nn.Linear(4, 4)
            self.transition_z2 = torch.nn.Linear(4, 4)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_conditioning = Conditioning()

    model = Model()
    trainer = SimpleNamespace(raw_model=model)
    value = torch.randn(3, 4, requires_grad=True)
    reference = model.diffusion_conditioning.transition_z1(value)
    reference.sum().backward()
    reference_gradient = value.grad.clone()
    value.grad = None

    monkeypatch.setenv("LIFERNEL_CHECKPOINT_DIFFUSION_PAIR_TRANSITIONS", "1")
    _install_diffusion_pair_transition_checkpoint(trainer)
    candidate = model.diffusion_conditioning.transition_z1(value)
    candidate.sum().backward()

    torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    torch.testing.assert_close(value.grad, reference_gradient, rtol=0, atol=0)
    _restore_diffusion_pair_transition_checkpoint(trainer)
    assert not hasattr(trainer, "_lifernel_diffusion_transition_originals")


def test_shape_comp_capacity_path_is_large_input_only_and_restores_config(
    monkeypatch,
):
    calls = []

    class Loss:
        def __init__(self):
            self.shape_comp_configs = SimpleNamespace(pair_chunk_size=128)

        def _compute_shape_comp_fields(
            self,
            feat_dict,
            coordinate,
            label_dict=None,
            return_pair_map=True,
        ):
            calls.append(
                (
                    int(feat_dict["token_index"].shape[-1]),
                    self.shape_comp_configs.pair_chunk_size,
                )
            )
            return coordinate.square().sum()

    loss = Loss()
    trainer = SimpleNamespace(loss=loss)
    monkeypatch.setenv("LIFERNEL_SHAPE_COMP_CAPACITY_PATH", "auto")
    monkeypatch.setenv("LIFERNEL_SHAPE_COMP_AUTO_MIN_TOKENS", "16")
    monkeypatch.setenv("LIFERNEL_SHAPE_COMP_PAIR_CHUNK_SIZE", "8")
    _install_shape_comp_capacity_path(trainer)

    small = torch.randn(1, 4, 3, requires_grad=True)
    large = torch.randn(1, 4, 3, requires_grad=True)
    loss._compute_shape_comp_fields(
        {"token_index": torch.arange(15)}, small
    ).backward()
    loss._compute_shape_comp_fields(
        {"token_index": torch.arange(16)}, large
    ).backward()

    assert calls == [(15, 128), (16, 8)]
    assert loss.shape_comp_configs.pair_chunk_size == 128
    assert small.grad is not None
    assert large.grad is not None

    _restore_shape_comp_capacity_path(trainer)
    assert loss._compute_shape_comp_fields.__func__ is Loss._compute_shape_comp_fields


def test_backend_preparation_preserves_sampling_rng_streams():
    random.seed(104)
    np.random.seed(104)
    torch.manual_seed(104)
    expected = (random.random(), np.random.random(), torch.rand(()))

    random.seed(104)
    np.random.seed(104)
    torch.manual_seed(104)
    with _preserve_process_rng_state():
        random.random()
        np.random.random()
        torch.rand(16)

    actual = (random.random(), np.random.random(), torch.rand(()))
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)


def _fake_pairformer_parameter_grad_module():
    def original(full_output, full_input, parameters, full_grad, group):
        return full_input, parameters

    def sharding_enabled(world_size, parameters):
        return world_size > 1 and bool(parameters)

    return SimpleNamespace(
        _canonical_or_cp_sharded_grads=original,
        _shard_parameter_grads_enabled=sharding_enabled,
    )


@pytest.mark.parametrize(
    ("enabled", "cp_size", "dp_size", "expected"),
    [
        (False, 1, 1, (False, 1, 1)),
        (True, 1, 2, (False, 1, 2)),
        (True, 2, 1, (True, 2, 1)),
        (True, 4, 1, (True, 4, 1)),
        (True, 4, 2, (True, 4, 2)),
    ],
)
def test_resolve_training_topology(enabled, cp_size, dp_size, expected):
    trainer = SimpleNamespace(
        foldcp_config=SimpleNamespace(
            enabled=enabled,
            size_cp=cp_size,
            size_dp=dp_size,
        )
    )
    assert resolve_training_topology(trainer) == expected


def test_candidate_defaults_restore_only_launcher_owned_values(monkeypatch):
    trainer = SimpleNamespace()
    monkeypatch.setenv("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", "ending")

    _set_candidate_defaults(trainer)
    assert trainer._lifernel_environment_previous
    assert os.environ["LIFERNEL_BIOIR_ATTENTION_DIRECTIONS"] == "ending"
    assert os.environ["LIFERNEL_BIOIR_BACKWARD_ENGINE"] == "auto"

    _restore_candidate_defaults(trainer)
    assert os.environ["LIFERNEL_BIOIR_ATTENTION_DIRECTIONS"] == "ending"
    assert "LIFERNEL_BIOIR_BACKWARD_ENGINE" not in os.environ


@pytest.mark.parametrize(
    ("cp_enabled", "expected"),
    [(False, "both"), (True, "both")],
)
def test_training_attention_directions_follow_validated_topology(
    monkeypatch, cp_enabled, expected
):
    trainer = SimpleNamespace()
    monkeypatch.delenv("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", raising=False)

    _set_candidate_defaults(trainer, cp_enabled=cp_enabled)
    assert os.environ["LIFERNEL_BIOIR_ATTENTION_DIRECTIONS"] == expected

    _restore_candidate_defaults(trainer)


def test_stage2_defaults_disable_cross_step_backward_prefetch(monkeypatch):
    trainer = SimpleNamespace(_lifernel_stage2_topology=SimpleNamespace(cp_size=2))
    monkeypatch.delenv("FOLDCP_PREFETCH_BACKWARD_INPUT", raising=False)
    monkeypatch.delenv("FOLDCP_SHARD_PARAMETER_GRADS", raising=False)
    monkeypatch.delenv("FOLDCP_ATTN_HEAD_BACKWARD_CHUNK", raising=False)
    monkeypatch.delenv("FOLDCP_ATTN_HEAD_FORWARD_CHUNK", raising=False)
    monkeypatch.delenv("FOLDCP_ATTN_OUTER_BACKWARD_CHUNK", raising=False)
    monkeypatch.delenv("FOLDCP_CANONICAL_CHUNK_ATTN_BACKWARD", raising=False)
    monkeypatch.delenv("FOLDCP_SHARD_ATTN_CORE_BACKWARD", raising=False)

    _set_candidate_defaults(trainer, cp_enabled=True)

    assert os.environ["FOLDCP_PREFETCH_BACKWARD_INPUT"] == "0"
    assert os.environ["FOLDCP_SHARD_PARAMETER_GRADS"] == "0"
    assert os.environ["FOLDCP_ATTN_HEAD_FORWARD_CHUNK"] == "1"
    assert "FOLDCP_ATTN_HEAD_BACKWARD_CHUNK" not in os.environ
    assert "FOLDCP_ATTN_OUTER_BACKWARD_CHUNK" not in os.environ
    assert os.environ["FOLDCP_CANONICAL_CHUNK_ATTN_BACKWARD"] == "0"
    assert os.environ["FOLDCP_SHARD_ATTN_CORE_BACKWARD"] == "1"
    _restore_candidate_defaults(trainer)
    assert "FOLDCP_PREFETCH_BACKWARD_INPUT" not in os.environ
    assert "FOLDCP_SHARD_PARAMETER_GRADS" not in os.environ
    assert "FOLDCP_ATTN_HEAD_BACKWARD_CHUNK" not in os.environ
    assert "FOLDCP_ATTN_HEAD_FORWARD_CHUNK" not in os.environ
    assert "FOLDCP_ATTN_OUTER_BACKWARD_CHUNK" not in os.environ
    assert "FOLDCP_CANONICAL_CHUNK_ATTN_BACKWARD" not in os.environ
    assert "FOLDCP_SHARD_ATTN_CORE_BACKWARD" not in os.environ


def test_cp_candidate_defaults_do_not_enable_channel_major_layernorm(monkeypatch):
    trainer = SimpleNamespace()
    monkeypatch.setenv("LIFERNEL_UNIFIED_API", "1")
    monkeypatch.setenv("LIFERNEL_RESOLVED_MODE", "fast")
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_FAST_CHANNEL_MAJOR_LAYERNORM", raising=False
    )

    _set_candidate_defaults(trainer, cp_enabled=True)

    assert "LIFERNEL_OPENDDE_FAST_CHANNEL_MAJOR_LAYERNORM" not in os.environ
    _restore_candidate_defaults(trainer)
    assert "LIFERNEL_BIOIR_ATTENTION_DIRECTIONS" not in os.environ


def test_unified_fast_p1_selects_packaged_native_backward(monkeypatch):
    trainer = SimpleNamespace()
    monkeypatch.setenv("LIFERNEL_UNIFIED_API", "1")
    monkeypatch.setenv("LIFERNEL_RESOLVED_MODE", "fast")
    monkeypatch.setenv("LIFERNEL_FALLBACK_BACKEND", "cueq")
    monkeypatch.delenv("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", raising=False)
    monkeypatch.delenv("LIFERNEL_BIOIR_BACKWARD_ENGINE", raising=False)
    monkeypatch.delenv("LIFERNEL_FAST_TWO_PASS", raising=False)
    monkeypatch.delenv("LIFERNEL_OPENDDE_FAST_PACKED_TRIMUL_BACKWARD", raising=False)
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_FAST_PACKED_PAIR_TRANSITION", raising=False
    )
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_FAST_CHANNEL_MAJOR_LAYERNORM", raising=False
    )

    _set_candidate_defaults(trainer, cp_enabled=False)
    assert os.environ["LIFERNEL_BIOIR_ATTENTION_DIRECTIONS"] == "both"
    assert os.environ["LIFERNEL_BIOIR_BACKWARD_ENGINE"] == "native"
    assert os.environ["LIFERNEL_FAST_TWO_PASS"] == "1"
    assert os.environ["LIFERNEL_OPENDDE_FAST_PACKED_TRIMUL_BACKWARD"] == "1"
    assert os.environ["LIFERNEL_OPENDDE_FAST_PACKED_PAIR_TRANSITION"] == "1"
    assert "LIFERNEL_OPENDDE_FAST_CHANNEL_MAJOR_LAYERNORM" not in os.environ

    _restore_candidate_defaults(trainer)
    assert "LIFERNEL_BIOIR_BACKWARD_ENGINE" not in os.environ
    assert "LIFERNEL_FAST_TWO_PASS" not in os.environ
    assert "LIFERNEL_OPENDDE_FAST_PACKED_TRIMUL_BACKWARD" not in os.environ
    assert "LIFERNEL_OPENDDE_FAST_PACKED_PAIR_TRANSITION" not in os.environ
    assert "LIFERNEL_OPENDDE_FAST_CHANNEL_MAJOR_LAYERNORM" not in os.environ


def test_unified_fast_cp_selects_true_ring(monkeypatch):
    trainer = SimpleNamespace()
    monkeypatch.setenv("LIFERNEL_UNIFIED_API", "1")
    monkeypatch.setenv("LIFERNEL_RESOLVED_MODE", "fast")
    monkeypatch.setenv("LIFERNEL_FALLBACK_BACKEND", "cueq")
    monkeypatch.delenv("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", raising=False)
    monkeypatch.delenv("LIFERNEL_TRAINING_TRUE_RING", raising=False)
    monkeypatch.delenv("LIFERNEL_OPENDDE_FAST_LOCAL_PAIR_TRANSITION", raising=False)
    monkeypatch.delenv("FOLDCP_CANONICAL_PAIR_TRANSITION", raising=False)
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_FAST_LOCAL_TRIMUL_PARAMETER_GRADIENTS", raising=False
    )
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_FAST_CANONICAL_PARAMETER_GRADIENTS", raising=False
    )
    monkeypatch.delenv(
        "LIFERNEL_CHECKPOINT_DIFFUSION_PAIR_TRANSITIONS", raising=False
    )
    monkeypatch.delenv("LIFERNEL_CHUNK_DIFFUSION_CONDITIONING", raising=False)
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_AUXILIARY_CAPACITY_PATHS", raising=False
    )
    ring_trimul_defaults = (
        "FOLDCP_EXACT_LOCAL_TRI_MUL_TRAINING",
        "FOLDCP_EXACT_RING_TRI_MUL_CONTRACTION",
        "FOLDCP_RING_TRI_MUL",
        "FOLDCP_RING_TRI_MUL_BACKWARD",
        "FOLDCP_RING_OWNER_WGRAD",
        "FOLDCP_LOCAL_TRI_MUL_EXACT",
        "FOLDCP_EXACT_OWNER_RING_TRAINING",
    )
    for name in ring_trimul_defaults:
        monkeypatch.delenv(name, raising=False)

    _set_candidate_defaults(trainer, cp_enabled=True)
    assert os.environ["LIFERNEL_BIOIR_ATTENTION_DIRECTIONS"] == "both"
    assert os.environ["LIFERNEL_TRAINING_TRUE_RING"] == "1"
    assert os.environ["LIFERNEL_OPENDDE_FAST_LOCAL_PAIR_TRANSITION"] == "1"
    assert os.environ["FOLDCP_CANONICAL_PAIR_TRANSITION"] == "0"
    assert os.environ["LIFERNEL_OPENDDE_FAST_LOCAL_TRIMUL_PARAMETER_GRADIENTS"] == "1"
    assert os.environ["LIFERNEL_OPENDDE_FAST_CANONICAL_PARAMETER_GRADIENTS"] == "1"
    assert "LIFERNEL_CHECKPOINT_DIFFUSION_PAIR_TRANSITIONS" not in os.environ
    assert os.environ["LIFERNEL_CHUNK_DIFFUSION_CONDITIONING"] == "auto"
    for name in ring_trimul_defaults:
        assert os.environ[name] == "1"

    _restore_candidate_defaults(trainer)
    assert "LIFERNEL_TRAINING_TRUE_RING" not in os.environ
    assert "LIFERNEL_OPENDDE_FAST_LOCAL_PAIR_TRANSITION" not in os.environ
    assert "FOLDCP_CANONICAL_PAIR_TRANSITION" not in os.environ
    assert "LIFERNEL_OPENDDE_FAST_LOCAL_TRIMUL_PARAMETER_GRADIENTS" not in os.environ
    assert "LIFERNEL_OPENDDE_FAST_CANONICAL_PARAMETER_GRADIENTS" not in os.environ
    assert "LIFERNEL_CHECKPOINT_DIFFUSION_PAIR_TRANSITIONS" not in os.environ
    assert "LIFERNEL_CHUNK_DIFFUSION_CONDITIONING" not in os.environ
    for name in ring_trimul_defaults:
        assert name not in os.environ


def test_direct_optimal_cp_selects_same_capacity_path(monkeypatch):
    """Direct OpenDDE and unified API launches must resolve identically."""

    trainer = SimpleNamespace()
    monkeypatch.delenv("LIFERNEL_UNIFIED_API", raising=False)
    # The direct compatibility module records this process-wide value even
    # though the explicit task backend below is OpenDDE-Kernel Fast.
    monkeypatch.setenv("LIFERNEL_RESOLVED_MODE", "compatibility")
    monkeypatch.setenv("LIFERNEL_NUMERICAL_MODE", "fast")
    monkeypatch.setenv("LIFERNEL_TRAINING_BACKEND", "opendde_kernel")
    monkeypatch.delenv("LIFERNEL_TRAINING_TRUE_RING", raising=False)
    monkeypatch.delenv("LIFERNEL_CHUNK_DIFFUSION_CONDITIONING", raising=False)

    _set_candidate_defaults(trainer, cp_enabled=True)

    assert os.environ["LIFERNEL_TRAINING_TRUE_RING"] == "1"
    assert os.environ["LIFERNEL_CHUNK_DIFFUSION_CONDITIONING"] == "auto"

    _restore_candidate_defaults(trainer)
    assert "LIFERNEL_TRAINING_TRUE_RING" not in os.environ
    assert "LIFERNEL_CHUNK_DIFFUSION_CONDITIONING" not in os.environ


def test_unified_fast_cp_auxiliary_capacity_paths_are_explicit(monkeypatch):
    trainer = SimpleNamespace()
    monkeypatch.setenv("LIFERNEL_UNIFIED_API", "1")
    monkeypatch.setenv("LIFERNEL_RESOLVED_MODE", "fast")
    monkeypatch.setenv("LIFERNEL_FALLBACK_BACKEND", "cueq")
    monkeypatch.setenv("LIFERNEL_OPENDDE_AUXILIARY_CAPACITY_PATHS", "1")
    monkeypatch.delenv(
        "LIFERNEL_CHECKPOINT_DIFFUSION_PAIR_TRANSITIONS", raising=False
    )
    monkeypatch.delenv("LIFERNEL_CHUNK_DIFFUSION_CONDITIONING", raising=False)

    _set_candidate_defaults(trainer, cp_enabled=True)

    assert os.environ["LIFERNEL_CHECKPOINT_DIFFUSION_PAIR_TRANSITIONS"] == "1"
    assert os.environ["LIFERNEL_CHUNK_DIFFUSION_CONDITIONING"] == "1"
    _restore_candidate_defaults(trainer)


def test_explicit_bioir_training_prepares_p1_local_route(monkeypatch):
    monkeypatch.setenv("LIFERNEL_BACKEND", "bioir")
    calls = []

    def fake_prepare(model, *, adapter, parallel, policy=None):
        calls.append((model, parallel.mode.value, parallel.cp_size))
        return model

    monkeypatch.setattr("opendde_kernel.model_api.prepare", fake_prepare)
    raw_model = SimpleNamespace()
    trainer = SimpleNamespace(
        configs=SimpleNamespace(dtype="bf16"),
        foldcp_config=SimpleNamespace(enabled=False, size_cp=1, size_dp=1),
        raw_model=raw_model,
        print=lambda _message: None,
    )
    prepare_trainer(trainer)
    assert calls == [(raw_model, "single", 1)]
    assert trainer._lifernel_prepared_model is raw_model


def test_task_scoped_lifernel_training_overrides_other_task_legacy_backend(
    monkeypatch,
):
    monkeypatch.setenv("LIFERNEL_BACKEND", "torch")
    monkeypatch.setenv("LIFERNEL_TRAINING_BACKEND", "opendde_kernel")
    monkeypatch.setenv("LIFERNEL_COMPONENT_PROFILE", "pairformer")
    monkeypatch.setenv("LIFERNEL_FALLBACK_BACKEND", "torch")
    calls = []

    def fake_prepare(model, *, adapter, parallel, policy=None):
        calls.append((model, parallel.mode.value, parallel.cp_size))
        return model

    monkeypatch.setattr("opendde_kernel.model_api.prepare", fake_prepare)
    raw_model = SimpleNamespace()
    trainer = SimpleNamespace(
        configs=SimpleNamespace(dtype="bf16"),
        foldcp_config=SimpleNamespace(enabled=False, size_cp=1, size_dp=1),
        raw_model=raw_model,
        print=lambda _message: None,
    )

    prepare_trainer(trainer)

    assert calls == [(raw_model, "single", 1)]


def test_passthrough_training_can_enable_nonfinite_gradient_guard(monkeypatch):
    calls = []
    monkeypatch.setattr(train_runner, "resolve_backend", lambda **_kwargs: None)
    monkeypatch.setattr(
        train_runner,
        "_install_nonfinite_gradient_guard",
        lambda _trainer: calls.append("gradient_guard"),
    )
    trainer = SimpleNamespace(
        configs=SimpleNamespace(dtype="bf16"),
        foldcp_config=SimpleNamespace(enabled=False, size_cp=1, size_dp=1),
        print=lambda _message: None,
    )

    prepare_trainer(trainer)

    assert calls == ["gradient_guard"]


def test_cueq_cp_uses_scoped_parameter_gradient_compatibility(monkeypatch):
    monkeypatch.delenv("FOLDCP_SHARD_PARAMETER_GRADS", raising=False)
    pairformer = _fake_pairformer_parameter_grad_module()
    monkeypatch.setattr(train_runner, "import_module", lambda _name: pairformer)
    messages = []
    trainer = SimpleNamespace(print=messages.append)
    original = pairformer._canonical_or_cp_sharded_grads

    _install_cueq_cp_parameter_grad_compatibility(
        trainer,
        selected_backend="cueq",
        cp_enabled=True,
    )

    assert pairformer._canonical_or_cp_sharded_grads is not original
    assert len(messages) == 1
    assert messages[0].startswith("OpenDDE-Kernel enabled scoped cuEq+CP LayerNorm")
    _restore_cueq_cp_parameter_grad_compatibility(trainer)
    assert pairformer._canonical_or_cp_sharded_grads is original


def test_stage2_lifernel_uses_vendored_parameter_gradient_compatibility(monkeypatch):
    monkeypatch.delenv("FOLDCP_SHARD_PARAMETER_GRADS", raising=False)
    pairformer = _fake_pairformer_parameter_grad_module()
    imported = []

    def fake_import(name):
        imported.append(name)
        return pairformer

    monkeypatch.setattr(train_runner, "import_module", fake_import)
    messages = []
    trainer = SimpleNamespace(
        print=messages.append,
        _lifernel_stage2_topology=SimpleNamespace(cp_size=2),
    )
    original = pairformer._canonical_or_cp_sharded_grads

    _install_cueq_cp_parameter_grad_compatibility(
        trainer,
        selected_backend="opendde_kernel",
        cp_enabled=True,
    )

    assert imported == ["opendde_kernel._vendor.opendde_foldcp.pairformer"]
    assert pairformer._canonical_or_cp_sharded_grads is not original
    assert messages[0].startswith("OpenDDE-Kernel enabled scoped OpenDDE-Kernel Stage2+CP")
    _restore_cueq_cp_parameter_grad_compatibility(trainer)
    assert pairformer._canonical_or_cp_sharded_grads is original


def test_cueq_cp_compatibility_expands_only_coupled_layernorm_peer(monkeypatch):
    monkeypatch.delenv("FOLDCP_SHARD_PARAMETER_GRADS", raising=False)
    pairformer = _fake_pairformer_parameter_grad_module()
    monkeypatch.setattr(train_runner, "import_module", lambda _name: pairformer)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _group: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda _group: 1)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda _value, *, op, group: None
    )
    seen_inputs = []

    def fake_grad(output, inputs, *, grad_outputs):
        seen_inputs.extend(inputs)
        return tuple(torch.ones_like(value) for value in inputs)

    monkeypatch.setattr(torch.autograd, "grad", fake_grad)
    trainer = SimpleNamespace(print=lambda _message: None)
    _install_cueq_cp_parameter_grad_compatibility(
        trainer,
        selected_backend="cueq",
        cp_enabled=True,
    )
    full_input = torch.zeros(2, 4)
    layernorm_weight = torch.zeros(4)
    layernorm_bias = torch.zeros(4)
    matrix = torch.zeros(4, 4)

    input_gradient, parameter_gradients = pairformer._canonical_or_cp_sharded_grads(
        torch.zeros(1),
        full_input,
        (layernorm_weight, layernorm_bias, matrix),
        torch.zeros(1),
        object(),
    )

    assert seen_inputs == [full_input, layernorm_weight, layernorm_bias]
    assert torch.equal(input_gradient, torch.ones_like(full_input))
    assert torch.count_nonzero(parameter_gradients[0]) == 0
    assert torch.equal(parameter_gradients[1], torch.ones_like(layernorm_bias))
    assert torch.count_nonzero(parameter_gradients[2]) == 0


def test_cueq_cp_preserves_explicit_unsharded_parameter_setting(monkeypatch):
    monkeypatch.setenv("FOLDCP_SHARD_PARAMETER_GRADS", "0")
    pairformer = _fake_pairformer_parameter_grad_module()
    monkeypatch.setattr(train_runner, "import_module", lambda _name: pairformer)
    trainer = SimpleNamespace(print=lambda _message: None)
    original = pairformer._canonical_or_cp_sharded_grads

    _install_cueq_cp_parameter_grad_compatibility(
        trainer,
        selected_backend="cueq",
        cp_enabled=True,
    )

    assert pairformer._canonical_or_cp_sharded_grads is original
    assert not hasattr(trainer, "_lifernel_cueq_cp_parameter_grad_module")


def test_cueq_cp_restores_parameter_gradient_setting_after_prepare_error(
    monkeypatch,
):
    monkeypatch.setenv("LIFERNEL_TRAINING_BACKEND", "cueq")
    monkeypatch.delenv("FOLDCP_SHARD_PARAMETER_GRADS", raising=False)
    pairformer = _fake_pairformer_parameter_grad_module()
    original = pairformer._canonical_or_cp_sharded_grads
    original_import_module = train_runner.import_module

    def fake_import_module(name):
        if name == "opendde.distributed.foldcp.pairformer":
            return pairformer
        return original_import_module(name)

    monkeypatch.setattr(train_runner, "import_module", fake_import_module)
    monkeypatch.setattr(
        train_runner,
        "_install_nonfinite_gradient_guard",
        lambda _trainer: (_ for _ in ()).throw(RuntimeError("guard failed")),
    )
    trainer = SimpleNamespace(
        configs=SimpleNamespace(dtype="bf16"),
        foldcp_config=SimpleNamespace(enabled=True, size_cp=2, size_dp=1),
        print=lambda _message: None,
    )

    with pytest.raises(RuntimeError, match="guard failed"):
        prepare_trainer(trainer)

    assert pairformer._canonical_or_cp_sharded_grads is original
    assert not hasattr(trainer, "_lifernel_cueq_cp_parameter_grad_module")


def test_nonfinite_gradient_guard_fails_before_original_update(monkeypatch):
    monkeypatch.setenv("LIFERNEL_FAIL_ON_NONFINITE_GRAD", "1")
    model = torch.nn.Linear(2, 1)
    model.weight.grad = torch.full_like(model.weight, float("nan"))
    calls = []

    class Trainer:
        def __init__(self):
            self.raw_model = model

        def update(self):
            calls.append("update")

        def _run_optimizer_step(self):
            calls.append("step")
            return True

        def print(self, _message):
            pass

    trainer = Trainer()

    _install_nonfinite_gradient_guard(trainer)
    with pytest.raises(FloatingPointError, match="weight"):
        trainer.update()
    assert calls == []

    _restore_nonfinite_gradient_guard(trainer)
    trainer.update()
    assert calls == ["update"]
    assert trainer._run_optimizer_step()
    assert calls == ["update", "step"]


def test_nonfinite_gradient_guard_preserves_update_result(monkeypatch):
    monkeypatch.setenv("LIFERNEL_FAIL_ON_NONFINITE_GRAD", "1")
    model = torch.nn.Linear(2, 1)
    model.weight.grad = torch.zeros_like(model.weight)

    class Trainer:
        def __init__(self):
            self.raw_model = model

        def update(self):
            return torch.tensor(3.0)

        def _run_optimizer_step(self):
            return True

        def print(self, _message):
            pass

    trainer = Trainer()
    _install_nonfinite_gradient_guard(trainer)
    result = trainer.update()
    assert torch.equal(result, torch.tensor(3.0))
    _restore_nonfinite_gradient_guard(trainer)


def test_acceptance_trace_preserves_gradient_norm_return(monkeypatch, tmp_path):
    expected = torch.tensor(3.25)

    class Trainer:
        step = 7

        def __init__(self):
            self.raw_model = torch.nn.Linear(2, 2)
            self.optimizer = torch.optim.AdamW(self.raw_model.parameters())

        def update(self):
            return expected

        def _run_optimizer_step(self):
            return True

    trainer = Trainer()
    monkeypatch.setenv(
        "LIFERNEL_ACCEPTANCE_TRACE_PATH",
        str(tmp_path / "acceptance.jsonl"),
    )
    _install_acceptance_trace(trainer)

    assert trainer.update() is expected

    _restore_acceptance_trace(trainer)
