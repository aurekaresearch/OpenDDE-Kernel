from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

import opendde_kernel.integrations.opendde_bioir_pairformer as pairformer_integration
from opendde_kernel.api import (
    opendde_fast_packed_pair_transition_enabled,
    opendde_fast_packed_trimul_backward_enabled,
)
from opendde_kernel.policy import Backend, ExecutionPolicy
from opendde_kernel.integrations.opendde_v1_1_1 import OpenDDEV111Adapter
from opendde_kernel.integrations.opendde_bioir_pairformer import (
    _bioir_training_triangle_attention_residual,
    _ending_sharded_dropout_residual,
    bioir_cp_batch_scope_selected,
    capacity_safe_trimul_enabled,
    opendde_foldcp_environment,
    opendde_fast_canonical_parameter_gradients_enabled,
    opendde_fast_local_pair_transition_enabled,
    opendde_fast_local_trimul_parameter_gradients_enabled,
    opendde_fast_owner_ring_enabled,
    opendde_fast_owner_ring_training,
    opendde_bioir_pairformer_scope,
    opendde_bioir_training_pairformer_scope,
    opendde_parameter_grad_compatibility_enabled,
    opendde_training_parameter_grad_compatibility,
    preallocated_row_gather_enabled,
    selected_bioir_attention_directions,
    selected_exact_attention_directions,
    selected_exact_ending_layout,
    training_row_native_starting_enabled,
)


def test_selected_ring_attention_owns_external_chunk_size(monkeypatch):
    calls = []
    fallback_calls = []
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        pairformer_integration,
        "training_row_native_starting_enabled",
        lambda: False,
    )
    monkeypatch.setattr(
        pairformer_integration,
        "_execution_from_opendde_training",
        lambda group, spec: SimpleNamespace(
            shard_spec=SimpleNamespace(local_size=spec.local_size)
        ),
    )
    monkeypatch.setattr(pairformer_integration, "_weights", lambda module: object())

    def attention(x, mask, weights, **kwargs):
        del mask, weights, kwargs
        calls.append(tuple(x.shape))
        return torch.zeros_like(x)

    monkeypatch.setattr(pairformer_integration, "triangle_attention_update", attention)
    monkeypatch.setattr(
        pairformer_integration,
        "import_module",
        lambda name: SimpleNamespace(
            dropout_add_rowwise=lambda residual, update, probability, training: (
                residual + update
            )
        )
        if name == "opendde.model.modules.fused_ops"
        else None,
    )
    module = SimpleNamespace(layer_norm=SimpleNamespace(eps=1e-5), inf=1e9)
    z_local = torch.zeros((2, 4, 8), dtype=torch.bfloat16)
    mask_local = torch.ones((2, 4), dtype=torch.bfloat16)
    spec = SimpleNamespace(original_size=4, local_size=2)

    output = _bioir_training_triangle_attention_residual(
        module,
        z_local,
        mask_local,
        spec,
        group=object(),
        triangle_attention="torch",
        chunk_size=64,
        dropout=0.0,
        training=False,
        ending=False,
        policy=ExecutionPolicy(backend="bioir", numerical_mode="fast"),
        fallback=lambda *args, **kwargs: fallback_calls.append((args, kwargs)),
    )

    assert output.shape == z_local.shape
    assert calls == [(4, 2, 8)]
    assert fallback_calls == []


def test_ending_sharded_dropout_uses_transposed_row_axis():
    class FusedOps:
        @staticmethod
        def dropout_add_rowwise(residual, update, probability, training):
            if not training or probability == 0.0:
                return residual + update
            shape = list(update.shape)
            shape[-3] = 1
            mask = torch.nn.functional.dropout(
                update.new_ones(shape), p=probability, training=True
            )
            return residual + update * mask

    size = 6
    channels = 3
    world_size = 2
    full_input = torch.arange(
        size * size * channels, dtype=torch.float32
    ).reshape(size, size, channels)
    full_update = torch.linspace(
        -1.0, 1.0, size * size * channels, dtype=torch.float32
    ).reshape(size, size, channels)
    torch.manual_seed(1234)
    expected = FusedOps.dropout_add_rowwise(
        full_input.transpose(-3, -2).contiguous(),
        full_update.transpose(-3, -2).contiguous(),
        0.25,
        True,
    ).transpose(-3, -2).contiguous()

    observed = []
    local_size = size // world_size
    for rank in range(world_size):
        start = rank * local_size
        stop = start + local_size
        execution = SimpleNamespace(
            shard_spec=SimpleNamespace(
                global_size=size,
                start=start,
            )
        )
        column_input = full_input[start:stop].transpose(-3, -2).contiguous()
        column_update = full_update[start:stop].transpose(-3, -2).contiguous()
        # Distributed ranks begin from the same seeded RNG state.
        torch.manual_seed(1234)
        local_column_output = _ending_sharded_dropout_residual(
            column_input,
            column_update,
            execution,
            local_size,
            0.25,
            True,
            FusedOps,
        )
        observed.append(local_column_output.transpose(-3, -2).contiguous())

    assert torch.equal(torch.cat(observed, dim=0), expected)


def test_pairformer_scope_patches_current_foldcp_inference_module(monkeypatch):
    def original(*args, **kwargs):
        return args, kwargs

    def row_gather(*args, **kwargs):
        return args, kwargs

    current = SimpleNamespace(
        _distributed_pairformer_block_pair_ops=original,
        _ring_gather_by_row=row_gather,
    )

    def fake_import(name):
        if name == "opendde.distributed.foldcp_inference.real_pairformer":
            return current
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(pairformer_integration, "import_module", fake_import)
    monkeypatch.setenv("LIFERNEL_OPENDDE_PREALLOCATE_ROW_GATHER", "0")
    policy = ExecutionPolicy(backend="bioir", numerical_mode="fast")

    with opendde_bioir_pairformer_scope(policy):
        assert current._distributed_pairformer_block_pair_ops is not original

    assert current._distributed_pairformer_block_pair_ops is original
    assert current._ring_gather_by_row is row_gather


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("both", frozenset(("starting", "ending"))),
        (" STARTING ", frozenset(("starting",))),
        ("ending", frozenset(("ending",))),
    ],
)
def test_selected_bioir_attention_directions(value, expected):
    assert selected_bioir_attention_directions(value) == expected


def test_selected_bioir_attention_directions_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be one of"):
        selected_bioir_attention_directions("individual-n-special-case")


def test_default_selects_only_the_e2e_qualified_direction(monkeypatch):
    monkeypatch.delenv("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", raising=False)
    assert selected_bioir_attention_directions() == frozenset(("starting",))


def test_training_scope_only_replaces_selected_attention_direction(monkeypatch):
    def original_start(*args, **kwargs):
        return args, kwargs

    def original_end(*args, **kwargs):
        return args, kwargs

    pairformer = SimpleNamespace(
        distributed_triangle_attention_residual=original_start,
        distributed_triangle_attention_end_residual=original_end,
    )
    foldcp_pairformer = SimpleNamespace()
    modules = {
        "opendde.model.modules.pairformer": pairformer,
        "opendde.distributed.foldcp.pairformer": foldcp_pairformer,
    }
    monkeypatch.setattr(
        pairformer_integration,
        "import_module",
        lambda name: modules[name],
    )
    monkeypatch.setenv("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", "starting")
    monkeypatch.setenv("LIFERNEL_OPENDDE_FAST_LOCAL_PAIR_TRANSITION", "0")
    monkeypatch.setenv(
        "LIFERNEL_OPENDDE_FAST_LOCAL_TRIMUL_PARAMETER_GRADIENTS", "0"
    )

    policy = ExecutionPolicy(backend="bioir", numerical_mode="fast")
    with opendde_bioir_training_pairformer_scope(policy):
        assert pairformer.distributed_triangle_attention_residual is not original_start
        assert pairformer.distributed_triangle_attention_end_residual is original_end

    assert pairformer.distributed_triangle_attention_residual is original_start
    assert pairformer.distributed_triangle_attention_end_residual is original_end


def test_training_scope_can_shard_only_named_structural_ending(monkeypatch):
    def original_start(*args, **kwargs):
        return args, kwargs

    def original_end(*args, **kwargs):
        return args, kwargs

    pairformer = SimpleNamespace(
        distributed_triangle_attention_residual=original_start,
        distributed_triangle_attention_end_residual=original_end,
    )
    modules = {
        "opendde.model.modules.pairformer": pairformer,
        "opendde.distributed.foldcp.pairformer": SimpleNamespace(),
    }
    monkeypatch.setattr(
        pairformer_integration, "import_module", lambda name: modules[name]
    )
    monkeypatch.setenv("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", "starting")
    monkeypatch.setenv("LIFERNEL_OPENDDE_FAST_LOCAL_PAIR_TRANSITION", "0")
    monkeypatch.setenv(
        "LIFERNEL_OPENDDE_FAST_LOCAL_TRIMUL_PARAMETER_GRADIENTS", "0"
    )
    structural_end = object()
    main_end = object()

    policy = ExecutionPolicy(backend="bioir", numerical_mode="fast")
    with opendde_bioir_training_pairformer_scope(
        policy,
        sharded_ending_module_ids=frozenset((id(structural_end),)),
    ):
        replacement = pairformer.distributed_triangle_attention_end_residual
        assert replacement is not original_end
        # Non-selected main-trunk ending sites retain the accurate fallback.
        assert replacement(main_end, "sentinel", answer=42) == (
            (main_end, "sentinel"),
            {"answer": 42},
        )

    assert pairformer.distributed_triangle_attention_end_residual is original_end


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("both", frozenset(("starting", "ending"))),
        (" STARTING ", frozenset(("starting",))),
        ("ending", frozenset(("ending",))),
    ],
)
def test_selected_exact_attention_directions(value, expected):
    assert selected_exact_attention_directions(value) == expected


def test_selected_exact_attention_directions_defaults_to_ending(monkeypatch):
    monkeypatch.delenv("LIFERNEL_EXACT_ATTENTION_DIRECTIONS", raising=False)
    assert selected_exact_attention_directions() == frozenset(("ending",))


def test_selected_exact_attention_directions_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be one of"):
        selected_exact_attention_directions("special-n")


@pytest.mark.parametrize(("value", "expected"), [("0", False), (" 1 ", True)])
def test_preallocated_row_gather_switch(value, expected):
    assert preallocated_row_gather_enabled(value) is expected


def test_preallocated_row_gather_switch_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        preallocated_row_gather_enabled("maybe")


def test_preallocated_row_gather_defaults_off(monkeypatch):
    monkeypatch.delenv("LIFERNEL_OPENDDE_PREALLOCATE_ROW_GATHER", raising=False)
    assert preallocated_row_gather_enabled() is False


@pytest.mark.parametrize(("value", "expected"), [("0", False), (" 1 ", True)])
def test_capacity_safe_trimul_switch(value, expected):
    assert capacity_safe_trimul_enabled(value) is expected


def test_capacity_safe_trimul_switch_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        capacity_safe_trimul_enabled("auto")


def test_capacity_safe_trimul_defaults_off(monkeypatch):
    monkeypatch.delenv("LIFERNEL_BIOIR_CAPACITY_SAFE_TRIMUL", raising=False)
    assert capacity_safe_trimul_enabled() is False


def test_capacity_safe_trimul_is_bounded_to_foldcp_call(monkeypatch):
    upstream_key = "OPENDDE_FOLDCP_TRIMUL_ALLOW_DETERMINISTIC_CHANNEL_CHUNK"
    monkeypatch.setenv("LIFERNEL_BIOIR_CAPACITY_SAFE_TRIMUL", "1")
    monkeypatch.delenv(upstream_key, raising=False)
    with opendde_foldcp_environment(SimpleNamespace(cp_size=4)):
        assert os.environ[upstream_key] == "1"
    assert upstream_key not in os.environ


def test_capacity_safe_trimul_preserves_explicit_upstream_value(monkeypatch):
    upstream_key = "OPENDDE_FOLDCP_TRIMUL_ALLOW_DETERMINISTIC_CHANNEL_CHUNK"
    monkeypatch.setenv("LIFERNEL_BIOIR_CAPACITY_SAFE_TRIMUL", "1")
    monkeypatch.setenv(upstream_key, "0")
    with opendde_foldcp_environment(SimpleNamespace(cp_size=2)):
        assert os.environ[upstream_key] == "1"
    assert os.environ[upstream_key] == "0"


@pytest.mark.parametrize(
    ("scope", "canonical_batch", "expected"),
    [
        ("all", True, True),
        ("all", False, True),
        ("trunk", True, True),
        ("trunk", False, False),
        ("main", True, True),
        ("main", False, False),
    ],
)
def test_bioir_cp_batch_scope(scope, canonical_batch, expected):
    assert (
        bioir_cp_batch_scope_selected(
            scope,
            canonical_batch=canonical_batch,
        )
        is expected
    )


def test_bioir_cp_batch_scope_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be all, trunk, or main"):
        bioir_cp_batch_scope_selected("per-n", canonical_batch=True)


@pytest.mark.parametrize(("value", "expected"), [("0", False), (" 1 ", True)])
def test_training_row_native_starting_switch(value, expected):
    assert training_row_native_starting_enabled(value) is expected


def test_training_row_native_starting_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        training_row_native_starting_enabled("auto")


def test_training_row_native_starting_defaults_on(monkeypatch):
    monkeypatch.delenv("LIFERNEL_TRAINING_ROW_NATIVE_STARTING", raising=False)
    assert training_row_native_starting_enabled() is True


@pytest.mark.parametrize(("value", "expected"), [("0", False), (" 1 ", True)])
def test_opendde_parameter_grad_compatibility_switch(value, expected):
    assert opendde_parameter_grad_compatibility_enabled(value) is expected


def test_opendde_parameter_grad_compatibility_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        opendde_parameter_grad_compatibility_enabled("auto")


def test_parameter_grad_compatibility_is_bounded_and_respects_user_value(
    monkeypatch,
):
    key = "FOLDCP_SHARD_PARAMETER_GRADS"
    monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_PARAMETER_GRAD_COMPATIBILITY", raising=False
    )
    with opendde_training_parameter_grad_compatibility():
        assert os.environ[key] == "0"
    assert key not in os.environ

    monkeypatch.setenv(key, "1")
    with opendde_training_parameter_grad_compatibility():
        assert os.environ[key] == "1"
    assert os.environ[key] == "1"


@pytest.mark.parametrize(("value", "expected"), [("0", False), (" 1 ", True)])
def test_fast_owner_ring_switch(value, expected):
    assert opendde_fast_owner_ring_enabled(value) is expected


def test_fast_owner_ring_switch_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        opendde_fast_owner_ring_enabled("auto")


@pytest.mark.parametrize(("value", "expected"), [("0", False), (" 1 ", True)])
def test_fast_local_pair_transition_switch(value, expected):
    assert opendde_fast_local_pair_transition_enabled(value) is expected


def test_fast_local_pair_transition_defaults_off(monkeypatch):
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_FAST_LOCAL_PAIR_TRANSITION", raising=False
    )
    assert opendde_fast_local_pair_transition_enabled() is False


def test_fast_local_pair_transition_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        opendde_fast_local_pair_transition_enabled("auto")


@pytest.mark.parametrize(("value", "expected"), [("0", False), (" 1 ", True)])
def test_fast_local_trimul_parameter_gradients_switch(value, expected):
    assert opendde_fast_local_trimul_parameter_gradients_enabled(value) is expected


def test_fast_local_trimul_parameter_gradients_defaults_off(monkeypatch):
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_FAST_LOCAL_TRIMUL_PARAMETER_GRADIENTS",
        raising=False,
    )
    monkeypatch.delenv(
        "LIFERNEL_RESEARCH_LOCAL_TRIMUL_PARAMETER_GRADIENTS",
        raising=False,
    )
    assert opendde_fast_local_trimul_parameter_gradients_enabled() is False


def test_fast_local_trimul_parameter_gradients_accepts_legacy_research_switch(
    monkeypatch,
):
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_FAST_LOCAL_TRIMUL_PARAMETER_GRADIENTS",
        raising=False,
    )
    monkeypatch.setenv(
        "LIFERNEL_RESEARCH_LOCAL_TRIMUL_PARAMETER_GRADIENTS",
        "1",
    )
    assert opendde_fast_local_trimul_parameter_gradients_enabled() is True


def test_fast_local_trimul_parameter_gradients_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        opendde_fast_local_trimul_parameter_gradients_enabled("auto")


@pytest.mark.parametrize(("value", "expected"), [("0", False), (" 1 ", True)])
def test_fast_canonical_parameter_gradients_switch(value, expected):
    assert opendde_fast_canonical_parameter_gradients_enabled(value) is expected


def test_fast_canonical_parameter_gradients_defaults_off(monkeypatch):
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_FAST_CANONICAL_PARAMETER_GRADIENTS",
        raising=False,
    )
    assert opendde_fast_canonical_parameter_gradients_enabled() is False


def test_fast_canonical_parameter_gradients_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        opendde_fast_canonical_parameter_gradients_enabled("auto")


@pytest.mark.parametrize(("value", "expected"), [("0", False), (" 1 ", True)])
def test_fast_packed_trimul_backward_switch(value, expected):
    assert opendde_fast_packed_trimul_backward_enabled(value) is expected


def test_fast_packed_trimul_backward_defaults_off(monkeypatch):
    monkeypatch.delenv(
        "LIFERNEL_OPENDDE_FAST_PACKED_TRIMUL_BACKWARD",
        raising=False,
    )
    assert opendde_fast_packed_trimul_backward_enabled() is False


def test_fast_packed_trimul_backward_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        opendde_fast_packed_trimul_backward_enabled("auto")


@pytest.mark.parametrize(("value", "expected"), [("0", False), (" 1 ", True)])
def test_fast_packed_pair_transition_switch(value, expected):
    assert opendde_fast_packed_pair_transition_enabled(value) is expected


def test_fast_packed_pair_transition_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be 0 or 1"):
        opendde_fast_packed_pair_transition_enabled("auto")


def test_fast_packed_trimul_backward_selects_lifernel_cuda_trimul(monkeypatch):
    monkeypatch.setenv("LIFERNEL_OPENDDE_FAST_PACKED_TRIMUL_BACKWARD", "1")
    adapter = OpenDDEV111Adapter(
        ExecutionPolicy(backend="bioir", numerical_mode="fast")
    )
    assert adapter.policy.backend is Backend.BIOIR
    assert adapter.trimul_policy.backend is Backend.CUDA


def test_fast_packed_trimul_backward_does_not_change_exact_policy(monkeypatch):
    monkeypatch.setenv("LIFERNEL_OPENDDE_FAST_PACKED_TRIMUL_BACKWARD", "1")
    adapter = OpenDDEV111Adapter(
        ExecutionPolicy(backend="bioir", numerical_mode="compatibility")
    )
    assert adapter.trimul_policy.backend is Backend.BIOIR


def test_pair_transition_contract_is_structural_and_specific():
    transition = SimpleNamespace(
        c_in=384,
        layernorm1=object(),
        linear_no_bias_a=object(),
        linear_no_bias_b=object(),
        linear_no_bias=object(),
    )
    assert OpenDDEV111Adapter._is_pair_transition(transition)
    del transition.linear_no_bias_b
    assert not OpenDDEV111Adapter._is_pair_transition(transition)


def test_fast_owner_ring_environment_is_bounded_and_respects_user_value(
    monkeypatch,
):
    keys = {
        "FOLDCP_EXACT_OWNER_RING_TRAINING": "1",
        "FOLDCP_RING_OWNER_WGRAD": "1",
        "FOLDCP_RING_PRELAUNCH_ACTIVATIONS": "1",
    }
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    policy = ExecutionPolicy(
        backend="bioir", numerical_mode="fast"
    )
    with opendde_fast_owner_ring_training(policy):
        assert {key: os.environ[key] for key in keys} == keys
    assert all(key not in os.environ for key in keys)

    monkeypatch.setenv("FOLDCP_RING_PRELAUNCH_ACTIVATIONS", "0")
    with opendde_fast_owner_ring_training(policy):
        assert os.environ["FOLDCP_RING_PRELAUNCH_ACTIVATIONS"] == "0"
    assert os.environ["FOLDCP_RING_PRELAUNCH_ACTIVATIONS"] == "0"


@pytest.mark.parametrize("value", ["source-launch", " compact "])
def test_selected_exact_ending_layout(value):
    assert selected_exact_ending_layout(value) == value.strip()


def test_selected_exact_ending_layout_defaults_to_source_launch(monkeypatch):
    monkeypatch.delenv("LIFERNEL_EXACT_ENDING_LAYOUT", raising=False)
    assert selected_exact_ending_layout() == "source-launch"


def test_selected_exact_ending_layout_rejects_unknown_value():
    with pytest.raises(ValueError, match="must be source-launch or compact"):
        selected_exact_ending_layout("special-n")
