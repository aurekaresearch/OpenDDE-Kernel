"""Regression tests for the differentiable Ring Triangle bridge."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch

from opendde_kernel.distributed import bioir_ring
from opendde_kernel.execution_mode import explicit_inference_enabled


class _Context:
    def save_for_backward(self, *values):
        self.saved_tensors = values


def test_fast_ending_inner_forward_does_not_reenter_training_bridge():
    """The outer custom Function, not its fused forward, owns backward."""

    x = torch.zeros(2, 1, 4, requires_grad=True)
    mask = torch.ones(2, 1)
    params = tuple(torch.zeros(4, requires_grad=True) for _ in range(8))
    shard = SimpleNamespace(padded_local_size=1)
    execution = SimpleNamespace(shard_spec=shard)
    captured = {}

    def fake_ending(*args, **kwargs):
        captured["inside"] = kwargs.get("_inside_training_bridge")
        captured["explicit_inference"] = explicit_inference_enabled()
        return args[0] + 1

    environment = {
        "LIFERNEL_TRAINING_EXACT_FORWARD": "0",
        "LIFERNEL_TRAINING_TRUE_RING": "0",
        "LIFERNEL_TRAINING_RING_FAST_LOCAL_STARTING": "0",
        "LIFERNEL_TRAINING_RING_FAST_LOCAL_ENDING": "1",
    }
    ctx = _Context()
    with patch.dict(os.environ, environment, clear=False), patch.object(
        bioir_ring,
        "bioir_distributed_triangle_attention_ending_update",
        side_effect=fake_ending,
    ):
        result = bioir_ring._TrainingRingTriangleAttentionMethods.forward(
            ctx,
            x,
            mask,
            *params,
            execution,
            False,
            1e-5,
            1e9,
        )

    assert torch.equal(result, x + 1)
    assert captured == {"inside": True, "explicit_inference": True}
    assert ctx.fast_local_ending is True


def test_fast_ending_can_select_two_pass_core():
    """The training bridge forwards the research core choice explicitly."""

    x = torch.zeros(2, 1, 4, requires_grad=True)
    mask = torch.ones(2, 1)
    params = tuple(torch.zeros(4, requires_grad=True) for _ in range(8))
    execution = SimpleNamespace(shard_spec=SimpleNamespace(padded_local_size=1))
    captured = {}

    def fake_ending(*args, **kwargs):
        captured["backend"] = kwargs.get("local_backend")
        return args[0]

    environment = {
        "LIFERNEL_TRAINING_EXACT_FORWARD": "0",
        "LIFERNEL_TRAINING_TRUE_RING": "0",
        "LIFERNEL_TRAINING_RING_FAST_LOCAL_STARTING": "0",
        "LIFERNEL_TRAINING_RING_FAST_LOCAL_ENDING": "1",
        "LIFERNEL_TRAINING_FORWARD_ENGINE": "two-pass",
    }
    with patch.dict(os.environ, environment, clear=False), patch.object(
        bioir_ring,
        "bioir_distributed_triangle_attention_ending_update",
        side_effect=fake_ending,
    ):
        bioir_ring._TrainingRingTriangleAttentionMethods.forward(
            _Context(), x, mask, *params, execution, False, 1e-5, 1e9
        )

    assert captured == {"backend": "two-pass"}


def test_local_world_one_training_bridge_does_not_call_c10d():
    """The P=1 sentinel is local metadata, not a ProcessGroup instance."""

    x = torch.zeros(2, 2, 4, requires_grad=True)
    mask = torch.ones(2, 2)
    weights = SimpleNamespace(
        **{
            name: torch.zeros(4, requires_grad=True)
            for name in bioir_ring._TRIANGLE_WEIGHT_NAMES
        }
    )
    shard = bioir_ring.PairShardSpec.for_rank(2, 0, 1)
    execution = bioir_ring.ExecutionContext.ring(
        bioir_ring._LOCAL_WORLD_ONE_GROUP, shard
    )

    with patch.object(
        bioir_ring, "_training_exact_forward_enabled", return_value=False
    ), patch(
        "opendde_kernel.reference.triangle_attention.triangle_attention_update_torch",
        side_effect=lambda value, **_: value + 1,
    ), patch(
        "torch.distributed.get_world_size",
        side_effect=AssertionError("local sentinel reached c10d"),
    ), patch(
        "torch.distributed.get_rank",
        side_effect=AssertionError("local sentinel reached c10d"),
    ):
        result = bioir_ring._training_ring_attention_update(
            x,
            mask,
            weights,
            execution,
            starting=True,
            eps=1e-5,
            inf=1e9,
        )

    assert torch.equal(result, x + 1)


def test_fp32_layer_norm_parameter_gradients_match_fp32_autograd():
    """The precision repair must reproduce the FP32 LayerNorm parameter gate."""

    torch.manual_seed(7)
    x = torch.randn(3, 5, 8, dtype=torch.bfloat16)
    grad = torch.randn_like(x)
    weight = torch.randn(8, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(8, dtype=torch.float32, requires_grad=True)
    reference = torch.nn.functional.layer_norm(
        x.float(),
        (8,),
        weight,
        bias,
        eps=1e-5,
    )
    expected_weight, expected_bias = torch.autograd.grad(
        reference,
        (weight, bias),
        grad.float(),
    )

    actual_weight, actual_bias = (
        bioir_ring._layer_norm_parameter_gradients_fp32(x, grad, 1e-5)
    )

    torch.testing.assert_close(actual_weight, expected_weight)
    torch.testing.assert_close(actual_bias, expected_bias)


def test_qkv_gradient_pack_rejects_transposed_key_layout():
    query = torch.empty(192, 4, 384, 32)
    key = torch.empty(192, 4, 32, 384)
    value = torch.empty_like(query)

    assert not bioir_ring._qkv_gradient_pack_shapes_match((query, key, value))
    assert bioir_ring._qkv_gradient_pack_shapes_match((query, query, value))
