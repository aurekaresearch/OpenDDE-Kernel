from __future__ import annotations

from unittest.mock import patch

import torch

from opendde_kernel.backends.bioir import (
    _torch_projected_attention_canonical,
    projected_triangle_attention,
)
from opendde_kernel.execution_mode import explicit_inference_mode
from opendde_kernel.policy import NumericalMode


def _unsupported_head_width_inputs(*, requires_grad: bool):
    torch.manual_seed(17)
    shape = (1, 2, 3, 2, 16)
    q = torch.randn(shape, dtype=torch.float32, requires_grad=requires_grad)
    k = torch.randn(shape, dtype=torch.float32, requires_grad=requires_grad)
    v = torch.randn(shape, dtype=torch.float32, requires_grad=requires_grad)
    mask = torch.ones((1, 2, 3), dtype=torch.float32)
    bias = torch.randn((1, 2, 3, 3), dtype=torch.float32)
    return q, k, v, mask, bias


@torch.no_grad()
def _run_self_hosted_unsupported_shape(monkeypatch, engine: str):
    q, k, v, mask, bias = _unsupported_head_width_inputs(requires_grad=False)
    expected = _torch_projected_attention_canonical(
        q, k, v, mask, bias, 1e9
    )
    monkeypatch.setenv("LIFERNEL_INFERENCE_FORWARD_ENGINE", engine)
    with patch(
        "opendde_kernel.backends.bioir._canonical_inputs",
        return_value=(q, k, v, mask, bias, lambda output: output),
    ), patch(
        "opendde_kernel.backends.bioir._backend",
        side_effect=AssertionError("self-hosted fallback called BioIR"),
    ):
        actual = projected_triangle_attention(
            q,
            k,
            v,
            mask,
            bias,
            1e9,
            numerical_mode=NumericalMode.FAST,
            mask_is_left_aligned=True,
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_self_hosted_training_unsupported_shape_falls_back_to_torch(monkeypatch):
    q, k, v, mask, bias = _unsupported_head_width_inputs(requires_grad=True)
    expected = _torch_projected_attention_canonical(
        q, k, v, mask, bias, 1e9
    )
    monkeypatch.setenv("LIFERNEL_TRAINING_FORWARD_ENGINE", "two-pass")

    with patch(
        "opendde_kernel.backends.bioir._canonical_inputs",
        return_value=(q, k, v, mask, bias, lambda output: output),
    ), patch(
        "opendde_kernel.backends.bioir._backend",
        side_effect=AssertionError("self-hosted fallback called BioIR"),
    ):
        actual = projected_triangle_attention(
            q,
            k,
            v,
            mask,
            bias,
            1e9,
            numerical_mode=NumericalMode.FAST,
            mask_is_left_aligned=True,
        )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    assert all(tensor.grad is not None for tensor in (q, k, v))
    assert all(torch.isfinite(tensor.grad).all() for tensor in (q, k, v))


def test_native_unsupported_shape_falls_back_to_torch(monkeypatch):
    _run_self_hosted_unsupported_shape(monkeypatch, "native")


def test_two_pass_training_without_derivative_falls_back_to_torch(monkeypatch):
    torch.manual_seed(23)
    shape = (1, 2, 3, 2, 32)
    q = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    mask = torch.ones((1, 2, 3), dtype=torch.bfloat16)
    bias = torch.randn((1, 2, 3, 3), dtype=torch.bfloat16)
    expected = _torch_projected_attention_canonical(
        q, k, v, mask, bias, 1e9
    )
    monkeypatch.setenv("LIFERNEL_TRAINING_FORWARD_ENGINE", "two-pass")

    with patch(
        "opendde_kernel.backends.bioir._canonical_inputs",
        return_value=(q, k, v, mask, bias, lambda output: output),
    ), patch(
        "opendde_kernel.ops.flash_pair_bias_backward.flash_pair_bias_available",
        return_value=False,
    ), patch(
        "opendde_kernel.backends.bioir._backend",
        side_effect=AssertionError("missing derivative fell through to BioIR"),
    ):
        actual = projected_triangle_attention(
            q,
            k,
            v,
            mask,
            bias,
            1e9,
            numerical_mode=NumericalMode.FAST,
            mask_is_left_aligned=True,
        )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.float().sum().backward()
    assert all(tensor.grad is not None for tensor in (q, k, v))


def test_self_hosted_inference_uses_inference_engine(monkeypatch):
    q, k, v, mask, bias = _unsupported_head_width_inputs(requires_grad=False)
    monkeypatch.setenv("LIFERNEL_TRAINING_FORWARD_ENGINE", "bioir")
    monkeypatch.setenv("LIFERNEL_INFERENCE_FORWARD_ENGINE", "two-pass")

    with explicit_inference_mode(), patch(
        "opendde_kernel.backends.bioir._canonical_inputs",
        return_value=(q, k, v, mask, bias, lambda output: output),
    ), patch(
        "opendde_kernel.backends.bioir._backend",
        side_effect=AssertionError("inference ignored its self-hosted engine"),
    ):
        actual = projected_triangle_attention(
            q,
            k,
            v,
            mask,
            bias,
            1e9,
            numerical_mode=NumericalMode.FAST,
            mask_is_left_aligned=True,
        )

    expected = _torch_projected_attention_canonical(q, k, v, mask, bias, 1e9)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_frozen_opendde_inference_uses_inference_engine_without_private_context(
    monkeypatch,
):
    q, k, v, mask, bias = _unsupported_head_width_inputs(requires_grad=False)
    monkeypatch.setenv("LIFERNEL_TRAINING_FORWARD_ENGINE", "bioir")
    monkeypatch.setenv("LIFERNEL_INFERENCE_FORWARD_ENGINE", "two-pass")

    with patch(
        "opendde_kernel.backends.bioir._canonical_inputs",
        return_value=(q, k, v, mask, bias, lambda output: output),
    ), patch(
        "opendde_kernel.backends.bioir._backend",
        side_effect=AssertionError("no-grad inference selected the training engine"),
    ):
        actual = projected_triangle_attention(
            q,
            k,
            v,
            mask,
            bias,
            1e9,
            numerical_mode=NumericalMode.FAST,
            mask_is_left_aligned=True,
        )

    expected = _torch_projected_attention_canonical(q, k, v, mask, bias, 1e9)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_public_sm80_route_receives_canonical_inference_contract(monkeypatch):
    shape = (1, 2, 3, 2, 32)
    q = torch.randn(shape, dtype=torch.bfloat16)
    k = torch.randn(shape, dtype=torch.bfloat16)
    v = torch.randn(shape, dtype=torch.bfloat16)
    mask = torch.ones((1, 2, 3), dtype=torch.float32)
    bias = torch.randn((1, 2, 3, 3), dtype=torch.bfloat16)
    sentinel = torch.randn_like(q)
    monkeypatch.setenv("LIFERNEL_INFERENCE_FORWARD_ENGINE", "two-pass")
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER_SM80", "1")

    # CPU tensors have no FlashPairformer member; the member exists on cc 8.0/9.0 devices only
    with explicit_inference_mode(), patch(
        "opendde_kernel.backends.bioir._canonical_inputs",
        return_value=(q, k, v, mask, bias, lambda output: output),
    ), patch(
        "opendde_kernel.ops.flashpairformer_attention.flashpairformer_available",
        return_value=True,
    ), patch(
        "opendde_kernel.ops.flashpairformer_attention.flashpairformer_attention",
        return_value=sentinel,
    ) as flash:
        actual = projected_triangle_attention(
            q,
            k,
            v,
            mask,
            bias,
            1e9,
            numerical_mode=NumericalMode.FAST,
            mask_is_left_aligned=True,
        )

    assert actual is sentinel
    assert flash.call_count == 1
    assert flash.call_args.kwargs["save_backward_state"] is False
    assert flash.call_args.args[3].dtype is torch.bool


@torch.no_grad()
def test_public_sm80_projected_layout_bypasses_bioir_canonical_copy(monkeypatch):
    shape = (2, 2, 3, 32)  # [I,H,S,D]
    q = torch.randn(shape, dtype=torch.bfloat16)
    k = torch.randn(shape, dtype=torch.bfloat16)
    v = torch.randn(shape, dtype=torch.bfloat16)
    mask = torch.ones((2, 3), dtype=torch.float32)
    bias = torch.randn((1, 2, 3, 3), dtype=torch.bfloat16)
    sentinel = torch.randn_like(q)
    monkeypatch.setenv("LIFERNEL_INFERENCE_FORWARD_ENGINE", "two-pass")
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER_SM80", "1")

    with patch(
        "opendde_kernel.backends.bioir._canonical_inputs",
        side_effect=AssertionError("projected route made canonical layout copies"),
    ), patch(
        "opendde_kernel.ops.flashpairformer_attention.flashpairformer_available",
        return_value=True,
    ), patch(
        "opendde_kernel.ops.flashpairformer_attention."
        "flashpairformer_attention_projected",
        return_value=sentinel,
    ) as flash:
        actual = projected_triangle_attention(
            q,
            k,
            v,
            mask,
            bias,
            1e9,
            numerical_mode=NumericalMode.FAST,
            mask_is_left_aligned=True,
        )

    assert actual is sentinel
    flash.assert_called_once_with(q, k, v, mask, bias)


def test_public_sm80_training_fails_closed_without_derivative(monkeypatch):
    shape = (1, 2, 3, 2, 32)
    q = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    mask = torch.ones((1, 2, 3), dtype=torch.float32)
    bias = torch.randn((1, 2, 3, 3), dtype=torch.bfloat16)
    monkeypatch.setenv("LIFERNEL_TRAINING_FORWARD_ENGINE", "two-pass")
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER_SM80", "1")

    with patch(
        "opendde_kernel.backends.bioir._canonical_inputs",
        return_value=(q, k, v, mask, bias, lambda output: output),
    ), patch(
        "opendde_kernel.ops.flash_pair_bias_backward.flash_pair_bias_available",
        return_value=False,
    ), patch(
        "opendde_kernel.ops.flashpairformer_attention.flashpairformer_attention"
    ) as flash, patch(
        "opendde_kernel.backends.bioir._backend",
        side_effect=AssertionError("missing derivative fell through to BioIR"),
    ):
        actual = projected_triangle_attention(
            q,
            k,
            v,
            mask,
            bias,
            1e9,
            numerical_mode=NumericalMode.FAST,
            mask_is_left_aligned=True,
        )

    assert flash.call_count == 0
    expected = _torch_projected_attention_canonical(q, k, v, mask, bias, 1e9)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_projected_route_skips_flashpairformer_without_a_member(monkeypatch):
    # Same unsupported-width inputs as the self-hosted fallback test: with the FlashPairformer switch on but no member for
    # the device, the bridge must not be called and the call must still resolve (here: the Torch canonical reference).
    q, k, v, mask, bias = _unsupported_head_width_inputs(requires_grad=False)
    expected = _torch_projected_attention_canonical(q, k, v, mask, bias, 1e9)
    monkeypatch.setenv("LIFERNEL_INFERENCE_FORWARD_ENGINE", "two-pass")
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER_SM80", "1")
    with patch(
        "opendde_kernel.backends.bioir._canonical_inputs",
        return_value=(q, k, v, mask, bias, lambda output: output),
    ), patch(
        "opendde_kernel.ops.flashpairformer_attention.flashpairformer_available",
        return_value=False,
    ), patch(
        "opendde_kernel.ops.flashpairformer_attention.flashpairformer_attention",
        side_effect=AssertionError("no member, yet the FlashPairformer bridge was called"),
    ), patch(
        "opendde_kernel.ops.flashpairformer_attention.flashpairformer_attention_projected",
        side_effect=AssertionError("no member, yet the projected FlashPairformer bridge was called"),
    ), patch(
        "opendde_kernel.backends.bioir._backend",
        side_effect=AssertionError("self-hosted fallback called BioIR"),
    ):
        actual = projected_triangle_attention(
            q, k, v, mask, bias, 1e9,
            numerical_mode=NumericalMode.FAST,
            mask_is_left_aligned=True,
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
