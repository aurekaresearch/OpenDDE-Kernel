from __future__ import annotations

import torch

from opendde_kernel.ops.triangle_bias_boundary import triangle_bias_with_normalized


def _reference(source, norm_weight, norm_bias, projection_weight, eps):
    normalized = torch.nn.functional.layer_norm(
        source,
        (source.shape[-1],),
        norm_weight,
        norm_bias,
        eps,
    )
    projected = torch.nn.functional.linear(normalized, projection_weight)
    return normalized, projected.movedim(-1, -3).contiguous().unsqueeze(-4)


def test_triangle_bias_boundary_matches_torch_forward_and_backward():
    generator = torch.Generator().manual_seed(1025)
    source = torch.randn(1, 5, 7, 8, generator=generator, requires_grad=True)
    norm_weight = torch.randn(8, generator=generator, requires_grad=True)
    norm_bias = torch.randn(8, generator=generator, requires_grad=True)
    projection_weight = torch.randn(3, 8, generator=generator, requires_grad=True)
    inputs = (source, norm_weight, norm_bias, projection_weight)

    expected = _reference(*inputs, 1e-5)
    grad_normalized = torch.randn(expected[0].shape, generator=generator)
    grad_bias = torch.randn(expected[1].shape, generator=generator)
    expected_grads = torch.autograd.grad(
        expected,
        inputs,
        (grad_normalized, grad_bias),
    )

    actual_inputs = tuple(value.detach().clone().requires_grad_(True) for value in inputs)
    actual = triangle_bias_with_normalized(*actual_inputs, 1e-5)
    actual_grads = torch.autograd.grad(
        actual,
        actual_inputs,
        (grad_normalized, grad_bias),
    )

    for actual_value, expected_value in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_value, expected_value, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(
        actual_grads, expected_grads, strict=True
    ):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-6, atol=2e-6)
