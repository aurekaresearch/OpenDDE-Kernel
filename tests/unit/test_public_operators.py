"""Model-free public reference contracts, not native GPU qualification."""
from dataclasses import fields

import pytest
import torch

from opendde_kernel import (
    Backend, ExecutionPolicy, TriangleAttentionWeights, TriangleMultiplicationWeights,
    triangle_attention_update, triangle_multiplicative_update,
)


def tensors(kind, dtype=torch.float64, device="cpu"):
    g = torch.Generator(device=device).manual_seed(101)
    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=dtype, device=device) * 0.2
    x = rand(3, 3, 4).requires_grad_()
    if kind == "attention":
        w = TriangleAttentionWeights(torch.ones(4, dtype=dtype, device=device),
            rand(4), rand(2, 4), rand(4, 4), rand(4, 4), rand(4, 4), rand(4, 4), rand(4, 4))
    else:
        w = TriangleMultiplicationWeights(torch.ones(4, dtype=dtype, device=device),
            rand(4), rand(4, 4), rand(4, 4), rand(4, 4), rand(4, 4),
            torch.ones(4, dtype=dtype, device=device), rand(4), rand(4, 4), rand(4, 4))
    return x, w


def call(kind, x, weights, mask=None, reverse=False):
    policy = ExecutionPolicy(backend=Backend.TORCH)
    if kind == "attention":
        return triangle_attention_update(x, mask, weights, starting=not reverse,
                                         save_backward_state=True, policy=policy)
    return triangle_multiplicative_update(x, mask, weights,
        direction="incoming" if reverse else "outgoing", policy=policy)


@pytest.mark.parametrize("kind", ["attention", "multiplication"])
@pytest.mark.parametrize("reverse", [False, True])
def test_public_operator_forward_and_gradient(kind, reverse):
    x, w = tensors(kind)
    mask = x.new_ones(3, 3)
    mask[0, -1] = 0
    f = lambda value: call(kind, value, w, mask, reverse)
    assert torch.autograd.gradcheck(f, (x,), fast_mode=True)
    output = f(x)
    assert output.shape == x.shape and torch.isfinite(output).all()
    output.square().sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("kind", ["attention", "multiplication"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mask_dtype_and_caller_ownership(kind, dtype):
    x, w = tensors(kind, dtype)
    saved = [getattr(w, f.name).clone() for f in fields(w)]
    ones = x.new_ones(3, 3)
    a, b = call(kind, x, w), call(kind, x, w, ones)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert a.dtype == dtype and torch.isfinite(a).all()
    with pytest.raises(ValueError, match="mask"):
        call(kind, x, w, x.new_ones(2, 2))
    for f, original in zip(fields(w), saved):
        torch.testing.assert_close(getattr(w, f.name), original, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["attention", "multiplication"])
def test_non_square_input_rejected(kind):
    x, w = tensors(kind)
    with pytest.raises(ValueError, match="shape"):
        call(kind, x[:2], w)
