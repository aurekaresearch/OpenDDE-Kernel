import pytest
import torch

from opendde_kernel.reference.triangle_multiplication import (
    triangle_multiplicative_update_torch as trimul,
)
from opendde_kernel.reference import triangle_multiplication as reference


def operands(dtype=torch.float32, grad=False):
    gen = torch.Generator().manual_seed(314)
    def tensor(*shape):
        return torch.randn(shape, generator=gen, dtype=dtype).requires_grad_(grad)
    x = tensor(2, 5, 5, 4)
    args = dict(
        mask=torch.ones(2, 5, 5, dtype=dtype),
        norm_in_weight=tensor(4), norm_in_bias=tensor(4),
        p_a_weight=tensor(6, 4), g_a_weight=tensor(6, 4),
        p_b_weight=tensor(6, 4), g_b_weight=tensor(6, 4),
        norm_out_weight=tensor(6), norm_out_bias=tensor(6),
        p_out_weight=tensor(4, 6), g_out_weight=tensor(4, 4),
    )
    return x, args


@pytest.mark.parametrize("direction", ["incoming", "outgoing"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("inference_mode", [False, True])
def test_inference_preserves_bits_and_caller_storage(direction, dtype, inference_mode):
    x, args = operands(dtype)
    before = {k: v.clone() for k, v in {"x": x, **args}.items()}
    context = torch.inference_mode if inference_mode else torch.no_grad
    with context():
        expected = trimul(x, direction=direction, **args,
                          _sigmoid_multiply_impl=lambda u, g: u * torch.sigmoid(g))
        actual = trimul(x, direction=direction, **args)
    assert torch.equal(actual, expected)
    assert actual.dtype == expected.dtype
    for k, v in {"x": x, **args}.items():
        assert torch.equal(v, before[k])
        assert not torch._C._is_alias_of(actual, v)


@pytest.mark.parametrize("direction", ["incoming", "outgoing"])
def test_training_preserves_forward_and_every_input_gradient(direction):
    x, args = operands(grad=True)
    variables = (x, *(v for v in args.values() if v.requires_grad))
    expected = trimul(x, direction=direction, **args,
                      _sigmoid_multiply_impl=lambda u, g: u * torch.sigmoid(g))
    upstream = torch.linspace(-1, 1, expected.numel()).reshape(expected.shape)
    expected_grads = torch.autograd.grad(expected, variables, upstream)
    actual = trimul(x, direction=direction, **args)
    actual_grads = torch.autograd.grad(actual, variables, upstream)
    assert torch.equal(actual, expected)
    for a, b in zip(actual_grads, expected_grads, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("view", [False, True])
def test_custom_output_storage_is_never_mutated(view):
    x, args = operands()
    owner = torch.randn(2, 5, 5, 8 if view else 4)
    update = owner[..., :4] if view else owner
    before = owner.clone()
    logits = torch.randn_like(update, dtype=torch.float64)
    with torch.no_grad():
        actual = trimul(x, direction="incoming", **args,
                        _output_branches_impl=lambda *a: (update, logits))
    assert torch.equal(owner, before)
    assert actual.dtype == torch.float64
    assert torch.equal(actual, update * torch.sigmoid(logits))
    assert not torch._C._is_alias_of(actual, update)


def test_internal_gate_promotion_preserves_output_dtype(monkeypatch):
    x, args = operands()
    linear = reference._linear
    def promoted(value, weight):
        out = linear(value, weight)
        return out.double() if weight is args["g_out_weight"] else out
    monkeypatch.setattr(reference, "_linear", promoted)
    with torch.no_grad():
        expected = trimul(x, direction="incoming", **args,
                          _sigmoid_multiply_impl=lambda u, g: u * torch.sigmoid(g))
        actual = trimul(x, direction="incoming", **args)
    assert actual.dtype == torch.float64
    assert torch.equal(actual, expected)


def test_fresh_internal_projection_uses_one_owned_multiply(monkeypatch):
    x, args = operands()
    multiply = torch.Tensor.mul_
    calls = []
    def record(value, other):
        assert value._base is None
        assert not torch._C._is_alias_of(value, x)
        calls.append(value.data_ptr())
        return multiply(value, other)
    monkeypatch.setattr(torch.Tensor, "mul_", record)
    with torch.no_grad():
        actual = trimul(x, direction="incoming", **args)
    assert calls == [actual.data_ptr()]


def test_view_guard_preserves_its_owner_even_when_fresh_flag_is_true():
    owner = torch.randn(5, 8)
    update = owner[:, :4]
    gate = torch.rand_like(update)
    before = owner.clone()
    with torch.no_grad():
        actual = reference._gate_projected_update(update, gate, fresh_linear_output=True)
    assert torch.equal(owner, before)
    assert torch.equal(actual, update * gate)
    assert not torch._C._is_alias_of(actual, owner)
