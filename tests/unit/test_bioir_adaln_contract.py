from types import SimpleNamespace
import ast,inspect,textwrap

import pytest
import torch

from opendde_kernel.integrations.bioir_adaln_contract import (
    atom_adaln_dtype_guard_enabled,
    guard_mixed_dtype_normalize,
    install_atom_adaln_dtype_guard,
)


def test_guard_policy_defaults_safe(monkeypatch):
    monkeypatch.delenv("LIFERNEL_BIOIR_ATOM_ADALN_DTYPE_GUARD", raising=False)
    assert atom_adaln_dtype_guard_enabled()


def test_guard_covers_legacy_cp_cache_not_only_shared_cache():
    from opendde_kernel.integrations.opendde_bioir_modules import install_diffusion_delegate
    tree=ast.parse(textwrap.dedent(inspect.getsource(install_diffusion_delegate)))
    matches=[node for node in ast.walk(tree) if isinstance(node,ast.If)
        and any(isinstance(item,ast.ImportFrom) and item.module=='opendde_kernel.integrations.bioir_adaln_contract'
            for item in node.body)]
    assert len(matches)==1
    condition=ast.unparse(matches[0].test)
    assert 'version(' in condition and '0.2.1' in condition and 'shared_cache' not in condition


@pytest.mark.parametrize("value,expected", [("0", False), ("1", True)])
def test_guard_policy_explicit_override(monkeypatch, value, expected):
    monkeypatch.setenv("LIFERNEL_BIOIR_ATOM_ADALN_DTYPE_GUARD", value)
    assert atom_adaln_dtype_guard_enabled() is expected


def test_guard_policy_rejects_invalid(monkeypatch):
    monkeypatch.setenv("LIFERNEL_BIOIR_ATOM_ADALN_DTYPE_GUARD", "maybe")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        atom_adaln_dtype_guard_enabled()


class Norm:
    def __init__(self):
        self.a_norm = torch.nn.LayerNorm(4, elementwise_affine=False)
        self.kernel_calls = 0

    def normalize(self, a, scale, bias, *args):
        assert a.dtype == scale.dtype == bias.dtype
        self.kernel_calls += 1
        self.last_args = args
        return scale.sigmoid() * self.a_norm(a) + bias

    def _maybe_mask(self, result, mask, excluded):
        if excluded is not None:
            return result.masked_fill(excluded, 0)
        if mask is None:
            return result
        while mask.ndim < result.ndim - 1:
            mask = mask.unsqueeze(-2)
        return result.masked_fill(~mask.unsqueeze(-1).bool(), 0)


def test_mixed_dtypes_skip_only_the_fused_kernel():
    norm = Norm()
    counts = {}
    guard_mixed_dtype_normalize(norm, counts)
    a = torch.arange(12, dtype=torch.float32).view(3, 4)
    scale = a.to(torch.bfloat16)
    bias = torch.ones_like(scale)
    mask = torch.tensor([True, False, True])
    expected = (scale.sigmoid() * norm.a_norm(a) + bias) * mask.unsqueeze(-1)
    assert torch.equal(norm.normalize(a, scale, bias, mask=mask), expected)
    assert norm.kernel_calls == 0
    assert counts == {"torch.float32/torch.bfloat16/torch.bfloat16": 1}
    same = norm.normalize(a, scale.float(), bias.float())
    assert torch.equal(same, scale.float().sigmoid() * norm.a_norm(a) + bias.float())
    assert norm.kernel_calls == 1


def make_delegate():
    norms = [Norm() for _ in range(6)]

    def atom(part):
        attention = SimpleNamespace(
            use_separate_layer_norm=True,
            use_ada_layer_norm=True,
            layer_norm_a_q=part[0],
            layer_norm_a_k=part[1],
        )
        layer = SimpleNamespace(
            pair_bias_attn=attention, transition=SimpleNamespace(adaln=part[2])
        )
        return SimpleNamespace(atom_transformer=SimpleNamespace(layers=[layer]))

    return SimpleNamespace(
        atom_attention_encoder=atom(norms[:3]),
        atom_attention_decoder=atom(norms[3:]),
    ), norms


def test_homogeneous_path_forwards_output_buffer_and_mask_arguments():
    norm = Norm()
    counts = {}
    guard_mixed_dtype_normalize(norm, counts)
    a = torch.zeros(2, 4)
    buffers, mask, excluded = {}, object(), object()
    norm.normalize(a, a, a, buffers=buffers, buffer_key="test", mask=mask, excluded=excluded)
    assert norm.last_args == (buffers, "test", mask, excluded)
    assert counts == {}


def test_mixed_path_keeps_broadcast_sample_axis_and_excluded_mask_semantics():
    norm = Norm()
    guard_mixed_dtype_normalize(norm, {})
    a = torch.arange(48, dtype=torch.float32).view(1, 3, 4, 4)
    scale = torch.zeros(1, 1, 4, 4, dtype=torch.bfloat16)
    bias = torch.ones_like(scale)
    bias[..., 1, :] = float("nan")
    mask = torch.tensor([[True, False, True, True]])
    expected = norm._maybe_mask(scale.sigmoid() * norm.a_norm(a) + bias, mask, None)
    result = norm.normalize(a, scale, bias, mask=mask)
    assert torch.equal(result, expected)
    assert torch.isfinite(result).all()
    excluded = torch.tensor([[[[True], [False], [False], [False]]]])
    bias.zero_()
    expected = norm._maybe_mask(scale.sigmoid() * norm.a_norm(a) + bias, mask, excluded)
    assert torch.equal(norm.normalize(a, scale, bias, mask=mask, excluded=excluded), expected)


def test_install_is_instance_local_with_shared_counts():
    delegate, norms = make_delegate()
    counts = install_atom_adaln_dtype_guard(delegate)
    a = torch.zeros(2, 4)
    for norm in norms:
        norm.normalize(a, a.bfloat16(), a.bfloat16())
    assert counts == {"torch.float32/torch.bfloat16/torch.bfloat16": 6}
    assert "normalize" not in vars(Norm())
    assert all(norm.kernel_calls == 0 for norm in norms)


@pytest.mark.parametrize("missing", ["normalize", "a_norm", "_maybe_mask"])
def test_install_rejects_invalid_late_contract_before_any_mutation(missing):
    delegate, norms = make_delegate()
    setattr(norms[-1], missing, None)
    before = [dict(vars(norm)) for norm in norms]
    with pytest.raises(TypeError, match="normalize contract"):
        install_atom_adaln_dtype_guard(delegate)
    assert all(vars(norm) == snapshot for norm, snapshot in zip(norms, before))


def test_duplicate_norms_rejected_before_any_mutation():
    delegate, norms = make_delegate()
    delegate.atom_attention_decoder.atom_transformer.layers[0].transition.adaln = norms[0]
    with pytest.raises(TypeError, match="distinct"):
        install_atom_adaln_dtype_guard(delegate)
    assert all("normalize" not in vars(norm) for norm in norms)


def test_double_install_rejected_without_replacing_existing_wrappers():
    delegate, norms = make_delegate()
    install_atom_adaln_dtype_guard(delegate)
    before = [norm.normalize for norm in norms]
    with pytest.raises(TypeError, match="normalize contract"):
        install_atom_adaln_dtype_guard(delegate)
    assert all(norm.normalize is wrapper for norm, wrapper in zip(norms, before))
