import types

import pytest
import torch

from opendde_kernel.ops import template_trimul_precision as compat


class FakeCuda(torch.Tensor):
    @property
    def is_cuda(self):
        return True


class Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-5
        self.weight = torch.nn.Parameter(torch.linspace(0.9, 1.1, 4))
        self.bias = torch.nn.Parameter(torch.linspace(-0.1, 0.1, 4))


class Out(torch.nn.Module):
    def __init__(self, outgoing=True):
        super().__init__()
        self.c_z = self.c_hidden = 4
        self._outgoing = outgoing
        self.layer_norm_in = Norm()
        self.layer_norm_out = Norm()
        for name in ["linear_a_p", "linear_b_p", "linear_a_g", "linear_b_g", "linear_z", "linear_g"]:
            setattr(self, name, torch.nn.Linear(4, 4, bias=False))
        self.original_calls = []

    def forward(self, z, mask=None, triangle_multiplicative="torch"):
        self.original_calls.append((z, mask, triangle_multiplicative))
        return z


class In(Out):
    def __init__(self):
        super().__init__(False)


@pytest.fixture
def setup(monkeypatch):
    calls = []

    def kernel(z, **kwargs):
        calls.append((z, kwargs))
        return z

    monkeypatch.setattr(compat, "_consumer_api", lambda: ((Out, In), Norm, kernel))
    model = torch.nn.Module()
    model.template_embedder = torch.nn.Sequential(Out(), In())
    model.other = Out()
    model.eval()
    return model, calls


def test_bf16_affine_only_and_kernel_arguments(setup):
    model, calls = setup
    before = {n: (p.data_ptr(), p.detach().clone()) for n, p in model.named_parameters()}
    status = compat.install_template_trimul_affine_compat(model)
    z = torch.randn(2, 2, 4).to(torch.bfloat16).as_subclass(FakeCuda)
    mask = torch.ones(2, 2, dtype=torch.bfloat16)
    with torch.no_grad():
        for m in model.template_embedder:
            assert torch.equal(m(z, mask=mask, triangle_multiplicative="cuequivariance"), z)
    assert status.installed == status.calls == 2 and len(calls) == 2
    for i, (_, kw) in enumerate(calls):
        m = model.template_embedder[i]
        assert kw["direction"] == ("outgoing" if i == 0 else "incoming")
        assert kw["mask"] is mask and kw["eps"] == 1e-5
        for side in ["in", "out"]:
            for attr in ["weight", "bias"]:
                expected = getattr(getattr(m, "layer_norm_" + side), attr).to(torch.bfloat16)
                assert torch.equal(kw[f"norm_{side}_{attr}"], expected)
        assert kw["p_out_weight"] is m.linear_z.weight and kw["g_out_weight"] is m.linear_g.weight
        assert kw["p_in_weight"].dtype == kw["g_in_weight"].dtype == torch.float32
    assert "forward" not in model.other.__dict__
    assert all(p.data_ptr() == before[n][0] and torch.equal(p, before[n][1]) for n, p in model.named_parameters())


@pytest.mark.parametrize("case", ["fp32", "cpu", "selector", "training", "grad", "width", "norm", "eps", "affine"])
def test_declines_preserve_original_dispatch(setup, case):
    model, calls = setup
    m = model.template_embedder[0]
    status = compat.install_template_trimul_affine_compat(model)
    z = torch.ones(2, 2, 4, dtype=torch.bfloat16).as_subclass(FakeCuda)
    selector = "cuequivariance"
    if case == "fp32": z = z.float()
    if case == "cpu": z = z.as_subclass(torch.Tensor)
    if case == "selector": selector = "torch"
    if case == "training": m.train()
    if case == "width": m.c_hidden = 8
    if case == "norm": m.layer_norm_in = torch.nn.LayerNorm(4)
    if case == "eps": m.layer_norm_in.eps = 1e-3
    if case == "affine": m.layer_norm_in.double()
    with torch.set_grad_enabled(case == "grad"):
        assert m(z, triangle_multiplicative=selector) is z
    assert status.calls == 0 and not calls and len(m.original_calls) == 1


def test_absent_mask_matches_consumer_batching(setup):
    model, calls = setup
    compat.install_template_trimul_affine_compat(model)
    z = torch.ones(2, 2, 4, dtype=torch.bfloat16).as_subclass(FakeCuda)
    with torch.no_grad():
        model.template_embedder[0](z, triangle_multiplicative="cuequivariance")
    mask = calls[0][1]["mask"]
    assert mask.shape == (1, 2, 2) and mask.dtype == z.dtype and bool((mask == 1).all())


def test_unknown_and_preexisting_wrappers_are_not_installed(setup):
    model, _ = setup
    class Unknown(Out):
        pass
    model.template_embedder.append(Unknown())
    model.template_embedder[0].forward = lambda *args, **kwargs: None
    status = compat.install_template_trimul_affine_compat(model)
    assert status.installed == 1
    assert "forward" not in model.template_embedder[2].__dict__


def test_uninstall_is_atomic_and_idempotent(setup):
    model, _ = setup
    status = compat.install_template_trimul_affine_compat(model)
    assert compat.install_template_trimul_affine_compat(model) is status
    first, second = model.template_embedder
    owned_first, owned_second = first.forward, second.forward
    later = lambda *a, **kw: None
    second.forward = later
    assert not compat.uninstall_template_trimul_affine_compat(model)
    assert first.forward is owned_first and second.forward is later
    with pytest.raises(RuntimeError, match="ownership"):
        compat.install_template_trimul_affine_compat(model)
    second.forward = owned_second
    assert compat.uninstall_template_trimul_affine_compat(model)
    assert "forward" not in first.__dict__ and "forward" not in second.__dict__
    assert compat.uninstall_template_trimul_affine_compat(model)
