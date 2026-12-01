"""Real Torch CPU integration with a kernel stand-in, not CUDA qualification."""
import pytest
import torch

from opendde_kernel import model_api
from opendde_kernel.integrations import AdapterMetadata
from opendde_kernel.ops import template_trimul_precision as compat

OWN = {"LIFERNEL_INFERENCE_BACKEND": "opendde_kernel", "LIFERNEL_COMPONENT_PROFILE": "pairformer",
       "LIFERNEL_MODE": "fast", "LIFERNEL_NUMERICAL_MODE": "fast"}


class FakeCuda(torch.Tensor):
    @property
    def is_cuda(self):
        return True


class Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-5
        self.weight = torch.nn.Parameter(torch.linspace(.9, 1.1, 4))
        self.bias = torch.nn.Parameter(torch.linspace(-.1, .1, 4))


class Out(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c_z = self.c_hidden = 4
        self._outgoing = True
        self.layer_norm_in, self.layer_norm_out = Norm(), Norm()
        for name in ("linear_a_p", "linear_b_p", "linear_a_g", "linear_b_g", "linear_z", "linear_g"):
            setattr(self, name, torch.nn.Linear(4, 4, bias=False))
        self.original_calls = 0

    def forward(self, z, mask=None, triangle_multiplicative="torch"):
        self.original_calls += 1
        return z


class Adapter:
    metadata = AdapterMetadata("template-torch-integration")

    def __init__(self):
        self.restored = 0

    def can_handle(self, model):
        return True

    def prepare(self, model, plan):
        return model

    def restore(self):
        self.restored += 1


def test_prepare_uses_real_helper_then_preserves_runtime_guards_and_storage(monkeypatch):
    calls = []
    monkeypatch.setattr(compat, "_consumer_api", lambda: ((Out,), Norm, lambda z, **kw: (calls.append(kw), z)[1]))
    model = torch.nn.Module()
    model.template_embedder = torch.nn.Sequential(Out())
    model.eval()
    before = {n: (p.data_ptr(), p.detach().clone()) for n, p in model.named_parameters()}
    adapter = Adapter()
    model_api.prepare(model, adapter=adapter, environment=OWN, task="inference")
    binding = model_api.prepared_state(model).template_trimul_precision
    assert binding.owned and binding.status.installed == 1
    z = torch.ones(2, 2, 4, dtype=torch.bfloat16).as_subclass(FakeCuda)
    module = model.template_embedder[0]
    with torch.no_grad():
        assert torch.equal(module(z, triangle_multiplicative="cuequivariance"), z)
        assert module(z.float(), triangle_multiplicative="cuequivariance").dtype == torch.float32
        model.train()
        module(z, triangle_multiplicative="cuequivariance")
        model.eval()
    module(z, triangle_multiplicative="cuequivariance")  # gradients enabled: source path
    assert binding.report()["calls"] == 1 and len(calls) == 1
    assert module.original_calls == 3
    for key in ("norm_in_weight", "norm_in_bias", "norm_out_weight", "norm_out_bias"):
        assert calls[0][key].dtype == torch.bfloat16
    assert calls[0]["p_out_weight"].dtype == torch.float32
    assert all(p.data_ptr() == before[n][0] and torch.equal(p, before[n][1]) for n, p in model.named_parameters())
    owned = module.forward
    module.forward = lambda *a, **kw: None
    with pytest.raises(RuntimeError, match="ownership changed"):
        model_api.unprepare(model)
    assert adapter.restored == 0 and model_api.prepared_state(model) is not None
    module.forward = owned
    model_api.unprepare(model)
    assert adapter.restored == 1 and "forward" not in vars(module)
