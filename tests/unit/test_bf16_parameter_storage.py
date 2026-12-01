import pytest
import torch

from opendde_kernel.integrations.bf16_parameter_storage import (
    FP32ComputeAdapters,
    convert_all_parameters,
    parameter_fingerprint,
)


def test_all_layers_and_tied_parameters_preserve_values_identity_buffers():
    m = (
        torch.nn.Sequential(torch.nn.Linear(7, 7), torch.nn.LayerNorm(7))
        .double()
        .eval()
    )
    m.register_parameter("tied", m[0].weight)
    m.register_buffer("buffer", torch.tensor([1.001], dtype=torch.float32))
    m.register_parameter(
        "integer", torch.nn.Parameter(torch.tensor([3]), requires_grad=False)
    )
    before = {n: (p, p.detach().clone()) for n, p in m.named_parameters()}
    buffer = m.buffer
    r = convert_all_parameters(m)
    for n, p in m.named_parameters():
        old, value = before[n]
        assert p is old
        assert torch.equal(
            p, value.to(torch.bfloat16) if p.is_floating_point() else value
        )
        if p.is_floating_point():
            assert p.dtype == torch.bfloat16
    assert (
        m.tied is m[0].weight and m.buffer is buffer and m.buffer.dtype == torch.float32
    )
    assert r["after"] == {"torch.bfloat16": 4, "torch.int64": 1}
    assert convert_all_parameters(m)["after"] == r["after"]


def test_training_and_existing_grad_are_rejected():
    m = torch.nn.Linear(3, 3)
    with pytest.raises(ValueError):
        convert_all_parameters(m)
    m.eval()
    m.weight.grad = torch.ones_like(m.weight)
    with pytest.raises(ValueError):
        convert_all_parameters(m)
    assert m.weight.dtype == torch.float32


def test_distinct_storage_alias_rejected_without_partial_conversion():
    m = torch.nn.Module().eval()
    p = torch.nn.Parameter(torch.randn(4))
    m.register_parameter("a", p)
    m.register_parameter("b", torch.nn.Parameter(p.detach()))
    with pytest.raises(ValueError, match="share storage"):
        convert_all_parameters(m)
    assert m.a.dtype == m.b.dtype == torch.float32


def test_fp32_linear_norm_compute_and_restore():
    model = torch.nn.Sequential(torch.nn.Linear(7, 7), torch.nn.LayerNorm(7)).eval()
    convert_all_parameters(model)
    before = parameter_fingerprint(model)
    x = torch.randn(5, 7)
    linear = model[0]
    norm = model[1]
    expected = torch.nn.functional.layer_norm(
        torch.nn.functional.linear(x, linear.weight.float(), linear.bias.float()),
        (7,),
        norm.weight.float(),
        norm.bias.float(),
        norm.eps,
    )
    adapters = FP32ComputeAdapters(model)
    with torch.no_grad():
        assert torch.equal(model(x), expected)
    assert set(adapters.calls) == {"0", "1"}
    assert before == parameter_fingerprint(model)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    adapters.restore()
    assert "forward" not in vars(linear) and "forward" not in vars(norm)


def test_real_openfold_fp32_and_bf16_paths():
    layers = pytest.importorskip("opendde.model.triangular.layers")
    model = torch.nn.Sequential(
        layers.OpenfoldLinear(7, 7), layers.OpenFoldLayerNorm(7)
    ).eval()
    convert_all_parameters(model)
    adapters = FP32ComputeAdapters(model)
    with torch.no_grad():
        x = torch.randn(5, 7)
        y = torch.nn.functional.linear(
            x, model[0].weight.float(), model[0].bias.float()
        )
        expected = torch.nn.functional.layer_norm(
            y, (7,), model[1].weight.float(), model[1].bias.float(), model[1].eps
        )
        assert torch.equal(model(x), expected)
        assert model(x.bfloat16()).dtype == torch.bfloat16
    assert adapters.calls == {"0": 1, "1": 1}
    with pytest.raises(RuntimeError, match="inference-only"):
        model(x)
    adapters.restore()


def test_existing_forward_restored_and_foreign_owner_not_overwritten():
    model = torch.nn.Linear(3, 3).eval()
    convert_all_parameters(model)
    old = model.forward
    model.forward = old
    adapters = FP32ComputeAdapters(model)
    installed = model.forward
    model.forward = lambda x: x
    with pytest.raises(RuntimeError, match="another owner"):
        adapters.restore()
    model.forward = installed
    adapters.restore()
    assert model.forward is old


@pytest.mark.parametrize("class_name", ["Linear", "BiasInitLinear"])
@pytest.mark.parametrize("precision", [None, torch.float32])
def test_real_primitive_linear_fp32_and_precision_keyword(class_name, precision):
    primitives = pytest.importorskip("opendde.model.modules.primitives")
    m = getattr(primitives, class_name)(5, 5, precision=precision).eval()
    convert_all_parameters(m)
    adapters = FP32ComputeAdapters(m)
    x = torch.randn(4, 5)
    expected = torch.nn.functional.linear(x, m.weight.float(), m.bias.float())
    with torch.no_grad():
        assert torch.equal(m(input=x), expected)
        assert torch.equal(m(x), expected)
    assert adapters.calls[""] == 2
    assert all(p.dtype == torch.bfloat16 for p in m.parameters())
    adapters.restore()


@pytest.mark.parametrize("kind", ["linear", "norm"])
def test_torch_input_keyword_contract(kind):
    m = (torch.nn.Linear(5, 5) if kind == "linear" else torch.nn.LayerNorm(5)).eval()
    convert_all_parameters(m)
    adapters = FP32ComputeAdapters(m)
    x = torch.randn(4, 5)
    with torch.no_grad():
        assert torch.equal(m(input=x), m(x))
        with pytest.raises(TypeError):
            m(x, input=x)
    adapters.restore()


def test_unknown_instance_forward_rejected_atomically():
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)).eval()
    model[1].forward = lambda x: x
    with pytest.raises(ValueError, match="unknown instance forward"):
        FP32ComputeAdapters(model)
    assert "forward" not in vars(model[0])


def test_real_confidence_direct_einsum_parameters_and_restore():
    import copy

    confidence = pytest.importorskip("opendde.model.modules.confidence")
    m = confidence.ConfidenceHead(
        n_blocks=0, c_s=8, c_z=8, c_s_inputs=8, max_atoms_per_token=3, b_plddt=5
    ).eval()
    with torch.no_grad():
        m.plddt_weight.normal_()
        m.resolved_weight.normal_()
    convert_all_parameters(m)
    reference = copy.deepcopy(m).float()
    fingerprint = parameter_fingerprint(m)
    adapters = FP32ComputeAdapters(m)
    arguments = {
        "input_feature_dict": {
            "atom_to_token_idx": torch.tensor([0, 0, 1, 2, 2, 3]),
            "atom_to_tokatom_idx": torch.tensor([0, 1, 0, 0, 1, 0]),
        },
        "s_trunk": torch.randn(4, 8),
        "z_pair": torch.randn(4, 4, 8),
        "pair_mask": torch.ones(4, 4),
        "x_pred_rep_coords": torch.randn(4, 3),
        "compute_pae": False,
        "compute_pde": False,
    }
    with torch.no_grad():
        expected = reference.memory_efficient_forward(**arguments)
        actual = m.memory_efficient_forward(**arguments)
    for a, b in zip(actual, expected):
        if a is None:
            assert b is None
        else:
            assert a.dtype == torch.float32 and torch.equal(a, b)
    assert (
        adapters.calls[".plddt_weight"] == 1 and adapters.calls[".resolved_weight"] == 1
    )
    assert parameter_fingerprint(m) == fingerprint
    adapters.restore()
    assert "memory_efficient_forward" not in vars(m)


def test_real_confidence_five_sample_forward_reaches_five_direct_calls():
    confidence = pytest.importorskip("opendde.model.modules.confidence")
    m = confidence.ConfidenceHead(
        n_blocks=0, c_s=8, c_z=8, c_s_inputs=8, max_atoms_per_token=3, b_plddt=5
    ).eval()
    convert_all_parameters(m)
    adapters = FP32ComputeAdapters(m)
    features = {
        "atom_to_token_idx": torch.tensor([0, 0, 1, 2, 2, 3]),
        "atom_to_tokatom_idx": torch.tensor([0, 1, 0, 0, 1, 0]),
        "distogram_rep_atom_mask": torch.tensor([1, 0, 1, 1, 0, 1]),
    }
    with torch.no_grad():
        output = m(
            features,
            torch.randn(4, 8),
            torch.randn(4, 8),
            torch.randn(4, 4, 8),
            torch.ones(4, 4),
            torch.randn(5, 6, 3),
            compute_pae=False,
            compute_pde=False,
        )
    assert output[0].shape == (5, 6, 5) and output[3].shape == (5, 6, 2)
    assert adapters.calls[".plddt_weight"] == adapters.calls[".resolved_weight"] == 5
    assert all(p.dtype == torch.bfloat16 for p in m.parameters())
    adapters.restore()
