"""CPU contracts only. These tests do not launch the Triton member."""
import pytest
import torch
import functools
import types

from opendde_kernel.ops import template_trimul_precision as compat
from opendde_kernel.ops import template_trimul_strict as strict
from test_template_trimul_precision import FakeCuda, Out, In, Norm


class Block64(Out):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.c_z = self.c_hidden = 64
        self._outgoing = True
        self.layer_norm_in = Norm()
        self.layer_norm_out = Norm()
        for norm in (self.layer_norm_in, self.layer_norm_out):
            norm.c_in = (64,)
            norm.weight = torch.nn.Parameter(torch.ones(64))
            norm.bias = torch.nn.Parameter(torch.zeros(64))
        for name in strict._LINEARS:
            layer = torch.nn.Linear(64, 64, bias=False)
            layer.precision = None
            setattr(self, name, layer)
        self.sigmoid = torch.nn.Sigmoid()
        self.original_calls = []

    def _combine_projections(self, a, b):
        raise AssertionError("CPU contract must never perform the candidate operation")


def test_packed_cache_preserves_storage_and_rebuilds_for_version_and_replacement():
    module = Block64().eval()
    member = strict.StrictTemplateTriMulMember(module)
    before = {name: (p.data_ptr(), p.clone()) for name, p in module.named_parameters()}
    packed = member._packed_weights()
    for _ in range(200):
        assert member._packed_weights() is packed
    assert member.builds == 1
    old_parameter = module.linear_a_g.weight
    with torch.no_grad():
        old_parameter.add_(1)
    assert member._packed_weights() is not packed and member.builds == 2
    old_parameter = module.linear_a_g.weight
    module.linear_a_g.weight = torch.nn.Parameter(old_parameter.detach())
    assert old_parameter.data_ptr() == module.linear_a_g.weight.data_ptr()
    member._packed_weights()
    assert member.builds == 3
    assert all(parameter is not old_parameter for parameter in member.parameters)
    assert all(p.data_ptr() == before[name][0] for name, p in module.named_parameters())
    assert all(torch.equal(p, before[name][1]) for name, p in module.named_parameters() if name != "linear_a_g.weight")


@pytest.mark.parametrize("mutation", ["storage", "dtype", "stride", "offset"])
def test_packed_cache_key_covers_storage_metadata_without_version_change(mutation):
    module = Block64().eval()
    member = strict.StrictTemplateTriMulMember(module)
    member._packed_weights()
    parameter = module.linear_a_g.weight
    previous_version = parameter._version
    if mutation == "storage": parameter.data = parameter.detach().clone()
    if mutation == "dtype": parameter.data = parameter.detach().to(torch.bfloat16)
    if mutation == "stride": parameter.data = parameter.detach().t()
    if mutation == "offset": parameter.data = torch.empty(64 * 64 + 1)[1:].view(64, 64)
    assert parameter._version == previous_version
    member._packed_weights()
    assert member.builds == 2


@pytest.fixture
def installed(monkeypatch):
    calls = []
    monkeypatch.setattr(compat, "_consumer_api", lambda: ((Out, In), Norm, lambda z, **kw: calls.append(kw) or z))
    model = torch.nn.Module()
    model.template_embedder = torch.nn.Sequential(Out(), In())
    model.eval()
    return model, calls


def test_explicit_member_dispatches_and_restores_with_original_affine_ownership(installed, monkeypatch):
    model, cueq_calls = installed
    strict_calls = []
    monkeypatch.setattr(strict, "strict_decline_reason", lambda *args: None)
    monkeypatch.setattr(strict.StrictTemplateTriMulMember, "_run_eligible", lambda self, z, mask: strict_calls.append(z) or z)
    status = compat.install_template_trimul_affine_compat(model, member="strict_bf16")
    z = torch.ones(2, 2, 4, dtype=torch.bfloat16).as_subclass(FakeCuda)
    with torch.no_grad():
        assert model.template_embedder[0](z, triangle_multiplicative="cuequivariance") is z
    assert status.calls == status.strict_calls == len(strict_calls) == 1 and not cueq_calls
    assert status.report()["providers"] == {"own_strict_bf16": 1}
    assert compat.install_template_trimul_affine_compat(model, member="strict_bf16") is status
    with pytest.raises(RuntimeError, match="member changed"):
        compat.install_template_trimul_affine_compat(model)
    assert compat.uninstall_template_trimul_affine_compat(model)
    assert all("forward" not in module.__dict__ for module in model.template_embedder)


def test_declined_member_keeps_affine_cueq_not_whole_torch(installed, monkeypatch):
    model, calls = installed
    monkeypatch.setattr(strict, "strict_decline_reason", lambda *args: "mask")
    status = compat.install_template_trimul_affine_compat(model, member="strict_bf16")
    z = torch.ones(2, 2, 4, dtype=torch.bfloat16).as_subclass(FakeCuda)
    with torch.no_grad():
        model.template_embedder[0](z, triangle_multiplicative="cuequivariance")
    assert len(calls) == 1 and not model.template_embedder[0].original_calls
    assert status.strict_calls == 0 and status.strict_fallbacks == {"mask": 1}
    assert status.providers == {"cuequivariance_affine": 1}


def test_default_report_and_invalid_configuration_are_unchanged(installed):
    model, _ = installed
    with pytest.raises(ValueError, match="member"):
        compat.install_template_trimul_affine_compat(model, member="automatic")
    status = compat.install_template_trimul_affine_compat(model)
    assert status.report() == {"installed": 2, "calls": 0, "fallbacks": {}}


@pytest.mark.parametrize("case,expected", [
    ("valid", None), ("training", "training_or_grad"), ("grad", "training_or_grad"),
    ("fp32", "input_layout_dtype"), ("nonsquare", "input_layout_dtype"),
    ("autocast", "autocast"), ("mask_fp32", "mask"), ("mask_stride", "mask"),
    ("precision", "projection"), ("hooks", "forward_hooks"),
])
def test_strict_guard_positive_and_negative_without_launch(monkeypatch, case, expected):
    # This tests admission, not importing/compiling the optional Triton kernel.
    import sys
    epilogue_name = "opendde_kernel.ops.template_trimul_strict_epilogue"
    monkeypatch.setitem(sys.modules, epilogue_name, types.ModuleType(epilogue_name))
    module = Block64().eval()
    z = torch.ones(2, 2, 64, dtype=torch.bfloat16).as_subclass(FakeCuda)
    mask = torch.ones(2, 2, dtype=torch.bfloat16)
    monkeypatch.setattr(strict, "_consumer_types", lambda: (torch.nn.Linear, Norm, Block64, (Block64,)))
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *a: case != "autocast")
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda *a: torch.bfloat16)
    if case == "training": module.train()
    if case == "fp32": z = z.float()
    if case == "nonsquare": z = torch.ones(2, 3, 64, dtype=torch.bfloat16).as_subclass(FakeCuda)
    if case == "mask_fp32": mask = mask.float()
    if case == "mask_stride": mask = mask.t()
    if case == "precision": module.linear_a_g.precision = torch.float32
    if case == "hooks": module.layer_norm_in.register_forward_hook(lambda *a: None)
    with torch.set_grad_enabled(case == "grad"):
        assert strict.strict_decline_reason(module, z, mask) == expected


def test_real_row_installer_identity_allows_known_native_and_rejects_later_wrapper(monkeypatch):
    from opendde_kernel.ops import row_layer_norm as row
    OpenFoldLayerNorm = pytest.importorskip("opendde.model.triangular.layers").OpenFoldLayerNorm

    # Real consumer class and real row installer, with Triton availability
    # forced only to construct the wrapper. No norm forward/GPU is executed.
    model = torch.nn.Sequential(OpenFoldLayerNorm(64)).eval()
    norm = model[0]
    monkeypatch.setattr(row, "triton", object())
    monkeypatch.setattr(row, "enabled", lambda: True)
    patches = row.install_row_layer_norms(model)
    assert len(patches) == 1
    owned = norm.forward
    assert strict._native_norm_forward_owned(norm, OpenFoldLayerNorm)

    @functools.wraps(owned.__func__)
    def foreign(self, *args, **kwargs):
        return owned(*args, **kwargs)

    norm.forward = types.MethodType(foreign, norm)
    assert not strict._native_norm_forward_owned(norm, OpenFoldLayerNorm)
    # An unrelated strict/affine unprepare must not restore row-LN slots.
    assert compat.uninstall_template_trimul_affine_compat(model)
    assert norm.forward.__func__ is foreign
    norm.forward = owned
    assert strict._native_norm_forward_owned(norm, OpenFoldLayerNorm)
    row.restore_row_layer_norms(patches)
    assert "forward" not in norm.__dict__
    assert strict._native_norm_forward_owned(norm, OpenFoldLayerNorm)
