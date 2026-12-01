"""Real Torch CPU admission/ownership checks; no GPU kernel is launched."""
import types
import pytest
import torch
from opendde_kernel.ops import layout_resident_trimul as target
from opendde_kernel.ops import row_layer_norm as row
OpenFoldLayerNorm = pytest.importorskip("opendde.model.triangular.layers").OpenFoldLayerNorm
TriangleMultiplicationOutgoing = pytest.importorskip(
    "opendde.model.triangular.triangular").TriangleMultiplicationOutgoing


class FakeCuda(torch.Tensor):
    @property
    def is_cuda(self):
        return True


@pytest.fixture
def setup(monkeypatch):
    module = TriangleMultiplicationOutgoing(512, 512).eval()
    module.layer_norm_in = OpenFoldLayerNorm(512)
    module.layer_norm_out = OpenFoldLayerNorm(512)
    # Replacing children after eval() installs new training=True modules.
    # Qualify the actual inference contract rather than weakening its guard.
    module.eval()
    z = torch.zeros(2, 2, 512, dtype=torch.bfloat16).as_subclass(FakeCuda)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args: True)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda *args: torch.bfloat16)
    config = {"A": {"v": 14}, "C": {"v": 9}, "pad": 16, "contract": "cublas"}
    return module, z, config


@pytest.mark.parametrize("case,reason", [
    ("valid", None), ("mask_fp32", "mask"), ("mask_bool", None),
    ("fp32", "input_geometry_dtype"), ("training", "training_or_grad"),
    ("precision", "projection_policy"), ("variant", "kernel_config"),
    ("pad", "kernel_config"), ("eps", "normalization"),
])
def test_known_class_guards_do_not_launch(setup, case, reason):
    module, z, cfg = setup
    mask = None
    if case == "mask_fp32": mask = torch.ones(2, 2)
    if case == "mask_bool": mask = torch.ones(2, 2, dtype=torch.bool)
    if case == "fp32": z = z.float()
    if case == "training": module.train()
    if case == "precision": module.linear_a_p.precision = torch.float32
    if case == "variant": cfg["A"]["v"] = 6
    if case == "pad": cfg["pad"] = 1
    if case == "eps": module.layer_norm_in.eps = 1e-3
    with torch.no_grad():
        assert target._source_math_decline(module, z, mask, torch.bfloat16, cfg) == reason


def test_prepared_row_ownership_is_admitted_but_foreign_norm_is_declined(setup, monkeypatch):
    module, z, cfg = setup
    monkeypatch.setattr(row, "triton", object())
    monkeypatch.setattr(row, "enabled", lambda: True)
    patches = row.install_row_layer_norms(module)
    original = module.layer_norm_in.forward
    try:
        with torch.no_grad():
            assert target._source_math_decline(module, z, None, torch.bfloat16, cfg) is None
            module.layer_norm_in.forward = types.MethodType(lambda self, value: value, module.layer_norm_in)
            assert target._source_math_decline(module, z, None, torch.bfloat16, cfg) == "normalization"
    finally:
        module.layer_norm_in.forward = original
        row.restore_row_layer_norms(patches)
