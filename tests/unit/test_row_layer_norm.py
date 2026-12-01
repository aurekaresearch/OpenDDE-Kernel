"""CPU contracts of the row LayerNorm: fallback arithmetic, admission rules, the model-level installer."""

from __future__ import annotations

import torch
from opendde_kernel.ops import row_layer_norm as rl


def test_fallback_matches_torch_layer_norm(monkeypatch):
    torch.manual_seed(0)
    x = torch.randn(5, 7, 32).to(torch.bfloat16)
    w = torch.randn(32) * 0.1 + 1
    b = torch.randn(32) * 0.1
    got = rl.layer_norm_rows(x, w, b, 1e-5)
    ref = torch.nn.functional.layer_norm(x, (32,), w.to(torch.bfloat16), b.to(torch.bfloat16), 1e-5)
    assert got.dtype is torch.bfloat16 and torch.equal(got, ref)
    assert rl.STATS["fallbacks"] > 0
    assert not rl.admits(x)                                           # CPU tensors are never admitted
    monkeypatch.setenv("LIFERNEL_FAST_LAYERNORM", "0")
    assert not rl.enabled()


def test_installer_patches_only_layer_norms_and_restores():
    class OpenFoldLayerNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.c_in = (8,)
            self.eps = 1e-5
            self.weight = torch.nn.Parameter(torch.ones(8))
            self.bias = torch.nn.Parameter(torch.zeros(8))

        def forward(self, x):
            return torch.nn.functional.layer_norm(x, self.c_in, self.weight, self.bias, self.eps)

    model = torch.nn.Sequential(torch.nn.Linear(8, 8), OpenFoldLayerNorm(), torch.nn.LayerNorm(8), torch.nn.LayerNorm((4, 8)))
    if rl.triton is None:
        assert rl.install_row_layer_norms(model) == []
        return
    patched = rl.install_row_layer_norms(model)
    assert [type(m).__name__ for m, _, _ in patched] == ["OpenFoldLayerNorm", "LayerNorm"]     # the 2-D LayerNorm is left alone
    x = torch.randn(3, 8)
    assert torch.allclose(model[1](x), torch.nn.functional.layer_norm(x, (8,)))                # small CPU input: the module's own forward
    rl.restore_row_layer_norms(patched)
    assert all("forward" not in m.__dict__ for m, _, _ in patched)


def test_welford_decline_preserves_existing_affine_policy(monkeypatch):
    x = torch.linspace(-2, 2, 31 * 512).reshape(31, 512).bfloat16()
    w = torch.linspace(0.9, 1.1, 512)
    b = torch.linspace(-0.1, 0.1, 512)
    monkeypatch.setenv("LIFERNEL_WELFORD512", "0")
    with torch.no_grad():
        expected = rl.layer_norm_rows(x, w, b, 1e-5)
    monkeypatch.setenv("LIFERNEL_WELFORD512", "1")
    before = rl.STATS["welford_declines"]
    with torch.no_grad():
        got = rl.layer_norm_rows(x, w, b, 1e-5)
    assert torch.equal(got, expected)
    assert rl.STATS["welford_declines"] == before + 1
    assert not rl.welford_admits(x, w, b, 1e-5)
