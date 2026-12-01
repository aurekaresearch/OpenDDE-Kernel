"""CPU contracts of the architecture-aware FlashPairformer member selection (no CUDA needed)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from opendde_kernel.ops import flashpairformer_attention as fpa


def _fake_cuda(monkeypatch, capability, name="fake GPU"):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: name)
    monkeypatch.delenv("LIFERNEL_FLASHPAIRFORMER_MEMBER", raising=False)
    fpa._RESOLVED.clear()
    # the SM80 extension is never built in a CPU test: pretend its loader succeeded
    monkeypatch.setattr(fpa, "_forward_module", lambda: SimpleNamespace(_build=lambda: None, triangle_attention=None))


# the support matrix: A100/A800 -> sm80, H100/H200/H20 -> sm90, RTX PRO Blackwell (12.0) -> sm120, everything else with bf16 tensor cores -> portable Triton
@pytest.mark.parametrize(
    "capability, expected",
    [((8, 0), "sm80"), ((8, 6), "triton"), ((8, 9), "triton"), ((9, 0), "sm90"), ((10, 0), "triton"), ((10, 3), "triton"),
     ((12, 0), "sm120"), ((12, 1), "triton"), ((7, 5), None), ((7, 0), None)],
)
def test_member_follows_compute_capability(monkeypatch, capability, expected):
    _fake_cuda(monkeypatch, capability)
    assert fpa.flashpairformer_member_name() == expected
    assert fpa.flashpairformer_available() is (expected is not None)
    assert fpa.flashpairformer_available("cuda:0") is (expected is not None)
    report = fpa.flashpairformer_member_report()
    assert report["member"] == expected and report["compute_capability"] == f"{capability[0]}.{capability[1]}"
    if expected == "triton":
        assert report["tiles"]["BM"] >= 16


def test_native_build_failure_falls_back_to_triton(monkeypatch):
    _fake_cuda(monkeypatch, (8, 0))

    def broken():
        raise RuntimeError("nvcc not found")

    monkeypatch.setattr(fpa, "_forward_module", broken)
    fpa._RESOLVED.clear()
    name, module = fpa.flashpairformer_member()
    assert name == "triton" and module.__name__ == "opendde_kernel.ops.triattn_triton"
    assert "nvcc not found" in fpa.flashpairformer_member_report()["reason"]



def test_sm120_build_failure_falls_back_to_triton(monkeypatch):
    _fake_cuda(monkeypatch, (12, 0))

    def broken():
        raise RuntimeError("nvcc not found")

    monkeypatch.setattr(fpa, "_forward_module", broken)
    fpa._RESOLVED.clear()
    name, module = fpa.flashpairformer_member()
    assert name == "triton" and module.__name__ == "opendde_kernel.ops.triattn_triton"
    assert "nvcc not found" in fpa.flashpairformer_member_report()["reason"]

def test_forced_member(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER_MEMBER", "triton")
    fpa._RESOLVED.clear()
    assert fpa.flashpairformer_member_name() == "triton"
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER_MEMBER", "sm80")
    fpa._RESOLVED.clear()
    with pytest.raises(RuntimeError, match="built for 8.0 only"):
        fpa.flashpairformer_member_name()


def test_triton_member_tiles_cover_the_matrix(monkeypatch):
    from opendde_kernel.ops import triattn_triton

    for cc in [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1), (11, 0)]:
        _fake_cuda(monkeypatch, cc)
        monkeypatch.delenv("LIFERNEL_TRIATTN_TRITON_TILES", raising=False)
        t = triattn_triton.tiles("cuda:0")
        assert t["BM"] % 16 == 0 and t["BN"] % 16 == 0 and t["R"] >= 1
    _fake_cuda(monkeypatch, (7, 5))
    with pytest.raises(triattn_triton.Unsupported):
        triattn_triton.tiles("cuda:0")
    _fake_cuda(monkeypatch, (12, 0))
    monkeypatch.setenv("LIFERNEL_TRIATTN_TRITON_TILES", "1,64,32,4,2")
    assert triattn_triton.tiles("cuda:0") == dict(R=1, BM=64, BN=32, num_warps=4, num_stages=2)


def test_no_member_without_cuda(monkeypatch):
    fpa._RESOLVED.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fpa.flashpairformer_member_name() is None
    assert fpa.flashpairformer_available() is False
    assert fpa.flashpairformer_member() == (None, None)
    # a device without a member makes preload a no-op rather than an error
    fpa.preload_flashpairformer_attention()


def test_cpu_device_has_no_member(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))
    assert fpa.flashpairformer_available(torch.device("cpu")) is False


def test_sm90_member_module_is_the_gluon_kernel(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))
    name, module = fpa.flashpairformer_member()
    assert name == "sm90"
    assert module.__name__ == "opendde_kernel.ops.triattn_sm90"
    assert callable(module.triangle_attention)
    assert module.GEOMETRY[((9, 0), 32)]["R"] >= 1
    assert set(module.SUPPORTED_D) == {d for (_, d) in module.GEOMETRY}


def test_requested_accepts_both_switch_spellings(monkeypatch):
    monkeypatch.delenv("LIFERNEL_FLASHPAIRFORMER", raising=False)
    monkeypatch.delenv("LIFERNEL_FLASHPAIRFORMER_SM80", raising=False)
    assert fpa.flashpairformer_requested() is False
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER_SM80", "1")
    assert fpa.flashpairformer_requested() is True
    monkeypatch.delenv("LIFERNEL_FLASHPAIRFORMER_SM80")
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER", "1")
    assert fpa.flashpairformer_requested() is True


def test_sm90_geometry_refuses_other_architectures(monkeypatch):
    from opendde_kernel.ops import triattn_sm90

    _fake_cuda(monkeypatch, (8, 0))
    with pytest.raises(triattn_sm90.Unsupported, match="compute capability 9.0"):
        triattn_sm90.geometry("cuda:0")


def test_sm90_geometry_adapts_to_shared_memory(monkeypatch):
    from opendde_kernel.ops import triattn_sm90

    _fake_cuda(monkeypatch, (9, 0))
    monkeypatch.delenv("LIFERNEL_TRIATTN_SM90_GEOMETRY", raising=False)
    big = SimpleNamespace(shared_memory_per_multiprocessor=228 * 1024, shared_memory_per_block_optin=227 * 1024)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: big)
    assert triattn_sm90.geometry("cuda:0") == triattn_sm90.GEOMETRY[((9, 0), 32)]
    assert triattn_sm90.geometry("cuda:0", 48) == triattn_sm90.GEOMETRY[((9, 0), 48)]
    with pytest.raises(triattn_sm90.Unsupported, match="head dim"):
        triattn_sm90.geometry("cuda:0", 40)
    small = SimpleNamespace(shared_memory_per_multiprocessor=160 * 1024, shared_memory_per_block_optin=159 * 1024)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: small)
    geo = triattn_sm90.geometry("cuda:0")
    assert 2 * (triattn_sm90._smem_bytes(geo["R"], geo["BN"], geo["NUM_STAGES"]) + 1024) <= 160 * 1024
    monkeypatch.setenv("LIFERNEL_TRIATTN_SM90_GEOMETRY", "2,64,3,128")
    assert triattn_sm90.geometry("cuda:0") == dict(R=2, BN=64, NUM_STAGES=3, maxnreg=128)


def test_sm90_layout_contract():
    from opendde_kernel.ops import triattn_sm90

    N, H, S, D = 5, 2, 7, 32
    W = 4 * H * D
    packed = torch.zeros(N, S, W, dtype=torch.bfloat16)
    q, k, v, _ = (t.view(N, S, H, D).transpose(-2, -3) for t in packed.split(H * D, dim=-1))
    for name, t in (("q", q), ("k", k), ("v", v)):
        view, a, b = triattn_sm90._view2d(t, name)
        assert view.shape == (N * S, H * D) and view.stride() == (W, 1)
        assert view.storage_offset() == t.storage_offset()
        assert (a, b) == ((S, 1, 0), (0, 0, D))
    pair = torch.zeros(N, N, H * D, dtype=torch.bfloat16)
    ending = pair.view(N, N, H, D).permute(1, 2, 0, 3)                     # [S=rows, H, N, D] transposed view
    view, a, b = triattn_sm90._view2d(ending, "q")
    assert view.shape[0] == N and a == (0, 1, 0) and b[0] == H * D and b[2] == D
    contiguous = torch.zeros(N, H, S, D, dtype=torch.bfloat16)
    view, a, b = triattn_sm90._view2d(contiguous, "q")
    assert view.shape == (N * H * S, D) and a == (H * S, 1, S)
    with pytest.raises(triattn_sm90.Unsupported, match="stride"):
        triattn_sm90._view2d(contiguous.transpose(0, 3), "q")
    assert triattn_sm90.admits(contiguous.float(), contiguous, contiguous, None) is not None


def test_triton_member_smem_fallback_tiles(monkeypatch):
    from opendde_kernel.ops import triattn_triton

    _fake_cuda(monkeypatch, (12, 0))
    monkeypatch.delenv("LIFERNEL_TRIATTN_TRITON_TILES", raising=False)
    triattn_triton._SMEM_FALLBACK.clear()
    assert triattn_triton.tiles("cuda:0") == triattn_triton.TILES[(12, 0)]
    triattn_triton._SMEM_FALLBACK.add((0, (12, 0)))
    assert triattn_triton.tiles("cuda:0") == triattn_triton._SAFE_TILES
    triattn_triton._SMEM_FALLBACK.clear()


def test_registered_member_is_dynamically_loaded(monkeypatch):
    _fake_cuda(monkeypatch, (10, 0))
    assert fpa.flashpairformer_member_name() == "triton"
    plugin = SimpleNamespace(triangle_attention=lambda *a, **k: None, warm=lambda device=None: None)
    fpa.register_member((10, 0), "sm100_plugin", lambda: plugin)
    try:
        assert fpa.flashpairformer_member() == ("sm100_plugin", plugin)
        assert fpa.registered_members()[(10, 0)] == "sm100_plugin"
        assert fpa.flashpairformer_member_report()["reason"].startswith("registered member")
        fpa.preload_flashpairformer_attention()           # plug-in without a known warm protocol is a no-op
        # a plug-in whose loader fails falls back to the portable member instead of breaking the route
        def broken():
            raise ImportError("plugin not built for this ABI")
        fpa.register_member((10, 0), "sm100_broken", broken)
        assert fpa.flashpairformer_member_name() == "triton"
        assert "plugin not built" in fpa.flashpairformer_member_report()["reason"]
    finally:
        fpa.unregister_member((10, 0))
    assert fpa.flashpairformer_member_name() == "triton"
