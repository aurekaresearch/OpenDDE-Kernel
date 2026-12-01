from __future__ import annotations

from pathlib import Path

import pytest

from opendde_kernel.ops.head_major_projection import (
    direct_bioir_qkv_enabled,
    direct_bioir_qkv_usable,
)


def test_companion_is_discovered_from_unified_library(monkeypatch, tmp_path: Path):
    core = tmp_path / "lifernel_cuda.so"
    companion = tmp_path / "lifernel_head_major_projection.so"
    core.touch()
    companion.touch()
    monkeypatch.delenv("LIFERNEL_BIOIR_QKV_LIBRARY", raising=False)
    monkeypatch.setenv("LIFERNEL_CUDA_LIBRARY", str(core))

    assert direct_bioir_qkv_enabled()


def test_missing_companion_does_not_enable_direct_projection(
    monkeypatch, tmp_path: Path
):
    core = tmp_path / "lifernel_cuda.so"
    core.touch()
    monkeypatch.delenv("LIFERNEL_BIOIR_QKV_LIBRARY", raising=False)
    monkeypatch.setenv("LIFERNEL_CUDA_LIBRARY", str(core))

    assert not direct_bioir_qkv_enabled()


def test_legacy_explicit_projection_remains_supported(monkeypatch, tmp_path: Path):
    legacy = tmp_path / "legacy_projection.so"
    legacy.touch()
    monkeypatch.setenv("LIFERNEL_BIOIR_QKV_LIBRARY", str(legacy))
    monkeypatch.delenv("LIFERNEL_CUDA_LIBRARY", raising=False)

    assert direct_bioir_qkv_enabled()


def test_wrong_abi_disables_only_optional_projection(monkeypatch, tmp_path: Path):
    core = tmp_path / "lifernel_cuda.so"
    companion = tmp_path / "lifernel_head_major_projection.so"
    core.touch()
    companion.touch()
    monkeypatch.delenv("LIFERNEL_BIOIR_QKV_LIBRARY", raising=False)
    monkeypatch.delenv("LIFERNEL_STRICT_NATIVE_PROJECTION", raising=False)
    monkeypatch.setenv("LIFERNEL_CUDA_LIBRARY", str(core))
    monkeypatch.setattr(
        "opendde_kernel.ops.head_major_projection._load_library",
        lambda: (_ for _ in ()).throw(RuntimeError("wrong ABI")),
    )

    with pytest.warns(RuntimeWarning, match="optional head-major projection"):
        assert not direct_bioir_qkv_usable()
