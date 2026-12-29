"""Tests for platform-aware CUDA core discovery and build helpers."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from opendde_kernel import native_build


def test_cxx_standard_matches_pytorch_version():
    assert native_build.cxx_standard("2.12.0+cu130") == "-std=c++17"
    assert native_build.cxx_standard("2.12.1+cu130", (13, 0)) == "-std=c++17"
    assert native_build.cxx_standard("2.12.1+cu130", (13, 3)) == "-std=c++20"
    assert native_build.cxx_standard("2.15.0+cu132") == "-std=c++20"


def test_core_source_paths_and_headers_exist():
    sources = native_build.core_source_paths()
    assert len(sources) == len(native_build.CORE_SOURCES)
    assert all(path.is_file() for path in sources)
    root = native_build.package_root()
    for rel in native_build.CORE_HEADERS:
        assert (root / rel).is_file(), rel


def test_cuda_build_cache_refreshes_when_a_header_changes(tmp_path):
    header = tmp_path / native_build.CORE_HEADERS[0]
    header.parent.mkdir(parents=True, exist_ok=True)
    params = dict(torch_version="2.12.1", cuda_runtime="13.0", arches="8.0", pkg_root=tmp_path)
    header.write_text("initial")
    first = native_build.cache_entry_dir(**params)
    assert native_build.cache_entry_dir(**params) == first
    header.write_text("updated")
    assert native_build.cache_entry_dir(**params) != first


def test_detect_cuda_arches_respects_override_and_gpu_capability(monkeypatch):
    monkeypatch.setenv("OPENDDE_KERNEL_CUDA_ARCH", "8.0;9.0+PTX")
    assert native_build.detect_cuda_arches() == "8.0;9.0+PTX"
    monkeypatch.delenv("OPENDDE_KERNEL_CUDA_ARCH")
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_capability=lambda idx: (8, 0) if idx == 0 else (9, 0),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert native_build.detect_cuda_arches() == "8.0;9.0"


def test_discover_cuda_toolkit_rejects_mismatched_host_and_uses_unified_cu13_pip_dir(monkeypatch, tmp_path):
    old_cuda = tmp_path / "cuda-11.8"
    (old_cuda / "bin").mkdir(parents=True)
    (old_cuda / "bin" / "nvcc").write_text("#!/bin/sh\n")

    cu13 = tmp_path / "site-packages" / "nvidia" / "cu13"
    (cu13 / "bin").mkdir(parents=True)
    (cu13 / "bin" / "nvcc").write_text("#!/bin/sh\n")
    (cu13 / "include" / "cccl").mkdir(parents=True)

    monkeypatch.setenv("CUDA_HOME", str(old_cuda))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(native_build.shutil, "which", lambda _: None)
    monkeypatch.setattr(native_build, "_nvidia_unified_pip_cuda_homes", lambda: [cu13])
    monkeypatch.setattr(
        native_build,
        "_nvcc_version",
        lambda path: (
            (11, 8)
            if str(old_cuda) in str(path)
            else ((13, 0) if str(cu13) in str(path) else None)
        ),
    )

    home, includes, ver = native_build.discover_cuda_toolkit("13.0")
    assert home == cu13
    assert ver == (13, 0)
    assert str(cu13 / "include" / "cccl") in includes


def test_cached_cuda_library_path_finds_matching_entry(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENDDE_KERNEL_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("OPENDDE_KERNEL_CUDA_ARCH", "8.0")
    fake_torch = SimpleNamespace(__version__="2.12.1+cu130", version=SimpleNamespace(cuda="13.0"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert native_build.cached_cuda_library_path() is None

    entry = native_build.cache_entry_dir(
        torch_version="2.12.1+cu130",
        cuda_runtime="13.0",
        arches="8.0",
    )
    entry.mkdir(parents=True)
    so = entry / "lifernel_cuda.so"
    so.write_bytes(b"ELF")
    assert native_build.cached_cuda_library_path() == so


def test_attention_targets_for_arches_selects_only_sm80_and_sm120():
    assert [t.tag for t in native_build.attention_targets_for_arches("8.0")] == ["sm80"]
    assert [t.tag for t in native_build.attention_targets_for_arches("9.0")] == []
    assert [t.tag for t in native_build.attention_targets_for_arches("8.0;9.0+PTX;12.0")] == [
        "sm80",
        "sm120",
    ]


def test_assemble_release_wheel_injects_core_and_enforces_elf_guards(tmp_path):
    import hashlib
    import runpy
    import zipfile

    mod = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/assemble_release_wheel.py"))
    py_wheel = tmp_path / "opendde_kernel-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(py_wheel, "w") as archive:
        archive.writestr("opendde_kernel/__init__.py", "__version__ = '1.0.0'\n")
        archive.writestr("opendde_kernel-1.0.0.dist-info/METADATA", "Metadata-Version: 2.4\nName: opendde-kernel\nVersion: 1.0.0\n")
        archive.writestr("opendde_kernel-1.0.0.dist-info/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr("opendde_kernel-1.0.0.dist-info/RECORD", "")

    core = tmp_path / "lifernel_cuda.so"
    core_bytes = b"\x7fELF...GLIBC_2.28...libcudart.so.13..."
    core.write_bytes(core_bytes)
    abi = tmp_path / "native_abi.json"
    abi.write_text(
        json.dumps(
            {
                "python": "any",
                "torch": "2.12.1",
                "cuda_runtime": "13.0",
                "gpu_arches": ["8.0", "8.6", "8.9", "9.0", "10.0", "12.0"],
                "ptx_arches": ["8.0", "12.0"],
                "core_sha256": hashlib.sha256(core_bytes).hexdigest(),
            }
        )
    )
    out = mod["assemble_release_wheel"](py_wheel, core, abi, tmp_path / "out")
    assert out.name == "opendde_kernel-1.0.0-py3-none-manylinux_2_28_x86_64.whl"
    with zipfile.ZipFile(out) as archive:
        assert archive.read("opendde_kernel/lib/lifernel_cuda.so") == core_bytes
        assert json.loads(archive.read("opendde_kernel/native_abi.json"))["ptx_arches"] == ["8.0", "12.0"]
        wheel_meta = archive.read("opendde_kernel-1.0.0.dist-info/WHEEL").decode()
        assert "Tag: py3-none-manylinux_2_28_x86_64" in wheel_meta
        assert "Root-Is-Purelib: false" in wheel_meta

    with pytest.raises(ValueError, match="libpython"):
        mod["verify_elf_for_manylinux"](b"\x7fELF...libpython3.12.so...", "manylinux_2_28_x86_64")
    with pytest.raises(ValueError, match="GLIBC_2.32"):
        mod["verify_elf_for_manylinux"](b"\x7fELF...GLIBC_2.32...", "manylinux_2_28_x86_64")
    with pytest.raises(ValueError, match="GLIBCXX_3.4.30"):
        mod["verify_elf_for_manylinux"](b"\x7fELF...GLIBCXX_3.4.30...", "manylinux_2_28_x86_64")
    with pytest.raises(ValueError, match="ELF"):
        mod["verify_elf_for_manylinux"](b"not-an-elf", "manylinux_2_28_x86_64")
    with pytest.raises(ValueError, match="PyPI safety limit"):
        mod["assemble_release_wheel"](py_wheel, core, abi, tmp_path / "small", max_wheel_bytes=10)


def test_ensure_cached_cuda_core_builds_in_subprocess(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENDDE_KERNEL_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("OPENDDE_KERNEL_CUDA_ARCH", "8.0")
    fake_torch = SimpleNamespace(__version__="2.12.1", version=SimpleNamespace(cuda="13.0"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    calls = []

    def fake_run(cmd, check=False):
        calls.append(cmd)
        out_path = Path(cmd[cmd.index("--output") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\x7fELF")
        abi_path = Path(cmd[cmd.index("--abi-output") + 1])
        abi_path.write_text("{}\n")

    monkeypatch.setattr(native_build.subprocess, "run", fake_run)
    built = native_build.ensure_cached_cuda_core()
    assert built.is_file()
    assert len(calls) == 1
    assert "-m" in calls[0] and "opendde_kernel.native_build" in calls[0]
    # Second call returns cached path without respawning subprocess.
    assert native_build.ensure_cached_cuda_core() == built
    assert len(calls) == 1

    # Failed subprocess build surfaces as RuntimeError (caught by doctor/loaders)
    # and explicit pkg_root is forwarded.
    import subprocess as _sub

    def fail_run(cmd, check=False):
        calls.append(cmd)
        raise _sub.CalledProcessError(1, cmd)

    monkeypatch.setattr(native_build.subprocess, "run", fail_run)
    with pytest.raises(RuntimeError, match="exit code 1"):
        native_build.ensure_cached_cuda_core(arches="9.0", pkg_root=tmp_path / "pkg")
    assert "--pkg-root" in calls[-1] and str(tmp_path / "pkg") in calls[-1]


def test_render_release_notes_extracts_current_changelog_version():
    import runpy

    root = Path(__file__).resolve().parents[2]
    ver = runpy.run_path(str(root / "src/opendde_kernel/_version.py"))["__version__"]
    mod = runpy.run_path(str(root / "scripts/render_release_notes.py"))
    notes = mod["render_release_notes"]((root / "CHANGELOG.md").read_text(), f"v{ver}")
    assert any(section in notes for section in ("### Added", "### Changed", "### Fixed"))
    assert "### Compatibility" in notes
    assert "uv pip install opendde-kernel" in notes
    assert "opendde-kernel --devices 0 -- pred" in notes
    assert "aarch64" in notes and "x86_64" in notes
    with pytest.raises(ValueError, match="exactly one section"):
        mod["render_release_notes"]((root / "CHANGELOG.md").read_text(), "9.9.9")


@pytest.mark.parametrize("cpu,machine,minor", [("x86_64", 62, 34), ("aarch64", 183, 38)])
def test_pypi_wheel_checks_all_host_executables_and_extensions(cpu, machine, minor):
    import runpy

    root = Path(__file__).resolve().parents[2]
    check = runpy.run_path(str(root / "scripts/assemble_release_wheel.py"))["validate_runtime_members"]
    platform = f"manylinux_2_{minor}_{cpu}"

    def elf(arch, glibc):
        header = b"\x7fELF\x02\x01" + bytes(12) + arch.to_bytes(2, "little")
        return header + f"GLIBC_2.{glibc}".encode()

    files = {"worker": elf(machine, minor), "mm_small.so": elf(machine, minor),
             "opendde-kernel": b"#!/usr/bin/env python3", "asset.cubin": elf(190, 0)}
    programs = {"worker", "opendde-kernel"}
    check(files, programs, platform)
    with pytest.raises(ValueError, match="architecture"):
        check({**files, "worker": elf(190, minor)}, programs, platform)
    with pytest.raises(ValueError, match="GLIBC_"):
        check({**files, "mm_small.so": elf(machine, minor + 1)}, programs, platform)


def test_candidate_build_notes_are_isolated():
    import runpy

    root = Path(__file__).resolve().parents[2]
    render = runpy.run_path(str(root / "scripts/render_release_notes.py"))["render_release_notes"]
    notes = "## [1.2.0rc1]\nfinal\n## [1.2.0rc1.dev2]\npreview\n## [1.2.0rc1.dev1]\nolder"
    assert render(notes, "v1.2.0rc1.dev2").strip() == "preview"
    assert render(notes, "1.2.0rc1").strip() == "final"
    for invalid in ("1.2.0rc1.dev", "1.2.0rc1xdev2", "1.2.0rc1.dev2-extra"):
        with pytest.raises(ValueError, match="Unsupported release version format"):
            render(notes, invalid)
