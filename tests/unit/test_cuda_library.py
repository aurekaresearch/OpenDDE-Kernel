from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from opendde_kernel.ops import cuda_library


def test_native_loader_reports_exact_torch_cuda_abi(monkeypatch, tmp_path):
    library = tmp_path / "lifernel_cuda.so"
    library.touch()

    class Ops:
        @staticmethod
        def load_library(_path):
            raise OSError("undefined symbol: torch_abi_symbol")

    fake_torch = SimpleNamespace(
        __version__="2.12.0+cu130",
        version=SimpleNamespace(cuda="13.0"),
        ops=Ops(),
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    cuda_library._LOADED.clear()
    cuda_library._RESOLVED_REQUESTS.clear()

    with pytest.raises(RuntimeError, match="exact PyTorch/CUDA environment"):
        cuda_library.load_cuda_library(library)


def test_missing_companions_do_not_import_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(cuda_library.importlib.util, "find_spec", lambda name: None)
    assert cuda_library.companion_library_path() is None
    assert "torch" not in sys.modules


def test_companion_selection_checks_torch_cuda_and_python(monkeypatch, tmp_path):
    for family, torch_version, runtime in (("cu12", "2.11.0+cu128", "12.8"),
                                           ("cu13", "2.12.0+cu130", "13.0")):
        root = tmp_path / family
        root.mkdir()
        (root / "__init__.py").touch()
        (root / "lifernel_cuda.so").touch()
        (root / "native_abi.json").write_text(json.dumps({
            "torch": torch_version, "cuda_runtime": runtime,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}"}))
    monkeypatch.setattr(cuda_library.importlib.util, "find_spec",
                        lambda name: SimpleNamespace(origin=str(tmp_path / name.rsplit("_",1)[1] / "__init__.py")))
    fake = SimpleNamespace(__version__="2.12.0+cu130", version=SimpleNamespace(cuda="13.0"))
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert cuda_library.companion_library_path() == tmp_path / "cu13/lifernel_cuda.so"
    fake.__version__ = "2.15.0+cu132"
    with pytest.raises(RuntimeError, match="ABI mismatch"):
        cuda_library.companion_library_path()
    fake.__version__ = "2.12.0+cu130"
    contract = tmp_path / "cu13/native_abi.json"
    data = json.loads(contract.read_text()); data["python"] = "0.0"
    contract.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="Python ABI"):
        cuda_library.companion_library_path()


def test_cu13_companion_supports_multiple_python_versions(monkeypatch, tmp_path):
    root = tmp_path / "cu13"
    root.mkdir()
    (root / "__init__.py").touch()
    (root / "lifernel_cuda.so").touch()
    (root / "native_abi.json").write_text(
        json.dumps(
            {
                "python": "any",
                "supported_pythons": ["3.12", "3.13", "3.14"],
                "torch": "2.12.0+cu130",
                "cuda_runtime": "13.0",
                "gpu_arches": ["8.0", "9.0"],
            }
        )
    )
    monkeypatch.setattr(
        cuda_library.importlib.util,
        "find_spec",
        lambda name: (
            SimpleNamespace(origin=str(root / "__init__.py"))
            if name == "opendde_kernel_native_cu13"
            else None
        ),
    )
    fake = SimpleNamespace(__version__="2.12.1+cu130", version=SimpleNamespace(cuda="13.0"))
    monkeypatch.setitem(sys.modules, "torch", fake)
    for minor in (12, 13, 14):
        monkeypatch.setattr(
            cuda_library.sys,
            "version_info",
            SimpleNamespace(major=3, minor=minor),
        )
        assert cuda_library.companion_library_path() == root / "lifernel_cuda.so"

    monkeypatch.setattr(
        cuda_library.sys,
        "version_info",
        SimpleNamespace(major=3, minor=11),
    )
    with pytest.raises(RuntimeError, match="Python ABI"):
        cuda_library.companion_library_path()


def test_missing_cuda_library_reports_install_command(tmp_path):
    missing = tmp_path / "missing.so"
    cuda_library._RESOLVED_REQUESTS.clear()
    with pytest.raises(FileNotFoundError, match=r"uv pip install opendde-kernel"):
        cuda_library.load_cuda_library(missing)


def test_bundled_library_abi_compatibility_rejects_mismatched_cuda_runtime(monkeypatch, tmp_path):
    (tmp_path / "native_abi.json").write_text(
        json.dumps({"python": "any", "torch": "2.12.1", "cuda_runtime": "13.0"})
    )
    fake_match = SimpleNamespace(__version__="2.12.1", version=SimpleNamespace(cuda="13.0"))
    monkeypatch.setitem(sys.modules, "torch", fake_match)
    assert cuda_library._bundled_library_abi_compatible(tmp_path) is True

    fake_cu128 = SimpleNamespace(__version__="2.12.1+cu128", version=SimpleNamespace(cuda="12.8"))
    monkeypatch.setitem(sys.modules, "torch", fake_cu128)
    assert cuda_library._bundled_library_abi_compatible(tmp_path) is False
