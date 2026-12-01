from __future__ import annotations

import json
import sys
import types

from opendde_kernel import doctor


def test_doctor_version_contract_matches_packaging_rows():
    assert doctor._python_supported((3, 12))
    assert not doctor._python_supported((3, 13))
    assert not doctor._python_supported((3, 14))
    assert doctor._python_supported((3, 13), selector_only=True)
    assert doctor._python_supported((3, 14), selector_only=True)
    assert not doctor._python_supported((3, 11))
    assert not doctor._python_supported((3, 15))
    assert doctor._torch_abi_supported("2.12.0a0+5aff3928d8.nv26.05")
    assert not doctor._torch_abi_supported("2.12.0+cu130")
    assert not doctor._torch_abi_supported("2.12.0a0+5aff392")
    assert not doctor._torch_abi_supported("2.11.0+cu128")
    assert doctor._torch_abi_supported("2.11.0+cu128", selector_only=True)
    assert doctor._torch_abi_supported("2.12.0+cu130", selector_only=True)
    assert doctor._cuda_runtime_supported("13.0")
    assert doctor._cuda_runtime_supported("13.2")
    assert not doctor._cuda_runtime_supported("12.7")
    assert doctor._cuda_runtime_supported("12.8", selector_only=True)
    assert not doctor._cuda_runtime_supported(None)


def test_doctor_returns_success_when_all_checks_pass(monkeypatch, capsys):
    monkeypatch.setattr(
        doctor,
        "collect_checks",
        lambda **_: [doctor.Check("test", True, "ready")],
    )

    assert doctor.main(["--no-load"]) == 0
    assert "[OK] test: ready" in capsys.readouterr().out


def test_native_manifest_selects_the_exact_matrix_row(monkeypatch, tmp_path):
    package = tmp_path / "opendde_kernel"
    library = package / "lib"
    library.mkdir(parents=True)
    for name in (
        "lifernel_cuda.so",
        "lifernel_head_major_projection.so",
        "lifernel_flash_pair_bias.so",
    ):
        (library / name).write_bytes(b"ELF")
    (package / "native_abi.json").write_text(
        json.dumps(
            {
                "python": "3.13",
                "torch": "2.12.0+cu130",
                "cuda_runtime": "13.0",
                "gpu_arches": ["8.0"],
            }
        )
    )
    monkeypatch.setattr(doctor, "__file__", str(package / "doctor.py"))
    monkeypatch.setattr(doctor.platform, "python_version", lambda: "3.13.12")
    monkeypatch.setattr(doctor.sys, "version_info", (3, 13, 12))
    torch = types.ModuleType("torch")
    torch.__version__ = "2.12.0+cu130"
    torch.version = types.SimpleNamespace(cuda="13.0")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda: (8, 0),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    checks = doctor.collect_checks(load_libraries=False)
    by_name = {check.name: check for check in checks}

    assert by_name["Python"].passed
    assert by_name["PyTorch ABI"].passed
    assert by_name["CUDA runtime"].passed
    assert by_name["GPU architecture"].passed


def test_doctor_returns_failure_with_actionable_output(monkeypatch, capsys):
    monkeypatch.setattr(
        doctor,
        "collect_checks",
        lambda **_: [doctor.Check("PyTorch ABI", False, "required 2.12.0+cu130")],
    )

    assert doctor.main(["--no-load"]) == 1
    output = capsys.readouterr().out
    assert "[FAIL] PyTorch ABI" in output
    assert "not supported" in output


def test_selector_only_wheel_does_not_require_native_libraries(monkeypatch, tmp_path):
    monkeypatch.setattr(doctor, "__file__", str(tmp_path / "opendde_kernel" / "doctor.py"))
    torch = types.ModuleType("torch")
    torch.__version__ = "2.12.0+cu130"
    torch.version = types.SimpleNamespace(cuda="13.0")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch)

    checks = doctor.collect_checks(load_libraries=False)
    by_name = {check.name: check for check in checks}

    assert by_name["packaged CUDA libraries"].passed
    assert "selector-only" in by_name["packaged CUDA libraries"].detail
    assert by_name["packaged exact Attention"].passed


def test_doctor_requires_complete_bundled_fpf_trimul(monkeypatch, tmp_path):
    package = tmp_path / "opendde_kernel"
    fpf = package / "_vendor" / "fpf_trimul"
    (fpf / "licenses").mkdir(parents=True)
    for name in ("__init__.py", "kernels.py", "trimul.py", "arch_tables.json", "NOTICE"):
        (fpf / name).write_text("{}" if name.endswith(".json") else "")
    (fpf / "licenses" / "PROTENIX_LICENSE").write_text("Apache-2.0")
    monkeypatch.setattr(doctor, "__file__", str(package / "doctor.py"))
    torch = types.ModuleType("torch")
    torch.__version__ = "2.12.0+cu130"
    torch.version = types.SimpleNamespace(cuda="13.0")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch)

    checks = doctor.collect_checks(load_libraries=False)
    by_name = {check.name: check for check in checks}

    assert by_name["bundled FPF TriMul"].passed


def test_doctor_recognizes_cu13_companion_across_python_versions(monkeypatch, tmp_path):
    companion = tmp_path / "opendde_kernel_native_cu13"
    companion.mkdir()
    (companion / "__init__.py").touch()
    (companion / "lifernel_cuda.so").write_bytes(b"ELF")
    (companion / "native_abi.json").write_text(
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
    monkeypatch.setattr(doctor, "__file__", str(tmp_path / "opendde_kernel" / "doctor.py"))
    monkeypatch.setattr(doctor, "_find_companion_root", lambda: companion)
    monkeypatch.setattr(doctor.platform, "python_version", lambda: "3.13.5")
    monkeypatch.setattr(doctor.sys, "version_info", (3, 13, 5))
    torch = types.ModuleType("torch")
    torch.__version__ = "2.12.1+cu130"
    torch.version = types.SimpleNamespace(cuda="13.0")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda: (9, 0),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    checks = doctor.collect_checks(load_libraries=False)
    by_name = {check.name: check for check in checks}

    assert by_name["Python"].passed
    assert by_name["PyTorch ABI"].passed
    assert by_name["CUDA runtime"].passed
    assert by_name["GPU architecture"].passed
    assert by_name["packaged CUDA libraries"].passed
    assert "opendde_kernel_native_cu13" in by_name["packaged CUDA libraries"].detail


def test_doctor_accepts_ptx_forward_compatible_gpu_architecture(monkeypatch, tmp_path):
    companion = tmp_path / "opendde_kernel_native_cu13"
    companion.mkdir()
    (companion / "__init__.py").touch()
    (companion / "lifernel_cuda.so").write_bytes(b"ELF")
    (companion / "native_abi.json").write_text(
        json.dumps(
            {
                "python": "any",
                "supported_pythons": ["3.12", "3.13", "3.14"],
                "torch": "2.12.0+cu130",
                "cuda_runtime": "13.0",
                "gpu_arches": ["8.0", "8.6", "8.9", "9.0", "10.0", "12.0"],
                "ptx_arches": ["8.0", "12.0"],
            }
        )
    )
    monkeypatch.setattr(doctor, "__file__", str(tmp_path / "opendde_kernel" / "doctor.py"))
    monkeypatch.setattr(doctor, "_find_companion_root", lambda: companion)
    monkeypatch.setattr(doctor.platform, "python_version", lambda: "3.12.13")
    monkeypatch.setattr(doctor.sys, "version_info", (3, 12, 13))
    torch = types.ModuleType("torch")
    torch.__version__ = "2.12.1+cu130"
    torch.version = types.SimpleNamespace(cuda="13.0")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda: (10, 3),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    checks = {c.name: c for c in doctor.collect_checks(load_libraries=False)}
    assert checks["GPU architecture"].passed

    # Pre-Ampere (cc 7.5) is still rejected.
    torch.cuda.get_device_capability = lambda: (7, 5)
    checks_old = {c.name: c for c in doctor.collect_checks(load_libraries=False)}
    assert not checks_old["GPU architecture"].passed

    # Default PyPI torch ("2.12.1" without +cu130 suffix) matches 2.12.x contracts.
    assert doctor._torch_abi_supported("2.12.1", selector_only=False, required="2.12.0+cu130")
    assert doctor._torch_abi_supported("2.12.1", selector_only=False, required="2.12.1")
    assert not doctor._torch_abi_supported("2.12.0+cu128", selector_only=False, required="2.12.0+cu130")
