"""Human-readable compatibility checks for precompiled OpenDDE-Kernel releases."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

NATIVE_PYTHON = (3, 12)
NATIVE_TORCH = "2.12.0a0+5aff3928d8.nv26.05"
_COMPANION_PACKAGES = (
    "opendde_kernel_native_cu13",
    "opendde_kernel_native_cu12",
)


def _find_companion_root() -> Path | None:
    for name in _COMPANION_PACKAGES:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        if spec is not None and spec.origin is not None:
            root = Path(spec.origin).parent
            if (root / "lifernel_cuda.so").is_file() and (root / "native_abi.json").is_file():
                return root
    try:
        from opendde_kernel.native_build import cached_cuda_library_path

        cached = cached_cuda_library_path()
        if cached is not None and (cached.parent / "native_abi.json").is_file():
            return cached.parent
    except (ImportError, OSError):
        pass
    return None


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def _python_supported(
    version_info: tuple[int, ...] | None = None,
    *,
    selector_only: bool = False,
    required: tuple[int, int] | None = None,
) -> bool:
    """Match the interpreter range declared by the wheel metadata."""

    version = sys.version_info if version_info is None else version_info
    found = (version[0], version[1])
    native = NATIVE_PYTHON if required is None else required
    return found in ({(3, 12), (3, 13), (3, 14)} if selector_only else {native})


def _torch_abi_supported(
    version: str, *, selector_only: bool = False, required: str | None = None
) -> bool:
    """Accept the ABI rows qualified for this distribution type."""

    if not selector_only:
        target = NATIVE_TORCH if required is None else required
        if version == target:
            return True
        # Legacy NGC dev builds (e.g. 2.12.0a0+5aff...nv26.05) require exact equality.
        if "a0+" in target or ".nv" in target or "a0+" in version or ".nv" in version:
            return False
        # Standard PyPI/PyTorch release builds (e.g. 2.12.1 vs 2.12.0+cu130) share ABI
        # within the same major.minor release; CUDA runtime is checked separately.
        if "+" in target and "+" in version and target.split("+", 1)[1] != version.split("+", 1)[1]:
            return False
        return version.split("+", 1)[0].split(".")[:2] == target.split("+", 1)[0].split(".")[:2]
    public = version.split("+", 1)[0]
    pieces = public.split(".")
    if len(pieces) < 2:
        return False
    try:
        found = int(pieces[0]), int(pieces[1])
        return found in {(2, 11), (2, 12), (2, 15)}
    except ValueError:
        return False


def _cuda_runtime_supported(
    version: str | None, *, selector_only: bool = False
) -> bool:
    """Accept external-backend rows without widening native-library ABI."""

    if version is None:
        return False
    pieces = version.split(".")
    try:
        major = int(pieces[0])
        minor = int(pieces[1]) if len(pieces) > 1 else 0
    except ValueError:
        return False
    return major == 13 or (selector_only and major == 12 and minor >= 8)


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _native_contract(package_root: Path) -> dict[str, object]:
    path = package_root / "native_abi.json"
    if not path.is_file():
        return {
            "python": "3.12",
            "torch": NATIVE_TORCH,
            "cuda_runtime": "13.2",
            "gpu_arches": ["8.0"],
        }
    contract = json.loads(path.read_text())
    required = {"python", "torch", "cuda_runtime", "gpu_arches"}
    missing = required.difference(contract)
    if missing:
        raise RuntimeError(
            "native ABI manifest is missing: " + ", ".join(sorted(missing))
        )
    return contract


def _major_minor(value: str) -> tuple[int, int]:
    pieces = value.split(".")
    return int(pieces[0]), int(pieces[1])


def collect_checks(*, load_libraries: bool = True) -> list[Check]:
    package_root = Path(__file__).resolve().parent
    package_lib = package_root / "lib"
    fpf_root = package_root / "_vendor" / "fpf_trimul"
    fpf_expected = (
        fpf_root / "__init__.py",
        fpf_root / "kernels.py",
        fpf_root / "trimul.py",
        fpf_root / "arch_tables.json",
        fpf_root / "NOTICE",
        fpf_root / "licenses" / "PROTENIX_LICENSE",
    )
    # This check describes artifacts packaged in *this* distribution.  Do not
    # resolve the process-wide LIFERNEL_CUDA_LIBRARY override or another source
    # checkout: doing so makes a selector-only wheel look like a partially
    # populated native wheel whenever a developer has an external core loaded.
    core_candidates = (
        package_lib / "lifernel_cuda.so",
        package_lib / "lifernel_cuda-packed.so",
    )
    packaged_core = next(
        (candidate for candidate in core_candidates if candidate.is_file()),
        core_candidates[0],
    )
    expected = (
        packaged_core,
        package_lib / "lifernel_head_major_projection.so",
        package_lib / "lifernel_flash_pair_bias.so",
    )
    native_present = tuple(path.is_file() for path in expected)
    companion_root = None if any(native_present) else _find_companion_root()
    selector_only = not any(native_present) and companion_root is None
    native_complete = packaged_core.is_file() or companion_root is not None
    contract = (
        _native_contract(companion_root)
        if companion_root is not None
        else (_native_contract(package_root) if not selector_only else {})
    )
    contract_python = contract.get("python")
    python_agnostic = contract_python in (None, "any") or isinstance(contract_python, list)
    native_python = (
        _major_minor(str(contract_python))
        if (not selector_only and not python_agnostic)
        else NATIVE_PYTHON
    )
    native_torch = str(contract.get("torch", NATIVE_TORCH))
    native_cuda = str(contract.get("cuda_runtime", "13.2"))
    native_arches: set[tuple[int, int]] = set()
    ptx_arches: set[tuple[int, int]] = set()
    for arch in contract.get("gpu_arches", ["8.0"]):
        raw = str(arch).strip()
        is_ptx = raw.upper().endswith("+PTX")
        clean = raw[:-4] if is_ptx else raw
        parsed = tuple(int(piece) for piece in clean.split("."))
        native_arches.add(parsed)
        if is_ptx:
            ptx_arches.add(parsed)
    for arch in contract.get("ptx_arches", ()):
        clean = str(arch).strip().replace("+PTX", "").replace("+ptx", "")
        if clean:
            ptx_arches.add(tuple(int(piece) for piece in clean.split(".")))

    checks = [
        Check(
            "Python",
            _python_supported(
                selector_only=selector_only or python_agnostic,
                required=native_python,
            ),
            (
                f"found {platform.python_version()}, required >=3.12,<3.15"
                if (selector_only or python_agnostic)
                else (
                    f"found {platform.python_version()}, required CPython "
                    f"{native_python[0]}.{native_python[1]}"
                )
            ),
        ),
        Check(
            "operating system",
            sys.platform == "linux" and platform.machine() == "x86_64",
            f"found {sys.platform}/{platform.machine()}, required linux/x86_64",
        ),
    ]
    libc_name, libc_version = platform.libc_ver()
    try:
        libc_ok = libc_name == "glibc" and tuple(map(int, libc_version.split("."))) >= (
            2,
            34,
        )
    except ValueError:
        libc_ok = False
    checks.append(
        Check(
            "glibc",
            libc_ok,
            f"found {libc_name or 'unknown'} {libc_version or 'unknown'}, required glibc >=2.34",
        )
    )

    bioir_version = _version("bionemo-ir")
    checks.append(
        Check(
            "BioIR package (optional comparison engine)",
            True,
            f"found {bioir_version or 'not installed; self-owned engines remain available'}",
        )
    )
    try:
        import torch
    except (ImportError, OSError, RuntimeError) as error:  # pragma: no cover
        checks.append(Check("PyTorch", False, f"could not import: {error}"))
        return checks

    torch_version = str(torch.__version__)
    checks.append(
        Check(
            "PyTorch ABI",
            _torch_abi_supported(
                torch_version,
                selector_only=selector_only,
                required=native_torch,
            ),
            (
                f"found {torch_version}, required PyTorch 2.11.x, 2.12.x, or 2.15.x"
                if selector_only
                else f"found {torch_version}, required {native_torch}"
            ),
        )
    )
    checks.append(
        Check(
            "CUDA runtime",
            (
                _cuda_runtime_supported(torch.version.cuda, selector_only=True)
                if selector_only
                else torch.version.cuda == native_cuda
            ),
            (
                f"found {torch.version.cuda}, required CUDA 12.8 or CUDA 13.x"
                if selector_only
                else f"found {torch.version.cuda}, required CUDA {native_cuda}"
            ),
        )
    )
    cuda_available = bool(torch.cuda.is_available())
    checks.append(
        Check(
            "CUDA device",
            cuda_available,
            "available" if cuda_available else "not available",
        )
    )
    if cuda_available:
        capability = torch.cuda.get_device_capability()
        arch_supported = (
            selector_only
            or capability in native_arches
            or any(capability >= ptx for ptx in ptx_arches)
        )
        supported_desc = ", ".join(
            f"sm_{major}{minor}" + ("+PTX" if (major, minor) in ptx_arches else "")
            for major, minor in sorted(native_arches | ptx_arches)
        )
        checks.append(
            Check(
                "GPU architecture",
                arch_supported,
                (
                    f"found sm_{capability[0]}{capability[1]}; compatibility is "
                    "delegated to the selected external backend"
                    if selector_only
                    else (
                        f"found sm_{capability[0]}{capability[1]}, supported: "
                        + supported_desc
                    )
                ),
            )
        )

    checks.append(
        Check(
            "packaged CUDA libraries",
            selector_only or native_complete,
            (
                "not installed; selector-only distribution delegates kernels "
                "to BioIR/cuEq/Torch"
                if selector_only
                else (
                    str(companion_root / "lifernel_cuda.so")
                    if companion_root is not None
                    else ", ".join(str(path) for path in expected if path.is_file())
                )
            ),
        )
    )
    exact_expected = (
        package_lib / "lifernel_exact_attention.so",
        package_lib / "lifernel_exact_metadata.so",
    )
    checks.append(
        Check(
            "packaged exact Attention",
            not any(path.is_file() for path in exact_expected)
            or all(path.is_file() for path in exact_expected),
            (
                ", ".join(str(path) for path in exact_expected)
                if all(path.is_file() for path in exact_expected)
                else "not installed; exact mode will preserve the Torch path"
            ),
        )
    )
    fpf_complete = all(path.is_file() for path in fpf_expected)
    checks.append(
        Check(
            "bundled FPF TriMul",
            fpf_complete,
            (
                "self-contained source, architecture table, notice and license found"
                if fpf_complete
                else "missing: "
                + ", ".join(str(path) for path in fpf_expected if not path.is_file())
            ),
        )
    )
    if load_libraries and fpf_complete:
        try:
            from opendde_kernel.ops.layout_resident_trimul import (
                STATS as fpf_stats,
                layout_resident_trimul_available,
            )

            fpf_importable = layout_resident_trimul_available()
        except (ImportError, OSError, RuntimeError) as error:  # pragma: no cover
            fpf_importable = False
            fpf_detail = f"{type(error).__name__}: {error}"
        else:
            fpf_detail = (
                f"provider={fpf_stats.provider}"
                if fpf_importable
                else f"provider={fpf_stats.provider}; error={fpf_stats.import_error}"
            )
        checks.append(Check("FPF TriMul import", fpf_importable, fpf_detail))
    if load_libraries and native_complete and all(check.passed for check in checks):
        try:
            from opendde_kernel.ops.cuda_library import load_cuda_library

            load_cuda_library()
            if companion_root is None:
                if (package_lib / "lifernel_head_major_projection.so").is_file():
                    from opendde_kernel.ops.head_major_projection import _load_library

                    _load_library()
                if (package_lib / "lifernel_flash_pair_bias.so").is_file():
                    from opendde_kernel.ops.flash_pair_bias_backward import (
                        load_flash_pair_bias_library,
                    )

                    load_flash_pair_bias_library()
                for path in exact_expected:
                    if path.is_file():
                        torch.ops.load_library(str(path))
        except (OSError, RuntimeError) as error:  # pragma: no cover
            checks.append(Check("native library load", False, str(error)))
        else:
            checks.append(Check("native library load", True, "all libraries loaded"))
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check this environment for OpenDDE-Kernel compatibility."
    )
    parser.add_argument(
        "--no-load",
        action="store_true",
        help="inspect versions and files without loading CUDA libraries",
    )
    args = parser.parse_args(argv)
    checks = collect_checks(load_libraries=not args.no_load)
    for check in checks:
        marker = "OK" if check.passed else "FAIL"
        print(f"[{marker}] {check.name}: {check.detail}")
    passed = all(check.passed for check in checks)
    print(
        "OpenDDE-Kernel environment is supported."
        if passed
        else "OpenDDE-Kernel environment is not supported."
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
