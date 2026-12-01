"""Load prebuilt OpenDDE-Kernel operators without compiling at model runtime."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

_LOADED: set[Path] = set()
_RESOLVED_REQUESTS: dict[str, Path] = {}
_COMPANION_FAMILIES = ("cu13", "cu12")


def _python_abi_matches(contract: dict[str, object]) -> bool:
    current = f"{sys.version_info.major}.{sys.version_info.minor}"
    declared = contract.get("python")
    if declared is None or declared == "any":
        supported = contract.get("supported_pythons")
        if supported is None:
            return True
        return current in {str(item) for item in supported}
    if isinstance(declared, (list, tuple)):
        return current in {str(item) for item in declared}
    return str(declared) == current


def _torch_major_minor(version: str) -> tuple[int, int] | None:
    public = version.split("+", 1)[0]
    pieces = public.split(".")
    if len(pieces) < 2:
        return None
    try:
        return int(pieces[0]), int(pieces[1])
    except ValueError:
        return None


def _torch_abi_matches(installed_torch: str, contract_torch: str) -> bool:
    installed_pub = installed_torch.split("+", 1)[0]
    contract_pub = contract_torch.split("+", 1)[0]
    if installed_pub == contract_pub:
        return True
    installed_mm = _torch_major_minor(installed_torch)
    contract_mm = _torch_major_minor(contract_torch)
    return installed_mm is not None and installed_mm == contract_mm


def companion_library_path() -> Path | None:
    """Resolve a separately installed CUDA companion wheel and verify its ABI."""
    specs = {
        family: importlib.util.find_spec("opendde_kernel_native_" + family)
        for family in _COMPANION_FAMILIES
    }
    if not any(specs.values()):
        return None
    import torch

    runtime = torch.version.cuda
    candidates: list[str] = []
    if runtime:
        parts = runtime.split(".")
        if len(parts) >= 2:
            candidates.append(f"cu{parts[0]}{parts[1]}")
        candidates.append(f"cu{parts[0]}")

    spec = next(
        (
            candidate
            for key in candidates
            if (candidate := specs.get(key)) is not None
            and candidate.origin is not None
            and (Path(candidate.origin).parent / "native_abi.json").is_file()
        ),
        next((specs.get(key) for key in candidates if specs.get(key) is not None), None),
    )
    if spec is None or spec.origin is None:
        raise RuntimeError(
            "Installed OpenDDE-Kernel native companion does not match this Torch CUDA runtime "
            f"(CUDA {runtime}); reinstall with `uv pip install opendde-kernel` (PyTorch 2.12 / CUDA 13.0) "
            "or compile locally with `opendde-kernel-build --inplace`."
        )

    root = Path(spec.origin).parent
    contract = json.loads((root / "native_abi.json").read_text())
    if not _python_abi_matches(contract):
        raise RuntimeError("Kernel native companion Python ABI does not match this interpreter")
    if (
        not _torch_abi_matches(str(torch.__version__), str(contract["torch"]))
        or runtime != contract["cuda_runtime"]
    ):
        raise RuntimeError(
            "Kernel native wheel ABI mismatch: expected Torch "
            + str(contract["torch"])
            + " / CUDA "
            + str(contract["cuda_runtime"])
            + "; found "
            + str(torch.__version__)
            + " / "
            + str(runtime)
        )
    path = root / "lifernel_cuda.so"
    if not path.is_file():
        raise RuntimeError("The installed Kernel native companion is incomplete")
    return path


def _auto_built_library_path() -> Path | None:
    """Look up (or optionally build on demand) a cached CUDA core for this machine."""
    from opendde_kernel.native_build import (
        cached_cuda_library_path,
        discover_cuda_toolkit,
        ensure_cached_cuda_core,
    )

    cached = cached_cuda_library_path()
    if cached is not None:
        return cached
    mode = os.environ.get("OPENDDE_KERNEL_AUTO_BUILD", "auto").strip().lower()
    if mode in {"0", "false", "no", "off"} or sys.platform != "linux":
        return None
    try:
        import torch
    except ImportError:
        return None
    cuda_runtime = torch.version.cuda
    if not cuda_runtime or not torch.cuda.is_available():
        return None
    cuda_home, _, _ = discover_cuda_toolkit(cuda_runtime)
    if cuda_home is None:
        return None
    return ensure_cached_cuda_core()


def _bundled_library_abi_compatible(package_root: Path) -> bool:
    """Verify bundled native_abi.json (if present) against the active Torch/CUDA runtime."""
    abi_path = package_root / "native_abi.json"
    if not abi_path.is_file():
        return True
    try:
        contract = json.loads(abi_path.read_text())
    except (OSError, ValueError):
        return False
    if not _python_abi_matches(contract):
        return False
    try:
        import torch
    except ImportError:
        return True
    runtime = torch.version.cuda
    expected_cuda = contract.get("cuda_runtime")
    expected_torch = contract.get("torch")
    if expected_cuda and runtime and str(runtime) != str(expected_cuda):
        return False
    if expected_torch and not _torch_abi_matches(str(torch.__version__), str(expected_torch)):
        return False
    return True


def cuda_library_path(
    path: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the production CUDA core shared library used by this process."""

    if path is None:
        configured = os.environ.get("OPENDDE_KERNEL_CUDA_LIBRARY") or os.environ.get(
            "LIFERNEL_CUDA_LIBRARY"
        )
        if configured:
            path = configured
        else:
            package_root = Path(__file__).resolve().parents[1]
            package_lib = package_root / "lib"
            candidates = (
                package_lib / "lifernel_cuda.so",
                package_lib / "lifernel_cuda-packed.so",
            )
            bundled = next(
                (candidate for candidate in candidates if candidate.is_file()),
                candidates[0],
            )
            if bundled.is_file() and _bundled_library_abi_compatible(package_root):
                path = bundled
            else:
                path = companion_library_path() or _auto_built_library_path() or bundled
    return Path(path).expanduser().resolve()


def load_torch_library_checked(path: Path, *, component: str) -> None:
    """Load one extension and turn opaque linker failures into ABI guidance."""

    import torch

    try:
        torch.ops.load_library(str(path))
    except OSError as error:
        raise RuntimeError(
            f"failed to load OpenDDE-Kernel {component} at {path}; the native "
            f"library is incompatible with PyTorch {torch.__version__} "
            f"(CUDA {torch.version.cuda}). Install the OpenDDE-Kernel native wheel "
            "built for this exact PyTorch/CUDA environment or rebuild the "
            f"extension. Dynamic-loader detail: {error}"
        ) from error


def load_cuda_library(path: str | os.PathLike[str] | None = None) -> Path:
    """Load an explicitly built shared library and return its resolved path."""

    request = os.fspath(path) if path is not None else "<default>"
    if request in _RESOLVED_REQUESTS:
        return _RESOLVED_REQUESTS[request]
    resolved = cuda_library_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"OpenDDE-Kernel CUDA library not found at {resolved}. "
            "Install with `uv pip install opendde-kernel` (Linux x86_64, PyTorch 2.12 / CUDA 13.0) "
            "or compile locally with `opendde-kernel-build --inplace`."
        )
    if _LOADED and resolved not in _LOADED:
        raise RuntimeError(
            "an OpenDDE-Kernel CUDA library is already loaded; start a new process "
            "to use a different build"
        )
    if resolved not in _LOADED:
        load_torch_library_checked(resolved, component="CUDA core")
        _LOADED.add(resolved)
    _RESOLVED_REQUESTS[request] = resolved
    return resolved
