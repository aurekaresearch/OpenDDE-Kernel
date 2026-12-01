"""Load prebuilt OpenDDE-Kernel operators without compiling at model runtime."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

_LOADED: set[Path] = set()
_RESOLVED_REQUESTS: dict[str, Path] = {}


def companion_library_path() -> Path | None:
    """Resolve a separately installed CUDA-family wheel without guessing its ABI."""
    specs = {family: importlib.util.find_spec("opendde_kernel_native_" + family)
             for family in ("cu12", "cu13")}
    if not any(specs.values()):
        return None
    import torch
    runtime = torch.version.cuda
    family = "cu" + runtime.split(".", 1)[0] if runtime else None
    spec = specs.get(family)
    if spec is None or spec.origin is None:
        raise RuntimeError("Installed Kernel native wheels do not match this Torch CUDA runtime; install the matching OpenDDE GPU extra")
    root = Path(spec.origin).parent
    contract = json.loads((root / "native_abi.json").read_text())
    if contract["python"] != f"{sys.version_info.major}.{sys.version_info.minor}":
        raise RuntimeError("Kernel native companion Python ABI does not match this interpreter")
    if (torch.__version__.split("+", 1)[0] != contract["torch"].split("+", 1)[0]
            or runtime != contract["cuda_runtime"]):
        raise RuntimeError("Kernel native wheel ABI mismatch: expected Torch "
                           + contract["torch"] + " / CUDA " + contract["cuda_runtime"]
                           + "; found " + torch.__version__ + " / " + str(runtime))
    path = root / "lifernel_cuda.so"
    if not path.is_file():
        raise RuntimeError("The installed Kernel native companion is incomplete")
    return path


def cuda_library_path(
    path: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the one production CUDA core used by this process.

    Research builds historically used ``lifernel_cuda-packed.so`` while
    release wheels installed ``lifernel_cuda.so``.  Making every launcher
    remember that distinction caused otherwise identical tests to fail with a
    missing-library error.  Keep the environment override authoritative, then
    accept either packaged production name in a deterministic order.
    """

    if path is None:
        configured = os.environ.get("LIFERNEL_CUDA_LIBRARY")
        if configured:
            path = configured
        else:
            package_lib = Path(__file__).resolve().parents[1] / "lib"
            candidates = (
                package_lib / "lifernel_cuda.so",
                package_lib / "lifernel_cuda-packed.so",
            )
            path = next(
                (candidate for candidate in candidates if candidate.is_file()),
                candidates[0],
            )
            if not path.is_file():
                path = companion_library_path() or path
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
            f"OpenDDE-Kernel CUDA library not found at {resolved}; build or install it first"
        )
    if _LOADED and resolved not in _LOADED:
        raise RuntimeError(
            "a OpenDDE-Kernel CUDA library is already loaded; start a new process "
            "to use a different build"
        )
    if resolved not in _LOADED:
        load_torch_library_checked(resolved, component="CUDA core")
        _LOADED.add(resolved)
    _RESOLVED_REQUESTS[request] = resolved
    return resolved
