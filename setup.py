"""Select wheel tags and optionally auto-build the native CUDA core during install."""

from __future__ import annotations

from functools import lru_cache
import json
import os
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT / "src" / "opendde_kernel"


def _has_staged_native() -> bool:
    return any(PACKAGE_ROOT.rglob("*.so")) or any(PACKAGE_ROOT.rglob("*.pyd"))


def _pure_python_requested() -> bool:
    return (
        os.environ.get("OPENDDE_KERNEL_PURE_PYTHON", "0") == "1"
        or os.environ.get("LIFERNEL_PURE_PYTHON", "0") == "1"
    )


@lru_cache(maxsize=1)
def _detect_auto_cuda_build() -> bool:
    if sys.platform != "linux":
        return False
    try:
        import torch
    except ImportError:
        return False
    if not torch.version.cuda:
        return False
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from opendde_kernel.native_build import discover_cuda_toolkit

        cuda_home, _, _ = discover_cuda_toolkit(torch.version.cuda)
        return cuda_home is not None
    finally:
        if sys.path and sys.path[0] == str(ROOT / "src"):
            sys.path.pop(0)


def _want_cuda_build() -> bool:
    """Decide whether this invocation should compile lifernel_cuda.so during install."""
    if _pure_python_requested():
        return False
    mode = os.environ.get("OPENDDE_KERNEL_BUILD_CUDA", "auto").strip().lower()
    if mode in {"0", "false", "no", "off"}:
        return False
    if _has_staged_native():
        return False
    non_build_cmds = {
        "sdist",
        "egg_info",
        "dist_info",
        "editable_wheel",
        "develop",
        "check",
        "--version",
        "--name",
    }
    if any(arg in non_build_cmds for arg in sys.argv[1:]):
        return False
    if mode in {"1", "true", "yes", "on"}:
        return True
    if mode != "auto":
        raise ValueError(f"OPENDDE_KERNEL_BUILD_CUDA must be auto, 0, or 1; got {mode!r}")
    return _detect_auto_cuda_build()


class BuildPyWithOptionalCuda(_build_py):
    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False) or not _want_cuda_build():
            return
        sys.path.insert(0, str(ROOT / "src"))
        try:
            from opendde_kernel.native_build import (
                build_cuda_core,
                build_matching_attention_members,
            )

            build_lib = Path(self.build_lib) / "opendde_kernel"
            target = build_lib / "lib" / "lifernel_cuda.so"
            portable = os.environ.get("OPENDDE_KERNEL_PORTABLE_LIBSTDCXX", "0") == "1"
            verbose = os.environ.get("OPENDDE_KERNEL_BUILD_VERBOSE", "0") == "1"
            _, contract = build_cuda_core(
                output=target,
                pkg_root=PACKAGE_ROOT,
                portable_libstdcxx=portable,
                verbose=verbose,
            )
            (build_lib / "native_abi.json").write_text(
                json.dumps(contract, indent=2, sort_keys=True) + "\n"
            )
            build_matching_attention_members(
                output_dir=build_lib / "lib",
                pkg_root=PACKAGE_ROOT,
                portable_libstdcxx=portable,
                verbose=verbose,
            )
        finally:
            if sys.path and sys.path[0] == str(ROOT / "src"):
                sys.path.pop(0)


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        native = _has_staged_native()
        if native and _pure_python_requested():
            raise RuntimeError("Cannot label a wheel containing native libraries as pure Python")
        return native or _want_cuda_build()


setup(
    distclass=BinaryDistribution,
    cmdclass={"build_py": BuildPyWithOptionalCuda},
)
