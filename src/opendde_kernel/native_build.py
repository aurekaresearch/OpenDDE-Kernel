"""Platform-aware CUDA core builder for install-time and on-demand compilation."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CORE_SOURCES = (
    "csrc/fusion/pair_gate.cpp",
    "csrc/fusion/projection_cast.cpp",
    "csrc/fusion/inplace_projection.cu",
    "csrc/fusion/pair_gate.cu",
    "csrc/fusion/channel_major_layer_norm.cu",
    "csrc/fusion/sigmoid_multiply.cu",
    "csrc/fusion/bias_softmax.cu",
    "csrc/fusion/softmax_backward.cu",
    "csrc/fusion/softmax_pv.cu",
    "csrc/trimul/packed_dual_projection.cu",
    "csrc/triatt/bioir_backward.cu",
    "csrc/triatt/native_forward.cu",
    "csrc/triatt/dual_mainloop.cu",
)

CORE_HEADERS = (
    "csrc/common/cutlass_ldmatrix.cuh",
    "csrc/fusion/bf16_divide_guard.cuh",
    "csrc/fusion/bf16_divide_interval.cuh",
)

DEFAULT_MULTI_ARCH = "8.0+PTX;9.0;10.0;12.0+PTX"


def package_root() -> Path:
    return Path(__file__).resolve().parent


def cxx_standard(
    torch_version: str,
    nvcc_version: tuple[int, int] | None = None,
) -> str:
    """Match PyTorch ATen and NVCC C++ standard requirements."""
    pieces = torch_version.split("+", 1)[0].split(".")
    version = (int(pieces[0]), int(pieces[1]))
    if version >= (2, 15) or (nvcc_version is not None and nvcc_version >= (13, 3)):
        return "-std=c++20"
    return "-std=c++17"


def _nvcc_version(nvcc_bin: Path) -> tuple[int, int] | None:
    if not nvcc_bin.is_file():
        return None
    try:
        output = subprocess.check_output(
            [str(nvcc_bin), "--version"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"release\s+(\d+)\.(\d+)", output)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _parse_cuda_version(version: str | None) -> tuple[int, int] | None:
    if not version:
        return None
    parts = version.split(".")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _nvidia_unified_pip_cuda_homes() -> list[Path]:
    """Locate CUDA 13+ unified pip toolkit dirs such as site-packages/nvidia/cu13."""
    homes: list[Path] = []
    for sub in ("cu13", "cu12"):
        try:
            spec = importlib.util.find_spec(f"nvidia.{sub}")
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            continue
        locations = list(spec.submodule_search_locations or [])
        if locations:
            homes.append(Path(locations[0]).resolve())
        elif spec.origin:
            homes.append(Path(spec.origin).resolve().parent)
    return homes


def discover_cuda_toolkit(
    target_cuda: str | None = None,
) -> tuple[Path | None, list[str], tuple[int, int] | None]:
    """Find a CUDA toolkit matching target_cuda (preferring exact minor version)."""
    target_mm = _parse_cuda_version(target_cuda)
    candidates: list[Path] = []
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val))
    if target_mm is not None:
        candidates.append(Path(f"/usr/local/cuda-{target_mm[0]}.{target_mm[1]}"))
        candidates.append(Path(f"/usr/local/cuda-{target_mm[0]}"))
    candidates.append(Path("/usr/local/cuda"))
    nvcc_on_path = shutil.which("nvcc")
    if nvcc_on_path:
        candidates.append(Path(nvcc_on_path).resolve().parent.parent)

    major_fallback: tuple[Path, list[str], tuple[int, int]] | None = None
    seen: set[Path] = set()
    for home in candidates:
        try:
            resolved = home.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        nvcc_bin = resolved / "bin" / "nvcc"
        if not nvcc_bin.is_file():
            continue
        nvcc_ver = _nvcc_version(nvcc_bin)
        if nvcc_ver is None:
            continue
        if target_mm is None or nvcc_ver == target_mm:
            return resolved, [], nvcc_ver
        if nvcc_ver[0] == target_mm[0] and major_fallback is None:
            major_fallback = (resolved, [], nvcc_ver)

    # Check unified CUDA 13+ pip packages (e.g. site-packages/nvidia/cu13).
    for pip_home in _nvidia_unified_pip_cuda_homes():
        nvcc_bin = pip_home / "bin" / "nvcc"
        if not nvcc_bin.is_file():
            continue
        nvcc_ver = _nvcc_version(nvcc_bin)
        if nvcc_ver is None:
            continue
        extra_inc = [
            str(inc)
            for inc in (pip_home / "include", pip_home / "include" / "cccl")
            if inc.is_dir()
        ]
        if target_mm is None or nvcc_ver == target_mm:
            return pip_home, extra_inc, nvcc_ver
        if nvcc_ver[0] == target_mm[0] and major_fallback is None:
            major_fallback = (pip_home, extra_inc, nvcc_ver)

    if major_fallback is not None:
        return major_fallback
    return None, [], None


def detect_cuda_arches(explicit: str | None = None) -> str:
    """Resolve target CUDA architectures for compilation."""
    configured = (
        explicit
        or os.environ.get("OPENDDE_KERNEL_CUDA_ARCH")
        or os.environ.get("TORCH_CUDA_ARCH_LIST")
    )
    if configured:
        return configured.strip()
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            arches = sorted(
                {
                    f"{major}.{minor}"
                    for idx in range(torch.cuda.device_count())
                    for major, minor in [torch.cuda.get_device_capability(idx)]
                }
            )
            if arches:
                return ";".join(arches)
    except (ImportError, RuntimeError):
        pass
    return DEFAULT_MULTI_ARCH


def core_source_paths(pkg_root: Path | None = None) -> list[Path]:
    root = package_root() if pkg_root is None else pkg_root
    paths = [root / rel for rel in CORE_SOURCES]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing CUDA core source files required for local build: " + ", ".join(missing)
        )
    return paths


def source_fingerprint(pkg_root: Path | None = None) -> str:
    root = package_root() if pkg_root is None else pkg_root
    digest = hashlib.sha256()
    for rel in (*CORE_SOURCES, *CORE_HEADERS):
        path = root / rel
        if path.is_file():
            digest.update(rel.encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def default_cache_root() -> Path:
    configured = os.environ.get("OPENDDE_KERNEL_CACHE_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return (base / "opendde-kernel" / "native").resolve()


def cache_entry_dir(
    *,
    torch_version: str,
    cuda_runtime: str,
    arches: str,
    pkg_root: Path | None = None,
) -> Path:
    arch_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", arches)
    torch_slug = re.sub(r"[^A-Za-z0-9._+-]+", "_", torch_version)
    src_hash = source_fingerprint(pkg_root)[:12]
    key = f"torch{torch_slug}-cu{cuda_runtime}-arch{arch_slug}-{src_hash}"
    return default_cache_root() / key


def cached_cuda_library_path(
    *,
    arches: str | None = None,
    pkg_root: Path | None = None,
) -> Path | None:
    """Return an existing cached lifernel_cuda.so matching this Torch/CUDA/GPU, or None."""
    try:
        import torch
    except ImportError:
        return None
    cuda_runtime = torch.version.cuda
    if not cuda_runtime:
        return None
    resolved_arches = detect_cuda_arches(arches)
    entry = cache_entry_dir(
        torch_version=str(torch.__version__),
        cuda_runtime=str(cuda_runtime),
        arches=resolved_arches,
        pkg_root=pkg_root,
    )
    candidate = entry / "lifernel_cuda.so"
    return candidate if candidate.is_file() else None


@contextmanager
def cuda_build_environment(
    cuda_runtime: str,
    arches: str,
    *,
    work_dir: Path,
    max_jobs: int | None = None,
    portable_libstdcxx: bool = False,
):
    """Prepare CUDA_HOME, include paths, libcudart shim, and C++ standard for nvcc builds."""
    import torch.utils.cpp_extension as cpp_ext

    cuda_home, extra_includes, nvcc_ver = discover_cuda_toolkit(cuda_runtime)
    if cuda_home is None or nvcc_ver is None:
        raise RuntimeError(
            f"Could not find an nvcc compiler matching PyTorch CUDA {cuda_runtime}. "
            "Install the matching CUDA Toolkit (or pip install nvidia-cuda-nvcc "
            "nvidia-cuda-runtime nvidia-cuda-cccl) and set CUDA_HOME."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    extra_ldflags = ["-static-libstdc++", "-static-libgcc"] if portable_libstdcxx else []

    # Pip-installed CUDA wheels (e.g. nvidia/cu13/lib) ship versioned libcudart.so.13
    # without an unversioned libcudart.so symlink needed by -lcudart.
    for lib_dir in (cuda_home / "lib64", cuda_home / "lib"):
        if lib_dir.is_dir():
            if (lib_dir / "libcudart.so").exists():
                break
            versioned = sorted(lib_dir.glob("libcudart.so.*"))
            if versioned:
                link_dir = work_dir / "_cuda_link_shims"
                link_dir.mkdir(exist_ok=True)
                shim_so = link_dir / "libcudart.so"
                if not shim_so.exists() and not shim_so.is_symlink():
                    shim_so.symlink_to(versioned[0])
                extra_ldflags = [f"-L{link_dir}", *extra_ldflags]
                break

    previous_env = {
        key: os.environ.get(key)
        for key in ("CUDA_HOME", "TORCH_CUDA_ARCH_LIST", "MAX_JOBS", "PATH")
    }
    old_cpp_cuda_home = cpp_ext.CUDA_HOME
    try:
        os.environ["CUDA_HOME"] = str(cuda_home)
        os.environ["TORCH_CUDA_ARCH_LIST"] = arches
        venv_bin = str(Path(sys.executable).resolve().parent)
        os.environ["PATH"] = f"{cuda_home / 'bin'}:{venv_bin}:{os.environ.get('PATH', '')}"
        if max_jobs is not None:
            os.environ["MAX_JOBS"] = str(max_jobs)
        elif "MAX_JOBS" not in os.environ:
            os.environ["MAX_JOBS"] = str(min(os.cpu_count() or 2, 8))
        cpp_ext.CUDA_HOME = str(cuda_home)
        yield cuda_home, extra_includes, extra_ldflags, nvcc_ver
    finally:
        cpp_ext.CUDA_HOME = old_cpp_cuda_home
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def attention_targets_for_arches(arches: str) -> list[object]:
    """Return qualified native MMA attention targets (cc 8.0 / 12.0) present in arches."""
    from opendde_kernel.runtime.architecture import attention_target

    targets = []
    seen: set[str] = set()
    for token in re.split(r"[;,\s]+", arches):
        clean = token.replace("+PTX", "").strip()
        if not clean or clean in seen:
            continue
        pieces = clean.split(".")
        if len(pieces) != 2:
            continue
        try:
            cc = (int(pieces[0]), int(pieces[1]))
            target = attention_target(cc)
        except ValueError:
            continue
        seen.add(clean)
        targets.append(target)
    return targets


def build_flash_attention_member(
    target,
    *,
    output_dir: Path,
    pkg_root: Path | None = None,
    build_dir: Path | None = None,
    dims: tuple[int, ...] = (32,),
    portable_libstdcxx: bool = False,
    verbose: bool = False,
    max_jobs: int | None = None,
) -> Path:
    """Compile triattn_{sm80|sm120}_ext_32.so for a qualified MMA attention target."""
    import torch
    from torch.utils.cpp_extension import load

    cuda_runtime = torch.version.cuda
    if not cuda_runtime:
        raise RuntimeError(f"PyTorch {torch.__version__} has no CUDA runtime")

    root = package_root() if pkg_root is None else pkg_root
    csrc = root / "_vendor" / "flashpairformer_sm80" / "csrc"
    sources = [str(csrc / "sm80_binding.cu")] + [str(csrc / f"inst_d{d}.cu") for d in dims]
    missing = [s for s in sources if not Path(s).is_file()]
    if missing:
        raise FileNotFoundError("Missing FlashPairformer CUDA sources: " + ", ".join(missing))

    ext_name = f"triattn_{target.tag}_ext_" + "_".join(map(str, dims))
    output = output_dir / f"{ext_name}.so"
    temp_ctx = None
    if build_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix=f"opendde-{ext_name}-")
        work_dir = Path(temp_ctx.name)
    else:
        work_dir = build_dir
        work_dir.mkdir(parents=True, exist_ok=True)

    try:
        with cuda_build_environment(
            cuda_runtime,
            target.arch,
            work_dir=work_dir,
            max_jobs=max_jobs,
            portable_libstdcxx=portable_libstdcxx,
        ) as (_, extra_includes, extra_ldflags, nvcc_ver):
            std = cxx_standard(str(torch.__version__), nvcc_ver)
            arch_code = target.arch.replace(".", "")
            cuda_flags = [
                "-O3",
                std,
                "-gencode",
                f"arch=compute_{arch_code},code=sm_{arch_code}",
                "--expt-relaxed-constexpr",
                "-lineinfo",
                "-DNDEBUG",
                *target.defines,
                *[f"-DTS_HAVE_D{d}" for d in dims],
            ]
            c_flags = ["-O3", std, *[f"-DTS_HAVE_D{d}" for d in dims]]
            module = load(
                name=ext_name,
                sources=sources,
                extra_include_paths=[str(csrc), *extra_includes],
                extra_cuda_cflags=cuda_flags,
                extra_cflags=c_flags,
                extra_ldflags=extra_ldflags,
                build_directory=str(work_dir),
                is_python_module=True,
                verbose=verbose,
            )
            built = Path(module.__file__)
            output.parent.mkdir(parents=True, exist_ok=True)
            staged = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
            shutil.copy2(built, staged)
            os.replace(staged, output)
            return output
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def build_matching_attention_members(
    *,
    output_dir: Path,
    arches: str | None = None,
    pkg_root: Path | None = None,
    portable_libstdcxx: bool = False,
    verbose: bool = False,
    max_jobs: int | None = None,
) -> list[Path]:
    """Compile native SM80/SM120 triangle-attention extensions when matching target GPUs."""
    resolved_arches = detect_cuda_arches(arches)
    built: list[Path] = []
    for target in attention_targets_for_arches(resolved_arches):
        built.append(
            build_flash_attention_member(
                target,
                output_dir=output_dir,
                pkg_root=pkg_root,
                portable_libstdcxx=portable_libstdcxx,
                verbose=verbose,
                max_jobs=max_jobs,
            )
        )
    return built


def build_cuda_core(
    *,
    output: Path,
    arches: str | None = None,
    build_dir: Path | None = None,
    portable_libstdcxx: bool = False,
    pkg_root: Path | None = None,
    verbose: bool = False,
    max_jobs: int | None = None,
) -> tuple[Path, dict[str, object]]:
    """Compile the self-contained OpenDDE-Kernel CUDA core for the current environment."""
    import torch
    from torch.utils.cpp_extension import load

    cuda_runtime = torch.version.cuda
    if not cuda_runtime:
        raise RuntimeError(
            f"PyTorch {torch.__version__} was installed without CUDA support; "
            "install a CUDA-enabled PyTorch build first."
        )

    sources = [str(p) for p in core_source_paths(pkg_root)]
    resolved_arches = detect_cuda_arches(arches)

    temp_ctx = None
    if build_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="opendde-kernel-build-")
        work_dir = Path(temp_ctx.name)
    else:
        work_dir = build_dir
        work_dir.mkdir(parents=True, exist_ok=True)

    try:
        with cuda_build_environment(
            cuda_runtime,
            resolved_arches,
            work_dir=work_dir,
            max_jobs=max_jobs,
            portable_libstdcxx=portable_libstdcxx,
        ) as (_, extra_includes, extra_ldflags, nvcc_ver):
            standard = cxx_standard(str(torch.__version__), nvcc_ver)
            cuda_cflags = ["-O3", standard, "--extended-lambda"]
            if os.environ.get("OPENDDE_KERNEL_BUILD_LINEINFO", "0") == "1":
                cuda_cflags.append("-lineinfo")
            built = Path(
                load(
                    name="lifernel_cuda",
                    sources=sources,
                    extra_include_paths=extra_includes,
                    extra_cflags=["-O3", standard],
                    extra_cuda_cflags=cuda_cflags,
                    extra_ldflags=extra_ldflags,
                    build_directory=str(work_dir),
                    is_python_module=False,
                    verbose=verbose,
                )
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            staged = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
            shutil.copy2(built, staged)
            os.replace(staged, output)
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    arches_list = []
    ptx_arches_list = []
    for piece in re.split(r"[;,\s]+", resolved_arches):
        token = piece.strip()
        if not token:
            continue
        has_ptx = token.upper().endswith("+PTX")
        clean = re.sub(r"\+PTX$", "", token, flags=re.IGNORECASE).strip()
        if clean:
            arches_list.append(clean)
            if has_ptx:
                ptx_arches_list.append(clean)
    contract = {
        "schema_version": 1,
        "python": "any",
        "supported_pythons": ["3.12", "3.13", "3.14"],
        "torch": str(torch.__version__),
        "cuda_runtime": str(cuda_runtime),
        "cuda_build_toolkit": f"{nvcc_ver[0]}.{nvcc_ver[1]}",
        "gpu_arches": sorted(set(arches_list)),
        "ptx_arches": sorted(set(ptx_arches_list)),
        "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
        "core_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    return output, contract


@contextmanager
def _exclusive_file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock_file:
        try:
            import fcntl
        except ImportError:
            yield
            return
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def ensure_cached_cuda_core(
    *,
    arches: str | None = None,
    pkg_root: Path | None = None,
    verbose: bool = False,
) -> Path:
    """Return a cached lifernel_cuda.so for this environment, compiling in a subprocess under a file lock."""
    import torch

    cuda_runtime = torch.version.cuda
    if not cuda_runtime:
        raise RuntimeError(f"PyTorch {torch.__version__} has no CUDA runtime")
    resolved_arches = detect_cuda_arches(arches)
    entry = cache_entry_dir(
        torch_version=str(torch.__version__),
        cuda_runtime=str(cuda_runtime),
        arches=resolved_arches,
        pkg_root=pkg_root,
    )
    target = entry / "lifernel_cuda.so"
    if target.is_file():
        return target

    entry.mkdir(parents=True, exist_ok=True)
    with _exclusive_file_lock(entry / ".build.lock"):
        if target.is_file():
            return target
        print(
            f"OpenDDE-Kernel: building native CUDA core for PyTorch {torch.__version__} "
            f"(CUDA {cuda_runtime}, arch={resolved_arches}) into {entry}...",
            flush=True,
        )
        # Compile in a subprocess so cpp_extension.load(is_python_module=False)
        # does not dlopen the temporary build artifact into the current process
        # and cause duplicate TORCH_LIBRARY registration when loading target.
        cmd = [
            sys.executable,
            "-m",
            "opendde_kernel.native_build",
            "--arch",
            resolved_arches,
            "--output",
            str(target),
            "--abi-output",
            str(entry / "native_abi.json"),
        ]
        if pkg_root is not None:
            cmd.extend(["--pkg-root", str(pkg_root)])
        if verbose:
            cmd.append("--verbose")
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"OpenDDE-Kernel native CUDA auto-build failed with exit code {error.returncode}"
            ) from error
        return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the OpenDDE-Kernel native CUDA core for the current GPU and PyTorch/CUDA runtime."
    )
    parser.add_argument(
        "--arch",
        default=None,
        help="Target CUDA arch list (e.g. '8.0', '9.0', '8.0;9.0+PTX'). Defaults to auto-detecting local GPUs.",
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Install lifernel_cuda.so and native_abi.json directly inside the installed opendde_kernel package.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Explicit output path for lifernel_cuda.so (default: user cache directory).",
    )
    parser.add_argument(
        "--abi-output",
        type=Path,
        default=None,
        help="Optional path to write native_abi.json alongside --output.",
    )
    parser.add_argument(
        "--pkg-root",
        type=Path,
        default=None,
        help="Optional package root containing csrc/ sources.",
    )
    parser.add_argument(
        "--portable-libstdcxx",
        action="store_true",
        help="Statically link libstdc++/libgcc for cross-distro wheel portability.",
    )
    parser.add_argument("--jobs", type=int, default=None, help="Parallel compiler jobs (MAX_JOBS).")
    parser.add_argument("--verbose", action="store_true", help="Print nvcc/ninja build output.")
    args = parser.parse_args(argv)

    if args.inplace and args.output is not None:
        parser.error("Cannot specify both --inplace and --output")

    if args.inplace:
        root = package_root()
        target = root / "lib" / "lifernel_cuda.so"
        built, contract = build_cuda_core(
            output=target,
            arches=args.arch,
            portable_libstdcxx=args.portable_libstdcxx,
            verbose=args.verbose,
            max_jobs=args.jobs,
        )
        (root / "native_abi.json").write_text(
            json.dumps(contract, indent=2, sort_keys=True) + "\n"
        )
        attention_built = build_matching_attention_members(
            output_dir=root / "lib",
            arches=args.arch,
            portable_libstdcxx=args.portable_libstdcxx,
            verbose=args.verbose,
            max_jobs=args.jobs,
        )
        print(
            json.dumps(
                {
                    "built": str(built),
                    "attention_members": [str(p) for p in attention_built],
                    "abi": contract,
                },
                indent=2,
            )
        )
        return 0

    if args.output is not None:
        built, contract = build_cuda_core(
            output=args.output.expanduser().resolve(),
            arches=args.arch,
            portable_libstdcxx=args.portable_libstdcxx,
            pkg_root=args.pkg_root.expanduser().resolve() if args.pkg_root is not None else None,
            verbose=args.verbose,
            max_jobs=args.jobs,
        )
        if args.abi_output is not None:
            abi_target = args.abi_output.expanduser().resolve()
            abi_target.parent.mkdir(parents=True, exist_ok=True)
            abi_target.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"built": str(built), "abi": contract}, indent=2))
        return 0

    built = ensure_cached_cuda_core(arches=args.arch, verbose=args.verbose)
    abi_path = built.parent / "native_abi.json"
    abi = json.loads(abi_path.read_text()) if abi_path.is_file() else {}
    print(json.dumps({"built": str(built), "abi": abi}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
