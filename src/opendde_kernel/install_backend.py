"""Install a release-qualified optional backend for the current environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

RELEASE_TAG = "v0.4.0"
DEFAULT_BASE_URL = (
    ""
)


@dataclass(frozen=True)
class BackendWheel:
    python_tag: str
    cuda_family: str
    filename: str
    sha256: str
    torch_contract: str


BIOIR_WHEELS = {
    ("cp312", "cu12"): BackendWheel(
        "cp312",
        "cu12",
        "bionemo_ir-0.6.0.dev0+cu126-cp312-cp312-linux_x86_64.whl",
        "c9f5d936d7522c21930748f29269b7a8d0d3095fdaba9ca9c81df1224b8e6f01",
        "PyTorch 2.11 / CUDA 12.8",
    ),
    ("cp313", "cu12"): BackendWheel(
        "cp313",
        "cu12",
        "bionemo_ir-0.6.0.dev0+cu126-cp313-cp313-linux_x86_64.whl",
        "3fff87e44c6e6a5f903068717211b7c4befbe9c39e530159be0b80fa674a9f16",
        "PyTorch 2.11 / CUDA 12.8",
    ),
    ("cp314", "cu12"): BackendWheel(
        "cp314",
        "cu12",
        "bionemo_ir-0.6.0.dev0+cu126-cp314-cp314-linux_x86_64.whl",
        "a345c8ef90aa915fb87ceecce98876c2c8d77a3130ec57a9495a8d85b7940cae",
        "PyTorch 2.11 / CUDA 12.8",
    ),
    ("cp312", "cu13"): BackendWheel(
        "cp312",
        "cu13",
        "bionemo_ir-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl",
        "ebbfe2808a9a56ad9838a81f887000b89a7554d674bb7a9eac130c7cf2c4e8ae",
        "PyTorch 2.12 / CUDA 13.x",
    ),
    ("cp313", "cu13"): BackendWheel(
        "cp313",
        "cu13",
        "bionemo_ir-0.6.0.dev0+cu132-cp313-cp313-linux_x86_64.whl",
        "a02e4412802085882c6d8fc4e6d2a7acde2bea2acd26946cac1120e04f3055f5",
        "PyTorch 2.12 / CUDA 13.x",
    ),
    ("cp314", "cu13"): BackendWheel(
        "cp314",
        "cu13",
        "bionemo_ir-0.6.0.dev0+cu132-cp314-cp314-linux_x86_64.whl",
        "bc8d7636aa32d93147a5cdd00b9f55fde0906f2f8f9ce2657a185ac66cdc572b",
        "PyTorch 2.12 / CUDA 13.x",
    ),
}


def _python_tag(version_info: tuple[int, ...]) -> str:
    key = (version_info[0], version_info[1])
    tags = {(3, 12): "cp312", (3, 13): "cp313", (3, 14): "cp314"}
    try:
        return tags[key]
    except KeyError as error:
        raise RuntimeError(
            f"unsupported Python {key[0]}.{key[1]}; expected 3.12, 3.13, or 3.14"
        ) from error


def _cuda_family(cuda_version: str | None) -> str:
    if not cuda_version:
        raise RuntimeError("PyTorch does not expose a CUDA runtime")
    pieces = cuda_version.split(".")
    try:
        major = int(pieces[0])
        minor = int(pieces[1]) if len(pieces) > 1 else 0
    except ValueError as error:
        raise RuntimeError(f"could not parse CUDA runtime {cuda_version!r}") from error
    if major == 12 and minor >= 8:
        return "cu12"
    if major == 13:
        return "cu13"
    raise RuntimeError(
        f"unsupported CUDA runtime {cuda_version}; expected CUDA 12.8 or CUDA 13.x"
    )


def _torch_minor(version: str) -> tuple[int, int]:
    public = version.split("+", 1)[0]
    pieces = public.split(".")
    try:
        return int(pieces[0]), int(pieces[1])
    except (IndexError, ValueError) as error:
        raise RuntimeError(f"could not parse PyTorch version {version!r}") from error


def select_bioir_wheel(
    *,
    version_info: tuple[int, ...],
    torch_version: str,
    cuda_version: str | None,
) -> BackendWheel:
    python_tag = _python_tag(version_info)
    cuda_family = _cuda_family(cuda_version)
    torch_minor = _torch_minor(torch_version)
    expected = (2, 11) if cuda_family == "cu12" else (2, 12)
    if torch_minor != expected:
        raise RuntimeError(
            f"found PyTorch {torch_version} with CUDA {cuda_version}; "
            f"the {cuda_family} release row requires "
            f"PyTorch {expected[0]}.{expected[1]}.x"
        )
    return BIOIR_WHEELS[(python_tag, cuda_family)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_local_wheel(wheelhouse: Path, filename: str) -> Path:
    direct = wheelhouse / filename
    if direct.is_file():
        return direct
    matches = list(wheelhouse.glob(f"**/{filename}"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"{filename} was not found under {wheelhouse}")
    raise RuntimeError(f"multiple copies of {filename} were found under {wheelhouse}")


def _remove_unrecorded_native_libraries(
    package_root: Path, recorded_libraries: set[Path]
) -> list[Path]:
    """Remove native files left by a previously installed OpenDDE-Kernel wheel."""

    lib_dir = package_root / "lib"
    if not lib_dir.is_dir():
        return []
    removed = []
    for library in lib_dir.glob("*.so"):
        if library.resolve() not in recorded_libraries:
            library.unlink()
            removed.append(library)
    return removed


def clean_stale_native_libraries() -> list[Path]:
    """Remove only libraries absent from the active distribution RECORD."""

    try:
        distribution = importlib.metadata.distribution("opendde_kernel")
    except importlib.metadata.PackageNotFoundError:
        return []
    recorded = {
        Path(distribution.locate_file(item)).resolve()
        for item in distribution.files or ()
        if str(item).endswith(".so")
    }
    return _remove_unrecorded_native_libraries(
        Path(__file__).resolve().parent, recorded
    )


def _install_command(artifact: Path, *, no_deps: bool) -> list[str]:
    """Build an installer command for both pip- and uv-created environments."""

    if importlib.util.find_spec("pip") is not None:
        command = [sys.executable, "-m", "pip", "install", "--upgrade"]
    elif uv := shutil.which("uv"):
        command = [uv, "pip", "install", "--python", sys.executable, "--upgrade"]
    else:
        raise RuntimeError(
            "neither pip nor uv is available; install one of them before installing BioIR"
        )
    if no_deps:
        command.append("--no-deps")
    command.append(str(artifact))
    return command


def _fetch_wheel(
    wheel: BackendWheel,
    *,
    wheelhouse: Path | None,
    base_url: str,
    destination: Path,
) -> Path:
    target = destination / wheel.filename
    if wheelhouse is not None:
        source = _find_local_wheel(wheelhouse, wheel.filename)
        target.write_bytes(source.read_bytes())
    else:
        url = f"{base_url.rstrip('/')}/{quote(wheel.filename, safe='+-.')}"
        print(f"Downloading {url}")
        with urllib.request.urlopen(url) as response, target.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
    actual = _sha256(target)
    if actual != wheel.sha256:
        raise RuntimeError(
            f"SHA256 mismatch for {wheel.filename}: expected {wheel.sha256}, found {actual}"
        )
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Legacy v0.4.0 backend selector; not the current BioIR 0.2.1 installation recipe."
    )
    parser.add_argument("backend", choices=("bioir",))
    parser.add_argument("--legacy-v040", action="store_true",
                        help="explicitly opt into the historical v0.4.0 ABI/artifact table")
    parser.add_argument(
        "--wheelhouse",
        type=Path,
        help="use an extracted OpenDDE-Kernel release bundle instead of downloading",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LIFERNEL_RELEASE_BASE_URL", DEFAULT_BASE_URL),
        help="explicit audited release URL; no default download source",
    )
    parser.add_argument(
        "--no-deps",
        action="store_true",
        help="install only the BioIR wheel; use only in a pre-provisioned environment",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the selected artifact without downloading or installing it",
    )
    args = parser.parse_args(argv)

    if not args.legacy_v040:
        parser.error("This is a legacy v0.4.0 installer. Use the current requirements file; "
                     "historical selection requires --legacy-v040, including --dry-run")

    if not args.dry_run and args.wheelhouse is None and not args.base_url:
        parser.error("Provide --wheelhouse or an explicit --base-url; no public binary download is configured")

    try:
        import torch
    except (ImportError, OSError) as error:
        parser.error(f"PyTorch must be installed before selecting BioIR: {error}")

    try:
        wheel = select_bioir_wheel(
            version_info=sys.version_info,
            torch_version=str(torch.__version__),
            cuda_version=torch.version.cuda,
        )
    except RuntimeError as error:
        parser.error(str(error))

    print(
        f"Selected {wheel.filename} ({wheel.python_tag}/{wheel.cuda_family}; "
        f"{wheel.torch_contract})"
    )
    if args.dry_run:
        return 0

    removed = clean_stale_native_libraries()
    if removed:
        print(
            "Removed stale native libraries left by an older OpenDDE-Kernel wheel: "
            + ", ".join(path.name for path in removed)
        )

    with tempfile.TemporaryDirectory(prefix="opendde_kernel-backend-") as temporary:
        artifact = _fetch_wheel(
            wheel,
            wheelhouse=args.wheelhouse,
            base_url=args.base_url,
            destination=Path(temporary),
        )
        subprocess.run(_install_command(artifact, no_deps=args.no_deps), check=True)
    print("BioIR installation completed. Run opendde_kernel-doctor before OpenDDE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
