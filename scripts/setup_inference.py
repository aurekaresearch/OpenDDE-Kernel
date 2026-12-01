#!/usr/bin/env python3
"""Create an isolated, version-matched OpenDDE inference installation."""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UV_VERSION = "0.13.7"
TORCH_INDEX = "https://download.pytorch.org/whl/cu132"
BIOIR_FILENAME = "bionemo_ir-0.2.1-cp312-abi3-manylinux_2_34_x86_64.whl"
BIOIR_SHA256 = "0f2cda2ade42c60302369020ae2df1515a0997a6730296851506ac16b71390fe"


def prepare_bioir(cache):
    """Use unchanged upstream operators; explicitly curate their dependency metadata."""
    cache.mkdir(parents=True, exist_ok=True)
    source = cache / BIOIR_FILENAME
    if not source.is_file() or digest(source) != BIOIR_SHA256:
        with urllib.request.urlopen("https://pypi.org/pypi/bionemo-ir/0.2.1/json", timeout=60) as response:
            release = json.load(response)
        entry, = [item for item in release["urls"] if item["filename"] == BIOIR_FILENAME]
        if entry["digests"]["sha256"] != BIOIR_SHA256:
            raise ValueError("BioIR upstream wheel does not match the tested source")
        staged = source.with_suffix(".download")
        print("Downloading BioIR 0.2.1 operators from PyPI...", flush=True)
        urllib.request.urlretrieve(entry["url"], staged)
        if digest(staged) != BIOIR_SHA256:
            raise ValueError("BioIR download checksum mismatch")
        staged.replace(source)
    spec = importlib.util.spec_from_file_location("bioir_operator_package", ROOT / "scripts/package_bioir_operators.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    filename = "bionemo_ir-" + module.VERSION + "-cp312-abi3-manylinux_2_34_x86_64.whl"
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        output = Path(tmp) / filename
        receipt = module.repack(source, output)
        output.replace(cache / filename)
    print("BioIR operator payload unchanged; using documented OpenDDE-only dependency metadata: " + json.dumps(receipt), flush=True)
    return cache / filename


def run(command, **kwargs):
    print("+ " + " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, **kwargs)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def verify_wheels(root, manifest):
    result = []
    for item in manifest["wheels"]:
        name = item["filename"]
        if Path(name).name != name or not name.endswith(".whl"):
            raise ValueError("Invalid wheel filename in runtime manifest")
        path = root / "runtime" / name
        if not path.is_file() or digest(path) != item["sha256"]:
            raise ValueError("Missing or damaged wheel: " + str(path)
                             + ". Download the complete source bundle again.")
        result.append(path)
    if len(result) != 2:
        raise ValueError("The bundle must contain one Kernel and one OpenDDE wheel")
    return result


def find_uv(cache):
    available = shutil.which("uv")
    if available:
        return Path(available)
    target = cache / ("uv-" + UV_VERSION)
    if target.is_file():
        return target
    # Download one executable, not an installer that edits shell profiles.
    archive_name = "uv-x86_64-unknown-linux-gnu.tar.gz"
    url = "https://github.com/astral-sh/uv/releases/download/" + UV_VERSION + "/" + archive_name
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        archive = Path(tmp) / archive_name
        print("Downloading the isolated Python environment manager...", flush=True)
        urllib.request.urlretrieve(url, archive)
        with urllib.request.urlopen(url + ".sha256", timeout=60) as response:
            expected = response.read().decode().split()[0]
        if digest(archive) != expected:
            raise ValueError("Environment manager download checksum mismatch")
        with tarfile.open(archive, "r:gz") as contents:
            member = contents.getmember("uv-x86_64-unknown-linux-gnu/uv")
            if not member.isfile():
                raise ValueError("Invalid environment manager archive")
            with contents.extractfile(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
        target.chmod(0o755)
    return target


def installation_commands(uv, prefix, wheels):
    python = prefix / "bin/python"
    return [
        [uv, "venv", "--python", "3.14", "--seed", prefix],
        [uv, "pip", "install", "--python", python, "--index-url", TORCH_INDEX,
         "torch==2.15.0+cu132"],
        [uv, "pip", "install", "--python", python,
         "--index-url", "https://pypi.org/simple",
         "--requirements", ROOT / "requirements/runtime-cu132.txt", *wheels],
        [uv, "pip", "check", "--python", python],
    ]


def create_owned_environment(prefix, profile, command):
    """Retry interrupted creation only in a directory owned by this installer."""
    marker = prefix / "opendde-install.json"
    if prefix.is_symlink() or marker.is_symlink():
        raise ValueError("Refusing a symlink environment or ownership marker")
    if not prefix.exists():
        prefix.mkdir(parents=True)
        try:
            with marker.open("x") as stream:
                json.dump({"profile": profile, "state": "creating"}, stream)
        except BaseException:
            # Do not remove a directory another process may have populated.
            raise
    if not marker.is_file():
        raise ValueError("Environment is not installer-owned; use --prefix NEW_DIRECTORY")
    receipt=json.loads(marker.read_text())
    if receipt.get("profile") != profile:
        raise ValueError("Environment belongs to another runtime profile; use --prefix NEW_DIRECTORY")
    if receipt.get("state") == "creating":
        run([*command[:-1], "--allow-existing", command[-1]])
        marker.write_text(json.dumps({"profile": profile, "state": "installing"}) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=ROOT / ".venv",
                        help="New private environment directory (default: .venv in this checkout)")
    parser.add_argument("--skip-gpu-check", action="store_true",
                        help="CPU installation diagnostics only; does not certify GPU readiness")
    args = parser.parse_args(argv)
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("The ready-to-run GPU bundle requires Linux x86_64. No packages were changed.")
    libc, version = platform.libc_ver()
    if libc != "glibc" or tuple(int(x) for x in version.split(".")[:2]) < (2, 34):
        parser.error("The bundled native core requires glibc >= 2.34 (for example Ubuntu 22.04+). No packages were changed.")
    if not args.skip_gpu_check and shutil.which("nvidia-smi") is None:
        parser.error("NVIDIA driver not detected (nvidia-smi missing). Install a driver first; no packages were changed.")
    manifest = json.loads((ROOT / "runtime/manifest.json").read_text())
    wheels = verify_wheels(ROOT, manifest)
    prefix = args.prefix.expanduser().resolve()
    marker = prefix / "opendde-install.json"
    if prefix.exists() and not marker.is_file():
        parser.error("Refusing to modify an existing environment not created by this installer. Use --prefix NEW_DIRECTORY.")
    if marker.is_file() and json.loads(marker.read_text()).get("profile") != manifest["profile"]:
        parser.error("Existing environment belongs to another runtime profile. Use --prefix NEW_DIRECTORY.")
    uv = find_uv(Path(os.environ.get("XDG_CACHE_HOME", str(Path.home()/".cache"))) / "opendde-kernel")
    commands = installation_commands(uv, prefix, wheels)
    create_owned_environment(prefix, manifest["profile"], commands[0])
    operators = prepare_bioir(Path(os.environ.get("XDG_CACHE_HOME", str(Path.home()/".cache"))) / "opendde-kernel")
    commands = installation_commands(uv, prefix, wheels + [operators])
    for command in commands[1:]:
        run(command)
    check = [prefix / "bin/python", ROOT / "scripts/check_installation.py"]
    if args.skip_gpu_check:
        check.append("--skip-gpu-check")
    run(check)
    marker.write_text(json.dumps({"profile": manifest["profile"],
                                 "state": "cpu-checked" if args.skip_gpu_check else "gpu-checked"}) + "\n")
    print("\nInstallation verified. Activate this environment:\n  source " + str(prefix / "bin/activate"))
    if args.skip_gpu_check:
        print("GPU readiness was NOT checked. Run python scripts/check_installation.py on the target GPU before inference.")
    print("Then keep using: opendde pred ...\nSee docs/QUICKSTART.md for input, data and checkpoint setup.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError, urllib.error.URLError) as error:
        print("\nInstallation did not complete: " + str(error)
              + "\nYour system Python was not changed. Correct the error and rerun the same command to resume.", file=sys.stderr)
        raise SystemExit(1)
