"""Offline install to a fresh directory. Does not modify wheels or site-packages."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def install(dest, only=False):
    dest = dest.absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        for folder in ("portable/ode_portable", "a800/native/runtime"):
            shutil.copytree(
                ROOT / folder,
                stage / folder,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        for filename in ("core.cu", "pack.cu"):
            src = Path("a800/native/kernels/attention") / filename
            (stage / src).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / src, stage / src)
        header = Path("a800/native/core/model/shared/recycle.hpp")
        (stage / header).parent.mkdir(parents=True)
        shutil.copyfile(ROOT / header, stage / header)
        # The separate legacy installer needs its archived fallback distribution.
        # It is optional in a clean checkout. An incomplete staged kit still fails verification.
        if (not only and (ROOT / "a800/binaries/manifest.json").exists()
                and (ROOT / "a800/native/fallback").is_dir()
                and platform.system() == "Linux" and platform.machine() == "x86_64"):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "a800/install.py"),
                    "--dest",
                    str(stage / "native-a800"),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        exe = stage / "opendde-kernel"
        exe.write_text("""#!/usr/bin/env python3
import sys
from pathlib import Path
sys.dont_write_bytecode=True
base=Path(__file__).resolve().parent
sys.path[:0]=[str(base),str(base/"portable")]
from ode_portable.entry import main
main(base,sys.argv[1:])
""")
        exe.chmod(0o755)
        objects = {
            f.relative_to(stage).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in stage.rglob("*")
            if f.is_file()
        }
        (stage / "inventory.json").write_text(
            json.dumps(objects, sort_keys=True, indent=2) + "\n"
        )
        stage.rename(dest)
    print(dest / "opendde-kernel")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument(
        "--portable-only", action="store_true", help="omit the separate A800 binaries"
    )
    args = p.parse_args()
    install(args.dest, args.portable_only)
