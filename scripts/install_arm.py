"""Install the ARM64 release and OpenDDE in a new isolated venv.

Only the pinned NVIDIA archive with a mismatched SBSA tag qualifies
for local tag normalization. Never edit either OpenDDE wheel.
"""
import argparse
import json
import venv
import base64
import csv
import hashlib
import importlib.metadata as metadata
import io
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import zipfile

NAME = "nvidia-cusparselt-cu13"
FILENAME = "nvidia_cusparselt_cu13-0.8.1-py3-none-manylinux2014_aarch64.whl"
SHA = "4dca476c50bf4780d46cd0bfbd82e2bc10a08e4fef7950917ce8d7578d22a23f"
EXPECTED = f"{NAME} 0.8.1 is not supported on this platform"
OLD = b"Tag: py3-none-manylinux2014_sbsa\n"
NEW = b"Tag: py3-none-manylinux2014_aarch64\n"


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(file):
    return hashlib.file_digest(file, "sha256").hexdigest()


def installed(dist, names):
    result = {}
    for name in names:
        path = Path(dist.locate_file(name)).resolve()
        require(path.is_relative_to(Path(sys.prefix).resolve()), "foreign install")
        with path.open("rb") as fp:
            result[name] = sha(fp)
    return result


def retag(src, dest):
    with src.open("rb") as fp:
        require(src.name == FILENAME and sha(fp) == SHA, "unexpected upstream archive")
    with zipfile.ZipFile(src) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "duplicate name")
        wheel, = [p for p in names if p.endswith(".dist-info/WHEEL")]
        record, = [p for p in names if p.endswith(".dist-info/RECORD")]
        old = z.read(wheel)
        require(old.count(OLD) == 1 and old.count(b"Tag:") == 1, "unexpected WHEEL")
        updated = old.replace(OLD, NEW)
        rows = list(csv.reader(io.StringIO(z.read(record).decode())))
        require(len(rows) == len(names) and {r[0] for r in rows} == set(names), "RECORD coverage")
        entry, = [r for r in rows if r[0] == wheel]
        entry[1] = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(updated).digest()).decode().rstrip("=")
        entry[2] = str(len(updated))
        buf = io.StringIO(newline="")
        csv.writer(buf).writerows(rows)
        expected = {}
        with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_STORED) as out:
            for name in names:
                if name in (wheel, record):
                    out.writestr(name, updated if name == wheel else buf.getvalue().encode())
                    continue
                data = z.read(name)
                expected[name] = hashlib.sha256(data).hexdigest()
                if "libcusparseLt.so" in name:
                    require(data[:6] == b"\x7fELF\x02\x01" and data[18:20] == b"\xb7\0", "wrong ELF")
                out.writestr(name, data)
                del data
    require(any("libcusparseLt.so" in n for n in expected), "no native library")
    with zipfile.ZipFile(dest) as rebuilt:
        require(rebuilt.namelist() == names and rebuilt.read(wheel) == updated, "bad reconstruction")
        for name, digest in expected.items():
            with rebuilt.open(name) as stream:
                require(sha(stream) == digest, "payload changed")
    return expected


def validate_upstream():
    require(sys.platform == "linux" and platform.machine() == "aarch64", "Linux ARM64 only")
    require(sys.prefix != sys.base_prefix, "requires an isolated venv")
    pip = [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check"]
    original = subprocess.run(pip + ["check"], capture_output=True, text=True)
    print("Original pip check exit", original.returncode, original.stdout, original.stderr, flush=True)
    if original.returncode == 0:
        return
    require(original.returncode == 1 and original.stdout.strip() == EXPECTED
            and not original.stderr.strip(), "unexpected dependency problem")
    print("Correcting the platform tag of the pinned cuSPARSELt dependency in this new environment.")
    dist = metadata.distribution(NAME)
    require(dist.version == "0.8.1" and OLD.decode() in dist.read_text("WHEEL"), "unexpected installed package")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        lock = root / "arm.txt"
        lock.write_text(f"{NAME}==0.8.1 --hash=sha256:{SHA}\n")
        subprocess.run(pip + ["download", "--no-deps", "--require-hashes", "--only-binary=:all:",
                              "--no-cache-dir", "-d", tmp, "-r", str(lock)], check=True)
        (root / "local").mkdir()
        dest = root / "local" / FILENAME
        expected = retag(root / FILENAME, dest)
        require(installed(dist, expected) == expected, "upstream bytes do not match")
        subprocess.run(pip + ["install", "--no-cache-dir", "--no-deps", "--no-index",
                              "--force-reinstall", str(dest)], check=True)
        after = metadata.distribution(NAME)
        require(NEW.decode() in after.read_text("WHEEL"), "wrong tag after reinstall")
        require(installed(after, expected) == expected, "reinstall changed payload")
        print("Verified before/after payload", expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new virtual environment directory")
    parser.add_argument("--from-pypi", action="store_true",
                        help="install the published wheel instead of an archived local bundle")
    args = parser.parse_args()
    require(sys.platform == "linux" and platform.machine() == "aarch64", "Linux ARM64 only")
    require(sys.version_info[:2] == (3, 13), "requires CPython 3.13")
    if not args.from_pypi:
        root = Path(__file__).resolve().parents[1]
        lock = (root / "requirements/arm64-cu130.lock").read_bytes()
        require(hashlib.sha256(lock).hexdigest() ==
                "925a2b3b6136dfa83765340c922c2b3da992b4249c31b7f345da32da52e8bd00",
                "unexpected ARM dependency lock")
        entry = json.loads((root / "wheels/manifest.json").read_text())["aarch64"]
        wheel = root / "wheels" / entry["filename"]
        require(wheel.parent == root / "wheels" and not wheel.is_symlink(), "invalid local wheel path")
        with wheel.open("rb") as fp:
            require(sha(fp) == entry["sha256"], "ARM wheel does not match the release manifest")
        with zipfile.ZipFile(wheel) as archive:
            require(hashlib.sha256(archive.read("opendde_kernel/lib/lifernel_cuda.so")).hexdigest() ==
                    "f487ff317bdb3d2b91743c3fd24e646e7f93ab24bc7f5bf2bb47c5d4da291908",
                    "unexpected ARM native core")
    # Fail on an existing path, even a symlink to another environment.
    directory = args.directory.absolute()
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    venv.EnvBuilder(with_pip=True).create(directory)
    py = str(directory / "bin/python")
    pip = [py, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    opts = ["install", "--no-cache-dir", "--retries", "5", "--timeout", "180"]
    if args.from_pypi:
        subprocess.run(pip + opts + ["--only-binary=opendde-kernel", "opendde-kernel>=1.1.1,<2"], check=True)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            req = Path(tmp) / "arm.txt"
            req.write_text(lock.decode().rstrip() + f"\n{wheel.as_uri()} --hash=sha256:{entry['sha256']}\n")
            subprocess.run(pip + opts + ["--only-binary=:all:", "--require-hashes", "-r", str(req)], check=True)
    # Run the check in the new interpreter, never the caller's environment.
    check = "import runpy,sys; runpy.run_path(sys.argv[1])['validate_upstream']()"
    subprocess.run([py, "-I", "-c", check, str(Path(__file__).resolve())], check=True)
    subprocess.run(pip + opts + ["opendde>=2.0.0,<3"], check=True)
    subprocess.run(pip + ["check"], check=True)
    subprocess.run([py, "-I", "-c",
                    "import os, opendde, torch, opendde_kernel; from pathlib import Path; "
                    "os.environ['OPENDDE_KERNEL_AUTO_BUILD']='0'; os.environ['LIFERNEL_AUTO_BUILD']='0'; "
                    "from opendde_kernel.ops.cuda_library import cuda_library_path, load_cuda_library; "
                    "expected=Path(opendde_kernel.__file__).resolve().parent/'lib/lifernel_cuda.so'; "
                    "assert cuda_library_path()==expected and load_cuda_library()==expected; "
                    "print('OpenDDE', opendde.__version__, 'Torch', torch.__version__)"], check=True)
    print("Installed. Activate with source", directory / "bin/activate")


if __name__ == "__main__":
    main()
