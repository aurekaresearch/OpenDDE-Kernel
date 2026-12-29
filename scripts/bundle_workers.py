"""Assemble one Linux wheel from the original ABI wheel and four native builds."""
from __future__ import annotations

import argparse
import configparser
import hashlib
import io
import json
import runpy
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

wheel_record = runpy.run_path(str(Path(__file__).with_name("wheel_record.py")))["wheel_record"]

ROOT = Path(__file__).resolve().parents[1]
VERSION = "1.1.0"
DIST = f"opendde_kernel-{VERSION}.dist-info/"
_contract = runpy.run_path(str(Path(__file__).with_name("wheel_contract.py")))
MM_EXTENSIONS = _contract["MM_EXTENSIONS"]
BASE_CORES = _contract["BASE_CORES"]
PINNED_ABI_FIELDS = _contract["PINNED_ABI_FIELDS"]
BASES = {
    "x86_64": "9b2926ce122ccb4f31114b5fd01658d813836039530a5100e281428ff1904bbe",
    "aarch64": "f8c6e353c3a1f47dc9c80b821ac0fe7781363ef764acc74eee27f9836aa49f0e",
}
ALLOWED_DIST_FILES = frozenset({
    "METADATA", "WHEEL", "entry_points.txt", "top_level.txt",
})


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def elf_needed(data: bytes) -> list[str]:
    """Extract DT_NEEDED shared library names from a little-endian ELF64 object."""
    require(data[:6] == b"\x7fELF\x02\x01", "expected ELF64 little endian")
    shoff = struct.unpack_from("<Q", data, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 58)
    require(shentsize >= 64 and 0 < shstrndx < shnum and shoff + shentsize * shnum <= len(data),
            "invalid ELF section table")
    hs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    st = hs[shstrndx]
    names = data[st[4]:st[4] + st[5]]
    deps: list[str] = []
    for h in hs:
        sec_name = names[h[0]:].split(b"\0", 1)[0].decode("ascii", errors="replace")
        if sec_name == ".dynamic":
            dynstr = hs[h[6]]
            strings = data[dynstr[4]:dynstr[4] + dynstr[5]]
            for off in range(h[4], h[4] + h[5], 16):
                tag, val = struct.unpack_from("<qQ", data, off)
                if tag == 1:
                    deps.append(strings[val:].split(b"\0", 1)[0].decode("ascii", errors="replace"))
    return deps


def verify_worker_source(spec):
    """Reject a valid but older worker, even if its ABI and GPU images match."""
    native = ROOT / "src/runtime/portable/native"
    materialize = runpy.run_path(str(native / "materialize.py"))["materialize"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "tree"
        sm = spec["target_sm"]
        materialize(ROOT / "src/runtime/a800/native", native / "images", sm, out)
        require(spec.get("target_sha256") == sha((out / "target.json").read_bytes()),
                f"SM{sm} worker does not match this source tree")
        sources = json.loads((out / "target.json").read_bytes())["sources"]
        require(spec["launcher"].get("runtime/cli.py") == sources["runtime/cli.py"],
                f"SM{sm} worker CLI mismatch")


def add_workers(files, cpu, paths):
    programs = set()
    targets = set()
    em = 183 if cpu == "aarch64" else 62
    for tree in paths:
        raw = (tree / "manifest.json").read_bytes()
        spec = json.loads(raw)
        sm = spec["target_sm"]
        require(sm in (80, 90, 100, 120) and sm not in targets and spec["host"] == cpu, tree)
        verify_worker_source(spec)
        targets.add(sm)
        name = f"native-{cpu}-sm{sm}/"
        files[name + "manifest.json"] = raw
        require(set(spec["binaries"]) == {"worker-large", "worker-medium", "worker-small", "entry"}, name)
        for group in ("launcher", "assets", "binaries"):
            for key, digest in spec[group].items():
                rel = ("assets/" if group == "assets" else "") + key
                p = tree / rel
                require(not p.is_symlink() and p.resolve().is_relative_to(tree.resolve()), p)
                data = p.read_bytes()
                require(sha(data) == digest and name + rel not in files, p)
                if group == "binaries":
                    require(data[:6] == b"\x7fELF\x02\x01" and
                            int.from_bytes(data[18:20], "little") == em, p)
                if group == "binaries" or key == "opendde-kernel":
                    programs.add(name + rel)
                files[name + rel] = data
        mm_exts = spec.get("multimodal_extensions")
        require(isinstance(mm_exts, dict) and set(mm_exts.keys()) == set(MM_EXTENSIONS),
                f"{name} missing required multimodal_extensions {MM_EXTENSIONS}")
        for key in MM_EXTENSIONS:
            digest = mm_exts[key]
            p = tree / key
            require(not p.is_symlink() and p.resolve().is_relative_to(tree.resolve()), p)
            data = p.read_bytes()
            require(sha(data) == digest and name + key not in files, p)
            require(data[:6] == b"\x7fELF\x02\x01" and
                    int.from_bytes(data[18:20], "little") == em, p)
            deps = elf_needed(data)
            require(not any("libtorch_python" in d or "libpython" in d for d in deps),
                    f"{name}{key} must not bind CPython ABI: {deps}")
            files[name + key] = data
    require(len(targets) == 4, targets)
    return programs


def _verify_and_update_entry_points(raw: bytes) -> bytes:
    cfg = configparser.ConfigParser()
    cfg.optionxform = str
    cfg.read_string(raw.decode("utf-8"))
    require(cfg.has_section("console_scripts") and cfg.has_option("console_scripts", "opendde-kernel"),
            "missing console_scripts opendde-kernel entry point")
    current = cfg.get("console_scripts", "opendde-kernel").strip()
    require(current in ("opendde_kernel.integrations.opendde:main", "opendde_runtime:main"),
            f"unexpected opendde-kernel entry point: {current!r}")
    cfg.set("console_scripts", "opendde-kernel", "opendde_runtime:main")
    buf = io.StringIO()
    cfg.write(buf)
    return buf.getvalue().encode("utf-8")


def build(base, cpu, trees, dest, *, from_existing=False):
    tag = "py3-none-linux_" + cpu
    if from_existing:
        with zipfile.ZipFile(base) as z:
            abi = json.loads(z.read("opendde_kernel/native_abi.json"))
            core = z.read("opendde_kernel/lib/lifernel_cuda.so")
            core_digest = sha(core)
            require(abi.get("cpu_arch", "x86_64") == cpu, f"cpu_arch mismatch in {base}")
            require(core_digest == abi["core_sha256"] and core_digest == BASE_CORES[cpu],
                    f"core library provenance mismatch for {cpu}: {core_digest}")
            for k, expected in PINNED_ABI_FIELDS.items():
                require(abi.get(k) == expected, f"ABI field mismatch for {k}: {abi.get(k)!r} != {expected!r}")
            files = {}
            for n in z.namelist():
                if n.startswith("opendde_runtime/") or n.endswith(".dist-info/RECORD"):
                    continue
                if n.startswith("opendde_kernel/"):
                    files[n] = z.read(n)
                elif n.startswith(DIST):
                    rel = n[len(DIST):]
                    require(rel in ALLOWED_DIST_FILES or rel.startswith("licenses/"),
                            f"unexpected dist-info member: {n}")
                    files[n] = z.read(n)
                else:
                    raise ValueError(f"unexpected inherited wheel member: {n}")
    else:
        require(sha(base.read_bytes()) == BASES[cpu], base)
        with zipfile.ZipFile(base) as z:
            files = {n.replace("opendde_kernel-1.0.0.dist-info/", DIST): z.read(n)
                     for n in z.namelist() if not n.endswith(".dist-info/RECORD")}
    for name in ("_version.py", "integrations/opendde.py",
                 "integrations/cp_owned_confidence_rows.py",
                 "integrations/cp_owned_trunk_rows.py",
                 "integrations/cp_owned_pair_cache.py",
                 "integrations/cp_owned_structural_expansion.py",
                 "integrations/opendde_stage2_pairformer.py",
                 "integrations/cp_owned_transition.py", "integrations/cp_work_sharing.py",
                 "integrations/_capacity/v040_dead_trunk_features.py",
                 "integrations/_capacity/v040_diffusion_norm_layout_candidate.py",
                 "integrations/_capacity/v040_cached_trunk_lifetime_candidate.py"):
        key = "opendde_kernel/" + name
        files[key] = (ROOT / "src" / key).read_bytes()
    files[DIST + "WHEEL"] = (
        "Wheel-Version: 1.0\nGenerator: OpenDDE Kernel assembler\n"
        f"Root-Is-Purelib: false\nTag: {tag}\n"
    ).encode()
    meta = files[DIST + "METADATA"].split(b"\n\n", 1)[0]
    if b"\nVersion: 1.0.0\n" in meta:
        meta = meta.replace(b'Requires-Dist: numpy>=1.26; extra == "demo"', b'Requires-Dist: numpy>=1.26')
        meta = meta.replace(b"\nVersion: 1.0.0\n", f"\nVersion: {VERSION}\n".encode())
    else:
        require(f"\nVersion: {VERSION}\n".encode() in meta, "base version")
    require(b"Requires-Dist: numpy>=1.26" in meta.splitlines(), "MSA ranking dependency")
    files[DIST + "METADATA"] = meta + b"\n\n" + (ROOT / "README.md").read_bytes()
    programs = add_runtime(files, cpu, trees, DIST)
    files[DIST + "RECORD"] = wheel_record(files, DIST + "RECORD", lineterminator="\n")
    dest.mkdir(exist_ok=True)
    out = dest / f"opendde_kernel-{VERSION}-{tag}.whl"
    with zipfile.ZipFile(out, "x") as z:
        for n, b in sorted(files.items()):
            entry = zipfile.ZipInfo(n)
            entry.create_system = 3
            entry.external_attr = (0o100755 if n in programs else 0o100644) << 16
            z.writestr(entry, b, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    print(sha(out.read_bytes()), out.name)


def add_runtime(files, cpu, trees, dist):
    """Add the launcher, four verified GPU targets and the host adapter."""
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "portable"
        subprocess.run([sys.executable, "-B", str(ROOT / "src/runtime/portable/install.py"),
                        "--portable-only", "--dest", str(stage)], check=True, stdout=subprocess.DEVNULL)
        runtime = {p.relative_to(stage).as_posix(): p.read_bytes() for p in stage.rglob("*")
                   if p.is_file() and p.name != "inventory.json"}
    # Delay importing the general Python API for the packaged prediction CLI.
    runtime["__init__.py"] = runtime["portable/ode_portable/launch.py"]
    entry = dist + "entry_points.txt"
    files[entry] = _verify_and_update_entry_points(files[entry])
    programs = add_workers(runtime, cpu, trees) | {"opendde-kernel"}
    source = ROOT / "experiments/mixed-worker"
    raw = (source / ("raw" if cpu == "x86_64" else "raw-aarch64")).read_bytes()
    require(raw[:6] == b"\x7fELF\x02\x01" and
            int.from_bytes(raw[18:20], "little") == {"x86_64": 62, "aarch64": 183}[cpu], "wrong mixed CPU")
    require(not any("libpython" in dep or "libtorch_python" in dep for dep in elf_needed(raw)), "Python ABI")
    runtime["mixed/raw"] = raw
    runtime["mixed/core.txt"] = (source / "core.txt").read_bytes()
    programs.add("mixed/raw")
    runtime["inventory.json"] = (json.dumps({k: sha(v) for k, v in runtime.items()},
                                             sort_keys=True, indent=2) + "\n").encode()
    prefix = "opendde_runtime/"
    files.update({prefix + k: v for k, v in runtime.items()})
    return {prefix + name for name in programs}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--from-existing", action="store_true",
                   help="extract the pinned unmodified 1.0.0 ABI payload from an existing 1.1.0 wheel")
    p.add_argument("--cpu", choices=BASES, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("trees", type=Path, nargs=4, help="four directories containing built runtime manifests")
    args = p.parse_args()
    build(args.base, args.cpu, args.trees, args.dest, from_existing=args.from_existing)
