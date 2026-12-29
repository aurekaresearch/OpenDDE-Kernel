"""Optional installed-bundle selector. No CUDA init; props come from device.query.

Install a complete generated runtime in <base>/native-<host>-sm<sm>.
A missing target is a pre-execution decline. A broken or cross-wired target
is a packaging error, never a reason to launch a second backend.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path


def choose(base, sm, *, props=None, n=None):
    """Return opendde-kernel path, or None. props=None is for planning only."""
    host = platform.machine()
    em = {"aarch64": 183, "x86_64": 62}.get(host)
    if platform.system() != "Linux" or em is None or sm not in (80, 90, 100, 120):
        return None
    if n is not None and (type(n) is not int or n <= 0):
        raise ValueError("missing input geometry")
    if props is not None:
        if (props["major"], props["minor"]) != divmod(sm, 10):
            raise ValueError("device target mismatch")
        if (props["warp"] != 32 or props["sm_count"] <= 0 or
                props["shared"] < 99328 or props["capacity"] <= 0):
            return None
    base = Path(base).resolve(strict=True)
    root = base / f"native-{host}-sm{sm}"
    if not root.exists() and not root.is_symlink():
        return None
    if root.resolve(strict=True) != root:
        raise ValueError("unexpected runtime location")
    manifest = root/"manifest.json"
    if manifest.is_symlink():
        raise ValueError("unexpected manifest location")
    data = manifest.read_bytes()
    inventory = json.loads((base/"inventory.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != inventory[manifest.relative_to(base).as_posix()]:
        raise ValueError("native manifest changed")
    spec = json.loads(data)
    if (spec["host"], spec["target_sm"], spec["schema"], spec["image_bank"]) != (
        host, sm, 1, {
            80: "cfc14f4088a20587ab0824f6a6e9a3cc0d574575c3c4e2ec8cbc1bffddee41cb",
            90: "a6b6b17850283f92d58937345b156846b6643862d1fee2528ee6b31fba1ee06d",
            100: "e7387035191d7b9980c874cf82ca5063c41c12a0d10ea5aa0cbc9c548c1c6291",
            120: "17a08afc450409ed3a325534ebaa80bd45aea52d9b90272ba14c02c5bf2f2dde",
        }[sm]
    ):
        raise ValueError("unexpected build identity")
    if spec.get("capacity_policy") != "cuda-allocator-v1":
        raise ValueError("incompatible native capacity policy")
    for name in ("entry","worker-small","worker-medium","worker-large"):
        f = root/name
        if f.resolve(strict=True) != f:
            raise ValueError("unexpected native worker location")
        with f.open("rb") as stream:
            h = stream.read(20)
        if h[:7] != b"\x7fELF\2\1\1" or int.from_bytes(h[18:20],"little") != em:
            raise ValueError("native CPU architecture mismatch")
    # Validate Python before transfer. The inner launcher validates all
    # assets, executables and Python files again before worker execution.
    for name in ("opendde-kernel","runtime/__init__.py","runtime/cli.py",
                 "runtime/device.py","runtime/request.py"):
        f = root/name
        if f.resolve(strict=True) != f or hashlib.sha256(f.read_bytes()).hexdigest() != spec["launcher"][name]:
            raise ValueError("native launcher mismatch")
    return root/"opendde-kernel"


def host_compatible():
    """Check installed libtorch and host ABI without initializing PyTorch or CUDA."""
    import ast
    import ctypes
    import importlib.metadata as metadata

    machine = platform.machine()
    floors = {"x86_64": ((2, 34), 29), "aarch64": ((2, 38), 32)}
    if machine not in floors or platform.system() != "Linux":
        return False
    floor, std = floors[machine]
    try:
        family, version = platform.libc_ver()
        if family != "glibc" or tuple(map(int, version.split("."))) < floor:
            return False
        ctypes.CDLL("libcrypto.so.3")
        ctypes.CDLL("libstdc++.so.6")
        # GLIBCXX version labels are absolute ELF symbols at address zero.
        # They cannot be resolved as functions with ctypes.
        mappings = Path("/proc/self/maps").read_text().splitlines()
        lib = next((Path(line.split(maxsplit=5)[5]) for line in mappings
                    if "/libstdc++.so.6" in line), None)
        if lib is None or f"GLIBCXX_3.4.{std}\0".encode() not in lib.read_bytes():
            return False
        dist = metadata.distribution("torch")
        if dist.version.split("+")[0] != "2.12.1":
            return False
        root = Path(dist.locate_file("torch")).resolve(strict=True)
        values = {}
        for stmt in ast.parse((root / "version.py").read_bytes()).body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                key = stmt.targets[0]
            elif isinstance(stmt, ast.AnnAssign):
                key = stmt.target
            else:
                continue
            if isinstance(key, ast.Name) and key.id in ("__version__", "cuda"):
                values[key.id] = ast.literal_eval(stmt.value)
        return (values == {"__version__": "2.12.1+cu130", "cuda": "13.0"}
                and all((root / "lib" / name).is_file() for name in
                        ("libtorch_cpu.so", "libtorch_cuda.so", "libc10.so", "libc10_cuda.so")))
    except (metadata.PackageNotFoundError, OSError, AttributeError, ValueError, SyntaxError):
        return False
