"""Isolated rank entry. No user site, .pth, foreign kernel or automatic builds."""
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import runpy
import sys


def cpu_slice(allowed, rank, size):
    cpus = sorted(allowed)
    if not cpus or size not in (2, 4) or not 0 <= rank < size:
        raise ValueError("invalid row worker CPU allocation")
    # Stay inside the launcher's inherited cpuset. In a very small allocation
    # the ranks share CPUs, never widen affinity to unassigned cores.
    if len(cpus) < size:
        return {cpus[rank % len(cpus)]}
    left = rank * len(cpus) // size
    right = (rank + 1) * len(cpus) // size
    return set(cpus[left:min(left + 4, right)])


def main():
    import os
    if sys.platform == "linux":
        cpus = cpu_slice(os.sched_getaffinity(0), int(os.environ["LOCAL_RANK"]),
                         int(os.environ["LOCAL_WORLD_SIZE"]))
        os.sched_setaffinity(0, cpus)
        if os.sched_getaffinity(0) != cpus:
            raise RuntimeError("row worker CPU affinity mismatch")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = str(len(cpus))
        print("row worker CPU count:", len(cpus), flush=True)
    if not (sys.flags.no_site and sys.flags.no_user_site and sys.flags.isolated):
        raise RuntimeError("row worker requires -I -S")
    spec = json.loads(Path(sys.argv[1]).read_bytes())
    root = Path(spec["root"])
    sys.prefix, sys.exec_prefix = spec["prefix"], spec["exec_prefix"]
    sys.path[:] = [str(root), *spec["paths"]]
    for name, digest in spec["members"].items():
        p = root / name
        if p.resolve(strict=True) != p or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"row worker changed: {name}")
    found = importlib.util.find_spec("opendde_kernel")
    if found is None or Path(found.origin).resolve() != root/"opendde_kernel/__init__.py":
        raise RuntimeError("foreign kernel package")
    if importlib.metadata.version("opendde-kernel") != "1.1.0rc2":
        raise RuntimeError("unexpected row worker release")
    sys.argv = ["runner.batch_inference", *sys.argv[2:]]
    runpy.run_module("runner.batch_inference", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
