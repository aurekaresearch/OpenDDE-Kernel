"""Verify installed worker bytes and run every native host planner without a GPU."""
from __future__ import annotations
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    cpu = platform.machine()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--core", type=Path)
    args = parser.parse_args()
    if args.wheel or args.core:
        if not (args.wheel and args.core):
            parser.error("--wheel and --core must be given together")
        from verify_wheels import audit
        wheel = args.wheel
        report = audit(wheel, cpu, expected_core=hashlib.sha256(args.core.read_bytes()).hexdigest())
        wheel_sha = report["wheel_sha256"]
    else:
        root = Path(__file__).resolve().parents[1]
        index = json.loads((root/"wheels/manifest.json").read_bytes())[cpu]
        wheel = root / "wheels" / index["filename"]
        wheel_sha = index["sha256"]
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == wheel_sha
    dist = metadata.distribution("opendde-kernel")
    assert wheel.name.startswith(f"opendde_kernel-{dist.version}-")
    runtime = Path(dist.locate_file("opendde_runtime")).resolve()
    cmd = Path(shutil.which("opendde-kernel")).resolve(strict=True)
    assert cmd.parent == Path(sys.executable).parent.resolve()
    with zipfile.ZipFile(wheel) as z:
        members = [m for m in z.namelist() if m.startswith(("opendde_kernel/", "opendde_runtime/"))]
        assert members
        for m in members:
            assert Path(dist.locate_file(m)).read_bytes() == z.read(m), m
    sys.path.insert(0, str(runtime/"portable"))
    from ode_portable.native_dispatch import choose, host_compatible
    sys.path.insert(0, str(runtime))
    from ode_portable.multimodal import available, _cpp_payload
    if host_compatible():
        site = Path(metadata.distribution("torch").locate_file("torch")).resolve().parent
        libs = [site/"torch/lib", *sorted(site.glob("nvidia/*/lib"))]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LD_LIBRARY_PATH=os.pathsep.join(map(str, libs)))
        probe = subprocess.run([runtime/"mixed/raw"], env=env, text=True, capture_output=True, timeout=40)
        assert probe.returncode == 1 and "native-dir checkpoint catalog" in probe.stderr, probe.stderr
    counts = parallel_plans = 0
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for flag in ("-h", "--help"):
            help_text = subprocess.check_output([cmd, flag], cwd=d, text=True)
            for word in ("--devices", "--cp-low-memory", "--attn-compression",
                         "--early-stop", "-- pred"):
                assert word in " ".join(help_text.split()), word
        for sm in (80, 90, 100, 120):
            worker = choose(runtime, sm)
            assert worker and worker.parent.name == f"native-{cpu}-sm{sm}"
            assert available(runtime, sm) == worker.parent
            assert _cpp_payload(runtime, worker.parent, sm) == (runtime/"mixed/raw", runtime/"mixed/core.txt")
            try:
                _cpp_payload(runtime, worker.parent, 90 if sm == 80 else 80)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted a mismatched SM")
            for binary in ("entry", "worker-large", "worker-medium", "worker-small"):
                assert os.access(worker.parent / binary, os.X_OK)
            for n in (127, 128, 129, 723, 724, 725, 726, 801, 1447, 1448, 1449):
                props = dict(major=sm//10, minor=0, warp=32, sm_count=80, shared=99328)
                for gib in (16, 24, 48, 64, 72, 80):
                    assert choose(runtime, sm, props=dict(props, capacity=gib << 30), n=n) == worker
                assert choose(runtime, sm, props=dict(props, capacity=0), n=n) is None
            for n, flags in ((127, []), (63, ["--early-stop"]), (100, ["--attn-compression"]),
                             (128, ["--early-stop", "--attn-compression"]),
                             (129, ["--early-stop", "--attn-compression"]),
                             (399, ["--attn-compression"]), (799, ["--early-stop"]),
                             (801, ["--early-stop", "--attn-compression"]),
                             (1449, ["--early-stop", "--attn-compression"])):
                seq = "ACDEFGHIKLMNPQRSTVWY" * (n//20+1)
                (d/"q.a3m").write_text(">query\n"+seq[:n]+"\n")
                (d/"u.a3m").write_bytes((d/"q.a3m").read_bytes())
                job = d/"job.json"
                job.write_text(json.dumps([dict(name="plan",sequences=[dict(proteinChain=dict(
                    id=["A"],sequence=seq[:n],count=1,pairedMsaPath="q.a3m",unpairedMsaPath="u.a3m"))])]))
                args = [*flags, "--", "pred", "-i", job, "--seeds", "101,102", "--plan"]
                r = json.loads(subprocess.check_output([cmd, "--target-sm", str(sm), *args], cwd=d))
                assert r["n"] == n and r["installed_native_targets"] == [sm] and not r["gpu_executed"]
                assert r["native_options_supported"] and r["native_if_eligible"]
                assert r["compression"] == ("--attn-compression" in flags)
                assert r["early_stop"] == ("--early-stop" in flags)
                child = subprocess.run([sys.executable, "-B", worker, *args], cwd=d, capture_output=True)
                if child.returncode:
                    raise RuntimeError(child.stderr.decode()[-1000:])
                plan = json.loads(child.stdout)
                assert plan["selected"] == "native" and plan["worker_exit"] == 0, plan
                assert plan["details"][-1].startswith("ROUTE ") and plan["n"] == n
                if n <= 128:
                    assert plan["details"][-1].startswith("ROUTE small ")
                counts += 1
                if not flags:
                    for degree in (2, 4, 8):
                        ordinals = list(range(degree))
                        plan = json.loads(subprocess.check_output(
                            [cmd, "--target-sm", str(sm), "--devices", ",".join(map(str, ordinals)),
                             "--cp", str(degree), *args], cwd=d))
                        assert plan["context_parallel"] == degree and plan["seed_parallel"] == 1
                        assert plan["devices"] == ordinals and plan["inputs"] == r["inputs"]
                        assert plan["installed_native_targets"] == [sm] and plan["native_if_eligible"]
                        assert not plan["gpu_executed"]
                        parallel_plans += 1
    print(json.dumps(dict(arch=cpu, sha=wheel_sha, installed_members=len(members),
                          host_plans=counts, context_plans=parallel_plans, native_environment=host_compatible(), gpu_executed=False)))


if __name__ == "__main__":
    main()
