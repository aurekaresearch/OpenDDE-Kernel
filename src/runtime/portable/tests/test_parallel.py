"""Launcher tests run without libcuda, libnccl or access to weights."""
from pathlib import Path
import json
import os
import sys
from types import SimpleNamespace

import pytest
from ode_portable import parallel
from ode_portable.entry import main, parse


@pytest.mark.parametrize("count", [1, 2, 4, 8])
@pytest.mark.parametrize("cp", [None, 1, 2, 4, 8])
def test_context_only(count, cp):
    if cp is None or cp == count:
        assert parallel.schedule(count, cp) == count
    else:
        with pytest.raises(ValueError):
            parallel.schedule(count, cp)


@pytest.mark.parametrize("s", ["0,00", "0,1,0,3", "0,1,2", "0,", "-1", "0,A", ""])
def test_disallow_duplicate_or_ambiguous_devices(s):
    with pytest.raises(ValueError):
        parallel.devices(s)


def test_plan(tmp_path, capsys):
    seq = "ACDEFGHIKLMNPQRSTVWY" * 23
    (tmp_path / "a").write_text(">query\n" + seq + "\n")
    job = tmp_path / "job.json"
    job.write_text(json.dumps([dict(name="target", sequences=[dict(proteinChain=dict(
        sequence=seq, count=1, pairedMsaPath="a", unpairedMsaPath="a"))])]))
    args = ["--devices", "7,3,1,4", "--", "pred", "-i", str(job), "--plan"]
    for extra, wanted in (([], (1, 4)), (["--cp", "4"], (1, 4))):
        main(tmp_path, extra + args)
        plan = json.loads(capsys.readouterr().out)
        assert not plan["gpu_executed"]
        assert plan["devices"] == [7, 3, 1, 4]
        assert (plan["seed_parallel"], plan["context_parallel"]) == wanted
    with pytest.raises(ValueError):
        main(tmp_path, ["--cp", "1", *args])
    with pytest.raises(ValueError):
        main(tmp_path, ["--cp", "2", *args])
    for option in ("--early-stop", "--attn-compression", "--portable"):
        with pytest.raises(SystemExit):
            parse([option, *args])


@pytest.mark.parametrize("degree", [2, 4, 8])
def test_uneven_rank_receipt(degree):
    req = SimpleNamespace(n=301, seeds=(7, 23), seed_text="7,23")
    route = "ROUTE medium N=301 seeds=7,23"
    rank = degree - 1
    count = req.n // degree
    band = (req.n // (degree * 2)) * degree
    start = band - band // degree
    tail = (req.n - band) // degree
    s = f"""{route}
{route}
WEIGHTS 4483 93 342
START 7 301 {'0'*64}
MSA 10 2
REFINER 42
GRAPH 1 1 2 1 24 192 768 1
ORDER 7 10 0 2 1 4 3
OUTPUT 7 5 5 5
END 7 {'1'*64}
START 23 301 {'2'*64}
MSA 10 2
REFINER 84
GRAPH 2 1 2 1 24 192 768 1
ORDER 23 10 0 2 1 4 3
OUTPUT 23 5 5 5
END 23 {'3'*64}
CP_MATMUL rank={rank} tm=1920 pt=960
CP_BANDS 1920 {1920 if degree == 2 else 0} 960
CP_RESUME 1920 {1920 if degree == 2 else 0} 960
CP_ROWS rank={rank} world={degree} n=301 count={count} steps=1920
CP_RANGE start={start} count={band//degree}
CP_RANGE start={req.n-tail} count={tail}
RANGE23 301 960 960 960 {'4'*64} {'5'*64}
FEED287 301 960 940
PRECISION207 5 10 0 0 0
JOINT117 five 301 960 960 960 960 960 960
DEVICE 10 1 2 3 960
CLOSED run
"""
    assert parallel.report(s, req, degree, rank)["seeds"] == [7, 23]
    base = "MIXED_FULL 0 0 1920\n"
    assert parallel.report(base+s, req, degree, rank, sm=80)["seeds"] == [7, 23]
    for wrong in ("", base+base, "MIXED_FULL 1536 1536 384\n", "MIXED_HASHES bad\n"+base):
        with pytest.raises(ValueError):
            parallel.report(wrong+s, req, degree, rank, sm=80)
    for key in ("CP_RANGE", f"start={req.n-tail}", "CLOSED run", "WEIGHTS", "OUTPUT", "START", "CP_ROWS", f"start={start}",
                "CP_MATMUL", "CP_BANDS", "CP_RESUME", "pt=960", "steps=1920", "ORDER", "FEED287", "REFINER"):
        with pytest.raises(ValueError):
            parallel.report(s.replace(key, "invalid"), req, degree, rank)
    with pytest.raises(ValueError):
        parallel.report(s, req, degree, 0)
    if degree == 4:
        with pytest.raises(ValueError, match="band coverage"):
            parallel.report(s.replace("1920 0 960", "1920 1920 960"), req, degree, rank)
    lines = s.splitlines()
    lines[9], lines[10] = lines[10], lines[9]
    with pytest.raises(ValueError, match="sequential"):
        parallel.report("\n".join(lines), req, degree, rank)


def test_failed_peer_is_reaped(tmp_path):
    cmd = lambda s: ([sys.executable, "-B", "-c", s], dict(os.environ))
    with pytest.raises(RuntimeError, match="worker 1 exited 42"):
        parallel._launch([cmd("import time; time.sleep(60)"), cmd("raise SystemExit(42)")], tmp_path)
    assert (tmp_path / "rank1.log").is_file()


@pytest.mark.parametrize("degree", [2, 4, 8])
def test_rank_results(tmp_path, degree):
    seeds = (12, 123)
    names = {f"target/seed_{seed}/predictions/{slot}.{suffix}"
             for seed in seeds for slot in range(5) for suffix in ("cif", "score.json", "full.json")}
    req = SimpleNamespace(name="target", seeds=seeds, outputs=lambda: names)
    rows = []
    for i in range(degree):
        rows.append(dict(rank=i, seeds=list(seeds)))
        for name in names:
            p = tmp_path / str(i) / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(name)
    parallel._verify_group_outputs(tmp_path, req, rows)
    for row in rows:
        assert row["files_verified"] == 30
        assert row.get("files_matched_to_leader", 0) == (30 if row["rank"] else 0)
    p.unlink()
    with pytest.raises(ValueError, match="inventory"):
        parallel._verify_group_outputs(tmp_path, req, rows)
    p.symlink_to(tmp_path / "0")
    with pytest.raises(ValueError, match="linked"):
        parallel._verify_group_outputs(tmp_path, req, rows)
    p.unlink()
    if degree > 1:
        leader = tmp_path / "0" / p.relative_to(tmp_path / str(i))
        same = b"x" * 1048576
        for first, last in [(same + b"a", same + b"b"), (same, same + b"b"), (same + b"b", same)]:
            leader.write_bytes(first)
            p.write_bytes(last)
            with pytest.raises(ValueError, match="differs"):
                parallel._verify_group_outputs(tmp_path, req, rows)


@pytest.mark.parametrize("degree", [2, 4])
@pytest.mark.parametrize("sm, supplied, wanted", [
    (120, {}, "PHB"),
    (120, {"NCCL_P2P_LEVEL": "PIX"}, "PIX"),
    (120, {"NCCL_P2P_DISABLE": "1"}, None),
    (120, {"NCCL_P2P_DISABLE": "0"}, None),
    (80, {}, None), (90, {}, None), (100, {}, None),
])
def test_context_launch_transport_policy(tmp_path, monkeypatch, degree, sm, supplied, wanted):
    """Exercise the real launch construction; no CUDA/NCCL call or model runs."""
    import ctypes
    import time
    rt = tmp_path / "worker-tree"
    (rt / "runtime").mkdir(parents=True)
    (rt / "runtime/__init__.py").write_text("")
    (rt / "runtime/cli.py").write_text("def verify(root): return 'test-manifest'\n")
    checkpoint = tmp_path / "empty-test-checkpoint"
    checkpoint.touch()
    args = SimpleNamespace(checkpoint=checkpoint, output=tmp_path / "out",
                           ordinals=tuple(range(degree)))
    req = SimpleNamespace(n=257, hashes=["a"*64, "b"*64, "c"*64], seeds=(101, 102),
                          command=lambda *a: ["unused-worker", "--seeds", "101,102"])
    for key in ("NCCL_P2P_LEVEL", "NCCL_P2P_DISABLE"):
        monkeypatch.delenv(key, raising=False)
    for key, value in supplied.items():
        monkeypatch.setenv(key, value)

    def unique_id(ptr):
        ctypes.memset(ptr, 0, 128)
        return 0

    monkeypatch.setattr(parallel.ctypes, "CDLL", lambda *a: SimpleNamespace(ncclGetUniqueId=unique_id))
    monkeypatch.setattr(parallel.importlib.metadata, "distribution",
                        lambda name: SimpleNamespace(locate_file=lambda part: tmp_path / "torch"))
    observed = []

    def at_launch(commands, out):
        observed.extend(commands)
        raise RuntimeError("test stops before launching a worker")

    monkeypatch.setattr(parallel, "_launch", at_launch)
    try:
        with pytest.raises(RuntimeError, match="test stops before"):
            parallel.run(rt / "worker", args, req,
                         [f"GPU-test-{i}" for i in range(degree)], degree, sm, time.monotonic_ns())
    finally:
        for key in list(sys.modules):
            if key == "runtime" or key.startswith("runtime."):
                del sys.modules[key]
    assert len(observed) == degree
    for rank, (cmd, env) in enumerate(observed):
        assert env.get("NCCL_P2P_LEVEL") == wanted
        assert env.get("NCCL_P2P_DISABLE") == supplied.get("NCCL_P2P_DISABLE")
        assert env["CUDA_VISIBLE_DEVICES"] == f"GPU-test-{rank}"
        assert env["ODE_CP_WORLD"] == str(degree) and env["ODE_CP_RANK"] == str(rank)
        assert "ODE_SEED_SLOT" not in env and cmd[-1] == "101,102"
    status = json.loads((args.output / "run.json").read_text())
    assert not status["completed"] and status["seed_parallel"] == 1
    assert status["communication_policy"] == {
        "p2p_level": wanted, "p2p_disable": supplied.get("NCCL_P2P_DISABLE")}


@pytest.mark.parametrize("kind", ["rename", "EINVAL", "EXDEV", "EOPNOTSUPP", "EACCES", "disk_full", "short"])
def test_verified_publication(tmp_path, monkeypatch, kind):
    import errno
    leader = tmp_path / "scratch/0"
    target = tmp_path / "predictions"
    blobs = {"job/file": b"full" * 300000, "job/sub/data": b"xyz"}
    req = SimpleNamespace(name="job", outputs=lambda: set(blobs))
    for name, data in blobs.items():
        p = leader / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def fail_rename(src, dst):
        assert src == leader and dst == target
        raise OSError(getattr(errno, kind, errno.EINVAL), "injected directory rename failure")

    if kind != "rename":
        monkeypatch.setattr(Path, "rename", fail_rename)
    if kind in ("disk_full", "short"):
        def partial(a, b, length):
            b.write(a.read(3))
            if kind == "disk_full":
                raise OSError(errno.ENOSPC, "injected")
        monkeypatch.setattr(parallel.shutil, "copyfileobj", partial)
    if kind in ("EACCES", "disk_full", "short"):
        with pytest.raises(ValueError if kind == "short" else OSError):
            parallel._publish(leader, target, req)
        assert not target.exists()
        assert all((leader / k).read_bytes() == v for k, v in blobs.items())
    else:
        mode = parallel._publish(leader, target, req)
        assert mode == ("rename" if kind == "rename" else "verified_copy")
        assert all((target / k).read_bytes() == v for k, v in blobs.items())
        with pytest.raises(FileExistsError):
            parallel._publish(leader, target, req)
