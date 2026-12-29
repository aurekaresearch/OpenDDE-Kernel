"""Single-host native prediction. Keep CUDA contexts in the child processes."""
from __future__ import annotations

import ctypes
import errno
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from a800.native.runtime.cli import CHECKPOINT, check_files, native_report
from a800.native.runtime.request import require

INTERNAL = ("ODE_CP_SESSION", "ODE_CP_RANK", "ODE_CP_WORLD", "ODE_SEED_SLOT")


def devices(value):
    parts = value.split(",")
    require(len(parts) in (1, 2, 4, 8) and all(re.fullmatch("[0-9]+", p) for p in parts),
            "provide 1, 2, 4 or 8 comma-separated CUDA ordinals")
    indices = tuple(map(int, parts))
    require(len(set(indices)) == len(indices), "duplicate CUDA ordinal")
    return indices


def schedule(count, degree):
    """One context group. Every rank consumes both seeds in input order."""
    require(count in (1, 2, 4, 8) and degree in (None, count),
            "--cp must match the number of selected devices")
    return count


def session_id(lib):
    unique = lib.ncclGetUniqueId
    unique.argtypes = [ctypes.c_void_p]
    unique.restype = ctypes.c_int
    block = ctypes.create_string_buffer(128)
    require(unique(ctypes.byref(block)) == 0, "NCCL bootstrap failed")
    return block.raw.hex()


def _stop(children):
    pending = [p for p in children if p.poll() is None]
    for p in pending:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    end = time.monotonic() + 5
    for p in pending:
        try:
            p.wait(timeout=max(0, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()


def _launch(commands, out, *, observe=None):
    children, done = [], {}

    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        for i, (cmd, env) in enumerate(commands):
            with (out / f"rank{i}.log").open("xb") as log:
                children.append(subprocess.Popen(cmd, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True))
        while len(done) != len(children):
            if observe is not None:
                observe()
            for i, p in enumerate(children):
                if i in done or p.poll() is None:
                    continue
                if p.returncode:
                    raise RuntimeError(f"worker {i} exited {p.returncode}, see {out}/rank{i}.log")
                done[i] = time.monotonic_ns()
            if len(done) < len(children):
                time.sleep(0.01)
    finally:
        primary = sys.exc_info()[1]
        try:
            _stop(children)
        except Exception as cleanup:
            if primary is None:
                raise
            primary.add_note(str(cleanup))
        finally:
            signal.signal(signal.SIGTERM, previous)
    return done


def report(text, req, degree, rank, *, sm=None):
    lines = [line.split() for line in text.splitlines() if line.strip()]

    def rows(key):
        return [v[1:] for v in lines if v[0] == key]

    def one(key):
        matches = rows(key)
        require(len(matches) == 1, f"expected one {key} per worker")
        return matches[0]

    n = req.n
    chunks = (n*n + 524287) // 524288
    require(degree in (2, 4, 8) and 0 <= rank < degree, "invalid context rank")
    steps = 2 * 10 * 48 * 2
    def local(length):
        q, m = divmod(length, degree)
        return q * rank + min(rank, m), q + int(rank < m)

    # Each independent band uses the same balanced row decomposition.
    split = n // (2 * degree) * degree if n*n*1024 >= 64 << 20 else 0
    ranges = []
    for offset, width in ((0, split), (split, n-split)):
        if width:
            start, count = local(width)
            ranges.append([f"start={offset+start}", f"count={count}"])
    require(rows("CP_RANGE") == ranges, "wrong physical attention rows")
    require(one("CP_ROWS") == [f"rank={rank}", f"world={degree}", f"n={n}",
            f"count={local(n)[1]}", f"steps={steps}"], "context coverage")
    tm = steps if n > 128 else 0
    require(one("CP_MATMUL") == [f"rank={rank}", f"tm={tm}", f"pt={tm//2*chunks}"],
            "projection coverage")
    # Count only exchanges split into two bands, not logical operations.
    # TM projection and BMM stay together: never subdivide a 128-channel shard.
    pitch = (n + 15) // 16 * 16
    tm_split = tm if degree == 2 and pitch*pitch*1024 >= 64 << 20 else 0
    pt_split = tm // 2 * sum(min(n*n - start, 524288)*1024 >= 64 << 20
                             for start in range(0, n*n, 524288))
    bands = [str(steps if split else 0), str(tm_split), str(pt_split)]
    require(one("CP_BANDS") == bands and one("CP_RESUME") == bands,
            "context band coverage")
    if sm == 80:
        require(one("MIXED_FULL") == ["0", "0", str(steps)] and not rows("MIXED_HASHES"),
                "unexpected mixed context schedule")
    native_report(text, req)
    seeds = req.seeds
    require([(line[0], line[1]) for line in lines if line[0] in ("START", "END")] ==
            [(event, str(seed)) for seed in seeds for event in ("START", "END")],
            "sequential seed execution")
    if tm:
        require(one("PRECISION207") == ["5", "10", "0", "0", "0"] and
                one("JOINT117")[:8] == ["five", str(n)] + ["960"]*5 + [str(960*chunks)]
                and one("FEED287") == [str(n), "960", "940"], "projection schedule")
    rng = [r[-1] for r in rows("START") + rows("END")]
    require(len(set(rng)) == 2*len(seeds) and all(re.fullmatch("[a-f0-9]{64}", h) for h in rng),
            "missing RNG states")
    return dict(rank=rank, degree=degree, seeds=list(seeds), rng=rng,
                orders=rows("ORDER"), family=rows("ROUTE")[0][0])


def _verify_group_outputs(root, req, reports):
    """Check the replicas before removing rank-private directories."""
    expected = req.outputs()
    for i, row in enumerate(reports):
        folder = root / str(i)
        require(folder.is_dir() and not folder.is_symlink(), f"missing rank {i} output")
        require(row["rank"] == i and list(req.seeds) == row["seeds"], "rank assignment")
        found = set()
        for p in folder.rglob("*"):
            require(not p.is_symlink(), f"linked rank {i} output")
            if not p.is_dir():
                require(p.is_file() and p.stat().st_size, f"invalid rank {i} output")
                found.add(p.relative_to(folder).as_posix())
        require(found == expected, f"wrong rank {i} output inventory")
        row["files_verified"] = len(found)
        if not row["rank"]:
            continue
        leader = root / "0"
        for name in sorted(expected):
            # Full confidence matrices can be very large. Bound host memory.
            _equal_files(leader / name, folder / name, f"rank {i} differs at {name}")
        row["files_matched_to_leader"] = len(found)


def _equal_files(source, target, error):
    with source.open("rb") as a, target.open("rb") as b:
        while True:
            chunk = a.read(1024 * 1024)
            require(chunk == b.read(1024 * 1024), error)
            if not chunk:
                return


def _publish(leader, target, req):
    """Publish a verified leader. On filesystems without cross-directory
    rename, run.json completed=true is the commit point for readers.
    """
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    try:
        leader.rename(target)
        return "rename"
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS):
            raise

    target.mkdir()
    try:
        for name in sorted(req.outputs()):
            src, dst = leader / name, target / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as a, dst.open("xb") as b:
                shutil.copyfileobj(a, b, length=1024 * 1024)
            _equal_files(src, dst, f"published output differs at {name}")
        check_files(req, target, "native")
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return "verified_copy"


def run(worker, args, req, uuids, degree, sm, begin):
    # choose() has authenticated this launcher's bytes against inventory.json.
    rt = worker.parent
    require(not any(k == "runtime" or k.startswith("runtime.") for k in sys.modules),
            "parallel prediction requires a fresh interpreter")
    sys.path.insert(0, str(rt))
    try:
        from runtime.cli import verify
        manifest = verify(rt)
    finally:
        sys.path.pop(0)
    ck = args.checkpoint.resolve(strict=True)
    require(ck.is_file(), "missing checkpoint")
    site = Path(importlib.metadata.distribution("torch").locate_file("torch")).resolve()
    nccl = site.parent / "nvidia/nccl/lib"
    paths = [site / "lib", site.parent / "nvidia/cu13/lib", nccl]
    env = dict(os.environ, ODE_RANK_PYTHON=sys.executable,
               ODE_JOINT117="all5", LD_BIND_NOW="1",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    env["LD_LIBRARY_PATH"] = ":".join([str(p) for p in paths] +
                                     list(filter(None, env.get("LD_LIBRARY_PATH", "").split(":"))))
    # PCIe Blackwell peers can support CUDA IPC while NCCL's automatic
    # threshold chooses host staging. Permit peers across a host bridge;
    # NCCL still checks actual peer access. Never replace user policy.
    if sm == 120 and "NCCL_P2P_DISABLE" not in env:
        env.setdefault("NCCL_P2P_LEVEL", "PHB")
    require(len(uuids) == degree and degree in (2, 4, 8), "context group size")
    soname = "libnccl.so.2"
    lib = ctypes.CDLL(str(nccl / soname) if (nccl / soname).is_file() else soname)
    comm = session_id(lib)
    out = args.output.absolute()
    out.mkdir(parents=True, exist_ok=False)
    status = dict(completed=False, selected="native", runtime_sha256=manifest, sm=sm,
                  n=req.n, inputs=req.hashes, seeds=req.seeds, seed_parallel=1,
                  context_parallel=degree, devices=list(args.ordinals), cycles=10, steps=25,
                  samples=5, compression=False, early_stop=False, full_width=True,
                  communication_policy=dict(p2p_level=env.get("NCCL_P2P_LEVEL"),
                                            p2p_disable=env.get("NCCL_P2P_DISABLE")),
                  checkpoint_sha256_expected=CHECKPOINT)
    try:
        root = Path(tempfile.mkdtemp(dir=out))
        try:
            commands = []
            for rank, uuid in enumerate(uuids):
                child = dict(env, CUDA_VISIBLE_DEVICES=uuid, ODE_CP_SESSION=comm,
                             ODE_CP_WORLD=str(degree), ODE_CP_RANK=str(rank),
                             NCCL_SOCKET_IFNAME="lo", NCCL_IB_DISABLE="1")
                commands.append((req.command(rt, ck, uuid, root / str(rank), "run"), child))
            done = _launch(commands, out)
            reports = []
            for rank in range(degree):
                row = report((out / f"rank{rank}.log").read_text(), req, degree, rank, sm=sm)
                if rank:
                    require(all(row[k] == reports[0][k] for k in ("rng", "orders", "family")),
                            "inconsistent context ranks")
                row["done_ns"] = done[rank]
                reports.append(row)
            _verify_group_outputs(root, req, reports)
            status["output_files"] = check_files(req, root / "0", "native")
            status["recovery_path"] = str(root / "0")
            status["publication"] = _publish(root / "0", out / "predictions", req)
            del status["recovery_path"]
        finally:
            if "recovery_path" not in status:
                shutil.rmtree(root)
        status.update(reports=reports, completed=True, effective_cycles=[10, 10])
    finally:
        status["entry_ns"] = time.monotonic_ns() - begin
        (out / "run.json").write_text(json.dumps(status, allow_nan=False, indent=2) + "\n")
    print(json.dumps(status, allow_nan=False))
