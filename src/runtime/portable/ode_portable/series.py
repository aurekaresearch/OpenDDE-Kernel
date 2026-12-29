"""Opt-in sequential batch using one existing native worker, not a persistent service."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from a800.native.runtime import device
from a800.native.runtime.request import Request, require

from . import native_dispatch, parallel


def parse(argv):
    p = argparse.ArgumentParser(
        prog="opendde-kernel --series", allow_abbrev=False,
        description="1–64 same-family JSON jobs, single native GPU, full depth, "
                    "no compression, early stop, CP or fallback. Repeat -i in order.")
    p.add_argument("--series", action="store_true", required=True)
    p.add_argument("--devices", default="0")
    p.add_argument("--target-sm", type=int, choices=(80, 90, 100, 120), help="only with --plan")
    split = argv.index("--") if "--" in argv else len(argv)
    opt = p.parse_args(argv[:split])
    if not re.fullmatch("[0-9]+", opt.devices) or argv[split:split+2] != ["--", "pred"]:
        p.error("expected one device and -- pred")
    job = argparse.ArgumentParser(prog=p.prog+" -- pred", allow_abbrev=False, description=p.description)
    job.add_argument("-i", "--input", type=Path, action="append", required=True)
    job.add_argument("-o", "--output", type=Path, required=True, help="fresh directory; children 0, 1, ...")
    job.add_argument("--root", type=Path, help="defaults to each input's parent")
    job.add_argument("--seeds", help="override each input's two seeds")
    job.add_argument("--checkpoint", type=Path)
    job.add_argument("--plan", action="store_true", help="installed native CPU checks, requires --target-sm")
    args = job.parse_args(argv[split+2:])
    if len(args.input) > 64 or args.plan != (opt.target_sm is not None):
        job.error("maximum 64 jobs; --plan and --target-sm must be used together")
    if not args.plan and not args.checkpoint:
        root = os.environ.get("OPENDDE_ROOT_DIR")
        if not root:
            job.error("need --checkpoint or OPENDDE_ROOT_DIR")
        args.checkpoint = Path(root)/"checkpoint/opendde_v2.pt"
    args.device = int(opt.devices)
    args.sm = opt.target_sm
    return args


def family(n):
    # Same hint as entry.cpp; the worker still inspects every complete request.
    return "small" if n <= 128 else "medium" if n*n <= 524288 else "large"


def command(rt, reqs, dirs, ck, uid, plan):
    groups = [r.command(rt, ck, uid, out/"predictions", "run")[1:]
              for r, out in zip(reqs, dirs, strict=True)]
    require(1 <= len(groups) <= 64 and all(len(g) == 13 for g in groups), "bad series frame")
    require(len({family(r.n) for r in reqs}) == 1, "series requires one native worker family")
    return [str(rt/("worker-" + family(reqs[0].n))),
            "--series-plan" if plan else "--series", *(s for g in groups for s in g)]


def reports(text, err, reqs, plan, cli):
    """Yield closed requests in order. Never turn a partial worker into a pass."""
    lines = iter(text.splitlines())
    require(next(lines, "") == f"SERIES_READY {len(reqs)}", "missing series admission")
    mem = [line.split()[1:] for line in err.splitlines() if line.startswith("SERIES20_MEM ")]
    rng = {}
    for i, req in enumerate(reqs):
        require(next(lines, "") == f"SERIES_BEGIN {i}", f"missing begin {i}")
        rows = []
        for line in lines:
            if line.startswith("SERIES_"):
                break
            rows.append(line)
        else:
            raise ValueError(f"unclosed request {i}")
        f = family(req.n)
        require(len(rows) >= 2 and rows[0] == rows[1] and
             rows[0].startswith(f"ROUTE {f} N={req.n} ") and
             rows[0].endswith("seeds="+req.seed_text), "route changed")
        if plan:
            require(len(rows) == 4, "plan row count")
            for seed, row in zip(req.seeds, rows[2:]):
                m = re.fullmatch(fr"PLAN {seed} depth=(\d+) sampled=(\d+) fields=118", row)
                require(m and 1 <= int(m[1]) <= 16384 and int(m[2]) == min(1280, int(m[1])), "plan depth")
            record = {"plan": rows}
        else:
            report = cli.native_report("\n".join(rows), req, 0)
            for row in rows:
                if row.startswith("START "):
                    _, seed, *_, initial = row.split()
                    require(rng.setdefault(seed, initial) == initial, "resident RNG re-seed mismatch")
            hits = [s for s in rows if s.startswith("RES19 ")]
            require(hits == [f"RES19 {i+1} 1 {i} 2515 858488832"], "resident inventory or hits")
            require(line.startswith(f"SERIES_NS {i} ") and len(line.split()) == 3, "duration header")
            ns = int(line.split()[2])
            require(ns > 0 and i < len(mem), "missing memory or time")
            ordinal, size, used, reserved, free, capacity = map(int, mem[i])
            require(ordinal == i and 0 < size <= used <= reserved <= capacity and
                 0 <= free <= capacity and mem[i][1] == mem[0][1], "resident memory mismatch")
            record = dict(**report, selected="native", series_ns=ns, resident_bytes=size,
                          allocated=used, reserved=reserved, free=free, capacity=capacity)
            line = next(lines, "")
        require(line == f"SERIES_END {i}", "series fence")
        yield record
    require(next(lines, None) is None, "extra stdout")
    if not plan:
        tags = [s for s in err.splitlines() if s.startswith(("STRICT20 ", "AUTH20 ", "RES19_AUTH "))]
        require(len(mem) == len(reqs) and len(tags) == len(reqs)+1 and
             tags[0].startswith("STRICT20 verified=4483 loaded=4482 layers=48 ") and
             tags[1:] == ["AUTH20 extents=61 whole=1 bytes=2043703343"] +
                         ["RES19_AUTH reused=1"]*(len(reqs)-1), "checkpoint not authenticated once")


def _installed(base, args):
    require(os.environ.get("TRITON_INTERPRET", "0") == "0", "interpreter is test-only")
    forbidden = (*parallel.INTERNAL, "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE",
                 "ODE_OPTIONS375", "OPENDDE_TRUNK_CACHE")
    require(not any(k in os.environ for k in forbidden) and
            os.environ.get("ODE_JOINT117", "all5") == "all5", "series requires default single-GPU settings")
    require(native_dispatch.host_compatible(), "series requires compatible installed native libraries")
    uid, props = ("CPU", None) if args.plan else device.query(args.device)
    sm = args.sm if args.plan else 10*props["major"]+props["minor"]
    worker = native_dispatch.choose(base, sm, props=props)
    require(worker is not None, f"series requires a native worker for sm_{sm}")
    rt = worker.parent
    require(not any(k == "runtime" or k.startswith("runtime.") for k in sys.modules),
            "series requires a fresh interpreter")
    sys.path.insert(0, str(rt))
    try:
        from runtime import cli
        require(Path(cli.__file__).resolve() == rt/"runtime/cli.py", "wrong native launcher")
        pin = cli.verify(rt)
    finally:
        sys.path.pop(0)
    site = Path(importlib.metadata.distribution("torch").locate_file("torch")).resolve(strict=True)
    paths = [str(site/"lib"), str(site.parent/"nvidia/cu13/lib")]
    paths.extend(filter(None, os.environ.get("LD_LIBRARY_PATH", "").split(":")))
    env = dict(os.environ, ODE_RANK_PYTHON=sys.executable,
               CUDA_VISIBLE_DEVICES="" if args.plan else uid, ODE_JOINT117="all5",
               MKL_NUM_THREADS="4", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               LD_BIND_NOW="1", LD_LIBRARY_PATH=":".join(paths))
    return cli, rt, pin, uid, props, env


def _save(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
        f.write("\n")


def _execute(root, cmd, env, state):
    # Capture streams independently: stderr diagnostics never enter the worker protocol.
    with (root/"worker.stdout").open("xb") as out, (root/"worker.stderr").open("xb") as err:
        start = time.monotonic_ns()
        rc = subprocess.run(cmd, env=env, stdout=out, stderr=err, check=False).returncode
        state.update(worker_exit=rc, worker_ns=time.monotonic_ns()-start)
    stdout = (root/"worker.stdout").read_text(errors="replace")
    stderr = (root/"worker.stderr").read_text(errors="replace")
    return stdout, stderr


def run(base, argv, begin):
    args = parse(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.output.resolve(strict=True)
    dirs = [root/str(i) for i in range(len(args.input))]
    items = [{"ordinal": i, "state": "not_started"} for i in range(len(dirs))]
    state = {"completed": False, "plan_only": args.plan, "requested": "native", "items": items,
                 "context_parallel": 1, "seed_parallel": 1, "compression": False, "early_stop": False,
                 "full_width": True, "cycles": 10, "steps": 25, "samples": 5}
    try:
        reqs = []
        for i, job in enumerate(args.input):
            try:
                r = Request.read(job, args.root, args.seeds)
                require(not reqs or family(r.n) == family(reqs[0].n), "mixed worker families")
            except Exception as exc:
                items[i]["state"] = "input_error"
                raise ValueError(f"series input {i}: {exc}") from exc
            items[i].update(n=r.n, inputs=r.hashes, seeds=r.seeds)
            reqs.append(r)
        ck = "-" if args.plan else args.checkpoint.resolve(strict=True)
        require(args.plan or ck.is_file(), "expected a checkpoint file")
        cli, rt, pin, uid, props, env = _installed(base, args)
        require(args.plan or all(cli.device.supports(props, r.n) for r in reqs), "unsupported device")
        state.update(runtime_sha256=pin, device_uuid=uid, device=props, family=family(reqs[0].n),
                     target_sm=args.sm if args.plan else props["major"]*10+props["minor"])
        for d in dirs:
            d.mkdir()
        cmd = command(rt, reqs, dirs, ck, uid, args.plan)
        stdout, stderr = _execute(root, cmd, env, state)
        rc = state["worker_exit"]
        failure = f"native worker exited {rc}: {stderr.strip()[-1500:]}"
        for i in re.findall(r"^SERIES_BEGIN (\d+)$", stdout, re.MULTILINE):
            if int(i) < len(items):
                items[int(i)]["state"] = "begun_not_verified"
        try:
            for i, record in enumerate(reports(stdout, stderr, reqs, args.plan, cli)):
                r = reqs[i]
                if not args.plan:
                    record.update(output_files=cli.check_files(r, dirs[i]/"predictions", "native"),
                                  checkpoint_sha256_expected=cli.CHECKPOINT, cycles=10, steps=25,
                                  samples=5, compression=False, early_stop=False, full_width=True)
                record.update(ordinal=i, completed=not args.plan, plan_only=args.plan,
                              runtime_sha256=pin, device=props, device_uuid=uid,
                              inputs=r.hashes, seeds=r.seeds, n=r.n)
                _save(dirs[i]/"run.json", record)
                items[i]["state"] = "planned" if args.plan else "closed"
        except Exception as exc:
            if rc:
                raise RuntimeError(failure) from exc
            raise
        require(rc == 0, failure)
        state.update(completed=not args.plan, validated=True, selected="native",
                     gpu_executed=not args.plan)
    except Exception as exc:
        state.update(error=str(exc), validated=False)
        state["entry_ns"] = time.monotonic_ns()-begin
        try:
            _save(root/"series.json", state)
        except OSError as secondary:
            print("series receipt:", secondary, file=sys.stderr)
        raise
    state["entry_ns"] = time.monotonic_ns()-begin
    _save(root/"series.json", state)
    print(json.dumps(state, allow_nan=False))
