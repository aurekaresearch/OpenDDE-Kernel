"""Single-GPU series CLI tests. No CUDA, checkpoint or GPU service required."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from ode_portable import series
from ode_portable.entry import main

from a800.native.runtime import cli


def job(tmp, n):
    p = tmp/f"{n}.a3m"
    p.write_text(">query\n"+"A"*n+"\n")
    spec = {"sequence": "A"*n, "count": 1, "pairedMsaPath": p.name, "unpairedMsaPath": p.name}
    path = tmp/f"{n}.json"
    path.write_text(json.dumps([{"name": "same", "sequences": [{"proteinChain": spec}]}]))
    return str(path)


def args(tmp, sizes):
    return ["--devices", "0", "--series", "--", "pred",
            *(s for n in sizes for s in ("-i", job(tmp, n))), "--checkpoint", str(tmp/"weights"),
            "-o", str(tmp/"out")]


def row(req, i, plan=False):
    route = f"ROUTE {series.family(req.n)} N={req.n} M=1 atoms=1 chains=1 windows=1 seeds={req.seed_text}"
    lines = [f"SERIES_BEGIN {i}", route, route]
    if plan:
        lines.extend(f"PLAN {seed} depth=1 sampled=1 fields=118" for seed in req.seeds)
    else:
        lines.append("WEIGHTS 4483 93 342")
        for j, seed in enumerate(req.seeds):
            lines.extend([f"START {seed} {req.n} "+str(2*j)*64, "MSA 10", "REFINER", "GRAPH",
                          f"ORDER {seed} 10 0 1 2 3 4", f"OUTPUT {seed} 5 5 5",
                          f"END {seed} "+str(2*j+1)*64])
        if req.n <= 128:
            lines.append("COMPACT22 960 858488832")
        lines.extend(["DEVICE 10 1 1 1 960", f"RANGE23 {req.n} 960 960 960 "+("a"*64+" "+"b"*64),
                      f"RES19 {i+1} 1 {i} 2515 858488832", "CLOSED run", f"SERIES_NS {i} 123"])
    return "\n".join(lines+[f"SERIES_END {i}"])+"\n"


def log(count):
    lines = ["STRICT20 verified=4483 loaded=4482 layers=48 payload=2042116708 wire=2042680128 ranges=76",
             "AUTH20 extents=61 whole=1 bytes=2043703343"]
    for i in range(count):
        if i:
            lines.append("RES19_AUTH reused=1")
        lines.append(f"SERIES20_MEM {i} 2000000000 2000004096 3000000000 5000000000 8000000000")
    return "\n".join(lines)+"\n"


def install(tmp, monkeypatch, sizes, fail=False):
    argv = args(tmp, sizes)
    (tmp/"weights").touch()
    mock = SimpleNamespace(native_report=cli.native_report, CHECKPOINT=cli.CHECKPOINT,
                           check_files=cli.check_files, device=SimpleNamespace(supports=lambda *_: True))
    props = {"major": 8, "minor": 0}
    monkeypatch.setattr(series, "_installed", lambda *a: (mock, tmp, "pin", "UUID", props, {}))
    calls = []

    def worker(cmd, stdout, stderr, **kw):
        calls.append(cmd)
        assert cmd[1] == "--series" and len(cmd) == 2+13*len(sizes)
        stdout.write(f"SERIES_READY {len(sizes)}\n".encode())
        for i, n in enumerate(sizes):
            group = cmd[2+13*i:2+13*(i+1)]
            req = series.Request.read(Path(group[1])/group[2], Path(group[1]), group[12])
            assert req.n == n and group == req.command(tmp, tmp/"weights", "UUID",
                                                       tmp/f"out/{i}/predictions", "run")[1:]
            if fail and i == 1:
                stdout.write(b"SERIES_BEGIN 1\n")
                stderr.write((log(1)+"primary device failure").encode())
                return SimpleNamespace(returncode=3)
            for name in req.outputs():
                p = Path(group[10])/name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('{"ranking_score":0}')
            stdout.write(row(req, i).encode())
        stderr.write(log(len(sizes)).encode())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(series.subprocess, "run", worker)
    return argv, calls


@pytest.mark.parametrize("sizes", [(85, 98, 85), (214, 337, 414, 214), (800, 806)])
def test_installed_entry(tmp_path, monkeypatch, sizes):
    argv, calls = install(tmp_path, monkeypatch, sizes)
    main(tmp_path, argv)
    out = tmp_path/"out"
    receipt = json.loads((out/"series.json").read_text())
    assert receipt["validated"] and receipt["completed"] and len(calls) == 1
    for i in range(len(sizes)):
        r = json.loads((out/str(i)/"run.json").read_text())
        assert r["completed"] and r["output_files"] == 30 and r["effective_cycles"] == [10, 10]
    with pytest.raises(FileExistsError):
        main(tmp_path, argv)
    assert len(calls) == 1


def test_partial(tmp_path, monkeypatch):
    argv, calls = install(tmp_path, monkeypatch, [240, 250, 240], fail=True)
    with pytest.raises(RuntimeError, match="primary device failure"):
        main(tmp_path, argv)
    s = json.loads((tmp_path/"out/series.json").read_text())
    assert not s["completed"] and s["worker_exit"] == 3 and len(calls) == 1
    assert [i["state"] for i in s["items"]] == ["closed", "begun_not_verified", "not_started"]


def test_admission(tmp_path):
    mixed = args(tmp_path, [128, 129])
    with pytest.raises(ValueError, match="input 1: mixed"):
        main(tmp_path, mixed)
    for extra in ("--attn-compression", "--early-stop", "--portable", "--cp", "--cp-low-memory"):
        with pytest.raises(SystemExit):
            series.parse([extra]+mixed)
    with pytest.raises(SystemExit):
        series.parse(["--devices", "0,1", *mixed[2:]])
    with pytest.raises(SystemExit):
        series.parse(args(tmp_path, [8]*65))
    with pytest.raises(SystemExit):
        series.parse(mixed+["--plan"])


def test_reports(tmp_path):
    req = series.Request.read(Path(job(tmp_path, 214)))
    plan = "SERIES_READY 1\n"+row(req, 0, True)
    assert len(list(series.reports(plan, "", [req], True, cli))) == 1
    with pytest.raises(ValueError):
        list(series.reports(plan.replace("sampled=1", "sampled=2"), "", [req], True, cli))
    text = "SERIES_READY 2\n"+row(req, 0)+row(req, 1)
    for bad in ("RES19 2 1 1", "CLOSED run", "SERIES_END 1", "OUTPUT 102", "MSA 10", "START 101"):
        with pytest.raises(ValueError):
            list(series.reports(text.replace(bad, "wrong"), log(2), [req, req], False, cli))
    with pytest.raises(ValueError, match="RNG"):
        list(series.reports(text.replace("0"*64, "e"*64, 1), log(2), [req, req], False, cli))
    for bad in ("AUTH20", "RES19_AUTH", "SERIES20_MEM", "STRICT20"):
        with pytest.raises(ValueError):
            list(series.reports(text, log(2).replace(bad, "wrong"), [req, req], False, cli))


@pytest.mark.parametrize("key", ["RANK", "ODE_CP_WORLD", "ODE_SEED_SLOT", "ODE_JOINT117",
                                 "ODE_OPTIONS375", "OPENDDE_TRUNK_CACHE", "TRITON_INTERPRET"])
def test_foreign_process_flags(monkeypatch, key):
    monkeypatch.setenv(key, "1")
    with pytest.raises(ValueError, match="single-GPU|test-only"):
        series._installed(None, None)


def test_installed_inventory_and_help(tmp_path):
    import hashlib
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    dest = tmp_path/"bundle"
    subprocess.run([sys.executable, "-B", str(root/"portable/install.py"),
                    "--portable-only", "--dest", str(dest)], check=True)
    rel = "portable/ode_portable/series.py"
    assert json.loads((dest/"inventory.json").read_text())[rel] == hashlib.sha256((root/rel).read_bytes()).hexdigest()
    result = subprocess.run([sys.executable, "-B", str(dest/"opendde-kernel"),
                             "--series", "--", "pred", "--help"],
                            check=True, text=True, capture_output=True)
    assert "same-family" in result.stdout and "Repeat -i" in result.stdout


@pytest.mark.parametrize("sm", [80, 90, 100, 120])
def test_compact_series_releases_graph_pools_between_requests(sm, tmp_path):
    import runpy

    root = Path(__file__).resolve().parents[2]
    build = runpy.run_path(str(root / "portable/native/materialize.py"))
    target = tmp_path / "worker"
    build["materialize"](root / "a800/native", root / "portable/native/images", sm, target)
    compact = (target / "core/model/small/prefix91.cpp").read_text()
    fence = compact.index('cuStreamSynchronize(nullptr),"request fence"')
    check = compact.index("resident.check(true)", fence)
    trim = compact.index("if(more)\n                    at::accelerator::emptyCache();", check)
    stats = compact.index("at::accelerator::getDeviceStats(0)", trim)
    assert fence < check < trim < stats
    assert compact.count("at::accelerator::emptyCache();") == 1
    shared = (target / "core/model/large-medium/prediction.inc").read_text()
    assert 'if(more && std::string_view(worker_family)=="large")' in shared
