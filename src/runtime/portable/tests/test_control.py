import json
from types import SimpleNamespace

import pytest
import torch
from ode_portable.adapter import Recycles, head_table, replace
from ode_portable.entry import main, parse, route


def test_registry():
    full = {
        "major": 8,
        "minor": 0,
        "sm_count": 108,
        "warp": 32,
        "shared": 163840,
        "capacity": 80 << 30,
    }
    assert route(80, True, full) == "native-a800"
    assert route(80, True, full, True) == "portable-int8"
    assert route(80, True, {**full, "sm_count": 68}) == "portable-int8"
    for sm in (80, 90, 100, 120):
        assert route(sm, False, None) == "portable-int8"
        if sm != 80:
            assert route(sm, True, full) == "portable-int8"
    with pytest.raises(ValueError):
        route(75, False, None)


@pytest.mark.parametrize("target", [80, 90, 100, 120])
@pytest.mark.parametrize("n", [1, 127, 128, 129, 799, 800, 801, 1449, 1879])
def test_plan(tmp_path, capsys, target, n):
    seq = "A" * n
    (tmp_path / "seq.a3m").write_text(">q\n" + seq + "\n")
    spec = {
        "sequence": seq,
        "count": 1,
        "pairedMsaPath": "seq.a3m",
        "unpairedMsaPath": "seq.a3m",
    }
    job = tmp_path / "job.json"
    job.write_text(
        json.dumps([{"name": "sample", "sequences": [{"proteinChain": spec}]}])
    )
    main(
        tmp_path,
        [
            "--target-sm",
            str(target),
            "--attn-compression",
            "--early-stop",
            "--",
            "pred",
            "-i",
            str(job),
            "--plan",
        ],
    )
    record = json.loads(capsys.readouterr().out)
    assert record["n"] == n and record["portable_targets"] == [target]
    assert not record["gpu_executed"] and record["compression"] and record["early_stop"]


def test_flags():
    base = ["--", "pred", "-i", "input", "-o", "out", "--checkpoint", "weights"]
    with pytest.raises(SystemExit):
        parse(["--target-sm", "100", *base])
    _, args, raw = parse(base)
    assert not args.attn_compression and not args.early_stop
    assert raw == ["--devices", "0", *base]


@pytest.mark.parametrize("stop", range(5, 11))
def test_compression_window(stop):
    schedule = Recycles(True)
    schedule.limit = stop
    actual = []
    for step in range(1, stop + 1):
        schedule.step = step
        if schedule.compression_window:
            actual.append(step)
    assert actual == list(range(3, min(stop, 8)))
    assert stop - len(actual) == 3 + max(0, stop - 8)


def test_two_state_thresholds():
    assert Recycles.converged(0.02, 0.02)
    assert Recycles.converged(0.001, 0.04)
    assert not Recycles.converged(0.0011, 0.04)
    assert not Recycles.converged(0.001, 0.0401)
    assert not Recycles.converged(0.04, 0.001)


def test_full_width_confirmation():
    x = torch.arange(15.0).reshape(3, 5)
    schedule = Recycles(True)
    compressed = []
    for i in schedule.iterations(10):
        if schedule.compression_window:
            compressed.append(i + 1)
        # Steps 3,4 qualify, but the full-width pass at 5 changes sharply.
        # Steps 6,7 qualify again, and step 8 must run at full width.
        schedule.observe(x, (x if i < 4 else -x).repeat(3, 1, 1))
    assert schedule.step == 8
    assert compressed == [3, 4, 6, 7]
    assert not Recycles.converged(*schedule.samples[4])
    assert Recycles.converged(*schedule.samples[7])


def test_early():
    x = torch.arange(15.0).reshape(3, 5)
    for enabled, stop, flip in [
        (False, 10, ()),
        (True, 5, ()),
        (True, 8, (4,)),
        (True, 10, (3, 5, 7, 9)),
    ]:
        schedule = Recycles(enabled)
        for i in schedule.iterations(10):
            sign = -1 if i + 1 in flip else 1
            schedule.observe(x, sign * x.repeat(3, 1, 1))
        assert schedule.step == stop
    with pytest.raises(RuntimeError):
        list(Recycles(True).iterations(10))
    with pytest.raises(RuntimeError):
        state = Recycles(True)
        for i in state.iterations(10):
            state.observe(x * float("nan"), x.repeat(3, 1, 1))
    table = head_table()
    assert set(map(len, table)) == {8, 12, 16} and len(table) == 96


def test_restore():
    obj = SimpleNamespace(old="original")
    with pytest.raises(LookupError), replace(obj, "old", None), replace(obj, "new", 1):
        raise LookupError
    assert vars(obj) == {"old": "original"}


@pytest.mark.parametrize("n", [4, 5, 31, 63, 64, 99, 100, 101, 127, 128, 129, 567, 801, 1448, 1449, 1463, 1817, 2032, 2033, 2047, 2048, 2049, 2623, 2624, 2625, 2848, 2849, 2850, 2881, 2896, 2897, 3072, 3344, 3345])
def test_delegate(n):
    from ode_portable.entry import can_delegate

    job = SimpleNamespace(n=n)
    for mode in range(4):
        args = SimpleNamespace(attn_compression=mode & 1, early_stop=mode & 2)
        assert can_delegate(args, job) == (not mode or 4 < n <= 3344)
        assert can_delegate(args, job, legacy=True) == (not mode or 4 < n <= 1448)


@pytest.mark.parametrize("args", [["pred", "--help"], ["train", "--help"], ["--", "other"]])
def test_packaged_cli_preserves_original_arguments(monkeypatch, args):
    import sys
    from ode_portable import launch

    received = []
    monkeypatch.setitem(sys.modules, "opendde_kernel.integrations.opendde",
                        SimpleNamespace(main=lambda: received.append(sys.argv.copy())))
    argv = ["opendde-kernel", *args]
    monkeypatch.setattr(sys, "argv", argv.copy())
    launch.main()
    assert received == [argv]


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_root_help_uses_inference_options_without_cuda(flag):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    # The wheel installs launch.py as opendde_runtime/__init__.py.
    # Importing the source package here would trigger the foreign-module guard.
    cmd = "import runpy; runpy.run_path('portable/ode_portable/launch.py')['main']()"
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-c", cmd, flag],
        env={"PYTHONPATH": f"{root}:{root / 'portable'}"},
        cwd=root,
        text=True, capture_output=True, check=True,
    )
    help_text = " ".join(result.stdout.split())
    for option in ("--devices", "--cp-low-memory", "--attn-compression", "--early-stop", "-- pred"):
        assert option in help_text


@pytest.mark.parametrize("early,compress,drifts,depth", [
    (True, False, [0.01, 0.01, 0.018], 8),
    (True, True, [0.03] * 8, 10),
    (True, True, [0.03, 0.02, 0.03], 5),
    (False, True, [0, 0.2, 0, 0.2], 10),
])
def test_pair_drift_schedule(monkeypatch, early, compress, drifts, depth):
    # Replay the drift on the actual schedule; the caller never knows its future.
    x = torch.arange(15.0).reshape(3, 5)
    values = iter(drifts + [0.0] * 8)
    monkeypatch.setattr(torch, "stack", lambda xs: torch.tensor([0., next(values)], dtype=torch.float64))
    schedule = Recycles(early, compress)
    short = []
    for i in schedule.iterations(10):
        if schedule.compression_window:
            short.append(i + 1)
        schedule.observe(x, x.repeat(3, 1, 1))
    assert schedule.step == depth
    if not early:
        assert short == [3, 4, 5, 6, 7]
        assert schedule.samples == [None] * 10
