"""Exercise the actual tuning helpers on CPU, without importing GPU kernels.

Only CUDA timing and device selection are replaced. Random tensors use real
Torch CPU generators; source functions are compiled directly from their AST.
"""
import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]


def _extract(relative_path, function, namespace):
    source = ROOT / "src/opendde_kernel/ops" / relative_path
    tree = ast.parse(source.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[function]


class _Event:
    def __init__(self, **kwargs):
        pass

    def record(self):
        pass

    def elapsed_time(self, other):
        return 5.0


@pytest.fixture
def cpu_timing(monkeypatch):
    device = torch.device
    monkeypatch.setattr(torch, "device", lambda *a, **kw: device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "Event", _Event)


def _forbid_global_seed(*args, **kwargs):
    raise AssertionError("tuning changed the model's global seed")


def test_member_benchmark_is_deterministic_and_rng_neutral(cpu_timing, monkeypatch):
    records = []

    def projection(x, weights, **kwargs):
        records.append((x.clone(), weights.clone()))

    namespace = {"torch": torch,
                 "interleaved_weight": lambda a, b, dtype: torch.cat((a, b)).to(dtype)}
    factory = _extract("pair_transition.py", "_bench_member", namespace)
    before = torch.get_rng_state().clone()
    monkeypatch.setattr(torch, "manual_seed", _forbid_global_seed)
    callback = factory(projection, rows=8, C=4)
    assert callback(None, 0) == 1.0
    first = records[0]
    records.clear()
    assert callback(None, 0) == 1.0
    assert torch.equal(first[0], records[0][0])
    assert torch.equal(first[1], records[0][1])
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("failure", [False, True])
def test_member_benchmark_failure_does_not_touch_rng(cpu_timing, monkeypatch, failure):
    def projection(*args, **kwargs):
        if failure:
            raise RuntimeError("deliberate benchmark failure")

    namespace = {"torch": torch,
                 "interleaved_weight": lambda a, b, dtype: torch.cat((a, b)).to(dtype)}
    factory = _extract("pair_transition.py", "_bench_member", namespace)
    before = torch.get_rng_state().clone()
    monkeypatch.setattr(torch, "manual_seed", _forbid_global_seed)
    if failure:
        with pytest.raises(RuntimeError, match="deliberate"):
            factory(projection, rows=8, C=4)(None, 0)
    else:
        factory(projection, rows=8, C=4)(None, 0)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("module", ["pair_transition.py", "triattn_triton.py"])
def test_explicit_tuner_uses_local_generator(cpu_timing, monkeypatch, module):
    # The extracted helper imports Triton but this CPU contract never launches
    # or evaluates its callbacks. Do not require a CUDA compiler to test RNG ownership.
    import sys
    from types import ModuleType
    monkeypatch.setitem(sys.modules, "triton", ModuleType("triton"))
    records = []

    class Autotuner:
        def resolve(self, table, prof, **kwargs):
            records.append(kwargs)
            return {}, "mock resolution"

    table = SimpleNamespace(lookup=lambda prof: ({}, "table"), env="TEST_TUNE_RNG_TILES", keys=())
    profile = SimpleNamespace(index=0, cc=(9, 0), name="CPU control")
    namespace = {
        "torch": torch, "arch": SimpleNamespace(profile=lambda device: profile,
                                                Unsupported=RuntimeError),
        "interleaved_weight": lambda a, b, dtype: torch.cat((a, b)).to(dtype),
        "TABLE": table, "AUTOTUNER": Autotuner(), "_TILE_CACHE": {},
        "_run_with": lambda cfg, x, *args, **kwargs: x.clone(),
        "candidates": lambda: [{}], "os": os, "Unsupported": RuntimeError,
    }
    before = torch.get_rng_state().clone()
    monkeypatch.setattr(torch, "manual_seed", _forbid_global_seed)
    tune = _extract(module, "tune", namespace)
    if module == "pair_transition.py":
        tune(rows=8, C=4)
    else:
        # The existing triangular tuning fixture assumes square N == S.
        tune(N=16, S=16, H=1)
    assert records
    assert torch.equal(before, torch.get_rng_state())


def test_legacy_global_seed_would_be_detected():
    state = torch.get_rng_state().clone()
    try:
        torch.manual_seed(0)
        torch.randn(8)
        assert not torch.equal(state, torch.get_rng_state())
    finally:
        torch.set_rng_state(state)
