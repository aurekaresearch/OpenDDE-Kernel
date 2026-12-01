"""CPU contracts of ``opendde_kernel.arch``: device profiles, kernel-family resolution, tuning tables and the autotuner cache."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from opendde_kernel import arch
from opendde_kernel.arch import tuning


def _fake_cuda(monkeypatch, capability, name="fake GPU", props=None):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: name)
    if props is not None:
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: props)
    monkeypatch.delenv("LIFERNEL_TUNE", raising=False)
    monkeypatch.delenv("LIFERNEL_TUNE_CACHE", raising=False)


def test_profile_is_none_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert arch.profile() is None
    assert arch.all_profiles() == []
    assert arch.profile(torch.device("cpu")) is None


def test_profile_fields_and_memory_rules(monkeypatch):
    props = SimpleNamespace(multi_processor_count=132, shared_memory_per_block_optin=232448, shared_memory_per_multiprocessor=233472,
                            regs_per_multiprocessor=65536, L2_cache_size=50 << 20, total_memory=140 << 30, warp_size=32)
    _fake_cuda(monkeypatch, (9, 0), "H200", props)
    p = arch.profile()
    assert p.arch_key == "sm_90" and p.family == "hopper" and p.tensor_core == "wgmma" and p.has_bf16_tensor_cores
    assert p.fits_smem(200 * 1024) and not p.fits_smem(200 * 1024, ctas_per_sm=2)
    assert "H200" in p.summary() and "cc 9.0" in p.summary()
    _fake_cuda(monkeypatch, (12, 0), "RTX PRO 5000", props)
    assert arch.profile().family == "blackwell-workstation" and arch.profile().tensor_core == "mma.sync"
    _fake_cuda(monkeypatch, (10, 3), "B300", props)
    assert arch.profile().family == "blackwell-datacenter" and arch.profile().arch_key == "sm_103"


def test_profile_survives_missing_device_properties(monkeypatch):
    _fake_cuda(monkeypatch, (8, 6))

    def broken(device=None):
        raise RuntimeError("no driver")

    monkeypatch.setattr(torch.cuda, "get_device_properties", broken)
    p = arch.profile()
    assert p.cc == (8, 6) and p.smem_per_block > 0 and p.smem_per_sm > p.smem_per_block


def _family(loads=None):
    loads = loads or {}
    return arch.KernelFamily(
        "testfam",
        [
            arch.Member("native80", load=loads.get("native80", lambda: "impl80"), supports=arch.cc_is((8, 0)), priority=20, note="native member"),
            arch.Member("native90", load=loads.get("native90", lambda: "impl90"), supports=arch.cc_is((9, 0)), priority=20, note="native member"),
            arch.Member("portable", load=loads.get("portable", lambda: "implportable"), supports=arch.cc_at_least((8, 0), "bf16"), priority=10,
                        tunable=True, note="portable member"),
        ],
        env="LIFERNEL_TESTFAM_MEMBER",
        minimum=arch.cc_at_least((8, 0), "no bf16 tensor cores"),
    )


@pytest.mark.parametrize("cc, expected", [((8, 0), "native80"), ((9, 0), "native90"), ((8, 9), "portable"), ((12, 0), "portable"), ((7, 5), None)])
def test_family_resolves_by_capability(monkeypatch, cc, expected):
    _fake_cuda(monkeypatch, cc)
    monkeypatch.delenv("LIFERNEL_TESTFAM_MEMBER", raising=False)
    fam = _family()
    r = fam.resolve()
    assert r.name == expected and fam.available() is (expected is not None)
    rep = fam.report()
    assert rep["member"] == expected and rep["compute_capability"] == f"{cc[0]}.{cc[1]}" and rep["members"] == ["native80", "native90", "portable"]
    if expected is None:
        assert "no bf16" in r.reason


def test_family_falls_back_when_a_member_cannot_build(monkeypatch):
    _fake_cuda(monkeypatch, (8, 0))
    monkeypatch.delenv("LIFERNEL_TESTFAM_MEMBER", raising=False)

    def broken():
        raise RuntimeError("nvcc not found")

    fam = _family({"native80": broken})
    r = fam.resolve()
    assert r.name == "portable" and r.impl == "implportable"
    assert ("native80", "unavailable (RuntimeError: nvcc not found)") in r.rejected and "nvcc not found" in r.reason
    assert fam.report()["rejected"][0][0] == "native80"


def test_family_force_and_plugins(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))
    fam = _family()
    monkeypatch.setenv("LIFERNEL_TESTFAM_MEMBER", "portable")
    assert fam.resolve().name == "portable" and "forced" in fam.resolve().reason
    monkeypatch.setenv("LIFERNEL_TESTFAM_MEMBER", "native80")
    fam.reset()
    with pytest.raises(RuntimeError, match="built for 8.0 only"):
        fam.resolve()
    monkeypatch.setenv("LIFERNEL_TESTFAM_MEMBER", "bogus")
    fam.reset()
    with pytest.raises(ValueError):
        fam.resolve()
    monkeypatch.delenv("LIFERNEL_TESTFAM_MEMBER")
    fam.reset()
    fam.register(arch.Member("plugin90", load=lambda: "plug", supports=arch.cc_is((9, 0)), priority=30, note="registered member"))
    assert fam.resolve().name == "plugin90" and fam.resolve().reason.startswith("registered member")
    fam.unregister("plugin90")
    assert fam.resolve().name == "native90"
    assert fam.resolve() is fam.resolve()          # cached per device


def test_registry_and_report_lines(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))
    fam = arch.register_family(_family())
    try:
        assert arch.family("testfam") is fam and fam in arch.families()
        lines = arch.report_lines()
        assert any(line.startswith("testfam: member=native90") for line in lines) and lines[0].startswith("device:")
    finally:
        arch.family.__globals__["_FAMILIES"].pop("testfam")
    with pytest.raises(KeyError):
        arch.family("testfam")


def test_member_numerics_contract_is_checked():
    with pytest.raises(ValueError):
        arch.Member("x", load=lambda: None, numerics="magic")


def _table():
    return tuning.TuningTable(
        "testfam", "core", keys=("BM", "BN", "num_stages"), default=dict(BM=64, BN=64, num_stages=2),
        table={"sm_80": {"*": dict(BM=128, BN=64, num_stages=3)}, "sm_100": {"*": dict(BM=128, BN=128, num_stages=3), "small": dict(BM=64, BN=64, num_stages=2)}},
        provenance={"sm_80": "A100 sweep"},
        smem_bytes=lambda cfg, shape_class: cfg["BM"] * cfg["BN"] * 4 * cfg["num_stages"], fallback=dict(BM=32, BN=32, num_stages=2),
    )


def test_tuning_table_lookup_rules(monkeypatch):
    big = SimpleNamespace(shared_memory_per_block_optin=227 * 1024, shared_memory_per_multiprocessor=228 * 1024)
    small = SimpleNamespace(shared_memory_per_block_optin=99 * 1024, shared_memory_per_multiprocessor=100 * 1024)
    t = _table()
    assert t.env == "LIFERNEL_TESTFAM_CORE_TILES"
    _fake_cuda(monkeypatch, (8, 0), props=big)
    cfg, source = t.lookup(arch.profile())
    assert cfg == dict(BM=128, BN=64, num_stages=3) and "A100 sweep" in source
    _fake_cuda(monkeypatch, (10, 3), props=big)                       # sm_103 inherits sm_100
    assert t.lookup(arch.profile())[0] == dict(BM=128, BN=128, num_stages=3)
    assert t.lookup(arch.profile(), "small")[0] == dict(BM=64, BN=64, num_stages=2)
    _fake_cuda(monkeypatch, (12, 0), props=small)                     # unknown architecture: default
    cfg, source = t.lookup(arch.profile())
    assert cfg == t.default and "default" in source
    _fake_cuda(monkeypatch, (10, 0), props=small)                     # table entry too big for this part: fallback
    cfg, source = t.lookup(arch.profile())
    assert cfg == t.fallback and "fallback" in source
    monkeypatch.setenv("LIFERNEL_TESTFAM_CORE_TILES", "16,16,1")
    assert t.lookup(arch.profile())[0] == dict(BM=16, BN=16, num_stages=1)
    monkeypatch.setenv("LIFERNEL_TESTFAM_CORE_TILES", "BM=8,BN=8,num_stages=1")
    assert t.lookup(arch.profile())[0] == dict(BM=8, BN=8, num_stages=1)
    with pytest.raises(ValueError):
        tuning.parse_override("1,2", ("a", "b", "c"))


def test_autotuner_sweeps_persists_and_reuses(monkeypatch, tmp_path):
    big = SimpleNamespace(shared_memory_per_block_optin=227 * 1024, shared_memory_per_multiprocessor=228 * 1024)
    _fake_cuda(monkeypatch, (12, 0), "RTX PRO 5000 Blackwell", props=big)
    t = _table()
    tuner = tuning.Autotuner(tmp_path)
    prof = arch.profile()
    cands = lambda: [dict(BM=64, BN=64, num_stages=2), dict(BM=128, BN=128, num_stages=2), dict(BM=256, BN=64, num_stages=1)]
    timings = {64: 3.0, 128: 1.0, 256: 0.5}
    bench = lambda cfg: timings[cfg["BM"]]
    # default mode: no sweep, the table/default serves
    monkeypatch.setenv("LIFERNEL_TUNE", "off")
    assert tuner.resolve(t, prof, candidates=cands, bench=bench)[0] == t.default
    monkeypatch.setenv("LIFERNEL_TUNE", "cache")
    assert tuner.resolve(t, prof, candidates=cands, bench=bench)[0] == t.default and tuner.stats["sweeps"] == 0
    # sweep: the fastest VALID candidate wins (256 is rejected by validate), the winner is written to disk
    monkeypatch.setenv("LIFERNEL_TUNE", "sweep")
    cfg, source = tuner.resolve(t, prof, candidates=cands, bench=bench, validate=lambda c: c["BM"] != 256)
    assert cfg == dict(BM=128, BN=128, num_stages=2) and source.startswith("autotuned") and tuner.stats["rejected"] == 1
    stored = json.loads(next((tmp_path / "sm_120").glob("*.json")).read_text())
    assert stored["testfam/core"]["*"]["config"] == cfg and stored["testfam/core"]["*"]["device"] == "RTX PRO 5000 Blackwell"
    # a fresh autotuner (another process) reuses the stored winner in cache mode without sweeping
    monkeypatch.setenv("LIFERNEL_TUNE", "cache")
    other = tuning.Autotuner(tmp_path)
    cfg2, source2 = other.resolve(t, prof, candidates=cands, bench=bench)
    assert cfg2 == cfg and source2 == "autotuned" and other.stats["cache_hits"] == 1
    # the environment override still wins over a stored winner
    monkeypatch.setenv("LIFERNEL_TESTFAM_CORE_TILES", "32,32,1")
    assert other.resolve(t, prof, candidates=cands, bench=bench)[0] == dict(BM=32, BN=32, num_stages=1)
    monkeypatch.delenv("LIFERNEL_TESTFAM_CORE_TILES")
    other.forget(prof, "testfam")
    assert other.stored(t, prof, "*") is None
    monkeypatch.setenv("LIFERNEL_TUNE", "bogus")
    with pytest.raises(ValueError):
        tuning.tune_mode()


def test_builtin_families_register_and_report(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))
    arch.load_builtin_families()
    names = {f.name for f in arch.families()}
    assert {"flashpairformer", "trimul"} <= names
    rep = arch.report()
    assert rep["families"]["flashpairformer"]["member"] in {"sm90", "triton"}
    assert rep["families"]["trimul"]["member"] == "fpf-fast" and rep["families"]["trimul"]["numerics"] == "class"


# ---------------------------------------------------------------------------------------------------------------------------
# device variants (H20 vs H100/H200 under one compute capability) and opt-in members
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, variant", [("NVIDIA H20-3e", "h20"), ("NVIDIA H20", "h20"), ("NVIDIA H20Z", "h20"), ("NVIDIA H200", None),
                                           ("NVIDIA H100 80GB HBM3", None), ("NVIDIA GH200 480GB", None)])
def test_profile_variant_from_device_name(monkeypatch, name, variant):
    _fake_cuda(monkeypatch, (9, 0), name)
    p = arch.profile()
    assert p.variant == variant
    assert p.tuning_keys == (("sm_90:h20", "sm_90") if variant else ("sm_90",))


def test_tuning_table_prefers_the_variant_entry(monkeypatch):
    table = tuning.TuningTable("fam", "*", keys=("BM",), default={"BM": 16},
                               table={"sm_90": {"*": {"BM": 128}}, "sm_90:h20": {"*": {"BM": 64}}, "sm_100": {"*": {"BM": 256}}},
                               provenance={"sm_90": "H200 sweep", "sm_90:h20": "H20 sweep"})
    _fake_cuda(monkeypatch, (9, 0), "NVIDIA H20-3e")
    cfg, source = table.lookup(arch.profile())
    assert cfg == {"BM": 64} and source == "table sm_90:h20 [H20 sweep]"
    _fake_cuda(monkeypatch, (9, 0), "NVIDIA H200")
    cfg, source = table.lookup(arch.profile())
    assert cfg == {"BM": 128} and source == "table sm_90 [H200 sweep]"
    _fake_cuda(monkeypatch, (10, 3), "B300")                        # point releases still inherit the major's entry
    assert table.lookup(arch.profile())[0] == {"BM": 256}
    assert table.entry("sm_90:h20") == {"BM": 64} and table.entry("sm_90:nope") is None


def test_opt_in_member_serves_only_when_requested(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))
    monkeypatch.delenv("LIFERNEL_TESTFAM_MEMBER", raising=False)
    flag = {"on": False}
    fam = _family()
    fam.register(arch.Member("fp8", load=lambda: "impl-fp8", supports=arch.cc_at_least((8, 9), "fp8"), priority=30, numerics="approx",
                             requested=lambda: flag["on"], note="opt-in member"))
    assert fam.resolve().name == "native90"                          # highest priority, but not requested -> never taken
    fam.reset()
    flag["on"] = True
    r = fam.resolve()
    assert r.name == "fp8" and r.impl == "impl-fp8" and "opt-in member requested" in r.reason and "approx" in r.reason
    fam.reset()
    _fake_cuda(monkeypatch, (8, 0))                                  # requested but unsupported: named in rejected, the family goes on
    r = fam.resolve()
    assert r.name == "native80" and r.rejected and r.rejected[0][0] == "fp8"


def test_pair_transition_fp8_member_is_opt_in(monkeypatch):
    from opendde_kernel.ops import pair_transition as pt

    fam = arch.family("pair_transition")
    assert "triton-fp8" in fam.member_names()
    monkeypatch.delenv("LIFERNEL_FP8", raising=False)
    assert pt.fp8_requested() is False
    monkeypatch.setenv("LIFERNEL_FP8", "1")
    assert pt.fp8_requested() and pt.fp8_requested("trimul")
    monkeypatch.setenv("LIFERNEL_FP8", "trimul,pair_transition")
    assert pt.fp8_requested() and not pt.fp8_requested("attention")
    monkeypatch.setenv("LIFERNEL_FP8", "0")
    assert pt.fp8_requested() is False
