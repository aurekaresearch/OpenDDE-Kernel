"""Unit tests for multimodal native hybrid routing, validation, materialization, and source locks."""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[2]
RUNTIME = REPO / "src/runtime"
PORTABLE = RUNTIME / "portable"
NATIVE = PORTABLE / "native"

for p in (str(RUNTIME), str(PORTABLE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from a800.native.runtime import bootstrap, request
from ode_portable import entry, multimodal, rows


@pytest.mark.parametrize("release", ["2.0.0", "2.0.1", "2.0.1+local", "2.0.1.post1", "2.1.0"])
def test_supported_opendde_versions(monkeypatch, release):
    def installed(name):
        assert name == "opendde"
        return release

    monkeypatch.setattr(importlib.metadata, "version", installed)
    assert request.require_opendde() == release
    for module in (entry, multimodal, rows):
        assert module.require_opendde is request.require_opendde


@pytest.mark.parametrize("release", ["1.9.9", "2.0.1rc1", "2.1.0.dev1", "3.0.0", "invalid"])
def test_incompatible_opendde_versions(monkeypatch, release):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: release)
    with pytest.raises(ValueError, match="OpenDDE >=2.0.0,<3 required"):
        request.require_opendde()


def test_missing_opendde_is_reported_only_on_demand(monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    with pytest.raises(ValueError, match="Install opendde"):
        request.require_opendde()


def test_isolated_worker_keeps_parent_version_and_abi_checks():
    versions = {"opendde": "2.0.1", "torch": "2.12.1+cu130", "triton": "3.7.1"}
    host = ("linux", "x86_64", "CPython", (3, 13))
    bootstrap.validate_runtime(versions, *host, "2.0.1")
    for name in versions:
        with pytest.raises(RuntimeError, match="dependency mismatch: " + name):
            bootstrap.validate_runtime({**versions, name: "0.0.0"}, *host, "2.0.1")


def _write_a3m(path: Path, seq: str) -> Path:
    path.write_text(f">query\n{seq}\n")
    return path


def test_classify_multimodal_and_seeds(tmp_path):
    job = tmp_path / "rna_ligand.json"
    job.write_text(json.dumps([
        {
            "name": "9dui__1__1.A_1.B__1.C",
            "modelSeeds": [101, 102, 103, 104, 105],
            "sequences": [
                {"proteinChain": {"sequence": "ACDEFGHIK", "count": 1}},
                {"ligand": {"ligand": "CCD_ATP", "count": 1}},
            ],
        }
    ]))
    kind, req = multimodal.classify_input(job, tmp_path, None)
    assert kind == "multimodal" and req is not None
    assert len(req.jobs) == 1
    assert req.job_seeds == ((101, 102, 103, 104, 105),)
    assert req.seeds is None

    kind2, req2 = multimodal.classify_input(job, tmp_path, "101,102,103")
    assert kind2 == "multimodal" and req2 is not None
    assert req2.seeds == (101, 102, 103)
    assert req2.job_seeds == ((101, 102, 103),)


def test_p0_02_reject_constraint_and_unknown_job_fields(tmp_path):
    # Top-level distance_constraint / constraint / tfg must be rejected upfront
    for extra_key, extra_val in (
        ("distance_constraint", [{"atom1": 0, "atom2": 1}]),
        ("constraint", {"contact": []}),
        ("tfg", {"enabled": True}),
        ("movable_chains", ["A"]),
    ):
        job = tmp_path / f"bad_{extra_key}.json"
        job.write_text(json.dumps([{
            "name": "constrained_job",
            "modelSeeds": [101],
            "sequences": [{"proteinChain": {"sequence": "ACDEFGHIK", "count": 1}}],
            extra_key: extra_val,
        }]))
        with pytest.raises(ValueError, match="unsupported job field"):
            multimodal.classify_input(job, tmp_path, None)


def test_p0_02_prepare_native_fields_rejects_nested_constraint_feature(monkeypatch):
    import torch
    raw = {
        "constraint_feature": {"distance": torch.zeros(6, 6, 5)},
        "pad_info": {"mask_trunked": torch.zeros(1, 32, 128, dtype=torch.bool)},
        "d_lm": torch.zeros(1, 32, 128, 3),
        "v_lm": torch.zeros(1, 32, 128, 1, dtype=torch.bool),
    }
    # Keep this unit test independent of the optional OpenDDE installation.
    from types import ModuleType
    model = ModuleType("opendde.model.opendde")
    model.update_input_feature_dict = lambda f: f
    monkeypatch.setitem(sys.modules, model.__name__, model)
    with pytest.raises(ValueError, match="unsupported structured feature"):
        multimodal.prepare_native_fields(raw, 101)


def test_p0_04_reject_duplicate_job_names(tmp_path):
    job = tmp_path / "dup_names.json"
    job.write_text(json.dumps([
        {"name": "same_job", "modelSeeds": [101], "sequences": [{"rnaSequence": {"sequence": "AUGCAUGC", "count": 1}}]},
        {"name": "same_job", "modelSeeds": [102], "sequences": [{"rnaSequence": {"sequence": "AUGCAUGC", "count": 1}}]},
    ]))
    with pytest.raises(ValueError, match="duplicate job name"):
        multimodal.classify_input(job, tmp_path, None)


def test_p0_05_reject_duplicate_json_keys_and_bad_a3m_no_bypass(tmp_path):
    # Duplicate JSON key must never slip into multimodal
    dup_json = tmp_path / "dup_key.json"
    dup_json.write_text('[{"name": "a", "name": "b", "modelSeeds": [101, 102], "sequences": [{"proteinChain": {"sequence": "ACDEFGHIK", "count": 1}}]}]')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        multimodal.classify_input(dup_json, tmp_path, None)

    # Pure standard protein with mismatched A3M query classifies as standalone and fails Request.read
    bad_a3m = _write_a3m(tmp_path / "bad.a3m", "WWWWWWWWW")
    good_a3m = _write_a3m(tmp_path / "good.a3m", "ACDEFGHIK")
    prot_job = tmp_path / "bad_msa_prot.json"
    prot_job.write_text(json.dumps([{
        "name": "prot_bad_msa",
        "modelSeeds": [101, 102],
        "sequences": [{
            "proteinChain": {
                "sequence": "ACDEFGHIK",
                "count": 1,
                "pairedMsaPath": str(bad_a3m.name),
                "unpairedMsaPath": str(good_a3m.name),
            }
        }],
    }]))
    kind, mm_req = multimodal.classify_input(prot_job, tmp_path, None)
    assert kind == "standalone" and mm_req is None
    with pytest.raises(ValueError, match="A3M query mismatch"):
        entry.main(tmp_path, [
            "--devices", "0", "--target-sm", "80", "--",
            "pred", "-i", str(prot_job), "-o", str(tmp_path / "out"),
            "--root", str(tmp_path), "--plan",
        ])

    # Multimodal job with mismatched A3M query ALSO fails immediately
    mm_bad = tmp_path / "bad_msa_mm.json"
    mm_bad.write_text(json.dumps([{
        "name": "mm_bad_msa",
        "modelSeeds": [101],
        "sequences": [
            {
                "proteinChain": {
                    "sequence": "ACDEFGHIK",
                    "count": 1,
                    "pairedMsaPath": str(bad_a3m.name),
                    "unpairedMsaPath": str(good_a3m.name),
                }
            },
            {"ligand": {"ligand": "CCD_ATP", "count": 1}},
        ],
    }]))
    with pytest.raises(ValueError, match="A3M query mismatch"):
        multimodal.classify_input(mm_bad, tmp_path, None)

    # Parent traversal in MSA path must fail immediately
    trav = tmp_path / "trav.json"
    trav.write_text(json.dumps([{
        "name": "trav_mm",
        "modelSeeds": [101],
        "sequences": [
            {"proteinChain": {"sequence": "ACDEFGHIK", "count": 1, "unpairedMsaPath": "../outside.a3m"}},
            {"ligand": {"ligand": "CCD_ATP", "count": 1}},
        ],
    }]))
    with pytest.raises(ValueError, match="parent traversal"):
        multimodal.classify_input(trav, tmp_path, None)


def test_p1_05_plan_consistency_for_modified_protein_and_missing_extensions(tmp_path):
    a3m1 = _write_a3m(tmp_path / "p.a3m", "ACDEFGHIK")
    a3m2 = _write_a3m(tmp_path / "u.a3m", "ACDEFGHIK")
    mod_job = tmp_path / "mod_prot.json"
    mod_job.write_text(json.dumps([{
        "name": "mod_prot",
        "modelSeeds": [101, 102],
        "sequences": [{
            "proteinChain": {
                "sequence": "ACDEFGHIK",
                "count": 1,
                "pairedMsaPath": str(a3m1.name),
                "unpairedMsaPath": str(a3m2.name),
                "modifications": [{"ptmPosition": 2, "ptmType": "CCD_MLY"}],
            }
        }],
    }]))
    # Modified protein classifies as multimodal consistently in BOTH --plan and execution
    kind, mm_req = multimodal.classify_input(mod_job, tmp_path, None)
    assert kind == "multimodal" and mm_req is not None

    # When no multimodal extensions are installed in base dir, --plan reports selected="unsupported"
    buf = io.StringIO()
    with redirect_stdout(buf):
        entry.main(tmp_path, [
            "--devices", "0", "--target-sm", "80", "--",
            "pred", "-i", str(mod_job), "-o", str(tmp_path / "out"),
            "--root", str(tmp_path), "--plan",
        ])
    plan = json.loads(buf.getvalue())
    assert plan["plan"] is True
    assert plan["gpu_executed"] is False
    assert plan["selected"] == "unsupported"
    assert plan["multimodal_if_eligible"] is False
    assert plan["seeds"] == [101, 102]
    assert plan["job_plans"] == [{"name": "mod_prot", "seeds": [101, 102]}]


def test_p1_04_verify_predictions_requires_15_files_and_finite_scores(tmp_path):
    pred_root = tmp_path / "predictions"
    seed_dir = pred_root / "jobA" / "seed_101" / "predictions"
    seed_dir.mkdir(parents=True)
    planned = [{"name": "jobA", "seeds": [101]}]
    for slot in range(5):
        (seed_dir / f"jobA_sample_{slot}.cif").write_text("data_test\n")
        (seed_dir / f"jobA_summary_confidence_sample_{slot}.json").write_text(
            json.dumps({"ranking_score": 0.85})
        )
        (seed_dir / f"jobA_full_data_sample_{slot}.json").write_text(json.dumps({"ok": True}))
    res = multimodal.verify_predictions(pred_root, planned)
    assert res["verified_files"] == 15

    # Missing a full_data file fails verification
    (seed_dir / "jobA_full_data_sample_4.json").unlink()
    with pytest.raises(ValueError, match="unexpected output file set"):
        multimodal.verify_predictions(pred_root, planned)

    # NaN ranking_score fails verification
    (seed_dir / "jobA_full_data_sample_4.json").write_text("{}")
    (seed_dir / "jobA_summary_confidence_sample_0.json").write_text('{"ranking_score": NaN}')
    with pytest.raises(ValueError, match="non-finite"):
        multimodal.verify_predictions(pred_root, planned)

    # Boolean ranking_score (True is subclass of int in Python!) fails verification
    (seed_dir / "jobA_summary_confidence_sample_0.json").write_text('{"ranking_score": true}')
    with pytest.raises(ValueError, match="non-numeric"):
        multimodal.verify_predictions(pred_root, planned)

    # Truncated/invalid full_data JSON fails verification
    (seed_dir / "jobA_summary_confidence_sample_0.json").write_text('{"ranking_score": 0.9}')
    (seed_dir / "jobA_full_data_sample_0.json").write_text("{broken")
    with pytest.raises(json.JSONDecodeError):
        multimodal.verify_predictions(pred_root, planned)

    # Unexpected 16th extra file fails verification
    (seed_dir / "jobA_full_data_sample_0.json").write_text("{}")
    (seed_dir / "unexpected_extra.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected output file set"):
        multimodal.verify_predictions(pred_root, planned)


def test_file_ligand_traversal_and_empty_rna_rejected(tmp_path):
    # FILE_ ligand traversal rejected
    bad_lig = tmp_path / "bad_lig.json"
    bad_lig.write_text(json.dumps([{
        "name": "bad_lig", "modelSeeds": [101],
        "sequences": [{"ligand": {"ligand": "FILE_../secret.sdf", "count": 1}}],
    }]))
    with pytest.raises(ValueError, match="parent traversal"):
        multimodal.classify_input(bad_lig, tmp_path, None)

    # Valid FILE_ ligand normalized and hashed
    sdf = tmp_path / "lig.sdf"
    sdf.write_text("MOL\n")
    ok_lig = tmp_path / "ok_lig.json"
    ok_lig.write_text(json.dumps([{
        "name": "ok_lig", "modelSeeds": [101],
        "sequences": [{"ligand": {"ligand": "FILE_lig.sdf", "count": 1}}],
    }]))
    kind, req = multimodal.classify_input(ok_lig, tmp_path, None)
    assert kind == "multimodal" and req is not None
    assert req.jobs[0]["sequences"][0]["ligand"]["ligand"] == f"FILE_{sdf.resolve()}"
    assert str(sdf.resolve()) in req.input_hashes

    # Empty RNA sequence rejected
    empty_rna = tmp_path / "empty_rna.json"
    empty_rna.write_text(json.dumps([{
        "name": "empty_rna", "modelSeeds": [101],
        "sequences": [{"rnaSequence": {"sequence": "", "count": 1}}],
    }]))
    with pytest.raises(ValueError, match="invalid rnaSequence"):
        multimodal.classify_input(empty_rna, tmp_path, None)


def test_has_protein_modifications_detection():
    assert not multimodal.has_protein_modifications({
        "sequences": [{"proteinChain": {"sequence": "ACDEF", "count": 1}}]
    })
    assert not multimodal.has_protein_modifications({
        "sequences": [{"proteinChain": {"sequence": "ACDEF", "count": 1, "modifications": []}}]
    })
    assert multimodal.has_protein_modifications({
        "sequences": [{"proteinChain": {"sequence": "ACDEF", "count": 1, "modifications": [{"ptmPosition": 2, "ptmType": "CCD_MLY"}]}}]
    })


def test_materialize_all_targets_have_torch_library_multimodal_and_mm_bridge_guards(tmp_path):
    mat = runpy.run_path(str(NATIVE / "materialize.py"))["materialize"]
    for sm in (80, 90, 100, 120):
        out = tmp_path / f"sm{sm}"
        mat(RUNTIME / "a800/native", NATIVE / "images", sm, out)
        bridge = (out / "multimodal/mm_bridge.cpp").read_text()
        assert "TORCH_LIBRARY" in bridge
        assert "PYBIND11_MODULE" not in bridge
        build_py = (out / "build_runtime.py").read_text()
        assert "def compile_multimodal(" in build_py
        assert "-DMM_BRIDGE" in build_py
        assert "libtorch_python" not in build_py
        assert '"multimodal_extensions"' in build_py
        geom = (out / "core/adapter/shared/geometry.hpp").read_text()
        assert "#ifdef MM_BRIDGE" in geom
        assert "multimodal geometry" in geom
        b103 = (out / "core/model/large/b103_template.hpp").read_text()
        assert "uniform_gap" in b103 and "same_slots" in b103
        rd = (out / "core/operators/large-medium/range_driver.inc").read_text()
        assert "#ifdef MM_BRIDGE" in rd
        if sm == 90:
            assert build_py.count("-DODE_HOPPER_LARGE") == 2


def test_worker_source_lock(tmp_path):
    """Restored source-tree lock regression test covering target_sha256, SM mismatch, and CLI digest."""
    build = runpy.run_path(str(NATIVE / "materialize.py"))
    out = tmp_path / "worker"
    build["materialize"](RUNTIME / "a800/native", NATIVE / "images", 80, out)
    verify = runpy.run_path(str(REPO / "scripts/bundle_workers.py"))["verify_worker_source"]
    spec = dict(
        target_sm=80,
        launcher={"runtime/cli.py": hashlib.sha256((out / "runtime/cli.py").read_bytes()).hexdigest()},
    )
    with pytest.raises(ValueError, match="source tree"):
        verify(spec)
    spec["target_sha256"] = hashlib.sha256((out / "target.json").read_bytes()).hexdigest()
    verify(spec)
    with pytest.raises(ValueError, match="source tree"):
        verify(dict(spec, target_sm=90))
    with pytest.raises(ValueError, match="CLI mismatch"):
        verify(dict(spec, launcher={}))


def test_rna_msa_per_job_and_file_integrity(tmp_path):
    asset = _write_a3m(tmp_path / "rna.a3m", "AUGC")
    path = tmp_path / "batch.json"
    def job(name, **values):
        return {"name": name, "modelSeeds": [101],
                "sequences": [{"rnaSequence": dict(sequence="AUGC", count=1, **values)}]}
    path.write_text(json.dumps([job("file", unpairedMsaPath=asset.name),
                                job("none"), job("inline", unpairedMsa=">q\nAU\nGC\n")]))
    _, req = multimodal.classify_input(path, tmp_path, None)
    assert [multimodal._has_rna_msa(j) for j in req.jobs] == [True, False, True]
    assert req.input_hashes == {str(asset.resolve()): hashlib.sha256(asset.read_bytes()).hexdigest()}
    multimodal._verify_input_hashes(req.input_hashes)
    asset.write_text(">q\nAUGC\n>b\nACGC\n")
    with pytest.raises(ValueError):
        multimodal._verify_input_hashes(req.input_hashes)
    for bad in (dict(unpairedMsa=">q\nAGGC"), dict(pairedMsaPath=asset.name),
                dict(unpairedMsaPath=asset.name, unpairedMsa=">q\nAUGC")):
        path.write_text(json.dumps([job("bad", **bad)]))
        with pytest.raises(ValueError):
            multimodal.classify_input(path, tmp_path, None)


def test_import_cache_checks_sources_and_cleans_up(tmp_path, monkeypatch):
    from ode_portable import import_cache
    import importlib.util

    src = tmp_path / "pkg"
    src.mkdir()
    f = src / "value.py"
    f.write_text("x = 1\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(import_cache, "_cold_groups", lambda: [[str(src)]])
    monkeypatch.setattr(sys, "pycache_prefix", None)
    with pytest.raises(RuntimeError, match="original failure"):
        with import_cache.cold_imports():
            prefix = Path(sys.pycache_prefix)
            import_cache._build(str(prefix), [str(src)])
            pyc = Path(importlib.util.cache_from_source(str(f)))
            assert pyc.read_bytes()[4:8] == (3).to_bytes(4, "little")
            f.write_text("x = 2\n")
            spec = importlib.util.spec_from_file_location("value", str(f))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            assert module.x == 2
            raise RuntimeError("original failure")
    assert sys.pycache_prefix is None and not prefix.exists()


def test_confidence_stream_is_identical_to_full_json(tmp_path):
    np = pytest.importorskip("numpy")
    from ode_portable.confidence_io import _write_full

    rng = np.random.default_rng(31)
    x = np.round(rng.uniform(0, 32, (513, 257)).astype(np.float32), 2)
    data = {"token_pair_pae": x.T, "grid": np.arange(6401, dtype=np.float32)[None] / 100,
            "indices": np.arange(101), "axis": np.empty((2, 0), dtype=np.float32)}
    path = tmp_path / "confidence.json"
    for value in (0.5, -0., 70., 0.001, np.inf, np.nan):
        x[4, 150] = value
        _write_full(data, path)
        assert path.read_bytes() == json.dumps({k: v.tolist() for k, v in data.items()}).encode()


def test_readback_never_authorizes_modified_json(tmp_path):
    from threading import Event
    plan = [{"name": "case", "seeds": [101]}]
    folder = tmp_path / "case" / "seed_101" / "predictions"
    folder.mkdir(parents=True)
    for i in range(5):
        (folder / f"case_sample_{i}.cif").write_text("data_case")
        (folder / f"case_summary_confidence_sample_{i}.json").write_text('{"ranking_score": 0.5}')
        (folder / f"case_full_data_sample_{i}.json").write_text("{}")
    checked = multimodal._readback(tmp_path, plan, Event())
    assert len(checked) == 5
    assert multimodal.verify_predictions(tmp_path, plan, checked)["verified_files"] == 15
    (folder / "case_full_data_sample_3.json").write_text("[]")
    with pytest.raises(ValueError):
        multimodal.verify_predictions(tmp_path, plan, checked)


@pytest.mark.parametrize("count", [1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024])
def test_atom_window_layout_and_tail(count):
    import torch
    pos = torch.arange(3 * count, dtype=torch.float32).reshape(count, 3)
    uid = torch.arange(count) // 5
    feat = dict(ref_pos=pos, ref_space_uid=uid)
    multimodal._atom_windows(feat, torch)
    blocks = (count + 31) // 32
    q = torch.arange(blocks * 32).reshape(blocks, 32, 1)
    k = torch.arange(blocks)[:, None, None] * 32 + torch.arange(128) - 48
    valid = (q < count) & (k >= 0) & (k < count)
    q = q.masked_fill(q >= count, count)
    k = k.masked_fill((k < 0) | (k >= count), count)
    xyz = torch.cat((pos, torch.zeros(1, 3)))
    ids = torch.cat((uid, uid.new_zeros(1)))
    assert torch.equal(feat["d_lm"], xyz[q] - xyz[k])
    assert torch.equal(feat["v_lm"], (ids[q] == ids[k]).unsqueeze(-1))
    assert torch.equal(feat["pad_info"]["mask_trunked"], valid)


@pytest.mark.parametrize("sm", [80, 90, 100, 120])
@pytest.mark.parametrize("mask", [0, 1, 2, 3])
def test_mixed_options(tmp_path, monkeypatch, sm, mask):
    job = tmp_path / "mixed.json"
    job.write_text(json.dumps([dict(name="complex", modelSeeds=[101, 102], sequences=[
        {"proteinChain": {"sequence": "ACDEFGHIK", "count": 1}},
        {"ligand": {"ligand": "CCD_ATP", "count": 1}},
    ])]))
    monkeypatch.setattr(multimodal, "available", lambda root, target: root if target == sm else None)
    monkeypatch.setattr(entry, "host_compatible", lambda: True)
    flags = [flag for bit, flag in [(1, "--attn-compression"), (2, "--early-stop")] if mask & bit]
    with redirect_stdout(io.StringIO()) as stream:
        entry.main(tmp_path, ["--devices", "0", "--target-sm", str(sm), *flags,
                              "--", "pred", "-i", str(job), "-o", str(tmp_path/"out"), "--plan"])
    state = json.loads(stream.getvalue())
    assert state["selected"] == "native-multimodal" and state["options375"] == mask
    env = multimodal._options_environment({"ODE_OPTIONS375": "bad"}, state)
    assert env.get("ODE_OPTIONS375") == (str(mask) if mask else None)
    planned = [{"name": "complex", "seeds": [101, 102]}]
    rounds = 6 if mask & 2 else 10
    heads = 1536 * rounds - (8 if mask & 1 else 0)
    log = "".join(f"MMOPTIONS {seed} {mask} {rounds} {heads}\n" for seed in (101, 102)) if mask else ""
    multimodal._options_receipts(log, state, planned)
    assert state["effective_cycles"] == [rounds, rounds]
    assert state["attention_heads_executed"] == 2 * heads
    with pytest.raises(ValueError):
        multimodal._options_receipts(log + "MMOPTIONS 101 3 5 7000\n", state, planned)
    if mask:
        with pytest.raises(ValueError):
            multimodal._options_receipts("", state, planned)
