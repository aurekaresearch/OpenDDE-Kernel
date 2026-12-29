"""Published supplementary observations remain internally scoped and reproducible."""
import csv
import json
import statistics
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def test_readme_uses_25_step_commands_and_preserves_200_step_results():
    readme = (ROOT / "README.md").read_text()
    assert "--step 25" in readme and "--step 200" not in readme
    assert "ColabFold-CUDA" in readme
    assert "docs/assets/cf-memory.png" in readme
    historical = (ROOT / "docs/PERFORMANCE.md").read_text()
    assert "200 diffusion steps" in historical
    for name in ("speed.png", "memory.png"):
        assert "assets/" + name in historical
        assert (ROOT / "docs/assets" / name).is_file()


def test_readme_speed_savings_use_the_length_matched_inputs():
    readme = (ROOT / "README.md").read_text()
    with (ROOT / "docs/performance/cf-single-gpu.csv").open() as source:
        records = list(csv.DictReader(source))
    assert len({(row["gpu"], row["input"]) for row in records}) == len(records)
    assert {row["in_readme"] for row in records} == {"0", "1"}
    for row in records:
        for engine in ("cf", "kernel"):
            first, second, total, peak = (
                float(row[f"{engine}_{field}"])
                for field in ("first_s", "second_s", "total_s", "peak_MiB")
            )
            assert all(math.isfinite(x) and x > 0 for x in (first, second, total, peak))
            assert first + second <= total + 1e-6

    targets = {}
    for gpu, label in (("PRO5000", "RTX PRO 5000"), ("A800", "A800"), ("H200", "H200")):
        rows = [r for r in records if r["gpu"] == gpu and r["in_readme"] == "1"]
        targets[gpu] = sorted((int(r["tokens"]), r["input"]) for r in rows)
        lengths = [n for n, _ in targets[gpu]]
        cells = [label, f"{min(lengths)}–{max(lengths)}"]
        for field in ("first_s", "second_s", "total_s"):
            savings = statistics.median(
                100 * (1 - float(r[f"kernel_{field}"]) / float(r[f"cf_{field}"]))
                for r in rows
            )
            cells.append(f"{savings:.1f}%")
        assert "| " + " | ".join(cells) + " |" in readme.replace("**", "")
    assert targets["A800"] == targets["H200"]
    assert len(targets["A800"]) == len(targets["PRO5000"]) == 11
    assert max(abs(a[0] - b[0]) for a, b in zip(targets["A800"], targets["PRO5000"])) <= 35


def test_h200_observations_keep_protocol_and_pair_boundaries():
    data=json.loads((ROOT/'docs/performance/h200-backends.json').read_text())
    assert data['runtime_commit']=='543c383179084624cb602f4bf12375c64c23bc3b'
    assert data['protocol']['diffusion_steps']==25
    assert data['protocol']['recycles']==10
    assert data['protocol']['seeds']==[101,102]
    assert data['protocol']['samples_per_seed']==5
    keys=[]
    for cell in data['performance']:
        keys.append((cell['cp'],cell['n']))
        assert cell['same_physical_devices_within_pair']
        assert cell['cold_cache_parity'] is False
        for arm in cell['arms'].values():
            assert arm['finite_outputs']==10
            assert len(arm['audit_sha256'])==64
            for key in ('cold_seconds','resident_seconds','allocated_gib','reserved_gib','nvml_mib'):
                assert math.isfinite(arm[key]) and arm[key]>0
        expected=cell['arms']['bioir']['resident_seconds']/cell['arms']['own']['resident_seconds']
        assert math.isclose(cell['resident_speedup'],expected,rel_tol=1e-12)
    assert len(keys)==len(set(keys))
    assert {(1,201),(1,532),(1,1094),(2,1094),(4,1094),(8,532),(8,1094)} <= set(keys)
    for case in data['experimental_quality']:
        assert case['matched_ca']>0
        for arm in case['arms'].values():
            assert len(arm)==10 and sum(r['top1_by_self_score'] for r in arm)==2
            assert [r['seed'] for r in arm]==[101]*5+[102]*5
            assert all(math.isfinite(r[case['metric']]) and r[case['metric']]>=0 for r in arm)

def test_h200_report_and_reproducer_are_in_public_source():
    names=set(json.loads((ROOT/'packaging/community-source-files.json').read_text())['files'])
    expected={'docs/PERFORMANCE.md','docs/performance/h200-backends.json',
              'docs/performance/plot_h200_backends.py','tests/unit/test_h200_validation_data.py'}
    expected.update('docs/assets/h200-backend-comparison.'+ext for ext in ('pdf','svg','png'))
    assert expected <= names


def test_native_cli_evidence_remains_bound_to_the_measured_wheels():
    data=json.loads((ROOT/'docs/performance/h200-cp25/native-release.json').read_text())
    assert data['wheels'][0]['sha256']=='df80b4f0ff7f7551fec5b499fc7e0d31e0b193bbffcffab468f3bb6cdf81c07e'
    assert data['kernel_runtime']=='ffa8943088a45c01323e079afc5d5d330767fc1e'
    assert data['consumer']=='65b0ac5dcf1e6725ce5ce52cff1b6390a7942937'
    assert data['protocol']==dict(steps=25,recycles=10,seeds=[101,102],samples_per_seed=5,original_msa=True)
    cells=data['native_cli']
    assert sorted((x['tokens'],x['cp']) for x in cells)==[(201,1),(532,4),(1094,1),(1094,2),(1094,4),(1094,8)]
    for x in cells:
        assert x['finite_full_data']==x['outputs']==10 and x['selected_ranks']==x['pairformer_ranks']==x['cp']
        assert x['first_s']>0 and x['resident_s']>0
        assert len(x['peak_nvml_mib_per_device'])==x['cp'] and min(x['peak_nvml_mib_per_device'])>0
        if x['cp']>1:
            assert x['denoiser_active_ranks']==min(5,x['cp'])
        if x['torch_reference'] is not None:
            assert sorted((v['seed'],v['generation']) for v in x['matched_outputs'])==[
                (s,g) for s in (101,102) for g in range(5)]
            assert all(math.isfinite(v['rmsd']) and v['rmsd']>=0 for v in x['matched_outputs'])
        else:
            assert not x['matched_outputs']


def test_release_selection_boundary_uses_one_input_and_one_cost_definition():
    data=json.loads((ROOT/'docs/performance/h200-cp25/native-release.json').read_text())
    boundary=data['selection_boundary']
    a,b=boundary['arms']
    assert (a['cp'],b['cp'])==(1,2)
    assert a['tokens']==b['tokens']==1536
    assert a['input_sha256']==b['input_sha256'] and a['checkpoint_sha256']==b['checkpoint_sha256']
    for x in (a,b):
        assert x['finite_outputs']==10 and x['peak_nvml_gib']>0
        assert math.isclose(x['gpu_seconds'],x['cp']*x['resident_s'])
    ref=boundary['cp2_vs_cp1']
    assert sorted((v['seed'],v['generation']) for v in ref['samples'])==[(s,g) for s in (101,102) for g in range(5)]
    assert math.isclose(ref['max_A'],max(v['rmsd'] for v in ref['samples']))
