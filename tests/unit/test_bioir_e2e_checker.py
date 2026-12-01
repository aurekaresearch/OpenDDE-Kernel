from __future__ import annotations

import json
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location('kernel_bioir_e2e_checker',
    Path(__file__).resolve().parents[2]/'scripts/check_bioir_opendde_e2e.py')
_checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_checker)
validate = _checker.validate


def _write_run(tmp_path, coverage, report, artifact=None, *, structure=True):
    output = tmp_path / "output"
    output.mkdir()
    (output / "prediction.json").write_text(
        json.dumps({"score": 0.75} if artifact is None else artifact)
    )
    if structure:
        (output / "prediction.cif").write_text("data_prediction\n#\n")
    log = tmp_path / "container.log"
    log.write_text(
        "LIFERNEL_BIOIR_MODULE_REPORT="
        + json.dumps(report)
        + "\n"
        + "LIFERNEL_BIOIR_COVERAGE="
        + json.dumps(coverage)
        + "\n"
    )
    return log, output


def _single_report():
    return [
        {
            "site": "input.*",
            "requested": "bioir",
            "active": "torch",
            "reason": "e2e_numerical_gate_failed",
            "calls": 0,
            "fallbacks": 0,
            "last_fallback": None,
        },
        {
            "site": "pairformer_stack",
            "requested": "bioir",
            "active": "bioir",
            "reason": "full_pairformer_delegate",
            "calls": 2,
            "fallbacks": 0,
            "last_fallback": None,
        },
        {
            "site": "confidence_head",
            "requested": "bioir",
            "active": "bioir",
            "reason": "full_confidence_delegate",
            "calls": 1,
            "fallbacks": 0,
            "last_fallback": None,
        },
    ]


def _cp_report():
    return [
        {
            "site": "input.*",
            "requested": "bioir",
            "active": "torch",
            "reason": "foldcp_component_not_yet_implemented",
            "calls": 0,
            "fallbacks": 0,
            "last_fallback": None,
        },
        {
            "site": "pairformer_stack",
            "requested": "bioir",
            "active": "mixed",
            "reason": "foldcp_bioir_triangle_attention_with_opendde_ring",
            "calls": 1,
            "fallbacks": 0,
            "last_fallback": None,
        },
    ]


def test_single_route_requires_real_bioir_execution_and_input_fallback(tmp_path):
    log, output = _write_run(
        tmp_path,
        {
            "requested_sites": 3,
            "calls": 3,
            "bioir_executed": ["pairformer_stack"],
            "mixed_routes": [],
            "torch_routes": ["input.*"],
            "fallbacks": 0,
        },
        _single_report(),
    )

    result = validate(log, output, "single")

    assert result["status"] == "passed"
    assert result["rank_reports"] == 1


def test_cp_route_requires_completed_mixed_pairformer_call(tmp_path):
    log, output = _write_run(
        tmp_path,
        {
            "requested_sites": 2,
            "calls": 1,
            "bioir_executed": [],
            "mixed_routes": ["pairformer_stack"],
            "torch_routes": ["input.*"],
            "fallbacks": 0,
        },
        _cp_report(),
    )

    assert validate(log, output, "cp")["status"] == "passed"


def test_checker_rejects_nonfinite_artifacts(tmp_path):
    log, output = _write_run(
        tmp_path,
        {
            "requested_sites": 3,
            "calls": 3,
            "bioir_executed": ["pairformer_stack", "confidence_head"],
            "mixed_routes": [],
            "torch_routes": ["input.*"],
            "fallbacks": 0,
        },
        _single_report(),
        artifact={"score": float("nan")},
    )

    with pytest.raises(ValueError, match="non-finite"):
        validate(log, output, "single")


def test_checker_rejects_empty_module_report(tmp_path):
    log, output = _write_run(
        tmp_path,
        {
            "requested_sites": 1,
            "calls": 1,
            "fallbacks": 0,
            "bioir_executed": ["pairformer_stack"],
            "mixed_routes": [],
            "torch_routes": ["input.*"],
        },
        [],
    )
    with pytest.raises(ValueError, match="report is empty"):
        validate(log, output, "single")


def test_checker_requires_structure_artifact(tmp_path):
    log, output = _write_run(
        tmp_path,
        {
            "requested_sites": 3,
            "calls": 3,
            "fallbacks": 0,
            "bioir_executed": ["pairformer_stack", "confidence_head"],
            "mixed_routes": [],
            "torch_routes": ["input.*"],
        },
        _single_report(),
        structure=False,
    )
    with pytest.raises(ValueError, match="no CIF/PDB"):
        validate(log, output, "single")
