"""Validate one detached OpenDDE/BioIR E2E run from logs and artifacts."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

_REPORT_PREFIX = "LIFERNEL_BIOIR_MODULE_REPORT="
_COVERAGE_PREFIX = "LIFERNEL_BIOIR_COVERAGE="
_NONFINITE_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_])(?:nan|[-+]?inf(?:inity)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _assert_finite_tree(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite JSON value at {path}: {value!r}")
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_tree(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_tree(item, f"{path}[{index}]")


def _prefixed_json(log: str, prefix: str) -> list[Any]:
    values = []
    for line in log.splitlines():
        marker = line.find(prefix)
        if marker >= 0:
            values.append(json.loads(line[marker + len(prefix) :]))
    return values


def _validate_coverage(coverage: dict[str, Any], route: str) -> None:
    if int(coverage.get("requested_sites", 0)) < 1:
        raise ValueError("BioIR coverage report contains no requested sites")
    if int(coverage.get("calls", 0)) < 1:
        raise ValueError("BioIR coverage report contains no completed calls")
    if route == "single":
        if not coverage.get("bioir_executed"):
            raise ValueError("P1 run did not execute any complete BioIR module")
        if "input.*" not in coverage.get("torch_routes", ()):
            raise ValueError("P1 run did not expose the mandatory Torch input route")
    elif route == "cp":
        if "pairformer_stack" not in coverage.get("mixed_routes", ()):
            raise ValueError(
                "1xP run did not report the mixed Ring/BioIR Pairformer route"
            )
    else:
        raise ValueError(f"unsupported route expectation: {route!r}")


def _validate_module_report(
    report: list[dict[str, Any]], coverage: dict[str, Any], route: str
) -> None:
    if not report:
        raise ValueError("BioIR module report is empty")
    if len(report) != int(coverage["requested_sites"]):
        raise ValueError("module report site count does not match coverage summary")
    required = {
        "site",
        "requested",
        "active",
        "reason",
        "calls",
        "fallbacks",
        "last_fallback",
    }
    by_site: dict[str, dict[str, Any]] = {}
    for row in report:
        missing = required - row.keys()
        if missing:
            raise ValueError(f"module report row is missing fields: {sorted(missing)}")
        site = str(row["site"])
        if site in by_site:
            raise ValueError(f"duplicate BioIR module report site: {site}")
        calls = int(row["calls"])
        fallbacks = int(row["fallbacks"])
        if calls < 0 or fallbacks < 0 or fallbacks > calls:
            raise ValueError(
                f"invalid call/fallback counts for {site}: {calls}/{fallbacks}"
            )
        if not str(row["reason"]):
            raise ValueError(f"module report has no routing reason for {site}")
        if fallbacks and not row["last_fallback"]:
            raise ValueError(f"module report has unexplained fallback for {site}")
        by_site[site] = row

    if sum(int(row["calls"]) for row in report) != int(coverage["calls"]):
        raise ValueError("module report call total does not match coverage summary")
    if sum(int(row["fallbacks"]) for row in report) != int(
        coverage.get("fallbacks", 0)
    ):
        raise ValueError("module report fallback total does not match coverage summary")

    if route == "single":
        input_row = by_site.get("input.*")
        if input_row is None or input_row["active"] != "torch":
            raise ValueError(
                "P1 module report is missing the mandatory Torch input route"
            )
        if input_row["reason"] != "e2e_numerical_gate_failed":
            raise ValueError(
                "P1 input fallback does not carry its numerical-gate reason"
            )
        for site in coverage.get("bioir_executed", ()):
            row = by_site.get(site)
            if row is None or row["active"] != "bioir":
                raise ValueError(f"coverage claims an unreported BioIR hit: {site}")
            if int(row["calls"]) <= int(row["fallbacks"]):
                raise ValueError(
                    f"coverage claims BioIR execution without a hit: {site}"
                )
    else:
        row = by_site.get("pairformer_stack")
        if row is None or row["active"] != "mixed" or int(row["calls"]) < 1:
            raise ValueError(
                "1xP module report lacks a completed mixed Pairformer call"
            )


def validate(log_path: Path, output: Path, route: str) -> dict[str, Any]:
    log = log_path.read_text(errors="replace")
    reports = _prefixed_json(log, _REPORT_PREFIX)
    coverages = _prefixed_json(log, _COVERAGE_PREFIX)
    if not reports or not coverages:
        raise ValueError("missing final BioIR module report or coverage summary")
    if len(reports) != len(coverages):
        raise ValueError(
            f"report/coverage count mismatch: {len(reports)} != {len(coverages)}"
        )
    # Length equality is checked immediately above; avoid relying on
    # ``zip(strict=...)`` so the standalone checker can also run under the
    # older system Python commonly present on GPU hosts.
    for report, coverage in zip(reports, coverages):
        _validate_coverage(coverage, route)
        _validate_module_report(report, coverage, route)

    files = [path for path in output.rglob("*") if path.is_file()]
    model_artifacts = [
        path for path in files if path.suffix.lower() in {".json", ".cif", ".pdb"}
    ]
    if not model_artifacts:
        raise ValueError(f"no JSON/CIF/PDB artifacts found under {output}")
    structure_artifacts = [
        path for path in model_artifacts if path.suffix.lower() in {".cif", ".pdb"}
    ]
    if not structure_artifacts:
        raise ValueError(f"no CIF/PDB structure artifact found under {output}")
    json_count = 0
    for path in model_artifacts:
        text = path.read_text(errors="replace")
        if _NONFINITE_TOKEN.search(text):
            raise ValueError(f"non-finite token found in {path}")
        if path.suffix.lower() == ".json":
            payload = json.loads(text)
            _assert_finite_tree(payload)
            json_count += 1

    return {
        "status": "passed",
        "route": route,
        "rank_reports": len(reports),
        "coverage": coverages,
        "model_artifacts": len(model_artifacts),
        "structure_artifacts": len(structure_artifacts),
        "json_artifacts": json_count,
        "output": str(output),
        "log": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--route", choices=("single", "cp"), required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    result = validate(args.log, args.output, args.route)
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
