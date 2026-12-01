#!/usr/bin/env python3
"""Fail closed on common integrity, provenance, and packaging release mistakes."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

TEXT_SUFFIXES = {
    "",
    ".cfg",
    ".cpp",
    ".cu",
    ".cuh",
    ".csv",
    ".h",
    ".hpp",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".rst",
    ".toml",
    ".tsv",
    ".txt",
    ".svg",
    ".yaml",
    ".yml",
}
SUSPICIOUS_SUFFIXES = {
    ".ckpt",
    ".key",
    ".log",
    ".pem",
    ".pt",
    ".pth",
    ".pyc",
    ".pyo",
    ".safetensors",
}
SUSPICIOUS_PARTS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
}
TEXT_PATTERNS = {
    "private_key": re.compile(rb"BEGIN (?:[A-Z ]+ )?PRIVATE KEY"),
    "hardcoded_secret": re.compile(
        rb"(?i)(?:password|passwd|secret|api[_-]?key|access[_-]?token|private[_-]?key)"
        rb"\s*[:=]\s*['\"][^'\"\r\n]{4,}['\"]"
    ),
    "internal_path": re.compile(
        rb"(?:(?<![A-Za-z0-9_.-])/(?:Users|home)/[A-Za-z0-9_.-]+(?:/|$)"
        rb"|(?<![A-Za-z0-9_.-])/data(?:-[0-9]+)?/[A-Za-z0-9_.-]+(?:/|$)"
        rb"|(?:xm|kr)-[0-9]{2}-[A-Za-z0-9_-]+)"
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_members(path: Path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    yield info.filename, archive.read(info)
        return
    with tarfile.open(path, "r:gz") as archive:
        for info in archive.getmembers():
            if info.isfile():
                stream = archive.extractfile(info)
                assert stream is not None
                yield info.name, stream.read()


def audit_archive(path: Path) -> dict[str, object]:
    findings: list[dict[str, str]] = []
    names: list[str] = []
    for name, payload in archive_members(path):
        names.append(name)
        member = PurePosixPath(name)
        if member.is_absolute() or ".." in member.parts:
            findings.append({"kind": "unsafe_path", "member": name})
        if member.suffix.lower() in SUSPICIOUS_SUFFIXES or any(
            part in SUSPICIOUS_PARTS for part in member.parts
        ):
            findings.append({"kind": "unexpected_artifact", "member": name})
        if member.suffix.lower() in TEXT_SUFFIXES and len(payload) <= 2 * 1024 * 1024:
            for kind, pattern in TEXT_PATTERNS.items():
                if pattern.search(payload):
                    findings.append({"kind": kind, "member": name})
    lower_names = [name.lower() for name in names]
    if path.suffix == ".whl" and not any("license" in name for name in lower_names):
        findings.append({"kind": "missing_license", "member": ""})
    if path.name.startswith("bionemo_ir-") and not any(
        "third_party_notices" in name for name in lower_names
    ):
        findings.append({"kind": "missing_third_party_notices", "member": ""})
    return {"members": len(names), "findings": findings}


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit source and wheel archives for unsafe paths and common private artifacts.")
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = {path.name: audit_archive(path) for path in args.archives}
    report = {"passed": all(not row["findings"] for row in results.values()), "archives": results}
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
