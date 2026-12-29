"""The public source set and its sdist manifest have explicit boundaries."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("community_export", ROOT / "scripts/export_community_source.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_content_manifest_is_self_excluding_and_preserved_by_sdist(tmp_path):
    repo = tmp_path / "repo"
    (repo / "packaging").mkdir(parents=True)
    (repo / "README.md").write_text("public\n")
    (repo / "packaging/community-source-files.json").write_text(json.dumps({"files": ["README.md"]}))
    result = module.export(repo, tmp_path / "out")
    assert result["files"] == {"README.md": hashlib.sha256(b"public\n").hexdigest()}
    assert "SOURCE_SHA256.json" not in result["files"]
    assert (tmp_path / "out/SOURCE_SHA256.json").is_file()
    assert "SOURCE_SHA256.json" in (ROOT / "MANIFEST.in").read_text()


@pytest.mark.parametrize("name", ["../secret", "/secret", "private_evidence/a", "benchmarks/a", "SOURCE_SHA256.json"])
def test_export_rejects_private_or_self_referential_paths(tmp_path, name):
    (tmp_path / "packaging").mkdir()
    (tmp_path / "packaging/community-source-files.json").write_text(json.dumps({"files": [name]}))
    with pytest.raises(ValueError):
        module.export(tmp_path, tmp_path.parent / "unused")


def test_real_export_includes_every_runtime_python_module_and_cp_usage(tmp_path):
    # A green source-tree/import test cannot detect a new module omitted from
    # the explicit community allowlist. Exercise the real export payload.
    names = set(json.loads((ROOT / "packaging/community-source-files.json").read_text())["files"])
    runtime = {p.relative_to(ROOT).as_posix() for p in (ROOT / "src/opendde_kernel").rglob("*.py")
               if "__pycache__" not in p.parts}
    # The host wheels import the prediction launcher separately from src/.
    # Also require the C++ headers used by the worker materializer.
    for subdir in ("portable/ode_portable", "portable/native", "a800/native/runtime"):
        runtime.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "src/runtime" / subdir).rglob("*")
                       if p.is_file() and p.suffix in {".py", ".hpp", ".inc", ".cpp"})
    assert {"docs/assets/cf-memory.png", "docs/assets/cf-memory.svg",
            "docs/performance/cf-single-gpu.csv", "src/runtime/README.md"} <= names
    assert not any(n.startswith(("a800/", "portable/", "arm-actions/", "src/runtime/a800/binaries/")) for n in names)
    assert runtime <= names, sorted(runtime - names)
    assert "docs/CP_INFERENCE.md" in names
    assert "tests/unit/test_cp_trimul_norm_layout.py" in names
    assert {
        "docs/performance/cp-capacity.json",
        "docs/performance/plot_cp_capacity.py",
        "docs/assets/cp-capacity-scaling.svg",
        "docs/assets/cp-capacity-scaling.pdf",
        "docs/assets/cp-capacity-scaling.png",
    } <= names
    result = module.export(ROOT, tmp_path / "public", require_clean=False)
    assert runtime <= result["files"].keys()
    for name in runtime:
        assert result["files"][name] == hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    assert not any(part in {".git", "private_evidence", "artifacts"}
                   for name in result["files"] for part in Path(name).parts)
