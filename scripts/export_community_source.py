"""Export the explicit community source set, with a self-excluding content manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess


def export(repo, output, *, require_clean=True):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(repo):
        raise ValueError("Output must be a new directory outside the source tree")
    config = json.loads((repo / "packaging/community-source-files.json").read_text())
    names = config["files"]
    if names != sorted(set(names)):
        raise ValueError("Export paths must be unique and sorted")
    for name in names:
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or "\\" in name
                or {".git", "private_evidence", "benchmarks", "__pycache__"}.intersection(path.parts)
                or name == "SOURCE_SHA256.json"):
            raise ValueError(f"Unsafe export path: {name}")
        source = repo / name
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Missing or non-regular source: {name}")
    commit = None
    if (repo / ".git").exists():
        if require_clean:
            # Ignored release artifacts can be present locally but absent on a fresh checkout.
            tracked = set(subprocess.check_output(
                ["git", "ls-files", "-z"], cwd=repo, text=True).split("\0"))
            missing = set(names) - tracked
            if missing:
                raise ValueError(f"Untracked release files: {sorted(missing)}")
            changed = subprocess.check_output(
                ["git", "status", "--porcelain", "--", *names], cwd=repo, text=True)
            if changed:
                raise ValueError("Commit the selected release inputs before exporting")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    hashes = {}
    output.mkdir(parents=True)
    for name in names:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / name, target)
        hashes[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest = {"schema": "community-source-content-v1", "git_commit": commit,
                "coverage": "All listed payload files; SOURCE_SHA256.json excludes itself. "
                            "sdist-generated PKG-INFO/setup.cfg/egg-info are outside this content set.",
                "files": hashes}
    (output / "SOURCE_SHA256.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export(args.repo, args.output)
    print(json.dumps({"files": len(result["files"]) + 1, "git_commit": result["git_commit"]}))
