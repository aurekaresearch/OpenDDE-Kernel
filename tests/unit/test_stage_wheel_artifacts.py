from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_stage_wheel_artifacts_includes_fast_backward(tmp_path):
    inputs = {}
    for name in ("core", "projection", "flash"):
        path = tmp_path / f"{name}.so"
        path.write_bytes(b"\x7fELF" + name.encode())
        inputs[name] = path
    destination = tmp_path / "staged"
    script = Path(__file__).resolve().parents[2] / "scripts/stage_wheel_artifacts.py"

    subprocess.run(
        [
            sys.executable,
            str(script),
            "--cuda-library",
            str(inputs["core"]),
            "--projection-library",
            str(inputs["projection"]),
            "--flash-backward-library",
            str(inputs["flash"]),
            "--destination",
            str(destination),
        ],
        check=True,
    )

    assert (destination / "lifernel_cuda.so").read_bytes() == inputs[
        "core"
    ].read_bytes()
    assert (
        destination / "lifernel_head_major_projection.so"
    ).read_bytes() == inputs["projection"].read_bytes()
    assert (destination / "lifernel_flash_pair_bias.so").read_bytes() == inputs[
        "flash"
    ].read_bytes()


def test_stage_wheel_artifacts_includes_exact_pair(tmp_path):
    inputs = {}
    for name in ("core", "projection", "flash", "exact", "metadata"):
        path = tmp_path / f"{name}.so"
        path.write_bytes(b"\x7fELF" + name.encode())
        inputs[name] = path
    destination = tmp_path / "staged"
    script = Path(__file__).resolve().parents[2] / "scripts/stage_wheel_artifacts.py"

    subprocess.run(
        [
            sys.executable,
            str(script),
            "--cuda-library",
            str(inputs["core"]),
            "--projection-library",
            str(inputs["projection"]),
            "--flash-backward-library",
            str(inputs["flash"]),
            "--exact-library",
            str(inputs["exact"]),
            "--exact-metadata-library",
            str(inputs["metadata"]),
            "--destination",
            str(destination),
        ],
        check=True,
    )

    assert (destination / "lifernel_exact_attention.so").read_bytes() == inputs[
        "exact"
    ].read_bytes()
    assert (destination / "lifernel_exact_metadata.so").read_bytes() == inputs[
        "metadata"
    ].read_bytes()


def test_stage_wheel_artifacts_replaces_research_symlink(tmp_path):
    inputs = {}
    for name in ("core", "projection", "flash"):
        path = tmp_path / f"{name}.so"
        path.write_bytes(b"\x7fELF" + name.encode())
        inputs[name] = path
    destination = tmp_path / "staged"
    destination.mkdir()
    stale = tmp_path / "stale.so"
    stale.write_bytes(b"\x7fELFstale")
    staged_flash = destination / "lifernel_flash_pair_bias.so"
    staged_flash.symlink_to(stale)
    script = Path(__file__).resolve().parents[2] / "scripts/stage_wheel_artifacts.py"

    subprocess.run(
        [
            sys.executable,
            str(script),
            "--cuda-library",
            str(inputs["core"]),
            "--projection-library",
            str(inputs["projection"]),
            "--flash-backward-library",
            str(inputs["flash"]),
            "--destination",
            str(destination),
        ],
        check=True,
    )

    assert not staged_flash.is_symlink()
    assert staged_flash.read_bytes() == inputs["flash"].read_bytes()
    assert stale.read_bytes() == b"\x7fELFstale"


def test_stage_wheel_artifacts_allows_in_place_restage(tmp_path):
    destination = tmp_path / "staged"
    destination.mkdir()
    names = {
        "--cuda-library": "lifernel_cuda.so",
        "--projection-library": "lifernel_head_major_projection.so",
        "--flash-backward-library": "lifernel_flash_pair_bias.so",
    }
    arguments = []
    for flag, filename in names.items():
        path = destination / filename
        path.write_bytes(b"\x7fELF" + filename.encode())
        arguments.extend((flag, str(path)))
    script = Path(__file__).resolve().parents[2] / "scripts/stage_wheel_artifacts.py"

    subprocess.run(
        [sys.executable, str(script), *arguments, "--destination", str(destination)],
        check=True,
    )

    for filename in names.values():
        assert (destination / filename).read_bytes().startswith(b"\x7fELF")
