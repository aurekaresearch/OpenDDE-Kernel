#!/usr/bin/env python3
"""Stage validated OpenDDE-Kernel shared libraries for a binary wheel build."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def _shared_library(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    if resolved.read_bytes()[:4] != b"\x7fELF":
        raise ValueError(f"expected a Linux ELF shared library: {resolved}")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda-library", required=True, type=Path)
    parser.add_argument("--projection-library", required=True, type=Path)
    parser.add_argument("--flash-backward-library", required=True, type=Path)
    parser.add_argument("--flash-forward-library", type=Path)
    parser.add_argument("--exact-library", type=Path)
    parser.add_argument("--exact-metadata-library", type=Path)
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path("src/opendde_kernel/lib"),
    )
    args = parser.parse_args()

    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if (args.exact_library is None) != (args.exact_metadata_library is None):
        parser.error(
            "--exact-library and --exact-metadata-library must be provided together"
        )
    artifacts = [
        (_shared_library(args.cuda_library), "lifernel_cuda.so"),
        (
            _shared_library(args.projection_library),
            "lifernel_head_major_projection.so",
        ),
        (
            _shared_library(args.flash_backward_library),
            "lifernel_flash_pair_bias.so",
        ),
    ]
    if args.exact_library is not None:
        artifacts.extend(
            [
                (
                    _shared_library(args.exact_library),
                    "lifernel_exact_attention.so",
                ),
                (
                    _shared_library(args.exact_metadata_library),
                    "lifernel_exact_metadata.so",
                ),
            ]
        )
    if args.flash_forward_library is not None:
        artifacts.append(
            (
                _shared_library(args.flash_forward_library),
                "triattn_sm80_ext_32.so",
            )
        )
    for source, filename in artifacts:
        target = destination / filename
        # Re-staging an already populated package directory is a valid release
        # workflow.  Do not unlink a regular file and then try to copy it onto
        # itself.  Symlinks are intentionally *not* accepted here: those must
        # still be replaced by independent wheel-owned files below.
        if (
            target.exists()
            and not target.is_symlink()
            and source == target.resolve()
        ):
            print(target)
            continue
        # Developer checkouts may use this filename as a symlink to a research
        # build. ``copy2`` follows such a link and leaves the staged package
        # dependent on an absolute server-only path. Replace the directory
        # entry so every wheel artifact is an independent regular file.
        if target.is_symlink() or target.exists():
            target.unlink()
        shutil.copy2(source, target)
        print(target)


if __name__ == "__main__":
    main()
