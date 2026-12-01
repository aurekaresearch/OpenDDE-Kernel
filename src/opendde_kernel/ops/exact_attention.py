"""Explicit loader for the Torch-order BF16 Attention research core."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_LOADED_EXACT_LIBRARIES: set[Path] = set()
_LOADED_METADATA_LIBRARIES: set[Path] = set()
@dataclass(frozen=True)
class ExactAttentionSchedule:
    """Validated PV accumulation schedule for one cuBLASLt family."""

    strategy: int
    residue_tile: int = 32


_METADATA_SCHEDULE_CACHE: dict[
    tuple[object, ...], ExactAttentionSchedule | None
] = {}


def exact_attention_library_paths(
    core: str | os.PathLike[str] | None = None,
    metadata: str | os.PathLike[str] | None = None,
) -> tuple[Path, Path]:
    """Resolve the strict core and metadata companion without loading CUDA.

    Release wheels carry both files below ``opendde_kernel/lib``.  Explicit paths
    remain supported for research builds, but callers no longer need private
    server-only environment variables to select the accepted exact path.
    """

    package_lib = Path(__file__).resolve().parents[1] / "lib"
    if core is None:
        core = os.environ.get(
            "LIFERNEL_EXACT_ENDING_LIBRARY",
            package_lib / "lifernel_exact_attention.so",
        )
    if metadata is None:
        metadata = os.environ.get(
            "LIFERNEL_EXACT_METADATA_LIBRARY",
            package_lib / "lifernel_exact_metadata.so",
        )
    return (
        Path(core).expanduser().resolve(),
        Path(metadata).expanduser().resolve(),
    )


def exact_attention_available(
    core: str | os.PathLike[str] | None = None,
    metadata: str | os.PathLike[str] | None = None,
) -> bool:
    """Return whether a complete packaged strict-Attention pair is present."""

    core_path, metadata_path = exact_attention_library_paths(core, metadata)
    return core_path.is_file() and metadata_path.is_file()


class UnsupportedExactAttentionFamily(NotImplementedError):
    """Signal that strict Torch must handle this numerical family."""


def _schedule_from_metadata(metadata) -> ExactAttentionSchedule | None:
    algo, tile, requested, reduction, workspace, stage = (
        int(item) for item in metadata
    )
    if requested not in {0, 1} or reduction != 0 or workspace != 0:
        return None
    if algo == 24 and tile in {15, 17} and stage == 0:
        return ExactAttentionSchedule(strategy=2, residue_tile=32)
    if algo in {21, 23} and tile == 11 and stage in {13, 19}:
        return ExactAttentionSchedule(strategy=2, residue_tile=128)
    if algo == 31 and (
        (tile == 15 and stage == 17)
        or (tile == 17 and stage == 15)
    ):
        # This family peels the final K32 tile first, then accumulates the
        # remaining K32 tiles into two interleaved partials before one FP32
        # add. The order was recovered from the public binary instruction
        # schedule and independently confirmed against Torch bitwise output.
        # CUDA 13 selects the tile17/stage15 descriptor for the P2/crop544
        # local geometry; three independent full-core seeds reproduce Torch
        # bitwise with the same strategy, while both strategy-2 families fail.
        return ExactAttentionSchedule(strategy=3, residue_tile=32)
    return None


def _load_one_library(path, loaded: set[Path], description: str) -> Path:
    import torch

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{description} library not found at {resolved}")
    if loaded and resolved not in loaded:
        previous = next(iter(loaded))
        raise RuntimeError(
            f"the {description} operator namespace is already loaded from {previous}; "
            "loading a second implementation in one process is unsafe"
        )
    if resolved not in loaded:
        torch.ops.load_library(str(resolved))
        loaded.add(resolved)
    return resolved


def load_exact_attention_library(path: str | os.PathLike[str]) -> Path:
    """Load a prebuilt exact core without compiling during model execution."""

    return _load_one_library(path, _LOADED_EXACT_LIBRARIES, "exact Attention")


def _metadata_cache_key(
    *,
    metadata_library_path: str | os.PathLike[str],
    device,
    dtype,
    batches: int,
    keys: int,
    queries: int,
    head_dim: int,
) -> tuple[object, ...]:
    return (
        Path(metadata_library_path).expanduser().resolve(),
        str(device),
        dtype,
        int(batches),
        int(keys),
        int(queries),
        int(head_dim),
    )


def cached_exact_attention_schedule(
    *,
    metadata_library_path: str | os.PathLike[str],
    device,
    dtype,
    batches: int,
    keys: int,
    queries: int,
    head_dim: int,
) -> tuple[bool, ExactAttentionSchedule | None]:
    """Return whether a runtime geometry was probed and its safe schedule."""

    key = _metadata_cache_key(
        metadata_library_path=metadata_library_path,
        device=device,
        dtype=dtype,
        batches=batches,
        keys=keys,
        queries=queries,
        head_dim=head_dim,
    )
    return key in _METADATA_SCHEDULE_CACHE, _METADATA_SCHEDULE_CACHE.get(key)


def select_exact_attention_schedule(
    query,
    value,
    *,
    metadata_library_path: str | os.PathLike[str],
) -> ExactAttentionSchedule | None:
    """Map the active cuBLASLt numerical family to a validated exact schedule.

    The family mapping is intentionally conservative.  An unknown family is a
    request to retain the original Torch operation, never a trial dispatch.
    """

    import torch

    resolved = _load_one_library(
        metadata_library_path,
        _LOADED_METADATA_LIBRARIES,
        "cuBLASLt metadata",
    )
    if query.shape[-1] != 32 or value.shape[-1] != 32:
        return None
    keys = int(value.shape[-2])
    queries = int(query.shape[-2])
    head_dim = int(value.shape[-1])
    batches = int(value.numel() // (keys * head_dim))
    cache_key = _metadata_cache_key(
        metadata_library_path=resolved,
        device=value.device,
        dtype=value.dtype,
        batches=batches,
        keys=keys,
        queries=queries,
        head_dim=head_dim,
    )
    if cache_key in _METADATA_SCHEDULE_CACHE:
        return _METADATA_SCHEDULE_CACHE[cache_key]
    metadata = tuple(
        int(item)
        for item in torch.ops.lifernel_splitk_probe.query_spec(
            value.reshape(-1, keys, 32),
            queries,
        )
    )
    schedule = _schedule_from_metadata(metadata)
    _METADATA_SCHEDULE_CACHE[cache_key] = schedule
    return schedule


def select_exact_attention_schedule_for_contiguous_geometry(
    anchor,
    *,
    metadata_library_path: str | os.PathLike[str],
    batches: int,
    keys: int,
    queries: int,
    head_dim: int,
) -> ExactAttentionSchedule | None:
    """Select a schedule without allocating the future dense V tensor."""

    if head_dim != 32:
        return None
    import torch

    resolved = _load_one_library(
        metadata_library_path,
        _LOADED_METADATA_LIBRARIES,
        "cuBLASLt metadata",
    )
    cache_key = _metadata_cache_key(
        metadata_library_path=resolved,
        device=anchor.device,
        dtype=anchor.dtype,
        batches=batches,
        keys=keys,
        queries=queries,
        head_dim=head_dim,
    )
    if cache_key in _METADATA_SCHEDULE_CACHE:
        return _METADATA_SCHEDULE_CACHE[cache_key]
    metadata = tuple(
        int(item)
        for item in torch.ops.lifernel_splitk_probe.query_contiguous_spec(
            anchor,
            batches,
            keys,
            queries,
        )
    )
    schedule = _schedule_from_metadata(metadata)
    _METADATA_SCHEDULE_CACHE[cache_key] = schedule
    return schedule


def exact_attention_core_bf16(
    query,
    key_transposed,
    mask_bias,
    pair_bias,
    value,
    *,
    library_path: str | os.PathLike[str],
    schedule: ExactAttentionSchedule,
):
    """Run the fixed-order D32 forward core in its validated research domain."""

    import torch

    if schedule.strategy not in {2, 3}:
        raise ValueError("exact Attention strategy must be 2 or 3")
    if schedule.residue_tile not in {32, 128}:
        raise ValueError("exact Attention residue_tile must be 32 or 128")
    load_exact_attention_library(library_path)
    return torch.ops.lifernel_single_cache.qk_softmax_pv_bf16_experimental(
        query.contiguous(),
        key_transposed.transpose(-1, -2).contiguous().transpose(-1, -2),
        mask_bias,
        pair_bias,
        value.contiguous(),
        schedule.strategy,
        schedule.residue_tile,
    )
