"""Deterministic DP work ownership and output-order contracts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable, Sequence


@dataclass(frozen=True)
class InferenceWorkItem:
    """Identity of one independent inference sample."""

    ordinal: int
    task_id: str
    input_sha256: str
    seed: int

    def __post_init__(self) -> None:
        if self.ordinal < 0:
            raise ValueError("ordinal must be non-negative")
        if not self.task_id:
            raise ValueError("task_id must not be empty")
        if len(self.input_sha256) != 64:
            raise ValueError("input_sha256 must be a 64-character SHA-256 digest")
        try:
            int(self.input_sha256, 16)
        except ValueError as exc:
            raise ValueError("input_sha256 must be hexadecimal") from exc

    @classmethod
    def from_bytes(
        cls, ordinal: int, task_id: str, payload: bytes, seed: int
    ) -> "InferenceWorkItem":
        return cls(ordinal, task_id, hashlib.sha256(payload).hexdigest(), seed)


def validate_work_items(items: Sequence[InferenceWorkItem]) -> None:
    ordinals = [item.ordinal for item in items]
    task_ids = [item.task_id for item in items]
    if len(set(ordinals)) != len(ordinals):
        raise ValueError("work-item ordinals must be unique")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("work-item task IDs must be unique")


def partition_inference_work(
    items: Sequence[InferenceWorkItem], dp_rank: int, dp_size: int
) -> tuple[InferenceWorkItem, ...]:
    """Round-robin independent work while preserving its global order key."""

    if dp_size < 1 or dp_rank < 0 or dp_rank >= dp_size:
        raise ValueError("dp_rank must be in [0, dp_size) and dp_size positive")
    validate_work_items(items)
    ordered = sorted(items, key=lambda item: item.ordinal)
    return tuple(item for index, item in enumerate(ordered) if index % dp_size == dp_rank)


def ordered_result_ids(per_rank_ids: Iterable[Iterable[tuple[int, str]]]) -> tuple[str, ...]:
    """Merge rank-local result identities into the original task order.

    Actual output writing remains the caller's responsibility; this helper
    makes a single-writer order explicit and detects missing/duplicate slots.
    """

    flattened = [entry for rank_entries in per_rank_ids for entry in rank_entries]
    ordinals = [ordinal for ordinal, _ in flattened]
    if len(set(ordinals)) != len(ordinals):
        raise ValueError("duplicate output ordinal")
    if sorted(ordinals) != list(range(len(flattened))):
        raise ValueError("output ordinals must cover every slot from zero")
    return tuple(task_id for _, task_id in sorted(flattened))
