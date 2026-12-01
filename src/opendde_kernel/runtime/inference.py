"""Reference DP inference execution and single-writer result manifests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from opendde_kernel.parallel import ParallelMode
from opendde_kernel.runtime.scheduling import (
    InferenceWorkItem,
    partition_inference_work,
)


@dataclass(frozen=True)
class InferenceResult:
    """Small result identity; bulk model outputs stay outside collectives."""

    ordinal: int
    task_id: str
    input_sha256: str
    output_sha256: str
    output_location: str

    def __post_init__(self) -> None:
        if self.ordinal < 0:
            raise ValueError("result ordinal must be non-negative")
        if not self.task_id or not self.output_location:
            raise ValueError("result task ID and output location must not be empty")
        for name in ("input_sha256", "output_sha256"):
            digest = getattr(self, name)
            if len(digest) != 64:
                raise ValueError(f"{name} must be a 64-character SHA-256 digest")
            try:
                int(digest, 16)
            except ValueError as exc:
                raise ValueError(f"{name} must be hexadecimal") from exc


def execute_rank_inference_work(
    items: Sequence[InferenceWorkItem],
    *,
    dp_rank: int,
    dp_size: int,
    execute: Callable[[InferenceWorkItem], InferenceResult],
) -> tuple[InferenceResult, ...]:
    """Execute exactly the work owned by one DP rank and validate identity."""

    results = []
    for item in partition_inference_work(items, dp_rank, dp_size):
        result = execute(item)
        if not isinstance(result, InferenceResult):
            raise TypeError("execute must return an InferenceResult")
        if (
            result.ordinal != item.ordinal
            or result.task_id != item.task_id
            or result.input_sha256 != item.input_sha256
        ):
            raise ValueError("executor changed the work-item identity")
        results.append(result)
    return tuple(results)


def gather_inference_result_manifest(
    local_results: Sequence[InferenceResult],
    *,
    session,
    owner_rank: int = 0,
) -> tuple[InferenceResult, ...] | None:
    """Gather only result metadata and return globally ordered entries to owner."""

    if owner_rank < 0 or owner_rank >= session.plan.worker_count:
        raise ValueError("owner_rank must be in [0, worker_count)")
    if session.plan.mode is ParallelMode.CP:
        raise ValueError("CP ranks collaborate on one item; DP manifest gather is invalid")
    if session.plan.mode is ParallelMode.SINGLE:
        per_rank = [tuple(local_results)]
    else:
        import torch.distributed as dist

        per_rank = [None] * session.plan.worker_count
        dist.all_gather_object(
            per_rank,
            tuple(local_results),
            group=session.process_group,
        )
    if session.rank != owner_rank:
        return None
    flattened = [result for results in per_rank for result in results]
    ordinals = [result.ordinal for result in flattened]
    task_ids = [result.task_id for result in flattened]
    if len(set(ordinals)) != len(ordinals):
        raise ValueError("duplicate result ordinal")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("duplicate result task ID")
    if sorted(ordinals) != list(range(len(flattened))):
        raise ValueError("result ordinals must cover every slot from zero")
    return tuple(sorted(flattened, key=lambda result: result.ordinal))
