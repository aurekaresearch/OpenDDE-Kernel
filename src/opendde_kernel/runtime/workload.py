"""Evidence-backed topology planning for supported model workloads.

The fixed launch plan remains the production default. Shape-aware waves are a
pure scheduling contract used by the dynamic executor: they never mutate a
live process group and therefore cannot silently change an existing job.
"""

from __future__ import annotations

from dataclasses import dataclass

_TRAINING_CP_BY_MAX_CROP = ((384, 1), (544, 2), (768, 4))
_INFERENCE_CP_BY_MAX_TOKENS = ((1200, 1), (1800, 2), (2000, 4), (2200, 8))


@dataclass(frozen=True)
class WorkloadPlan:
    """One immutable launch topology selected before workers start computing."""

    task: str
    problem_size: int
    world_size: int
    dp_size: int
    cp_size: int
    target_global_batch_size: int
    gradient_accumulation_steps: int
    effective_global_batch_size: int
    evidence_bucket: str

    def as_dict(self) -> dict[str, int | str]:
        return {
            "task": self.task,
            "problem_size": self.problem_size,
            "world_size": self.world_size,
            "dp_size": self.dp_size,
            "cp_size": self.cp_size,
            "target_global_batch_size": self.target_global_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "effective_global_batch_size": self.effective_global_batch_size,
            "evidence_bucket": self.evidence_bucket,
        }


@dataclass(frozen=True)
class WorkloadShape:
    """The observed, post-crop shape of one training or inference sample."""

    sample_id: str
    n_token: int
    n_atom: int | None = None
    n_msa: int | None = None

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("sample_id must not be empty")
        for name in ("n_token", "n_atom", "n_msa"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer when set")


@dataclass(frozen=True)
class ShapeAwareAssignment:
    """One sample and the contiguous ranks that collaborate on it."""

    shape: WorkloadShape
    cp_size: int
    ranks: tuple[int, ...]
    loss_scale_before_world_mean: float
    evidence_bucket: str


@dataclass(frozen=True)
class ShapeAwareWave:
    """A disjoint rank partition for one heterogeneous-shape micro-step.

    Every sample in the complete optimizer step receives equal weight after a
    world-size mean: each of its ``cp_size`` replicas scales its local loss by
    ``world_size / (global_sample_count * cp_size)``. Idle ranks must
    contribute zero gradients but still join the final world reduction. The
    executor accumulates all waves before applying one optimizer update.
    """

    world_size: int
    global_sample_count: int
    assignments: tuple[ShapeAwareAssignment, ...]
    idle_ranks: tuple[int, ...]

    @property
    def active_samples(self) -> int:
        return len(self.assignments)

    def assignment_for_rank(self, rank: int) -> ShapeAwareAssignment | None:
        if not isinstance(rank, int) or rank < 0 or rank >= self.world_size:
            raise ValueError("rank must be inside the wave world")
        for assignment in self.assignments:
            if rank in assignment.ranks:
                return assignment
        return None


def recommended_cp_size(task: str, problem_size: int) -> tuple[int, str]:
    """Return a validated CP size and the evidence bucket that selected it.

    The planner is deliberately fail-closed above the measured product
    envelope.  It never guesses that more ranks will make an unvalidated shape
    safe, and it never changes topology from a post-crop runtime observation.
    """

    normalized_task = task.strip().lower()
    if normalized_task not in {"training", "inference"}:
        raise ValueError("task must be 'training' or 'inference'")
    if not isinstance(problem_size, int) or problem_size < 1:
        raise ValueError("problem_size must be a positive integer")
    buckets = (
        _TRAINING_CP_BY_MAX_CROP
        if normalized_task == "training"
        else _INFERENCE_CP_BY_MAX_TOKENS
    )
    unit = "crop" if normalized_task == "training" else "N"
    for maximum, cp_size in buckets:
        if problem_size <= maximum:
            return cp_size, f"{unit}<={maximum}/P{cp_size}"
    maximum, cp_size = buckets[-1]
    raise ValueError(
        f"{normalized_task} problem_size={problem_size} exceeds the validated "
        f"{unit}<={maximum}/P{cp_size} envelope"
    )


def plan_workload(
    *,
    task: str,
    problem_size: int,
    world_size: int,
    target_global_batch_size: int | None = None,
) -> WorkloadPlan:
    """Plan fixed DPxCP and gradient accumulation for one launch.

    One DP replica owns one sample per micro-step.  Consequently a requested
    global batch must be divisible by the inferred DP size; rejecting a
    remainder prevents a silent learning-rate/sample-count change.
    """

    if not isinstance(world_size, int) or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    cp_size, evidence_bucket = recommended_cp_size(task, problem_size)
    if world_size % cp_size:
        raise ValueError(
            f"world_size={world_size} is not divisible by recommended "
            f"cp_size={cp_size} for {evidence_bucket}"
        )
    dp_size = world_size // cp_size
    target = dp_size if target_global_batch_size is None else target_global_batch_size
    if not isinstance(target, int) or target < 1:
        raise ValueError("target_global_batch_size must be a positive integer")
    if target % dp_size:
        raise ValueError(
            "target_global_batch_size must be divisible by the inferred "
            f"dp_size={dp_size}; got {target}"
        )
    accumulation = target // dp_size
    return WorkloadPlan(
        task=task.strip().lower(),
        problem_size=problem_size,
        world_size=world_size,
        dp_size=dp_size,
        cp_size=cp_size,
        target_global_batch_size=target,
        gradient_accumulation_steps=accumulation,
        effective_global_batch_size=dp_size * accumulation,
        evidence_bucket=evidence_bucket,
    )


def plan_shape_aware_waves(
    *,
    task: str,
    shapes: list[WorkloadShape] | tuple[WorkloadShape, ...],
    world_size: int,
) -> tuple[ShapeAwareWave, ...]:
    """Pack post-crop samples into deterministic P1/P2/P4 execution waves.

    The smallest validated CP size is chosen for every actual ``n_token`` so a
    crop-768 job does not force a 200-token sample onto four GPUs. Input order
    is preserved; this avoids quietly changing sampler/RNG semantics merely to
    improve bin packing. The returned loss scale is part of the correctness
    contract for the future dynamic executor and prevents large-CP samples
    from receiving proportionally larger optimizer weight.

    ``n_atom`` and ``n_msa`` are recorded for audit but do not yet widen the
    validated token-based envelope. A model adapter must fail closed if it
    needs an additional atom/MSA capacity rule.
    """

    if not isinstance(world_size, int) or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if not shapes:
        return ()

    pending: list[tuple[WorkloadShape, int, str]] = []
    for shape in shapes:
        if not isinstance(shape, WorkloadShape):
            raise TypeError("shapes must contain WorkloadShape values")
        cp_size, evidence = recommended_cp_size(task, shape.n_token)
        if cp_size > world_size or world_size % cp_size:
            raise ValueError(
                f"world_size={world_size} cannot host sample {shape.sample_id!r} "
                f"with recommended cp_size={cp_size} ({evidence})"
            )
        pending.append((shape, cp_size, evidence))

    waves: list[ShapeAwareWave] = []
    cursor = 0
    while cursor < len(pending):
        provisional: list[tuple[WorkloadShape, int, str, tuple[int, ...]]] = []
        next_rank = 0
        idle_ranks: list[int] = []
        while cursor < len(pending):
            shape, cp_size, evidence = pending[cursor]
            # Keep every CP group naturally aligned.  Besides making the group
            # set finite and reusable, this prevents a P4 sample from
            # accidentally straddling two four-GPU node-local islands merely
            # because a preceding P1 sample consumed rank 0.
            aligned_rank = ((next_rank + cp_size - 1) // cp_size) * cp_size
            if aligned_rank + cp_size > world_size:
                break
            idle_ranks.extend(range(next_rank, aligned_rank))
            ranks = tuple(range(aligned_rank, aligned_rank + cp_size))
            provisional.append((shape, cp_size, evidence, ranks))
            next_rank = aligned_rank + cp_size
            cursor += 1
        if not provisional:
            raise RuntimeError("shape-aware planner could not place a sample")
        global_sample_count = len(pending)
        assignments = tuple(
            ShapeAwareAssignment(
                shape=shape,
                cp_size=cp_size,
                ranks=ranks,
                loss_scale_before_world_mean=(
                    world_size / (global_sample_count * cp_size)
                ),
                evidence_bucket=evidence,
            )
            for shape, cp_size, evidence, ranks in provisional
        )
        waves.append(
            ShapeAwareWave(
                world_size=world_size,
                global_sample_count=global_sample_count,
                assignments=assignments,
                idle_ranks=(*idle_ranks, *range(next_rank, world_size)),
            )
        )
    return tuple(waves)
