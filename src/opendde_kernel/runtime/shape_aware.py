"""Pre-created process groups and scoped state for shape-aware CP execution.

The runtime never creates or destroys a process group inside a model forward.
Every rank creates the finite set of groups in the same deterministic order at
startup, then a wave activates one already-created group for its sample.  This
keeps collective ordering explicit and avoids putting group-management latency
on the training critical path.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from opendde_kernel.runtime.workload import (
    ShapeAwareAssignment,
    ShapeAwareWave,
)


@dataclass(frozen=True)
class ActiveShapeAwareCP:
    """The one CP assignment currently executed by this global rank."""

    assignment: ShapeAwareAssignment
    global_rank: int
    cp_rank: int
    process_group: Any

    @property
    def cp_size(self) -> int:
        return self.assignment.cp_size

    @property
    def ranks(self) -> tuple[int, ...]:
        return self.assignment.ranks

    @property
    def loss_scale_before_world_mean(self) -> float:
        return self.assignment.loss_scale_before_world_mean


_ACTIVE_SHAPE_AWARE_CP: ContextVar[ActiveShapeAwareCP | None] = ContextVar(
    "lifernel_active_shape_aware_cp",
    default=None,
)


def active_shape_aware_cp() -> ActiveShapeAwareCP | None:
    """Return the scoped dynamic CP assignment, if one is active."""

    return _ACTIVE_SHAPE_AWARE_CP.get()


@dataclass(frozen=True)
class ShapeAwareGroupRegistry:
    """Finite process-group registry shared by every rank in one job."""

    world_size: int
    groups: dict[tuple[int, ...], Any]

    @classmethod
    def create(
        cls,
        waves: tuple[ShapeAwareWave, ...],
    ) -> ShapeAwareGroupRegistry:
        """Collectively create every group needed by ``waves`` exactly once."""

        import torch.distributed as dist

        if not waves:
            raise ValueError("at least one shape-aware wave is required")
        world_size = waves[0].world_size
        if any(wave.world_size != world_size for wave in waves):
            raise ValueError("all shape-aware waves must use one world size")
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized")
        if dist.get_world_size() != world_size:
            raise RuntimeError(
                "shape-aware plan world size differs from the initialized world"
            )

        rank_sets = {
            assignment.ranks
            for wave in waves
            for assignment in wave.assignments
        }
        groups: dict[tuple[int, ...], Any] = {}
        # Every global rank calls new_group in this same stable order.  Sorting
        # by size then ranks also makes startup traces reproducible.
        for ranks in sorted(rank_sets, key=lambda item: (len(item), item)):
            groups[ranks] = dist.new_group(ranks=list(ranks))
        return cls(world_size=world_size, groups=groups)

    def context_for_rank(
        self,
        wave: ShapeAwareWave,
        global_rank: int,
    ) -> ActiveShapeAwareCP | None:
        """Resolve one rank without performing a collective or allocating."""

        if wave.world_size != self.world_size:
            raise ValueError("wave and process-group registry world sizes differ")
        assignment = wave.assignment_for_rank(global_rank)
        if assignment is None:
            return None
        try:
            process_group = self.groups[assignment.ranks]
        except KeyError as error:
            raise RuntimeError(
                f"CP group {assignment.ranks} was not created at startup"
            ) from error
        return ActiveShapeAwareCP(
            assignment=assignment,
            global_rank=global_rank,
            cp_rank=assignment.ranks.index(global_rank),
            process_group=process_group,
        )


@contextmanager
def activate_shape_aware_wave(
    wave: ShapeAwareWave,
    registry: ShapeAwareGroupRegistry,
    *,
    global_rank: int | None = None,
) -> Iterator[ActiveShapeAwareCP | None]:
    """Activate one preplanned wave for model adapters on this rank.

    An idle rank receives ``None`` and must skip model forward/backward while
    still participating in the final world gradient reduction performed by
    the future training executor.
    """

    if global_rank is None:
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized")
        global_rank = dist.get_rank()
    context = registry.context_for_rank(wave, global_rank)
    token = _ACTIVE_SHAPE_AWARE_CP.set(context)
    try:
        yield context
    finally:
        _ACTIVE_SHAPE_AWARE_CP.reset(token)
