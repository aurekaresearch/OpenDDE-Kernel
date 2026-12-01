"""Explicit torch.distributed session ownership.

This module is never imported by the root package. Callers opt in after a
resource plan has been validated.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Mapping

from opendde_kernel.parallel import (
    ExecutionContext,
    PairShardSpec,
    ParallelMode,
    ResourcePlan,
)
from opendde_kernel.runtime.launcher import ExternalLaunch, read_external_launch


@dataclass
class DistributedSession:
    """A validated local, DP, CP, or DP-by-CP session.

    ``process_group`` remains the operator-facing compatibility alias: it is
    the CP group when CP is active and the DP/world group otherwise.
    """

    plan: ResourcePlan
    launch: ExternalLaunch | None
    process_group: Any | None
    owns_process_group: bool
    world_group: Any | None = None
    cp_group: Any | None = None
    dp_group: Any | None = None
    _owned_subgroups: tuple[Any, ...] = ()
    _closed: bool = False

    @classmethod
    def acquire(
        cls,
        plan: ResourcePlan,
        *,
        environment: Mapping[str, str] | None = None,
        backend: str | None = None,
    ) -> "DistributedSession":
        environment = os.environ if environment is None else environment
        launch = read_external_launch(environment)
        if plan.mode is ParallelMode.SINGLE:
            if plan.worker_count != 1:
                raise ValueError("single plan must contain exactly one worker")
            return cls(plan, launch, None, False)

        import torch
        import torch.distributed as dist

        if launch is None and not dist.is_initialized():
            raise RuntimeError(
                "multi-worker execution needs a complete external launcher or "
                "an existing process group"
            )
        if launch is not None and launch.world_size != plan.worker_count:
            raise ValueError("external launcher world size conflicts with resource plan")
        local_rank = launch.local_rank if launch is not None else dist.get_rank()
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        owns = False
        if not dist.is_initialized():
            selected_backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
            dist.init_process_group(backend=selected_backend)
            owns = True
        if dist.get_world_size() != plan.worker_count:
            if owns:
                dist.destroy_process_group()
            raise ValueError("initialized process-group size conflicts with resource plan")
        world_group = dist.group.WORLD
        global_rank = dist.get_rank()
        dp_rank, cp_rank = plan.coordinates(global_rank)
        cp_group = world_group if plan.cp_size == plan.worker_count else None
        dp_group = world_group if plan.dp_size == plan.worker_count else None
        owned_subgroups = []

        # Every rank creates groups in exactly the same global order.  CP
        # groups are contiguous (node-local under the documented launcher
        # layout); DP groups connect equal CP coordinates across replicas.
        if plan.cp_size > 1 and cp_group is None:
            for candidate_dp_rank in range(plan.dp_size):
                ranks = plan.cp_group_ranks(candidate_dp_rank)
                group = dist.new_group(ranks=list(ranks))
                if candidate_dp_rank == dp_rank:
                    cp_group = group
                    owned_subgroups.append(group)
        if plan.dp_size > 1 and dp_group is None:
            for candidate_cp_rank in range(plan.cp_size):
                ranks = plan.dp_group_ranks(candidate_cp_rank)
                group = dist.new_group(ranks=list(ranks))
                if candidate_cp_rank == cp_rank:
                    dp_group = group
                    owned_subgroups.append(group)

        process_group = cp_group if plan.cp_size > 1 else dp_group
        return cls(
            plan,
            launch,
            process_group,
            owns,
            world_group=world_group,
            cp_group=cp_group,
            dp_group=dp_group,
            _owned_subgroups=tuple(owned_subgroups),
        )

    @property
    def rank(self) -> int:
        """Return global rank for backward compatibility."""

        if self.plan.mode is ParallelMode.SINGLE:
            return 0
        import torch.distributed as dist

        return dist.get_rank(group=self.world_group)

    @property
    def global_rank(self) -> int:
        if self.plan.mode is ParallelMode.SINGLE:
            return 0
        import torch.distributed as dist

        return dist.get_rank(group=self.world_group)

    @property
    def dp_rank(self) -> int:
        return self.plan.coordinates(self.global_rank)[0]

    @property
    def cp_rank(self) -> int:
        return self.plan.coordinates(self.global_rank)[1]

    def execution_context(self, global_size: int) -> ExecutionContext:
        if self._closed:
            raise RuntimeError("distributed session is closed")
        if not self.plan.is_context_parallel:
            return ExecutionContext.local()
        shard = PairShardSpec.for_rank(
            global_size,
            rank=self.cp_rank,
            world_size=self.plan.cp_size,
        )
        return ExecutionContext.ring(self.cp_group, shard)

    def close(self) -> None:
        if self._closed:
            return
        import torch.distributed as dist

        if dist.is_initialized():
            if self.owns_process_group:
                dist.destroy_process_group()
            else:
                for group in reversed(self._owned_subgroups):
                    dist.destroy_process_group(group)
        self._closed = True

    def __enter__(self) -> "DistributedSession":
        if self._closed:
            raise RuntimeError("cannot re-enter a closed distributed session")
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()
