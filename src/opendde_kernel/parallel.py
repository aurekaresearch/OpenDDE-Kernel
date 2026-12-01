"""Model-independent single, DP, CP and DP-by-CP contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ParallelMode(str, Enum):
    AUTO = "auto"
    SINGLE = "single"
    DP = "dp"
    CP = "cp"


class OperatorParallelMode(str, Enum):
    LOCAL = "local"
    RING = "ring"


@dataclass(frozen=True)
class ParallelConfig:
    """User-level resource request.

    ``dp_size * cp_size`` is the total worker count.  CP ranks are contiguous
    so a CP group can stay within one node, while equal CP coordinates across
    replicas form the DP groups used for parameter-gradient synchronization.
    TP/SP/PP remain reserved.
    """

    mode: ParallelMode = ParallelMode.AUTO
    devices: tuple[int, ...] | None = None
    cp_size: int | None = None
    dp_size: int | None = None
    tp_size: int | None = None
    sp_size: int | None = None
    pp_size: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", ParallelMode(self.mode))
        if self.devices is not None:
            devices = tuple(self.devices)
            if not devices:
                raise ValueError("devices must not be empty")
            if any(not isinstance(device, int) or device < 0 for device in devices):
                raise ValueError("devices must contain non-negative integer indices")
            if len(set(devices)) != len(devices):
                raise ValueError("devices must not contain duplicates")
            object.__setattr__(self, "devices", devices)
        for name in ("cp_size", "dp_size", "tp_size", "sp_size", "pp_size"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")


@dataclass(frozen=True)
class ResourcePlan:
    """Validated model-level worker topology."""

    mode: ParallelMode
    worker_count: int
    devices: tuple[int, ...] | None
    dp_size: int
    cp_size: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", ParallelMode(self.mode))
        if self.worker_count < 1:
            raise ValueError("worker_count must be positive")
        if self.dp_size < 1 or self.cp_size < 1:
            raise ValueError("dp_size and cp_size must be positive")
        if self.dp_size * self.cp_size != self.worker_count:
            raise ValueError("dp_size * cp_size must equal worker_count")
        if self.devices is not None and len(self.devices) != self.worker_count:
            raise ValueError("devices must contain one entry per worker")
        if self.mode is ParallelMode.SINGLE and self.worker_count != 1:
            raise ValueError("single mode requires one worker")
        if self.mode is ParallelMode.DP and self.cp_size != 1:
            raise ValueError("DP mode cannot carry a CP dimension")
        if self.mode is ParallelMode.CP and self.cp_size == 1:
            raise ValueError("CP mode requires cp_size > 1")

    @property
    def operator_mode(self) -> OperatorParallelMode:
        return (
            OperatorParallelMode.RING
            if self.cp_size > 1
            else OperatorParallelMode.LOCAL
        )

    @property
    def is_data_parallel(self) -> bool:
        return self.dp_size > 1

    @property
    def is_context_parallel(self) -> bool:
        return self.cp_size > 1

    def coordinates(self, global_rank: int) -> tuple[int, int]:
        """Return ``(dp_rank, cp_rank)`` for a row-major global rank."""

        if global_rank < 0 or global_rank >= self.worker_count:
            raise ValueError("global_rank must be in [0, worker_count)")
        return divmod(global_rank, self.cp_size)

    def global_rank(self, dp_rank: int, cp_rank: int) -> int:
        if dp_rank < 0 or dp_rank >= self.dp_size:
            raise ValueError("dp_rank must be in [0, dp_size)")
        if cp_rank < 0 or cp_rank >= self.cp_size:
            raise ValueError("cp_rank must be in [0, cp_size)")
        return dp_rank * self.cp_size + cp_rank

    def cp_group_ranks(self, dp_rank: int) -> tuple[int, ...]:
        return tuple(self.global_rank(dp_rank, rank) for rank in range(self.cp_size))

    def dp_group_ranks(self, cp_rank: int) -> tuple[int, ...]:
        return tuple(self.global_rank(rank, cp_rank) for rank in range(self.dp_size))


@dataclass(frozen=True)
class PairShardSpec:
    """Balanced contiguous ownership of one pair-axis for arbitrary N and P."""

    global_size: int
    rank: int
    world_size: int
    start: int
    stop: int
    padded_size: int
    partition: str = "balanced"

    @property
    def local_size(self) -> int:
        return self.stop - self.start

    @property
    def padded_local_size(self) -> int:
        return self.padded_size // self.world_size

    @classmethod
    def for_rank(cls, global_size: int, rank: int, world_size: int) -> PairShardSpec:
        if global_size < 0:
            raise ValueError("global_size must be non-negative")
        if world_size < 1:
            raise ValueError("world_size must be positive")
        if rank < 0 or rank >= world_size:
            raise ValueError("rank must be in [0, world_size)")
        quotient, remainder = divmod(global_size, world_size)
        local_size = quotient + (1 if rank < remainder else 0)
        start = rank * quotient + min(rank, remainder)
        stop = start + local_size
        chunk = quotient + (1 if remainder else 0)
        return cls(
            global_size=global_size,
            rank=rank,
            world_size=world_size,
            start=start,
            stop=stop,
            padded_size=chunk * world_size,
        )

    @classmethod
    def padded_for_rank(
        cls, global_size: int, rank: int, world_size: int
    ) -> PairShardSpec:
        """Describe equal-width ceil-padded ownership used by OpenDDE training."""

        if global_size < 0:
            raise ValueError("global_size must be non-negative")
        if world_size < 1:
            raise ValueError("world_size must be positive")
        if rank < 0 or rank >= world_size:
            raise ValueError("rank must be in [0, world_size)")
        tile = (global_size + world_size - 1) // world_size
        start = min(rank * tile, global_size)
        stop = min(start + tile, global_size)
        return cls(
            global_size=global_size,
            rank=rank,
            world_size=world_size,
            start=start,
            stop=stop,
            padded_size=tile * world_size,
            partition="padded",
        )

    def for_peer(self, rank: int) -> PairShardSpec:
        """Return peer ownership under this spec's partition contract."""

        factory = (
            type(self).padded_for_rank
            if self.partition == "padded"
            else type(self).for_rank
        )
        return factory(self.global_size, rank, self.world_size)


@dataclass(frozen=True)
class ExecutionContext:
    """Operator-level local or Ring context.

    ``process_group`` is intentionally opaque so importing OpenDDE-Kernel does not
    import or initialize torch.distributed.
    """

    parallel_mode: OperatorParallelMode = OperatorParallelMode.LOCAL
    process_group: Any | None = None
    shard_spec: PairShardSpec | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "parallel_mode", OperatorParallelMode(self.parallel_mode)
        )
        if self.parallel_mode is OperatorParallelMode.LOCAL:
            if self.process_group is not None or self.shard_spec is not None:
                raise ValueError("local context cannot carry a group or shard spec")
        elif self.process_group is None or self.shard_spec is None:
            raise ValueError("ring context requires a process group and shard spec")

    @classmethod
    def local(cls) -> ExecutionContext:
        return cls()

    @classmethod
    def ring(
        cls,
        process_group: Any,
        shard_spec: PairShardSpec,
    ) -> ExecutionContext:
        return cls(OperatorParallelMode.RING, process_group, shard_spec)
