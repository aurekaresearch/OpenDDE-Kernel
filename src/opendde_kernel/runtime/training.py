"""Pure training-DP batch and mean-loss contracts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BatchShardSpec:
    """Balanced contiguous sample ownership for one DP rank."""

    global_batch_size: int
    dp_rank: int
    dp_size: int
    start: int
    stop: int

    @property
    def local_batch_size(self) -> int:
        return self.stop - self.start

    @property
    def ddp_mean_loss_scale(self) -> float:
        """Scale local mean loss before a default DDP mean reduction.

        This makes uneven local batches represent the same global mean as a
        single worker. Empty local batches are rejected by ``for_rank``.
        """

        return self.local_batch_size * self.dp_size / self.global_batch_size

    @classmethod
    def for_rank(
        cls,
        global_batch_size: int,
        dp_rank: int,
        dp_size: int,
    ) -> "BatchShardSpec":
        if dp_size < 1:
            raise ValueError("dp_size must be positive")
        if dp_rank < 0 or dp_rank >= dp_size:
            raise ValueError("dp_rank must be in [0, dp_size)")
        if global_batch_size < dp_size:
            raise ValueError("global batch must provide at least one sample per DP rank")
        quotient, remainder = divmod(global_batch_size, dp_size)
        local_size = quotient + (1 if dp_rank < remainder else 0)
        start = dp_rank * quotient + min(dp_rank, remainder)
        return cls(
            global_batch_size=global_batch_size,
            dp_rank=dp_rank,
            dp_size=dp_size,
            start=start,
            stop=start + local_size,
        )

