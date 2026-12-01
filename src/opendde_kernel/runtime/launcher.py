"""Read an existing launcher contract without starting processes or NCCL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class ExternalLaunch:
    rank: int
    local_rank: int
    world_size: int

    def __post_init__(self) -> None:
        if self.world_size < 1:
            raise ValueError("world_size must be positive")
        if self.rank < 0 or self.rank >= self.world_size:
            raise ValueError("rank must be in [0, world_size)")
        if self.local_rank < 0:
            raise ValueError("local_rank must be non-negative")


def read_external_launch(environment: Mapping[str, str]) -> ExternalLaunch | None:
    """Return a complete torchrun-style launch description, or ``None``.

    A partially populated environment is rejected because guessing missing
    rank metadata can make different workers enter different collectives.
    """

    keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    present = [key in environment for key in keys]
    if not any(present):
        return None
    if not all(present):
        missing = ", ".join(key for key in keys if key not in environment)
        raise ValueError(f"incomplete external launcher environment; missing {missing}")
    try:
        return ExternalLaunch(
            rank=int(environment["RANK"]),
            local_rank=int(environment["LOCAL_RANK"]),
            world_size=int(environment["WORLD_SIZE"]),
        )
    except ValueError as exc:
        raise ValueError("launcher rank variables must be integers") from exc

