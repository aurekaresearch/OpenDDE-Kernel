"""Dependency-free resource policy for exact Attention replay."""

from __future__ import annotations


def attention_backward_replay_chunks(
    *,
    local_outer: int,
    heads: int,
    queries: int,
    keys: int,
    full_replay_limit: int,
) -> tuple[int, int]:
    """Return ``(head_chunk, outer_chunk)`` from a working-set estimate.

    Zero means unchunked.  The fallback geometry is the one that passed the
    Stage2 P2/crop544 and P4/crop768 capacity gates.
    """

    full_replay_bytes = 16 * local_outer * heads * queries * keys
    if full_replay_bytes <= full_replay_limit:
        return 0, 0
    return 1, 64
