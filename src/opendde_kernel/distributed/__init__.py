"""Explicit 1xP contracts; importing starts no collectives."""

from opendde_kernel.parallel import ExecutionContext, OperatorParallelMode, PairShardSpec
from opendde_kernel.distributed.bioir_ring import (
    RingAttentionResult,
    bioir_distributed_triangle_attention_ending_update,
    bioir_distributed_triangle_attention_starting_update_exact,
    bioir_ring_triangle_attention,
    bioir_ring_triangle_attention_update,
)
from opendde_kernel.distributed.online_softmax import (
    merge_attention_blocks,
    merge_attention_output_lse,
)

__all__ = (
    "ExecutionContext",
    "OperatorParallelMode",
    "PairShardSpec",
    "RingAttentionResult",
    "bioir_distributed_triangle_attention_ending_update",
    "bioir_distributed_triangle_attention_starting_update_exact",
    "bioir_ring_triangle_attention",
    "bioir_ring_triangle_attention_update",
    "merge_attention_blocks",
    "merge_attention_output_lse",
)
