"""One-dimensional pair-row sharding for Fold-CP training."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch
import torch.distributed as dist

from opendde_kernel._vendor.opendde_foldcp.collectives import (
    all_gather_replicated,
    all_to_all_equal,
    shard_tensor,
)


class PairTensorPlacement(str, Enum):
    """Supported logical placements for a ``[..., N, N, C]`` tensor."""

    REPLICATED = "replicated"
    ROW_SHARDED = "row_sharded"
    COLUMN_SHARDED = "column_sharded"


@dataclass(frozen=True)
class PairRowShardSpec:
    """Metadata for a ``[N, N, C]`` pair tensor sharded over its row axis."""

    original_size: int
    padded_size: int
    local_size: int
    row_start: int
    row_end: int

    @property
    def valid_rows(self) -> int:
        return max(0, min(self.row_end, self.original_size) - self.row_start)


def validate_pair_tensor_placement(
    tensor: torch.Tensor,
    spec: PairRowShardSpec,
    placement: PairTensorPlacement,
) -> None:
    """Reject a pair tensor whose physical shape contradicts its placement."""

    if tensor.ndim < 3:
        raise ValueError("pair tensor must have at least three dimensions")
    expected = {
        PairTensorPlacement.REPLICATED: (spec.original_size, spec.original_size),
        PairTensorPlacement.ROW_SHARDED: (spec.local_size, spec.original_size),
        PairTensorPlacement.COLUMN_SHARDED: (spec.original_size, spec.local_size),
    }[placement]
    actual = (tensor.shape[-3], tensor.shape[-2])
    if actual != expected:
        raise ValueError(
            f"{placement.value} pair tensor expects row/column shape "
            f"{expected}, got {actual}"
        )


def make_pair_row_shard_spec(
    original_size: int,
    *,
    group: dist.ProcessGroup | None = None,
) -> PairRowShardSpec:
    """Build rank-local row ownership metadata for any N and P."""

    world_size = (
        dist.get_world_size(group)
        if dist.is_available() and dist.is_initialized()
        else 1
    )
    rank = dist.get_rank(group) if dist.is_available() and dist.is_initialized() else 0
    local_size = (int(original_size) + world_size - 1) // world_size
    row_start = rank * local_size
    return PairRowShardSpec(
        original_size=int(original_size),
        padded_size=local_size * world_size,
        local_size=local_size,
        row_start=row_start,
        row_end=row_start + local_size,
    )


def shard_pair_rows(
    tensor: torch.Tensor,
    *,
    row_dim: int,
    group: dist.ProcessGroup | None = None,
    pad_value: float = 0.0,
) -> tuple[torch.Tensor, PairRowShardSpec]:
    """Shard one pair-row dimension while preserving the full column axis."""

    normalized_dim = row_dim if row_dim >= 0 else tensor.ndim + row_dim
    spec = make_pair_row_shard_spec(tensor.shape[normalized_dim], group=group)
    local = shard_tensor(
        tensor,
        dim=normalized_dim,
        group=group,
        pad_value=pad_value,
    )
    return local, spec


def gather_replicated_pair_rows(
    tensor: torch.Tensor,
    spec: PairRowShardSpec,
    *,
    row_dim: int,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Gather pair rows for a full result consumed identically by all ranks."""

    normalized_dim = row_dim if row_dim >= 0 else tensor.ndim + row_dim
    gathered = all_gather_replicated(tensor, dim=normalized_dim, group=group)
    replicated = gathered.narrow(normalized_dim, 0, spec.original_size)
    return replicated


def _p2_peer_rank(
    group: dist.ProcessGroup | None,
) -> tuple[dist.ProcessGroup, int, int]:
    """Return the local rank and its only peer for a two-rank group."""

    normalized_group = dist.group.WORLD if group is None else group
    rank = dist.get_rank(normalized_group)
    peer = 1 - rank
    return normalized_group, rank, dist.get_global_rank(normalized_group, peer)


def _p2_exchange(
    send: torch.Tensor,
    receive: torch.Tensor,
    *,
    group: dist.ProcessGroup | None,
) -> None:
    """Perform the single peer exchange required by a 1x2 transpose."""

    normalized_group, _, peer_rank = _p2_peer_rank(group)
    requests = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, send, peer_rank, group=normalized_group),
            dist.P2POp(dist.irecv, receive, peer_rank, group=normalized_group),
        ]
    )
    for request in requests:
        request.wait()


def _pair_rows_to_columns_p2_raw(
    tensor: torch.Tensor,
    *,
    group: dist.ProcessGroup | None,
) -> torch.Tensor:
    """Transpose padded row shards to column shards with one peer exchange."""

    _, rank, _ = _p2_peer_rank(group)
    local_size = tensor.shape[-3]
    if tensor.shape[-2] != 2 * local_size:
        raise ValueError("P=2 row shard must have a 2 * local_size column axis")
    peer = 1 - rank

    output_shape = list(tensor.shape)
    output_shape[-3] = 2 * local_size
    output_shape[-2] = local_size
    output = tensor.new_empty(output_shape)
    output[..., rank * local_size : (rank + 1) * local_size, :, :].copy_(
        tensor[..., :, rank * local_size : (rank + 1) * local_size, :]
    )

    # A column slice is strided, so only the half sent to the peer is packed.
    # For the normal batch-one pair layout the receive row slice is already
    # contiguous and NCCL can write directly into the final output.
    send = tensor[..., :, peer * local_size : (peer + 1) * local_size, :].contiguous()
    receive = output[..., peer * local_size : (peer + 1) * local_size, :, :]
    if receive.is_contiguous():
        _p2_exchange(send, receive, group=group)
    else:
        receive_buffer = torch.empty_like(send)
        _p2_exchange(send, receive_buffer, group=group)
        receive.copy_(receive_buffer)
    return output


def _pair_columns_to_rows_p2_raw(
    tensor: torch.Tensor,
    *,
    group: dist.ProcessGroup | None,
) -> torch.Tensor:
    """Transpose padded column shards to row shards with one peer exchange."""

    _, rank, _ = _p2_peer_rank(group)
    local_size = tensor.shape[-2]
    if tensor.shape[-3] != 2 * local_size:
        raise ValueError("P=2 column shard must have a 2 * local_size row axis")
    peer = 1 - rank

    output_shape = list(tensor.shape)
    output_shape[-3] = local_size
    output_shape[-2] = 2 * local_size
    output = tensor.new_empty(output_shape)
    output[..., :, rank * local_size : (rank + 1) * local_size, :].copy_(
        tensor[..., rank * local_size : (rank + 1) * local_size, :, :]
    )

    # A source-row block is contiguous for the production batch-one layout;
    # only fall back to packing when a larger prefix makes the view strided.
    send = tensor[..., peer * local_size : (peer + 1) * local_size, :, :]
    if not send.is_contiguous():
        send = send.contiguous()
    receive = output[..., :, peer * local_size : (peer + 1) * local_size, :]
    receive_buffer = torch.empty_like(send)
    _p2_exchange(send, receive_buffer, group=group)
    receive.copy_(receive_buffer)
    return output


class _PairRowsToColumnsP2(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        tensor: torch.Tensor,
        group: dist.ProcessGroup | None,
    ) -> torch.Tensor:
        ctx.group = group
        return _pair_rows_to_columns_p2_raw(tensor, group=group)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return _pair_columns_to_rows_p2_raw(
            grad_output.contiguous(), group=ctx.group
        ), None


def pair_rows_to_columns(
    tensor: torch.Tensor,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Exchange ``[..., N/P, N, C]`` row shards into column shards.

    The result has shape ``[..., N, N/P, C]``. Internal padding makes the
    operation valid for every positive ``N`` and process count ``P``; padded
    rows and columns never escape this layout conversion.
    """

    world_size = (
        dist.get_world_size(group)
        if dist.is_available() and dist.is_initialized()
        else 1
    )
    if world_size == 1:
        return tensor
    if tensor.shape[-3] != spec.local_size:
        raise ValueError("row shard does not match PairRowShardSpec.local_size")
    if tensor.shape[-2] != spec.original_size:
        raise ValueError("row shard must retain the unpadded full column axis")

    if spec.original_size == spec.padded_size:
        # No internal padding is needed when N is divisible by P.  Reusing
        # the source avoids an otherwise full [N, N/P, C] allocation and
        # copy before the all-to-all layout transform.
        padded = tensor
    else:
        padded_shape = list(tensor.shape)
        padded_shape[-2] = spec.padded_size
        padded = tensor.new_empty(padded_shape)
        padded[..., spec.original_size :, :].zero_()
        padded[..., : spec.original_size, :] = tensor
    if world_size == 2:
        columns = _PairRowsToColumnsP2.apply(padded, group)
    else:
        send = torch.stack(padded.split(spec.local_size, dim=-2), dim=0)
        received = all_to_all_equal(send.contiguous(), group=group)
        columns = received.movedim(0, -4).flatten(-4, -3)
    return columns[..., : spec.original_size, :, :]
