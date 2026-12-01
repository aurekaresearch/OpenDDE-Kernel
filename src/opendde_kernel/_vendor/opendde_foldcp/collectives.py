"""Autograd-aware collectives used by Fold-CP training modules."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist


def _group_size(group: dist.ProcessGroup | None) -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 1
    return dist.get_world_size(group)


def _group_rank(group: dist.ProcessGroup | None) -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 0
    return dist.get_rank(group)


def _normalize_dim(tensor: torch.Tensor, dim: int) -> int:
    dim = dim if dim >= 0 else tensor.ndim + dim
    if not 0 <= dim < tensor.ndim:
        raise ValueError(f"dim={dim} is outside tensor ndim={tensor.ndim}.")
    return dim


def _all_gather_dim(
    tensor: torch.Tensor, dim: int, group: dist.ProcessGroup | None
) -> torch.Tensor:
    world_size = _group_size(group)
    if world_size == 1:
        return tensor
    dim = _normalize_dim(tensor, dim)
    contiguous = tensor.contiguous()
    if hasattr(dist, "all_gather_into_tensor") and all(
        size == 1 for size in contiguous.shape[:dim]
    ):
        gathered_flat = torch.empty(
            (world_size, contiguous.numel()),
            dtype=contiguous.dtype,
            device=contiguous.device,
        )
        dist.all_gather_into_tensor(
            gathered_flat,
            contiguous.reshape(-1),
            group=group,
        )
        output_shape = list(contiguous.shape)
        output_shape[dim] *= world_size
        return gathered_flat.reshape(output_shape)
    gathered = [torch.empty_like(contiguous) for _ in range(world_size)]
    dist.all_gather(gathered, contiguous, group=group)
    return torch.cat(gathered, dim=dim)


def _reduce_scatter_dim(
    tensor: torch.Tensor, dim: int, group: dist.ProcessGroup | None
) -> torch.Tensor:
    world_size = _group_size(group)
    if world_size == 1:
        return tensor
    dim = _normalize_dim(tensor, dim)
    moved = tensor.movedim(dim, 0).contiguous()
    if moved.shape[0] % world_size != 0:
        raise ValueError(
            f"dimension size {moved.shape[0]} is not divisible by {world_size}."
        )
    output = moved.new_empty((moved.shape[0] // world_size, *moved.shape[1:]))
    dist.reduce_scatter_tensor(output, moved, op=dist.ReduceOp.SUM, group=group)
    return output.movedim(0, dim)


class _AllGatherShards(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        tensor: torch.Tensor,
        dim: int,
        group: dist.ProcessGroup | None,
    ) -> torch.Tensor:
        ctx.dim = _normalize_dim(tensor, dim)
        ctx.group = group
        return _all_gather_dim(tensor, ctx.dim, group)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        grad = _reduce_scatter_dim(grad_output, ctx.dim, ctx.group)
        return grad, None, None


class _AllGatherReplicated(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        tensor: torch.Tensor,
        dim: int,
        group: dist.ProcessGroup | None,
    ) -> torch.Tensor:
        ctx.dim = _normalize_dim(tensor, dim)
        ctx.group = group
        ctx.rank = _group_rank(group)
        ctx.local_size = tensor.shape[ctx.dim]
        return _all_gather_dim(tensor, ctx.dim, group)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        grad = grad_output.narrow(
            ctx.dim,
            ctx.rank * ctx.local_size,
            ctx.local_size,
        )
        return grad.contiguous(), None, None


class _AllReduceSum(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, tensor: torch.Tensor, group: dist.ProcessGroup | None
    ) -> torch.Tensor:
        ctx.group = group
        output = tensor.clone()
        if _group_size(group) > 1:
            dist.all_reduce(output, op=dist.ReduceOp.SUM, group=group)
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        grad = grad_output.clone()
        if _group_size(ctx.group) > 1:
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad, None


class _AllToAllEqual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, tensor: torch.Tensor, group: dist.ProcessGroup | None
    ) -> torch.Tensor:
        ctx.group = group
        if _group_size(group) == 1:
            return tensor
        output = torch.empty_like(tensor)
        dist.all_to_all_single(output, tensor.contiguous(), group=group)
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        if _group_size(ctx.group) == 1:
            return grad_output, None
        contiguous_grad_output = grad_output.contiguous()
        grad = torch.empty_like(contiguous_grad_output)
        dist.all_to_all_single(grad, contiguous_grad_output, group=ctx.group)
        return grad, None


class _ShardTensor(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        tensor: torch.Tensor,
        dim: int,
        group: dist.ProcessGroup | None,
        pad_value: float,
    ) -> torch.Tensor:
        dim = _normalize_dim(tensor, dim)
        world_size = _group_size(group)
        rank = _group_rank(group)
        original_size = tensor.shape[dim]
        local_size = (original_size + world_size - 1) // world_size
        # Materialize only this rank's shard.  The old implementation first
        # allocated a full padded tensor, copied all N rows, then copied the
        # local slice again.  Keeping the same local shape and pad values
        # removes that full-tensor temporary for both divisible and ragged
        # N/P while preserving the exact output bytes and backward contract.
        start = rank * local_size
        valid = max(0, min(local_size, original_size - start))
        local_shape = list(tensor.shape)
        local_shape[dim] = local_size
        if pad_value == 0:
            # Every valid element is overwritten below; only the ragged tail
            # needs initialization.  Avoiding a full memset matters for the
            # large pair tensors used by P=2/P=4.
            local = tensor.new_empty(local_shape)
            if valid < local_size:
                local.narrow(dim, valid, local_size - valid).zero_()
        else:
            local = tensor.new_full(local_shape, pad_value)
        if valid:
            local.narrow(dim, 0, valid).copy_(tensor.narrow(dim, start, valid))
        ctx.dim = dim
        ctx.group = group
        ctx.original_size = original_size
        return local

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        grad = _all_gather_dim(grad_output, ctx.dim, ctx.group)
        return grad.narrow(ctx.dim, 0, ctx.original_size), None, None, None


def all_gather_shards(
    tensor: torch.Tensor,
    *,
    dim: int = 0,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Gather equal-sized shards; backward is reduce-scatter-sum."""

    if _group_size(group) == 1:
        return tensor
    return _AllGatherShards.apply(tensor, dim, group)


def all_gather_replicated(
    tensor: torch.Tensor,
    *,
    dim: int = 0,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Gather shards when every CP rank consumes the same replicated result.

    Unlike ``all_gather_shards``, backward only selects the current rank's
    gradient slice. This prevents a replicated downstream loss from being
    counted once per CP rank.
    """

    if _group_size(group) == 1:
        return tensor
    return _AllGatherReplicated.apply(tensor, dim, group)


def all_reduce_sum(
    tensor: torch.Tensor, *, group: dist.ProcessGroup | None = None
) -> torch.Tensor:
    """Autograd-aware sum reduction."""

    if _group_size(group) == 1:
        return tensor
    return _AllReduceSum.apply(tensor, group)


def all_to_all_equal(
    tensor: torch.Tensor, *, group: dist.ProcessGroup | None = None
) -> torch.Tensor:
    """Equal-split all-to-all whose backward applies the inverse exchange."""

    if _group_size(group) == 1:
        return tensor
    if tensor.shape[0] % _group_size(group) != 0:
        raise ValueError("all_to_all_equal requires dim 0 divisible by group size.")
    return _AllToAllEqual.apply(tensor, group)


def shard_tensor(
    tensor: torch.Tensor,
    *,
    dim: int = 0,
    group: dist.ProcessGroup | None = None,
    pad_value: float = 0.0,
) -> torch.Tensor:
    """Shard a replicated tensor, padding non-divisible dimensions as needed."""

    if _group_size(group) == 1:
        return tensor
    return _ShardTensor.apply(tensor, dim, group, pad_value)
