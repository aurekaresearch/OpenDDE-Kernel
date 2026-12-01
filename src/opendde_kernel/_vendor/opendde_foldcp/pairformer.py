"""Training implementations for row-sharded Pairformer operations."""

from __future__ import annotations

import inspect
import math
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from opendde.model.modules.fused_ops import dropout_add_rowwise
from opendde.model.utils import permute_final_dims

from opendde_kernel._vendor.opendde_foldcp.canonical_softmax_backward import (
    canonical_softmax_backward,
)
from opendde_kernel._vendor.opendde_foldcp.replay_budget import (
    attention_backward_replay_chunks,
)
from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import (
    PairRowShardSpec,
    pair_rows_to_columns,
)
from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
    combine_autocast_linear_input_gradients,
    pack_last_dim_for_all_to_all,
    scatter_received_bias_columns,
)


def dropout_add_rowwise_with_update(
    residual: torch.Tensor,
    x: torch.Tensor,
    p_drop: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage2-compatible residual/dropout boundary used by replay caches."""

    if not training or p_drop == 0.0:
        return residual + x, x
    shape = list(x.shape)
    shape[-3] = 1
    mask = x.new_ones(shape)
    mask = torch.nn.functional.dropout(mask, p=p_drop, training=True)
    update = x * mask
    return residual + update, update


@dataclass
class _PairUpdateRecomputeCache:
    """Per-checkpoint cache of exact local module outputs used in recompute."""

    allowed_counts: dict[str, int] | None = None
    entries: list[tuple[str, torch.Tensor | None]] = field(default_factory=list)
    cursor: int = 0
    record_seen: dict[str, int] = field(default_factory=dict)
    replay_seen: dict[str, int] = field(default_factory=dict)

    def should_cache(self, kind: str, *, mode: str) -> bool:
        if self.allowed_counts is None:
            return True
        seen = self.record_seen if mode == "record" else self.replay_seen
        invocation = seen.get(kind, 0)
        seen[kind] = invocation + 1
        return invocation < self.allowed_counts.get(kind, 0)


_PAIR_UPDATE_RECOMPUTE_CACHE: ContextVar[_PairUpdateRecomputeCache | None] = ContextVar(
    "foldcp_pair_update_recompute_cache", default=None
)
_PAIR_UPDATE_RECOMPUTE_MODE: ContextVar[str] = ContextVar(
    "foldcp_pair_update_recompute_mode",
    default="disabled",
)


class _SharedAutocastLinearInput(torch.autograd.Function):
    """Reuse one forward cast while preserving per-Linear backward casts."""

    @staticmethod
    def forward(
        ctx: Any,
        source: torch.Tensor,
        cached: torch.Tensor,
    ) -> torch.Tensor:
        ctx.source_dtype = source.dtype
        return cached

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        return grad_output.to(dtype=ctx.source_dtype), None


class _CombinedSharedAutocastLinearInputs(torch.autograd.Function):
    """Expose shared forward storage and combine branch dInputs once."""

    @staticmethod
    def forward(
        ctx: Any,
        source: torch.Tensor,
        cached: torch.Tensor,
        count: int,
    ) -> tuple[torch.Tensor, ...]:
        ctx.source_dtype = source.dtype
        return tuple(cached for _ in range(count))

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor):
        source_gradient = combine_autocast_linear_input_gradients(
            grad_outputs,
            output_dtype=ctx.source_dtype,
        )
        if source_gradient is None:
            source_gradient = grad_outputs[-1].to(dtype=ctx.source_dtype)
            for gradient in reversed(grad_outputs[:-1]):
                source_gradient.add_(gradient.to(dtype=ctx.source_dtype))
        return source_gradient, None, None


def _shared_autocast_linear_inputs(
    source: torch.Tensor,
    count: int,
) -> tuple[torch.Tensor, ...]:
    """Return branch-local AMP inputs backed by one shared forward cast.

    A plain shared BF16 tensor would accumulate the branch gradients in BF16
    before converting them back to FP32.  Giving every consumer a private
    autograd edge retains the original ``ToCopyBackward`` behavior while the
    forward reads the same cached BF16 storage.
    """

    if (
        os.environ.get("FOLDCP_REUSE_AUTOCAST_LINEAR_INPUT", "1") != "1"
        or count <= 1
        or not source.is_cuda
        or not torch.is_autocast_enabled("cuda")
    ):
        return (source,) * count
    autocast_dtype = torch.get_autocast_dtype("cuda")
    if source.dtype == autocast_dtype:
        return (source,) * count
    cached = source.detach().to(dtype=autocast_dtype)
    if not torch.is_grad_enabled() or not source.requires_grad:
        return (cached,) * count
    if os.environ.get("FOLDCP_COMBINE_AUTOCAST_LINEAR_DINPUT", "1") == "1":
        return _CombinedSharedAutocastLinearInputs.apply(source, cached, count)
    return tuple(_SharedAutocastLinearInput.apply(source, cached) for _ in range(count))


@contextmanager
def _pair_update_recompute_context(
    cache: _PairUpdateRecomputeCache,
    mode: str,
):
    if mode not in {"record", "replay"}:
        raise ValueError(f"unknown Fold-CP recompute-cache mode: {mode}")
    if mode == "replay":
        cache.cursor = 0
        cache.replay_seen.clear()
    cache_token = _PAIR_UPDATE_RECOMPUTE_CACHE.set(cache)
    mode_token = _PAIR_UPDATE_RECOMPUTE_MODE.set(mode)
    try:
        yield
    finally:
        _PAIR_UPDATE_RECOMPUTE_MODE.reset(mode_token)
        _PAIR_UPDATE_RECOMPUTE_CACHE.reset(cache_token)
        if mode == "replay":
            # Non-reentrant checkpoint can stop recomputation early once all
            # requested saved tensors have been recreated. Release any update
            # entries it did not need instead of extending their lifetime.
            cache.entries.clear()


def make_pair_update_recompute_context_fn(
    allowed_counts: dict[str, int] | None = None,
):
    """Return a checkpoint ``context_fn`` with one private update cache."""

    cache = _PairUpdateRecomputeCache(allowed_counts=allowed_counts)

    def context_fn():
        return (
            _pair_update_recompute_context(cache, "record"),
            _pair_update_recompute_context(cache, "replay"),
        )

    return context_fn


def _take_cached_pair_update(kind: str) -> torch.Tensor | None:
    cache = _PAIR_UPDATE_RECOMPUTE_CACHE.get()
    if cache is None or _PAIR_UPDATE_RECOMPUTE_MODE.get() != "replay":
        return None
    if not cache.should_cache(kind, mode="replay"):
        return None
    if cache.cursor >= len(cache.entries):
        raise RuntimeError(
            "Fold-CP checkpoint replay requested more pair updates than the "
            "original forward recorded."
        )
    recorded_kind, update = cache.entries[cache.cursor]
    cache.entries[cache.cursor] = (recorded_kind, None)
    cache.cursor += 1
    if recorded_kind != kind or update is None:
        raise RuntimeError(
            "Fold-CP checkpoint update order changed between forward and replay: "
            f"expected={recorded_kind!r}, actual={kind!r}."
        )
    return update


def _record_pair_update(kind: str, update: torch.Tensor) -> torch.Tensor:
    cache = _PAIR_UPDATE_RECOMPUTE_CACHE.get()
    if (
        cache is not None
        and _PAIR_UPDATE_RECOMPUTE_MODE.get() == "record"
        and cache.should_cache(kind, mode="record")
    ):
        cache.entries.append((kind, update.detach()))
    return update


def _record_pair_update_payload(
    kind: str,
    payload: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    cache = _PAIR_UPDATE_RECOMPUTE_CACHE.get()
    if (
        cache is not None
        and _PAIR_UPDATE_RECOMPUTE_MODE.get() == "record"
        and cache.should_cache(kind, mode="record")
    ):
        cache.entries.append((kind, payload.detach()))
    return output


def _cache_dropped_pair_updates_enabled() -> bool:
    return (
        os.environ.get(
            "OPENDDE_FOLDCP_CACHE_DROPPED_PAIR_UPDATES",
            "1",
        )
        == "1"
    )


class _GatedProjectionChannelMajor(torch.autograd.Function):
    """Fuse TriangleMul gating with its channel-major contraction layout."""

    @staticmethod
    def forward(
        ctx: Any,
        gate_logits: torch.Tensor,
        projection: torch.Tensor,
        transpose_pair_axes: bool,
    ) -> torch.Tensor:
        from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
            gated_projection_to_channel_major,
        )

        gate = torch.sigmoid(gate_logits)
        output = gated_projection_to_channel_major(
            gate,
            projection,
            transpose_pair_axes=transpose_pair_axes,
        )
        if output is None:
            product = gate * projection
            permutation = (2, 1, 0) if transpose_pair_axes else (2, 0, 1)
            output = permute_final_dims(product, permutation).contiguous()
        ctx.transpose_pair_axes = transpose_pair_axes
        ctx.save_for_backward(gate, projection)
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
            gated_projection_channel_major_backward,
        )

        gate, projection = ctx.saved_tensors
        gradients = gated_projection_channel_major_backward(
            grad_output,
            gate,
            projection,
            transpose_pair_axes=ctx.transpose_pair_axes,
            fuse_sigmoid_backward=(
                os.environ.get("FOLDCP_FUSE_TRI_MUL_SIGMOID_BACKWARD", "1") == "1"
            ),
        )
        if gradients is None:
            permutation = (2, 1, 0) if ctx.transpose_pair_axes else (1, 2, 0)
            product_gradient = permute_final_dims(grad_output, permutation)
            gate_gradient = product_gradient * projection
            projection_gradient = product_gradient * gate
            gate_logits_gradient = None
        else:
            gate_gradient, projection_gradient, gate_logits_gradient = gradients
        if gate_logits_gradient is None:
            gate_logits_gradient = torch.ops.aten.sigmoid_backward.default(
                gate_gradient,
                gate,
            )
        return gate_logits_gradient, projection_gradient, None


class _GatedProductChannelMajor(torch.autograd.Function):
    """Fuse exact sigmoid/product/layout work with canonical BF16 rounding."""

    @staticmethod
    def forward(
        ctx: Any,
        gate_logits: torch.Tensor,
        projection: torch.Tensor,
        transpose_pair_axes: bool,
    ) -> torch.Tensor:
        from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
            gated_projection_to_channel_major,
        )

        gate = torch.sigmoid(gate_logits)
        output = gated_projection_to_channel_major(
            gate,
            projection,
            transpose_pair_axes=transpose_pair_axes,
            output_dtype=torch.float32,
        )
        if output is None:
            product = gate.float() * projection.float()
            permutation = (2, 1, 0) if transpose_pair_axes else (2, 0, 1)
            output = permute_final_dims(product, permutation).contiguous()
        ctx.transpose_pair_axes = transpose_pair_axes
        ctx.save_for_backward(gate, projection)
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
            gated_projection_channel_major_backward,
        )

        gate, projection = ctx.saved_tensors
        gradients = gated_projection_channel_major_backward(
            grad_output,
            gate,
            projection,
            transpose_pair_axes=ctx.transpose_pair_axes,
            fuse_sigmoid_backward=True,
        )
        if gradients is not None:
            _, projection_gradient, gate_logits_gradient = gradients
            assert gate_logits_gradient is not None
            return gate_logits_gradient, projection_gradient, None
        permutation = (2, 1, 0) if ctx.transpose_pair_axes else (1, 2, 0)
        product_gradient = permute_final_dims(grad_output, permutation)
        gate_gradient = (product_gradient * projection).to(dtype=gate.dtype)
        return (
            torch.ops.aten.sigmoid_backward.default(gate_gradient, gate),
            (product_gradient * gate).to(dtype=projection.dtype),
            None,
        )


def _save_pair_inputs(
    ctx: Any,
    z_local: torch.Tensor,
    mask_local: torch.Tensor | None,
    full_mask: torch.Tensor | None,
    parameters: tuple[torch.Tensor, ...],
) -> None:
    """Save only tensors needed by the canonical backward replay.

    Fold-CP's production stack passes the replicated full mask explicitly, so
    retaining another local N/P mask in every custom autograd node only
    duplicates an N² activation.  Direct callers without ``full_mask`` retain
    the local mask and keep the original fallback behavior.
    """

    ctx.save_local_mask = full_mask is None and mask_local is not None
    if ctx.save_local_mask:
        ctx.save_for_backward(z_local, mask_local, *parameters)
    else:
        ctx.save_for_backward(z_local, *parameters)
    _link_pair_backward_prefetch(ctx, z_local)


def _unpack_pair_inputs(
    ctx: Any,
) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, ...]]:
    saved = getattr(ctx, "prefetched_saved_tensors", None)
    if saved is None:
        saved = ctx.saved_tensors
    else:
        del ctx.prefetched_saved_tensors
    z_local = saved[0]
    offset = 1
    mask_local = None
    if ctx.save_local_mask:
        mask_local = saved[offset]
        offset += 1
    return z_local, mask_local, tuple(saved[offset:])


class _PendingPairRowGather:
    """Keep one prefetched full pair input alive until its replay consumes it."""

    def __init__(
        self,
        gathered: torch.Tensor,
        local: torch.Tensor,
        work: dist.Work,
        spec: PairRowShardSpec,
    ) -> None:
        self.gathered = gathered
        self.local = local
        self.work = work
        self.spec = spec

    def wait(self) -> torch.Tensor:
        self.work.wait()
        # ``gathered`` is stored as [P, local_numel]; singleton pair prefixes
        # make its rank-major flattening identical to concatenation on rows.
        output_shape = list(self.local.shape)
        output_shape[-3] = self.gathered.shape[0] * self.local.shape[-3]
        result = (
            self.gathered.reshape(output_shape)
            .narrow(-3, 0, self.spec.original_size)
            .contiguous()
        )
        return result


_PAIR_BACKWARD_PREFETCHES: dict[
    tuple[torch.device, int, tuple[int, ...]],
    _PendingPairRowGather,
] = {}


def _pair_prefetch_key(
    tensor: torch.Tensor,
) -> tuple[torch.device, int, tuple[int, ...]]:
    return tensor.device, tensor.data_ptr(), tuple(tensor.shape)


def _pair_backward_prefetch_mode() -> str:
    mode = os.environ.get("FOLDCP_PREFETCH_BACKWARD_INPUT", "auto")
    if mode not in {"auto", "0", "1"}:
        raise ValueError("FOLDCP_PREFETCH_BACKWARD_INPUT must be one of auto, 0 or 1")
    return mode


def _pair_backward_prefetch_fits_memory_budget(
    tensor: torch.Tensor,
    *,
    world_size: int,
) -> bool:
    """Avoid an asynchronous full-pair gather near allocator saturation.

    Prefetch normally hides NCCL latency behind the current replay.  Once the
    allocator is close to device capacity, however, retaining that additional
    full N x N tensor can force the following attention replay to operate with
    almost no free workspace.  The resulting allocator/NCCL contention is both
    slower and larger at production-scale N.  Gate on bytes and live allocator
    state so the same policy adapts to arbitrary N, P and GPU capacity.
    """

    limit = float(os.environ.get("FOLDCP_PREFETCH_MEMORY_LIMIT_FRACTION", "0.90"))
    if not 0 < limit <= 1:
        raise ValueError(
            "FOLDCP_PREFETCH_MEMORY_LIMIT_FRACTION must be in the interval (0, 1]"
        )
    device = tensor.device
    total = torch.cuda.get_device_properties(device).total_memory
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    gathered_bytes = world_size * tensor.numel() * tensor.element_size()
    # The prefetched tensor is consumed by a full-pair replay whose residual
    # and following TensorIterator workspaces are FP32 even under BF16
    # autocast.  Charge the shape at that minimum working-set width so BF16
    # intermediates do not bypass the large-N pressure gate one node later.
    replay_working_set_bytes = (
        world_size * tensor.numel() * max(tensor.element_size(), 4)
    )
    max_tensor_fraction = float(
        os.environ.get("FOLDCP_PREFETCH_MAX_TENSOR_FRACTION", "0.032")
    )
    if not 0 < max_tensor_fraction <= 1:
        raise ValueError(
            "FOLDCP_PREFETCH_MAX_TENSOR_FRACTION must be in the interval (0, 1]"
        )
    if replay_working_set_bytes > int(total * max_tensor_fraction):
        return False
    projected_footprint = max(reserved, allocated + gathered_bytes)
    return projected_footprint <= int(total * limit)


def _link_pair_backward_prefetch(ctx: Any, z_local: torch.Tensor) -> None:
    prefetch_mode = _pair_backward_prefetch_mode()
    enabled = (
        prefetch_mode != "0"
        and hasattr(ctx, "group")
        and dist.get_world_size(ctx.group) > 1
        and _PAIR_UPDATE_RECOMPUTE_MODE.get() != "replay"
    )
    ctx.prefetch_predecessor = None
    ctx._foldcp_prefetch_input_owner = False
    if not enabled:
        return
    group = ctx.group
    if prefetch_mode == "auto" and not _pair_backward_prefetch_fits_memory_budget(
        z_local,
        world_size=dist.get_world_size(group),
    ):
        return
    # Forward-call order is not autograd ancestry. A process-global "last"
    # context can belong to a finished optimizer step or a different branch;
    # reading its saved_tensors then fails after the graph has been retired.
    # Prefetch only the actual producing node of this input. Views or other
    # unrecognised boundaries simply use the normal synchronous gather.
    ctx._foldcp_prefetch_input_owner = True
    predecessor = z_local.grad_fn
    if (
        predecessor is not None
        and getattr(predecessor, "_foldcp_prefetch_input_owner", False)
        and getattr(predecessor, "group", None) is group
    ):
        ctx.prefetch_predecessor = predecessor


def _launch_predecessor_pair_input(
    ctx: Any,
    current_local: torch.Tensor,
) -> None:
    prefetch_mode = _pair_backward_prefetch_mode()
    if prefetch_mode == "0":
        return
    predecessor = getattr(ctx, "prefetch_predecessor", None)
    ctx.prefetch_predecessor = None
    if predecessor is None or not hasattr(predecessor, "spec"):
        return
    predecessor_saved = tuple(predecessor.saved_tensors)
    predecessor.prefetched_saved_tensors = predecessor_saved
    local = predecessor_saved[0]
    spec = predecessor.spec
    group = predecessor.group
    key = _pair_prefetch_key(local)
    if key in _PAIR_BACKWARD_PREFETCHES:
        return
    contiguous = local.contiguous()
    world_size = dist.get_world_size(group)
    if (
        world_size <= 1
        or not hasattr(dist, "all_gather_into_tensor")
        or not all(size == 1 for size in contiguous.shape[:-3])
    ):
        return
    if prefetch_mode == "auto" and not _pair_backward_prefetch_fits_memory_budget(
        contiguous,
        world_size=world_size,
    ):
        return
    gathered = torch.empty(
        (world_size, contiguous.numel()),
        dtype=contiguous.dtype,
        device=contiguous.device,
    )
    work = dist.all_gather_into_tensor(
        gathered,
        contiguous.reshape(-1),
        group=group,
        async_op=True,
    )
    _PAIR_BACKWARD_PREFETCHES[key] = _PendingPairRowGather(
        gathered,
        contiguous,
        work,
        spec,
    )


def _gather_rows_no_autograd(
    local: torch.Tensor,
    *,
    row_dim: int,
    original_size: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Gather row shards without autograd bookkeeping.

    Most inference/training inputs have a singleton batch prefix.  For that
    layout, ``all_gather_into_tensor`` writes rank-major rows directly into
    the final contiguous shape and avoids the per-rank allocation plus
    ``torch.cat`` used by the compatibility path.  A non-singleton prefix
    changes the flattening order, so it deliberately keeps the old path.
    """

    row_dim = row_dim if row_dim >= 0 else local.ndim + row_dim
    if not 0 <= row_dim < local.ndim:
        raise ValueError(f"row_dim={row_dim} is outside tensor rank {local.ndim}.")
    world_size = dist.get_world_size(group)
    contiguous = local.contiguous()

    if world_size == 1:
        return contiguous.narrow(row_dim, 0, original_size).contiguous()

    if hasattr(dist, "all_gather_into_tensor"):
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
        if all(size == 1 for size in contiguous.shape[:row_dim]):
            output_shape = list(contiguous.shape)
            output_shape[row_dim] *= world_size
            return (
                gathered_flat.reshape(output_shape)
                .narrow(row_dim, 0, original_size)
                .contiguous()
            )
        gathered = gathered_flat.reshape((world_size, *contiguous.shape))
        return (
            torch.cat(
                tuple(gathered[rank] for rank in range(world_size)),
                dim=row_dim,
            )
            .narrow(row_dim, 0, original_size)
            .contiguous()
        )

    gathered = [torch.empty_like(contiguous) for _ in range(world_size)]
    dist.all_gather(gathered, contiguous, group=group)
    return (
        torch.cat(gathered, dim=row_dim).narrow(row_dim, 0, original_size).contiguous()
    )


def _gather_pair_rows_no_autograd(
    local: torch.Tensor,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
    # accepted for opendde_kernel@39bcd5f, which passes reason= at two call sites
    reason: str | None = None,
) -> torch.Tensor:
    pending = _PAIR_BACKWARD_PREFETCHES.pop(_pair_prefetch_key(local), None)
    if pending is not None:
        return pending.wait()
    return _gather_rows_no_autograd(
        local,
        row_dim=-3,
        original_size=spec.original_size,
        group=group,
    )


_FULL_PAIR_GRADIENT_HANDOFFS: dict[torch.device, torch.Tensor] = {}


def _stash_full_pair_gradient(
    local_input: torch.Tensor,
    full_input_gradient: torch.Tensor,
) -> None:
    """Pass a full residual gradient directly to the next upstream replay."""

    if os.environ.get("FOLDCP_REUSE_FULL_GRADIENT", "1") != "1":
        return
    # Pairformer residuals form a serial chain.  Keeping only its immediate
    # handoff also prevents an unconsumed block-boundary value from extending
    # the lifetime of an O(N^2) full gradient.
    _FULL_PAIR_GRADIENT_HANDOFFS.clear()
    _FULL_PAIR_GRADIENT_HANDOFFS[local_input.device] = full_input_gradient.detach()


def _take_or_gather_full_pair_gradient(
    ctx: Any,
    grad_output: torch.Tensor,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Consume an exact downstream full gradient or run the normal gather."""

    if os.environ.get("FOLDCP_REUSE_FULL_GRADIENT", "1") == "1":
        cached = _FULL_PAIR_GRADIENT_HANDOFFS.pop(grad_output.device, None)
        if cached is not None:
            if os.environ.get("FOLDCP_VERIFY_FULL_GRADIENT_HANDOFF", "0") == "1":
                expected_local = _local_pair_rows(cached, grad_output, spec)
                if not torch.equal(expected_local, grad_output):
                    raise RuntimeError(
                        "Fold-CP full-gradient handoff did not match local autograd "
                        "output."
                    )
            return cached
        # A non-matching value is a block-boundary handoff which no upstream
        # residual can consume. Release it before allocating another full
        # all-gather output.
        _FULL_PAIR_GRADIENT_HANDOFFS.clear()
    return _gather_pair_rows_no_autograd(
        grad_output,
        spec,
        group,
    )


def _gather_pair_mask_rows_no_autograd(
    local: torch.Tensor,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    return _gather_rows_no_autograd(
        local,
        row_dim=-2,
        original_size=spec.original_size,
        group=group,
    )


def _resolve_full_mask(
    full_mask: torch.Tensor | None,
    local_mask: torch.Tensor | None,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> torch.Tensor | None:
    if full_mask is not None or local_mask is None:
        return full_mask
    return _gather_pair_mask_rows_no_autograd(
        local_mask,
        spec,
        group,
    )


def _local_pair_rows(
    full: torch.Tensor,
    _local_like: torch.Tensor,
    spec: PairRowShardSpec,
) -> torch.Tensor:
    if spec.valid_rows == spec.local_size:
        if (
            not torch.is_grad_enabled()
            and spec.row_start == 0
            and spec.local_size == full.shape[-3]
            and full.is_contiguous()
        ):
            # Inference at P=1: the rows are the whole tensor and nothing is saved for backward, so the clone below would
            # only copy N*N*C bytes (2.7 ms per module at N=1211, C=512 on the RTX PRO 5000).
            return full
        # ``contiguous()`` can preserve a row-slice view when singleton prefix
        # dimensions make the slice report a contiguous layout.  Clone so a
        # saved local shard cannot retain the complete N x N allocation.
        return full[
            ...,
            spec.row_start : spec.row_start + spec.local_size,
            :,
            :,
        ].clone(memory_format=torch.contiguous_format)
    # Leaf activations do not necessarily use z_local's channel width (for
    # example TriangleMul projections use c_hidden).  Reuse only the local row
    # extent, not the complete z_local shape.
    local_shape = list(full.shape)
    local_shape[-3] = spec.local_size
    local = full.new_empty(local_shape)
    if spec.valid_rows:
        local[..., : spec.valid_rows, :, :].copy_(
            full[
                ...,
                spec.row_start : spec.row_start + spec.valid_rows,
                :,
                :,
            ]
        )
    if spec.valid_rows < spec.local_size:
        local[..., spec.valid_rows :, :, :].zero_()
    return local


def _local_pair_columns(
    full: torch.Tensor,
    _local_like: torch.Tensor,
    spec: PairRowShardSpec,
) -> torch.Tensor:
    """Select this rank's owned columns from a full pair tensor."""

    if spec.valid_rows == spec.local_size:
        return (
            full[
                ...,
                :,
                spec.row_start : spec.row_start + spec.local_size,
                :,
            ]
            .transpose(-3, -2)
            .contiguous()
        )
    local_shape = list(full.shape)
    local_shape[-3] = spec.local_size
    local = full.new_empty(local_shape)
    if spec.valid_rows:
        local[..., : spec.valid_rows, :, :].copy_(
            full[
                ...,
                :,
                spec.row_start : spec.row_start + spec.valid_rows,
                :,
            ].transpose(-3, -2)
        )
    if spec.valid_rows < spec.local_size:
        local[..., spec.valid_rows :, :, :].zero_()
    return local


def _local_pair_mask_rows(
    full: torch.Tensor,
    spec: PairRowShardSpec,
) -> torch.Tensor:
    """Select this rank's mask rows and pad a ragged final shard."""

    valid = full[..., spec.row_start : spec.row_start + spec.valid_rows, :]
    if spec.valid_rows == spec.local_size:
        return valid.contiguous()
    shape = list(full.shape)
    shape[-2] = spec.local_size
    local = full.new_zeros(shape)
    if spec.valid_rows:
        local[..., : spec.valid_rows, :].copy_(valid)
    return local


def _triangle_projection_local(
    module: torch.nn.Module,
    z_norm: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    a: bool,
) -> torch.Tensor:
    if a:
        linear_g = module.linear_a_g
        linear_p = module.linear_a_p
    else:
        linear_g = module.linear_b_g
        linear_p = module.linear_b_p
    projected = linear_g(z_norm).sigmoid()
    if mask is not None:
        projected = mask.unsqueeze(-1) * projected
    return projected * linear_p(z_norm)


def _pad_contraction_channels(
    tensor: torch.Tensor,
    padded_channels: int,
) -> torch.Tensor:
    missing = padded_channels - tensor.shape[-3]
    if missing <= 0:
        return tensor
    shape = list(tensor.shape)
    shape[-3] = missing
    return torch.cat((tensor, tensor.new_zeros(shape)), dim=-3)


def _linear_output_channel_slice(
    linear: torch.nn.Module,
    value: torch.Tensor,
    *,
    start: int,
    count: int,
) -> torch.Tensor:
    """Evaluate only one independent output-channel slab of a Linear.

    TriangleMul's hidden channels are independent until the batched matrix
    contraction. Materializing every channel on every CP rank defeats that
    decomposition and, for structural-refiner widths, can require tens of GiB
    for one projection/layout. Slicing the Linear's output rows keeps the same
    dot product for each owned channel while avoiding unowned outputs. A
    ragged final slab is padded with exact zeros for the equal-size CP gather.

    Keep the dtype/autocast behavior identical to OpenDDE's OpenfoldLinear.
    """

    weight = linear.weight
    total = int(weight.shape[0])
    valid = max(0, min(int(count), total - int(start)))
    if valid == 0:
        return value.new_zeros((*value.shape[:-1], int(count)))

    sliced_weight = weight.narrow(0, int(start), valid)
    bias = getattr(linear, "bias", None)
    sliced_bias = None if bias is None else bias.narrow(0, int(start), valid)
    dtype = value.dtype
    precision = getattr(linear, "precision", None)
    if precision is not None:
        with torch.amp.autocast("cuda", enabled=False):
            output = F.linear(
                value.to(dtype=precision),
                sliced_weight.to(dtype=precision),
                None if sliced_bias is None else sliced_bias.to(dtype=precision),
            ).to(dtype=dtype)
    elif dtype is torch.bfloat16:
        with torch.amp.autocast("cuda", enabled=False):
            output = F.linear(
                value,
                sliced_weight.to(dtype=dtype),
                None if sliced_bias is None else sliced_bias.to(dtype=dtype),
            )
    else:
        output = F.linear(value, sliced_weight, sliced_bias)

    missing = int(count) - valid
    if missing <= 0:
        return output
    return torch.cat(
        (output, output.new_zeros((*output.shape[:-1], missing))),
        dim=-1,
    )


def _large_tensor_safe_layer_norm(
    layer_norm: torch.nn.Module,
    value: torch.Tensor,
    *,
    reuse_input: bool = False,
) -> torch.Tensor:
    """Apply row-independent LayerNorm without a >INT32-sized launch.

    PyTorch's CUDA BF16 LayerNorm on the deployed stack corrupts outputs when
    the flattened launch contains more than INT32_MAX elements.  Pairformer
    normalization is independent over the final feature dimension, so row
    chunks are mathematically identical and retain the module's own dtype,
    epsilon, affine parameters, and autograd implementation.
    """

    max_launch_elements = int(
        os.environ.get("FOLDCP_LAYERNORM_MAX_LAUNCH_ELEMENTS", str(1 << 30))
    )
    chunk_threshold = int(
        os.environ.get(
            "FOLDCP_LAYERNORM_CHUNK_THRESHOLD_ELEMENTS",
            str(1 << 30),
        )
    )
    chunk_threshold_bytes = int(
        os.environ.get(
            "FOLDCP_LAYERNORM_CHUNK_THRESHOLD_BYTES",
            str(2 * 1024**3),
        )
    )
    max_chunk_bytes = int(
        os.environ.get(
            "FOLDCP_LAYERNORM_MAX_CHUNK_BYTES",
            str(256 * 1024**2),
        )
    )
    if (
        value.numel() <= chunk_threshold
        and value.numel() * value.element_size() <= chunk_threshold_bytes
    ):
        return layer_norm(value)
    features = int(value.shape[-1])
    rows_per_chunk = max(
        1,
        min(
            max_launch_elements // features,
            max_chunk_bytes // max(1, features * value.element_size()),
        ),
    )
    flat_input = value.reshape(-1, features)
    # Large structural-token inference owns the gathered input and has no
    # backward state to preserve.  Reusing that dead allocation avoids a
    # second N*N*C tensor (14.59 GiB at the current P4/N2000 acceptance
    # shape).  Never alias while autograd is active: training must retain the
    # original input for LayerNorm backward.
    can_reuse_input = (
        reuse_input
        and not torch.is_grad_enabled()
        and not value.requires_grad
    )
    flat_output = flat_input if can_reuse_input else torch.empty_like(flat_input)
    for start in range(0, flat_input.shape[0], rows_per_chunk):
        count = min(rows_per_chunk, flat_input.shape[0] - start)
        flat_output[start : start + count] = layer_norm(
            flat_input[start : start + count]
        )
    return flat_output.reshape_as(value)


def _triangle_contraction_matrices(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    outgoing: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if os.environ.get("FOLDCP_TRITON_TRI_MUL_LAYOUT", "1") == "1":
        from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
            pair_layout_to_channel_major,
        )

        a_matrix = pair_layout_to_channel_major(
            a,
            transpose_pair_axes=not outgoing,
        )
        b_matrix = pair_layout_to_channel_major(
            b,
            transpose_pair_axes=outgoing,
        )
        if a_matrix is not None and b_matrix is not None:
            return a_matrix, b_matrix
    if outgoing:
        return (
            permute_final_dims(a, (2, 0, 1)),
            permute_final_dims(b, (2, 1, 0)),
        )
    return (
        permute_final_dims(a, (2, 1, 0)),
        permute_final_dims(b, (2, 0, 1)),
    )


def _channel_sharded_triangle_contraction_raw(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    outgoing: bool,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Compute independent hidden-channel GEMMs without changing M/N/K."""

    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    a_mat, b_mat = _triangle_contraction_matrices(a, b, outgoing=outgoing)
    channels = a_mat.shape[-3]
    local_channels = (channels + world_size - 1) // world_size
    padded_channels = local_channels * world_size
    a_mat = _pad_contraction_channels(a_mat, padded_channels)
    b_mat = _pad_contraction_channels(b_mat, padded_channels)
    start = rank * local_channels
    local_product = torch.matmul(
        a_mat.narrow(-3, start, local_channels),
        b_mat.narrow(-3, start, local_channels),
    )
    gathered = [torch.empty_like(local_product) for _ in range(world_size)]
    dist.all_gather(gathered, local_product.contiguous(), group=group)
    product = torch.cat(gathered, dim=-3).narrow(-3, 0, channels)
    if os.environ.get("FOLDCP_TRITON_TRI_MUL_LAYOUT", "1") == "1":
        from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
            channel_major_to_pair_layout,
        )

        unpacked = channel_major_to_pair_layout(
            product,
            transpose_pair_axes=False,
        )
        if unpacked is not None:
            return unpacked
    return permute_final_dims(product, (1, 2, 0))


class _PendingContractionChannelGather:
    def __init__(
        self,
        output: torch.Tensor,
        work: dist.Work | None,
        channels: int,
    ) -> None:
        self.output = output
        self.work = work
        self.channels = channels

    def wait(self) -> torch.Tensor:
        if self.work is not None:
            self.work.wait()
        return self.output.narrow(-3, 0, self.channels)


def _launch_gather_contraction_channels(
    local: torch.Tensor,
    *,
    channels: int,
    group: dist.ProcessGroup,
) -> _PendingContractionChannelGather:
    world_size = dist.get_world_size(group)
    contiguous = local.contiguous()
    if world_size == 1:
        return _PendingContractionChannelGather(contiguous, None, channels)
    # Channel-major contraction buffers are [C_local, N, N] (optionally with
    # singleton prefixes).  NCCL can therefore write the rank-major channel
    # slabs directly into their final contiguous layout.  This avoids P
    # separate allocations and a full-size cat/copy without changing a single
    # arithmetic operation.
    if hasattr(dist, "all_gather_into_tensor") and all(
        size == 1 for size in contiguous.shape[:-3]
    ):
        output_shape = list(contiguous.shape)
        output_shape[-3] *= world_size
        gathered = torch.empty(
            output_shape,
            dtype=contiguous.dtype,
            device=contiguous.device,
        )
        work = dist.all_gather_into_tensor(
            gathered.reshape(-1),
            contiguous.reshape(-1),
            group=group,
            async_op=True,
        )
        return _PendingContractionChannelGather(gathered, work, channels)
    gathered_list = [torch.empty_like(contiguous) for _ in range(world_size)]
    dist.all_gather(gathered_list, contiguous, group=group)
    return _PendingContractionChannelGather(
        torch.cat(gathered_list, dim=-3),
        None,
        channels,
    )


def _gather_contraction_channels(
    local: torch.Tensor,
    *,
    channels: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    return _launch_gather_contraction_channels(
        local,
        channels=channels,
        group=group,
    ).wait()


class _PendingContractionRowRedistribution:
    def __init__(
        self,
        output: torch.Tensor,
        work: dist.Work | None,
        channels: int,
        retained: tuple[torch.Tensor, ...] = (),
    ) -> None:
        self.output = output
        self.work = work
        self.channels = channels
        self.retained = retained

    def wait(self) -> torch.Tensor:
        if self.work is not None:
            self.work.wait()
        self.retained = ()
        return self.output.narrow(-3, 0, self.channels)


def _use_prepacked_contraction_row_redistribution(
    *, spec: PairRowShardSpec
) -> bool:
    """Select the capacity path without changing contraction arithmetic."""

    setting = os.environ.get(
        "FOLDCP_LOW_MEMORY_ROW_REDISTRIBUTION", "auto"
    ).strip().lower()
    if setting not in {"0", "1", "auto"}:
        raise ValueError(
            "FOLDCP_LOW_MEMORY_ROW_REDISTRIBUTION must be '0', '1', or 'auto'"
        )
    return setting == "1" or (
        setting == "auto"
        and spec.original_size
        >= int(
            os.environ.get(
                "FOLDCP_LOW_MEMORY_ROW_REDISTRIBUTION_MIN_N",
                "2100",
            )
        )
    )


def _pack_contraction_channels_for_row_redistribution(
    local: torch.Tensor,
    *,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Materialize only the destination-major all-to-all send payload.

    The caller can release the source contraction before allocating the
    receive buffer.  The previous monolithic helper held source, send and
    receive simultaneously at the P4 capacity boundary.
    """

    world_size = dist.get_world_size(group)
    padded = local
    if local.shape[-2] < spec.padded_size:
        shape = list(local.shape)
        shape[-2] = spec.padded_size
        padded = local.new_zeros(shape)
        padded[..., : local.shape[-2], :].copy_(local)
    elif local.shape[-2] != spec.padded_size:
        raise ValueError("contraction row dimension does not match shard spec")
    local_channels = padded.shape[-3]
    return (
        padded.reshape(
            local_channels,
            world_size,
            spec.local_size,
            padded.shape[-1],
        )
        .permute(1, 0, 2, 3)
        .contiguous()
    )


def _launch_prepacked_contraction_row_redistribution(
    send: torch.Tensor,
    *,
    channels: int,
    group: dist.ProcessGroup,
) -> _PendingContractionRowRedistribution:
    """Launch exact all-to-all after the source contraction was released."""

    received = torch.empty_like(send)
    work = dist.all_to_all_single(
        received.reshape(-1),
        send.reshape(-1),
        group=group,
        async_op=True,
    )
    output = received.reshape(
        send.shape[0] * send.shape[1],
        send.shape[2],
        send.shape[3],
    )
    return _PendingContractionRowRedistribution(
        output,
        work,
        channels,
        (send,),
    )


def _redistribute_contraction_channels_to_rows_low_memory(
    padded: torch.Tensor,
    *,
    channels: int,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> _PendingContractionRowRedistribution:
    """Transpose channel ownership with one destination slab in flight.

    ``all_to_all_single`` requires complete contiguous send and receive
    tensors.  Near the capacity boundary those two copies overlap the source
    contraction and exhaust the device even though the final row-sharded
    result fits.  A deterministic peer schedule writes each received channel
    slab directly into its final location and bounds the only send staging
    allocation to 1/P of the source.
    """

    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    local_channels = padded.shape[-3]
    output = padded.new_empty(
        world_size * local_channels,
        spec.local_size,
        padded.shape[-1],
    )

    def global_peer(group_rank: int) -> int:
        resolver = getattr(dist, "get_global_rank", None)
        return group_rank if resolver is None else resolver(group, group_rank)

    for shift in range(world_size):
        destination = (rank + shift) % world_size
        source = (rank - shift) % world_size
        source_rows = padded.narrow(
            -2,
            destination * spec.local_size,
            spec.local_size,
        )
        received = output.narrow(
            -3,
            source * local_channels,
            local_channels,
        )
        if shift == 0:
            received.copy_(source_rows)
            continue
        budget = int(os.environ.get('FOLDCP_ROW_REDISTRIBUTION_CHUNK_BYTES', '0'))
        if budget < 0:
            raise ValueError('row redistribution chunk bytes must be nonnegative')
        plane_bytes = spec.local_size * padded.shape[-1] * padded.element_size()
        # Channel planes have contiguous final receive storage. Tiling them
        # changes transport only, not the contraction or any floating arithmetic.
        # One plane is the minimum staging unit if a requested budget is smaller.
        chunk = local_channels if budget == 0 else max(1, min(local_channels, budget // max(1, plane_bytes)))
        for first in range(0, local_channels, chunk):
            count = min(chunk, local_channels - first)
            sending = source_rows.narrow(-3, first, count).contiguous()
            receiving = received.narrow(-3, first, count)
            works = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, sending, global_peer(destination), group, shift),
                    dist.P2POp(dist.irecv, receiving, global_peer(source), group, shift),
                ]
            )
            for work in works:
                work.wait()
            # Both work handles must release their tensor owners before staging
            # the next channel tile. NCCL ordering is identical on every rank.
            del sending, receiving, works, work
    return _PendingContractionRowRedistribution(
        output,
        None,
        channels,
    )


def _launch_redistribute_contraction_channels_to_rows(
    local: torch.Tensor,
    *,
    channels: int,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> _PendingContractionRowRedistribution:
    """Transpose channel sharding into pair-row sharding with all-to-all.

    The old capacity path all-gathered ``[C/P, N, N]`` into a replicated
    ``[C, N, N]`` tensor and only then kept this rank's N/P rows.  That buffer
    is independent of P and was 13.26 GiB at N=2200.  All-to-all sends each
    channel owner's row slab directly to the rank that owns those rows, so the
    result is ``[C, N/P, N]`` without changing any projection, contraction, or
    accumulation arithmetic.
    """

    world_size = dist.get_world_size(group)
    if world_size == 1:
        rows = local.narrow(-2, spec.row_start, spec.valid_rows)
        if spec.valid_rows < spec.local_size:
            shape = list(rows.shape)
            shape[-2] = spec.local_size
            padded_rows = rows.new_zeros(shape)
            padded_rows[..., : spec.valid_rows, :].copy_(rows)
            rows = padded_rows
        return _PendingContractionRowRedistribution(rows, None, channels)

    # The production contraction has no non-trivial prefix dimensions.  Keep
    # a conservative fallback for direct callers with batched prefixes.
    if local.ndim != 3:
        gathered = _gather_contraction_channels(
            local,
            channels=channels,
            group=group,
        )
        rows = gathered.narrow(-2, spec.row_start, spec.valid_rows)
        if spec.valid_rows < spec.local_size:
            shape = list(rows.shape)
            shape[-2] = spec.local_size
            padded_rows = rows.new_zeros(shape)
            padded_rows[..., : spec.valid_rows, :].copy_(rows)
            rows = padded_rows
        return _PendingContractionRowRedistribution(rows, None, channels)

    padded = local
    if local.shape[-2] < spec.padded_size:
        shape = list(local.shape)
        shape[-2] = spec.padded_size
        padded = local.new_zeros(shape)
        padded[..., : local.shape[-2], :].copy_(local)
    elif local.shape[-2] != spec.padded_size:
        raise ValueError("contraction row dimension does not match shard spec")

    low_memory_setting = os.environ.get(
        "FOLDCP_LOW_MEMORY_ROW_REDISTRIBUTION", "auto"
    ).strip().lower()
    if low_memory_setting not in {"0", "1", "auto"}:
        raise ValueError(
            "FOLDCP_LOW_MEMORY_ROW_REDISTRIBUTION must be '0', '1', or 'auto'"
        )
    low_memory = low_memory_setting == "1" or (
        low_memory_setting == "auto"
        and spec.original_size
        >= int(
            os.environ.get(
                "FOLDCP_LOW_MEMORY_ROW_REDISTRIBUTION_MIN_N",
                "2100",
            )
        )
    )
    if low_memory:
        return _redistribute_contraction_channels_to_rows_low_memory(
            padded,
            channels=channels,
            spec=spec,
            group=group,
        )

    local_channels = padded.shape[-3]
    send = (
        padded.reshape(
            local_channels,
            world_size,
            spec.local_size,
            padded.shape[-1],
        )
        .permute(1, 0, 2, 3)
        .contiguous()
    )
    received = torch.empty_like(send)
    work = dist.all_to_all_single(
        received.reshape(-1),
        send.reshape(-1),
        group=group,
        async_op=True,
    )
    output = received.reshape(
        world_size * local_channels,
        spec.local_size,
        padded.shape[-1],
    )
    retained = (send,) if padded is local else (send, padded)
    return _PendingContractionRowRedistribution(
        output,
        work,
        channels,
        retained,
    )


class _ChannelShardedTriangleContraction(torch.autograd.Function):
    """Exact Triangle Multiplication contraction sharded over hidden channels."""

    @staticmethod
    def forward(
        ctx: Any,
        a: torch.Tensor,
        b: torch.Tensor,
        outgoing: bool,
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.outgoing = bool(outgoing)
        ctx.group = group
        ctx.save_for_backward(a, b)
        return _channel_sharded_triangle_contraction_raw(
            a,
            b,
            outgoing=ctx.outgoing,
            group=group,
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        a, b = ctx.saved_tensors
        world_size = dist.get_world_size(ctx.group)
        rank = dist.get_rank(ctx.group)
        a_mat, b_mat = _triangle_contraction_matrices(
            a,
            b,
            outgoing=ctx.outgoing,
        )
        grad_mat = None
        if os.environ.get("FOLDCP_TRITON_TRI_MUL_LAYOUT", "1") == "1":
            from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
                pair_layout_to_channel_major,
            )

            grad_mat = pair_layout_to_channel_major(
                grad_output,
                transpose_pair_axes=False,
            )
        if grad_mat is None:
            grad_mat = permute_final_dims(grad_output, (2, 0, 1))
        channels = a_mat.shape[-3]
        local_channels = (channels + world_size - 1) // world_size
        padded_channels = local_channels * world_size
        start = rank * local_channels
        a_padded = _pad_contraction_channels(a_mat, padded_channels)
        b_padded = _pad_contraction_channels(b_mat, padded_channels)
        grad_padded = _pad_contraction_channels(grad_mat, padded_channels)
        overlap_gather = (
            os.environ.get(
                "FOLDCP_OVERLAP_CHANNEL_GATHER",
                "1",
            )
            == "1"
        )

        if ctx.outgoing:
            # Reducing the hidden-channel batch changes dA by a few FP32 ULPs
            # on cuBLAS, while dB remains bytewise.  Keep only the sensitive
            # dA launch at the canonical full batch geometry.
            local_grad_b = torch.matmul(
                a_padded.narrow(-3, start, local_channels).transpose(-1, -2),
                grad_padded.narrow(-3, start, local_channels),
            )
            pending_grad_b = (
                _launch_gather_contraction_channels(
                    local_grad_b,
                    channels=channels,
                    group=ctx.group,
                )
                if overlap_gather
                else None
            )
            grad_a_mat = torch.matmul(grad_mat, b_mat.transpose(-1, -2))
            grad_b_mat = (
                pending_grad_b.wait()
                if pending_grad_b is not None
                else _gather_contraction_channels(
                    local_grad_b,
                    channels=channels,
                    group=ctx.group,
                )
            )
            grad_a = permute_final_dims(grad_a_mat, (1, 2, 0))
            grad_b = permute_final_dims(grad_b_mat, (2, 1, 0))
        else:
            # Incoming multiplication has the symmetric sensitivity: dA is
            # bytewise when channel-sharded, while dB keeps the full batch.
            local_grad_a = torch.matmul(
                grad_padded.narrow(-3, start, local_channels),
                b_padded.narrow(-3, start, local_channels).transpose(-1, -2),
            )
            pending_grad_a = (
                _launch_gather_contraction_channels(
                    local_grad_a,
                    channels=channels,
                    group=ctx.group,
                )
                if overlap_gather
                else None
            )
            grad_b_mat = torch.matmul(a_mat.transpose(-1, -2), grad_mat)
            grad_a_mat = (
                pending_grad_a.wait()
                if pending_grad_a is not None
                else _gather_contraction_channels(
                    local_grad_a,
                    channels=channels,
                    group=ctx.group,
                )
            )
            grad_a = permute_final_dims(grad_a_mat, (2, 1, 0))
            grad_b = permute_final_dims(grad_b_mat, (1, 2, 0))
        return grad_a, grad_b, None, None


def channel_sharded_triangle_contraction(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    outgoing: bool,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Run the experimental exact contraction for an active P>1 CP group."""

    return _ChannelShardedTriangleContraction.apply(a, b, outgoing, group)


class _ChannelShardedPrepackedTriangleContraction(torch.autograd.Function):
    """Exact channel-sharded contraction for prepacked channel-major inputs."""

    @staticmethod
    def forward(
        ctx: Any,
        a_matrix: torch.Tensor,
        b_matrix: torch.Tensor,
        outgoing: bool,
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.outgoing = bool(outgoing)
        ctx.group = group
        ctx.save_for_backward(a_matrix, b_matrix)
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        channels = a_matrix.shape[-3]
        local_channels = (channels + world_size - 1) // world_size
        padded_channels = local_channels * world_size
        start = rank * local_channels
        a_padded = _pad_contraction_channels(a_matrix, padded_channels)
        b_padded = _pad_contraction_channels(b_matrix, padded_channels)
        local_product = torch.matmul(
            a_padded.narrow(-3, start, local_channels),
            b_padded.narrow(-3, start, local_channels),
        )
        product = _gather_contraction_channels(
            local_product,
            channels=channels,
            group=group,
        )
        unpacked = None
        if os.environ.get("FOLDCP_TRITON_TRI_MUL_LAYOUT", "1") == "1":
            from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
                channel_major_to_pair_layout,
            )

            unpacked = channel_major_to_pair_layout(
                product,
                transpose_pair_axes=False,
            )
        return (
            unpacked if unpacked is not None else permute_final_dims(product, (1, 2, 0))
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        a_matrix, b_matrix = ctx.saved_tensors
        world_size = dist.get_world_size(ctx.group)
        rank = dist.get_rank(ctx.group)
        channels = a_matrix.shape[-3]
        local_channels = (channels + world_size - 1) // world_size
        padded_channels = local_channels * world_size
        start = rank * local_channels
        a_padded = _pad_contraction_channels(a_matrix, padded_channels)
        b_padded = _pad_contraction_channels(b_matrix, padded_channels)
        grad_matrix = None
        if os.environ.get("FOLDCP_TRITON_TRI_MUL_LAYOUT", "1") == "1":
            from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
                pair_layout_to_channel_major,
            )

            grad_matrix = pair_layout_to_channel_major(
                grad_output,
                transpose_pair_axes=False,
            )
        if grad_matrix is None:
            grad_matrix = permute_final_dims(grad_output, (2, 0, 1))
        grad_padded = _pad_contraction_channels(grad_matrix, padded_channels)
        overlap_gather = (
            os.environ.get(
                "FOLDCP_OVERLAP_CHANNEL_GATHER",
                "1",
            )
            == "1"
        )
        if ctx.outgoing:
            local_grad_b = torch.matmul(
                a_padded.narrow(-3, start, local_channels).transpose(-1, -2),
                grad_padded.narrow(-3, start, local_channels),
            )
            pending_grad_b = (
                _launch_gather_contraction_channels(
                    local_grad_b,
                    channels=channels,
                    group=ctx.group,
                )
                if overlap_gather
                else None
            )
            grad_a_matrix = torch.matmul(
                grad_matrix,
                b_matrix.transpose(-1, -2),
            )
            grad_b_matrix = (
                pending_grad_b.wait()
                if pending_grad_b is not None
                else _gather_contraction_channels(
                    local_grad_b,
                    channels=channels,
                    group=ctx.group,
                )
            )
        else:
            local_grad_a = torch.matmul(
                grad_padded.narrow(-3, start, local_channels),
                b_padded.narrow(-3, start, local_channels).transpose(-1, -2),
            )
            pending_grad_a = (
                _launch_gather_contraction_channels(
                    local_grad_a,
                    channels=channels,
                    group=ctx.group,
                )
                if overlap_gather
                else None
            )
            grad_b_matrix = torch.matmul(
                a_matrix.transpose(-1, -2),
                grad_matrix,
            )
            grad_a_matrix = (
                pending_grad_a.wait()
                if pending_grad_a is not None
                else _gather_contraction_channels(
                    local_grad_a,
                    channels=channels,
                    group=ctx.group,
                )
            )
        return grad_a_matrix, grad_b_matrix, None, None


def channel_sharded_prepacked_triangle_contraction(
    a_matrix: torch.Tensor,
    b_matrix: torch.Tensor,
    *,
    outgoing: bool,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    return _ChannelShardedPrepackedTriangleContraction.apply(
        a_matrix,
        b_matrix,
        outgoing,
        group,
    )


def _channel_sharded_triangle_forward(
    module: torch.nn.Module,
    z_local: torch.Tensor,
    mask_local: torch.Tensor | None,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
    *,
    trivial_mask: bool | None = None,
) -> torch.Tensor:
    """Shard only TriangleMul's independent hidden-channel GEMM batch.

    The serial contraction is a batch of ``C_hidden`` independent ``N x N``
    GEMMs. Assigning complete channels to ranks preserves the P=1 M/N/K
    launch geometry while reducing contraction work by approximately 1/P.
    Canonical full-shape projections are materialized one at a time and only
    the owned channel slab is retained, limiting the extra live memory.
    """

    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)

    debug_finite = os.environ.get("LIFERNEL_DEBUG_FINITE") == "1"

    def check_finite(stage: str, tensor: torch.Tensor) -> None:
        if not debug_finite or spec.original_size <= 2048:
            return
        flat = tensor.detach().reshape(-1)
        invalid = 0
        max_abs = 0.0
        # Never materialize a whole-tensor boolean index here.  Structural
        # token tensors can contain billions of elements and PyTorch's
        # boolean-index workspace alone can exceed an 80 GiB device.
        for start in range(0, flat.numel(), 8 * 1024 * 1024):
            chunk = flat[start : start + 8 * 1024 * 1024]
            finite = torch.isfinite(chunk)
            invalid += int((~finite).sum().item())
            if bool(finite.any()):
                chunk_max = float(
                    torch.where(finite, chunk.abs(), 0).max().item()
                )
                max_abs = max(max_abs, chunk_max)
        if invalid == 0 and max_abs <= 1.0e6:
            return
        failure = "non-finite" if invalid else "extreme finite"
        raise RuntimeError(
            f"OpenDDE-Kernel {failure} channel-sharded TriangleMul: "
            f"stage={stage}, direction="
            f"{'outgoing' if module._outgoing else 'incoming'}, "
            f"rank={rank}, count={invalid}, "
            f"max_abs_finite={max_abs}, shape={tuple(tensor.shape)}"
        )

    full_input = _gather_pair_rows_no_autograd(
        z_local,
        spec,
        group,
    )
    check_finite("full_input_after_gather", full_input)
    full_mask = None
    if mask_local is not None:
        full_mask = _gather_pair_mask_rows_no_autograd(
            mask_local,
            spec,
            group,
        )
    verify_contraction = (
        os.environ.get("FOLDCP_VERIFY_CHANNEL_SHARDED_TRI_MUL", "0") == "1"
    )
    z_norm = _large_tensor_safe_layer_norm(
        module.layer_norm_in,
        full_input,
        reuse_input=not verify_contraction,
    )
    check_finite("layer_norm_in", z_norm)
    # Production never replays the serial reference.  Once LayerNorm has
    # consumed the gathered pair tensor, retaining it across both projected
    # operands only extends a full N x N x C allocation to the contraction
    # high-water mark.  Large structural-token inference can otherwise miss
    # an owned projection by several GiB even though the tensor is dead.
    if not verify_contraction:
        del full_input
    gate_a_x, value_a_x, gate_b_x, value_b_x, output_gate_x = (
        _shared_autocast_linear_inputs(z_norm, 5)
    )
    channels = module.c_hidden
    local_channels = (channels + world_size - 1) // world_size
    padded_channels = local_channels * world_size
    channel_start = rank * local_channels

    # A full FP32 channel-major projection is the dominant large-N temporary.
    # Keep the accepted launch path for existing small/medium shapes and only
    # switch once that one allocation exceeds this explicit capacity budget.
    full_channel_major_bytes = (
        z_norm.numel() // z_norm.shape[-1]
    ) * channels * torch.empty((), dtype=torch.float32).element_size()
    owned_projection_threshold = int(
        os.environ.get(
            "FOLDCP_OWNED_CHANNEL_PROJECTION_THRESHOLD_BYTES",
            str(4 * 1024**3),
        )
    )
    use_owned_projection = (
        world_size > 1
        and full_channel_major_bytes > owned_projection_threshold
        and os.environ.get("FOLDCP_OWNED_CHANNEL_PROJECTION", "1") == "1"
    )
    if (
        os.environ.get("FOLDCP_REPORT_CAPACITY_DECISIONS", "0") == "1"
        and rank == 0
    ):
        print(
            "LIFERNEL_TRI_MUL_CAPACITY "
            f"n={spec.original_size} world={world_size} channels={channels} "
            f"z_norm_shape={tuple(z_norm.shape)} "
            f"full_channel_major_bytes={full_channel_major_bytes} "
            f"threshold={owned_projection_threshold} "
            f"owned={int(use_owned_projection)}",
            flush=True,
        )

    def owned_projection(
        *,
        a: bool,
        local_channel_offset: int = 0,
        channel_count: int | None = None,
    ) -> torch.Tensor:
        if channel_count is None:
            channel_count = local_channels
        projection_start = channel_start + local_channel_offset
        transpose_pair_axes = module._outgoing != a
        matrix = None
        fuse_exact_projection = (
            os.environ.get("FOLDCP_FUSE_EXACT_CHANNEL_PROJECTION", "1") == "1"
            and full_mask is not None
            and not full_mask.requires_grad
            and (
                _mask_is_all_ones(full_mask)
                if trivial_mask is None
                else trivial_mask
            )
        )
        if fuse_exact_projection:
            if a:
                linear_g = module.linear_a_g
                linear_p = module.linear_a_p
                gate_x = gate_a_x
                value_x = value_a_x
            else:
                linear_g = module.linear_b_g
                linear_p = module.linear_b_p
                gate_x = gate_b_x
                value_x = value_b_x
            if use_owned_projection:
                gate_logits = _linear_output_channel_slice(
                    linear_g,
                    gate_x,
                    start=projection_start,
                    count=channel_count,
                )
                projection = _linear_output_channel_slice(
                    linear_p,
                    value_x,
                    start=projection_start,
                    count=channel_count,
                )
            else:
                gate_logits = linear_g(gate_x)
                projection = linear_p(value_x)
            check_finite(
                f"{'a' if a else 'b'}_gate_logits",
                gate_logits,
            )
            check_finite(
                f"{'a' if a else 'b'}_value_projection",
                projection,
            )
            projection_boundary = (
                _GatedProjectionChannelMajor
                if os.environ.get(
                    "FOLDCP_FAST_BF16_CHANNEL_PROJECTION", "0"
                )
                == "1"
                else _GatedProductChannelMajor
            )
            matrix = projection_boundary.apply(
                gate_logits,
                projection,
                transpose_pair_axes,
            )
            del gate_logits, projection
        else:
            if a:
                linear_g = module.linear_a_g
                linear_p = module.linear_a_p
                gate_x = gate_a_x
                value_x = value_a_x
            else:
                linear_g = module.linear_b_g
                linear_p = module.linear_b_p
                gate_x = gate_b_x
                value_x = value_b_x
            if use_owned_projection:
                gate_logits = _linear_output_channel_slice(
                    linear_g,
                    gate_x,
                    start=projection_start,
                    count=channel_count,
                )
                projection = _linear_output_channel_slice(
                    linear_p,
                    value_x,
                    start=projection_start,
                    count=channel_count,
                )
            else:
                gate_logits = linear_g(gate_x)
                projection = linear_p(value_x)
            check_finite(
                f"{'a' if a else 'b'}_gate_logits",
                gate_logits,
            )
            check_finite(
                f"{'a' if a else 'b'}_value_projection",
                projection,
            )
            projected = gate_logits.sigmoid()
            if full_mask is not None:
                projected = full_mask.unsqueeze(-1) * projected
            projected = projected * projection
            check_finite(
                f"{'a' if a else 'b'}_gated_projection",
                projected,
            )
        if os.environ.get("FOLDCP_TRITON_TRI_MUL_LAYOUT", "1") == "1":
            from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
                pair_layout_to_channel_major,
            )

            if matrix is None:
                matrix = pair_layout_to_channel_major(
                    projected,
                    transpose_pair_axes=transpose_pair_axes,
                )
        if matrix is None:
            matrix = permute_final_dims(
                projected,
                (2, 1, 0) if transpose_pair_axes else (2, 0, 1),
            )
        if use_owned_projection:
            owned = matrix
        else:
            matrix = _pad_contraction_channels(matrix, padded_channels)
            owned = matrix.narrow(-3, channel_start, local_channels)
        return owned if owned.is_contiguous() else owned.contiguous()

    channel_wave = int(os.environ.get("FOLDCP_OWNED_CHANNEL_WAVE", "0"))
    use_channel_wave = (
        use_owned_projection
        and channel_wave > 0
        and channel_wave < local_channels
        and os.environ.get("FOLDCP_FAST_BF16_CHANNEL_PROJECTION", "0") == "1"
    )
    if use_channel_wave:
        # A and B channels are independent batches of N x N contractions.
        # Stream a bounded channel wave and write each result directly into
        # its final local-product slice.  The former whole-rank path retained
        # full A, full B and then a third product-sized tensor; structural-token
        # N~4k can exceed 80 GiB even at P=4.  This changes only lifetime and
        # launch grouping, not any channel's dot-product order.
        local_product = z_norm.new_empty(
            (
                *z_norm.shape[:-3],
                local_channels,
                spec.original_size,
                spec.original_size,
            )
        )
        for local_begin in range(0, local_channels, channel_wave):
            count = min(channel_wave, local_channels - local_begin)
            a_wave = owned_projection(
                a=True,
                local_channel_offset=local_begin,
                channel_count=count,
            )
            check_finite("projection_a", a_wave)
            b_wave = owned_projection(
                a=False,
                local_channel_offset=local_begin,
                channel_count=count,
            )
            check_finite("projection_b", b_wave)
            product_wave = torch.matmul(a_wave, b_wave)
            local_product.narrow(-3, local_begin, count).copy_(product_wave)
            del a_wave, b_wave, product_wave
    else:
        a_local = owned_projection(a=True)
        check_finite("projection_a", a_local)
        b_local = owned_projection(a=False)
        check_finite("projection_b", b_local)
    # The output transform is row independent.  Once the two contraction
    # inputs have been projected, retain only this rank's output-gate rows.
    # Large inference shapes otherwise keep the full N x N autocast input
    # alive and later materialize another full N x N x C gate immediately
    # before returning only 1/P of its rows.
    output_gate_local_x = (
        _local_pair_rows(output_gate_x, z_local, spec)
        if use_owned_projection
        else None
    )
    if use_owned_projection:
        del gate_a_x, value_a_x, gate_b_x, value_b_x, output_gate_x, z_norm
    if not use_channel_wave:
        local_product = torch.matmul(a_local, b_local)
    check_finite("local_product", local_product)
    canonical_product = None
    if verify_contraction:
        full_a = _gather_contraction_channels(
            a_local,
            channels=channels,
            group=group,
        )
        full_b = _gather_contraction_channels(
            b_local,
            channels=channels,
            group=group,
        )
        canonical_product = torch.matmul(full_a, full_b)
        del full_a, full_b
    if not use_channel_wave:
        del a_local, b_local
    overlap_gather = (
        os.environ.get(
            "FOLDCP_OVERLAP_CHANNEL_GATHER",
            "1",
        )
        == "1"
    )
    local_output = use_owned_projection and not verify_contraction
    pending_product = None
    if overlap_gather:
        if (
            local_output
            and _use_prepacked_contraction_row_redistribution(spec=spec)
            # The reshape/permute packing kernel selected by contiguous() has
            # a 32-bit indexing fast path.  Structural-token P2 crosses 2^31
            # elements around residue N=1500; use the peer-slab path below,
            # whose individual source/receive views remain safely bounded.
            and local_product.numel() <= torch.iinfo(torch.int32).max
        ):
            send_product = _pack_contraction_channels_for_row_redistribution(
                local_product,
                spec=spec,
                group=group,
            )
            # Release the source before allocating the equally large receive
            # buffer.  This cuts the transport high-water mark from three
            # contraction-sized tensors to two without changing any values.
            del local_product
            pending_product = _launch_prepacked_contraction_row_redistribution(
                send_product,
                channels=channels,
                group=group,
            )
        else:
            pending_product = (
                _launch_redistribute_contraction_channels_to_rows(
                    local_product,
                    channels=channels,
                    spec=spec,
                    group=group,
                )
                if local_output
                else _launch_gather_contraction_channels(
                    local_product,
                    channels=channels,
                    group=group,
                )
            )
            del local_product
        # Both launch helpers retain their own contiguous communication
        # payload.  Keeping the source contraction alive as well adds another
        # [C/P,N,N] FP32 allocation to the all-to-all high-water mark without
        # participating in either communication or the output transform.
    if local_output:
        # Verification alone needs the replicated input after projection.
        # Release it before the asynchronous product gather and local output
        # gate overlap reach their joint peak.
        del full_mask
    output_gate = None
    if overlap_gather:
        output_gate = module.linear_g(
            output_gate_local_x if local_output else output_gate_x
        )
        if not torch.is_grad_enabled() and not output_gate.requires_grad:
            output_gate.sigmoid_()
        else:
            output_gate = output_gate.sigmoid()
    if pending_product is not None:
        product = pending_product.wait()
    else:
        product = (
            _launch_redistribute_contraction_channels_to_rows(
                local_product,
                channels=channels,
                spec=spec,
                group=group,
            ).wait()
            if local_output
            else _gather_contraction_channels(
                local_product,
                channels=channels,
                group=group,
            )
        )
        del local_product
    check_finite("redistributed_product", product)
    # The capacity path is already row local: all-to-all transposes channel
    # ownership into row ownership without ever allocating the replicated
    # [C, N, N] tensor.
    if canonical_product is not None and not torch.equal(product, canonical_product):
        difference = (product - canonical_product).abs()
        raise RuntimeError(
            "channel-sharded TriangleMul contraction mismatch: "
            f"elements={int(torch.count_nonzero(difference).item())}, "
            f"max_abs={float(difference.max().item())}"
        )
    unpacked_product = None
    if (
        os.environ.get("FOLDCP_TRITON_TRI_MUL_LAYOUT", "1") == "1"
        # Triton's flattened offset fast path is 32-bit.  P2 structural-token
        # outputs can exceed 2^31 elements even though each communicated peer
        # slab is bounded; retain the zero-copy PyTorch permutation there.
        and product.numel() <= torch.iinfo(torch.int32).max
    ):
        from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
            channel_major_to_pair_layout,
        )

        unpacked_product = channel_major_to_pair_layout(
            product,
            transpose_pair_axes=False,
        )
    product = (
        unpacked_product
        if unpacked_product is not None
        else permute_final_dims(product, (1, 2, 0))
    )
    # ``product`` can exceed both the deployed CUDA LayerNorm kernel's
    # INT32 launch limit and the remaining device capacity at the expanded
    # structural-token sizes.  The normalization is independent over the
    # final channel dimension, so use the same chunked implementation as the
    # input normalization.  Forward-only inference owns this contraction
    # buffer and may safely normalize it in place, avoiding another full
    # local-row tensor (5.90 GiB at P2/N1800).
    product = _large_tensor_safe_layer_norm(
        module.layer_norm_out,
        product,
        reuse_input=True,
    )
    check_finite("layer_norm_out", product)
    if output_gate is None:
        output_gate = module.linear_g(
            output_gate_local_x if local_output else output_gate_x
        )
        if not torch.is_grad_enabled() and not output_gate.requires_grad:
            output_gate.sigmoid_()
        else:
            output_gate = output_gate.sigmoid()
    projected_elements = (
        product.numel() // int(product.shape[-1])
    ) * int(module.linear_z.weight.shape[0])
    projected_bytes = projected_elements * product.element_size()
    projection_stream_threshold = int(
        os.environ.get(
            "FOLDCP_OUTPUT_PROJECTION_STREAM_THRESHOLD_BYTES",
            str(2 * 1024**3),
        )
    )
    projection_chunk_bytes = int(
        os.environ.get(
            "FOLDCP_OUTPUT_PROJECTION_CHUNK_BYTES",
            str(256 * 1024**2),
        )
    )
    stream_output_projection = (
        not torch.is_grad_enabled()
        and not product.requires_grad
        and output_gate is not None
        and projection_stream_threshold > 0
        and projected_bytes >= projection_stream_threshold
    )
    if stream_output_projection:
        output_channels = int(output_gate.shape[-1])
        rows_per_chunk = max(
            1,
            projection_chunk_bytes
            // max(1, output_channels * output_gate.element_size()),
        )
        flat_product = product.reshape(-1, int(product.shape[-1]))
        flat_gate = output_gate.reshape(-1, output_channels)
        for row_start in range(0, int(flat_product.shape[0]), rows_per_chunk):
            row_stop = min(row_start + rows_per_chunk, int(flat_product.shape[0]))
            projected_chunk = module.linear_z(flat_product[row_start:row_stop])
            projected_chunk.mul_(flat_gate[row_start:row_stop])
            flat_gate[row_start:row_stop].copy_(projected_chunk)
        product = output_gate
        output_gate = None
    else:
        product = module.linear_z(product)
    check_finite("linear_z", product)
    # The gate has the same local-row shape as the projected product.  During
    # forward-only inference no backward consumer needs the ungated product,
    # so avoid allocating a third contraction-sized tensor at the capacity
    # boundary.  Preserve the functional multiply whenever autograd is on.
    if output_gate is not None:
        if not torch.is_grad_enabled() and not product.requires_grad:
            product.mul_(output_gate)
        else:
            product = product * output_gate
    check_finite("gated_output", product)
    if local_output and spec.valid_rows < spec.local_size:
        product[..., spec.valid_rows :, :, :].zero_()
    if verify_contraction:
        reference = module(
            full_input,
            mask=full_mask,
            inplace_safe=False,
            _add_with_inplace=False,
            triangle_multiplicative="torch",
        )
        if not torch.equal(product, reference):
            difference = (product - reference).abs()
            raise RuntimeError(
                "channel-sharded TriangleMul full forward mismatch: "
                f"direction={'outgoing' if module._outgoing else 'incoming'}, "
                f"elements={int(torch.count_nonzero(difference).item())}, "
                f"max_abs={float(difference.max().item())}"
            )
    return product if local_output else _local_pair_rows(product, z_local, spec)


def _triangle_attention_start_local_forward(
    module: torch.nn.Module,
    z_local: torch.Tensor,
    mask_local: torch.Tensor | None,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
    *,
    triangle_attention: str,
    chunk_size: int | None,
) -> torch.Tensor:
    """Compute local Q/K/V rows and gather only the narrow triangle bias."""

    if triangle_attention != "torch":
        raise ValueError("local Triangle Attention currently requires torch")
    if mask_local is None:
        mask_local = z_local.new_ones(z_local.shape[:-1])

    x_local = module.layer_norm(z_local)
    triangle_bias_local = permute_final_dims(
        module.linear(x_local),
        (2, 0, 1),
    )
    triangle_bias = _gather_rows_no_autograd(
        triangle_bias_local,
        row_dim=-2,
        original_size=spec.original_size,
        group=group,
    )
    triangle_bias = triangle_bias.unsqueeze(-4)

    skip_trivial_mask = (
        os.environ.get("FOLDCP_SKIP_TRIVIAL_MASK", "1") == "1"
        and not mask_local.requires_grad
        and _mask_is_all_ones(mask_local)
    )
    if skip_trivial_mask:
        biases = [triangle_bias]
    else:
        mask_bias = (module.inf * (mask_local - 1))[..., :, None, None, :]
        biases = [mask_bias, triangle_bias]

    chunk_size = _bound_triangle_attention_chunk_to_actual_shape(
        x_local,
        chunk_size,
        cp_size=dist.get_world_size(group),
        no_heads=int(triangle_bias.shape[-3]),
    )
    if chunk_size is not None:
        return _call_triangle_attention_chunk(
            module,
            x_local,
            biases,
            chunk_size,
            triangle_attention=triangle_attention,
        )
    return module.mha(
        q_x=x_local,
        kv_x=x_local,
        biases=biases,
        triangle_attention=triangle_attention,
    )


@cache
def _triangle_attention_chunk_accepts_inplace_safe(
    module_type: type,
) -> bool:
    """Cache the OpenDDE-version-specific ``_chunk`` call contract."""

    return "inplace_safe" in inspect.signature(module_type._chunk).parameters


def _call_triangle_attention_chunk(
    module: torch.nn.Module,
    x: torch.Tensor,
    biases: list[torch.Tensor],
    chunk_size: int,
    *,
    triangle_attention: str,
) -> torch.Tensor:
    """Call old and stage3-noCP TriangleAttention without hiding TypeError."""

    kwargs: dict[str, Any] = {"triangle_attention": triangle_attention}
    if _triangle_attention_chunk_accepts_inplace_safe(type(module)):
        kwargs["inplace_safe"] = False
    return module._chunk(x, biases, chunk_size, **kwargs)


@cache
def _triangle_multiplication_forward_parameters(
    module_type: type,
) -> frozenset[str]:
    """Cache the OpenDDE-version-specific TriangleMul call contract."""

    return frozenset(inspect.signature(module_type.forward).parameters)


def _call_triangle_multiplication_source(
    module: torch.nn.Module,
    z: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    triangle_multiplicative: str,
) -> torch.Tensor:
    """Call source TriangleMul once without exception-driven API probing."""

    parameters = _triangle_multiplication_forward_parameters(type(module))
    kwargs: dict[str, Any] = {"mask": mask}
    if "inplace_safe" in parameters:
        kwargs["inplace_safe"] = False
    if "_add_with_inplace" in parameters:
        kwargs["_add_with_inplace"] = False
    if "triangle_multiplicative" in parameters:
        kwargs["triangle_multiplicative"] = triangle_multiplicative
    return module(z, **kwargs)


def _bound_triangle_attention_chunk_to_actual_shape(
    x: torch.Tensor,
    chunk_size: int | None,
    *,
    cp_size: int,
    no_heads: int,
) -> int | None:
    """Limit a Torch-attention chunk using the tensor's *actual* score shape.

    OpenDDE chooses its inference chunk from the original token count.  Later
    structural-token refinement may expand the attention axis substantially,
    while retaining that earlier chunk.  The resulting softmax temporary is
    ``chunk * heads * N * N`` and can become the last multi-GiB allocation in
    an otherwise capacity-safe CP run.

    This guard does not change attention arithmetic or precision: it only
    partitions independent outer rows into smaller calls.  It is also a
    one-way bound, so already-safe small/medium shapes keep their requested
    chunk and performance path unchanged.
    """

    # The first proven need is the P8/N2200 expansion cell.  Keep all existing
    # P1/P2/P4 launch geometry byte-for-byte unchanged until an equally strict
    # same-N/P gate establishes a benefit there.
    if (
        cp_size < 8
        or os.environ.get("FOLDCP_P8_ATTENTION_CAPACITY", "1") != "1"
    ):
        return chunk_size

    requested = int(chunk_size) if chunk_size is not None else int(x.shape[-3])
    if requested <= 0:
        raise ValueError("triangle attention chunk_size must be positive")

    n_key = int(x.shape[-2])
    score_bytes = max(4, x.element_size())
    # P1/P2/P4 return above and therefore retain their established geometry.
    # At the validated P8 capacity boundary the surrounding ending-attention
    # state leaves less than one GiB free, so keep each score batch below
    # 512 MiB.  This is still GPU-only exact row chunking, not offload or
    # recomputation.
    default_budget = 512 * 1024**2
    budget_bytes = int(
        os.environ.get(
            "FOLDCP_TRIANGLE_ATTENTION_SCORE_BUDGET_BYTES",
            str(default_budget),
        )
    )
    if budget_bytes <= 0:
        raise ValueError(
            "FOLDCP_TRIANGLE_ATTENTION_SCORE_BUDGET_BYTES must be positive"
        )

    per_outer_row = max(1, no_heads * n_key * n_key * score_bytes)
    safe_chunk = max(1, budget_bytes // per_outer_row)
    # Stable power-of-two launch geometry avoids introducing a long tail of
    # arbitrary chunk sizes as N varies.
    safe_chunk = 1 << (safe_chunk.bit_length() - 1)
    bounded = min(requested, safe_chunk)
    if chunk_size is None and bounded >= int(x.shape[-3]):
        return None
    return bounded


def _attention_core_torch(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    biases: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Mirror the canonical torch attention core without the projections."""

    scores = torch.matmul(query, permute_final_dims(key, (1, 0)))
    for bias in biases:
        scores += bias
    if scores.dtype is torch.bfloat16:
        with torch.amp.autocast("cuda", enabled=False):
            probabilities = torch.nn.functional.softmax(scores, dim=-1)
    else:
        probabilities = torch.nn.functional.softmax(scores, dim=-1)
    return torch.matmul(probabilities, value)


def _attention_core_explicit_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    biases: tuple[torch.Tensor, ...],
    grad_output: torch.Tensor,
    differentiable_bias_indices: list[int],
    *,
    outer_dim: int,
    original_outer_size: int,
    global_outer_start: int,
) -> tuple[torch.Tensor, ...]:
    """Replay the native attention backward formulas in canonical layouts."""

    scores = torch.matmul(query, permute_final_dims(key, (1, 0)))
    for bias in biases:
        scores += bias
    if scores.dtype is torch.bfloat16:
        with torch.amp.autocast("cuda", enabled=False):
            probabilities = torch.nn.functional.softmax(scores, dim=-1)
    else:
        probabilities = torch.nn.functional.softmax(scores, dim=-1)
    grad_value = torch.matmul(
        permute_final_dims(probabilities, (1, 0)),
        grad_output,
    )
    grad_probabilities = torch.matmul(
        grad_output,
        permute_final_dims(value, (1, 0)),
    )
    softmax_backward = os.environ.get(
        "FOLDCP_EXPLICIT_SOFTMAX_BACKWARD",
        "aten",
    )
    if softmax_backward == "canonical":
        grad_scores = canonical_softmax_backward(
            grad_probabilities,
            probabilities,
            outer_dim=outer_dim,
            original_outer_size=original_outer_size,
            global_outer_start=global_outer_start,
        )
    elif softmax_backward == "aten":
        grad_scores = torch.ops.aten._softmax_backward_data.default(
            grad_probabilities,
            probabilities,
            -1,
            scores.dtype,
        )
    elif softmax_backward == "bf16":
        dot = (grad_probabilities * probabilities).sum(
            dim=-1,
            keepdim=True,
        )
        grad_scores = probabilities * (grad_probabilities - dot)
    elif softmax_backward == "fp32":
        grad_probabilities_fp32 = grad_probabilities.float()
        probabilities_fp32 = probabilities.float()
        dot = (grad_probabilities_fp32 * probabilities_fp32).sum(
            dim=-1,
            keepdim=True,
        )
        grad_scores = (probabilities_fp32 * (grad_probabilities_fp32 - dot)).to(
            dtype=scores.dtype
        )
    else:
        raise ValueError(
            "FOLDCP_EXPLICIT_SOFTMAX_BACKWARD must be canonical, aten, bf16, or fp32"
        )
    grad_query = torch.matmul(grad_scores, key).contiguous()
    grad_key = torch.matmul(
        permute_final_dims(grad_scores, (1, 0)),
        query,
    ).contiguous()
    grad_value = grad_value.contiguous()
    return (
        grad_query,
        grad_key,
        grad_value,
        *(grad_scores for _ in differentiable_bias_indices),
    )


def _verify_attention_backward_candidates(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    biases: tuple[torch.Tensor, ...],
    differentiable_bias_indices: list[int],
    grad_output: torch.Tensor,
    candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bias_candidates: list[torch.Tensor | None],
) -> None:
    """Compare a distributed attention backward against one full replay."""

    if os.environ.get("FOLDCP_VERIFY_ATTENTION_BACKWARD", "0") != "1":
        return
    with torch.enable_grad():
        query_ref = query.detach().requires_grad_(True)
        key_ref = key.detach().requires_grad_(True)
        value_ref = value.detach().requires_grad_(True)
        bias_refs = [bias.detach() for bias in biases]
        inputs = [query_ref, key_ref, value_ref]
        for bias_index in differentiable_bias_indices:
            bias_refs[bias_index].requires_grad_(True)
            inputs.append(bias_refs[bias_index])
        output_ref = _attention_core_torch(
            query_ref,
            key_ref,
            value_ref,
            tuple(bias_refs),
        )
        references = torch.autograd.grad(
            output_ref,
            tuple(inputs),
            grad_outputs=grad_output,
        )
    named_candidates = [
        ("query", candidates[0]),
        ("key", candidates[1]),
        ("value", candidates[2]),
    ]
    named_candidates.extend(
        (f"bias{bias_index}", bias_candidates[bias_index])
        for bias_index in differentiable_bias_indices
    )
    mismatches = []
    for (name, candidate), reference in zip(
        named_candidates,
        references,
        strict=True,
    ):
        assert candidate is not None
        if not torch.equal(candidate, reference):
            difference = (candidate - reference).abs()
            mismatches.append(
                f"tensor={name}, "
                f"elements={int(torch.count_nonzero(difference).item())}, "
                f"max_abs={float(difference.max().item())}, "
                f"candidate_stride={candidate.stride()}, "
                f"reference_stride={reference.stride()}"
            )
    if mismatches:
        raise RuntimeError(
            "distributed attention backward mismatch: " + "; ".join(mismatches)
        )


def _shard_attention_core_enabled(
    direction: str,
    *,
    auto_safe: bool,
) -> bool:
    """Select the outer-row attention core without weakening exactness.

    ``auto`` is the production default.  It enables the distributed core only
    when the launch geometry is inside the bytewise-validated contract.  The
    explicit ``0`` and ``1`` values remain useful for canonical fallback and
    diagnostic A/B runs respectively.
    """

    if direction not in {"forward", "backward"}:
        raise ValueError(f"Unknown attention core direction: {direction!r}")
    variable = f"FOLDCP_SHARD_ATTN_CORE_{direction.upper()}"
    configured = os.environ.get(variable, "auto")
    if configured not in ("auto", "0", "1"):
        raise ValueError(f"{variable} must be one of auto, 0 or 1")
    if configured == "auto":
        return auto_safe
    return configured == "1"


def _pad_outer_rows(
    tensor: torch.Tensor,
    *,
    outer_dim: int,
    local_size: int,
) -> torch.Tensor:
    """Pad a valid replay shard to the common collective row count."""

    missing = local_size - tensor.shape[outer_dim]
    if missing <= 0:
        return tensor.contiguous()
    shape = list(tensor.shape)
    shape[outer_dim] = missing
    return torch.cat((tensor, tensor.new_zeros(shape)), dim=outer_dim).contiguous()


def _narrow_attention_outer_rows(
    tensor: torch.Tensor,
    *,
    outer_dim: int,
    spec: PairRowShardSpec,
) -> torch.Tensor:
    """Select owned rows while allowing an empty shard beyond the real tail."""

    start = min(spec.row_start, tensor.shape[outer_dim])
    return tensor.narrow(outer_dim, start, spec.valid_rows)


def _gather_attention_outer_rows(
    local: torch.Tensor,
    *,
    outer_dim: int,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    local = _pad_outer_rows(
        local,
        outer_dim=outer_dim,
        local_size=spec.local_size,
    )
    return _gather_rows_no_autograd(
        local,
        row_dim=outer_dim,
        original_size=spec.original_size,
        group=group,
    )


def _transpose_reduce_attention_bias_gradient(
    local: torch.Tensor,
    bias: torch.Tensor,
    *,
    outer_dim: int,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Transpose dScore ownership before the canonical outer-row reduction.

    Each rank sends only the independent key-column slice owned by the
    destination rank.  The destination reconstructs the original full score
    layout with zeros outside its owned columns, so ``sum_to_size`` keeps the
    canonical launch geometry and accumulation order for every live output.
    Only the resulting O(N^2) bias-gradient shards are then all-gathered.
    """

    world_size = dist.get_world_size(group)
    group_rank = dist.get_rank(group)
    local_size = spec.local_size
    padded_size = local_size * world_size
    local = _pad_outer_rows(
        local,
        outer_dim=outer_dim,
        local_size=local_size,
    )
    if local.shape[-1] < padded_size:
        padding_shape = list(local.shape)
        padding_shape[-1] = padded_size - local.shape[-1]
        local = torch.cat((local, local.new_zeros(padding_shape)), dim=-1)

    use_triton_layout = os.environ.get("FOLDCP_TRITON_ATTN_LAYOUT", "1") == "1"
    send = (
        pack_last_dim_for_all_to_all(
            local,
            world_size=world_size,
            local_width=local_size,
        )
        if use_triton_layout
        else None
    )
    if send is None:
        send = torch.stack(local.split(local_size, dim=-1), dim=0).contiguous()
    # The packed buffer owns every value needed by the layout exchange. The
    # caller transfers its last reference before entering this function, so
    # dropping ``local`` here prevents the O(N^3/P) dScore shard from
    # overlapping send, receive and canonical-layout allocations.
    local_shape = tuple(local.shape)
    del local
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    del send

    permutation = (
        *range(1, outer_dim + 1),
        0,
        outer_dim + 1,
        *range(outer_dim + 2, received.ndim),
    )
    ordered = received.permute(permutation)
    owned_shape = list(local_shape)
    owned_shape[outer_dim] *= world_size
    owned_shape[-1] = local_size
    owned = ordered.reshape(owned_shape).narrow(
        outer_dim,
        0,
        spec.original_size,
    )

    canonical_shape = list(local_shape)
    canonical_shape[outer_dim] = spec.original_size
    canonical_shape[-1] = spec.original_size
    # Only the owned output columns are observed after the reduction.  Leave
    # the other columns uninitialized instead of writing O(N^3) zeros; sum
    # reductions are independent for every output element.
    canonical_layout = received.new_empty(canonical_shape)
    key_start = group_rank * local_size
    valid_keys = max(
        0,
        min(local_size, spec.original_size - key_start),
    )
    scattered = use_triton_layout and scatter_received_bias_columns(
        received,
        canonical_layout,
        outer_dim=outer_dim,
        original_size=spec.original_size,
        local_width=local_size,
        destination_rank=group_rank,
    )
    if valid_keys and not scattered:
        canonical_layout[..., key_start : key_start + valid_keys].copy_(
            owned[..., :valid_keys]
        )
    # The canonical reduction only reads ``canonical_layout``. Release the
    # O(N^3/P) routing buffers before it allocates its reduction workspace;
    # the CUDA caching allocator preserves stream ordering for the preceding
    # scatter/copy.
    del owned, ordered, received
    reduced = canonical_layout.sum_to_size(bias.shape)
    local_reduced = reduced[..., key_start : key_start + valid_keys]
    if valid_keys < local_size:
        padding_shape = list(local_reduced.shape)
        padding_shape[-1] = local_size - valid_keys
        local_reduced = torch.cat(
            (local_reduced, local_reduced.new_zeros(padding_shape)),
            dim=-1,
        )
    return _gather_rows_no_autograd(
        local_reduced,
        row_dim=-1,
        original_size=spec.original_size,
        group=group,
    )


def _canonical_attention_reduction_chunks(
    outer_rows: int,
    row_elements: int,
    element_size: int = 1,
) -> tuple[tuple[int, int], ...]:
    """Mirror TensorIterator's recursive 32-bit indexing split by rows.

    ``can_use_32bit_indexing`` constrains both the logical element count and
    every operand's *byte* offset.  The old approximation checked only
    elements, which happened to produce the right four 256-row BF16 chunks at
    N=1024 but only two chunks at ragged N=1001, where PyTorch actually emits
    four.  That changed the shared FP32 accumulation-buffer update order and
    caused the sparse independent-launch parity failures.
    """

    int32_max = 2**31 - 1

    def fits_32bit(length: int) -> bool:
        elements = length * row_elements
        # A contiguous operand spanning ``elements`` values has a final byte
        # offset of ``elements * element_size - element_size``. TensorIterator
        # starts its max-offset accounting at one.
        max_byte_offset = elements * element_size - element_size + 1
        return elements <= int32_max and max_byte_offset <= int32_max

    pending = [(0, outer_rows)]
    chunks: list[tuple[int, int]] = []
    while pending:
        start, length = pending.pop()
        if fits_32bit(length):
            chunks.append((start, start + length))
            continue
        left = length // 2
        # Stack the right half first so processing remains in global row order.
        pending.append((start + left, length - left))
        pending.append((start, left))
    return tuple(chunks)


def _sharded_pair_core_launch_is_safe(
    *,
    original_size: int,
    batch_elements: int,
    no_heads: int,
    element_size: int,
) -> bool:
    """Return whether the validated four-chunk sharded launch contract holds.

    Above this real 32-bit-index topology boundary, both Triangle Attention's
    local core backward and Triangle Multiplication's owner-Ring projections
    can select P-dependent CUDA launch shapes.  Use one layout-derived gate
    for both operators until their fixed canonical chunk-owner kernels cover
    the larger topology.  This deliberately avoids an N-specific threshold.
    """

    row_elements = batch_elements * no_heads * original_size * original_size
    max_chunks = int(os.environ.get("FOLDCP_MAX_SHARDED_PAIR_CORE_CHUNKS", "4"))
    if max_chunks < 1:
        raise ValueError("FOLDCP_MAX_SHARDED_PAIR_CORE_CHUNKS must be positive")
    return (
        len(
            _canonical_attention_reduction_chunks(
                original_size,
                row_elements,
                element_size,
            )
        )
        <= max_chunks
    )


def _sharded_pair_core_launch_is_stable(
    *,
    local_size: int,
    original_size: int,
    batch_elements: int,
    no_heads: int,
) -> bool:
    """Reject launch geometries that are too small for bytewise CP replay.

    Tiny ragged shards can select different GEMM/reduction kernels on P=1 and
    P>1 even though the mathematical operation is unchanged.  Express the
    production boundary in terms of the actual local launch geometry rather
    than a sequence-length allowlist.  Explicit environment value ``1`` still
    permits diagnostic runs outside this auto-selection contract.
    """

    local_core_elements = (
        local_size * batch_elements * no_heads * original_size * original_size
    )
    min_local_rows = int(os.environ.get("FOLDCP_MIN_SHARDED_PAIR_CORE_ROWS", "64"))
    min_core_elements = int(
        os.environ.get("FOLDCP_MIN_SHARDED_PAIR_CORE_ELEMENTS", str(2**24))
    )
    if min_local_rows < 1 or min_core_elements < 1:
        raise ValueError("Fold-CP sharded-pair launch minima must be positive")
    return local_size >= min_local_rows and local_core_elements >= min_core_elements


def _attention_core_auto_safe(
    module: torch.nn.Module,
    full_input: torch.Tensor,
    spec: PairRowShardSpec,
    *,
    direction: str,
) -> bool:
    """Return the exact production contract for an attention core replay."""

    batch_elements = 1
    for size in full_input.shape[:-3]:
        batch_elements *= size
    no_heads = getattr(module, "no_heads", module.mha.no_heads)
    if not _sharded_pair_core_launch_is_stable(
        local_size=spec.local_size,
        original_size=spec.original_size,
        batch_elements=batch_elements,
        no_heads=no_heads,
    ):
        return False
    # Forward owns independent outer rows and remains exact across arbitrary
    # TensorIterator chunk counts. Backward uses the lower-overhead local path
    # inside its validated boundary and fixed global-chunk replay above it.
    if direction == "forward":
        return True
    if _sharded_pair_core_launch_is_safe(
        original_size=spec.original_size,
        batch_elements=batch_elements,
        no_heads=no_heads,
        element_size=_active_compute_element_size(full_input),
    ):
        return True
    chunk_mode = os.environ.get("FOLDCP_CANONICAL_CHUNK_ATTN_BACKWARD", "auto")
    if chunk_mode not in {"auto", "0", "1"}:
        raise ValueError("FOLDCP_CANONICAL_CHUNK_ATTN_BACKWARD must be auto, 0, or 1.")
    return chunk_mode != "0"


def _active_compute_element_size(tensor: torch.Tensor) -> int:
    """Return the element size used by the current CUDA autocast launch."""

    dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else tensor.dtype
    )
    return torch.empty((), dtype=dtype).element_size()


def _local_triangle_attention_start_forward_enabled(
    tensor: torch.Tensor,
) -> bool:
    """Use the row-local forward only where its launch is bytewise stable.

    FP32 projections are bytewise invariant to the shorter owned-row launch
    used by the local path. BF16 GEMMs are not: changing the launch extent can
    select a different reduction tree. Keep BF16 on the canonical full-shape
    path while making the verified FP32 optimization automatic. An explicit
    0/1 remains available for A/B diagnostics.
    """

    mode = os.environ.get("FOLDCP_LOCAL_TRI_ATTN_START_FORWARD", "auto")
    if mode not in {"auto", "0", "1"}:
        raise ValueError("FOLDCP_LOCAL_TRI_ATTN_START_FORWARD must be auto, 0, or 1.")
    if mode != "auto":
        return mode == "1"
    return tensor.dtype == torch.float32 and not torch.is_autocast_enabled("cuda")


def _attention_reduction_row_elements(
    local: torch.Tensor,
    outer_dim: int,
) -> int:
    """Return elements per outer row, including for an empty final shard."""

    outer_dim = outer_dim if outer_dim >= 0 else local.ndim + outer_dim
    row_elements = 1
    for dimension, size in enumerate(local.shape):
        if dimension != outer_dim:
            row_elements *= size
    return row_elements


def _use_chunk_owner_attention_bias_gradient(
    local: torch.Tensor,
    *,
    outer_dim: int,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> bool:
    """Select exact chunk-owner reduction at its measured break-even."""

    mode = os.environ.get("FOLDCP_CHUNK_OWNER_ATTN_BIAS_GRAD", "auto")
    if mode not in {"auto", "0", "1"}:
        raise ValueError("FOLDCP_CHUNK_OWNER_ATTN_BIAS_GRAD must be auto, 0, or 1.")
    world_size = dist.get_world_size(group)
    enabled = world_size == 2 if mode == "auto" else mode == "1"
    if not enabled:
        return False
    if world_size != 2:
        return False
    row_elements = _attention_reduction_row_elements(local, outer_dim)
    return (
        len(
            _canonical_attention_reduction_chunks(
                spec.original_size,
                row_elements,
                local.element_size(),
            )
        )
        > 1
    )


def _use_aligned_chunk_owner_attention_bias_gradient(
    local: torch.Tensor,
    *,
    outer_dim: int,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> bool:
    """Select exact distributed canonical-chunk reduction for P >= 3."""

    mode = os.environ.get(
        "FOLDCP_ALIGNED_CHUNK_OWNER_ATTN_BIAS_GRAD",
        "auto",
    )
    if mode not in {"auto", "0", "1"}:
        raise ValueError(
            "FOLDCP_ALIGNED_CHUNK_OWNER_ATTN_BIAS_GRAD must be auto, 0, or 1."
        )
    if mode == "0":
        return False
    world_size = dist.get_world_size(group)
    enabled = world_size >= 3 if mode == "auto" else mode == "1"
    if not enabled or world_size < 3:
        return False
    row_elements = _attention_reduction_row_elements(local, outer_dim)
    chunks = _canonical_attention_reduction_chunks(
        spec.original_size,
        row_elements,
        local.element_size(),
    )
    return len(chunks) > 1


def _use_transpose_attention_bias_gradient(group: dist.ProcessGroup) -> bool:
    """Use exact column-owner reduction once P amortizes layout routing."""

    mode = os.environ.get("FOLDCP_TRANSPOSE_ATTN_BIAS_GRAD", "auto")
    if mode == "auto":
        return dist.get_world_size(group) >= 3
    if mode not in {"0", "1"}:
        raise ValueError("FOLDCP_TRANSPOSE_ATTN_BIAS_GRAD must be auto, 0, or 1.")
    return mode == "1"


def _chunk_owner_reduce_attention_bias_gradient(
    local: torch.Tensor,
    bias: torch.Tensor,
    *,
    outer_dim: int,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Reduce two-rank dScore chunks with the canonical CUDA update order."""

    world_size = dist.get_world_size(group)
    if world_size != 2:
        raise ValueError("chunk-owner attention reduction currently requires P=2")
    rank = dist.get_rank(group)
    row_elements = _attention_reduction_row_elements(local, outer_dim)
    chunks = _canonical_attention_reduction_chunks(
        spec.original_size,
        row_elements,
        local.element_size(),
    )
    if len(chunks) == 1:
        expanded_grad = _gather_attention_outer_rows(
            local,
            outer_dim=outer_dim,
            spec=spec,
            group=group,
        )
        return expanded_grad.sum_to_size(bias.shape)
    partial_shape = list(local.shape)
    partial_shape[outer_dim] = 1
    partials = local.new_zeros(
        (len(chunks), *partial_shape),
        dtype=torch.float32,
    )
    shard_start = spec.row_start
    shard_end = shard_start + spec.valid_rows

    for chunk_index, (chunk_start, chunk_end) in enumerate(chunks):
        participants = tuple(
            source_rank
            for source_rank in range(world_size)
            if max(chunk_start, source_rank * spec.local_size)
            < min(
                chunk_end,
                min(
                    spec.original_size,
                    (source_rank + 1) * spec.local_size,
                ),
            )
        )
        owner = participants[0]
        local_start = max(chunk_start, shard_start)
        local_end = min(chunk_end, shard_end)
        local_rows = max(0, local_end - local_start)
        local_piece = (
            local.narrow(outer_dim, local_start - shard_start, local_rows).contiguous()
            if local_rows
            else local.new_empty(0)
        )
        if len(participants) == 1:
            if rank == owner:
                partials[chunk_index].copy_(
                    local_piece.sum(
                        dim=outer_dim,
                        keepdim=True,
                        dtype=torch.float32,
                    )
                )
            continue

        input_splits = [0] * world_size
        input_splits[owner] = local_piece.numel()
        output_splits = [0] * world_size
        if rank == owner:
            for source_rank in participants:
                source_start = max(chunk_start, source_rank * spec.local_size)
                source_end = min(
                    chunk_end,
                    min(
                        spec.original_size,
                        (source_rank + 1) * spec.local_size,
                    ),
                )
                output_splits[source_rank] = (source_end - source_start) * row_elements
        received = local.new_empty(sum(output_splits))
        dist.all_to_all_single(
            received,
            local_piece.reshape(-1),
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
        )
        if rank == owner:
            chunk_shape = list(local.shape)
            chunk_shape[outer_dim] = chunk_end - chunk_start
            canonical_chunk = received.reshape(chunk_shape)
            partials[chunk_index].copy_(
                canonical_chunk.sum(
                    dim=outer_dim,
                    keepdim=True,
                    dtype=torch.float32,
                )
            )
    dist.all_reduce(partials, op=dist.ReduceOp.SUM, group=group)
    # Reduce.cuh reuses one shared FP32 accumulation buffer. Replay its global
    # sub-iterator order instead of using a compact, tree-reduced ``sum``.
    reduced = partials[0].clone()
    for chunk_index in range(1, len(chunks)):
        reduced.add_(partials[chunk_index])
    return reduced.to(dtype=local.dtype).sum_to_size(bias.shape)


def _aligned_chunk_owner_reduce_attention_bias_gradient(
    local: torch.Tensor,
    bias: torch.Tensor,
    *,
    outer_dim: int,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Stream canonical chunks to CP owners and replay their exact reductions.

    The previous aligned implementation routed every chunk owned by a rank in
    one ``all_to_all_single``.  For the P4/crop768 Stage2 training shape that
    required a second 19.57 GiB dScore-sized receive buffer while the local
    dScore was still live.  Route one canonical TensorIterator chunk at a time
    instead.  The owner still reconstructs contiguous global rows and performs
    exactly one FP32 reduction per canonical chunk; broadcasting and replaying
    those partials in global order preserves the established numerical order.

    Peak routing storage is therefore one canonical chunk rather than the
    complete owner span.  TensorIterator's 32-bit indexing boundary caps that
    chunk at roughly 2 GiB and normally much less for the large pair shapes.
    """

    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    row_elements = _attention_reduction_row_elements(local, outer_dim)
    chunks = _canonical_attention_reduction_chunks(
        spec.original_size,
        row_elements,
        local.element_size(),
    )
    if len(chunks) <= 1:
        raise ValueError("distributed chunk-owner reduction requires K > 1")

    shard_start = spec.row_start
    shard_end = shard_start + spec.valid_rows
    local_dtype = local.dtype
    partial_shape = list(local.shape)
    partial_shape[outer_dim] = 1
    reduced = None
    for chunk_start, chunk_end in chunks:
        local_start = max(chunk_start, shard_start)
        local_end = min(chunk_end, shard_end)
        local_rows = max(0, local_end - local_start)
        local_piece = (
            local.narrow(outer_dim, local_start - shard_start, local_rows).contiguous()
            if local_rows
            else local.new_empty(0)
        )
        participants = tuple(
            source_rank
            for source_rank in range(world_size)
            if max(chunk_start, source_rank * spec.local_size)
            < min(
                chunk_end,
                min(
                    spec.original_size,
                    (source_rank + 1) * spec.local_size,
                ),
            )
        )
        if not participants:
            raise RuntimeError("canonical Attention chunk has no CP owner")
        # Ownership follows the data rather than a separately balanced chunk
        # schedule.  Global replay order is established by the loop and the
        # broadcast, so moving a complete chunk to another rank buys no
        # numerical or load-balancing benefit.  Choosing the first contiguous
        # shard that contains the chunk makes aligned chunks communication
        # free and limits routing to the rare shard-boundary chunk.
        owner = participants[0]
        partial = local.new_empty(partial_shape, dtype=torch.float32)
        # At aligned shapes (for example P4/crop768: 192 local rows and
        # 12-row canonical chunks), every canonical chunk is already wholly
        # resident on its assigned owner.  Sending a 1.22 GiB chunk from a
        # rank back to itself both wastes bandwidth and can make NCCL request
        # scratch storage at the memory high-water mark.  Reduce the local
        # view directly and communicate only the much smaller FP32 partial.
        if len(participants) == 1:
            if rank == owner:
                partial.copy_(
                    local_piece.sum(
                        dim=outer_dim,
                        keepdim=True,
                        dtype=torch.float32,
                    )
                )
            del local_piece
            owner_global_rank = dist.get_global_rank(group, owner)
            dist.broadcast(partial, src=owner_global_rank, group=group)
            if reduced is None:
                reduced = partial.clone()
            else:
                reduced.add_(partial)
            del partial
            continue

        # A canonical chunk can straddle a CP boundary at ragged shapes.  Do
        # not reconstruct its GiB-scale raw dScore on one rank at the model's
        # memory high-water mark.  Each source reduces its contiguous rows,
        # then every rank replays those source partials in increasing global
        # row order.  Only the O(N^2) FP32 partial crosses the wire.
        partial = None
        for source_rank in participants:
            source_partial = local.new_empty(partial_shape, dtype=torch.float32)
            if rank == source_rank:
                source_partial.copy_(
                    local_piece.sum(
                        dim=outer_dim,
                        keepdim=True,
                        dtype=torch.float32,
                    )
                )
            source_global_rank = dist.get_global_rank(group, source_rank)
            dist.broadcast(source_partial, src=source_global_rank, group=group)
            if partial is None:
                partial = source_partial.clone()
            else:
                partial.add_(source_partial)
            del source_partial
        del local_piece
        assert partial is not None
        if reduced is None:
            reduced = partial.clone()
        else:
            reduced.add_(partial)
        del partial
    assert reduced is not None
    return reduced.to(dtype=local_dtype).sum_to_size(bias.shape)


def _canonical_chunk_attention_backward_enabled(
    *,
    query: torch.Tensor,
    outer_dim: int,
    spec: PairRowShardSpec,
) -> bool:
    """Select fixed global-chunk replay above the local-backward boundary."""

    mode = os.environ.get("FOLDCP_CANONICAL_CHUNK_ATTN_BACKWARD", "auto")
    if mode not in {"auto", "0", "1"}:
        raise ValueError("FOLDCP_CANONICAL_CHUNK_ATTN_BACKWARD must be auto, 0, or 1.")
    if mode != "auto":
        return mode == "1"
    score_shape = (*query.shape[:-1], query.shape[-2])
    row_elements = 1
    for dimension, size in enumerate(score_shape):
        if dimension != outer_dim:
            row_elements *= size
    chunks = _canonical_attention_reduction_chunks(
        spec.original_size,
        row_elements,
        query.element_size(),
    )
    max_local_chunks = int(os.environ.get("FOLDCP_MAX_SHARDED_PAIR_CORE_CHUNKS", "4"))
    return len(chunks) > max_local_chunks


def _gather_owned_attention_gradient(
    owned: torch.Tensor,
    reference: torch.Tensor,
    *,
    outer_dim: int,
    owner_spans: list[tuple[int, int]],
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Reconstruct a canonical gradient from disjoint owner spans by copy."""

    world_size = dist.get_world_size(group)
    owned_rows = owned.shape[outer_dim]
    max_owned_rows = max(end - start for start, end in owner_spans)
    padded_shape = list(owned.shape)
    padded_shape[outer_dim] = max_owned_rows
    padded = owned.new_empty(padded_shape)
    if owned_rows:
        padded.narrow(outer_dim, 0, owned_rows).copy_(owned)
    if owned_rows < max_owned_rows:
        padded.narrow(
            outer_dim,
            owned_rows,
            max_owned_rows - owned_rows,
        ).zero_()
    gathered_flat = padded.new_empty(world_size, padded.numel())
    if hasattr(dist, "all_gather_into_tensor"):
        dist.all_gather_into_tensor(
            gathered_flat,
            padded.contiguous().reshape(-1),
            group=group,
        )
    else:
        gathered = [torch.empty_like(padded) for _ in range(world_size)]
        dist.all_gather(gathered, padded.contiguous(), group=group)
        for owner, tensor in enumerate(gathered):
            gathered_flat[owner].copy_(tensor.reshape(-1))
    # ``empty_like`` canonicalizes dense transposed Q/K/V layouts. Their
    # values remain equal, but the following projection backward then sees a
    # different stride and may select another cuBLAS launch. Recreate the P=1
    # strided gradient contract exactly.
    canonical = torch.empty_strided(
        reference.shape,
        reference.stride(),
        dtype=reference.dtype,
        device=reference.device,
    )
    for owner, (start, end) in enumerate(owner_spans):
        rows = end - start
        if rows:
            canonical.narrow(outer_dim, start, rows).copy_(
                gathered_flat[owner].view(padded_shape).narrow(outer_dim, 0, rows)
            )
    return canonical


def _canonical_chunk_attention_core_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    biases: tuple[torch.Tensor, ...],
    differentiable_bias_indices: list[int],
    grad_output: torch.Tensor,
    *,
    outer_dim: int,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor | None]]:
    """Replay attention backward with P-independent canonical chunk launches.

    PyTorch splits the full score reduction into 32-bit-indexable global row
    chunks.  A padded 1xP row shard can cross those boundaries, selecting a
    different CUDA launch once N grows past the four-chunk topology.  Assign
    the original global chunks directly to CP ranks instead. Every live Q/K/V
    gradient element has one owner, while bias partials are accumulated in the
    same global chunk order as the P=1 reduction.
    """

    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    score_shape = (*query.shape[:-1], key.shape[-2])
    row_elements = 1
    for dimension, size in enumerate(score_shape):
        if dimension != outer_dim:
            row_elements *= size
    chunks = _canonical_attention_reduction_chunks(
        spec.original_size,
        row_elements,
        query.element_size(),
    )
    if len(chunks) <= 1:
        raise ValueError("canonical chunk attention backward requires K > 1")

    chunks_per_rank = [len(chunks) // world_size] * world_size
    for owner in range(len(chunks) % world_size):
        chunks_per_rank[owner] += 1
    chunk_offsets = [0]
    for count in chunks_per_rank:
        chunk_offsets.append(chunk_offsets[-1] + count)

    owner_spans = []
    for owner in range(world_size):
        owner_first = chunk_offsets[owner]
        owner_last = chunk_offsets[owner + 1]
        if owner_first == owner_last:
            owner_spans.append((0, 0))
        else:
            owner_spans.append((chunks[owner_first][0], chunks[owner_last - 1][1]))
    owned_start, owned_end = owner_spans[rank]

    def owned_gradient(tensor: torch.Tensor) -> torch.Tensor:
        shape = list(tensor.shape)
        shape[outer_dim] = owned_end - owned_start
        return tensor.new_empty(shape)

    query_grad_owned = owned_gradient(query)
    key_grad_owned = owned_gradient(key)
    value_grad_owned = owned_gradient(value)
    partial_shape = list(score_shape)
    partial_shape[outer_dim] = 1
    bias_partials = {
        bias_index: query.new_zeros(
            (len(chunks), *partial_shape),
            dtype=torch.float32,
        )
        for bias_index in differentiable_bias_indices
    }

    first_chunk = chunk_offsets[rank]
    last_chunk = chunk_offsets[rank + 1]
    verify_dprob = (
        os.environ.get("FOLDCP_VERIFY_ATTENTION_DPROB", "0") == "1"
        and os.environ.get("FOLDCP_EXPLICIT_ATTN_BACKWARD", "0") == "1"
    )
    full_grad_probabilities = None
    if verify_dprob:
        full_grad_probabilities = torch.matmul(
            grad_output,
            permute_final_dims(value, (1, 0)),
        )
    verify_probabilities = (
        os.environ.get("FOLDCP_VERIFY_ATTENTION_PROBABILITIES", "0") == "1"
        and os.environ.get("FOLDCP_EXPLICIT_ATTN_BACKWARD", "0") == "1"
    )
    full_probabilities = None
    if verify_probabilities:
        full_scores = torch.matmul(query, permute_final_dims(key, (1, 0)))
        for bias in biases:
            full_scores += bias
        if full_scores.dtype is torch.bfloat16:
            with torch.amp.autocast("cuda", enabled=False):
                full_probabilities = torch.nn.functional.softmax(
                    full_scores,
                    dim=-1,
                )
        else:
            full_probabilities = torch.nn.functional.softmax(
                full_scores,
                dim=-1,
            )
        del full_scores
    verify_softmax = (
        os.environ.get("FOLDCP_VERIFY_ATTENTION_SOFTMAX", "0") == "1"
        and os.environ.get("FOLDCP_EXPLICIT_ATTN_BACKWARD", "0") == "1"
    )
    full_grad_scores = None
    if verify_softmax:
        if full_probabilities is None:
            full_scores = torch.matmul(query, permute_final_dims(key, (1, 0)))
            for bias in biases:
                full_scores += bias
            if full_scores.dtype is torch.bfloat16:
                with torch.amp.autocast("cuda", enabled=False):
                    full_probabilities = torch.nn.functional.softmax(
                        full_scores,
                        dim=-1,
                    )
            else:
                full_probabilities = torch.nn.functional.softmax(
                    full_scores,
                    dim=-1,
                )
            del full_scores
        if full_grad_probabilities is None:
            full_grad_probabilities = torch.matmul(
                grad_output,
                permute_final_dims(value, (1, 0)),
            )
        full_grad_scores = torch.ops.aten._softmax_backward_data.default(
            full_grad_probabilities,
            full_probabilities,
            -1,
            query.dtype,
        )
    for chunk_index in range(first_chunk, last_chunk):
        chunk_start, chunk_end = chunks[chunk_index]
        chunk_size = chunk_end - chunk_start
        if os.environ.get("FOLDCP_EXPLICIT_ATTN_BACKWARD", "0") == "1":
            chunk_query = query.narrow(outer_dim, chunk_start, chunk_size)
            chunk_key = key.narrow(outer_dim, chunk_start, chunk_size)
            chunk_value = value.narrow(outer_dim, chunk_start, chunk_size)
            chunk_biases = [
                bias.expand(score_shape).narrow(
                    outer_dim,
                    chunk_start,
                    chunk_size,
                )
                for bias in biases
            ]
            chunk_gradients = _attention_core_explicit_backward(
                chunk_query,
                chunk_key,
                chunk_value,
                tuple(chunk_biases),
                grad_output.narrow(outer_dim, chunk_start, chunk_size),
                differentiable_bias_indices,
                outer_dim=outer_dim,
                original_outer_size=spec.original_size,
                global_outer_start=chunk_start,
            )
            if verify_softmax:
                assert full_grad_scores is not None
                reference_grad_scores = full_grad_scores.narrow(
                    outer_dim,
                    chunk_start,
                    chunk_size,
                )
                chunk_grad_scores = chunk_gradients[3]
                if not torch.equal(chunk_grad_scores, reference_grad_scores):
                    difference = (chunk_grad_scores - reference_grad_scores).abs()
                    raise RuntimeError(
                        "distributed attention softmax backward mismatch: "
                        f"elements={int(torch.count_nonzero(difference).item())}, "
                        f"max_abs={float(difference.max().item())}, "
                        f"chunk_start={chunk_start}, chunk_size={chunk_size}"
                    )
            if verify_probabilities:
                chunk_scores = torch.matmul(
                    chunk_query,
                    permute_final_dims(chunk_key, (1, 0)),
                )
                for bias in chunk_biases:
                    chunk_scores += bias
                if chunk_scores.dtype is torch.bfloat16:
                    with torch.amp.autocast("cuda", enabled=False):
                        chunk_probabilities = torch.nn.functional.softmax(
                            chunk_scores,
                            dim=-1,
                        )
                else:
                    chunk_probabilities = torch.nn.functional.softmax(
                        chunk_scores,
                        dim=-1,
                    )
                assert full_probabilities is not None
                reference_probabilities = full_probabilities.narrow(
                    outer_dim,
                    chunk_start,
                    chunk_size,
                )
                if not torch.equal(
                    chunk_probabilities,
                    reference_probabilities,
                ):
                    difference = (chunk_probabilities - reference_probabilities).abs()
                    raise RuntimeError(
                        "distributed attention probabilities mismatch: "
                        f"elements={int(torch.count_nonzero(difference).item())}, "
                        f"max_abs={float(difference.max().item())}"
                    )
            if verify_dprob:
                chunk_grad_probabilities = torch.matmul(
                    grad_output.narrow(outer_dim, chunk_start, chunk_size),
                    permute_final_dims(chunk_value, (1, 0)),
                )
                assert full_grad_probabilities is not None
                reference_grad_probabilities = full_grad_probabilities.narrow(
                    outer_dim,
                    chunk_start,
                    chunk_size,
                )
                if not torch.equal(
                    chunk_grad_probabilities,
                    reference_grad_probabilities,
                ):
                    difference = (
                        chunk_grad_probabilities - reference_grad_probabilities
                    ).abs()
                    raise RuntimeError(
                        "distributed attention dP mismatch: "
                        f"elements={int(torch.count_nonzero(difference).item())}, "
                        f"max_abs={float(difference.max().item())}"
                    )
        else:
            with torch.enable_grad():
                chunk_query = (
                    query.narrow(outer_dim, chunk_start, chunk_size)
                    .detach()
                    .requires_grad_(True)
                )
                chunk_key = (
                    key.narrow(outer_dim, chunk_start, chunk_size)
                    .detach()
                    .requires_grad_(True)
                )
                chunk_value = (
                    value.narrow(outer_dim, chunk_start, chunk_size)
                    .detach()
                    .requires_grad_(True)
                )
                chunk_biases = [
                    bias.expand(score_shape)
                    .narrow(outer_dim, chunk_start, chunk_size)
                    .detach()
                    for bias in biases
                ]
                gradient_inputs = [chunk_query, chunk_key, chunk_value]
                for bias_index in differentiable_bias_indices:
                    chunk_biases[bias_index].requires_grad_(True)
                    gradient_inputs.append(chunk_biases[bias_index])
                chunk_output = _attention_core_torch(
                    chunk_query,
                    chunk_key,
                    chunk_value,
                    tuple(chunk_biases),
                )
                chunk_gradients = torch.autograd.grad(
                    chunk_output,
                    tuple(gradient_inputs),
                    grad_outputs=grad_output.narrow(
                        outer_dim,
                        chunk_start,
                        chunk_size,
                    ),
                )
        owned_offset = chunk_start - owned_start
        query_grad_owned.narrow(outer_dim, owned_offset, chunk_size).copy_(
            chunk_gradients[0]
        )
        key_grad_owned.narrow(outer_dim, owned_offset, chunk_size).copy_(
            chunk_gradients[1]
        )
        value_grad_owned.narrow(outer_dim, owned_offset, chunk_size).copy_(
            chunk_gradients[2]
        )
        for gradient_index, bias_index in enumerate(differentiable_bias_indices):
            bias_partials[bias_index][chunk_index].copy_(
                chunk_gradients[3 + gradient_index].sum(
                    dim=outer_dim,
                    keepdim=True,
                    dtype=torch.float32,
                )
            )

    query_grad = _gather_owned_attention_gradient(
        query_grad_owned,
        query,
        outer_dim=outer_dim,
        owner_spans=owner_spans,
        group=group,
    )
    key_grad = _gather_owned_attention_gradient(
        key_grad_owned,
        key,
        outer_dim=outer_dim,
        owner_spans=owner_spans,
        group=group,
    )
    value_grad = _gather_owned_attention_gradient(
        value_grad_owned,
        value,
        outer_dim=outer_dim,
        owner_spans=owner_spans,
        group=group,
    )

    bias_grads: list[torch.Tensor | None] = [None, None]
    for bias_index in differentiable_bias_indices:
        partials = bias_partials[bias_index]
        dist.all_reduce(partials, op=dist.ReduceOp.SUM, group=group)
        reduced = partials[0].clone()
        for chunk_index in range(1, len(chunks)):
            reduced.add_(partials[chunk_index])
        bias_grads[bias_index] = reduced.to(dtype=query.dtype).sum_to_size(
            biases[bias_index].shape
        )
    _verify_attention_backward_candidates(
        query,
        key,
        value,
        biases,
        differentiable_bias_indices,
        grad_output,
        (query_grad, key_grad, value_grad),
        bias_grads,
    )
    return query_grad, key_grad, value_grad, bias_grads


class _ExactOuterShardedAttentionCore(torch.autograd.Function):
    """Shard only the independent outer rows of canonical torch attention.

    Q/K/V projections and their parameter-gradient reductions stay outside
    this function at the original full launch geometry.  The only broadcast
    reduction inside the core is the triangle-bias gradient; reconstructing
    its complete per-outer-row score gradient before ``sum_to_size`` keeps the
    same global reduction geometry as the unsharded PyTorch graph.
    """

    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        bias0: torch.Tensor,
        bias1: torch.Tensor,
        bias_count: int,
        spec: PairRowShardSpec,
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.bias_count = int(bias_count)
        ctx.spec = spec
        ctx.group = group
        ctx.save_for_backward(query, key, value, bias0, bias1)

        outer_dim = query.ndim - 4
        ctx.outer_dim = outer_dim
        score_shape = (*query.shape[:-1], key.shape[-2])
        local_query = _narrow_attention_outer_rows(
            query, outer_dim=outer_dim, spec=spec
        )
        local_key = _narrow_attention_outer_rows(key, outer_dim=outer_dim, spec=spec)
        local_value = _narrow_attention_outer_rows(
            value, outer_dim=outer_dim, spec=spec
        )
        biases = (bias0,) if ctx.bias_count == 1 else (bias0, bias1)
        local_biases = tuple(
            _narrow_attention_outer_rows(
                bias.expand(score_shape), outer_dim=outer_dim, spec=spec
            )
            for bias in biases
        )
        head_dim = query.ndim - 3
        head_chunk = int(os.environ.get("FOLDCP_ATTN_HEAD_FORWARD_CHUNK", "0"))
        shard_heads = 0 < head_chunk < query.shape[head_dim]
        if shard_heads:
            local_output = local_value.new_empty(
                (*local_query.shape[:-1], local_value.shape[-1])
            )
            for head in range(0, query.shape[head_dim], head_chunk):
                width = min(head_chunk, query.shape[head_dim] - head)
                head_output = _attention_core_torch(
                    local_query.narrow(head_dim, head, width),
                    local_key.narrow(head_dim, head, width),
                    local_value.narrow(head_dim, head, width),
                    tuple(
                        bias.narrow(head_dim, head, width)
                        for bias in local_biases
                    ),
                )
                local_output.narrow(head_dim, head, width).copy_(head_output)
        else:
            local_output = _attention_core_torch(
                local_query,
                local_key,
                local_value,
                local_biases,
            )
        return _gather_attention_outer_rows(
            local_output,
            outer_dim=outer_dim,
            spec=spec,
            group=group,
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        query, key, value, bias0, bias1 = ctx.saved_tensors
        outer_dim = ctx.outer_dim
        score_shape = (*query.shape[:-1], key.shape[-2])
        biases = (bias0,) if ctx.bias_count == 1 else (bias0, bias1)
        differentiable_bias_indices = [
            index for index in range(len(biases)) if ctx.needs_input_grad[3 + index]
        ]

        if _canonical_chunk_attention_backward_enabled(
            query=query,
            outer_dim=outer_dim,
            spec=ctx.spec,
        ):
            query_grad, key_grad, value_grad, bias_grads = (
                _canonical_chunk_attention_core_backward(
                    query,
                    key,
                    value,
                    biases,
                    differentiable_bias_indices,
                    grad_output,
                    outer_dim=outer_dim,
                    spec=ctx.spec,
                    group=ctx.group,
                )
            )
            return (
                query_grad,
                key_grad,
                value_grad,
                bias_grads[0],
                bias_grads[1],
                None,
                None,
                None,
            )

        local_query_source = _narrow_attention_outer_rows(
            query, outer_dim=outer_dim, spec=ctx.spec
        )
        local_key_source = _narrow_attention_outer_rows(
            key, outer_dim=outer_dim, spec=ctx.spec
        )
        local_value_source = _narrow_attention_outer_rows(
            value, outer_dim=outer_dim, spec=ctx.spec
        )
        local_bias_sources = tuple(
            _narrow_attention_outer_rows(
                bias.expand(score_shape), outer_dim=outer_dim, spec=ctx.spec
            )
            for bias in biases
        )
        local_grad_output = _narrow_attention_outer_rows(
            grad_output, outer_dim=outer_dim, spec=ctx.spec
        )
        head_dim = query.ndim - 3
        explicit_head_chunk = os.environ.get("FOLDCP_ATTN_HEAD_BACKWARD_CHUNK")
        explicit_outer_chunk = os.environ.get("FOLDCP_ATTN_OUTER_BACKWARD_CHUNK")
        if explicit_head_chunk is None and explicit_outer_chunk is None:
            # Exact Torch replay creates several FP32 score/probability-sized
            # temporaries.  The factor 16 is the measured upper envelope per
            # score element on the Stage2 path.  Keep a full replay only when
            # that working set is small enough to amortize autograd launches;
            # otherwise use the crop544/crop768 capacity-gated geometry.
            full_replay_limit = int(
                os.environ.get(
                    "FOLDCP_ATTN_FULL_BACKWARD_REPLAY_MAX_BYTES",
                    str(2 * 1024**3),
                )
            )
            head_chunk, outer_chunk = attention_backward_replay_chunks(
                local_outer=local_query_source.shape[outer_dim],
                heads=query.shape[head_dim],
                queries=query.shape[-2],
                keys=key.shape[-2],
                full_replay_limit=full_replay_limit,
            )
        else:
            head_chunk = int(explicit_head_chunk or "0")
            outer_chunk = int(explicit_outer_chunk or "0")
        shard_heads = 0 < head_chunk < query.shape[head_dim]
        shard_outer = 0 < outer_chunk < local_query_source.shape[outer_dim]
        if shard_heads or shard_outer:
            gradient_buffers = [
                local_query_source.new_empty(local_query_source.shape),
                local_key_source.new_empty(local_key_source.shape),
                local_value_source.new_empty(local_value_source.shape),
                *(
                    local_bias_sources[bias_index].new_empty(
                        local_bias_sources[bias_index].shape
                    )
                    for bias_index in differentiable_bias_indices
                ),
            ]
            head_step = head_chunk if shard_heads else query.shape[head_dim]
            outer_step = (
                outer_chunk
                if shard_outer
                else local_query_source.shape[outer_dim]
            )
            for outer_start in range(
                0, local_query_source.shape[outer_dim], outer_step
            ):
                outer_width = min(
                    outer_step,
                    local_query_source.shape[outer_dim] - outer_start,
                )
                outer_query = local_query_source.narrow(
                    outer_dim, outer_start, outer_width
                )
                outer_key = local_key_source.narrow(
                    outer_dim, outer_start, outer_width
                )
                outer_value = local_value_source.narrow(
                    outer_dim, outer_start, outer_width
                )
                outer_biases = [
                    bias.narrow(outer_dim, outer_start, outer_width)
                    for bias in local_bias_sources
                ]
                outer_grad_output = local_grad_output.narrow(
                    outer_dim, outer_start, outer_width
                )
                for head in range(0, query.shape[head_dim], head_step):
                    width = min(head_step, query.shape[head_dim] - head)
                    with torch.enable_grad():
                        local_query = (
                            outer_query.narrow(head_dim, head, width)
                            .detach()
                            .requires_grad_(True)
                        )
                        local_key = (
                            outer_key.narrow(head_dim, head, width)
                            .detach()
                            .requires_grad_(True)
                        )
                        local_value = (
                            outer_value.narrow(head_dim, head, width)
                            .detach()
                            .requires_grad_(True)
                        )
                        local_biases = [
                            bias.narrow(head_dim, head, width).detach()
                            for bias in outer_biases
                        ]
                        gradient_inputs = [local_query, local_key, local_value]
                        for bias_index in differentiable_bias_indices:
                            local_biases[bias_index].requires_grad_(True)
                            gradient_inputs.append(local_biases[bias_index])
                        local_output = _attention_core_torch(
                            local_query,
                            local_key,
                            local_value,
                            tuple(local_biases),
                        )
                        head_gradients = torch.autograd.grad(
                            local_output,
                            tuple(gradient_inputs),
                            grad_outputs=outer_grad_output.narrow(
                                head_dim, head, width
                            ),
                        )
                    for buffer, gradient in zip(
                        gradient_buffers,
                        head_gradients,
                        strict=True,
                    ):
                        buffer.narrow(
                            outer_dim, outer_start, outer_width
                        ).narrow(head_dim, head, width).copy_(gradient)
            gradients: list[torch.Tensor | None] = list(gradient_buffers)
        else:
            with torch.enable_grad():
                local_query = local_query_source.detach().requires_grad_(True)
                local_key = local_key_source.detach().requires_grad_(True)
                local_value = local_value_source.detach().requires_grad_(True)
                local_biases = [bias.detach() for bias in local_bias_sources]
                gradient_inputs = [local_query, local_key, local_value]
                for bias_index in differentiable_bias_indices:
                    local_biases[bias_index].requires_grad_(True)
                    gradient_inputs.append(local_biases[bias_index])
                local_output = _attention_core_torch(
                    local_query,
                    local_key,
                    local_value,
                    tuple(local_biases),
                )
                gradients = list(
                    torch.autograd.grad(
                        local_output,
                        tuple(gradient_inputs),
                        grad_outputs=local_grad_output,
                    )
                )

        local_query_gradient = gradients[0]
        gradients[0] = None
        assert local_query_gradient is not None
        local_key_gradient = gradients[1]
        gradients[1] = None
        assert local_key_gradient is not None
        local_value_gradient = gradients[2]
        gradients[2] = None
        assert local_value_gradient is not None
        query_grad = _gather_attention_outer_rows(
            local_query_gradient,
            outer_dim=outer_dim,
            spec=ctx.spec,
            group=ctx.group,
        )
        key_grad = _gather_attention_outer_rows(
            local_key_gradient,
            outer_dim=outer_dim,
            spec=ctx.spec,
            group=ctx.group,
        )
        value_grad = _gather_attention_outer_rows(
            local_value_gradient,
            outer_dim=outer_dim,
            spec=ctx.spec,
            group=ctx.group,
        )
        del local_query_gradient, local_key_gradient, local_value_gradient
        bias_grads: list[torch.Tensor | None] = [None, None]
        for gradient_index, bias_index in enumerate(differentiable_bias_indices):
            bias = biases[bias_index]
            local_bias_gradient = gradients[3 + gradient_index]
            gradients[3 + gradient_index] = None
            assert local_bias_gradient is not None
            if _use_aligned_chunk_owner_attention_bias_gradient(
                local_bias_gradient,
                outer_dim=outer_dim,
                spec=ctx.spec,
                group=ctx.group,
            ):
                gradient_holder = [local_bias_gradient]
                local_bias_gradient = None
                bias_grads[bias_index] = (
                    _aligned_chunk_owner_reduce_attention_bias_gradient(
                        gradient_holder.pop(),
                        bias,
                        outer_dim=outer_dim,
                        spec=ctx.spec,
                        group=ctx.group,
                    )
                )
            elif _use_chunk_owner_attention_bias_gradient(
                local_bias_gradient,
                outer_dim=outer_dim,
                spec=ctx.spec,
                group=ctx.group,
            ):
                bias_grads[bias_index] = _chunk_owner_reduce_attention_bias_gradient(
                    local_bias_gradient,
                    bias,
                    outer_dim=outer_dim,
                    spec=ctx.spec,
                    group=ctx.group,
                )
            elif _use_transpose_attention_bias_gradient(ctx.group):
                # Transfer ownership so the transpose path can release the
                # large local dScore immediately after packing it.
                gradient_holder = [local_bias_gradient]
                local_bias_gradient = None
                bias_grads[bias_index] = _transpose_reduce_attention_bias_gradient(
                    gradient_holder.pop(),
                    bias,
                    outer_dim=outer_dim,
                    spec=ctx.spec,
                    group=ctx.group,
                )
            else:
                expanded_grad = _gather_attention_outer_rows(
                    local_bias_gradient,
                    outer_dim=outer_dim,
                    spec=ctx.spec,
                    group=ctx.group,
                )
                bias_grads[bias_index] = expanded_grad.sum_to_size(bias.shape)
            del local_bias_gradient
        _verify_attention_backward_candidates(
            query,
            key,
            value,
            biases,
            differentiable_bias_indices,
            grad_output,
            (query_grad, key_grad, value_grad),
            bias_grads,
        )
        return (
            query_grad,
            key_grad,
            value_grad,
            bias_grads[0],
            bias_grads[1],
            None,
            None,
            None,
        )


def _triangle_attention_with_outer_sharded_core(
    module: torch.nn.Module,
    full_input: torch.Tensor,
    full_mask: torch.Tensor | None,
    *,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
    trivial_mask: bool | None = None,
) -> torch.Tensor:
    """Replay Triangle Attention with only its outer-row core sharded."""

    if full_mask is None:
        full_mask = full_input.new_ones(full_input.shape[:-1])
    x = module.layer_norm(full_input)
    bias_x, q_x, k_x, v_x, gate_x = _shared_autocast_linear_inputs(x, 5)
    triangle_bias = permute_final_dims(
        module.linear(bias_x),
        (2, 0, 1),
    ).unsqueeze(-4)
    skip_trivial_mask = (
        os.environ.get("FOLDCP_SKIP_TRIVIAL_MASK", "1") == "1"
        and not full_mask.requires_grad
        and (_mask_is_all_ones(full_mask) if trivial_mask is None else trivial_mask)
    )
    if skip_trivial_mask:
        biases = (triangle_bias,)
    else:
        mask_bias = (module.inf * (full_mask - 1))[..., :, None, None, :]
        biases = (mask_bias, triangle_bias)

    q = module.mha.linear_q(q_x)
    k = module.mha.linear_k(k_x)
    v = module.mha.linear_v(v_x)
    q = q.view(q.shape[:-1] + (module.mha.no_heads, -1)).transpose(-2, -3)
    k = k.view(k.shape[:-1] + (module.mha.no_heads, -1)).transpose(-2, -3)
    v = v.view(v.shape[:-1] + (module.mha.no_heads, -1)).transpose(-2, -3)
    q /= math.sqrt(module.mha.c_hidden)
    empty_bias = triangle_bias.new_empty(0)
    output = _ExactOuterShardedAttentionCore.apply(
        q,
        k,
        v,
        biases[0],
        biases[1] if len(biases) == 2 else empty_bias,
        len(biases),
        spec,
        group,
    )
    output = output.transpose(-2, -3)
    return module.mha._wrap_up(output, gate_x)


def _shard_parameter_grads_enabled(
    world_size: int,
    parameters: tuple[torch.Tensor, ...],
) -> bool:
    """Return whether exact parameter-gradient work should be CP-sharded."""

    return (
        os.environ.get("FOLDCP_SHARD_PARAMETER_GRADS", "1") == "1"
        and world_size > 1
        and bool(parameters)
        and all(parameter.dtype == parameters[0].dtype for parameter in parameters)
    )


def _canonical_or_cp_sharded_grads(
    full_output: torch.Tensor,
    full_input: torch.Tensor,
    parameters: tuple[torch.Tensor, ...],
    full_grad: torch.Tensor,
    group: dist.ProcessGroup,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Compute canonical dgrad and optionally shard parameter wgrad work.

    The CP path assigns each parameter to one rank, computes its
    canonical full-shape gradient there, and sums a flat buffer across CP.
    Since every non-owner contributes an exact zero, the reduction does not
    alter the owner's floating-point value. Set
    ``FOLDCP_SHARD_PARAMETER_GRADS=0`` only for an A/B fallback.
    """

    world_size = dist.get_world_size(group)
    if not _shard_parameter_grads_enabled(world_size, parameters):
        gradients = torch.autograd.grad(
            full_output,
            (full_input, *parameters),
            grad_outputs=full_grad,
        )
        return gradients[0], tuple(gradients[1:])

    rank = dist.get_rank(group)
    owned_indices = tuple(
        index for index in range(len(parameters)) if index % world_size == rank
    )
    owned_parameters = tuple(parameters[index] for index in owned_indices)
    gradients = torch.autograd.grad(
        full_output,
        (full_input, *owned_parameters),
        grad_outputs=full_grad,
    )
    input_gradient = gradients[0]
    flat = torch.zeros(
        sum(parameter.numel() for parameter in parameters),
        dtype=parameters[0].dtype,
        device=parameters[0].device,
    )
    offsets = []
    offset = 0
    for parameter in parameters:
        offsets.append(offset)
        offset += parameter.numel()
    for index, gradient in zip(owned_indices, gradients[1:]):
        start = offsets[index]
        flat.narrow(0, start, gradient.numel()).copy_(gradient.reshape(-1))
    dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
    parameter_gradients = tuple(
        flat.narrow(0, offsets[index], parameter.numel()).view_as(parameter)
        for index, parameter in enumerate(parameters)
    )
    return input_gradient, parameter_gradients


def _exact_owner_ring_training_default(
    group: dist.ProcessGroup,
    *,
    spec: PairRowShardSpec,
    tensor: torch.Tensor,
) -> bool:
    """Select owner-Ring only inside its validated exact launch topology."""

    configured = os.environ.get("FOLDCP_EXACT_OWNER_RING_TRAINING", "auto")
    if configured not in ("auto", "0", "1"):
        raise ValueError("FOLDCP_EXACT_OWNER_RING_TRAINING must be one of auto, 0 or 1")
    if configured != "auto":
        return configured == "1"
    batch_elements = 1
    for size in tensor.shape[:-3]:
        batch_elements *= size
    return (
        dist.get_world_size(group) >= 3
        # Wide production channels can select a different BF16 GEMM launch on
        # small P=4 row shards even when the generic TensorIterator gate is
        # stable. Small inputs are communication-bound anyway; keep their
        # automatic path canonical and reserve Ring training for the verified
        # large-N regime.
        and spec.original_size >= 800
        and _sharded_pair_core_launch_is_stable(
            local_size=spec.local_size,
            original_size=spec.original_size,
            batch_elements=batch_elements,
            no_heads=4,
        )
        and _sharded_pair_core_launch_is_safe(
            original_size=spec.original_size,
            batch_elements=batch_elements,
            no_heads=4,
            element_size=_active_compute_element_size(tensor),
        )
    )


def _exact_local_trimul_training_default(
    group: dist.ProcessGroup,
    *,
    spec: PairRowShardSpec,
    tensor: torch.Tensor,
) -> bool:
    """Select exact row-local TriMul even when K-slab Ring is unsafe."""

    configured = os.environ.get("FOLDCP_EXACT_LOCAL_TRI_MUL_TRAINING", "auto")
    if configured not in ("auto", "0", "1"):
        raise ValueError(
            "FOLDCP_EXACT_LOCAL_TRI_MUL_TRAINING must be one of auto, 0 or 1"
        )
    if configured != "auto":
        return configured == "1"
    batch_elements = 1
    for size in tensor.shape[:-3]:
        batch_elements *= size
    return (
        dist.get_world_size(group) > 1
        and spec.original_size >= 800
        and _sharded_pair_core_launch_is_stable(
            local_size=spec.local_size,
            original_size=spec.original_size,
            batch_elements=batch_elements,
            no_heads=4,
        )
    )


def _exact_ring_trimul_contraction_default(
    group: dist.ProcessGroup,
    *,
    spec: PairRowShardSpec,
    tensor: torch.Tensor,
) -> bool:
    """Shard only the canonical full-K TriMul contraction by default.

    The old owner-Ring policy used one safety gate for three independent
    choices: projection launch geometry, the O(N^3) contraction, and output
    post-processing.  Above the four-chunk TensorIterator boundary the local
    projection/post-processing launches are not bytewise stable, but the Ring
    contraction remains exact because every owned output is still produced by
    one full-K GEMM.  Keep canonical launches around it and shard just that
    contraction for every stable production-sized row shard.
    """

    configured = os.environ.get("FOLDCP_EXACT_RING_TRI_MUL_CONTRACTION", "auto")
    if configured not in ("auto", "0", "1"):
        raise ValueError(
            "FOLDCP_EXACT_RING_TRI_MUL_CONTRACTION must be one of auto, 0 or 1"
        )
    if configured != "auto":
        return configured == "1"
    batch_elements = 1
    for size in tensor.shape[:-3]:
        batch_elements *= size
    return (
        dist.get_world_size(group) > 1
        and spec.original_size >= 800
        and _sharded_pair_core_launch_is_stable(
            local_size=spec.local_size,
            original_size=spec.original_size,
            batch_elements=batch_elements,
            no_heads=4,
        )
    )


def _foldcp_env_flag(name: str, default: bool) -> bool:
    configured = os.environ.get(name)
    if configured is None:
        return default
    if configured not in ("0", "1"):
        raise ValueError(f"{name} must be either 0 or 1")
    return configured == "1"


def _ring_canonical_projection_launch(group: dist.ProcessGroup) -> bool:
    """Keep P>1 projection launches bytewise-compatible with P=1 by default."""

    return _foldcp_env_flag(
        "FOLDCP_RING_CANONICAL_PROJECTIONS",
        dist.get_world_size(group) > 1,
    )


_TRIVIAL_MASK_CACHE_ATTRIBUTE = "_opendde_foldcp_trivial_mask_cache"
_TRIVIAL_MASK_STORAGE_CACHE_ATTRIBUTE = (
    "_opendde_foldcp_trivial_mask_storage_cache"
)


def _mask_covers_storage(mask: torch.Tensor) -> bool:
    return (
        mask.is_contiguous()
        and mask.storage_offset() == 0
        and mask.numel() * mask.element_size()
        == mask.untyped_storage().nbytes()
    )


def _mask_version(mask: torch.Tensor) -> int | None:
    """Return a mutation version when the tensor runtime exposes one.

    Tensors created inside ``torch.inference_mode`` deliberately do not track
    version counters.  They are common in OpenDDE's evaluation immediately
    after a training step.  Such tensors are still safe to inspect, but they
    cannot participate in the persistent cache because mutation invalidation
    would be unobservable.
    """

    try:
        return int(mask._version)
    except RuntimeError as error:
        if "Inference tensors do not track version counter" not in str(error):
            raise
        return None


def _mask_is_all_ones(mask: torch.Tensor) -> bool:
    """Return whether an immutable pair mask is all ones without repeat syncs.

    Pairformer reuses the same full and row-local masks in every block, during
    activation-checkpoint recomputation, and again in the exact backward
    replays.  Calling ``Tensor.item()`` for every consumer forces the host to
    drain all preceding CUDA work each time and prevents Ring communication
    from overlapping queued kernels.  Cache the scalar decision on the Tensor
    object and use PyTorch's mutation version to invalidate it after any
    in-place update.  Gradient-bearing masks retain the conservative path and
    are never cached.
    """

    if mask.requires_grad:
        return False
    version = _mask_version(mask)
    if version is None:
        return bool(torch.all(mask == 1).item())
    cached = getattr(mask, _TRIVIAL_MASK_CACHE_ATTRIBUTE, None)
    if cached is not None and cached[0] == version:
        return bool(cached[1])
    storage = mask.untyped_storage()
    storage_cached = getattr(
        storage,
        _TRIVIAL_MASK_STORAGE_CACHE_ATTRIBUTE,
        None,
    )
    if storage_cached is not None and storage_cached[0] == version:
        return bool(storage_cached[1])
    result = bool(torch.all(mask == 1).item())
    try:
        setattr(mask, _TRIVIAL_MASK_CACHE_ATTRIBUTE, (version, result))
    except (AttributeError, RuntimeError):
        # Tensor subclasses may reject Python attributes. They keep the exact
        # historical behavior, including the synchronization, as a fallback.
        pass
    if result and _mask_covers_storage(mask):
        try:
            setattr(
                storage,
                _TRIVIAL_MASK_STORAGE_CACHE_ATTRIBUTE,
                (version, True),
            )
        except (AttributeError, RuntimeError):
            pass
    return result


def prime_trivial_mask_cache(
    full_mask: torch.Tensor,
    *derived_masks: torch.Tensor,
) -> bool:
    """Evaluate an immutable full mask once and tag semantics-preserving views.

    A row slice of an all-one full mask is necessarily all ones.  Priming the
    slice avoids a device-to-host scalar synchronization in every Pairformer
    consumer and keeps queued Ring collectives overlapped with computation.
    For a non-trivial full mask we conservatively tag derived views as false;
    a locally all-one slice then keeps the ordinary masked path, which changes
    performance only and never model semantics.
    """

    result = _mask_is_all_ones(full_mask)
    if full_mask.requires_grad:
        return result
    for mask in derived_masks:
        if mask.requires_grad:
            continue
        version = _mask_version(mask)
        if version is None:
            continue
        try:
            setattr(
                mask,
                _TRIVIAL_MASK_CACHE_ATTRIBUTE,
                (version, result),
            )
        except (AttributeError, RuntimeError):
            pass
    return result


def _triangle_multiplication_local_forward(
    module: torch.nn.Module,
    z_local: torch.Tensor,
    mask_local: torch.Tensor | None,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
    *,
    ring_autograd: bool = False,
    canonical_output_projection: bool = False,
    trivial_mask: bool | None = None,
) -> torch.Tensor:
    """Compute exact triangle multiplication for owned output rows.

    Projections use the original per-element arithmetic, while the
    contraction keeps the complete K dimension and gathers only the projected
    B operand. The canonical custom backward remains unchanged, so the local
    forward can reduce the owned output work without changing the gradient
    contract.
    """
    if (
        not ring_autograd
        and os.environ.get("FOLDCP_CHANNEL_SHARDED_TRI_MUL_FORWARD", "1") == "1"
    ):
        if trivial_mask is None and mask_local is not None:
            trivial_mask = _mask_is_all_ones(mask_local)
        return _channel_sharded_triangle_forward(
            module,
            z_local,
            mask_local,
            spec,
            group,
            trivial_mask=trivial_mask,
        )
    exact_owner_ring = _exact_owner_ring_training_default(
        group,
        spec=spec,
        tensor=z_local,
    )
    exact_ring_contraction = _exact_ring_trimul_contraction_default(
        group,
        spec=spec,
        tensor=z_local,
    )
    canonical_projection_launch = _ring_canonical_projection_launch(group)
    z_norm_full = None
    canonical_a_rows = None
    canonical_b_rows = None
    if canonical_projection_launch:
        if ring_autograd:
            from opendde_kernel._vendor.opendde_foldcp.collectives import (
                all_gather_replicated,
            )

            z_projection = all_gather_replicated(
                z_local,
                dim=-3,
                group=group,
            ).narrow(-3, 0, spec.original_size)
        else:
            z_projection = _gather_pair_rows_no_autograd(
                z_local,
                spec,
                group,
            )
        z_norm_full = module.layer_norm_in(z_projection)
        z_norm_local = _local_pair_rows(z_norm_full, z_local, spec)
        mask_projection = None
        if mask_local is not None:
            mask_projection = _gather_pair_mask_rows_no_autograd(
                mask_local,
                spec,
                group,
            )
        projection_stage = os.environ.get(
            "FOLDCP_TRI_MUL_CANONICAL_PROJECTION_STAGE",
            "local_gates",
        )
        valid_projection_stages = ("all", "local_gates")
        if projection_stage not in valid_projection_stages:
            raise ValueError(
                "FOLDCP_TRI_MUL_CANONICAL_PROJECTION_STAGE must be one of "
                + ", ".join(valid_projection_stages)
            )
        local_projection_mask = None if mask_projection is None else mask_local

        def project_rows(*, a: bool) -> torch.Tensor:
            if projection_stage == "all":
                return _local_pair_rows(
                    _triangle_projection_local(
                        module,
                        z_norm_full,
                        mask_projection,
                        a=a,
                    ),
                    z_local,
                    spec,
                )
            linear_g = module.linear_a_g if a else module.linear_b_g
            linear_p = module.linear_a_p if a else module.linear_b_p
            # Gate projections preserve their exact row values at local launch
            # geometry. Value projections do not on current BF16/FP32 GEMM
            # kernels, so retain the canonical launch only for the latter.
            gate = linear_g(z_norm_local).sigmoid()
            if local_projection_mask is not None:
                gate = local_projection_mask.unsqueeze(-1) * gate
            value = _local_pair_rows(
                linear_p(z_norm_full),
                z_local,
                spec,
            )
            return gate * value

        canonical_a_rows = project_rows(a=True)
        canonical_b_rows = project_rows(a=False)
    else:
        z_norm_local = module.layer_norm_in(z_local)
    canonical_outgoing_b = (
        module._outgoing
        and not canonical_projection_launch
        and _foldcp_env_flag(
            "FOLDCP_CANONICAL_OUTGOING_B_PROJECTION",
            not exact_owner_ring,
        )
    )
    skip_trivial_mask = (
        os.environ.get("FOLDCP_SKIP_TRIVIAL_MUL_MASK", "1") == "1"
        and mask_local is not None
        and spec.original_size == spec.padded_size
        and (
            _mask_is_all_ones(mask_local)
            if trivial_mask is None
            else trivial_mask
        )
    )
    projection_mask = None if skip_trivial_mask else mask_local
    ring_direction = os.environ.get("FOLDCP_RING_TRI_MUL_DIRECTION", "both")
    requested_ring_direction = "outgoing" if module._outgoing else "incoming"
    use_ring_contraction = _foldcp_env_flag(
        "FOLDCP_RING_TRI_MUL",
        exact_ring_contraction,
    ) and ring_direction in ("both", requested_ring_direction)
    if module._outgoing:
        if canonical_projection_launch:
            a_local = canonical_a_rows
            b_local = canonical_b_rows
        else:
            a_local = _triangle_projection_local(
                module,
                z_norm_local,
                projection_mask,
                a=True,
            )
            if canonical_outgoing_b:
                z_projection = _gather_pair_rows_no_autograd(
                    z_local,
                    spec,
                    group,
                )
                z_norm_projection = module.layer_norm_in(z_projection)
                full_projection_mask = None
                if not skip_trivial_mask and mask_local is not None:
                    full_projection_mask = _gather_pair_mask_rows_no_autograd(
                        mask_local,
                        spec,
                        group,
                    )
                b_full = _triangle_projection_local(
                    module,
                    z_norm_projection,
                    full_projection_mask,
                    a=False,
                )
                b_local = _local_pair_rows(b_full, z_local, spec)
            else:
                b_local = _triangle_projection_local(
                    module,
                    z_norm_local,
                    projection_mask,
                    a=False,
                )
        if use_ring_contraction:
            if ring_autograd:
                from opendde_kernel._vendor.opendde_foldcp.ring import (
                    ring_triangle_multiply_outgoing_autograd,
                )

                product = ring_triangle_multiply_outgoing_autograd(
                    a_local,
                    b_local,
                    spec,
                    group=group,
                )
            else:
                from opendde_kernel._vendor.opendde_foldcp.ring import (
                    ring_triangle_multiply_outgoing,
                )

                product, _ = ring_triangle_multiply_outgoing(
                    a_local,
                    b_local,
                    spec,
                    group=group,
                )
        else:
            if ring_autograd:
                from opendde_kernel._vendor.opendde_foldcp.collectives import (
                    all_gather_replicated,
                )

                b_full = all_gather_replicated(
                    b_local,
                    dim=-3,
                    group=group,
                ).narrow(-3, 0, spec.original_size)
            else:
                b_full = _gather_pair_rows_no_autograd(
                    b_local,
                    spec,
                    group,
                )
            a_mat = a_local.movedim(-1, -3)
            b_mat = b_full.movedim(-1, -3).transpose(-1, -2)
    else:
        # Keep projection launches in canonical row order. Projecting after a
        # row-to-column exchange preserves the same values in forward, but
        # changes the flattened order seen by projection backward; real stack
        # gradients then show data-dependent sub-ULP differences. Exchange
        # the projected operands instead, leaving the O(N^3) Ring contraction
        # sharded while retaining the original O(N^2) projection geometry.
        if canonical_projection_launch:
            a_rows = canonical_a_rows
            b_rows = canonical_b_rows
        else:
            a_rows = _triangle_projection_local(
                module,
                z_norm_local,
                projection_mask,
                a=True,
            )
            b_rows = _triangle_projection_local(
                module,
                z_norm_local,
                projection_mask,
                a=False,
            )
        a_local = pair_rows_to_columns(a_rows, spec, group=group)
        b_local = pair_rows_to_columns(b_rows, spec, group=group)
        if use_ring_contraction:
            if ring_autograd:
                from opendde_kernel._vendor.opendde_foldcp.ring import (
                    ring_triangle_multiply_incoming_autograd,
                )

                product = ring_triangle_multiply_incoming_autograd(
                    a_local,
                    b_local,
                    spec,
                    group=group,
                )
            else:
                from opendde_kernel._vendor.opendde_foldcp.ring import (
                    ring_triangle_multiply_incoming,
                )

                product, _ = ring_triangle_multiply_incoming(
                    a_local,
                    b_local,
                    spec,
                    group=group,
                )
        else:
            if ring_autograd:
                from opendde_kernel._vendor.opendde_foldcp.collectives import (
                    all_gather_replicated,
                )

                b_full = all_gather_replicated(
                    b_local,
                    dim=-2,
                    group=group,
                ).narrow(-2, 0, spec.original_size)
            else:
                b_full = _gather_rows_no_autograd(
                    b_local,
                    row_dim=-2,
                    original_size=spec.original_size,
                    group=group,
                )
            a_mat = a_local.movedim(-1, -3).transpose(-1, -2)
            b_mat = b_full.movedim(-1, -3)
    if not use_ring_contraction:
        product = torch.matmul(a_mat, b_mat)
        batch_dims = list(range(product.ndim - 3))
        product = product.permute(
            *batch_dims,
            product.ndim - 2,
            product.ndim - 1,
            product.ndim - 3,
        )
    if canonical_output_projection and not exact_owner_ring:
        if ring_autograd:
            from opendde_kernel._vendor.opendde_foldcp.collectives import (
                all_gather_replicated,
            )

            product_full = all_gather_replicated(
                product,
                dim=-3,
                group=group,
            ).narrow(-3, 0, spec.original_size)
        else:
            product_full = _gather_pair_rows_no_autograd(
                product,
                spec,
                group,
            )
        # LayerNorm, output projection and gate are elementwise/rowwise, but
        # their CUDA launch selection still depends on the flattened row
        # count. Keep these launches at the original P=1 geometry and crop
        # only the completed update; the O(N^3) contraction remains sharded.
        canonical_post_stage = os.environ.get(
            "FOLDCP_TRI_MUL_CANONICAL_POST_STAGE",
            "norm_linear",
        )
        if canonical_post_stage not in ("all", "norm_linear"):
            raise ValueError(
                "FOLDCP_TRI_MUL_CANONICAL_POST_STAGE must be one of all or norm_linear"
            )
        product_full = module.layer_norm_out(product_full)
        product_full = module.linear_z(product_full)
        if z_norm_full is None:
            if ring_autograd:
                z_norm_full = all_gather_replicated(
                    z_norm_local,
                    dim=-3,
                    group=group,
                ).narrow(-3, 0, spec.original_size)
            else:
                z_norm_full = _gather_pair_rows_no_autograd(
                    z_norm_local,
                    spec,
                    group,
                )
        if canonical_post_stage == "all":
            product_full = product_full * module.linear_g(z_norm_full).sigmoid()
            return _local_pair_rows(product_full, z_local, spec)

        product = _local_pair_rows(product_full, z_local, spec)
        return product * module.linear_g(z_norm_local).sigmoid()

    product = module.layer_norm_out(product)
    if canonical_output_projection:
        if ring_autograd:
            from opendde_kernel._vendor.opendde_foldcp.collectives import (
                all_gather_replicated,
            )

            product_full = all_gather_replicated(
                product,
                dim=-3,
                group=group,
            ).narrow(-3, 0, spec.original_size)
        else:
            product_full = _gather_pair_rows_no_autograd(
                product,
                spec,
                group,
            )
        product = _local_pair_rows(
            module.linear_z(product_full),
            z_local,
            spec,
        )
    else:
        product = module.linear_z(product)
    product = product * module.linear_g(z_norm_local).sigmoid()
    return product


_PAIR_TRANSITION_SOURCE_CHUNK_ROWS = 262_144


def _pair_transition_owned_source_chunks(
    transition: torch.nn.Module,
    z_local: torch.Tensor,
    spec: PairRowShardSpec,
) -> torch.Tensor:
    """Evaluate owned rows with the serial Transition chunk launch geometry."""

    if z_local.shape[-3:-1] != (spec.local_size, spec.original_size):
        raise ValueError("Pair Transition source chunks expect pair-row shards.")
    channels = z_local.shape[-1]
    prefix_elements = z_local.numel() // (
        spec.local_size * spec.original_size * channels
    )
    local_flat = z_local.contiguous().reshape(-1, channels)
    output = torch.zeros_like(local_flat)
    source_pair_rows = spec.original_size * spec.original_size
    source_total_rows = prefix_elements * source_pair_rows
    owned_rows_per_prefix = spec.valid_rows * spec.original_size
    local_rows_per_prefix = spec.local_size * spec.original_size

    def run_source_chunk(chunk: torch.Tensor) -> torch.Tensor:
        normalized = transition.layernorm1(chunk)
        a_x, b_x = _shared_autocast_linear_inputs(normalized, 2)
        a = transition.linear_no_bias_a(a_x)
        a = F.silu(a, inplace=True)
        b = transition.linear_no_bias_b(b_x)
        del normalized
        b.mul_(a)
        del a
        return transition.linear_no_bias(b)

    for chunk_start in range(0, source_total_rows, _PAIR_TRANSITION_SOURCE_CHUNK_ROWS):
        chunk_end = min(
            source_total_rows,
            chunk_start + _PAIR_TRANSITION_SOURCE_CHUNK_ROWS,
        )
        overlaps: list[tuple[int, int, int]] = []
        for prefix_index in range(prefix_elements):
            owned_start = (
                prefix_index * source_pair_rows + spec.row_start * spec.original_size
            )
            owned_end = owned_start + owned_rows_per_prefix
            overlap_start = max(chunk_start, owned_start)
            overlap_end = min(chunk_end, owned_end)
            if overlap_start < overlap_end:
                local_start = (
                    prefix_index * local_rows_per_prefix + overlap_start - owned_start
                )
                overlaps.append((overlap_start, overlap_end, local_start))
        if not overlaps:
            continue
        launch = local_flat.new_zeros((chunk_end - chunk_start, channels))
        for overlap_start, overlap_end, local_start in overlaps:
            rows = overlap_end - overlap_start
            launch.narrow(0, overlap_start - chunk_start, rows).copy_(
                local_flat.narrow(0, local_start, rows)
            )
        projected = run_source_chunk(launch)
        for overlap_start, overlap_end, local_start in overlaps:
            rows = overlap_end - overlap_start
            output.narrow(0, local_start, rows).copy_(
                projected.narrow(0, overlap_start - chunk_start, rows)
            )
        del launch, projected
    return output.reshape_as(z_local)


class _ExactPairTransition(torch.autograd.Function):
    """Recompute a canonical full-shape backward for deterministic gradients."""

    @staticmethod
    def forward(
        ctx: Any,
        z_local: torch.Tensor,
        transition: torch.nn.Module,
        spec: PairRowShardSpec,
        group: dist.ProcessGroup,
        *parameters: torch.Tensor,
    ) -> torch.Tensor:
        ctx.transition = transition
        ctx.spec = spec
        ctx.group = group
        ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.save_for_backward(z_local, *parameters)
        _link_pair_backward_prefetch(ctx, z_local)
        transition_chunks = os.environ.get(
            "FOLDCP_PAIR_TRANSITION_SOURCE_CHUNKS",
            "auto",
        )
        if transition_chunks not in ("auto", "0", "1"):
            raise ValueError(
                "FOLDCP_PAIR_TRANSITION_SOURCE_CHUNKS must be auto, 0 or 1"
            )
        prefix_elements = z_local.numel() // (
            spec.local_size * spec.original_size * z_local.shape[-1]
        )
        use_source_chunks = transition_chunks == "1" or (
            transition_chunks == "auto"
            and prefix_elements * spec.original_size * spec.original_size
            > _PAIR_TRANSITION_SOURCE_CHUNK_ROWS
        )
        if use_source_chunks:
            return _pair_transition_owned_source_chunks(transition, z_local, spec)
        if os.environ.get("FOLDCP_CANONICAL_PAIR_TRANSITION", "1") == "1":
            full_input = _gather_pair_rows_no_autograd(
                z_local,
                spec,
                group,
            )
            return _local_pair_rows(transition(full_input), z_local, spec)
        # Pair Transition is row-local: each output row depends only on the
        # corresponding input row.  Compute only owned rows in forward; the
        # backward below still replays the canonical full-shape operation so
        # parameter-gradient ordering remains unchanged.
        return transition(z_local)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        saved = getattr(ctx, "prefetched_saved_tensors", None)
        if saved is None:
            saved = ctx.saved_tensors
        else:
            del ctx.prefetched_saved_tensors
        z_local, *parameters = saved
        full_input = _gather_pair_rows_no_autograd(
            z_local,
            ctx.spec,
            ctx.group,
        )
        full_grad = _take_or_gather_full_pair_gradient(
            ctx,
            grad_output,
            ctx.spec,
            ctx.group,
        )
        _launch_predecessor_pair_input(ctx, z_local)
        with (
            torch.enable_grad(),
            torch.autocast(
                "cuda",
                enabled=ctx.autocast_enabled,
                dtype=ctx.autocast_dtype,
            ),
        ):
            full_input = full_input.detach().requires_grad_(True)
            full_output = ctx.transition(full_input)
            input_gradient, parameter_gradients = _canonical_or_cp_sharded_grads(
                full_output,
                full_input,
                tuple(parameters),
                full_grad,
                group=ctx.group,
            )
        # The caller adds the transition to z as a residual.  Autograd will
        # therefore pass ``full_grad + input_gradient`` to the preceding
        # attention residual.  Hand that exact full tensor across directly so
        # the next wrapper does not materialize it with another all-gather.
        _stash_full_pair_gradient(
            z_local,
            full_grad + input_gradient,
        )
        local_input_grad = _local_pair_rows(input_gradient, z_local, ctx.spec)
        return local_input_grad, None, None, None, *parameter_gradients


class _ExactTriangleMultiplication(torch.autograd.Function):
    """Canonical full-dependency scaffold for triangle multiplication."""

    @staticmethod
    def forward(
        ctx: Any,
        z_local: torch.Tensor,
        mask_local: torch.Tensor | None,
        full_mask: torch.Tensor | None,
        module: torch.nn.Module,
        spec: PairRowShardSpec,
        group: dist.ProcessGroup,
        triangle_multiplicative: str,
        *parameters: torch.Tensor,
    ) -> torch.Tensor:
        ctx.module = module
        ctx.spec = spec
        ctx.group = group
        ctx.triangle_multiplicative = triangle_multiplicative
        ctx.full_mask = full_mask
        ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        _save_pair_inputs(ctx, z_local, mask_local, full_mask, tuple(parameters))
        full_input = _gather_pair_rows_no_autograd(
            z_local,
            spec,
            group,
        )
        full_mask = _resolve_full_mask(full_mask, mask_local, spec, group)
        # Keep the triangle contraction at the canonical full launch shape.
        # A BF16 row-local GEMM uses a different reduction tree and is not
        # bytewise equivalent to the single-card path.
        full_update = module(
            full_input,
            mask=full_mask,
            inplace_safe=False,
            _add_with_inplace=False,
            triangle_multiplicative=triangle_multiplicative,
        )
        return _local_pair_rows(full_update, z_local, spec)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        z_local, mask_local, parameters = _unpack_pair_inputs(ctx)
        full_input = _gather_pair_rows_no_autograd(
            z_local,
            ctx.spec,
            ctx.group,
        )
        full_mask = _resolve_full_mask(ctx.full_mask, mask_local, ctx.spec, ctx.group)
        full_grad = _gather_pair_rows_no_autograd(
            grad_output,
            ctx.spec,
            ctx.group,
        )
        _launch_predecessor_pair_input(ctx, z_local)
        with (
            torch.enable_grad(),
            torch.autocast(
                "cuda",
                enabled=ctx.autocast_enabled,
                dtype=ctx.autocast_dtype,
            ),
        ):
            full_input = full_input.detach().requires_grad_(True)
            try:
                full_output = ctx.module(
                    full_input,
                    mask=full_mask,
                    inplace_safe=False,
                    _add_with_inplace=False,
                    triangle_multiplicative=ctx.triangle_multiplicative,
                )
            except TypeError as error:
                if "unexpected keyword argument" not in str(error):
                    raise
                try:
                    full_output = ctx.module(
                        full_input,
                        mask=full_mask,
                        triangle_multiplicative=ctx.triangle_multiplicative,
                    )
                except TypeError as compatibility_error:
                    if "unexpected keyword argument" not in str(compatibility_error):
                        raise
                    full_output = ctx.module(full_input, mask=full_mask)
            input_gradient, parameter_gradients = _canonical_or_cp_sharded_grads(
                full_output,
                full_input,
                tuple(parameters),
                full_grad,
                ctx.group,
            )
        local_input_grad = _local_pair_rows(input_gradient, z_local, ctx.spec)
        return (
            local_input_grad,
            None,
            None,
            None,
            None,
            None,
            None,
            *parameter_gradients,
        )


def _triangle_multiplication_full_ring_replay(
    module: torch.nn.Module,
    full_input: torch.Tensor,
    full_mask: torch.Tensor | None,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Replay canonical O(N^2) work around a 1/P Ring contraction."""

    from opendde_kernel._vendor.opendde_foldcp.ring import (
        ring_triangle_multiply_prepacked_autograd,
        ring_triangle_multiply_replicated_autograd,
    )

    if full_mask is None:
        full_mask = full_input.new_ones(full_input.shape[:-1])
    projection_mask = full_mask.unsqueeze(-1)
    z_norm = module.layer_norm_in(full_input)
    gate_a_x, value_a_x, gate_b_x, value_b_x, output_gate_x = (
        _shared_autocast_linear_inputs(z_norm, 5)
    )
    use_channel_sharded_contraction = _foldcp_env_flag(
        "FOLDCP_TRI_MUL_CHANNEL_SHARDED_BACKWARD",
        dist.get_world_size(group) > 1,
    )
    use_prepacked = (
        os.environ.get("FOLDCP_PREPACKED_TRI_MUL", "0") == "1"
        and not full_mask.requires_grad
        and _mask_is_all_ones(full_mask)
    )
    use_exact_fused_projection = (
        use_channel_sharded_contraction
        and os.environ.get("FOLDCP_FUSE_EXACT_CHANNEL_PROJECTION", "1") == "1"
        and not full_mask.requires_grad
        and _mask_is_all_ones(full_mask)
    )
    if use_prepacked or use_exact_fused_projection:
        if use_exact_fused_projection:
            # The canonical all-ones-mask path evaluates both products in
            # FP32: (1.0 * sigmoid(gate_bf16)) * projection_bf16.  Preserve
            # that arithmetic while writing channel-major inputs directly,
            # avoiding two full FP32 temporaries and their layout copies.
            a_matrix = _GatedProductChannelMajor.apply(
                module.linear_a_g(gate_a_x),
                module.linear_a_p(value_a_x),
                not module._outgoing,
            )
            b_matrix = _GatedProductChannelMajor.apply(
                module.linear_b_g(gate_b_x),
                module.linear_b_p(value_b_x),
                module._outgoing,
            )
        else:
            a_matrix = _GatedProjectionChannelMajor.apply(
                module.linear_a_g(gate_a_x),
                module.linear_a_p(value_a_x),
                not module._outgoing,
            )
            b_matrix = _GatedProjectionChannelMajor.apply(
                module.linear_b_g(gate_b_x),
                module.linear_b_p(value_b_x),
                module._outgoing,
            )
        if use_channel_sharded_contraction:
            product = channel_sharded_prepacked_triangle_contraction(
                a_matrix,
                b_matrix,
                outgoing=module._outgoing,
                group=group,
            )
        else:
            product = ring_triangle_multiply_prepacked_autograd(
                a_matrix,
                b_matrix,
                spec,
                group=group,
                outgoing=module._outgoing,
            )
        del a_matrix, b_matrix
        product = module.layer_norm_out(product)
        product = module.linear_z(product)
        return product * module.linear_g(output_gate_x).sigmoid()
    a = projection_mask
    a = a * module.linear_a_g(gate_a_x).sigmoid()
    a = a * module.linear_a_p(value_a_x)
    b = projection_mask
    b = b * module.linear_b_g(gate_b_x).sigmoid()
    b = b * module.linear_b_p(value_b_x)
    if use_channel_sharded_contraction:
        product = channel_sharded_triangle_contraction(
            a,
            b,
            outgoing=module._outgoing,
            group=group,
        )
    else:
        product = ring_triangle_multiply_replicated_autograd(
            a,
            b,
            spec,
            group=group,
            outgoing=module._outgoing,
        )
    product = module.layer_norm_out(product)
    product = module.linear_z(product)
    return product * module.linear_g(output_gate_x).sigmoid()


class _LocalTriangleMultiplicationResidualReplay(torch.nn.Module):
    """Expose the local Ring residual to PyTorch autograd."""

    def __init__(
        self,
        module: torch.nn.Module,
        mask_local: torch.Tensor | None,
        spec: PairRowShardSpec,
        group: dist.ProcessGroup,
        dropout: float,
        training: bool,
    ) -> None:
        super().__init__()
        self.module = module
        self.mask_local = mask_local
        self.spec = spec
        self.group = group
        self.dropout = dropout
        self.training = training

    def forward(self, z_local: torch.Tensor) -> torch.Tensor:
        update = _triangle_multiplication_local_forward(
            self.module,
            z_local,
            self.mask_local,
            self.spec,
            self.group,
            ring_autograd=True,
            canonical_output_projection=os.environ.get(
                "FOLDCP_CANONICAL_TRI_MUL_LINEAR_Z",
                "1",
            )
            == "1",
        )
        return dropout_add_rowwise(
            z_local,
            update,
            self.dropout,
            self.training,
        )


def _pair_shard_axis(tensor: torch.Tensor, spec: PairRowShardSpec) -> int:
    row_local = (
        tensor.ndim >= 3
        and tensor.shape[-3] == spec.local_size
        and tensor.shape[-2] == spec.original_size
    )
    column_local = (
        tensor.ndim >= 3
        and tensor.shape[-3] == spec.original_size
        and tensor.shape[-2] == spec.local_size
    )
    if row_local == column_local:
        raise ValueError(
            "Cannot infer a unique pair shard axis from "
            f"shape={tuple(tensor.shape)} and spec={spec}."
        )
    return -3 if row_local else -2


class _PendingPairTensorOwnerRoute:
    """Own packed buffers until an asynchronous owner route is consumed."""

    def __init__(
        self,
        states: list[tuple[Any, ...]],
        *,
        spec: PairRowShardSpec,
        rank: int,
        world_size: int,
    ) -> None:
        self.states = states
        self.spec = spec
        self.rank = rank
        self.world_size = world_size

    def _consume(self, *, wait: bool) -> dict[tuple[str, str], torch.Tensor]:
        routed: dict[tuple[str, str], torch.Tensor] = {}
        for entries_by_owner, receive_width, receive, work in self.states:
            if wait:
                work.wait()
            owner_offset = 0
            for key, local, _, shard_dim in entries_by_owner[self.rank]:
                normalized_dim = shard_dim if shard_dim >= 0 else local.ndim + shard_dim
                canonical_shape = list(local.shape)
                canonical_shape[normalized_dim] = self.spec.original_size
                canonical = local.new_empty(canonical_shape)
                for source in range(self.world_size):
                    start = source * receive_width + owner_offset
                    source_start = source * self.spec.local_size
                    valid_size = min(
                        self.spec.local_size,
                        max(0, self.spec.original_size - source_start),
                    )
                    if valid_size:
                        received_local = receive.narrow(
                            0,
                            start,
                            local.numel(),
                        ).view(local.shape)
                        canonical.narrow(
                            normalized_dim,
                            source_start,
                            valid_size,
                        ).copy_(
                            received_local.narrow(normalized_dim, 0, valid_size),
                        )
                routed[key] = canonical
                owner_offset += local.numel()
        self.states.clear()
        return routed

    def wait(self) -> dict[tuple[str, str], torch.Tensor]:
        return self._consume(wait=True)


def _launch_pair_tensors_to_owners(
    entries: list[tuple[tuple[str, str], torch.Tensor, int, int]],
    *,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
) -> _PendingPairTensorOwnerRoute:
    """Pack and launch one asynchronous all-to-all per dtype."""

    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    states = []
    dtypes = tuple(dict.fromkeys(tensor.dtype for _, tensor, _, _ in entries))
    for dtype in dtypes:
        typed = [entry for entry in entries if entry[1].dtype == dtype]
        send_splits = []
        entries_by_owner: list[
            list[tuple[tuple[str, str], torch.Tensor, int, int]]
        ] = []
        for owner in range(world_size):
            owned = [entry for entry in typed if entry[2] == owner]
            entries_by_owner.append(owned)
            send_splits.append(sum(tensor.numel() for _, tensor, _, _ in owned))
        send = typed[0][1].new_empty(sum(send_splits))
        send_offset = 0
        for owned in entries_by_owner:
            for _, tensor, _, _ in owned:
                send.narrow(0, send_offset, tensor.numel()).view(tensor.shape).copy_(
                    tensor,
                )
                send_offset += tensor.numel()
        receive_width = send_splits[rank]
        receive = send.new_empty(receive_width * world_size)
        work = dist.all_to_all_single(
            receive,
            send,
            output_split_sizes=[receive_width] * world_size,
            input_split_sizes=send_splits,
            group=group,
            async_op=True,
        )
        states.append((entries_by_owner, receive_width, receive, work))
    return _PendingPairTensorOwnerRoute(
        states,
        spec=spec,
        rank=rank,
        world_size=world_size,
    )


def _owner_routed_activation_plan(
    leaves: list[tuple[str, torch.nn.Module, tuple[int, ...]]],
    captures: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
    z_local: torch.Tensor,
    spec: PairRowShardSpec,
    world_size: int,
) -> tuple[
    list[tuple[torch.Tensor, int, bool]],
    dict[tuple[str, str], tuple[str, str]],
    list[tuple[tuple[str, str], torch.Tensor, int, int]],
    list[int],
]:
    """Build the exact deduplicated owner-route plan for leaf activations."""

    prepared = []
    aliases: dict[tuple[str, str], tuple[str, str]] = {}
    representatives: dict[
        tuple[int, int, tuple[int, ...], tuple[int, ...], torch.dtype, int],
        tuple[str, str],
    ] = {}
    entries = []
    stages = []
    for leaf_index, (name, _, _) in enumerate(leaves):
        activation, _ = captures[name]
        was_full = (
            activation.ndim >= 3
            and activation.shape[-3] == spec.original_size
            and activation.shape[-2] == spec.original_size
        )
        if was_full:
            activation = _local_pair_rows(activation, z_local, spec)
        owner = leaf_index % world_size
        shard_axis = _pair_shard_axis(activation, spec)
        prepared.append((activation, shard_axis, was_full))
        key = (name, "activation")
        signature = (
            owner,
            activation.data_ptr(),
            tuple(activation.shape),
            tuple(activation.stride()),
            activation.dtype,
            shard_axis,
        )
        representative = representatives.setdefault(signature, key)
        aliases[key] = representative
        if representative == key:
            entries.append((key, activation, owner, shard_axis))
            stages.append(leaf_index // world_size)
    return prepared, aliases, entries, stages


def _owner_routed_triangle_parameter_gradients(
    module: torch.nn.Module,
    z_local: torch.Tensor,
    mask_local: torch.Tensor | None,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup,
    dropout: float,
    training: bool,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Compute local Ring dgrad and canonical owner-routed leaf wgrads."""

    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    parameters = tuple(module.parameters())
    parameter_index = {
        id(parameter): index for index, parameter in enumerate(parameters)
    }
    leaves: list[tuple[str, torch.nn.Module, tuple[int, ...]]] = []
    for name, leaf in module.named_modules():
        indices = tuple(
            parameter_index[id(parameter)]
            for parameter in leaf.parameters(recurse=False)
        )
        if indices:
            leaves.append((name, leaf, indices))
    covered = sorted(index for _, _, indices in leaves for index in indices)
    if covered != list(range(len(parameters))):
        raise RuntimeError("Owner-routed replay did not cover every parameter.")

    captures: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
    handles = []

    def capture_leaf(name: str):
        def hook(
            _leaf: torch.nn.Module,
            inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            if name in captures:
                raise RuntimeError(f"TriangleMul leaf {name!r} ran more than once.")
            captures[name] = (inputs[0].detach(), None)

            def capture_gradient(gradient: torch.Tensor) -> torch.Tensor:
                activation, _ = captures[name]
                captures[name] = (
                    activation,
                    None if gradient is None else gradient.detach(),
                )
                return gradient

            output.register_hook(capture_gradient)

        return hook

    for name, leaf, _ in leaves:
        handles.append(leaf.register_forward_hook(capture_leaf(name)))
    pending_activation_route = None
    try:
        with torch.autograd.profiler.record_function(
            "foldcp.triangle_mul_backward.local_dgrad"
        ):
            local_input = z_local.detach().requires_grad_(True)
            local_output = _LocalTriangleMultiplicationResidualReplay(
                module,
                mask_local,
                spec,
                group,
                dropout,
                training,
            )(local_input)
            (
                prepared_activations,
                activation_aliases,
                activation_route_entries,
                activation_route_stages,
            ) = _owner_routed_activation_plan(
                leaves,
                captures,
                z_local,
                spec,
                world_size,
            )
            if _foldcp_env_flag("FOLDCP_RING_PRELAUNCH_ACTIVATIONS", False):
                pending_activation_route = _launch_pair_tensors_to_owners(
                    activation_route_entries,
                    spec=spec,
                    group=group,
                )
            (local_input_gradient,) = torch.autograd.grad(
                local_output,
                local_input,
                grad_outputs=grad_output.contiguous(),
            )
    finally:
        for handle in handles:
            handle.remove()

    prepared = []
    for leaf_index, (name, _, _) in enumerate(leaves):
        activation, _, was_full = prepared_activations[leaf_index]
        _, gradient = captures[name]
        if gradient is None:
            raise RuntimeError(f"TriangleMul leaf {name!r} has no gradient.")
        if was_full:
            gradient = _local_pair_rows(gradient, z_local, spec)
        prepared.append(
            (
                activation,
                gradient,
                _pair_shard_axis(activation, spec),
            )
        )
    route_entries = []
    route_entry_stages = []
    if pending_activation_route is None:
        route_entries.extend(activation_route_entries)
        route_entry_stages.extend(activation_route_stages)
    for leaf_index, (name, _, _) in enumerate(leaves):
        activation, gradient, _activation_shard_axis = prepared[leaf_index]
        owner = leaf_index % world_size
        stage = leaf_index // world_size
        route_entries.append(
            (
                (name, "gradient"),
                gradient,
                owner,
                _pair_shard_axis(gradient, spec),
            )
        )
        route_entry_stages.append(stage)

    flat = torch.zeros(
        sum(parameter.numel() for parameter in parameters),
        dtype=parameters[0].dtype,
        device=parameters[0].device,
    )
    offsets = []
    offset = 0
    for parameter in parameters:
        offsets.append(offset)
        offset += parameter.numel()

    configured_route_wave = os.environ.get(
        "FOLDCP_RING_OWNER_ROUTE_WAVE_SIZE",
        "auto",
    )
    if configured_route_wave in ("", "auto"):
        route_wave_size = len(leaves) if world_size <= 3 else world_size
    elif configured_route_wave == "all":
        route_wave_size = len(leaves)
    else:
        route_wave_size = int(configured_route_wave)
        if route_wave_size <= 0:
            raise ValueError("FOLDCP_RING_OWNER_ROUTE_WAVE_SIZE must be positive")
    route_stages = [
        [
            entry
            for entry, entry_stage in zip(
                route_entries,
                route_entry_stages,
                strict=True,
            )
            if stage * route_wave_size
            <= entry_stage * world_size
            < (stage + 1) * route_wave_size
        ]
        for stage in range((len(leaves) + route_wave_size - 1) // route_wave_size)
    ]
    routed: dict[tuple[str, str], torch.Tensor] = {}
    if pending_activation_route is not None:
        with torch.autograd.profiler.record_function(
            "foldcp.triangle_mul_backward.owner_route.activations"
        ):
            routed.update(pending_activation_route.wait())
    pending_route = _launch_pair_tensors_to_owners(
        route_stages[0],
        spec=spec,
        group=group,
    )
    for stage, stage_entries in enumerate(route_stages):
        del stage_entries
        with torch.autograd.profiler.record_function(
            f"foldcp.triangle_mul_backward.owner_route.wave{stage}"
        ):
            routed.update(pending_route.wait())
        if stage + 1 < len(route_stages):
            pending_route = _launch_pair_tensors_to_owners(
                route_stages[stage + 1],
                spec=spec,
                group=group,
            )

        first_leaf = stage * route_wave_size
        last_leaf = min(first_leaf + route_wave_size, len(leaves))
        for leaf_index in range(first_leaf, last_leaf):
            name, leaf, indices = leaves[leaf_index]
            owner = leaf_index % world_size
            if rank != owner:
                continue
            with torch.autograd.profiler.record_function(
                f"foldcp.triangle_mul_backward.owner_leaf.{name}"
            ):
                activation_full = routed[activation_aliases[(name, "activation")]]
                gradient_full = routed[(name, "gradient")]
                projection_stride_sensitive = (
                    module._outgoing and name in ("linear_a_g", "linear_a_p")
                ) or (not module._outgoing and name in ("linear_b_g", "linear_b_p"))
                if projection_stride_sensitive:
                    gradient_full = (
                        gradient_full.movedim(-1, -3)
                        .contiguous()
                        .movedim(
                            -3,
                            -1,
                        )
                    )
                leaf_parameters = tuple(leaf.parameters(recurse=False))
                if name in ("layer_norm_in", "layer_norm_out"):
                    # Canonical LayerNorm backward computes dInput, dWeight and
                    # dBias together. Requesting only parameter gradients selects
                    # a different reduction kernel and changes the final bits.
                    activation_full = activation_full.detach().requires_grad_(True)
                    replay_output = leaf(activation_full)
                    exact_gradients = torch.autograd.grad(
                        replay_output,
                        (activation_full, *leaf_parameters),
                        grad_outputs=gradient_full,
                    )[1:]
                else:
                    replay_output = leaf(activation_full)
                    exact_gradients = torch.autograd.grad(
                        replay_output,
                        leaf_parameters,
                        grad_outputs=gradient_full,
                    )
                for index, gradient in zip(indices, exact_gradients):
                    flat.narrow(0, offsets[index], gradient.numel()).copy_(
                        gradient.reshape(-1)
                    )

    with torch.autograd.profiler.record_function(
        "foldcp.triangle_mul_backward.parameter_all_reduce"
    ):
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
    parameter_gradients = tuple(
        flat.narrow(0, offsets[index], parameter.numel()).view_as(parameter)
        for index, parameter in enumerate(parameters)
    )
    return local_input_gradient, parameter_gradients


class _ExactTriangleMultiplicationResidual(torch.autograd.Function):
    """Use safe row-local torch forward with canonical dropout backward."""

    @staticmethod
    def forward(
        ctx: Any,
        z_local: torch.Tensor,
        mask_local: torch.Tensor | None,
        full_mask: torch.Tensor | None,
        module: torch.nn.Module,
        spec: PairRowShardSpec,
        group: dist.ProcessGroup,
        triangle_multiplicative: str,
        dropout: float,
        training: bool,
        *parameters: torch.Tensor,
    ) -> torch.Tensor:
        ctx.module = module
        ctx.spec = spec
        ctx.group = group
        ctx.triangle_multiplicative = triangle_multiplicative
        ctx.full_mask = full_mask
        ctx.dropout = dropout
        ctx.training = training
        ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.cpu_rng_state = torch.get_rng_state()
        ctx.cuda_rng_state = torch.cuda.get_rng_state(z_local.device)
        _save_pair_inputs(ctx, z_local, mask_local, full_mask, tuple(parameters))
        exact_owner_ring = _exact_owner_ring_training_default(
            group,
            spec=spec,
            tensor=z_local,
        )
        exact_local_trimul = _exact_local_trimul_training_default(
            group,
            spec=spec,
            tensor=z_local,
        )
        ctx.exact_owner_ring = exact_owner_ring
        ctx.exact_local_trimul = exact_local_trimul
        ctx.exact_ring_contraction = _exact_ring_trimul_contraction_default(
            group,
            spec=spec,
            tensor=z_local,
        )
        update_kind = (
            "triangle_multiplication_outgoing"
            if module._outgoing
            else "triangle_multiplication_incoming"
        )
        cached_output = _take_cached_pair_update(update_kind)
        if cached_output is not None:
            if cached_output.shape != z_local.shape:
                raise RuntimeError("cached TriangleMultiplication output shape changed")
            if _cache_dropped_pair_updates_enabled():
                return z_local + cached_output
            return cached_output
        cp_layout_limit = int(
            os.environ.get("OPEN_DDE_KERNEL_CP_LAYOUT_TRIMUL_MAX_N", "2048")
        )
        if cp_layout_limit < 0:
            raise ValueError(
                "OPEN_DDE_KERNEL_CP_LAYOUT_TRIMUL_MAX_N must be non-negative"
            )
        if (
            not training
            and os.environ.get("LIFERNEL_PAIRFORMER_TRIMUL_ROUTE", "source")
            == "layout_resident"
            and cp_layout_limit
            and spec.original_size <= cp_layout_limit
        ):
            # The current layout-resident kernel consumes a complete square
            # matrix.  CP already has an exact gather/crop fallback for this
            # geometry, so accelerate that same semantic path without
            # pretending the kernel is row-sharded.  Larger capacity cells
            # retain the true Ring/local implementation below.
            from opendde_kernel.ops.layout_resident_trimul import (
                layout_resident_trimul_forward,
            )

            full_input = _gather_pair_rows_no_autograd(
                z_local,
                spec,
                group,
            )
            resolved_mask = _resolve_full_mask(
                full_mask,
                mask_local,
                spec,
                group,
            )
            # Inference (no dropout): the kernel's output epilogue adds the residual itself -- the same ``bf16(update) + z``
            # rounding as ``dropout_add_rowwise`` (fp32 add of the bf16 update, one rounding), bitwise equal -- which saves the
            # separate N*N*C read-read-write pass (4 ms per direction at N=1211, C=512 on the RTX PRO 5000).  This route records
            # the block output, not the dropped update, so the update cache is unaffected.
            fused_residual = (
                not training
                and os.environ.get("LIFERNEL_TRIMUL_FUSED_RESIDUAL", "1") == "1"
            )
            update = layout_resident_trimul_forward(
                module,
                full_input,
                resolved_mask,
                direction="outgoing" if module._outgoing else "incoming",
                residual=fused_residual,
            )
            if update is not None:
                if fused_residual:
                    full_output = update
                else:
                    full_output = dropout_add_rowwise(
                        full_input,
                        update,
                        dropout,
                        training,
                    )
                return _record_pair_update(
                    update_kind,
                    _local_pair_rows(full_output, z_local, spec),
                )
        if (
            # Keep independently launched P=1/P>1 training exact by default.
            # At large N, the local-forward candidate can change BF16 backward
            # GEMM reductions even if an in-process reference comparison passes.
            _foldcp_env_flag(
                "FOLDCP_LOCAL_TRI_MUL_EXACT",
                exact_local_trimul,
            )
            and triangle_multiplicative == "torch"
            and os.environ.get(
                "FOLDCP_LOCAL_TRI_MUL_DIRECTION",
                "both",
            )
            in ("both", "outgoing" if module._outgoing else "incoming")
            and (
                not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") == torch.bfloat16
            )
        ):
            update = _triangle_multiplication_local_forward(
                module,
                z_local,
                mask_local,
                spec,
                group,
                canonical_output_projection=os.environ.get(
                    "FOLDCP_CANONICAL_TRI_MUL_LINEAR_Z",
                    "1",
                )
                == "1",
            )
            if _cache_dropped_pair_updates_enabled():
                output, dropped_update = dropout_add_rowwise_with_update(
                    z_local,
                    update,
                    dropout,
                    training,
                )
                return _record_pair_update_payload(
                    update_kind,
                    dropped_update,
                    output,
                )
            output = dropout_add_rowwise(z_local, update, dropout, training)
            return _record_pair_update(update_kind, output)
        full_input = _gather_pair_rows_no_autograd(
            z_local,
            spec,
            group,
        )
        full_mask = _resolve_full_mask(full_mask, mask_local, spec, group)
        # Keep the multiplication at the canonical full [N, N, C] launch
        # geometry for every dtype and every N/P.  A row-local GEMM is not
        # equivalent when N is non-divisible by P (and can also select a
        # different contraction axis); in BF16 this produces large forward
        # differences even though the local rows are otherwise valid.  The
        # full-shape result is cropped only after the canonical operation.
        update = _call_triangle_multiplication_source(
            module,
            full_input,
            full_mask,
            triangle_multiplicative=triangle_multiplicative,
        )
        if _cache_dropped_pair_updates_enabled():
            full_output, dropped_update = dropout_add_rowwise_with_update(
                full_input,
                update,
                dropout,
                training,
            )
        else:
            full_output = dropout_add_rowwise(full_input, update, dropout, training)
        local_output = _local_pair_rows(full_output, z_local, spec)
        if _cache_dropped_pair_updates_enabled():
            local_update = _local_pair_rows(dropped_update, z_local, spec)
            return _record_pair_update_payload(
                update_kind,
                local_update,
                local_output,
            )
        return _record_pair_update(update_kind, local_output)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        z_local, mask_local, parameters = _unpack_pair_inputs(ctx)
        exact_owner_ring = ctx.exact_owner_ring
        exact_local_trimul = ctx.exact_local_trimul
        exact_ring_contraction = ctx.exact_ring_contraction
        ring_direction = os.environ.get("FOLDCP_RING_TRI_MUL_DIRECTION", "both")
        requested_direction = "outgoing" if ctx.module._outgoing else "incoming"
        use_ring_backward = (
            _foldcp_env_flag(
                "FOLDCP_RING_TRI_MUL_BACKWARD",
                exact_ring_contraction,
            )
            and _foldcp_env_flag(
                "FOLDCP_LOCAL_TRI_MUL_EXACT",
                exact_local_trimul,
            )
            and _foldcp_env_flag(
                "FOLDCP_RING_TRI_MUL",
                exact_ring_contraction,
            )
            and ring_direction in ("both", requested_direction)
            and ctx.triangle_multiplicative == "torch"
        )
        if use_ring_backward:
            canonical_projection_launch = _ring_canonical_projection_launch(ctx.group)
            if _foldcp_env_flag(
                "FOLDCP_RING_OWNER_WGRAD",
                exact_owner_ring and not canonical_projection_launch,
            ):
                replay_mask_local = mask_local
                if replay_mask_local is None and ctx.full_mask is not None:
                    replay_mask_local = _local_pair_mask_rows(
                        ctx.full_mask,
                        ctx.spec,
                    )
                with torch.random.fork_rng(devices=[z_local.device.index]):
                    torch.set_rng_state(ctx.cpu_rng_state)
                    torch.cuda.set_rng_state(ctx.cuda_rng_state, z_local.device)
                    with (
                        torch.enable_grad(),
                        torch.autocast(
                            "cuda",
                            enabled=ctx.autocast_enabled,
                            dtype=ctx.autocast_dtype,
                        ),
                    ):
                        local_input_gradient, parameter_gradients = (
                            _owner_routed_triangle_parameter_gradients(
                                ctx.module,
                                z_local,
                                replay_mask_local,
                                ctx.spec,
                                ctx.group,
                                ctx.dropout,
                                ctx.training,
                                grad_output,
                            )
                        )
                return (
                    local_input_gradient,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    *parameter_gradients,
                )
            full_input = _gather_pair_rows_no_autograd(
                z_local,
                ctx.spec,
                ctx.group,
            )
            full_mask = _resolve_full_mask(
                ctx.full_mask,
                mask_local,
                ctx.spec,
                ctx.group,
            )
            full_grad = _take_or_gather_full_pair_gradient(
                ctx,
                grad_output,
                ctx.spec,
                ctx.group,
            )
            _launch_predecessor_pair_input(ctx, z_local)
            with torch.random.fork_rng(devices=[z_local.device.index]):
                torch.set_rng_state(ctx.cpu_rng_state)
                torch.cuda.set_rng_state(ctx.cuda_rng_state, z_local.device)
                with (
                    torch.enable_grad(),
                    torch.autocast(
                        "cuda",
                        enabled=ctx.autocast_enabled,
                        dtype=ctx.autocast_dtype,
                    ),
                ):
                    full_input = full_input.detach().requires_grad_(True)
                    update = _triangle_multiplication_full_ring_replay(
                        ctx.module,
                        full_input,
                        full_mask,
                        ctx.spec,
                        ctx.group,
                    )
                    full_output = dropout_add_rowwise(
                        full_input,
                        update,
                        ctx.dropout,
                        ctx.training,
                    )
                    input_gradient, parameter_gradients = (
                        _canonical_or_cp_sharded_grads(
                            full_output,
                            full_input,
                            tuple(parameters),
                            full_grad,
                            ctx.group,
                        )
                    )
            if not ctx.module._outgoing:
                _stash_full_pair_gradient(z_local, input_gradient)
            local_input_gradient = _local_pair_rows(
                input_gradient,
                z_local,
                ctx.spec,
            )
            return (
                local_input_gradient,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                *parameter_gradients,
            )
        full_input = _gather_pair_rows_no_autograd(
            z_local,
            ctx.spec,
            ctx.group,
        )
        full_mask = _resolve_full_mask(ctx.full_mask, mask_local, ctx.spec, ctx.group)
        full_grad = _take_or_gather_full_pair_gradient(
            ctx,
            grad_output,
            ctx.spec,
            ctx.group,
        )
        _launch_predecessor_pair_input(ctx, z_local)
        with torch.random.fork_rng(devices=[z_local.device.index]):
            torch.set_rng_state(ctx.cpu_rng_state)
            torch.cuda.set_rng_state(ctx.cuda_rng_state, z_local.device)
            with (
                torch.enable_grad(),
                torch.autocast(
                    "cuda",
                    enabled=ctx.autocast_enabled,
                    dtype=ctx.autocast_dtype,
                ),
            ):
                full_input = full_input.detach().requires_grad_(True)
                try:
                    update = ctx.module(
                        full_input,
                        mask=full_mask,
                        inplace_safe=False,
                        _add_with_inplace=False,
                        triangle_multiplicative=ctx.triangle_multiplicative,
                    )
                except TypeError as error:
                    if "unexpected keyword argument" not in str(error):
                        raise
                    try:
                        update = ctx.module(
                            full_input,
                            mask=full_mask,
                            triangle_multiplicative=ctx.triangle_multiplicative,
                        )
                    except TypeError as compatibility_error:
                        if "unexpected keyword argument" not in str(compatibility_error):
                            raise
                        update = ctx.module(full_input, mask=full_mask)
                full_output = dropout_add_rowwise(
                    full_input,
                    update,
                    ctx.dropout,
                    ctx.training,
                )
                input_gradient, parameter_gradients = _canonical_or_cp_sharded_grads(
                    full_output,
                    full_input,
                    tuple(parameters),
                    full_grad,
                    ctx.group,
                )
        if not ctx.module._outgoing:
            _stash_full_pair_gradient(z_local, input_gradient)
        local_input_grad = _local_pair_rows(input_gradient, z_local, ctx.spec)
        return (
            local_input_grad,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *parameter_gradients,
        )


def _lifernel_residual_fusion(module: nn.Module, training: bool, group) -> bool:
    """Whether the inference P=1 Triangle Attention call may hand its residual to the module (OpenDDE-Kernel's patched forward
    adds it inside the output GEMM, same rounding as ``dropout_add_rowwise`` without dropout; LIFERNEL_PAIR_RESIDUAL_FUSION=0
    disables).  The module confirms by setting ``_lifernel_residual_consumed``; otherwise the caller adds as before."""
    ok = (
        not training
        and not torch.is_grad_enabled()
        and getattr(module, "_lifernel_supports_residual", False)
        and dist.get_world_size(group) == 1
        and os.environ.get("LIFERNEL_PAIR_RESIDUAL_FUSION", "1") == "1"
    )
    return ok


def _call_triangle_attention_compat(
    module: nn.Module,
    z: torch.Tensor,
    mask: torch.Tensor,
    *,
    triangle_attention: str,
    chunk_size: int | None,
) -> torch.Tensor:
    """Call both FoldCP-aware and current Stage3-noCP attention APIs.

    OpenDDE-Kernel owns the execution policy, while upstream OpenDDE is allowed to
    keep its ordinary single-device ``forward`` signature.  Only retry when
    Python explicitly reports an unsupported policy keyword; TypeErrors raised
    by the implementation itself must remain visible.
    """
    try:
        return module(
            z,
            mask=mask,
            triangle_attention=triangle_attention,
            chunk_size=chunk_size,
            inplace_safe=False,
        )
    except TypeError as error:
        if "unexpected keyword argument" not in str(error):
            raise
    try:
        return module(
            z,
            mask=mask,
            triangle_attention=triangle_attention,
            chunk_size=chunk_size,
        )
    except TypeError as error:
        if "unexpected keyword argument" not in str(error):
            raise
    return module(z, mask=mask)


class _ExactTriangleAttentionResidual(torch.autograd.Function):
    """Use canonical full-shape attention for deterministic BF16/FP32 parity."""

    @staticmethod
    def forward(
        ctx: Any,
        z_local: torch.Tensor,
        mask_local: torch.Tensor | None,
        full_mask: torch.Tensor | None,
        module: torch.nn.Module,
        spec: PairRowShardSpec,
        group: dist.ProcessGroup,
        triangle_attention: str,
        chunk_size: int | None,
        dropout: float,
        training: bool,
        *parameters: torch.Tensor,
    ) -> torch.Tensor:
        ctx.module = module
        ctx.spec = spec
        ctx.group = group
        ctx.triangle_attention = triangle_attention
        ctx.chunk_size = chunk_size
        ctx.full_mask = full_mask
        ctx.dropout = dropout
        ctx.training = training
        ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.cpu_rng_state = torch.get_rng_state()
        ctx.cuda_rng_state = torch.cuda.get_rng_state(z_local.device)
        _save_pair_inputs(ctx, z_local, mask_local, full_mask, tuple(parameters))
        cached_output = _take_cached_pair_update("triangle_attention_start")
        if cached_output is not None:
            if cached_output.shape != z_local.shape:
                raise RuntimeError(
                    "cached starting TriangleAttention output shape changed"
                )
            if _cache_dropped_pair_updates_enabled():
                return z_local + cached_output
            return cached_output
        if (
            _local_triangle_attention_start_forward_enabled(z_local)
            and triangle_attention == "torch"
        ):
            # Q/K/V work is row-local; only the narrow triangle-bias
            # projection crosses CP ranks.  Independent P=1/2/3/4/5/8 gates
            # cover BF16, FP32, dropout and ragged N.  Keep a fallback switch
            # for diagnosis while backward remains canonical and exact.
            update = _triangle_attention_start_local_forward(
                module,
                z_local,
                mask_local,
                spec,
                group,
                triangle_attention=triangle_attention,
                chunk_size=chunk_size,
            )
            if _cache_dropped_pair_updates_enabled():
                output, dropped_update = dropout_add_rowwise_with_update(
                    z_local,
                    update,
                    dropout,
                    training,
                )
                return _record_pair_update_payload(
                    "triangle_attention_start",
                    dropped_update,
                    output,
                )
            output = dropout_add_rowwise(z_local, update, dropout, training)
            return _record_pair_update("triangle_attention_start", output)
        full_mask = _resolve_full_mask(full_mask, mask_local, spec, group)
        full_input = _gather_pair_rows_no_autograd(
            z_local,
            spec,
            group,
        )
        # The independent outer rows are forward-bytewise across arbitrary
        # N/P. Backward replay has a separate, conservative gate below.
        if (
            _shard_attention_core_enabled(
                "forward",
                auto_safe=_attention_core_auto_safe(
                    module,
                    full_input,
                    spec,
                    direction="forward",
                ),
            )
            and triangle_attention == "torch"
            and chunk_size is None
        ):
            # Preserve the canonical full-shape LayerNorm/QKV/bias/output
            # projection launches, which are BF16 launch-geometry sensitive,
            # while distributing only the independent O(N^3) attention core.
            update = _triangle_attention_with_outer_sharded_core(
                module,
                full_input,
                full_mask,
                spec=spec,
                group=group,
            )
        else:
            fuse_residual = _lifernel_residual_fusion(module, training, group)
            if fuse_residual:
                module._lifernel_residual = full_input
            update = _call_triangle_attention_compat(
                module,
                full_input,
                full_mask,
                triangle_attention=triangle_attention,
                chunk_size=chunk_size,
            )
            if fuse_residual:
                module.__dict__.pop("_lifernel_residual", None)
                if module.__dict__.pop("_lifernel_residual_consumed", False):
                    # ``update`` already is ``full_input + update`` (one fused pass); inference records the output only
                    local_output = _local_pair_rows(update, z_local, spec)
                    return _record_pair_update("triangle_attention_start", local_output)
        if (
            not training
            and not z_local.requires_grad
            and os.environ.get("LIFERNEL_CP_LOCAL_ATTENTION_RESIDUAL", "0") == "1"
        ):
            # Evaluation dropout is identity; preserve owned arithmetic while
            # avoiding a complete residual result and its subsequent clone.
            local_update = _local_pair_rows(update, z_local, spec)
            del update, full_input
            local_output = z_local + local_update
            if _cache_dropped_pair_updates_enabled():
                return _record_pair_update_payload(
                    "triangle_attention_start", local_update, local_output,
                )
            return _record_pair_update("triangle_attention_start", local_output)
        if _cache_dropped_pair_updates_enabled():
            full_output, dropped_update = dropout_add_rowwise_with_update(
                full_input,
                update,
                dropout,
                training,
            )
        else:
            full_output = dropout_add_rowwise(full_input, update, dropout, training)
        local_output = _local_pair_rows(full_output, z_local, spec)
        if _cache_dropped_pair_updates_enabled():
            local_update = _local_pair_rows(dropped_update, z_local, spec)
            return _record_pair_update_payload(
                "triangle_attention_start",
                local_update,
                local_output,
            )
        return _record_pair_update("triangle_attention_start", local_output)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        z_local, mask_local, parameters = _unpack_pair_inputs(ctx)
        full_input = _gather_pair_rows_no_autograd(
            z_local,
            ctx.spec,
            ctx.group,
        )
        full_mask = _resolve_full_mask(ctx.full_mask, mask_local, ctx.spec, ctx.group)
        full_grad = _take_or_gather_full_pair_gradient(
            ctx,
            grad_output,
            ctx.spec,
            ctx.group,
        )
        _launch_predecessor_pair_input(ctx, z_local)
        with torch.random.fork_rng(devices=[z_local.device.index]):
            torch.set_rng_state(ctx.cpu_rng_state)
            torch.cuda.set_rng_state(ctx.cuda_rng_state, z_local.device)
            with (
                torch.enable_grad(),
                torch.autocast(
                    "cuda",
                    enabled=ctx.autocast_enabled,
                    dtype=ctx.autocast_dtype,
                ),
            ):
                full_input = full_input.detach().requires_grad_(True)
                if (
                    _shard_attention_core_enabled(
                        "backward",
                        auto_safe=_attention_core_auto_safe(
                            ctx.module,
                            full_input,
                            ctx.spec,
                            direction="backward",
                        ),
                    )
                    and ctx.triangle_attention == "torch"
                    and ctx.chunk_size is None
                ):
                    update = _triangle_attention_with_outer_sharded_core(
                        ctx.module,
                        full_input,
                        full_mask,
                        spec=ctx.spec,
                        group=ctx.group,
                    )
                else:
                    update = _call_triangle_attention_compat(
                        ctx.module,
                        full_input,
                        full_mask,
                        triangle_attention=ctx.triangle_attention,
                        chunk_size=ctx.chunk_size,
                    )
                full_output = dropout_add_rowwise(
                    full_input,
                    update,
                    ctx.dropout,
                    ctx.training,
                )
                input_gradient, parameter_gradients = _canonical_or_cp_sharded_grads(
                    full_output,
                    full_input,
                    tuple(parameters),
                    full_grad,
                    ctx.group,
                )
        _stash_full_pair_gradient(z_local, input_gradient)
        local_input_grad = _local_pair_rows(input_gradient, z_local, ctx.spec)
        return (
            local_input_grad,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *parameter_gradients,
        )


class _ExactTriangleAttentionEndResidual(torch.autograd.Function):
    """Canonical ending attention without the redundant row/column exchanges."""

    @staticmethod
    def forward(
        ctx: Any,
        z_local: torch.Tensor,
        mask_local: torch.Tensor | None,
        full_mask: torch.Tensor | None,
        module: torch.nn.Module,
        spec: PairRowShardSpec,
        group: dist.ProcessGroup,
        triangle_attention: str,
        chunk_size: int | None,
        dropout: float,
        training: bool,
        *parameters: torch.Tensor,
    ) -> torch.Tensor:
        ctx.module = module
        ctx.spec = spec
        ctx.group = group
        ctx.triangle_attention = triangle_attention
        ctx.chunk_size = chunk_size
        ctx.full_mask = full_mask
        ctx.dropout = dropout
        ctx.training = training
        ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.cpu_rng_state = torch.get_rng_state()
        ctx.cuda_rng_state = torch.cuda.get_rng_state(z_local.device)
        _save_pair_inputs(ctx, z_local, mask_local, full_mask, tuple(parameters))

        cached_output = _take_cached_pair_update("triangle_attention_end")
        if cached_output is not None:
            if cached_output.shape != z_local.shape:
                raise RuntimeError(
                    "cached ending TriangleAttention output shape changed"
                )
            if _cache_dropped_pair_updates_enabled():
                return z_local + cached_output
            return cached_output

        full_original = _gather_pair_rows_no_autograd(
            z_local,
            spec,
            group,
        )
        original_mask = _resolve_full_mask(full_mask, mask_local, spec, group)
        fuse_residual = _lifernel_residual_fusion(module, training, group) and chunk_size is None
        if fuse_residual:
            # OpenDDE-Kernel's patched forward reads the transposed view in place (its LayerNorm kernel takes two row strides and
            # writes the normalised rows contiguously, so every launch after it sees the same tensors as with a materialised
            # transpose) and writes ``z + update`` straight back into the row-major layout: no transpose copy in or out.
            full_input = full_original.transpose(-3, -2)
        else:
            # Match PairformerBlock's P=1 contract exactly: ending attention sees
            # a materialized transposed tensor, not a non-contiguous view.  The
            # differing strides can select another attention/reduction launch at
            # large N and break bytewise parity even when values are identical.
            full_input = full_original.transpose(-3, -2).contiguous()
            # ``contiguous`` owns all values needed below.  Keeping the gathered
            # row-major source alive duplicates a full N x N x C tensor throughout
            # ending attention (about 4.6 GiB at N=2200/c_z=512).
            del full_original
        end_mask = original_mask.transpose(-2, -1)
        chunk_size = _bound_triangle_attention_chunk_to_actual_shape(
            full_input,
            chunk_size,
            cp_size=dist.get_world_size(group),
            no_heads=int(module.mha.no_heads),
        )
        # Backward replay must use the same capacity geometry selected here.
        ctx.chunk_size = chunk_size
        end_mask_is_all_ones = not original_mask.requires_grad and _mask_is_all_ones(
            original_mask
        )
        # See the starting-attention parity note above. Ending attention uses
        # the same independently exact forward gate.
        if (
            _shard_attention_core_enabled(
                "forward",
                auto_safe=_attention_core_auto_safe(
                    module,
                    full_input,
                    spec,
                    direction="forward",
                ),
            )
            and triangle_attention == "torch"
            and chunk_size is None
        ):
            update = _triangle_attention_with_outer_sharded_core(
                module,
                full_input,
                end_mask,
                spec=spec,
                group=group,
                trivial_mask=end_mask_is_all_ones,
            )
        else:
            if fuse_residual:
                module._lifernel_residual = full_input
            update = _call_triangle_attention_compat(
                module,
                full_input,
                end_mask,
                triangle_attention=triangle_attention,
                chunk_size=chunk_size,
            )
            if fuse_residual:
                module.__dict__.pop("_lifernel_residual", None)
                if module.__dict__.pop("_lifernel_residual_consumed", False):
                    # ``update`` is the transposed view of a row-major ``z + update``: back to the row layout without a copy
                    local_output = _local_pair_rows(update.transpose(-3, -2), z_local, spec)
                    return _record_pair_update("triangle_attention_end", local_output)
            if fuse_residual:
                full_input = full_input.contiguous()      # the unfused tail below adds and re-transposes a materialised input
        cache_dropped_update = _cache_dropped_pair_updates_enabled()
        capacity_local_residual = (
            cache_dropped_update
            and not training
            and (
                (dist.get_world_size(group) >= 8
                 and os.environ.get("FOLDCP_P8_ATTENTION_CAPACITY", "1") == "1")
                or (not z_local.requires_grad
                    and os.environ.get("LIFERNEL_CP_LOCAL_ATTENTION_RESIDUAL", "0") == "1")
            )
        )
        if capacity_local_residual:
            # In inference dropout is the identity, hence slicing ``update``
            # first and adding the already-owned residual is elementwise
            # identical to materializing ``full_input + update`` and slicing
            # afterwards.  The latter keeps two full N x N tensors plus two
            # local copies alive at the P8 capacity high-water mark.
            local_update = _local_pair_columns(update, z_local, spec)
            del update, full_input
            local_output = z_local + local_update
            return _record_pair_update_payload(
                "triangle_attention_end",
                local_update,
                local_output,
            )
        if cache_dropped_update:
            full_output, dropped_update = dropout_add_rowwise_with_update(
                full_input,
                update,
                dropout,
                training,
            )
        else:
            full_output = dropout_add_rowwise(full_input, update, dropout, training)
        local_output = _local_pair_columns(full_output, z_local, spec)
        if cache_dropped_update:
            local_update = _local_pair_columns(dropped_update, z_local, spec)
            return _record_pair_update_payload(
                "triangle_attention_end",
                local_update,
                local_output,
            )
        return _record_pair_update("triangle_attention_end", local_output)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        z_local, mask_local, parameters = _unpack_pair_inputs(ctx)
        original_mask = _resolve_full_mask(
            ctx.full_mask, mask_local, ctx.spec, ctx.group
        )
        full_grad_original = _take_or_gather_full_pair_gradient(
            ctx,
            grad_output,
            ctx.spec,
            ctx.group,
        )
        full_original = _gather_pair_rows_no_autograd(
            z_local,
            ctx.spec,
            ctx.group,
        )
        _launch_predecessor_pair_input(ctx, z_local)
        full_input = full_original.transpose(-3, -2).contiguous()
        end_mask = original_mask.transpose(-2, -1)
        end_mask_is_all_ones = not original_mask.requires_grad and _mask_is_all_ones(
            original_mask
        )
        full_grad = full_grad_original.transpose(-3, -2)
        with torch.random.fork_rng(devices=[z_local.device.index]):
            torch.set_rng_state(ctx.cpu_rng_state)
            torch.cuda.set_rng_state(ctx.cuda_rng_state, z_local.device)
            with (
                torch.enable_grad(),
                torch.autocast(
                    "cuda",
                    enabled=ctx.autocast_enabled,
                    dtype=ctx.autocast_dtype,
                ),
            ):
                full_input = full_input.detach().requires_grad_(True)
                if (
                    _shard_attention_core_enabled(
                        "backward",
                        auto_safe=_attention_core_auto_safe(
                            ctx.module,
                            full_input,
                            ctx.spec,
                            direction="backward",
                        ),
                    )
                    and ctx.triangle_attention == "torch"
                    and ctx.chunk_size is None
                ):
                    update = _triangle_attention_with_outer_sharded_core(
                        ctx.module,
                        full_input,
                        end_mask,
                        spec=ctx.spec,
                        group=ctx.group,
                        trivial_mask=end_mask_is_all_ones,
                    )
                else:
                    update = _call_triangle_attention_compat(
                        ctx.module,
                        full_input,
                        end_mask,
                        triangle_attention=ctx.triangle_attention,
                        chunk_size=ctx.chunk_size,
                    )
                full_output = dropout_add_rowwise(
                    full_input,
                    update,
                    ctx.dropout,
                    ctx.training,
                )
                input_gradient, parameter_gradients = _canonical_or_cp_sharded_grads(
                    full_output,
                    full_input,
                    tuple(parameters),
                    full_grad,
                    ctx.group,
                )
        _stash_full_pair_gradient(
            z_local,
            input_gradient.transpose(-3, -2).contiguous(),
        )
        local_input_grad = _local_pair_columns(input_gradient, z_local, ctx.spec)
        return (
            local_input_grad,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *parameter_gradients,
        )


def distributed_pair_transition(
    transition: torch.nn.Module,
    z_local: torch.Tensor,
    spec: PairRowShardSpec,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Apply a row-local Pair Transition with canonical exact backward."""

    if group is None or dist.get_world_size(group) == 1:
        return transition(z_local)
    return _ExactPairTransition.apply(
        z_local,
        transition,
        spec,
        group,
        *tuple(transition.parameters()),
    )


def distributed_triangle_multiplication(
    module: torch.nn.Module,
    z_local: torch.Tensor,
    mask_local: torch.Tensor | None,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup | None = None,
    triangle_multiplicative: str = "torch",
    full_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run triangle multiplication with exact arbitrary-P training gradients."""

    if group is None or dist.get_world_size(group) == 1:
        return module(
            z_local,
            mask=mask_local,
            inplace_safe=False,
            _add_with_inplace=False,
            triangle_multiplicative=triangle_multiplicative,
        )
    return _ExactTriangleMultiplication.apply(
        z_local,
        mask_local,
        full_mask,
        module,
        spec,
        group,
        triangle_multiplicative,
        *tuple(module.parameters()),
    )


def distributed_triangle_multiplication_residual(
    module: torch.nn.Module,
    z_local: torch.Tensor,
    mask_local: torch.Tensor | None,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup,
    triangle_multiplicative: str,
    dropout: float,
    training: bool,
    full_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply triangle multiplication, dropout and residual as one exact op."""

    return _ExactTriangleMultiplicationResidual.apply(
        z_local,
        mask_local,
        full_mask,
        module,
        spec,
        group,
        triangle_multiplicative,
        dropout,
        training,
        *tuple(module.parameters()),
    )


def distributed_triangle_attention_residual(
    module: torch.nn.Module,
    z_local: torch.Tensor,
    mask_local: torch.Tensor | None,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup,
    triangle_attention: str,
    chunk_size: int | None,
    dropout: float,
    training: bool,
    full_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply triangle attention, dropout and residual as one exact op."""

    return _ExactTriangleAttentionResidual.apply(
        z_local,
        mask_local,
        full_mask,
        module,
        spec,
        group,
        triangle_attention,
        chunk_size,
        dropout,
        training,
        *tuple(module.parameters()),
    )


def distributed_triangle_attention_end_residual(
    module: torch.nn.Module,
    z_local: torch.Tensor,
    mask_local: torch.Tensor | None,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup,
    triangle_attention: str,
    chunk_size: int | None,
    dropout: float,
    training: bool,
    full_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run ending attention from row shards without a row/column all-to-all."""

    if not getattr(module, "starting", False):
        raise ValueError("expected the starting-node module used for ending attention.")
    return _ExactTriangleAttentionEndResidual.apply(
        z_local,
        mask_local,
        full_mask,
        module,
        spec,
        group,
        triangle_attention,
        chunk_size,
        dropout,
        training,
        *tuple(module.parameters()),
    )
