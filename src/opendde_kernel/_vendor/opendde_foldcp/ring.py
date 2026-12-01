"""One-dimensional P2P ring primitives for Fold-CP training kernels."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.distributed as dist

from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import (
    PairRowShardSpec,
    pair_rows_to_columns,
)


@dataclass(frozen=True)
class RingSlab:
    """A rank-owned tensor slab made available during a ring traversal."""

    owner: int
    tensor: torch.Tensor


class _PendingRingExchange:
    """Keep P2P buffers and work handles alive until one exchange completes."""

    def __init__(
        self,
        receive: torch.Tensor,
        work: list[dist.Work],
    ) -> None:
        self.receive = receive
        self.work = work

    def wait(self) -> torch.Tensor:
        for request in self.work:
            request.wait()
        return self.receive


class _PendingRingCollect:
    """Keep an asynchronous collective input alive until its result is ready."""

    def __init__(
        self,
        output: torch.Tensor,
        source: torch.Tensor,
        work: dist.Work | None,
    ) -> None:
        self.output = output
        self.source = source
        self.work = work

    def wait(self) -> torch.Tensor:
        if self.work is not None:
            self.work.wait()
        return self.output


class FoldCPRing:
    """Rotate equal-size padded slabs around an arbitrary-size CP group.

    Communication for the next slab is launched before the current slab is
    yielded, so callers can overlap their local kernel with the P2P transfer.
    Ragged sequence lengths are represented by padding in the caller and do
    not alter this fixed-size communication schedule.
    """

    def __init__(self, group: dist.ProcessGroup | None = None) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("FoldCPRing requires an initialized process group.")
        self.group = dist.group.WORLD if group is None else group
        self.rank = dist.get_rank(self.group)
        self.world_size = dist.get_world_size(self.group)
        self.next_rank = dist.get_global_rank(
            self.group,
            (self.rank + 1) % self.world_size,
        )
        self.previous_rank = dist.get_global_rank(
            self.group,
            (self.rank - 1) % self.world_size,
        )

    def _launch(
        self,
        send: torch.Tensor,
        receive: torch.Tensor,
    ) -> _PendingRingExchange:
        if self.world_size == 1:
            receive.copy_(send)
            return _PendingRingExchange(receive, [])
        send_op = dist.P2POp(
            dist.isend,
            send,
            self.next_rank,
            group=self.group,
        )
        receive_op = dist.P2POp(
            dist.irecv,
            receive,
            self.previous_rank,
            group=self.group,
        )
        # Alternating launch order follows NCCL's safe P2P scheduling pattern.
        operations = [send_op, receive_op] if self.rank % 2 else [receive_op, send_op]
        return _PendingRingExchange(
            receive,
            dist.batch_isend_irecv(operations),
        )

    def traverse(self, local: torch.Tensor) -> Iterator[RingSlab]:
        """Yield every rank's slab once in descending owner order."""

        if not local.is_contiguous():
            raise ValueError("Ring slabs must be contiguous before traversal.")
        current = local
        owner = self.rank
        buffers = [torch.empty_like(local), torch.empty_like(local)]
        for step in range(self.world_size):
            pending = None
            if step + 1 < self.world_size:
                pending = self._launch(current, buffers[step % 2])
            yield RingSlab(owner=owner, tensor=current)
            if pending is not None:
                current = pending.wait()
                owner = (owner - 1) % self.world_size

    def collect(self, local: torch.Tensor, *, shard_dim: int) -> torch.Tensor:
        """Collect fixed-size ring slabs into owner order on every rank."""

        shard_dim = shard_dim if shard_dim >= 0 else local.ndim + shard_dim
        if not 0 <= shard_dim < local.ndim:
            raise ValueError(f"shard_dim={shard_dim} is outside tensor rank.")
        output_shape = list(local.shape)
        output_shape[shard_dim] *= self.world_size
        contiguous = local.contiguous()
        if (
            self.world_size > 1
            and hasattr(dist, "all_gather_into_tensor")
            and all(size == 1 for size in contiguous.shape[:shard_dim])
        ):
            gathered = torch.empty(
                (self.world_size, contiguous.numel()),
                dtype=contiguous.dtype,
                device=contiguous.device,
            )
            dist.all_gather_into_tensor(
                gathered,
                contiguous.reshape(-1),
                group=self.group,
            )
            return gathered.reshape(output_shape)
        output = local.new_empty(output_shape)
        width = local.shape[shard_dim]
        for slab in self.traverse(contiguous):
            output.narrow(shard_dim, slab.owner * width, width).copy_(slab.tensor)
        return output

    def collect_async(
        self,
        local: torch.Tensor,
        *,
        shard_dim: int,
    ) -> _PendingRingCollect:
        """Launch the rank-major all-gather fast path without blocking compute."""

        shard_dim = shard_dim if shard_dim >= 0 else local.ndim + shard_dim
        contiguous = local.contiguous()
        if (
            self.world_size > 1
            and hasattr(dist, "all_gather_into_tensor")
            and all(size == 1 for size in contiguous.shape[:shard_dim])
        ):
            gathered = torch.empty(
                (self.world_size, contiguous.numel()),
                dtype=contiguous.dtype,
                device=contiguous.device,
            )
            work = dist.all_gather_into_tensor(
                gathered,
                contiguous.reshape(-1),
                group=self.group,
                async_op=True,
            )
            output_shape = list(contiguous.shape)
            output_shape[shard_dim] *= self.world_size
            return _PendingRingCollect(
                gathered.reshape(output_shape),
                contiguous,
                work,
            )
        return _PendingRingCollect(
            self.collect(contiguous, shard_dim=shard_dim),
            contiguous,
            None,
        )


@dataclass(frozen=True)
class RingContractionStats:
    """Work accounting for one rank's ring TriangleMul contraction."""

    product_elements: int
    canonical_product_elements: int

    @property
    def compute_fraction(self) -> float:
        return self.product_elements / self.canonical_product_elements


def _triangle_matrix_layout(
    tensor: torch.Tensor,
    *,
    transpose_pair_axes: bool,
) -> torch.Tensor:
    """Return the canonical channel-major matrix used by TriangleMul.

    The optional Triton path only changes how values are copied into that
    layout.  It does not change the cuBLAS shape, batch size, accumulation
    dimension or operand values, which are all part of the exactness contract.
    """

    if os.getenv("FOLDCP_TRITON_TRI_MUL_LAYOUT", "1") == "1":
        from opendde_kernel._vendor.opendde_foldcp.triton_kernels import (
            pair_layout_to_channel_major,
        )

        packed = pair_layout_to_channel_major(
            tensor,
            transpose_pair_axes=transpose_pair_axes,
        )
        if packed is not None:
            return packed
    matrix = tensor.movedim(-1, -3)
    if transpose_pair_axes:
        matrix = matrix.transpose(-1, -2)
    return matrix


def ring_triangle_multiply_outgoing(
    a_local: torch.Tensor,
    b_local: torch.Tensor,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup | None = None,
) -> tuple[torch.Tensor, RingContractionStats]:
    """Compute owned outgoing TriangleMul rows after a P2P Ring collection.

    Both inputs use ``[..., N_local, N, C]`` row-sharded placement.  Each rank
    retains its A rows and collects B row slabs in owner order.  The local
    contraction is deliberately issued as one ``L x N`` by ``N x N`` GEMM.
    Splitting it into one GEMM per Ring step changes the launch geometry and
    is data-dependently non-bitwise on BF16/FP32 training weights.  Keeping the
    complete reduction and output dimensions in one launch preserves the
    canonical accumulation path while generated output work remains about
    ``1/P`` of the replicated contraction.

    This primitive intentionally covers only the contraction.  Projection,
    gating and exact distributed backward are integrated after its launch
    geometry passes the standalone precision gate.
    """

    if a_local.shape != b_local.shape:
        raise ValueError("outgoing Ring TriangleMul requires equal A/B shapes.")
    # OpenDDE's no-FoldCP Pairformer is unbatched and therefore supplies the
    # canonical [L, N, C] tensor.  The matrix-layout code already supports an
    # empty batch prefix; requiring four dimensions accidentally disabled the
    # Ring contraction for the exact Stage3-noCP training path.
    if a_local.ndim < 3:
        raise ValueError("outgoing Ring TriangleMul expects [..., L, N, C].")
    if a_local.shape[-3] != spec.local_size:
        raise ValueError("A/B row count does not match the shard specification.")
    if a_local.shape[-2] != spec.original_size:
        raise ValueError("A/B must retain the unpadded global reduction axis.")

    ring = FoldCPRing(group)
    a_matrix = _triangle_matrix_layout(
        a_local,
        transpose_pair_axes=False,
    )
    b_full = ring.collect(b_local.contiguous(), shard_dim=-3).narrow(
        -3,
        0,
        spec.original_size,
    )
    b_matrix = _triangle_matrix_layout(
        b_full,
        transpose_pair_axes=True,
    )
    product = torch.matmul(a_matrix, b_matrix).movedim(-3, -1)
    product_elements = product.numel()

    prefix = a_local.numel() // (
        spec.local_size * spec.original_size * a_local.shape[-1]
    )
    canonical_product_elements = (
        prefix * a_local.shape[-1] * spec.original_size * spec.original_size
    )
    return product, RingContractionStats(
        product_elements=product_elements,
        canonical_product_elements=canonical_product_elements,
    )

def _padded_axis_slab(
    tensor: torch.Tensor,
    *,
    axis: int,
    owner: int,
    spec: PairRowShardSpec,
) -> torch.Tensor:
    """Select one owner slab from a full tensor and pad a ragged tail."""

    axis = axis if axis >= 0 else tensor.ndim + axis
    start = owner * spec.local_size
    valid = max(0, min(spec.local_size, spec.original_size - start))
    slab = tensor.narrow(axis, start, valid)
    if valid == spec.local_size:
        return slab.contiguous()
    shape = list(tensor.shape)
    shape[axis] = spec.local_size
    padded = tensor.new_zeros(shape)
    if valid:
        padded.narrow(axis, 0, valid).copy_(slab)
    return padded


def _canonical_projection_gradient_layout(
    gradient: torch.Tensor,
    *,
    transpose_pair_axes: bool,
) -> torch.Tensor:
    """Match the stride produced by canonical TriangleMul matmul backward."""

    channel_major = gradient.movedim(-1, -3)
    if not transpose_pair_axes:
        return channel_major.contiguous().movedim(-3, -1)
    transposed = channel_major.transpose(-1, -2).contiguous()
    return transposed.transpose(-1, -2).movedim(-3, -1)


def ring_triangle_multiply_outgoing_backward(
    grad_output: torch.Tensor,
    a_local: torch.Tensor,
    b_local: torch.Tensor,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact local dA/dB with O(1/P) GEMM output work.

    Unlike a naive ring partial sum, each gradient keeps its complete global
    reduction axis in one GEMM.  Only the independent output rows are local,
    which preserves the canonical accumulation tree while reducing generated
    dA/dB elements to approximately ``1/P``.
    """

    ring = FoldCPRing(group)
    # Queue both canonical operand gathers before launching dA. NCCL keeps
    # their collective order, while the second gather can execute while the
    # default CUDA stream computes dA. The resulting tensors and GEMM launch
    # geometry are unchanged, so this only changes scheduling, not arithmetic.
    pending_b_full = ring.collect_async(b_local, shard_dim=-3)
    pending_a_full = ring.collect_async(a_local, shard_dim=-3)
    b_full = pending_b_full.wait().narrow(
        -3,
        0,
        spec.original_size,
    )
    grad_a_matrix = torch.matmul(
        _triangle_matrix_layout(
            grad_output,
            transpose_pair_axes=False,
        ),
        _triangle_matrix_layout(
            b_full,
            transpose_pair_axes=False,
        ),
    )
    grad_a = grad_a_matrix.movedim(-3, -1)
    del b_full, grad_a_matrix

    a_full = pending_a_full.wait().narrow(
        -3,
        0,
        spec.original_size,
    )
    grad_columns = pair_rows_to_columns(
        grad_output,
        spec,
        group=ring.group,
    )
    grad_b_matrix = torch.matmul(
        _triangle_matrix_layout(
            grad_columns,
            transpose_pair_axes=True,
        ),
        _triangle_matrix_layout(
            a_full,
            transpose_pair_axes=False,
        ),
    )
    grad_b = grad_b_matrix.movedim(-3, -1)
    return grad_a, grad_b


class _RingTriangleMultiplyOutgoing(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a_local: torch.Tensor,
        b_local: torch.Tensor,
        spec: PairRowShardSpec,
        group: dist.ProcessGroup | None,
    ) -> torch.Tensor:
        ctx.spec = spec
        ctx.group = group
        ctx.save_for_backward(a_local, b_local)
        output, _ = ring_triangle_multiply_outgoing(
            a_local,
            b_local,
            spec,
            group=group,
        )
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a_local, b_local = ctx.saved_tensors
        grad_a, grad_b = ring_triangle_multiply_outgoing_backward(
            grad_output,
            a_local,
            b_local,
            ctx.spec,
            group=ctx.group,
        )
        grad_a = _canonical_projection_gradient_layout(
            grad_a,
            transpose_pair_axes=False,
        )
        grad_b = _canonical_projection_gradient_layout(
            grad_b,
            transpose_pair_axes=True,
        )
        return grad_a, grad_b, None, None


def ring_triangle_multiply_outgoing_autograd(
    a_local: torch.Tensor,
    b_local: torch.Tensor,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Autograd-enabled outgoing Ring TriangleMul contraction."""

    return _RingTriangleMultiplyOutgoing.apply(a_local, b_local, spec, group)


def ring_triangle_multiply_incoming(
    a_columns: torch.Tensor,
    b_columns: torch.Tensor,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup | None = None,
) -> tuple[torch.Tensor, RingContractionStats]:
    """Compute owned incoming TriangleMul rows from column-sharded projections."""

    if a_columns.shape != b_columns.shape:
        raise ValueError("incoming Ring TriangleMul requires equal A/B shapes.")
    if a_columns.shape[-3] != spec.original_size:
        raise ValueError("incoming projections must retain the global row axis.")
    if a_columns.shape[-2] != spec.local_size:
        raise ValueError("incoming projections must shard their column axis.")
    return ring_triangle_multiply_outgoing(
        a_columns.transpose(-3, -2).contiguous(),
        b_columns.transpose(-3, -2).contiguous(),
        spec,
        group=group,
    )


def ring_triangle_multiply_incoming_autograd(
    a_columns: torch.Tensor,
    b_columns: torch.Tensor,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Autograd-enabled incoming Ring TriangleMul contraction."""

    return ring_triangle_multiply_outgoing_autograd(
        a_columns.transpose(-3, -2).contiguous(),
        b_columns.transpose(-3, -2).contiguous(),
        spec,
        group=group,
    )


class _RingTriangleMultiplyReplicated(torch.autograd.Function):
    """Expose a replicated product while contracting only owned output rows."""

    @staticmethod
    def forward(
        ctx,
        a_full: torch.Tensor,
        b_full: torch.Tensor,
        spec: PairRowShardSpec,
        group: dist.ProcessGroup | None,
        outgoing: bool,
    ) -> torch.Tensor:
        ring = FoldCPRing(group)
        a_oriented = a_full if outgoing else a_full.transpose(-3, -2)
        b_oriented = b_full if outgoing else b_full.transpose(-3, -2)
        a_rows = _padded_axis_slab(
            a_oriented,
            axis=-3,
            owner=ring.rank,
            spec=spec,
        )
        product_local = torch.matmul(
            a_rows.movedim(-1, -3),
            b_oriented.movedim(-1, -3).transpose(-1, -2),
        ).movedim(-3, -1)
        product_full = (
            ring.collect(
                product_local.contiguous(),
                shard_dim=-3,
            )
            .narrow(-3, 0, spec.original_size)
            .contiguous()
        )
        ctx.spec = spec
        ctx.group = group
        ctx.outgoing = outgoing
        ctx.save_for_backward(a_full, b_full)
        return product_full

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a_full, b_full = ctx.saved_tensors
        if os.environ.get("FOLDCP_RING_CANONICAL_BACKWARD", "0") == "1":
            with torch.enable_grad():
                a_replay = a_full.detach().requires_grad_(True)
                b_replay = b_full.detach().requires_grad_(True)
                if ctx.outgoing:
                    a_mat = a_replay.permute(0, 3, 1, 2)
                    b_mat = b_replay.permute(0, 3, 2, 1)
                else:
                    a_mat = a_replay.permute(0, 3, 2, 1)
                    b_mat = b_replay.permute(0, 3, 1, 2)
                product = torch.matmul(a_mat, b_mat).permute(0, 2, 3, 1)
                grad_a_full, grad_b_full = torch.autograd.grad(
                    product,
                    (a_replay, b_replay),
                    grad_outputs=grad_output,
                )
            return grad_a_full, grad_b_full, None, None, None

        ring = FoldCPRing(ctx.group)
        a_oriented = a_full if ctx.outgoing else a_full.transpose(-3, -2)
        b_oriented = b_full if ctx.outgoing else b_full.transpose(-3, -2)
        grad_rows = _padded_axis_slab(
            grad_output,
            axis=-3,
            owner=ring.rank,
            spec=ctx.spec,
        )
        grad_columns = _padded_axis_slab(
            grad_output,
            axis=-2,
            owner=ring.rank,
            spec=ctx.spec,
        )
        grad_a_rows = torch.matmul(
            grad_rows.movedim(-1, -3),
            b_oriented.movedim(-1, -3),
        ).movedim(-3, -1)
        pending_grad_a = ring.collect_async(grad_a_rows, shard_dim=-3)
        grad_b_rows = torch.matmul(
            grad_columns.movedim(-1, -3).transpose(-1, -2),
            a_oriented.movedim(-1, -3),
        ).movedim(-3, -1)
        pending_grad_b = ring.collect_async(grad_b_rows, shard_dim=-3)
        grad_a_oriented = pending_grad_a.wait().narrow(
            -3,
            0,
            ctx.spec.original_size,
        )
        grad_b_oriented = pending_grad_b.wait().narrow(
            -3,
            0,
            ctx.spec.original_size,
        )
        if ctx.outgoing:
            grad_a_full = grad_a_oriented
            grad_b_full = grad_b_oriented
        else:
            grad_a_full = grad_a_oriented.transpose(-3, -2)
            grad_b_full = grad_b_oriented.transpose(-3, -2)
        if ctx.outgoing:
            # Only the non-transposed projection selects a different BF16
            # weight-gradient kernel when returned in row-major layout.
            grad_a_full = _canonical_projection_gradient_layout(
                grad_a_full,
                transpose_pair_axes=False,
            )
        else:
            grad_b_full = _canonical_projection_gradient_layout(
                grad_b_full,
                transpose_pair_axes=False,
            )
        return grad_a_full, grad_b_full, None, None, None


class _RingTriangleMultiplyPrepacked(torch.autograd.Function):
    """Ring contraction for already channel-major, direction-oriented inputs."""

    @staticmethod
    def forward(
        ctx,
        a_matrix: torch.Tensor,
        b_matrix: torch.Tensor,
        spec: PairRowShardSpec,
        group: dist.ProcessGroup | None,
        outgoing: bool,
    ) -> torch.Tensor:
        ring = FoldCPRing(group)
        a_rows = _padded_axis_slab(
            a_matrix,
            axis=-2,
            owner=ring.rank,
            spec=spec,
        )
        product_rows = torch.matmul(a_rows, b_matrix)
        product = ring.collect(product_rows.contiguous(), shard_dim=-2).narrow(
            -2,
            0,
            spec.original_size,
        )
        ctx.spec = spec
        ctx.group = group
        ctx.outgoing = outgoing
        ctx.save_for_backward(a_matrix, b_matrix)
        return product.movedim(-3, -1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a_matrix, b_matrix = ctx.saved_tensors
        ring = FoldCPRing(ctx.group)
        if ctx.outgoing:
            a_full = a_matrix.movedim(-3, -1)
            b_full = b_matrix.transpose(-1, -2).movedim(-3, -1)
        else:
            a_full = a_matrix.transpose(-1, -2).movedim(-3, -1)
            b_full = b_matrix.movedim(-3, -1)
        a_oriented = a_full if ctx.outgoing else a_full.transpose(-3, -2)
        b_oriented = b_full if ctx.outgoing else b_full.transpose(-3, -2)
        grad_rows = _padded_axis_slab(
            grad_output,
            axis=-3,
            owner=ring.rank,
            spec=ctx.spec,
        )
        grad_columns = _padded_axis_slab(
            grad_output,
            axis=-2,
            owner=ring.rank,
            spec=ctx.spec,
        )
        grad_a_rows = torch.matmul(
            grad_rows.movedim(-1, -3),
            b_oriented.movedim(-1, -3),
        ).movedim(-3, -1)
        pending_grad_a = ring.collect_async(
            grad_a_rows.contiguous(),
            shard_dim=-3,
        )
        grad_b_rows = torch.matmul(
            grad_columns.movedim(-1, -3).transpose(-1, -2),
            a_oriented.movedim(-1, -3),
        ).movedim(-3, -1)
        pending_grad_b = ring.collect_async(
            grad_b_rows.contiguous(),
            shard_dim=-3,
        )
        grad_a_oriented = pending_grad_a.wait().narrow(
            -3,
            0,
            ctx.spec.original_size,
        )
        grad_b_oriented = pending_grad_b.wait().narrow(
            -3,
            0,
            ctx.spec.original_size,
        )
        if ctx.outgoing:
            grad_a_full = _canonical_projection_gradient_layout(
                grad_a_oriented,
                transpose_pair_axes=False,
            )
            grad_b_full = grad_b_oriented
        else:
            grad_a_full = grad_a_oriented.transpose(-3, -2)
            grad_b_full = _canonical_projection_gradient_layout(
                grad_b_oriented.transpose(-3, -2),
                transpose_pair_axes=False,
            )
        grad_a_matrix = _triangle_matrix_layout(
            grad_a_full,
            transpose_pair_axes=not ctx.outgoing,
        )
        grad_b_matrix = _triangle_matrix_layout(
            grad_b_full,
            transpose_pair_axes=ctx.outgoing,
        )
        return grad_a_matrix, grad_b_matrix, None, None, None


def ring_triangle_multiply_replicated_autograd(
    a_full: torch.Tensor,
    b_full: torch.Tensor,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup | None = None,
    outgoing: bool,
) -> torch.Tensor:
    """Return a full exact product with ``1/P`` contraction work per rank."""

    return _RingTriangleMultiplyReplicated.apply(
        a_full,
        b_full,
        spec,
        group,
        outgoing,
    )


def ring_triangle_multiply_prepacked_autograd(
    a_matrix: torch.Tensor,
    b_matrix: torch.Tensor,
    spec: PairRowShardSpec,
    *,
    group: dist.ProcessGroup | None = None,
    outgoing: bool,
) -> torch.Tensor:
    """Contract channel-major inputs with exact 1/P forward/backward work."""

    return _RingTriangleMultiplyPrepacked.apply(
        a_matrix,
        b_matrix,
        spec,
        group,
        outgoing,
    )
