"""Optional layout-only Triton kernels for Fold-CP communication buffers."""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl

    TRITON_FOLDCP_LAYOUT_AVAILABLE = True
except (ImportError, RuntimeError):
    TRITON_FOLDCP_LAYOUT_AVAILABLE = False


if TRITON_FOLDCP_LAYOUT_AVAILABLE:

    @triton.jit
    def _combine_autocast_linear_input_gradients_kernel(
        gradient0,
        gradient1,
        gradient2,
        gradient3,
        gradient4,
        output,
        elements,
        count: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < elements
        if count == 5:
            combined = tl.load(gradient4 + offsets, mask=valid).to(tl.float32)
            combined += tl.load(gradient3 + offsets, mask=valid).to(tl.float32)
            combined += tl.load(gradient2 + offsets, mask=valid).to(tl.float32)
            combined += tl.load(gradient1 + offsets, mask=valid).to(tl.float32)
        else:
            combined = tl.load(gradient1 + offsets, mask=valid).to(tl.float32)
        combined += tl.load(gradient0 + offsets, mask=valid).to(tl.float32)
        tl.store(output + offsets, combined, mask=valid)

    @triton.jit
    def _pack_last_dim_for_all_to_all_kernel(
        source,
        output,
        rows,
        padded_width,
        local_width: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        row = (
            tl.program_id(0).to(tl.int64) * BLOCK_ROWS
            + tl.arange(0, BLOCK_ROWS).to(tl.int64)
        )[:, None]
        destination = tl.program_id(1).to(tl.int64)
        local_column = tl.arange(0, BLOCK_COLUMNS).to(tl.int64)[None, :]
        valid = (row < rows) & (local_column < local_width)
        source_offsets = row * padded_width + destination * local_width + local_column
        output_offsets = (destination * rows + row) * local_width + local_column
        values = tl.load(source + source_offsets, mask=valid)
        tl.store(output + output_offsets, values, mask=valid)

    @triton.jit
    def _scatter_received_bias_columns_kernel(
        received,
        canonical,
        batch_size,
        local_rows,
        middle_size,
        local_width: tl.constexpr,
        original_size,
        destination_rank,
        BLOCK_COLUMNS: tl.constexpr,
        BLOCK_MIDDLE: tl.constexpr,
    ):
        record = tl.program_id(0).to(tl.int64)
        local_row = record % local_rows
        remainder = record // local_rows
        batch = remainder % batch_size
        source_rank = remainder // batch_size
        middle = (
            tl.program_id(1).to(tl.int64) * BLOCK_MIDDLE
            + tl.arange(0, BLOCK_MIDDLE).to(tl.int64)
        )[:, None]
        local_column = tl.arange(0, BLOCK_COLUMNS).to(tl.int64)[None, :]
        global_row = source_rank * local_rows + local_row
        global_column = destination_rank * local_width + local_column
        valid = (
            (middle < middle_size)
            & (local_column < local_width)
            & (global_row < original_size)
            & (global_column < original_size)
        )
        received_offsets = (record * middle_size + middle) * local_width + local_column
        canonical_offsets = (
            (batch.to(tl.int64) * original_size + global_row.to(tl.int64)) * middle_size
            + middle.to(tl.int64)
        ) * original_size + global_column.to(tl.int64)
        values = tl.load(received + received_offsets, mask=valid)
        tl.store(canonical + canonical_offsets, values, mask=valid)

    @triton.jit
    def _gated_projection_channel_major_kernel(
        gate,
        projection,
        output,
        pair_count: tl.constexpr,
        channels: tl.constexpr,
        side: tl.constexpr,
        transpose_pair_axes: tl.constexpr,
        fp32_output: tl.constexpr,
        BLOCK_PAIRS: tl.constexpr,
        BLOCK_CHANNELS: tl.constexpr,
    ):
        output_pair = (tl.program_id(0) * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS))[
            :, None
        ]
        channel = (tl.program_id(1) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS))[
            None, :
        ]
        batch = tl.program_id(2)
        if transpose_pair_axes:
            source_pair = (output_pair % side) * side + output_pair // side
        else:
            source_pair = output_pair
        valid = (output_pair < pair_count) & (channel < channels)
        source_offset = (batch * pair_count + source_pair) * channels + channel
        output_offset = (batch * channels + channel) * pair_count + output_pair
        gate_value = tl.load(gate + source_offset, mask=valid)
        projection_value = tl.load(projection + source_offset, mask=valid)
        if fp32_output:
            gate_value = gate_value.to(tl.float32)
            projection_value = projection_value.to(tl.float32)
        tl.store(output + output_offset, gate_value * projection_value, mask=valid)

    @triton.jit
    def _pair_layout_to_channel_major_kernel(
        source,
        output,
        pair_count: tl.constexpr,
        channels: tl.constexpr,
        rows: tl.constexpr,
        columns: tl.constexpr,
        transpose_pair_axes: tl.constexpr,
        BLOCK_PAIRS: tl.constexpr,
        BLOCK_CHANNELS: tl.constexpr,
    ):
        """Copy row-major pair features into a GEMM-ready channel layout."""

        output_pair = (tl.program_id(0) * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS))[
            :, None
        ]
        channel = (tl.program_id(1) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS))[
            None, :
        ]
        batch = tl.program_id(2)
        if transpose_pair_axes:
            source_row = output_pair % rows
            source_column = output_pair // rows
            source_pair = source_row * columns + source_column
        else:
            source_pair = output_pair
        valid = (output_pair < pair_count) & (channel < channels)
        source_offset = (batch * pair_count + source_pair) * channels + channel
        output_offset = (batch * channels + channel) * pair_count + output_pair
        value = tl.load(source + source_offset, mask=valid)
        tl.store(output + output_offset, value, mask=valid)

    @triton.jit
    def _channel_major_to_pair_layout_kernel(
        source,
        output,
        pair_count: tl.constexpr,
        channels: tl.constexpr,
        rows: tl.constexpr,
        columns: tl.constexpr,
        transpose_pair_axes: tl.constexpr,
        BLOCK_PAIRS: tl.constexpr,
        BLOCK_CHANNELS: tl.constexpr,
    ):
        """Copy a GEMM-ready channel layout back to row-major pairs."""

        output_pair = (tl.program_id(0) * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS))[
            :, None
        ]
        channel = (tl.program_id(1) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS))[
            None, :
        ]
        batch = tl.program_id(2)
        if transpose_pair_axes:
            output_row = output_pair // columns
            output_column = output_pair % columns
            source_pair = output_column * rows + output_row
        else:
            source_pair = output_pair
        valid = (output_pair < pair_count) & (channel < channels)
        source_offset = (batch * channels + channel) * pair_count + source_pair
        output_offset = (batch * pair_count + output_pair) * channels + channel
        value = tl.load(source + source_offset, mask=valid)
        tl.store(output + output_offset, value, mask=valid)

    @triton.jit
    def _gated_projection_channel_major_backward_kernel(
        grad_output,
        gate,
        projection,
        gate_gradient,
        projection_gradient,
        gate_logits_gradient,
        pair_count: tl.constexpr,
        channels: tl.constexpr,
        side: tl.constexpr,
        grad_batch_stride: tl.constexpr,
        grad_channel_stride: tl.constexpr,
        grad_row_stride: tl.constexpr,
        grad_column_stride: tl.constexpr,
        output_batch_stride: tl.constexpr,
        output_row_stride: tl.constexpr,
        output_column_stride: tl.constexpr,
        output_channel_stride: tl.constexpr,
        transpose_pair_axes: tl.constexpr,
        fuse_sigmoid_backward: tl.constexpr,
        BLOCK_PAIRS: tl.constexpr,
        BLOCK_CHANNELS: tl.constexpr,
    ):
        source_pair = (tl.program_id(0) * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS))[
            :, None
        ]
        channel = (tl.program_id(1) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS))[
            None, :
        ]
        batch = tl.program_id(2)
        source_row = source_pair // side
        source_column = source_pair % side
        if transpose_pair_axes:
            output_row = source_column
            output_column = source_row
        else:
            output_row = source_row
            output_column = source_column
        valid = (source_pair < pair_count) & (channel < channels)
        source_offset = (batch * pair_count + source_pair) * channels + channel
        # Gradients are consumed by the original pair-layout projection
        # linears.  Write them directly at their source pair coordinates so
        # autograd receives a contiguous [..., row, column, channel] tensor.
        # The previous channel-major backing view forced each Linear backward
        # to clone the complete N x N x C gradient before its GEMM.
        gradient_offset = (
            batch * output_batch_stride
            + source_row * output_row_stride
            + source_column * output_column_stride
            + channel * output_channel_stride
        )
        grad_offset = (
            batch * grad_batch_stride
            + channel * grad_channel_stride
            + output_row * grad_row_stride
            + output_column * grad_column_stride
        )
        upstream = tl.load(grad_output + grad_offset, mask=valid)
        gate_value = tl.load(gate + source_offset, mask=valid)
        projection_value = tl.load(projection + source_offset, mask=valid)
        gate_gradient_value = upstream * projection_value
        if fuse_sigmoid_backward:
            # The canonical graph materializes the first multiply in the input
            # dtype before aten::sigmoid_backward consumes it.  Preserve that
            # rounding boundary even though both operations share one launch.
            gate_gradient_value = gate_gradient_value.to(gate.dtype.element_ty)
            gate_logits_value = gate_gradient_value * (1.0 - gate_value) * gate_value
            tl.store(
                gate_logits_gradient + gradient_offset,
                gate_logits_value,
                mask=valid,
            )
        else:
            tl.store(
                gate_gradient + gradient_offset,
                gate_gradient_value,
                mask=valid,
            )
        tl.store(
            projection_gradient + gradient_offset,
            upstream * gate_value,
            mask=valid,
        )


def combine_autocast_linear_input_gradients(
    gradients: tuple[torch.Tensor, ...],
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Fuse exact reverse-order BF16-to-FP32 dInput accumulation."""

    if (
        not TRITON_FOLDCP_LAYOUT_AVAILABLE
        or len(gradients) not in (2, 5)
        or output_dtype != torch.float32
        or any(
            not gradient.is_cuda
            or gradient.dtype != torch.bfloat16
            or not gradient.is_contiguous()
            or gradient.shape != gradients[0].shape
            for gradient in gradients
        )
    ):
        return None
    pointers = list(gradients)
    pointers.extend([gradients[0]] * (5 - len(pointers)))
    output = torch.empty_like(gradients[0], dtype=output_dtype)
    block = 256
    _combine_autocast_linear_input_gradients_kernel[
        (triton.cdiv(output.numel(), block),)
    ](
        *pointers,
        output,
        output.numel(),
        count=len(gradients),
        BLOCK=block,
    )
    return output


def pack_last_dim_for_all_to_all(
    tensor: torch.Tensor,
    *,
    world_size: int,
    local_width: int,
) -> torch.Tensor | None:
    """Return destination-major packed columns, or ``None`` without Triton."""

    if not TRITON_FOLDCP_LAYOUT_AVAILABLE or not tensor.is_cuda:
        return None
    if tensor.shape[-1] != world_size * local_width or not tensor.is_contiguous():
        raise ValueError("Fold-CP Triton pack requires a contiguous padded tensor.")
    output = torch.empty(
        (world_size, *tensor.shape[:-1], local_width),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    rows = tensor.numel() // tensor.shape[-1]
    block_columns = triton.next_power_of_2(local_width)
    block_rows = max(1, 1024 // block_columns)
    grid = (triton.cdiv(rows, block_rows), world_size)
    _pack_last_dim_for_all_to_all_kernel[grid](
        tensor,
        output,
        rows,
        tensor.shape[-1],
        local_width=local_width,
        BLOCK_COLUMNS=block_columns,
        BLOCK_ROWS=block_rows,
    )
    return output


def scatter_received_bias_columns(
    received: torch.Tensor,
    canonical: torch.Tensor,
    *,
    outer_dim: int,
    original_size: int,
    local_width: int,
    destination_rank: int,
) -> bool:
    """Scatter source-major received columns into canonical score strides."""

    if not TRITON_FOLDCP_LAYOUT_AVAILABLE or not received.is_cuda:
        return False
    # The Triton scatter kernel is specialized for a batch dimension before
    # the sharded outer axis.  Ending Triangle Attention can present the outer
    # axis at dimension zero, especially on a non-divisible final CP shard.
    # That is a supported mathematical layout handled by the caller's copy
    # fallback, not an invalid public input.
    if outer_dim <= 0:
        return False
    if canonical.shape[outer_dim] != original_size:
        raise ValueError("invalid canonical Fold-CP attention layout")
    batch_size = 1
    for size in canonical.shape[:outer_dim]:
        batch_size *= size
    middle_size = 1
    for size in canonical.shape[outer_dim + 1 : -1]:
        middle_size *= size
    local_rows = received.shape[outer_dim + 1]
    block_columns = triton.next_power_of_2(local_width)
    block_middle = max(1, 1024 // block_columns)
    records = received.numel() // (middle_size * local_width)
    grid = (records, triton.cdiv(middle_size, block_middle))
    _scatter_received_bias_columns_kernel[grid](
        received,
        canonical,
        batch_size,
        local_rows,
        middle_size,
        local_width=local_width,
        original_size=original_size,
        destination_rank=destination_rank,
        BLOCK_COLUMNS=block_columns,
        BLOCK_MIDDLE=block_middle,
    )
    return True


def gated_projection_to_channel_major(
    gate: torch.Tensor,
    projection: torch.Tensor,
    *,
    transpose_pair_axes: bool,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Fuse an elementwise gate with the TriangleMul contraction layout."""

    if (
        not TRITON_FOLDCP_LAYOUT_AVAILABLE
        or not gate.is_cuda
        or gate.shape != projection.shape
        or not gate.is_contiguous()
        or not projection.is_contiguous()
        or gate.shape[-3] != gate.shape[-2]
    ):
        return None
    side = gate.shape[-2]
    pair_count = side * side
    channels = gate.shape[-1]
    batch_size = gate.numel() // (pair_count * channels)
    if output_dtype is None:
        output_dtype = gate.dtype
    output = torch.empty(
        (*gate.shape[:-3], channels, side, side),
        dtype=output_dtype,
        device=gate.device,
    )
    grid = (
        triton.cdiv(pair_count, 32),
        triton.cdiv(channels, 32),
        batch_size,
    )
    _gated_projection_channel_major_kernel[grid](
        gate,
        projection,
        output,
        pair_count=pair_count,
        channels=channels,
        side=side,
        transpose_pair_axes=transpose_pair_axes,
        fp32_output=output_dtype == torch.float32,
        BLOCK_PAIRS=32,
        BLOCK_CHANNELS=32,
    )
    return output


def pair_layout_to_channel_major(
    tensor: torch.Tensor,
    *,
    transpose_pair_axes: bool,
) -> torch.Tensor | None:
    """Pack contiguous ``[..., rows, columns, channels]`` pair features.

    This is an arithmetic-free layout conversion.  In particular, it allows
    the Ring TriangleMul path to retain the canonical cuBLAS contraction while
    avoiding PyTorch's slower generic strided copy before that contraction.
    """

    if (
        not TRITON_FOLDCP_LAYOUT_AVAILABLE
        or not tensor.is_cuda
        or tensor.ndim < 3
        or not tensor.is_contiguous()
    ):
        return None
    rows, columns, channels = tensor.shape[-3:]
    pair_count = rows * columns
    batch_size = tensor.numel() // (pair_count * channels)
    if transpose_pair_axes:
        spatial_shape = (columns, rows)
    else:
        spatial_shape = (rows, columns)
    output = torch.empty(
        (*tensor.shape[:-3], channels, *spatial_shape),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    grid = (
        triton.cdiv(pair_count, 32),
        triton.cdiv(channels, 32),
        batch_size,
    )
    _pair_layout_to_channel_major_kernel[grid](
        tensor,
        output,
        pair_count=pair_count,
        channels=channels,
        rows=rows,
        columns=columns,
        transpose_pair_axes=transpose_pair_axes,
        BLOCK_PAIRS=32,
        BLOCK_CHANNELS=32,
    )
    return output


def channel_major_to_pair_layout(
    tensor: torch.Tensor,
    *,
    transpose_pair_axes: bool,
) -> torch.Tensor | None:
    """Unpack contiguous ``[..., channels, rows, columns]`` pair features."""

    if (
        not TRITON_FOLDCP_LAYOUT_AVAILABLE
        or not tensor.is_cuda
        or tensor.ndim < 3
        or not tensor.is_contiguous()
    ):
        return None
    channels, source_rows, source_columns = tensor.shape[-3:]
    if transpose_pair_axes:
        rows, columns = source_columns, source_rows
    else:
        rows, columns = source_rows, source_columns
    pair_count = rows * columns
    batch_size = tensor.numel() // (pair_count * channels)
    output = torch.empty(
        (*tensor.shape[:-3], rows, columns, channels),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    grid = (
        triton.cdiv(pair_count, 32),
        triton.cdiv(channels, 32),
        batch_size,
    )
    _channel_major_to_pair_layout_kernel[grid](
        tensor,
        output,
        pair_count=pair_count,
        channels=channels,
        rows=rows,
        columns=columns,
        transpose_pair_axes=transpose_pair_axes,
        BLOCK_PAIRS=32,
        BLOCK_CHANNELS=32,
    )
    return output


def gated_projection_channel_major_backward(
    grad_output: torch.Tensor,
    gate: torch.Tensor,
    projection: torch.Tensor,
    *,
    transpose_pair_axes: bool,
    fuse_sigmoid_backward: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None] | None:
    """Fuse the two gated-projection dgrad multiplies without relayout."""

    if (
        not TRITON_FOLDCP_LAYOUT_AVAILABLE
        or not grad_output.is_cuda
        or gate.shape != projection.shape
        or gate.shape[-3] != gate.shape[-2]
    ):
        return None
    side = gate.shape[-2]
    pair_count = side * side
    channels = gate.shape[-1]
    batch_size = gate.numel() // (pair_count * channels)
    batch_stride = grad_output.stride(-4) if grad_output.ndim >= 4 else 0
    contiguous_gradient_mode = os.environ.get(
        "FOLDCP_CONTIG_GATED_PROJECTION_GRADS", "transpose"
    ).lower()
    # The transposed projection gradients can bypass the otherwise mandatory
    # N x N x C autograd clone while preserving the canonical Linear backward
    # launch.  Doing the same for the non-transposed operand changes cuBLAS's
    # weight-gradient launch at large N and breaks bitwise parity.
    contiguous_pair_gradients = contiguous_gradient_mode in {"1", "all"} or (
        contiguous_gradient_mode in {"transpose", "transposed"} and transpose_pair_axes
    )
    if contiguous_pair_gradients:
        gate_gradient = None if fuse_sigmoid_backward else torch.empty_like(gate)
        projection_gradient = torch.empty_like(projection)
        gate_logits_gradient = torch.empty_like(gate) if fuse_sigmoid_backward else None
    else:
        gate_gradient_storage = (
            None
            if fuse_sigmoid_backward
            else torch.empty(
                (*gate.shape[:-3], channels, side, side),
                dtype=gate.dtype,
                device=gate.device,
            )
        )
        projection_gradient_storage = torch.empty(
            (*gate.shape[:-3], channels, side, side),
            dtype=gate.dtype,
            device=gate.device,
        )
        if gate_gradient_storage is None:
            gate_gradient = None
        elif transpose_pair_axes:
            gate_gradient = gate_gradient_storage.transpose(-1, -2).movedim(-3, -1)
        else:
            gate_gradient = gate_gradient_storage.movedim(-3, -1)
        if transpose_pair_axes:
            projection_gradient = projection_gradient_storage.transpose(-1, -2).movedim(
                -3, -1
            )
        else:
            projection_gradient = projection_gradient_storage.movedim(-3, -1)
        if fuse_sigmoid_backward:
            gate_logits_gradient_storage = torch.empty_like(projection_gradient_storage)
            if transpose_pair_axes:
                gate_logits_gradient = gate_logits_gradient_storage.transpose(
                    -1, -2
                ).movedim(-3, -1)
            else:
                gate_logits_gradient = gate_logits_gradient_storage.movedim(-3, -1)
        else:
            gate_logits_gradient = None
    grid = (
        triton.cdiv(pair_count, 32),
        triton.cdiv(channels, 32),
        batch_size,
    )
    _gated_projection_channel_major_backward_kernel[grid](
        grad_output,
        gate,
        projection,
        gate_gradient if gate_gradient is not None else projection_gradient,
        projection_gradient,
        (
            gate_logits_gradient
            if gate_logits_gradient is not None
            else projection_gradient
        ),
        pair_count=pair_count,
        channels=channels,
        side=side,
        grad_batch_stride=batch_stride,
        grad_channel_stride=grad_output.stride(-3),
        grad_row_stride=grad_output.stride(-2),
        grad_column_stride=grad_output.stride(-1),
        output_batch_stride=(
            projection_gradient.stride(-4) if projection_gradient.ndim >= 4 else 0
        ),
        output_row_stride=projection_gradient.stride(-3),
        output_column_stride=projection_gradient.stride(-2),
        output_channel_stride=projection_gradient.stride(-1),
        transpose_pair_axes=transpose_pair_axes,
        fuse_sigmoid_backward=fuse_sigmoid_backward,
        BLOCK_PAIRS=32,
        BLOCK_CHANNELS=32,
    )
    return gate_gradient, projection_gradient, gate_logits_gradient
