# SPDX-License-Identifier: Apache-2.0
# The compatibility operation order is derived from public OpenDDE v1.1.1;
# provenance is recorded in docs/SOURCE_MANIFEST.md.
"""PyTorch reference for a complete Triangle Attention update."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from opendde_kernel.reference.triangle_multiplication import _layer_norm, _linear


def _permute_final_dims(tensor: torch.Tensor, order: tuple[int, ...]) -> torch.Tensor:
    leading = tuple(range(tensor.ndim - len(order)))
    final = tuple(tensor.ndim - len(order) + index for index in order)
    return tensor.permute(leading + final)


def _softmax_no_cast(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if tensor.dtype is torch.bfloat16:
        with torch.autocast(device_type=tensor.device.type, enabled=False):
            return F.softmax(tensor, dim=dim)
    return F.softmax(tensor, dim=dim)


def triangle_attention_update_torch(
    x: torch.Tensor,
    *,
    starting: bool,
    mask: torch.Tensor | None,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    triangle_bias_weight: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    output_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    chunk_size: int | None = None,
    eps: float = 1e-5,
    inf: float = 1e9,
    _bias_softmax_impl=None,
    _mask_bias_softmax_impl=None,
    _pack_triangle_bias: bool = False,
    _attention_core_impl=None,
    _projected_attention_impl=None,
    _bias_projection_impl=None,
    _triangle_bias_impl=None,
    _normalized_triangle_bias_impl=None,
    _output_projection_impl=None,
    _qkv_projection_impl=None,
    _sigmoid_multiply_impl=None,
    _gated_linear_impl=None,
    _projection_input_impl=None,
    _projection_linear_factory=None,
    _preallocate_output: bool = False,
    _release_inference_workspace: bool = False,
) -> torch.Tensor:
    """Functional reference with caller-owned weights and public-P1 ordering."""

    if (_preallocate_output or _release_inference_workspace) and torch.is_grad_enabled():
        raise ValueError("Attention workspace lifetime changes are explicit no-grad experiments")
    if x.ndim < 3 or x.shape[-3] != x.shape[-2]:
        raise ValueError("x must have shape [..., N, N, C]")
    if mask is None:
        mask = x.new_ones(x.shape[:-1])
    if mask.shape != x.shape[:-1]:
        raise ValueError("mask must match x without its channel dimension")
    if triangle_bias_weight.ndim != 2:
        raise ValueError("triangle-bias weight must be a matrix")
    no_heads = triangle_bias_weight.shape[0]
    if no_heads < 1:
        raise ValueError("Triangle Attention needs at least one head")
    projection_shape = tuple(q_weight.shape)
    if (
        q_weight.ndim != 2
        or tuple(k_weight.shape) != projection_shape
        or tuple(v_weight.shape) != projection_shape
        or tuple(gate_weight.shape) != projection_shape
    ):
        raise ValueError("q/k/v/gate projection weights must have equal matrix shapes")
    if projection_shape[0] % no_heads:
        raise ValueError("projected channels must be divisible by the head count")
    if projection_shape[1] != x.shape[-1]:
        raise ValueError("projection input width must match x's channel dimension")
    if tuple(output_weight.shape) != (x.shape[-1], projection_shape[0]):
        raise ValueError("output projection shape is incompatible with x")

    if not starting:
        x = x.transpose(-2, -3)
        mask = mask.transpose(-1, -2)

    fused_triangle_bias = None
    if _normalized_triangle_bias_impl is not None:
        normalized, fused_triangle_bias = _normalized_triangle_bias_impl(
            x,
            norm_weight,
            norm_bias,
            triangle_bias_weight,
            eps,
        )
    else:
        normalized = _layer_norm(x, norm_weight, norm_bias, eps)
    if _projection_input_impl is None:
        projection_input = normalized
    else:
        projection_input = _projection_input_impl(normalized)
        # The compatibility hook is inference-only.  All following projections
        # consume the shared converted tensor, so retaining the wider LayerNorm
        # output would only increase the live N^2*C footprint.
        del normalized
    mask_bias = (
        None
        if _mask_bias_softmax_impl is not None
        else (inf * (mask - 1))[..., :, None, None, :]
    )
    # The detached storage is shared, but every projection still attaches its
    # own cast-back edge to the original full/chunk input. Never split a shared
    # differentiable cast: that would change gradient accumulation precision.
    projection_cache = (
        projection_input.detach().to(dtype=torch.bfloat16)
        if _projection_linear_factory is not None and not projection_input.is_leaf
        else None
    )
    if fused_triangle_bias is not None:
        triangle_bias = fused_triangle_bias
    elif _triangle_bias_impl is not None:
        triangle_bias = _triangle_bias_impl(
            x,
            norm_weight,
            norm_bias,
            triangle_bias_weight,
            eps,
        )
    else:
        if _bias_projection_impl is not None:
            bias_projection = _bias_projection_impl(
                projection_input, triangle_bias_weight
            )
        else:
            bias_projection = (
                _projection_linear_factory(projection_input, projection_cache)(triangle_bias_weight)
                if _projection_linear_factory is not None
                else _linear(projection_input, triangle_bias_weight)
            )
        triangle_bias = _permute_final_dims(
            bias_projection,
            (2, 0, 1),
        ).unsqueeze(-4)
        del bias_projection
    if _pack_triangle_bias:
        triangle_bias = triangle_bias.contiguous()

    hidden = projection_shape[0] // no_heads

    def run_attention(
        query_input: torch.Tensor,
        key_value_input: torch.Tensor,
        local_mask: torch.Tensor,
        local_mask_bias: torch.Tensor | None,
        local_triangle_bias: torch.Tensor,
        local_projection_cache: torch.Tensor | None,
    ) -> torch.Tensor:
        # Keep query and key/value split edges distinct, as in the public
        # chunker. Only repeated casts within each local branch share storage.
        query_linear = (
            _projection_linear_factory(query_input, local_projection_cache)
            if _projection_linear_factory is not None
            else lambda weight: _linear(query_input, weight)
        )
        key_value_linear = (
            query_linear if query_input is key_value_input else (
                _projection_linear_factory(key_value_input, local_projection_cache)
                if _projection_linear_factory is not None
                else lambda weight: _linear(key_value_input, weight)
            )
        )

        def project(linear, weight: torch.Tensor) -> torch.Tensor:
            projected = linear(weight)
            projected = projected.view(
                projected.shape[:-1] + (no_heads, hidden)
            )
            return projected.transpose(-2, -3)

        if _qkv_projection_impl is None:
            query = project(query_linear, q_weight)
            key = project(key_value_linear, k_weight)
            value = project(key_value_linear, v_weight)
        else:
            query, key, value = _qkv_projection_impl(
                query_input, q_weight, k_weight, v_weight
            )
            query, key, value = (
                projected.view(projected.shape[:-1] + (no_heads, hidden))
                .transpose(-2, -3)
                for projected in (query, key, value)
            )
        if _projected_attention_impl is not None:
            # External backends receive the projected Q/K/V tensors before
            # OpenDDE-Kernel applies its Torch-reference scaling and K transpose.
            # This lets a backend preserve its own documented scale contract
            # without undoing a rounded in-place division.
            update = _projected_attention_impl(
                query,
                key,
                value,
                local_mask,
                local_triangle_bias,
                inf,
            ).transpose(-2, -3)
            # The projected tensors are dead after an external core.  Releasing
            # their views here lets a packed owner die before gate/output
            # temporaries are materialized.  Autograd retains saved tensors.
            del query, key, value
        elif _attention_core_impl is not None:
            query /= math.sqrt(hidden)
            key = _permute_final_dims(key, (1, 0))
            update = _attention_core_impl(query, key, value, local_mask_bias,
                                          local_triangle_bias).transpose(-2, -3)
        else:
            query /= math.sqrt(hidden)
            key = _permute_final_dims(key, (1, 0))
            attention = torch.matmul(query, key)
            if _mask_bias_softmax_impl is not None:
                attention = _mask_bias_softmax_impl(
                    attention,
                    local_mask[..., :, None, None, :],
                    local_triangle_bias,
                    inf,
                )
            elif _bias_softmax_impl is None:
                assert local_mask_bias is not None
                attention += local_mask_bias
                attention += local_triangle_bias
                attention = _softmax_no_cast(attention, -1)
            else:
                attention = _bias_softmax_impl(attention, local_mask_bias, local_triangle_bias)
            update = torch.matmul(attention, value).transpose(-2, -3)

        if _gated_linear_impl is not None:
            update = _gated_linear_impl(
                query_input,
                gate_weight,
                update.reshape(update.shape[:-2] + (no_heads * hidden,)),
            ).view(update.shape)
        else:
            gate_logits = query_linear(gate_weight)
            gate_logits = gate_logits.view(
                gate_logits.shape[:-1] + (no_heads, hidden)
            )
            if _sigmoid_multiply_impl is None:
                update = update * torch.sigmoid(gate_logits)
            else:
                update = _sigmoid_multiply_impl(update, gate_logits)
        update = update.reshape(update.shape[:-2] + (no_heads * hidden,))
        if _output_projection_impl is not None:
            # inference hook: the output GEMM with its own epilogue (e.g. the pair residual added in place, ops.residual_projection)
            return _output_projection_impl(update, output_weight)
        return _linear(update, output_weight)

    if chunk_size is None:
        update = run_attention(
            projection_input,
            projection_input,
            mask,
            mask_bias,
            triangle_bias,
            projection_cache,
        )
    else:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive or None")
        batch_shape = projection_input.shape[:-2]
        flat_batch = math.prod(batch_shape)
        flat_query = projection_input.reshape(-1, *projection_input.shape[-2:])
        flat_key_value = projection_input.reshape(-1, *projection_input.shape[-2:])
        flat_mask = mask.reshape(-1, mask.shape[-1])
        flat_mask_bias = (
            None
            if mask_bias is None
            else mask_bias.reshape(-1, *mask_bias.shape[-3:])
        )
        # Match the public chunker's broadcast/reshape graph, including the
        # backward reduction order across batch and triangle rows. A single
        # shared bias remains a broadcast view. For multiple real batches,
        # expand+reshape can materialize B*N*H*N*N (as in the public baseline);
        # the future native bias path must avoid that without changing dBias.
        bias_batch_shape = triangle_bias.shape[:len(batch_shape)]
        prepared_bias = triangle_bias
        if math.prod(bias_batch_shape) != 1:
            prepared_bias = prepared_bias.expand(batch_shape + triangle_bias.shape[-3:])
        flat_triangle_bias = prepared_bias.reshape(-1, *triangle_bias.shape[-3:])
        query_chunks = flat_query.split(chunk_size, dim=0)
        key_value_chunks = flat_key_value.split(chunk_size, dim=0)
        projection_cache_chunks = (
            (None,) * len(query_chunks)
            if projection_cache is None
            else projection_cache.reshape(-1, *projection_cache.shape[-2:]).split(chunk_size, dim=0)
        )
        mask_chunks = flat_mask.split(chunk_size, dim=0)
        mask_bias_chunks = (
            (None,) * len(query_chunks)
            if flat_mask_bias is None
            else flat_mask_bias.split(chunk_size, dim=0)
        )
        triangle_bias_chunks = (
            (flat_triangle_bias,) * len(query_chunks)
            if flat_triangle_bias.shape[0] == 1
            else flat_triangle_bias.split(chunk_size, dim=0)
        )
        # One multi-output split reconstructs each input gradient once.  A
        # slice inside every iteration makes autograd allocate, zero and add a
        # full-sized gradient tensor for every chunk.  Concatenating the
        # disjoint outputs likewise removes the CopySlices backward chain while
        # retaining the public chunk order and exact values.
        output_chunks = []
        output_buffer = None
        output_offset = 0
        for (
            query_chunk,
            key_value_chunk,
            mask_chunk,
            mask_bias_chunk,
            triangle_bias_chunk,
            projection_cache_chunk,
        ) in zip(
            query_chunks,
            key_value_chunks,
            mask_chunks,
            mask_bias_chunks,
            triangle_bias_chunks,
            projection_cache_chunks,
        ):
            output_chunk = run_attention(
                query_chunk,
                key_value_chunk,
                mask_chunk,
                mask_bias_chunk,
                triangle_bias_chunk,
                projection_cache_chunk,
            )
            if _preallocate_output:
                if len(query_chunks) == 1:
                    # The complete output already has the requested layout.
                    output_buffer = output_chunk
                else:
                    if output_buffer is None:
                        output_buffer = output_chunk.new_empty(
                            (flat_batch,) + output_chunk.shape[1:]
                        )
                    count = output_chunk.shape[0]
                    output_buffer.narrow(0, output_offset, count).copy_(output_chunk)
                    output_offset += count
                # No arithmetic or reduction is performed by the assembly.
                # Drop this chunk before computing the next one.
                del output_chunk
            else:
                output_chunks.append(output_chunk)
        if _preallocate_output:
            if output_buffer is None:
                raise ValueError("Triangle Attention cannot have an empty batch")
            update = output_buffer
        else:
            if not output_chunks:
                raise ValueError("Triangle Attention cannot have an empty batch")
            if _release_inference_workspace:
                # All projections have finished. Drop every view owning the
                # normalized input before cat allocates the final output.
                # No early full-output allocation or autograd graph change.
                if _projection_input_impl is None:
                    del normalized
                del projection_input, projection_cache
                del flat_query, flat_key_value, query_chunks, key_value_chunks
                del projection_cache_chunks, query_chunk, key_value_chunk, projection_cache_chunk
            update = torch.cat(output_chunks, dim=0)
        update = update.view(batch_shape + update.shape[1:])

    if not starting:
        update = update.transpose(-2, -3)
    return update
