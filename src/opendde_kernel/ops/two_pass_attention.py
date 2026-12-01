#!/usr/bin/env python3
"""Bounded two-pass BF16 Triangle Attention for OpenDDE-Kernel Fast mode.

The core intentionally performs two QK traversals: the first computes final
row statistics, and the second rounds the globally-normalised probability to
BF16 before a tensor-core PV. It never materialises an N x N score tensor in
global memory. Experimental denominator and saved-state variants remain
private controls; the public policy selects only the validated default.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from opendde_kernel.backends.bioir import _backend, _canonical_inputs


_COMPILED_SAVED_PROBABILITY_BACKWARD = None
_COMPILED_SAVED_PROBABILITY_EXACT_SOFTMAX_BACKWARD = None
_COMPILED_SAVED_PROBABILITY_GRAD_SCORE = None
_COMPILED_SAVED_PROBABILITY_QK_GRADS = None
_SAVED_PROBABILITY_SIDE_STREAMS = {}
_SAVED_PROBABILITY_FLASH_STATE_LIBRARIES: set[str] = set()
_RESEARCH_FLASH_BACKWARD_LIBRARIES: set[str] = set()
_LOADED_PROBABILITY_CONSUMER_LIBRARIES: set[str] = set()
_LOADED_FLASH_FINAL_LIBRARIES: set[str] = set()
_LOGGED_METADATA_PV_GEOMETRIES: set[tuple[object, ...]] = set()
_METADATA_PV_SCHEDULE_CACHE: dict[tuple[object, ...], object] = {}
_CAPTURED_CANONICAL_GEOMETRIES: set[tuple[int, ...]] = set()
_DEBUG_TWO_PASS_BACKWARD_CALLS = 0


@triton.jit
def _stats_to_flash_lse_kernel(
    stats_ptr,
    lse_ptr,
    elements,
    OUTER: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < elements
    query = offsets % N
    head = (offsets // N) % HEADS
    outer = offsets // (N * HEADS)
    # stats is contiguous [1, outer, query, head, {max, denominator}]
    stats_offset = ((outer * N + query) * HEADS + head) * 2
    maximum = tl.load(stats_ptr + stats_offset, mask=mask)
    denominator = tl.load(stats_ptr + stats_offset + 1, mask=mask)
    tl.store(lse_ptr + offsets, maximum + tl.log(denominator), mask=mask)


def _stats_to_flash_lse(stats: torch.Tensor) -> torch.Tensor:
    if stats.shape[0] != 1 or not stats.is_contiguous():
        raise ValueError("Flash LSE bridge requires contiguous batch=1 stats")
    _, outer, sequence, heads, width = stats.shape
    if width != 2:
        raise ValueError("stats must end in {maximum, denominator}")
    lse = torch.empty(
        (outer, heads, sequence), device=stats.device, dtype=torch.float32
    )
    elements = outer * heads * sequence
    _stats_to_flash_lse_kernel[(triton.cdiv(elements, 256),)](
        stats,
        lse,
        elements,
        OUTER=outer,
        N=sequence,
        HEADS=heads,
        BLOCK=256,
        num_warps=4,
    )
    return lse


def _load_probability_consumer_library(path: str) -> None:
    resolved = str(Path(path).expanduser().resolve())
    if resolved in _LOADED_PROBABILITY_CONSUMER_LIBRARIES:
        return
    torch.ops.load_library(resolved)
    _LOADED_PROBABILITY_CONSUMER_LIBRARIES.add(resolved)


def _load_flash_final_library(path: str) -> None:
    """Load one isolated public-Flash final-LSE research implementation."""

    if path in _LOADED_FLASH_FINAL_LIBRARIES:
        return
    resolved = str(Path(path).expanduser().resolve())
    if resolved in _LOADED_FLASH_FINAL_LIBRARIES:
        return
    torch.ops.load_library(resolved)
    _LOADED_FLASH_FINAL_LIBRARIES.add(resolved)


def _metadata_selected_pv_schedule(
    query: torch.Tensor,
    value: torch.Tensor,
):
    """Return the validated Torch PV family for a research Fast dispatch.

    This is deliberately opt-in until the real E2E gate passes.  The metadata
    probe observes the active CUDA/cuBLASLt runtime; the conservative mapping
    in exact_attention returns None for every family that has not independently
    reproduced Torch's BF16 PV result.
    """

    if os.environ.get("LIFERNEL_RESEARCH_METADATA_PV_DISPATCH", "0") != "1":
        return None
    library = os.environ.get("LIFERNEL_RESEARCH_METADATA_PV_LIBRARY", "")
    if not library:
        raise ValueError(
            "LIFERNEL_RESEARCH_METADATA_PV_LIBRARY is required for metadata PV dispatch"
        )
    from opendde_kernel.ops.exact_attention import (
        select_exact_attention_schedule_for_contiguous_geometry,
    )

    batch, outer, sequence, heads, dimension = query.shape
    cache_key = (
        library,
        str(value.device),
        value.dtype,
        tuple(value.shape),
        tuple(value.stride()),
    )
    if cache_key not in _METADATA_PV_SCHEDULE_CACHE:
        _METADATA_PV_SCHEDULE_CACHE[cache_key] = (
            select_exact_attention_schedule_for_contiguous_geometry(
                value,
                metadata_library_path=library,
                batches=batch * outer * heads,
                keys=sequence,
                queries=sequence,
                head_dim=dimension,
            )
        )
    schedule = _METADATA_PV_SCHEDULE_CACHE[cache_key]
    if os.environ.get("LIFERNEL_RESEARCH_LOG_PV_SCHEDULE", "0") == "1":
        key = (batch, outer, sequence, heads, dimension, schedule)
        if key not in _LOGGED_METADATA_PV_GEOMETRIES:
            _LOGGED_METADATA_PV_GEOMETRIES.add(key)
            print(
                "OpenDDE-Kernel metadata PV schedule: "
                f"shape={tuple(query.shape)} schedule={schedule}",
                flush=True,
            )
    return schedule


@triton.jit
def _saved_probability_softmax_backward_kernel(
    grad_probability_ptr,
    probability_ptr,
    grad_score_ptr,
    n_elements: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One owner program reproduces the full-row softmax derivative.

    This research boundary deliberately consumes the BF16 probability saved by
    the forward pass.  Unlike the Flash-style backward it neither reconstructs
    probability with exp2 nor substitutes dO.O for sum(dP * P).
    """
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_N)
    mask = columns < n_elements
    offsets = row * n_elements + columns
    probability = tl.load(probability_ptr + offsets, mask=mask, other=0.0)
    grad_probability = tl.load(
        grad_probability_ptr + offsets, mask=mask, other=0.0
    )
    # PyTorch's BF16 CUDA path first materialises tmp = grad * output in
    # output dtype, then reduces tmp in FP32 and evaluates tmp - output * sum.
    # Keeping this otherwise surprising BF16 boundary is essential: the
    # algebraically equivalent P * (dP - sum(dP*P)) is not numerically equal.
    grad_probability_probability = (
        grad_probability.to(tl.float32) * probability.to(tl.float32)
    ).to(tl.bfloat16)
    delta = tl.sum(
        grad_probability_probability.to(tl.float32), axis=0
    )
    grad_score = grad_probability_probability.to(tl.float32) - (
        probability.to(tl.float32) * delta
    )
    tl.store(grad_score_ptr + offsets, grad_score, mask=mask)


@triton.jit
def _saved_probability_softmax_backward_packed_kernel(
    grad_probability_ptr,
    probability_ptr,
    grad_score_ptr,
    rows,
    n_elements: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Process several independent rows per CTA without changing row math."""
    row_ids = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.arange(0, BLOCK_N)
    mask = (row_ids[:, None] < rows) & (columns[None, :] < n_elements)
    offsets = row_ids[:, None] * n_elements + columns[None, :]
    probability = tl.load(probability_ptr + offsets, mask=mask, other=0.0)
    grad_probability = tl.load(
        grad_probability_ptr + offsets, mask=mask, other=0.0
    )
    tmp = (
        grad_probability.to(tl.float32) * probability.to(tl.float32)
    ).to(tl.bfloat16)
    delta = tl.sum(tmp.to(tl.float32), axis=1)
    grad_score = tmp.to(tl.float32) - probability.to(tl.float32) * delta[:, None]
    tl.store(grad_score_ptr + offsets, grad_score, mask=mask)


def _triton_saved_probability_softmax_backward(grad_probability, probability):
    if not grad_probability.is_contiguous() or not probability.is_contiguous():
        raise ValueError("saved-P Triton softmax requires contiguous rows")
    n_elements = probability.shape[-1]
    rows = probability.numel() // n_elements
    grad_score = torch.empty_like(probability)
    block_n = triton.next_power_of_2(n_elements)
    num_warps = int(os.environ.get(
        "LIFERNEL_RESEARCH_SAVED_P_TRITON_WARPS",
        "8" if block_n >= 512 else "4",
    ))
    block_m = int(os.environ.get("LIFERNEL_RESEARCH_SAVED_P_TRITON_BLOCK_M", "1"))
    if block_m == 1:
        _saved_probability_softmax_backward_kernel[(rows,)](
            grad_probability,
            probability,
            grad_score,
            n_elements,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    else:
        _saved_probability_softmax_backward_packed_kernel[
            (triton.cdiv(rows, block_m),)
        ](
            grad_probability,
            probability,
            grad_score,
            rows,
            n_elements,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    return grad_score


@triton.jit
def _saved_probability_dp_softmax_kernel(
    dout_ptr,
    value_ptr,
    probability_ptr,
    grad_score_ptr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fuse dP=dO@V.T with Torch-semantics BF16 softmax backward.

    A program owns one (batch, outer, head, query) row.  It keeps dO in
    registers, computes dP directly from V, and never materialises the
    O(N^3) dP tensor.  BF16 tmp=dP*P is still materialised in registers before
    the FP32 row reduction, preserving the numerical boundary established by
    the accepted saved-P path.
    """
    row = tl.program_id(0)
    query = row % N
    group = row // N
    dims = tl.arange(0, D)
    dout = tl.load(dout_ptr + (group * N + query) * D + dims)

    delta = tl.zeros((), tl.float32)
    for key_start in range(0, N, BLOCK_N):
        keys = key_start + tl.arange(0, BLOCK_N)
        key_mask = keys < N
        value_offsets = (group * N + keys[:, None]) * D + dims[None, :]
        value = tl.load(value_ptr + value_offsets, mask=key_mask[:, None], other=0.0)
        dp = tl.sum(
            value.to(tl.float32) * dout[None, :].to(tl.float32), axis=1
        ).to(tl.bfloat16)
        p_offsets = row * N + keys
        p = tl.load(probability_ptr + p_offsets, mask=key_mask, other=0.0)
        tmp = (dp.to(tl.float32) * p.to(tl.float32)).to(tl.bfloat16)
        delta += tl.sum(tl.where(key_mask, tmp.to(tl.float32), 0.0), axis=0)

    for key_start in range(0, N, BLOCK_N):
        keys = key_start + tl.arange(0, BLOCK_N)
        key_mask = keys < N
        value_offsets = (group * N + keys[:, None]) * D + dims[None, :]
        value = tl.load(value_ptr + value_offsets, mask=key_mask[:, None], other=0.0)
        dp = tl.sum(
            value.to(tl.float32) * dout[None, :].to(tl.float32), axis=1
        ).to(tl.bfloat16)
        p_offsets = row * N + keys
        p = tl.load(probability_ptr + p_offsets, mask=key_mask, other=0.0)
        tmp = (dp.to(tl.float32) * p.to(tl.float32)).to(tl.bfloat16)
        ds = tmp.to(tl.float32) - p.to(tl.float32) * delta
        tl.store(grad_score_ptr + p_offsets, ds, mask=key_mask)


def _triton_saved_probability_dp_softmax(dout, value, probability):
    if not dout.is_contiguous() or not value.is_contiguous() or not probability.is_contiguous():
        raise ValueError("fused saved-P dP/softmax requires contiguous inputs")
    n = probability.shape[-1]
    d = dout.shape[-1]
    rows = probability.numel() // n
    grad_score = torch.empty_like(probability)
    block_n = int(os.environ.get("LIFERNEL_RESEARCH_SAVED_P_FUSED_BLOCK_N", "64"))
    _saved_probability_dp_softmax_kernel[(rows,)](
        dout,
        value,
        probability,
        grad_score,
        N=n,
        D=d,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return grad_score


@triton.jit
def _saved_probability_delta_tensorcore_kernel(
    dout_ptr,
    value_ptr,
    probability_ptr,
    delta_ptr,
    N: tl.constexpr,
    D: tl.constexpr,
    N_ROUNDED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Produce the Torch-semantics softmax row reduction without storing dP.

    One program owns BLOCK_M query rows from one flattened
    (batch, outer, head) group. dP tiles are formed on tensor cores, rounded
    to BF16 at the public softmax-backward boundary, multiplied by the saved
    BF16 probability, and reduced immediately. Only one FP32 scalar per row
    reaches global memory; the O(N^3) dP/dS workspace is absent.
    """
    group = tl.program_id(0)
    query = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, D)
    query_mask = query < N
    dout_offsets = (group * N + query[:, None]) * D + dims[None, :]
    dout = tl.load(
        dout_ptr + dout_offsets,
        mask=query_mask[:, None],
        other=0.0,
    )
    delta = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for key_start in range(0, N, BLOCK_N):
        key = key_start + tl.arange(0, BLOCK_N)
        key_mask = key < N
        value_offsets = (group * N + key[:, None]) * D + dims[None, :]
        value = tl.load(
            value_ptr + value_offsets,
            mask=key_mask[:, None],
            other=0.0,
        )
        # The frozen Torch path materialises the BF16 GEMM result before the
        # probability product.
        dp = tl.dot(
            dout,
            tl.trans(value),
            out_dtype=tl.float32,
        ).to(tl.bfloat16)
        probability_offsets = (
            group * N * N + query[:, None] * N + key[None, :]
        )
        probability = tl.load(
            probability_ptr + probability_offsets,
            mask=query_mask[:, None] & key_mask[None, :],
            other=0.0,
        )
        product = (
            dp.to(tl.float32) * probability.to(tl.float32)
        ).to(tl.bfloat16)
        delta += tl.sum(
            tl.where(
                query_mask[:, None] & key_mask[None, :],
                product.to(tl.float32),
                0.0,
            ),
            axis=1,
        )
    tl.store(
        delta_ptr + group * N_ROUNDED + query,
        delta,
        mask=query_mask,
    )


def _triton_saved_probability_delta(dout, value, probability):
    """Return padded FP32 sum(round_bf16(dP) * P) rows for Flash bwd."""
    if not dout.is_contiguous() or not value.is_contiguous():
        raise ValueError("saved-P delta producer requires contiguous dO/V")
    if not probability.is_contiguous():
        raise ValueError("saved-P delta producer requires contiguous probability")
    n = probability.shape[-1]
    d = dout.shape[-1]
    if d != 32:
        raise ValueError("saved-P delta producer currently supports head_dim=32")
    groups = probability.numel() // (n * n)
    n_rounded = triton.cdiv(n, 128) * 128
    delta = torch.zeros(
        (groups, n_rounded), device=probability.device, dtype=torch.float32
    )
    block_m = int(os.environ.get(
        "LIFERNEL_RESEARCH_SAVED_P_DELTA_BLOCK_M", "16"
    ))
    block_n = int(os.environ.get(
        "LIFERNEL_RESEARCH_SAVED_P_DELTA_BLOCK_N", "64"
    ))
    _saved_probability_delta_tensorcore_kernel[
        (groups, triton.cdiv(n, block_m))
    ](
        dout,
        value,
        probability,
        delta,
        N=n,
        D=d,
        N_ROUNDED=n_rounded,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return delta


@torch.compiler.disable
def _exact_saved_probability_softmax_backward(grad_probability, probability):
    return torch.ops.aten._softmax_backward_data(
        grad_probability,
        probability,
        -1,
        probability.dtype,
    )


def _saved_probability_grad_score(dout, value, probability):
    grad_probability = torch.matmul(dout, value.transpose(-1, -2))
    return _triton_saved_probability_softmax_backward(
        grad_probability.contiguous(), probability.contiguous()
    )


def _saved_probability_qk_grads(query, key, grad_score, query_scale: float):
    scaled_query = (query.float() * query_scale).to(query.dtype)
    query_grad = torch.matmul(grad_score, key) * query_scale
    key_grad = torch.matmul(grad_score.transpose(-1, -2), scaled_query)
    return query_grad, key_grad


def _saved_probability_backward_overlap(
    query, key, value, probability, grad_output, query_scale: float
):
    """Overlap the two independent branches without changing kernel math."""
    global _COMPILED_SAVED_PROBABILITY_GRAD_SCORE
    global _COMPILED_SAVED_PROBABILITY_QK_GRADS
    q = query.permute(0, 1, 3, 2, 4).contiguous()
    k = key.permute(0, 1, 3, 2, 4).contiguous()
    v = value.permute(0, 1, 3, 2, 4).contiguous()
    dout = grad_output.permute(0, 1, 3, 2, 4).contiguous()
    probability = probability.contiguous()
    if _COMPILED_SAVED_PROBABILITY_GRAD_SCORE is None:
        _COMPILED_SAVED_PROBABILITY_GRAD_SCORE = torch.compile(
            _saved_probability_grad_score, fullgraph=True, dynamic=False
        )
    if _COMPILED_SAVED_PROBABILITY_QK_GRADS is None:
        _COMPILED_SAVED_PROBABILITY_QK_GRADS = torch.compile(
            _saved_probability_qk_grads, fullgraph=True, dynamic=False
        )
    device_index = query.device.index
    side_stream = _SAVED_PROBABILITY_SIDE_STREAMS.get(device_index)
    if side_stream is None:
        side_stream = torch.cuda.Stream(device=query.device)
        _SAVED_PROBABILITY_SIDE_STREAMS[device_index] = side_stream
    current_stream = torch.cuda.current_stream(query.device)
    side_stream.wait_stream(current_stream)
    with torch.cuda.stream(side_stream):
        value_grad = torch.matmul(probability.transpose(-1, -2), dout)
    grad_score = _COMPILED_SAVED_PROBABILITY_GRAD_SCORE(
        dout, v, probability
    )
    grad_score_ready = torch.cuda.Event()
    grad_score_ready.record(current_stream)
    with torch.cuda.stream(side_stream):
        side_stream.wait_event(grad_score_ready)
        bias_grad = grad_score.sum(dim=1)
    query_grad, key_grad = _COMPILED_SAVED_PROBABILITY_QK_GRADS(
        q, k, grad_score, query_scale
    )
    current_stream.wait_stream(side_stream)
    return query_grad, key_grad, value_grad, bias_grad


def _saved_probability_backward_flash_state(
    query,
    key,
    value,
    bias,
    probability,
    grad_output,
    output,
    lse,
    query_scale: float,
):
    """Feed precise saved-P/dS state to OpenDDE-Kernel's Flash consumer.

    This research route preserves the frozen BF16 softmax-backward boundary.
    It delegates only the three gradient contractions and dBias reduction to
    the CUTLASS/Flash mainloop, so speed and numerical changes remain locally
    attributable before the implementation is considered for product use.
    """

    library = os.environ.get("LIFERNEL_RESEARCH_SAVED_P_FLASH_STATE_LIBRARY", "")
    if not library:
        raise ValueError(
            "LIFERNEL_RESEARCH_SAVED_P_FLASH_STATE_LIBRARY is required"
        )
    resolved = str(Path(library).expanduser().resolve())
    if resolved not in _SAVED_PROBABILITY_FLASH_STATE_LIBRARIES:
        torch.ops.load_library(resolved)
        _SAVED_PROBABILITY_FLASH_STATE_LIBRARIES.add(resolved)

    batch, outer, sequence, heads, channels = query.shape
    flat_batch = batch * outer
    q_flash = query.reshape(flat_batch, sequence, heads, channels)
    k_flash = key.reshape(flat_batch, sequence, heads, channels)
    v_flash = value.reshape(flat_batch, sequence, heads, channels)
    out_flash = output.reshape(flat_batch, sequence, heads, channels)
    dout_flash = grad_output.reshape(
        flat_batch, sequence, heads, channels
    ).contiguous()
    probability_flash = probability.reshape(
        flat_batch, heads, sequence, sequence
    ).contiguous()

    value_head_major = v_flash.permute(0, 2, 1, 3)
    dout_head_major = dout_flash.permute(0, 2, 1, 3)
    use_delta_only = os.environ.get(
        "LIFERNEL_RESEARCH_SAVED_P_FLASH_DELTA_ONLY", "0"
    ) == "1"
    if use_delta_only:
        precomputed_delta = _triton_saved_probability_delta(
            dout_head_major.contiguous(),
            value_head_major.contiguous(),
            probability_flash,
        ).reshape(flat_batch, heads, -1)
        grad_score = None
    else:
        grad_probability = torch.matmul(
            dout_head_major, value_head_major.transpose(-1, -2)
        )
        grad_score = torch.ops.aten._softmax_backward_data(
            grad_probability,
            probability_flash,
            -1,
            probability_flash.dtype,
        ).contiguous()
        precomputed_delta = None
    lse_flash = lse.reshape(flat_batch, sequence, heads).permute(
        0, 2, 1
    ).contiguous()
    flash_backward = torch.ops.lifernel_flash_pair_bias_probe.backward
    if use_delta_only:
        # The precomputed-delta research binary predates the optional saved-dS
        # argument and intentionally exposes the narrower ten-argument ABI.
        result = flash_backward(
            q_flash,
            k_flash,
            v_flash,
            bias[0].float(),
            lse_flash,
            out_flash,
            dout_flash,
            float(query_scale),
            precomputed_delta,
            probability_flash,
        )
    else:
        result = flash_backward(
            q_flash,
            k_flash,
            v_flash,
            bias[0].float(),
            lse_flash,
            out_flash,
            dout_flash,
            float(query_scale),
            None,
            probability_flash,
            grad_score,
        )
    q_grad, k_grad, v_grad, bias_grad = result[:4]
    return (
        q_grad.reshape(batch, outer, sequence, heads, channels).permute(
            0, 1, 3, 2, 4
        ),
        k_grad.reshape(batch, outer, sequence, heads, channels).permute(
            0, 1, 3, 2, 4
        ),
        v_grad.reshape(batch, outer, sequence, heads, channels).permute(
            0, 1, 3, 2, 4
        ),
        bias_grad.unsqueeze(0),
    )


def _saved_probability_backward(
    query,
    key,
    value,
    bias,
    probability,
    grad_output,
    query_scale: float,
    force_contiguous: bool,
    exact_softmax: bool,
    triton_softmax: bool = False,
    output=None,
    lse=None,
):
    if os.environ.get("LIFERNEL_RESEARCH_SAVED_P_FLASH_STATE", "0") == "1":
        if output is None or lse is None:
            raise ValueError("saved-state Flash backward requires output and lse")
        return _saved_probability_backward_flash_state(
            query,
            key,
            value,
            bias,
            probability,
            grad_output,
            output,
            lse,
            query_scale,
        )
    if os.environ.get("LIFERNEL_RESEARCH_SAVED_P_FLASH", "0") == "1":
        if output is None or lse is None:
            raise ValueError("saved-P Flash backward requires output and lse")
        batch, outer, sequence, heads, channels = query.shape
        q_flash = query.reshape(batch * outer, sequence, heads, channels)
        k_flash = key.reshape(batch * outer, sequence, heads, channels)
        v_flash = value.reshape(batch * outer, sequence, heads, channels)
        out_flash = output.reshape(batch * outer, sequence, heads, channels)
        dout_flash = grad_output.reshape(
            batch * outer, sequence, heads, channels
        ).contiguous()
        p_flash = probability.reshape(
            batch * outer, heads, sequence, sequence
        ).contiguous()
        lse_flash = lse.reshape(batch * outer, heads, sequence).contiguous()
        from opendde_kernel.ops.flash_pair_bias_backward import (
            flash_pair_bias_backward,
        )

        dq, dk, dv, dbias = (
            flash_pair_bias_backward(
                q_flash,
                k_flash,
                v_flash,
                # Triangle pair bias is shared across the outer dimension.
                # The current research wrapper supports batch=1 here.
                torch.zeros(
                    heads, sequence, sequence,
                    device=query.device, dtype=torch.float32,
                ),
                lse_flash,
                out_flash,
                dout_flash,
                query_scale,
                saved_probability=p_flash,
            )
        )
        return (
            dq.reshape(batch, outer, sequence, heads, channels)
                .permute(0, 1, 3, 2, 4),
            dk.reshape(batch, outer, sequence, heads, channels)
                .permute(0, 1, 3, 2, 4),
            dv.reshape(batch, outer, sequence, heads, channels)
                .permute(0, 1, 3, 2, 4),
            dbias.unsqueeze(0),
        )
    q = query.permute(0, 1, 3, 2, 4)
    k = key.permute(0, 1, 3, 2, 4)
    v = value.permute(0, 1, 3, 2, 4)
    dout = grad_output.permute(0, 1, 3, 2, 4)
    if os.environ.get("LIFERNEL_RESEARCH_SAVED_P_OVERLAP", "0") == "1":
        return _saved_probability_backward_overlap(
            query, key, value, probability, grad_output, query_scale
        )
    if os.environ.get("LIFERNEL_RESEARCH_SAVED_P_NATIVE", "0") == "1":
        return torch.ops.lifernel_saved_probability_probe.backward(
            q, k, v, probability, dout, query_scale
        )
    if force_contiguous:
        q, k, v, dout = (item.contiguous() for item in (q, k, v, dout))
    fused_dp_softmax = os.environ.get(
        "LIFERNEL_RESEARCH_SAVED_P_FUSED_DP_SOFTMAX", "0"
    ) == "1"
    cuda_softmax = os.environ.get(
        "LIFERNEL_RESEARCH_SAVED_P_CUDA_SOFTMAX", "0"
    ) == "1"
    fused_softmax_bias = os.environ.get(
        "LIFERNEL_RESEARCH_SAVED_P_FUSED_SOFTMAX_BIAS", "0"
    ) == "1"
    fused_gradient_consumer = os.environ.get(
        "LIFERNEL_RESEARCH_SAVED_P_FUSED_GRADIENT_CONSUMER", "0"
    ) == "1"
    grad_probability = None if fused_dp_softmax else torch.matmul(
        dout, v.transpose(-1, -2)
    )
    if fused_dp_softmax:
        grad_score = _triton_saved_probability_dp_softmax(
            dout.contiguous(), v.contiguous(), probability.contiguous()
        )
    elif fused_softmax_bias:
        grad_score, bias_grad = torch.ops.lifernel_saved_p_bias.backward(
            grad_probability.contiguous(), probability.contiguous()
        )
    elif cuda_softmax:
        grad_score = torch.ops.lifernel.softmax_backward_fused(
            grad_probability.contiguous(), probability.contiguous()
        )
    elif triton_softmax:
        grad_score = _triton_saved_probability_softmax_backward(
            grad_probability.contiguous(), probability.contiguous()
        )
    elif exact_softmax:
        grad_score = _exact_saved_probability_softmax_backward(
            grad_probability, probability
        )
    else:
        grad_score = torch.ops.aten._softmax_backward_data(
            grad_probability,
            probability,
            -1,
            probability.dtype,
        )
    scaled_q = (q.float() * query_scale).to(q.dtype)
    if fused_gradient_consumer:
        q_grad, k_grad, v_grad = torch.ops.lifernel_saved_p_consumer.backward(
            scaled_q.contiguous(),
            k.contiguous(),
            dout.contiguous(),
            probability.contiguous(),
            grad_score.contiguous(),
            query_scale,
        )
    else:
        q_grad = torch.matmul(grad_score, k) * query_scale
        k_grad = torch.matmul(grad_score.transpose(-1, -2), scaled_q)
        v_grad = torch.matmul(probability.transpose(-1, -2), dout)
    if not fused_softmax_bias:
        bias_grad = grad_score.sum(dim=1)
    return q_grad, k_grad, v_grad, bias_grad


@triton.jit
def _attention_exp(value, FAST_EXP: tl.constexpr):
    if FAST_EXP:
        return tl.exp(value)
    return libdevice.exp(value)


@triton.jit
def _two_pass_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    lengths_ptr,
    out_ptr,
    stride_qb: tl.constexpr,
    stride_qo: tl.constexpr,
    stride_qn: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_ko: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vo: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bh: tl.constexpr,
    stride_bm: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oo: tl.constexpr,
    stride_on: tl.constexpr,
    stride_oh: tl.constexpr,
    OUTER: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FAST_EXP: tl.constexpr,
    Q_SCALE: tl.constexpr,
):
    query_tile = tl.program_id(0)
    work = tl.program_id(1)
    head = work % HEADS
    outer_item = work // HEADS
    outer = outer_item % OUTER
    batch = outer_item // OUTER
    # Large atom-attention geometries can make the leading contiguous stride
    # exceed INT32_MAX even though every logical dimension fits in int32.
    # Promote address arithmetic before multiplying by a stride; otherwise
    # Triton rejects valid N>=1800 OpenDDE inputs during compilation.
    batch_i64 = batch.to(tl.int64)
    outer_i64 = outer.to(tl.int64)

    rows = query_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rows_i64 = rows.to(tl.int64)
    dims = tl.arange(0, D)
    row_mask = rows < N
    valid = tl.load(lengths_ptr + batch_i64 * OUTER + outer_i64)

    q_offsets = (
        batch_i64 * stride_qb
        + outer_i64 * stride_qo
        + rows_i64[:, None] * stride_qn
        + head * stride_qh
        + dims[None, :]
    )
    q = tl.load(q_ptr + q_offsets, mask=row_mask[:, None], other=0.0)
    if Q_SCALE != 1.0:
        # Match OpenDDE's caller-side BF16 query division while avoiding a
        # separate scaled-Q allocation and layout copy.
        q = (q.to(tl.float32) * Q_SCALE).to(tl.bfloat16)

    # Pass 1: final full-row maximum and denominator.  The QK result and the
    # score+bias sum are explicitly rounded to BF16 at the same semantic
    # boundaries as the frozen Torch path.
    row_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    row_sum = tl.zeros((BLOCK_M,), tl.float32)
    for key_start in range(0, N, BLOCK_N):
        columns = key_start + tl.arange(0, BLOCK_N)
        columns_i64 = columns.to(tl.int64)
        key_mask = columns < N
        k_offsets = (
            batch_i64 * stride_kb
            + outer_i64 * stride_ko
            + columns_i64[:, None] * stride_kn
            + head * stride_kh
            + dims[None, :]
        )
        k = tl.load(k_ptr + k_offsets, mask=key_mask[:, None], other=0.0)
        score = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        score = score.to(tl.bfloat16).to(tl.float32)
        bias_offsets = (
            batch_i64 * stride_bb
            + head * stride_bh
            + rows_i64[:, None] * stride_bm
            + columns_i64[None, :] * stride_bn
        )
        bias = tl.load(
            bias_ptr + bias_offsets,
            mask=row_mask[:, None] & key_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        logits = (score + bias).to(tl.bfloat16).to(tl.float32)
        live = row_mask[:, None] & (columns[None, :] < valid)
        logits = tl.where(live, logits, -float("inf"))
        tile_max = tl.max(logits, axis=1)
        merged_max = tl.maximum(row_max, tile_max)
        old_scale = tl.where(
            row_max == -float("inf"),
            0.0,
            _attention_exp(row_max - merged_max, FAST_EXP),
        )
        tile_exp = tl.where(
            live,
            _attention_exp(logits - merged_max[:, None], FAST_EXP),
            0.0,
        )
        row_sum = row_sum * old_scale + tl.sum(tile_exp, axis=1)
        row_max = merged_max

    # Pass 2: recompute the score, divide by the final denominator, round P to
    # BF16, and accumulate PV in FP32 tensor-core accumulators.
    output = tl.zeros((BLOCK_M, D), tl.float32)
    for key_start in range(0, N, BLOCK_N):
        columns = key_start + tl.arange(0, BLOCK_N)
        columns_i64 = columns.to(tl.int64)
        key_mask = columns < N
        k_offsets = (
            batch_i64 * stride_kb
            + outer_i64 * stride_ko
            + columns_i64[:, None] * stride_kn
            + head * stride_kh
            + dims[None, :]
        )
        k = tl.load(k_ptr + k_offsets, mask=key_mask[:, None], other=0.0)
        score = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        score = score.to(tl.bfloat16).to(tl.float32)
        bias_offsets = (
            batch_i64 * stride_bb
            + head * stride_bh
            + rows_i64[:, None] * stride_bm
            + columns_i64[None, :] * stride_bn
        )
        bias = tl.load(
            bias_ptr + bias_offsets,
            mask=row_mask[:, None] & key_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        logits = (score + bias).to(tl.bfloat16).to(tl.float32)
        live = row_mask[:, None] & (columns[None, :] < valid)
        probability = tl.where(
            live,
            _attention_exp(logits - row_max[:, None], FAST_EXP) / row_sum[:, None],
            0.0,
        ).to(tl.bfloat16)
        v_offsets = (
            batch_i64 * stride_vb
            + outer_i64 * stride_vo
            + columns_i64[:, None] * stride_vn
            + head * stride_vh
            + dims[None, :]
        )
        value = tl.load(v_ptr + v_offsets, mask=key_mask[:, None], other=0.0)
        output = tl.dot(probability, value, acc=output, out_dtype=tl.float32)

    out_offsets = (
        batch_i64 * stride_ob
        + outer_i64 * stride_oo
        + rows_i64[:, None] * stride_on
        + head * stride_oh
        + dims[None, :]
    )
    tl.store(out_ptr + out_offsets, output.to(tl.bfloat16), mask=row_mask[:, None])


@triton.jit
def _attention_stats_kernel(
    q_ptr,
    k_ptr,
    bias_ptr,
    lengths_ptr,
    stats_ptr,
    flash_lse_ptr,
    stride_qb: tl.constexpr,
    stride_qo: tl.constexpr,
    stride_qn: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_ko: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bh: tl.constexpr,
    stride_bm: tl.constexpr,
    stride_bn: tl.constexpr,
    OUTER: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Q_SCALE: tl.constexpr,
    STORE_FLASH_LSE: tl.constexpr,
):
    """Pass 1 isolated so PV registers do not lower statistics occupancy."""

    query_tile = tl.program_id(0)
    work = tl.program_id(1)
    head = work % HEADS
    outer_item = work // HEADS
    outer = outer_item % OUTER
    batch = outer_item // OUTER
    batch_i64 = batch.to(tl.int64)
    outer_i64 = outer.to(tl.int64)
    rows = query_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rows_i64 = rows.to(tl.int64)
    dims = tl.arange(0, D)
    row_mask = rows < N
    valid = tl.load(lengths_ptr + batch_i64 * OUTER + outer_i64)
    q_offsets = (
        batch_i64 * stride_qb
        + outer_i64 * stride_qo
        + rows_i64[:, None] * stride_qn
        + head * stride_qh
        + dims[None, :]
    )
    q = tl.load(q_ptr + q_offsets, mask=row_mask[:, None], other=0.0)
    if Q_SCALE != 1.0:
        q = (q.to(tl.float32) * Q_SCALE).to(tl.bfloat16)

    row_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    row_sum = tl.zeros((BLOCK_M,), tl.float32)
    for key_start in range(0, N, BLOCK_N):
        columns = key_start + tl.arange(0, BLOCK_N)
        columns_i64 = columns.to(tl.int64)
        key_mask = columns < N
        k_offsets = (
            batch_i64 * stride_kb
            + outer_i64 * stride_ko
            + columns_i64[:, None] * stride_kn
            + head * stride_kh
            + dims[None, :]
        )
        k = tl.load(k_ptr + k_offsets, mask=key_mask[:, None], other=0.0)
        score = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        score = score.to(tl.bfloat16).to(tl.float32)
        bias_offsets = (
            batch_i64 * stride_bb
            + head * stride_bh
            + rows_i64[:, None] * stride_bm
            + columns_i64[None, :] * stride_bn
        )
        bias = tl.load(
            bias_ptr + bias_offsets,
            mask=row_mask[:, None] & key_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        logits = (score + bias).to(tl.bfloat16).to(tl.float32)
        live = row_mask[:, None] & (columns[None, :] < valid)
        logits = tl.where(live, logits, -float("inf"))
        tile_max = tl.max(logits, axis=1)
        merged_max = tl.maximum(row_max, tile_max)
        old_scale = tl.where(
            row_max == -float("inf"),
            0.0,
            libdevice.exp(row_max - merged_max),
        )
        tile_exp = tl.where(
            live,
            libdevice.exp(logits - merged_max[:, None]),
            0.0,
        )
        row_sum = row_sum * old_scale + tl.sum(tile_exp, axis=1)
        row_max = merged_max

    stats_base = (
        (((batch_i64 * OUTER + outer_i64) * N + rows_i64) * HEADS + head) * 2
    )
    tl.store(stats_ptr + stats_base, row_max, mask=row_mask)
    tl.store(stats_ptr + stats_base + 1, row_sum, mask=row_mask)
    if STORE_FLASH_LSE:
        lse_base = (
            ((batch_i64 * OUTER + outer_i64) * HEADS + head) * N + rows_i64
        )
        tl.store(
            flash_lse_ptr + lse_base,
            row_max + tl.log(row_sum),
            mask=row_mask,
        )


@triton.jit
def _attention_fixed_denominator_kernel(
    q_ptr,
    k_ptr,
    bias_ptr,
    lengths_ptr,
    stats_ptr,
    stride_qb: tl.constexpr,
    stride_qo: tl.constexpr,
    stride_qn: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_ko: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bh: tl.constexpr,
    stride_bm: tl.constexpr,
    stride_bn: tl.constexpr,
    OUTER: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Q_SCALE: tl.constexpr,
    LANE_ORDER: tl.constexpr,
):
    """Recompute the denominator against one final row maximum.

    The ordinary two-pass statistics kernel rescales the partial denominator
    whenever a later K tile raises the maximum.  That is fast, but it is the
    only systematic arithmetic difference left before the BF16 probability
    boundary.  This bounded experiment pays one extra QK traversal so every
    exponential uses the final maximum; the consumer/PV schedule is unchanged.
    """

    query_tile = tl.program_id(0)
    work = tl.program_id(1)
    head = work % HEADS
    outer_item = work // HEADS
    outer = outer_item % OUTER
    batch = outer_item // OUTER
    batch_i64 = batch.to(tl.int64)
    outer_i64 = outer.to(tl.int64)
    rows = query_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rows_i64 = rows.to(tl.int64)
    dims = tl.arange(0, D)
    row_mask = rows < N
    valid = tl.load(lengths_ptr + batch_i64 * OUTER + outer_i64)
    q_offsets = (
        batch_i64 * stride_qb
        + outer_i64 * stride_qo
        + rows_i64[:, None] * stride_qn
        + head * stride_qh
        + dims[None, :]
    )
    q = tl.load(q_ptr + q_offsets, mask=row_mask[:, None], other=0.0)
    if Q_SCALE != 1.0:
        q = (q.to(tl.float32) * Q_SCALE).to(tl.bfloat16)
    stats_base = (
        ((batch_i64 * OUTER + outer_i64) * N + rows_i64) * HEADS + head
    ) * 2
    row_max = tl.load(stats_ptr + stats_base, mask=row_mask, other=0.0)
    if LANE_ORDER:
        # Torch's long-row softmax accumulates lane+i*32 serially and only
        # then applies one warp reduction.  Keep one persistent subtotal per
        # logical lane across all K32 tiles to reproduce that dataflow without
        # materialising the O(N^3) probability tensor.
        lane_sum = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    else:
        row_sum = tl.zeros((BLOCK_M,), tl.float32)
    for key_start in range(0, N, BLOCK_N):
        columns = key_start + tl.arange(0, BLOCK_N)
        columns_i64 = columns.to(tl.int64)
        key_mask = columns < N
        k_offsets = (
            batch_i64 * stride_kb
            + outer_i64 * stride_ko
            + columns_i64[:, None] * stride_kn
            + head * stride_kh
            + dims[None, :]
        )
        k = tl.load(k_ptr + k_offsets, mask=key_mask[:, None], other=0.0)
        score = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        score = score.to(tl.bfloat16).to(tl.float32)
        bias_offsets = (
            batch_i64 * stride_bb
            + head * stride_bh
            + rows_i64[:, None] * stride_bm
            + columns_i64[None, :] * stride_bn
        )
        bias = tl.load(
            bias_ptr + bias_offsets,
            mask=row_mask[:, None] & key_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        logits = (score + bias).to(tl.bfloat16).to(tl.float32)
        live = row_mask[:, None] & (columns[None, :] < valid)
        tile_exp = tl.where(
            live,
            libdevice.exp(logits - row_max[:, None]),
            0.0,
        )
        if LANE_ORDER:
            lane_sum += tile_exp
        else:
            row_sum += tl.sum(tile_exp, axis=1)
    if LANE_ORDER:
        row_sum = tl.sum(lane_sum, axis=1)
    tl.store(stats_ptr + stats_base + 1, row_sum, mask=row_mask)


def _maybe_recompute_fixed_denominator(
    query: torch.Tensor,
    key: torch.Tensor,
    bias: torch.Tensor,
    lengths: torch.Tensor,
    stats: torch.Tensor,
    *,
    outer: int,
    sequence: int,
    heads: int,
    dimension: int,
    block_m: int,
    block_n: int,
    query_scale: float,
    num_warps: int,
    num_stages: int,
) -> None:
    if os.environ.get("LIFERNEL_RESEARCH_FIXED_DENOMINATOR", "0") != "1":
        return
    lane_order = os.environ.get(
        "LIFERNEL_RESEARCH_LANE_DENOMINATOR", "0"
    ) == "1"
    if lane_order and block_n != 32:
        raise ValueError("lane-ordered denominator requires BLOCK_N=32")
    grid = (triton.cdiv(sequence, block_m), query.shape[0] * outer * heads)
    _attention_fixed_denominator_kernel[grid](
        query,
        key,
        bias,
        lengths,
        stats,
        *query.stride()[:4],
        *key.stride()[:4],
        *bias.stride(),
        OUTER=outer,
        N=sequence,
        HEADS=heads,
        D=dimension,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        Q_SCALE=query_scale,
        LANE_ORDER=lane_order,
        num_warps=num_warps,
        num_stages=num_stages,
    )


@triton.jit
def _attention_consumer_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    lengths_ptr,
    stats_ptr,
    gate_ptr,
    out_ptr,
    probability_ptr,
    stride_qb: tl.constexpr,
    stride_qo: tl.constexpr,
    stride_qn: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_ko: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vo: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bh: tl.constexpr,
    stride_bm: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_gb: tl.constexpr,
    stride_go: tl.constexpr,
    stride_gn: tl.constexpr,
    stride_gh: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oo: tl.constexpr,
    stride_on: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_pb: tl.constexpr,
    stride_po: tl.constexpr,
    stride_ph: tl.constexpr,
    stride_pq: tl.constexpr,
    stride_pk: tl.constexpr,
    OUTER: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Q_SCALE: tl.constexpr,
    APPLY_GATE: tl.constexpr,
    STORE_FP32: tl.constexpr,
    STORE_PROBABILITY: tl.constexpr,
    PV_RESIDUE_FIRST: tl.constexpr,
    PV_STRATEGY: tl.constexpr,
):
    """Pass 2 consumes persisted FP32 row state without changing arithmetic."""

    query_tile = tl.program_id(0)
    work = tl.program_id(1)
    head = work % HEADS
    outer_item = work // HEADS
    outer = outer_item % OUTER
    batch = outer_item // OUTER
    batch_i64 = batch.to(tl.int64)
    outer_i64 = outer.to(tl.int64)
    rows = query_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rows_i64 = rows.to(tl.int64)
    dims = tl.arange(0, D)
    row_mask = rows < N
    valid = tl.load(lengths_ptr + batch_i64 * OUTER + outer_i64)
    q_offsets = (
        batch_i64 * stride_qb
        + outer_i64 * stride_qo
        + rows_i64[:, None] * stride_qn
        + head * stride_qh
        + dims[None, :]
    )
    q = tl.load(q_ptr + q_offsets, mask=row_mask[:, None], other=0.0)
    if Q_SCALE != 1.0:
        q = (q.to(tl.float32) * Q_SCALE).to(tl.bfloat16)
    stats_base = (
        (((batch_i64 * OUTER + outer_i64) * N + rows_i64) * HEADS + head) * 2
    )
    row_max = tl.load(stats_ptr + stats_base, mask=row_mask, other=0.0)
    row_sum = tl.load(stats_ptr + stats_base + 1, mask=row_mask, other=1.0)

    output = tl.zeros((BLOCK_M, D), tl.float32)
    residue = N % BLOCK_N
    tile_count = tl.cdiv(N, BLOCK_N)
    for tile_index in range(0, tile_count):
        if PV_STRATEGY == 3:
            # CUDA13 cuBLASLt algo31 visits the physical final, partial K64
            # region first.  BLOCK_N remains 32 so a 33--63 element tail is
            # represented by two consecutive consumer iterations.
            full_end = (N // 64) * 64
            tail_tiles = tl.cdiv(N - full_end, BLOCK_N)
            key_start = tl.where(
                tile_index < tail_tiles,
                full_end + tile_index * BLOCK_N,
                (tile_index - tail_tiles) * BLOCK_N,
            )
            key_bound = tl.where(tile_index < tail_tiles, N, full_end)
        elif PV_RESIDUE_FIRST and residue != 0:
            key_start = 0 if tile_index == 0 else residue + (tile_index - 1) * BLOCK_N
            key_bound = residue if tile_index == 0 else N
        else:
            key_start = tile_index * BLOCK_N
            key_bound = N
        columns = key_start + tl.arange(0, BLOCK_N)
        columns_i64 = columns.to(tl.int64)
        key_mask = columns < key_bound
        k_offsets = (
            batch_i64 * stride_kb
            + outer_i64 * stride_ko
            + columns_i64[:, None] * stride_kn
            + head * stride_kh
            + dims[None, :]
        )
        k = tl.load(k_ptr + k_offsets, mask=key_mask[:, None], other=0.0)
        score = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        score = score.to(tl.bfloat16).to(tl.float32)
        bias_offsets = (
            batch_i64 * stride_bb
            + head * stride_bh
            + rows_i64[:, None] * stride_bm
            + columns_i64[None, :] * stride_bn
        )
        bias = tl.load(
            bias_ptr + bias_offsets,
            mask=row_mask[:, None] & key_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        logits = (score + bias).to(tl.bfloat16).to(tl.float32)
        live = row_mask[:, None] & (columns[None, :] < valid)
        probability = tl.where(
            live,
            libdevice.exp(logits - row_max[:, None]) / row_sum[:, None],
            0.0,
        ).to(tl.bfloat16)
        if STORE_PROBABILITY:
            # The research-only materialised probability tensor is O(N^3).
            # Its batch/outer strides can exceed signed int32 even when the
            # allocation itself is valid, so promote the base address math
            # before multiplying constexpr strides.  Product paths never
            # materialise this tensor.
            probability_offsets = (
                batch_i64 * stride_pb
                + outer_i64 * stride_po
                + head * stride_ph
                + rows_i64[:, None] * stride_pq
                + columns_i64[None, :] * stride_pk
            )
            tl.store(
                probability_ptr + probability_offsets,
                probability,
                mask=row_mask[:, None] & key_mask[None, :],
            )
        v_offsets = (
            batch_i64 * stride_vb
            + outer_i64 * stride_vo
            + columns_i64[:, None] * stride_vn
            + head * stride_vh
            + dims[None, :]
        )
        value = tl.load(v_ptr + v_offsets, mask=key_mask[:, None], other=0.0)
        output = tl.dot(probability, value, acc=output, out_dtype=tl.float32)

    out_offsets = (
        batch_i64 * stride_ob
        + outer_i64 * stride_oo
        + rows_i64[:, None] * stride_on
        + head * stride_oh
        + dims[None, :]
    )
    stored = output if STORE_FP32 else output.to(tl.bfloat16)
    if APPLY_GATE:
        gate_offsets = (
            batch_i64 * stride_gb
            + outer_i64 * stride_go
            + rows_i64[:, None] * stride_gn
            + head * stride_gh
            + dims[None, :]
        )
        gate_logits = tl.load(
            gate_ptr + gate_offsets, mask=row_mask[:, None], other=0.0
        ).to(tl.float32)
        gate = (1.0 / (1.0 + libdevice.exp(-gate_logits))).to(tl.bfloat16)
        stored = (stored.to(tl.bfloat16) * gate).to(tl.bfloat16)
    tl.store(out_ptr + out_offsets, stored, mask=row_mask[:, None])


def two_pass_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    lengths: torch.Tensor,
    *,
    fast_exp: bool = False,
    query_scale: float = 1.0,
) -> torch.Tensor:
    if query.dtype != torch.bfloat16 or query.shape[-1] != 32:
        raise ValueError("research kernel requires BF16 D=32")
    if query.shape != key.shape or query.shape != value.shape:
        raise ValueError("Q/K/V shapes must match")
    batch, outer, sequence, heads, dimension = query.shape
    if tuple(bias.shape) != (batch, heads, sequence, sequence):
        raise ValueError("bias must be [B,H,N,N]")
    output = torch.empty_like(query)
    grid = (triton.cdiv(sequence, 64), batch * outer * heads)
    _two_pass_attention_kernel[grid](
        query,
        key,
        value,
        bias,
        lengths,
        output,
        *query.stride()[:4],
        *key.stride()[:4],
        *value.stride()[:4],
        *bias.stride(),
        *output.stride()[:4],
        OUTER=outer,
        N=sequence,
        HEADS=heads,
        D=dimension,
        BLOCK_M=64,
        BLOCK_N=64,
        FAST_EXP=fast_exp,
        Q_SCALE=query_scale,
        num_warps=4,
        num_stages=3,
    )
    return output


def two_pass_attention_split(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    lengths: torch.Tensor,
    *,
    query_scale: float = 1.0,
    num_stages: int = 3,
    num_warps: int = 4,
    block_n: int = 64,
    stats_block_m: int = 64,
    consumer_block_m: int = 64,
    consumer_block_n: int | None = None,
    consumer_num_stages: int | None = None,
    gate: torch.Tensor | None = None,
    return_fp32: bool = False,
    pv_residue_first: bool | None = None,
    return_lse: bool = False,
    _return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Two kernels with the same arithmetic and a bounded O(B*I*N*H) state."""

    if query.dtype != torch.bfloat16 or query.shape[-1] != 32:
        raise ValueError("research kernel requires BF16 D=32")
    if query.shape != key.shape or query.shape != value.shape:
        raise ValueError("Q/K/V shapes must match")
    batch, outer, sequence, heads, dimension = query.shape
    resolved_consumer_block_n = (
        block_n if consumer_block_n is None else consumer_block_n
    )
    resolved_consumer_num_stages = (
        num_stages if consumer_num_stages is None else consumer_num_stages
    )
    metadata_schedule = _metadata_selected_pv_schedule(query, value)
    pv_strategy = 0
    if metadata_schedule is not None:
        pv_strategy = metadata_schedule.strategy
        resolved_consumer_block_n = metadata_schedule.residue_tile
        resolved_pv_residue_first = metadata_schedule.strategy == 2
    else:
        resolved_pv_residue_first = (
            os.environ.get("LIFERNEL_RESEARCH_PV_RESIDUE_FIRST", "0") == "1"
            if pv_residue_first is None
            else pv_residue_first
        )
    forced_strategy = os.environ.get("LIFERNEL_RESEARCH_FORCE_PV_STRATEGY", "")
    if forced_strategy:
        pv_strategy = int(forced_strategy)
        if pv_strategy not in {0, 2, 3}:
            raise ValueError("forced PV strategy must be 0, 2, or 3")
        if pv_strategy == 2:
            resolved_consumer_block_n = int(
                os.environ.get("LIFERNEL_RESEARCH_FORCE_PV_RESIDUE_TILE", "32")
            )
            if resolved_consumer_block_n not in {32, 128}:
                raise ValueError("forced PV residue tile must be 32 or 128")
            resolved_pv_residue_first = True
        elif pv_strategy == 3:
            resolved_consumer_block_n = 32
            resolved_pv_residue_first = False
    capture_path = os.environ.get("LIFERNEL_RESEARCH_CAPTURE_CANONICAL_PATH", "")
    capture_heads = int(os.environ.get("LIFERNEL_RESEARCH_CAPTURE_HEADS", "-1"))
    geometry = tuple(int(item) for item in query.shape)
    if (
        capture_path
        and (capture_heads < 0 or heads == capture_heads)
        and geometry not in _CAPTURED_CANONICAL_GEOMETRIES
    ):
        _CAPTURED_CANONICAL_GEOMETRIES.add(geometry)
        target = Path(capture_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "query": query.detach().cpu(),
                "key": key.detach().cpu(),
                "value": value.detach().cpu(),
                "bias": bias.detach().cpu(),
                "lengths": lengths.detach().cpu(),
                "query_scale": float(query_scale),
            },
            target,
        )
    dual_pv_average = (
        os.environ.get("LIFERNEL_RESEARCH_DUAL_PV_AVERAGE", "0") == "1"
    )
    if dual_pv_average and torch.is_grad_enabled() and (
        query.requires_grad or key.requires_grad or value.requires_grad
    ):
        raise RuntimeError(
            "dual-PV averaging is an inference-only numerical research gate"
        )
    if tuple(bias.shape) != (batch, heads, sequence, sequence):
        raise ValueError("bias must be [B,H,N,N]")
    if return_fp32 and gate is not None:
        raise ValueError("FP32 diagnostic output is pre-gate only")
    output = torch.empty_like(
        query, dtype=torch.float32 if return_fp32 else query.dtype
    )
    torch_pv_consumer = os.environ.get(
        "LIFERNEL_RESEARCH_TORCH_PV_CONSUMER", "0"
    ) == "1"
    cuda_pv_consumer = os.environ.get(
        "LIFERNEL_RESEARCH_CUDA_PV_CONSUMER", "0"
    ) == "1"
    torch_gate_consumer = os.environ.get(
        "LIFERNEL_RESEARCH_TORCH_GATE_CONSUMER", "0"
    ) == "1"
    if torch_pv_consumer and cuda_pv_consumer:
        raise ValueError("select at most one research PV consumer")
    if _return_diagnostics and (torch_pv_consumer or cuda_pv_consumer):
        raise ValueError(
            "stage diagnostics cannot be combined with an external PV consumer"
        )
    if torch_pv_consumer and return_fp32:
        raise ValueError("Torch-PV isolation does not support FP32 diagnostic output")
    materialize_probability = (
        torch_pv_consumer or cuda_pv_consumer or _return_diagnostics
    )
    probability = (
        torch.empty(
            batch,
            outer,
            heads,
            sequence,
            sequence,
            device=query.device,
            dtype=query.dtype,
        )
        if materialize_probability
        else output
    )
    stats = torch.empty(
        batch, outer, sequence, heads, 2,
        device=query.device,
        dtype=torch.float32,
    )
    flash_final_library = os.environ.get(
        "LIFERNEL_RESEARCH_FLASH_FINAL_LIBRARY", ""
    )
    use_flash_final = bool(flash_final_library)
    if use_flash_final:
        if torch.is_grad_enabled() and any(
            tensor.requires_grad for tensor in (query, key, value, bias)
        ):
            raise RuntimeError("Flash final-LSE research consumer is inference-only")
        assume_full_rows = os.environ.get(
            "LIFERNEL_RESEARCH_FLASH_FINAL_FULL_ROWS", "0"
        ) == "1"
        if batch != 1 or (
            not assume_full_rows
            and not bool(torch.all(lengths == sequence).item())
        ):
            raise RuntimeError(
                "Flash final-LSE research consumer requires batch=1 full rows"
            )
        if materialize_probability or return_fp32 or dual_pv_average:
            raise RuntimeError(
                "Flash final-LSE research consumer cannot materialise diagnostics"
            )
        # Real captures only accept forward-K for this cuBLASLt PV family.
        if metadata_schedule is None or not (
            metadata_schedule.strategy == 2
            and metadata_schedule.residue_tile == 128
        ):
            use_flash_final = False
    flash_lse = (
        torch.empty(
            (batch * outer, heads, sequence),
            device=query.device,
            dtype=torch.float32,
        )
        if use_flash_final
        else stats
    )
    stats_grid = (triton.cdiv(sequence, stats_block_m), batch * outer * heads)
    _attention_stats_kernel[stats_grid](
        query,
        key,
        bias,
        lengths,
        stats,
        flash_lse,
        *query.stride()[:4],
        *key.stride()[:4],
        *bias.stride(),
        OUTER=outer,
        N=sequence,
        HEADS=heads,
        D=dimension,
        BLOCK_M=stats_block_m,
        BLOCK_N=block_n,
        Q_SCALE=query_scale,
        STORE_FLASH_LSE=use_flash_final,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _maybe_recompute_fixed_denominator(
        query,
        key,
        bias,
        lengths,
        stats,
        outer=outer,
        sequence=sequence,
        heads=heads,
        dimension=dimension,
        block_m=stats_block_m,
        block_n=block_n,
        query_scale=query_scale,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    consumer_grid = (triton.cdiv(sequence, consumer_block_m), batch * outer * heads)
    gate_tensor = query if gate is None else gate
    if gate is not None and gate.shape != query.shape:
        raise ValueError("gate must match the canonical query shape")
    consumer_gate = None if dual_pv_average else gate
    consumer_gate_tensor = query if consumer_gate is None else consumer_gate
    if use_flash_final:
        namespace = os.environ.get(
            "LIFERNEL_RESEARCH_FLASH_FINAL_NAMESPACE", ""
        )
        if not namespace:
            raise ValueError(
                "LIFERNEL_RESEARCH_FLASH_FINAL_NAMESPACE is required"
            )
        _load_flash_final_library(flash_final_library)
        final = getattr(torch.ops, namespace).forward_from_lse
        output = final(
            query[0],
            key[0],
            value[0],
            bias[0].contiguous(),
            flash_lse,
            query_scale,
        ).unsqueeze(0)
        if gate is not None:
            output = (
                output.to(torch.bfloat16)
                * torch.sigmoid(gate).to(torch.bfloat16)
            ).to(torch.bfloat16)
    else:
        _attention_consumer_kernel[consumer_grid](
            query,
            key,
            value,
            bias,
            lengths,
            stats,
            consumer_gate_tensor,
            output,
            probability,
            *query.stride()[:4],
            *key.stride()[:4],
            *value.stride()[:4],
            *bias.stride(),
            *consumer_gate_tensor.stride()[:4],
            *output.stride()[:4],
            *(
                probability.stride()
                if materialize_probability
                else (*output.stride()[:4], 1)
            ),
            OUTER=outer,
            N=sequence,
            HEADS=heads,
            D=dimension,
            BLOCK_M=consumer_block_m,
            BLOCK_N=resolved_consumer_block_n,
            Q_SCALE=query_scale,
            APPLY_GATE=(
                consumer_gate is not None
                and not torch_pv_consumer
                and not cuda_pv_consumer
                and not torch_gate_consumer
            ),
            STORE_FP32=return_fp32,
            STORE_PROBABILITY=materialize_probability,
            PV_RESIDUE_FIRST=resolved_pv_residue_first,
            PV_STRATEGY=pv_strategy,
            num_warps=num_warps,
            num_stages=resolved_consumer_num_stages,
        )
    if dual_pv_average:
        if torch_pv_consumer or cuda_pv_consumer or return_fp32:
            raise ValueError(
                "dual-PV averaging cannot be combined with an external PV consumer"
            )
        alternate = torch.empty_like(query)
        _attention_consumer_kernel[consumer_grid](
            query,
            key,
            value,
            bias,
            lengths,
            stats,
            query,
            alternate,
            alternate,
            *query.stride()[:4],
            *key.stride()[:4],
            *value.stride()[:4],
            *bias.stride(),
            *query.stride()[:4],
            *alternate.stride()[:4],
            *(*alternate.stride()[:4], 1),
            OUTER=outer,
            N=sequence,
            HEADS=heads,
            D=dimension,
            BLOCK_M=consumer_block_m,
            BLOCK_N=128,
            Q_SCALE=query_scale,
            APPLY_GATE=False,
            STORE_FP32=False,
            STORE_PROBABILITY=False,
            PV_RESIDUE_FIRST=True,
            PV_STRATEGY=0,
            num_warps=num_warps,
            num_stages=resolved_consumer_num_stages,
        )
        # The two schedules have independently verified, differently-directed
        # long-horizon errors.  Blend only their BF16 PV boundaries, then apply
        # the gate once; QK/statistics remain shared and are not recomputed.
        output = ((output.float() + alternate.float()) * 0.5).to(query.dtype)
        if gate is not None:
            output = (
                output * torch.sigmoid(gate).to(query.dtype)
            ).to(query.dtype)
    if torch_pv_consumer:
        # Research-only arithmetic isolation.  Materialising BF16 P is too
        # expensive for the product path, but it lets one failed E2E seed
        # distinguish the two-pass QK/probability family from the PV dot
        # grouping without changing either input or the frozen Torch golden.
        value_head_major = value.permute(0, 1, 3, 2, 4)
        torch_output = torch.matmul(probability, value_head_major).permute(
            0, 1, 3, 2, 4
        )
        if gate is not None:
            torch_output = torch_output * torch.sigmoid(gate)
        output = torch_output.to(query.dtype)
    elif cuda_pv_consumer:
        library = os.environ.get("LIFERNEL_RESEARCH_CUDA_PV_LIBRARY", "")
        if not library:
            raise ValueError(
                "LIFERNEL_RESEARCH_CUDA_PV_LIBRARY is required for the CUDA PV consumer"
            )
        _load_probability_consumer_library(library)
        probability_4d = probability.reshape(
            batch * outer, heads, sequence, sequence
        )
        value_4d = value.permute(0, 1, 3, 2, 4).contiguous().reshape(
            batch * outer, heads, sequence, dimension
        )
        cuda_output = torch.ops.lifernel_probability_consumer.forward(
            probability_4d,
            value_4d,
            int(os.environ.get("LIFERNEL_RESEARCH_CUDA_PV_RESIDUE_TILE", "32")),
        )
        cuda_output = cuda_output.reshape(
            batch, outer, heads, sequence, dimension
        ).permute(0, 1, 3, 2, 4)
        if gate is not None:
            cuda_output = (
                cuda_output.to(torch.bfloat16)
                * torch.sigmoid(gate).to(torch.bfloat16)
            ).to(torch.bfloat16)
        output = cuda_output.contiguous()
    elif torch_gate_consumer and gate is not None:
        # Paired control for the PV isolation above.  If this gate-only path
        # does not repair a failed seed while Torch-PV does, the improvement
        # cannot be attributed to changing sigmoid/gate arithmetic.
        output = (output * torch.sigmoid(gate)).to(query.dtype)
    if _return_diagnostics:
        return output, probability, stats
    if not return_lse:
        return output
    # ``stats`` stores the final row maximum and denominator in FP32.  Expose
    # the mergeable log-sum-exp state for OpenDDE-Kernel's arbitrary-P inference
    # Ring instead of forcing that path through an external local kernel.
    lse = stats[..., 0] + torch.log(stats[..., 1])
    return output, lse.unsqueeze(-1)


class _TwoPassTrainingAttention(torch.autograd.Function):
    """Research bridge: precise two-pass forward plus OpenDDE-Kernel derivative.

    The forward keeps the final-full-row denominator and BF16 probability
    boundary.  Backward consumes that forward's output/LSE state through the
    OpenDDE-Kernel-owned bounded derivative selected by the active research runner.
    This is deliberately a research gate; promotion requires same-cell
    forward/backward/error evidence across the declared N/P matrix.
    """

    @staticmethod
    def forward(ctx, query, key, value, bias, lengths, query_scale):
        if query.shape[0] != 1:
            raise ValueError("two-pass training research bridge requires batch=1")
        save_probability = os.environ.get(
            "LIFERNEL_RESEARCH_SAVED_P_BACKWARD", "0"
        ) == "1"
        block_n = int(os.environ.get("LIFERNEL_RESEARCH_TRITON_BLOCK_N", "32"))
        if save_probability:
            output, probability, stats = two_pass_attention_split(
                query,
                key,
                value,
                bias,
                lengths,
                query_scale=float(query_scale),
                block_n=block_n,
                _return_diagnostics=True,
            )
            lse = stats[..., 0] + torch.log(stats[..., 1])
        else:
            output, lse = two_pass_attention_split(
                query,
                key,
                value,
                bias,
                lengths,
                query_scale=float(query_scale),
                block_n=block_n,
                return_lse=True,
            )
            # The native derivative recomputes probability by default.  Keep
            # the saved-tensor arity stable without allocating O(N^3) state.
            probability = output
        ctx.query_scale = float(query_scale)
        ctx.save_probability = save_probability
        ctx.save_for_backward(
            query, key, value, bias, lengths, output, lse, probability
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        global _DEBUG_TWO_PASS_BACKWARD_CALLS

        if torch.is_grad_enabled():
            raise RuntimeError("two-pass training bridge supports first-order gradients")
        debug_call = _DEBUG_TWO_PASS_BACKWARD_CALLS
        _DEBUG_TWO_PASS_BACKWARD_CALLS += 1
        query, key, value, bias, lengths, output, lse, probability = ctx.saved_tensors
        trace_path = os.environ.get(
            "LIFERNEL_DEBUG_TWO_PASS_BACKWARD_TRACE", ""
        )
        if trace_path:
            trace = {
                "call": debug_call,
                "query_shape": list(query.shape),
                "query_stride": list(query.stride()),
                "key_stride": list(key.stride()),
                "value_stride": list(value.stride()),
                "bias_stride": list(bias.stride()),
                "output_stride": list(output.stride()),
                "grad_output_stride": list(grad_output.stride()),
                "pointers": {
                    name: int(tensor.data_ptr())
                    for name, tensor in {
                        "query": query,
                        "key": key,
                        "value": value,
                        "bias": bias,
                        "output": output,
                        "lse": lse,
                        "grad_output": grad_output,
                    }.items()
                },
            }
            resolved_trace = Path(trace_path).expanduser()
            resolved_trace.parent.mkdir(parents=True, exist_ok=True)
            with resolved_trace.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(trace) + "\n")
        if ctx.save_probability:
            force_contiguous = os.environ.get(
                "LIFERNEL_RESEARCH_SAVED_P_CONTIGUOUS", "0"
            ) == "1"
            exact_softmax = os.environ.get(
                "LIFERNEL_RESEARCH_SAVED_P_EXACT_SOFTMAX", "0"
            ) == "1"
            triton_softmax = os.environ.get(
                "LIFERNEL_RESEARCH_SAVED_P_TRITON_SOFTMAX", "0"
            ) == "1"
            saved_probability_backward = _saved_probability_backward
            if os.environ.get(
                "LIFERNEL_RESEARCH_SAVED_P_COMPILE", "0"
            ) == "1":
                global _COMPILED_SAVED_PROBABILITY_BACKWARD
                global _COMPILED_SAVED_PROBABILITY_EXACT_SOFTMAX_BACKWARD
                compiled_slot = (
                    _COMPILED_SAVED_PROBABILITY_EXACT_SOFTMAX_BACKWARD
                    if exact_softmax
                    else _COMPILED_SAVED_PROBABILITY_BACKWARD
                )
                if compiled_slot is None:
                    compiled_slot = torch.compile(
                        _saved_probability_backward,
                        fullgraph=not exact_softmax,
                        dynamic=False,
                    )
                    if exact_softmax:
                        _COMPILED_SAVED_PROBABILITY_EXACT_SOFTMAX_BACKWARD = compiled_slot
                    else:
                        _COMPILED_SAVED_PROBABILITY_BACKWARD = compiled_slot
                saved_probability_backward = compiled_slot
            q_grad, k_grad, v_grad, bias_grad = saved_probability_backward(
                query,
                key,
                value,
                bias,
                probability,
                grad_output,
                ctx.query_scale,
                force_contiguous,
                exact_softmax,
                triton_softmax,
                output,
                lse,
            )
            return (
                q_grad.permute(0, 1, 3, 2, 4).to(query.dtype),
                k_grad.permute(0, 1, 3, 2, 4).to(key.dtype),
                v_grad.permute(0, 1, 3, 2, 4).to(value.dtype),
                bias_grad.to(bias.dtype),
                None,
                None,
            )
        # The packaged P1 Fast path owns both halves: this two-pass forward and
        # the companion Flash-style derivative.  Do not route it through the
        # Ring helper (historical experiments monkey-patched that symbol),
        # otherwise an installed wheel silently falls back to the slower
        # dual-mainloop derivative.
        from opendde_kernel.ops.flash_pair_bias_backward import (
            flash_pair_bias_backward,
        )

        sequence = query.shape[2]
        batch, outer, _, heads, channels = query.shape
        flat_batch = batch * outer
        research_library = os.environ.get(
            "LIFERNEL_RESEARCH_FLASH_BACKWARD_LIBRARY", ""
        )
        prescale_query = os.environ.get(
            "LIFERNEL_RESEARCH_FLASH_PRESCALE_QUERY", "0"
        ) == "1" and bool(research_library)
        if prescale_query:
            # The frozen OpenDDE Torch path scales Q in FP32 and rounds it to
            # BF16 before QK.  Supplying that tensor to the research Flash
            # derivative lets its score recomputation preserve the same
            # boundary; dQ is rescaled after the kernel below.
            q_flash = (
                query.float().mul(float(ctx.query_scale)).to(query.dtype)
            ).reshape(flat_batch, sequence, heads, channels)
            flash_scale = 1.0
        else:
            q_flash = query.reshape(flat_batch, sequence, heads, channels)
            flash_scale = float(ctx.query_scale)
        k_flash = key.reshape(flat_batch, sequence, heads, channels)
        v_flash = value.reshape(flat_batch, sequence, heads, channels)
        lse_flash = lse.reshape(flat_batch, sequence, heads).permute(
            0, 2, 1
        ).contiguous()
        out_flash = output.reshape(flat_batch, sequence, heads, channels)
        dout_flash = grad_output.reshape(
            flat_batch, sequence, heads, channels
        ).contiguous()
        capture_range_dir = os.environ.get(
            "LIFERNEL_DEBUG_TWO_PASS_BACKWARD_CAPTURE_RANGE_DIR", ""
        )
        if capture_range_dir:
            capture_start = int(
                os.environ.get(
                    "LIFERNEL_DEBUG_TWO_PASS_BACKWARD_CAPTURE_RANGE_START",
                    "0",
                )
            )
            capture_stop = int(
                os.environ.get(
                    "LIFERNEL_DEBUG_TWO_PASS_BACKWARD_CAPTURE_RANGE_STOP",
                    str(capture_start),
                )
            )
            if capture_start <= debug_call <= capture_stop:
                range_dir = Path(capture_range_dir).expanduser()
                range_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "call": debug_call,
                        "bad_heads": torch.empty(0, dtype=torch.long),
                        "capture_full": True,
                        "research_library": research_library,
                        "query_scale": float(ctx.query_scale),
                        "flash_scale": float(flash_scale),
                        "lengths": lengths.detach().cpu(),
                        "query": q_flash.detach().cpu(),
                        "key": k_flash.detach().cpu(),
                        "value": v_flash.detach().cpu(),
                        "bias": bias[0].detach().cpu(),
                        "lse": lse_flash.detach().cpu(),
                        "output": out_flash.detach().cpu(),
                        "grad_output": dout_flash.detach().cpu(),
                    },
                    range_dir / f"call-{debug_call:03d}.pt",
                )
        if os.environ.get(
            "LIFERNEL_DEBUG_TWO_PASS_BACKWARD_SYNC", "0"
        ) == "1":
            torch.cuda.synchronize(query.device)
        if research_library:
            resolved = str(Path(research_library).expanduser().resolve())
            if resolved not in _RESEARCH_FLASH_BACKWARD_LIBRARIES:
                torch.ops.load_library(resolved)
                _RESEARCH_FLASH_BACKWARD_LIBRARIES.add(resolved)
            flash_backward = torch.ops.lifernel_flash_pair_bias_probe.backward
            try:
                outputs = flash_backward(
                    q_flash,
                    k_flash,
                    v_flash,
                    bias[0].float(),
                    lse_flash,
                    out_flash,
                    dout_flash,
                    flash_scale,
                    None,
                    None,
                    None,
                )
            except RuntimeError as error:
                # Wheels built before the optional saved-state ABI extension
                # expose the original eight-argument schema.  The default
                # path passes None for every extension, so falling back to
                # that ABI is semantically identical and keeps existing
                # packaged training installations usable.
                if "expected at most 8 argument(s)" not in str(error):
                    raise
                outputs = flash_backward(
                    q_flash,
                    k_flash,
                    v_flash,
                    bias[0].float(),
                    lse_flash,
                    out_flash,
                    dout_flash,
                    flash_scale,
                )
            q_grad, k_grad, v_grad, bias_grad = outputs[:4]
            if prescale_query:
                q_grad = (
                    q_grad.float().mul(float(ctx.query_scale)).to(query.dtype)
                )
        else:
            q_grad, k_grad, v_grad, bias_grad = flash_pair_bias_backward(
                q_flash,
                k_flash,
                v_flash,
                bias[0].float(),
                lse_flash,
                out_flash,
                dout_flash,
                ctx.query_scale,
            )
        if os.environ.get(
            "LIFERNEL_DEBUG_TWO_PASS_BACKWARD_SYNC", "0"
        ) == "1":
            torch.cuda.synchronize(query.device)
        if os.environ.get("LIFERNEL_DEBUG_TWO_PASS_BACKWARD", "0") == "1":
            gradients = {
                "q_grad": q_grad,
                "k_grad": k_grad,
                "v_grad": v_grad,
                "bias_grad": bias_grad,
            }
            invalid = [
                name
                for name, tensor in gradients.items()
                if not bool(torch.isfinite(tensor).all())
            ]
            if invalid:
                def summary(tensor, head_dim=None, sequence_dim=None):
                    finite = torch.isfinite(tensor)
                    finite_values = tensor[finite]
                    result = {
                        "shape": tuple(tensor.shape),
                        "dtype": str(tensor.dtype),
                        "nonfinite": int((~finite).sum()),
                        "max_abs_finite": (
                            float(finite_values.abs().max())
                            if finite_values.numel()
                            else None
                        ),
                    }
                    # Flash pair-bias gradients use [outer, sequence, head,
                    # channel].  A per-head count distinguishes arithmetic
                    # overflow from a launch/indexing hole that leaves a
                    # complete head unwritten.  Keep this behind the debug
                    # switch because the reduction synchronises the stream.
                    if head_dim is not None:
                        reduce_dims = tuple(
                            dim for dim in range(tensor.ndim) if dim != head_dim
                        )
                        result["nonfinite_by_head"] = [
                            int(value)
                            for value in (~finite).sum(dim=reduce_dims).tolist()
                        ]
                    if sequence_dim is not None:
                        reduce_dims = tuple(
                            dim
                            for dim in range(tensor.ndim)
                            if dim != sequence_dim
                        )
                        per_sequence = (~finite).sum(dim=reduce_dims)
                        result["nonfinite_sequence_indices"] = [
                            int(value)
                            for value in torch.nonzero(
                                per_sequence, as_tuple=False
                            ).flatten().tolist()
                        ]
                        result["nonfinite_by_bad_sequence"] = [
                            int(value)
                            for value in per_sequence[per_sequence > 0].tolist()
                        ]
                    return result

                state = {
                    "query": summary(query, 3),
                    "key": summary(key, 3),
                    "value": summary(value, 3),
                    "bias": summary(bias, 1),
                    "output": summary(output, 3),
                    "lse": summary(lse, 3),
                    "grad_output": summary(grad_output, 3, 2),
                    "q_grad": summary(q_grad, 2),
                    "k_grad": summary(k_grad, 2),
                    "v_grad": summary(v_grad, 2),
                    "bias_grad": summary(bias_grad, 0),
                }
                capture_path = os.environ.get(
                    "LIFERNEL_DEBUG_TWO_PASS_BACKWARD_CAPTURE", ""
                )
                if capture_path:
                    bad_head_mask = (
                        (~torch.isfinite(k_grad)).any(dim=(0, 1, 3))
                        | (~torch.isfinite(v_grad)).any(dim=(0, 1, 3))
                    )
                    bad_heads = torch.nonzero(
                        bad_head_mask, as_tuple=False
                    ).flatten()
                    capture_full = os.environ.get(
                        "LIFERNEL_DEBUG_TWO_PASS_BACKWARD_CAPTURE_FULL", "0"
                    ) == "1"
                    selected_heads = (
                        torch.arange(
                            q_flash.shape[2], device=q_flash.device
                        )
                        if capture_full
                        else bad_heads
                    )
                    capture = {
                        "call": debug_call,
                        "bad_heads": bad_heads.cpu(),
                        "capture_full": capture_full,
                        "research_library": research_library,
                        "query_scale": float(ctx.query_scale),
                        "flash_scale": float(flash_scale),
                        "lengths": lengths.detach().cpu(),
                        "query": q_flash[
                            :, :, selected_heads, :
                        ].detach().cpu(),
                        "key": k_flash[
                            :, :, selected_heads, :
                        ].detach().cpu(),
                        "value": v_flash[
                            :, :, selected_heads, :
                        ].detach().cpu(),
                        "bias": bias[
                            0, selected_heads, :, :
                        ].detach().cpu(),
                        "lse": lse_flash[
                            :, selected_heads, :
                        ].detach().cpu(),
                        "output": out_flash[
                            :, :, selected_heads, :
                        ].detach().cpu(),
                        "grad_output": dout_flash[
                            :, :, selected_heads, :
                        ].detach().cpu(),
                    }
                    resolved_capture = Path(capture_path).expanduser()
                    resolved_capture.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(capture, resolved_capture)
                raise FloatingPointError(
                    "non-finite two-pass backward result: "
                    f"call={debug_call}, invalid={invalid}, "
                    f"lengths=[{int(lengths.min())},{int(lengths.max())}], "
                    f"state={state}"
                )
        return (
            q_grad.reshape_as(query).to(query.dtype),
            k_grad.reshape_as(key).to(key.dtype),
            v_grad.reshape_as(value).to(value.dtype),
            bias_grad.unsqueeze(0).to(bias.dtype),
            None,
            None,
        )


def two_pass_attention_training(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    lengths: torch.Tensor,
    *,
    query_scale: float,
) -> torch.Tensor:
    """Apply the bounded two-pass training research bridge."""

    return _TwoPassTrainingAttention.apply(
        query, key, value, bias, lengths, float(query_scale)
    )


def attention_stats_split(
    query: torch.Tensor,
    key: torch.Tensor,
    bias: torch.Tensor,
    lengths: torch.Tensor,
    *,
    query_scale: float = 1.0,
    num_stages: int = 3,
    num_warps: int = 4,
    block_n: int = 32,
    stats_block_m: int = 64,
) -> torch.Tensor:
    """Return only the bounded FP32 row state used by the split consumer."""

    if query.dtype != torch.bfloat16 or query.shape[-1] != 32:
        raise ValueError("research kernel requires BF16 D=32")
    if query.shape != key.shape:
        raise ValueError("Q/K shapes must match")
    batch, outer, sequence, heads, dimension = query.shape
    if tuple(bias.shape) != (batch, heads, sequence, sequence):
        raise ValueError("bias must be [B,H,N,N]")
    stats = torch.empty(
        batch, outer, sequence, heads, 2,
        device=query.device,
        dtype=torch.float32,
    )
    grid = (triton.cdiv(sequence, stats_block_m), batch * outer * heads)
    _attention_stats_kernel[grid](
        query,
        key,
        bias,
        lengths,
        stats,
        stats,
        *query.stride()[:4],
        *key.stride()[:4],
        *bias.stride(),
        OUTER=outer,
        N=sequence,
        HEADS=heads,
        D=dimension,
        BLOCK_M=stats_block_m,
        BLOCK_N=block_n,
        Q_SCALE=query_scale,
        STORE_FLASH_LSE=False,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return stats


def median_ms(function, repeats: int) -> float:
    for _ in range(3):
        result = function()
        del result
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del result
    return statistics.median(samples)


def peak_bytes(function) -> int:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = function()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result
    return max(0, int(peak - before))


def main() -> None:
    # Benchmark-only dependencies stay out of the import path used by the
    # packaged operator and OpenDDE adapter.
    from diagnose_captured_attention import metrics, projected_inputs

    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()

    payload = torch.load(args.capture, map_location="cpu", weights_only=False)
    device = torch.device("cuda")
    x = payload["input"].to(device)
    mask = payload["mask"]
    if mask is None:
        mask = torch.ones(x.shape[:-1], dtype=x.dtype, device=device)
    else:
        mask = mask.to(device)
    weights = {name: value.to(device) for name, value in payload["weights"].items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        query, key, value, triangle_bias, _score, _p, reference, real_mask = (
            projected_inputs(payload, x, mask, weights)
        )
        q_unscaled, k, v, canonical_mask, pair_bias, _restore = _canonical_inputs(
            query, key, value, mask, triangle_bias
        )
        q = (q_unscaled / math.sqrt(q_unscaled.shape[-1])).contiguous()
        k = k.contiguous()
        v = v.contiguous()
        pair_bias = pair_bias.contiguous()
        lengths = (canonical_mask > 0.5).sum(dim=-1, dtype=torch.int32).contiguous()
        reference_core = reference.unsqueeze(0).transpose(-2, -3).contiguous()

        candidate_fn = lambda: two_pass_attention(q, k, v, pair_bias, lengths)
        candidate = candidate_fn()
        fast_exp_fn = lambda: two_pass_attention(
            q, k, v, pair_bias, lengths, fast_exp=True
        )
        fast_exp_candidate = fast_exp_fn()

        from bionemo_ir._torch.attention_backend import TriangleAttentionCuTeLeftMaskMetadata
        metadata = TriangleAttentionCuTeLeftMaskMetadata()
        metadata.qkv_packed = False
        bioir = _backend("CuTeDSL", q.shape[-2], q.shape[-1])
        bioir_lse = torch.empty(
            q.shape[0] * q.shape[1], q.shape[2], q.shape[3], 1,
            dtype=torch.float32, device=q.device,
        )
        bioir_fn = lambda: bioir.forward(
            q_unscaled, k, v, biases=[lengths, pair_bias], metadata=metadata,
            output_lse=bioir_lse,
        )
        bioir_output = bioir_fn()

        from cuequivariance_ops_torch import triangle_attention
        cueq_q = q.permute(0, 1, 3, 2, 4).contiguous()
        cueq_k = k.permute(0, 1, 3, 2, 4).contiguous()
        cueq_v = v.permute(0, 1, 3, 2, 4).contiguous()
        cueq_mask = canonical_mask[:, :, None, None, :] > 0.5

        def cueq_fn():
            result = triangle_attention(
                cueq_q,
                cueq_k,
                cueq_v,
                pair_bias.float().unsqueeze(1),
                mask=cueq_mask,
                scale=1.0,
                return_aux=False,
            )
            return result.permute(0, 1, 3, 2, 4).contiguous()
        cueq_output = cueq_fn()

        report = {
            "scope": "real preprojected OpenDDE Triangle Attention core; research only",
            "capture": str(args.capture),
            "shape": list(q.shape),
            "configuration": {"block_m": 64, "block_n": 64, "warps": 4, "stages": 3},
            "results": {
                "triton_two_pass": {
                    "metrics": metrics(candidate, reference_core),
                    "median_ms": median_ms(candidate_fn, args.repeats),
                    "peak_bytes": peak_bytes(candidate_fn),
                },
                "triton_two_pass_fast_exp": {
                    "metrics": metrics(fast_exp_candidate, reference_core),
                    "median_ms": median_ms(fast_exp_fn, args.repeats),
                    "peak_bytes": peak_bytes(fast_exp_fn),
                },
                "cueq": {
                    "metrics": metrics(cueq_output, reference_core),
                    "median_ms": median_ms(cueq_fn, args.repeats),
                    "peak_bytes": peak_bytes(cueq_fn),
                },
                "bioir": {
                    "metrics": metrics(bioir_output, reference_core),
                    "median_ms": median_ms(bioir_fn, args.repeats),
                    "peak_bytes": peak_bytes(bioir_fn),
                },
            },
        }
        report["derived"] = {
            "candidate_vs_cueq_speed": report["results"]["cueq"]["median_ms"] / report["results"]["triton_two_pass"]["median_ms"],
            "candidate_vs_bioir_speed": report["results"]["bioir"]["median_ms"] / report["results"]["triton_two_pass"]["median_ms"],
            "candidate_vs_cueq_mse_improvement": report["results"]["cueq"]["metrics"]["mse"] / report["results"]["triton_two_pass"]["metrics"]["mse"],
            "candidate_vs_bioir_mse_improvement": report["results"]["bioir"]["metrics"]["mse"] / report["results"]["triton_two_pass"]["metrics"]["mse"],
            "fast_exp_vs_accurate_speed": report["results"]["triton_two_pass"]["median_ms"] / report["results"]["triton_two_pass_fast_exp"]["median_ms"],
            "fast_exp_vs_cueq_speed": report["results"]["cueq"]["median_ms"] / report["results"]["triton_two_pass_fast_exp"]["median_ms"],
            "fast_exp_vs_cueq_mse_improvement": report["results"]["cueq"]["metrics"]["mse"] / report["results"]["triton_two_pass_fast_exp"]["metrics"]["mse"],
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
