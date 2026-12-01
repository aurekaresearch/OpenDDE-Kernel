"""BioIR fast-attention injection for OpenDDE's public 1xP Pairformer path.

OpenDDE keeps ownership of its model, pair sharding, Triangle Multiplication,
pair transition and single-feature bridge.  OpenDDE-Kernel replaces only the two
Triangle Attention updates inside a pair block.  The replacement is installed
for the dynamic extent of one prepared model call; no OpenDDE source file is
modified.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from importlib import import_module
from threading import RLock
from typing import Any

from opendde_kernel.api import TriangleAttentionWeights, triangle_attention_update
from opendde_kernel.parallel import ExecutionContext, PairShardSpec
from opendde_kernel.policy import ExecutionPolicy

_PAIRFORMER_SCOPE_LOCK = RLock()
_NUMERICAL_TRACE_LOCK = RLock()
_NUMERICAL_TRACE_CALL_INDEX = 0
_DEBUG_PAIR_OP_INDEX = 0
_FOLDCP_ENVIRONMENT_KEYS = (
    "OPENDDE_FOLDCP_MODE",
    "OPENDDE_FOLDCP_SIZE_DP",
    "OPENDDE_FOLDCP_SIZE_CP",
    "OPENDDE_FOLDCP_TRIMUL_ALLOW_DETERMINISTIC_CHANNEL_CHUNK",
)
_OPENDDE_PARAMETER_GRAD_SHARD_KEY = "FOLDCP_SHARD_PARAMETER_GRADS"
_OPENDDE_FAST_OWNER_RING_ENVIRONMENT = {
    # P=2 otherwise replays full-shape dInput on both ranks.  P>=3 already
    # selects this path in the current OpenDDE branch, so making it explicit
    # gives every CP size the same local-dInput/owner-wgrad contract.
    "FOLDCP_EXACT_OWNER_RING_TRAINING": "1",
    "FOLDCP_RING_OWNER_WGRAD": "1",
    # Route the captured leaf activations while the local Ring dInput is in
    # flight.  The tensors and reduction order are unchanged; only their
    # communication launch is advanced.
    "FOLDCP_RING_PRELAUNCH_ACTIVATIONS": "1",
    # Keep the compact owner-Ring parameter exchange, but form Attention and
    # TriMul LayerNorm dgamma/dbeta from FP32 local partials and reduce the
    # compact parameter buffer in FP32.  This removes the repeatable P4
    # gradient tail without changing forward values or allocating N^2 state.
    "LIFERNEL_RESEARCH_FP32_ATTENTION_LAYER_NORM_WGRAD": "1",
    "LIFERNEL_RESEARCH_FP32_ATTENTION_PARAMETER_REDUCE": "1",
    "LIFERNEL_RESEARCH_FP32_TRIMUL_LAYER_NORM_WGRAD": "1",
}


def record_attention_numerical_trace(
    reference: Any,
    candidate: Any,
    *,
    direction: str,
    site_index: int,
    site_name: str = "",
    input_tensor: Any | None = None,
    mask: Any | None = None,
    weights: TriangleAttentionWeights | None = None,
) -> None:
    """Record one same-input Torch/BioIR comparison for E2E diagnosis.

    This is deliberately an opt-in research facility.  It never changes the
    candidate returned to OpenDDE, and the default path performs no reductions
    or file I/O.  ``site_index`` identifies the owning Pairformer block while
    ``call_index`` preserves the real runtime order across cycles.
    """

    path = os.environ.get("LIFERNEL_TRACE_ATTENTION_NUMERICS")
    if not path:
        return

    import torch

    global _NUMERICAL_TRACE_CALL_INDEX
    with _NUMERICAL_TRACE_LOCK:
        call_index = _NUMERICAL_TRACE_CALL_INDEX
        _NUMERICAL_TRACE_CALL_INDEX += 1

    reference_float = reference.detach().float()
    candidate_float = candidate.detach().float()
    delta = candidate_float - reference_float
    reference_square_sum = reference_float.square().sum()
    delta_square_sum = delta.square().sum()
    record = {
        "call_index": call_index,
        "site_index": int(site_index),
        "site_name": site_name,
        "direction": direction,
        "shape": list(candidate.shape),
        "dtype": str(candidate.dtype),
        "different": int((candidate != reference).sum().item()),
        "max_abs": float(delta.abs().max().item()),
        "mse": float(delta_square_sum.item() / max(delta.numel(), 1)),
        "relative_l2": float(
            torch.sqrt(delta_square_sum).item()
            / max(torch.sqrt(reference_square_sum).item(), 1e-30)
        ),
        "signed_mean": float(delta.mean().item()),
        "reference_rms": float(reference_float.square().mean().sqrt().item()),
        "candidate_rms": float(candidate_float.square().mean().sqrt().item()),
        "candidate_finite": bool(torch.isfinite(candidate).all().item()),
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with _NUMERICAL_TRACE_LOCK, open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")

    capture_call = os.environ.get("LIFERNEL_TRACE_ATTENTION_CAPTURE_CALL")
    capture_path = os.environ.get("LIFERNEL_TRACE_ATTENTION_CAPTURE_PATH")
    if capture_call is None or capture_path is None:
        return
    if call_index != int(capture_call):
        return
    if input_tensor is None or weights is None:
        raise RuntimeError("attention trace capture requires input and weights")
    payload = {
        "trace": record,
        "input": input_tensor.detach().cpu(),
        "mask": None if mask is None else mask.detach().cpu(),
        "reference": reference.detach().cpu(),
        "candidate": candidate.detach().cpu(),
        "weights": {
            name: value.detach().cpu()
            for name, value in vars(weights).items()
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(capture_path)), exist_ok=True)
    torch.save(payload, capture_path)
    if os.environ.get("LIFERNEL_TRACE_ATTENTION_STOP_AFTER_CAPTURE") == "1":
        raise RuntimeError(
            f"OpenDDE-Kernel attention trace captured call {call_index}; diagnostic stop"
        )


def selected_bioir_attention_directions(value: str | None = None) -> frozenset[str]:
    """Return the explicitly selected research directions.

    This switch exists only to localize E2E numerical differences.  Production
    routing remains capability driven; it must never dispatch by an individual
    N or by a benchmark result table.
    """

    setting = (
        os.environ.get("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", "starting")
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    choices = {
        "both": frozenset(("starting", "ending")),
        "starting": frozenset(("starting",)),
        "ending": frozenset(("ending",)),
    }
    if normalized not in choices:
        raise ValueError(
            "LIFERNEL_BIOIR_ATTENTION_DIRECTIONS must be one of both, "
            f"starting, or ending; got {setting!r}"
        )
    return choices[normalized]


def selected_exact_ending_layout(value: str | None = None) -> str:
    """Return the explicit exact-ending projection/layout contract."""

    setting = (
        os.environ.get("LIFERNEL_EXACT_ENDING_LAYOUT", "source-launch")
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    if normalized not in {"source-launch", "compact"}:
        raise ValueError(
            "LIFERNEL_EXACT_ENDING_LAYOUT must be source-launch or compact; "
            f"got {setting!r}"
        )
    return normalized


def selected_exact_attention_directions(value: str | None = None) -> frozenset[str]:
    """Return directions allowed to use the explicit exact CUDA core."""

    setting = (
        os.environ.get("LIFERNEL_EXACT_ATTENTION_DIRECTIONS", "ending")
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    choices = {
        "both": frozenset(("starting", "ending")),
        "starting": frozenset(("starting",)),
        "ending": frozenset(("ending",)),
    }
    if normalized not in choices:
        raise ValueError(
            "LIFERNEL_EXACT_ATTENTION_DIRECTIONS must be one of both, "
            f"starting, or ending; got {setting!r}"
        )
    return choices[normalized]


def preallocated_row_gather_enabled(value: str | None = None) -> bool:
    """Return whether the allocation-safe 1xP gather candidate is enabled."""

    setting = (
        os.environ.get("LIFERNEL_OPENDDE_PREALLOCATE_ROW_GATHER", "0")
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    if normalized not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_OPENDDE_PREALLOCATE_ROW_GATHER must be 0 or 1; "
            f"got {setting!r}"
        )
    return normalized == "1"


def capacity_safe_trimul_enabled(value: str | None = None) -> bool:
    """Whether the BioIR CP candidate may bound deterministic TriMul peaks.

    This remains opt-in until same-N/P E2E speed, memory and numerical gates
    pass.  It changes the channel launch decomposition, not PyTorch's global
    deterministic-algorithm setting.
    """

    setting = (
        os.environ.get("LIFERNEL_BIOIR_CAPACITY_SAFE_TRIMUL", "0")
        if value is None
        else value
    )
    normalized = setting.strip()
    if normalized not in {"0", "1"}:
        raise ValueError("LIFERNEL_BIOIR_CAPACITY_SAFE_TRIMUL must be 0 or 1")
    return normalized == "1"


def bioir_cp_batch_scope_selected(
    value: str | None,
    *,
    canonical_batch: bool,
) -> bool:
    """Apply the OpenDDE stage scope to the internal CP block callback.

    OpenDDE marks structural-token refinement with a non-canonical batch
    context.  The CP callback does not carry module names, so this stage marker
    is the authoritative way to keep ``main``/``trunk`` off that late stack.
    """

    setting = (
        os.environ.get("LIFERNEL_BIOIR_MODULE_SCOPE", "all")
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    if normalized not in {"all", "trunk", "main"}:
        raise ValueError(
            "LIFERNEL_BIOIR_MODULE_SCOPE must be all, trunk, or main; "
            f"got {setting!r}"
        )
    return normalized == "all" or bool(canonical_batch)


def training_row_native_starting_enabled(value: str | None = None) -> bool:
    """Whether training starting attention keeps OpenDDE's row ownership."""

    setting = (
        os.environ.get("LIFERNEL_TRAINING_ROW_NATIVE_STARTING", "1")
        if value is None
        else value
    )
    normalized = setting.strip()
    if normalized not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_TRAINING_ROW_NATIVE_STARTING must be 0 or 1; "
            f"got {setting!r}"
        )
    return normalized == "1"


def opendde_parameter_grad_compatibility_enabled(
    value: str | None = None,
) -> bool:
    """Return whether OpenDDE-Kernel should apply the PyTorch 2.12 wgrad fallback."""

    setting = (
        os.environ.get("LIFERNEL_OPENDDE_PARAMETER_GRAD_COMPATIBILITY", "1")
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    if normalized not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_OPENDDE_PARAMETER_GRAD_COMPATIBILITY must be 0 or 1; "
            f"got {setting!r}"
        )
    return normalized == "1"


def opendde_fast_owner_ring_enabled(value: str | None = None) -> bool:
    """Whether Fast training may overlap owner-wgrad routing with Ring dInput."""

    setting = (
        os.environ.get("LIFERNEL_OPENDDE_FAST_OWNER_RING", "1")
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    if normalized not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_OPENDDE_FAST_OWNER_RING must be 0 or 1; "
            f"got {setting!r}"
        )
    return normalized == "1"


def opendde_fast_local_pair_transition_enabled(
    value: str | None = None,
) -> bool:
    """Whether Fast CP training may use row-local Transition backward.

    This remains opt-in until the real multi-step/E2E gate is complete.  The
    switch exists at the OpenDDE-Kernel adapter boundary so users never need to
    patch OpenDDE or invoke the research-only mode selector directly.
    """

    setting = (
        os.environ.get("LIFERNEL_OPENDDE_FAST_LOCAL_PAIR_TRANSITION", "0")
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    if normalized not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_OPENDDE_FAST_LOCAL_PAIR_TRANSITION must be 0 or 1; "
            f"got {setting!r}"
        )
    return normalized == "1"


def opendde_fast_local_trimul_parameter_gradients_enabled(
    value: str | None = None,
) -> bool:
    """Whether Fast CP training reduces row-local TriMul parameter grads."""

    setting = (
        os.environ.get(
            "LIFERNEL_OPENDDE_FAST_LOCAL_TRIMUL_PARAMETER_GRADIENTS",
            os.environ.get(
                "LIFERNEL_RESEARCH_LOCAL_TRIMUL_PARAMETER_GRADIENTS", "0"
            ),
        )
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    if normalized not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_OPENDDE_FAST_LOCAL_TRIMUL_PARAMETER_GRADIENTS must be "
            f"0 or 1; got {setting!r}"
        )
    return normalized == "1"


def opendde_fast_canonical_parameter_gradients_enabled(
    value: str | None = None,
) -> bool:
    """Whether Fast CP uses the validated selective canonical wgrad replay."""

    setting = (
        os.environ.get(
            "LIFERNEL_OPENDDE_FAST_CANONICAL_PARAMETER_GRADIENTS",
            "0",
        )
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    if normalized not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_OPENDDE_FAST_CANONICAL_PARAMETER_GRADIENTS must be "
            f"0 or 1; got {setting!r}"
        )
    return normalized == "1"


def _local_pair_transition_backward_mode() -> int:
    setting = os.environ.get(
        "LIFERNEL_RESEARCH_LOCAL_PAIR_TRANSITION_BACKWARD", "0"
    )
    if setting not in {"0", "1", "2", "3", "4", "5", "6"}:
        raise ValueError(
            "LIFERNEL_RESEARCH_LOCAL_PAIR_TRANSITION_BACKWARD must be "
            "0, 1, 2, 3, 4, 5 or 6"
        )
    return int(setting)


def _make_local_pair_transition_backward(original: Any, *, mode: int):
    """Keep canonical forward while sharding row-local Transition backward."""

    import torch
    import torch.distributed as dist

    class LocalPairTransitionBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, z_local, transition, spec, group, *parameters):
            ctx.transition = transition
            ctx.spec = spec
            ctx.group = group
            ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
            ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
            ctx.save_for_backward(z_local, *parameters)
            # Preserve the accepted OpenDDE source-launch forward exactly.
            # Only the derivative replay below is row sharded.
            return original(transition, z_local, spec, group=group).detach()

        @staticmethod
        def backward(ctx, grad_output):
            z_local, *parameters = ctx.saved_tensors
            local_grad = grad_output.contiguous()
            valid_rows = int(ctx.spec.valid_rows)
            local_rows = int(ctx.spec.local_size)
            if valid_rows < local_rows:
                local_grad = local_grad.clone()
                local_grad.narrow(-3, valid_rows, local_rows - valid_rows).zero_()
            autocast = lambda: torch.autocast(
                "cuda",
                enabled=ctx.autocast_enabled,
                dtype=ctx.autocast_dtype,
            )
            if mode == 6:
                # Keep the fast row-local derivative graph, but do not round
                # each rank's three projection weight gradients to BF16 before
                # their cross-rank reduction.  Compute those dWs directly with
                # BF16 operands and FP32 accumulation.  The
                # remaining gradients retain the accepted mode-1 semantics.
                #
                # This is intentionally narrower than replaying Transition a
                # second time: dInput, LayerNorm gradients, and the output
                # projection dW all come from this same graph.
                import torch.nn.functional as functional

                named_parameters = tuple(ctx.transition.named_parameters())
                parameter_names = tuple(name for name, _ in named_parameters)
                expected_names = (
                    "layernorm1.weight",
                    "layernorm1.bias",
                    "linear_no_bias_a.weight",
                    "linear_no_bias_b.weight",
                    "linear_no_bias.weight",
                )
                if parameter_names != expected_names:
                    raise ValueError(
                        "FP32 PairTransition projection-gradient mode requires "
                        f"the canonical OpenDDE parameter layout; got "
                        f"{parameter_names!r}"
                    )
                channels = int(z_local.shape[-1])
                flat_input = z_local.detach().reshape(-1, channels)
                flat_grad = local_grad.reshape(-1, channels)
                layernorm_weight, layernorm_bias, _, _, _ = parameters
                with torch.enable_grad(), autocast():
                    flat_input = flat_input.requires_grad_(True)
                    normalized = ctx.transition.layernorm1(flat_input)
                    a_preactivation = ctx.transition.linear_no_bias_a(normalized)
                    a = functional.silu(a_preactivation, inplace=False)
                    b_preactivation = ctx.transition.linear_no_bias_b(normalized)
                    hidden = b_preactivation * a
                    flat_output = ctx.transition.linear_no_bias(hidden)
                    (
                        flat_input_gradient,
                        layernorm_weight_gradient,
                        layernorm_bias_gradient,
                        a_preactivation_gradient,
                        b_preactivation_gradient,
                    ) = torch.autograd.grad(
                        flat_output,
                        (
                            flat_input,
                            layernorm_weight,
                            layernorm_bias,
                            a_preactivation,
                            b_preactivation,
                        ),
                        grad_outputs=flat_grad,
                    )
                # torch.mm(out_dtype=...) maps to a BF16-input/FP32-accumulate
                # GEMM in the CUDA 13 runtime used by the supported wheel.
                # It removes the per-rank BF16 rounding that dominated the
                # P2/P4 A/B weight-gradient error.
                a_weight_gradient = torch.mm(
                    a_preactivation_gradient.transpose(0, 1),
                    normalized,
                    out_dtype=torch.float32,
                )
                b_weight_gradient = torch.mm(
                    b_preactivation_gradient.transpose(0, 1),
                    normalized,
                    out_dtype=torch.float32,
                )
                output_weight_gradient = torch.mm(
                    flat_grad.transpose(0, 1),
                    hidden,
                    out_dtype=torch.float32,
                )
                local_input_gradient = flat_input_gradient.reshape_as(z_local)
                parameter_gradients = (
                    layernorm_weight_gradient,
                    layernorm_bias_gradient,
                    a_weight_gradient,
                    b_weight_gradient,
                    output_weight_gradient,
                )
            elif mode == 5:
                # Preserve the canonical global flat-chunk positions without
                # building a separate autograd graph for every chunk.  At
                # most one leading and one trailing partial chunk are padded;
                # zero output gradients make those padding cells inert.
                primitives = import_module("opendde.model.modules.primitives")
                canonical_rows = int(primitives._TRANSITION_FLAT_CHUNK_ROWS)
                channels = int(z_local.shape[-1])
                original_size = int(ctx.spec.original_size)
                prefix_elements = z_local.numel() // (
                    int(ctx.spec.local_size) * original_size * channels
                )
                if prefix_elements != 1:
                    raise ValueError(
                        "canonical-slab Transition backward currently "
                        "requires a singleton batch prefix"
                    )
                local_begin = int(ctx.spec.row_start) * original_size
                count = valid_rows * original_size
                local_end = local_begin + count
                global_elements = original_size * original_size
                aligned_begin = (local_begin // canonical_rows) * canonical_rows
                if local_end == global_elements:
                    aligned_end = global_elements
                else:
                    aligned_end = min(
                        global_elements,
                        ((local_end + canonical_rows - 1) // canonical_rows)
                        * canonical_rows,
                    )
                launch_rows = aligned_end - aligned_begin
                launch_start = local_begin - aligned_begin
                flat_input = z_local.detach().reshape(-1, channels)
                flat_grad = local_grad.reshape(-1, channels)
                padded_input = flat_input.new_zeros((launch_rows, channels))
                padded_grad = flat_grad.new_zeros((launch_rows, channels))
                padded_input.narrow(0, launch_start, count).copy_(
                    flat_input.narrow(0, 0, count)
                )
                padded_grad.narrow(0, launch_start, count).copy_(
                    flat_grad.narrow(0, 0, count)
                )
                with torch.enable_grad(), autocast():
                    padded_input = padded_input.requires_grad_(True)
                    padded_output = ctx.transition(padded_input)
                    gradients = torch.autograd.grad(
                        padded_output,
                        (padded_input, *parameters),
                        grad_outputs=padded_grad,
                    )
                local_input_gradient = torch.zeros_like(flat_input)
                local_input_gradient.narrow(0, 0, count).copy_(
                    gradients[0].narrow(0, launch_start, count)
                )
                local_input_gradient = local_input_gradient.reshape_as(z_local)
                parameter_gradients = gradients[1:]
            elif mode in {3, 4}:
                primitives = import_module("opendde.model.modules.primitives")
                canonical_rows = int(primitives._TRANSITION_FLAT_CHUNK_ROWS)
                channels = int(z_local.shape[-1])
                flat_input = z_local.detach().reshape(-1, channels)
                flat_grad = local_grad.reshape(-1, channels)
                parameter_accumulators = [
                    torch.zeros_like(parameter, dtype=torch.float32)
                    for parameter in parameters
                ]
                if mode == 4:
                    prefix_elements = z_local.numel() // (
                        int(ctx.spec.local_size)
                        * int(ctx.spec.original_size)
                        * channels
                    )
                    if prefix_elements != 1:
                        raise ValueError(
                            "canonical-position Transition backward currently "
                            "requires a singleton batch prefix"
                        )
                    original_size = int(ctx.spec.original_size)
                    local_begin = int(ctx.spec.row_start) * original_size
                    local_end = local_begin + valid_rows * original_size
                    source_ranges = []
                    chunk_index = local_begin // canonical_rows
                    while chunk_index * canonical_rows < local_end:
                        chunk_start = chunk_index * canonical_rows
                        chunk_end = min(
                            original_size * original_size,
                            chunk_start + canonical_rows,
                        )
                        overlap_start = max(local_begin, chunk_start)
                        overlap_end = min(local_end, chunk_end)
                        if overlap_start < overlap_end:
                            source_ranges.append(
                                (
                                    overlap_start - local_begin,
                                    overlap_end - overlap_start,
                                    overlap_start - chunk_start,
                                    chunk_end - chunk_start,
                                )
                            )
                        chunk_index += 1
                else:
                    source_ranges = [
                        (
                            start,
                            min(canonical_rows, flat_input.shape[0] - start),
                            0,
                            canonical_rows,
                        )
                        for start in range(
                            0, flat_input.shape[0], canonical_rows
                        )
                    ]
                flat_input_gradient = torch.zeros_like(flat_input)
                for source_start, count, launch_start, launch_rows in source_ranges:
                    padded_input = flat_input.new_zeros(
                        (launch_rows, channels)
                    )
                    padded_grad = flat_grad.new_zeros(
                        (launch_rows, channels)
                    )
                    padded_input.narrow(0, launch_start, count).copy_(
                        flat_input.narrow(0, source_start, count)
                    )
                    padded_grad.narrow(0, launch_start, count).copy_(
                        flat_grad.narrow(0, source_start, count)
                    )
                    with torch.enable_grad(), autocast():
                        padded_input = padded_input.requires_grad_(True)
                        padded_output = ctx.transition(padded_input)
                        gradients = torch.autograd.grad(
                            padded_output,
                            (padded_input, *parameters),
                            grad_outputs=padded_grad,
                        )
                    flat_input_gradient.narrow(0, source_start, count).copy_(
                        gradients[0].narrow(0, launch_start, count)
                    )
                    for accumulator, gradient in zip(
                        parameter_accumulators,
                        gradients[1:],
                        strict=True,
                    ):
                        accumulator.add_(gradient.float())
                local_input_gradient = flat_input_gradient.reshape_as(z_local)
                parameter_gradients = tuple(parameter_accumulators)
            else:
                with (
                    torch.enable_grad(),
                    autocast(),
                ):
                    local_input = z_local.detach().requires_grad_(True)
                    local_output = ctx.transition(local_input)
                    if mode == 1:
                        gradients = torch.autograd.grad(
                            local_output,
                            (local_input, *parameters),
                            grad_outputs=local_grad,
                        )
                        local_input_gradient = gradients[0]
                        parameter_gradients = gradients[1:]
                    else:
                        parameter_gradients = torch.autograd.grad(
                            local_output,
                            tuple(parameters),
                            grad_outputs=local_grad,
                        )
            if mode == 2:
                # Retain the canonical full-M GEMM reduction tree for dInput,
                # which is more numerically sensitive than the small wgrads.
                foldcp = import_module(
                    "opendde.distributed.foldcp.pairformer"
                )
                full_input = foldcp._gather_pair_rows_no_autograd(
                    z_local,
                    ctx.spec,
                    ctx.group,
                    reason="opendde_kernel.pair_transition.backward.input",
                )
                full_grad = foldcp._gather_pair_rows_no_autograd(
                    grad_output,
                    ctx.spec,
                    ctx.group,
                    reason="opendde_kernel.pair_transition.backward.output_gradient",
                )
                with torch.enable_grad(), autocast():
                    full_input = full_input.detach().requires_grad_(True)
                    full_output = ctx.transition(full_input)
                    (full_input_gradient,) = torch.autograd.grad(
                        full_output,
                        full_input,
                        grad_outputs=full_grad,
                    )
                local_input_gradient = foldcp._local_pair_rows(
                    full_input_gradient,
                    z_local,
                    ctx.spec,
                )

            # Parameters are O(C^2), while activations are O(N^2 C).  Reduce
            # one compact FP32 buffer so local BF16 partials do not acquire an
            # extra low-precision cross-rank summation error.
            offsets = []
            offset = 0
            for gradient in parameter_gradients:
                offsets.append(offset)
                offset += gradient.numel()
            flat = torch.empty(offset, device=z_local.device, dtype=torch.float32)
            for start, gradient in zip(offsets, parameter_gradients, strict=True):
                flat.narrow(0, start, gradient.numel()).copy_(
                    gradient.reshape(-1)
                )
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=ctx.group)
            reduced = tuple(
                flat.narrow(0, start, parameter.numel())
                .view_as(parameter)
                .to(dtype=parameter.dtype)
                for start, parameter in zip(offsets, parameters, strict=True)
            )
            return (
                local_input_gradient,
                None,
                None,
                None,
                *reduced,
            )

    def replacement(transition, z_local, spec, group=None):
        if group is None or dist.get_world_size(group) == 1:
            return original(transition, z_local, spec, group=group)
        return LocalPairTransitionBackward.apply(
            z_local,
            transition,
            spec,
            group,
            *tuple(transition.parameters()),
        )

    return replacement


def _make_local_trimul_parameter_gradients(pairformer: Any):
    """Reduce small local TriMul wgrads instead of routing N^2 activations.

    Every CP rank already replays the Ring-local residual to obtain dInput.
    Differentiating the same replay with respect to its parameters gives that
    rank's exact mathematical contribution to the global weight gradient.
    Summing those compact parameter gradients removes the owner route's large
    activation/gradient all-to-all.  The reduction order differs from the
    canonical full-shape launch, so this is deliberately a Fast research gate.
    """

    def replacement(
        module,
        z_local,
        mask_local,
        spec,
        group,
        dropout,
        training,
        grad_output,
    ):
        import torch
        import torch.distributed as dist

        replacement._lifernel_calls += 1

        parameters = tuple(module.parameters())
        # P2's large-shard Ring path preserves projection wgrads closely
        # enough that routing full N^2 activations to canonical owners only
        # adds latency and memory.  Its FP32 LayerNorm correction remains
        # active below.  P>=3 keeps the conservative replay: the P4 numerical
        # gate still benefits from its fixed global-order projection wgrads.
        canonical_projection_default = (
            opendde_fast_canonical_parameter_gradients_enabled()
            and dist.get_world_size(group) != 2
        )
        canonical_projections = os.environ.get(
            "LIFERNEL_RESEARCH_CANONICAL_TRIMUL_PROJECTIONS",
            "1" if canonical_projection_default else "0",
        )
        if canonical_projections not in {"0", "1"}:
            raise ValueError(
                "LIFERNEL_RESEARCH_CANONICAL_TRIMUL_PROJECTIONS must be 0 or 1; "
                f"got {canonical_projections!r}"
            )
        route_canonical_projections = canonical_projections == "1"
        fp32_layer_norm_wgrad = os.environ.get(
            "LIFERNEL_RESEARCH_FP32_TRIMUL_LAYER_NORM_WGRAD",
            "1" if opendde_fast_canonical_parameter_gradients_enabled() else "0",
        )
        if fp32_layer_norm_wgrad not in {"0", "1"}:
            raise ValueError(
                "LIFERNEL_RESEARCH_FP32_TRIMUL_LAYER_NORM_WGRAD must be 0 or 1; "
                f"got {fp32_layer_norm_wgrad!r}"
            )
        # Preserve the local FP32 partial at every CP size when requested.
        # P4 used to skip this replay because Attention was the worst leaf;
        # once Attention's own BF16 reduction is repaired, that heuristic
        # merely exposes TriMul LayerNorm as the next precision tail.
        use_fp32_layer_norm_wgrad = fp32_layer_norm_wgrad == "1"
        selected_leaves = []
        layer_norm_capture_names = (
            "__layer_norm_in__",
            "__layer_norm_out__",
        )
        layer_norm_indices = {}
        captures = {}
        handles = []
        pending_activations = None
        prepared_activations = []
        activation_aliases = {}
        parameter_index = None
        if route_canonical_projections or use_fp32_layer_norm_wgrad:
            parameter_index = {
                id(parameter): index for index, parameter in enumerate(parameters)
            }

            def capture_leaf(name):
                def hook(_leaf, inputs, output):
                    if name in captures:
                        raise RuntimeError(
                            f"TriangleMul leaf {name!r} ran more than once"
                        )
                    captures[name] = (inputs[0].detach(), None)

                    def capture_gradient(gradient):
                        activation, _ = captures[name]
                        captures[name] = (activation, gradient.detach())
                        return gradient

                    output.register_hook(capture_gradient)

                return hook

        if route_canonical_projections:
            selected_names = (
                {"linear_a_p", "linear_b_p", "linear_z"}
                if module._outgoing
                else {"linear_b_p", "linear_z"}
            )
            for name, leaf in module.named_modules():
                if name not in selected_names:
                    continue
                indices = tuple(
                    parameter_index[id(parameter)]
                    for parameter in leaf.parameters(recurse=False)
                )
                if indices:
                    selected_leaves.append((name, leaf, indices))

            for name, leaf, _ in selected_leaves:
                handles.append(leaf.register_forward_hook(capture_leaf(name)))
        if use_fp32_layer_norm_wgrad:
            for module_name, capture_name in zip(
                ("layer_norm_in", "layer_norm_out"),
                layer_norm_capture_names,
                strict=True,
            ):
                layer_norm = module.get_submodule(module_name)
                layer_norm_indices[capture_name] = tuple(
                    parameter_index[id(parameter)]
                    for parameter in layer_norm.parameters(recurse=False)
                )
                handles.append(
                    layer_norm.register_forward_hook(
                        capture_leaf(capture_name)
                    )
                )
        with torch.autograd.profiler.record_function(
            "opendde_kernel.triangle_mul_backward.local_dgrad_wgrad"
        ):
            try:
                local_input = z_local.detach().requires_grad_(True)
                local_output = pairformer._LocalTriangleMultiplicationResidualReplay(
                    module,
                    mask_local,
                    spec,
                    group,
                    dropout,
                    training,
                )(local_input)
                if route_canonical_projections:
                    (
                        prepared_activations,
                        activation_aliases,
                        activation_entries,
                        _activation_stages,
                    ) = pairformer._owner_routed_activation_plan(
                        selected_leaves,
                        captures,
                        z_local,
                        spec,
                        dist.get_world_size(group),
                    )
                    pending_activations = pairformer._launch_pair_tensors_to_owners(
                        activation_entries,
                        spec=spec,
                        group=group,
                    )
                gradients = torch.autograd.grad(
                    local_output,
                    (local_input, *parameters),
                    grad_outputs=grad_output.contiguous(),
                )
            finally:
                for handle in handles:
                    handle.remove()
        local_input_gradient = gradients[0]
        local_parameter_gradients = list(gradients[1:])
        if use_fp32_layer_norm_wgrad:
            from opendde_kernel.integrations.opendde_gradient_workspaces import (
                layer_norm_parameter_gradients,
            )

            for module_name, capture_name in zip(
                ("layer_norm_in", "layer_norm_out"),
                layer_norm_capture_names,
                strict=True,
            ):
                activation, gradient = captures[capture_name]
                if gradient is None:
                    raise RuntimeError(
                        f"TriangleMul {module_name} has no output gradient"
                    )
                layer_norm = module.get_submodule(module_name)
                local_layer_norm_gradients = layer_norm_parameter_gradients(
                    activation, gradient, layer_norm.eps,
                )
                indices = layer_norm_indices[capture_name]
                if len(indices) != len(local_layer_norm_gradients):
                    raise RuntimeError(
                        "TriangleMul LayerNorm parameter layout changed unexpectedly"
                    )
                for index, local_gradient in zip(
                    indices,
                    local_layer_norm_gradients,
                    strict=True,
                ):
                    local_parameter_gradients[index] = local_gradient
        if route_canonical_projections:
            rank = dist.get_rank(group)
            world_size = dist.get_world_size(group)
            gradient_entries = []
            for leaf_index, (name, _, _) in enumerate(selected_leaves):
                activation, _axis, was_full = prepared_activations[leaf_index]
                del activation
                _, gradient = captures[name]
                if gradient is None:
                    raise RuntimeError(
                        f"TriangleMul projection {name!r} has no output gradient"
                    )
                if was_full:
                    gradient = pairformer._local_pair_rows(
                        gradient,
                        z_local,
                        spec,
                    )
                gradient_entries.append(
                    (
                        (name, "gradient"),
                        gradient,
                        leaf_index % world_size,
                        pairformer._pair_shard_axis(gradient, spec),
                    )
                )
            pending_gradients = pairformer._launch_pair_tensors_to_owners(
                gradient_entries,
                spec=spec,
                group=group,
            )
            with torch.autograd.profiler.record_function(
                "opendde_kernel.triangle_mul_backward.canonical_projection_route"
            ):
                routed = pending_activations.wait()
                routed.update(pending_gradients.wait())
            for leaf_index, (name, leaf, indices) in enumerate(selected_leaves):
                for index in indices:
                    local_parameter_gradients[index] = torch.zeros_like(
                        parameters[index]
                    )
                owner = leaf_index % world_size
                if rank != owner:
                    continue
                activation_full = routed[activation_aliases[(name, "activation")]]
                gradient_full = routed[(name, "gradient")]
                projection_stride_sensitive = (
                    module._outgoing and name == "linear_a_p"
                ) or (not module._outgoing and name == "linear_b_p")
                if projection_stride_sensitive:
                    gradient_full = (
                        gradient_full.movedim(-1, -3)
                        .contiguous()
                        .movedim(-3, -1)
                    )
                leaf_parameters = tuple(leaf.parameters(recurse=False))
                replay_output = leaf(activation_full)
                exact_gradients = torch.autograd.grad(
                    replay_output,
                    leaf_parameters,
                    grad_outputs=gradient_full,
                )
                for index, gradient in zip(
                    indices,
                    exact_gradients,
                    strict=True,
                ):
                    local_parameter_gradients[index] = gradient
        reduced_parameter_gradients = [None] * len(parameters)
        with torch.autograd.profiler.record_function(
            "opendde_kernel.triangle_mul_backward.local_wgrad_all_reduce"
        ):
            gradient_dtypes = tuple(
                dict.fromkeys(
                    gradient.dtype for gradient in local_parameter_gradients
                )
            )
            for dtype in gradient_dtypes:
                indices = [
                    index
                    for index, gradient in enumerate(local_parameter_gradients)
                    if gradient.dtype == dtype
                ]
                flat = torch.cat(
                    [local_parameter_gradients[index].reshape(-1) for index in indices]
                )
                dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
                offset = 0
                for index in indices:
                    parameter = parameters[index]
                    reduced_parameter_gradients[index] = (
                        flat.narrow(0, offset, parameter.numel())
                        .view_as(parameter)
                        .to(dtype=parameter.dtype)
                    )
                    offset += parameter.numel()
        parameter_gradients = tuple(reduced_parameter_gradients)
        return local_input_gradient, parameter_gradients

    replacement._lifernel_local_trimul = True
    replacement._lifernel_calls = 0
    return replacement


@contextmanager
def opendde_fast_owner_ring_training(policy: ExecutionPolicy) -> Iterator[None]:
    """Bound the validated Fast owner-Ring schedule to one prepared call.

    Explicit OpenDDE settings always win.  Compatibility/Exact policies keep
    their original launch decisions until their independent bitwise gate is
    complete.
    """

    enabled = (
        policy.numerical_mode.value == "fast"
        and opendde_fast_owner_ring_enabled()
    )
    changed: list[str] = []
    if enabled:
        for key, desired in _OPENDDE_FAST_OWNER_RING_ENVIRONMENT.items():
            if key not in os.environ:
                os.environ[key] = desired
                changed.append(key)
    try:
        yield
    finally:
        for key in changed:
            os.environ.pop(key, None)


@contextmanager
def opendde_training_parameter_grad_compatibility() -> Iterator[None]:
    """Avoid a partial-LayerNorm-wgrad failure in the unified training branch.

    OpenDDE's owner-wgrad path can assign the weight and bias of one native
    LayerNorm to different CP ranks.  PyTorch 2.12's partial-input autograd
    request then returns an empty parameter gradient for P>=4.  Until OpenDDE
    groups those coupled leaves under one owner, use its canonical-gradient
    fallback only inside a prepared OpenDDE-Kernel training call.  An explicit user
    setting always wins, and the process environment is restored on exit.
    """

    previous = os.environ.get(_OPENDDE_PARAMETER_GRAD_SHARD_KEY)
    changed = previous is None and opendde_parameter_grad_compatibility_enabled()
    if changed:
        os.environ[_OPENDDE_PARAMETER_GRAD_SHARD_KEY] = "0"
    try:
        yield
    finally:
        if changed:
            os.environ.pop(_OPENDDE_PARAMETER_GRAD_SHARD_KEY, None)


def _make_preallocated_row_gather(original: Any, real_pairformer: Any):
    """Reserve all gather outputs before peers enter the collective.

    The frozen OpenDDE path allocates its final contiguous output after the
    all-gather, requiring a second rank-status collective to make a possible
    OOM safe.  Reserving that output together with the source/gather buffers
    keeps the same peak storage and values while making assembly
    allocation-free.  Unsupported mesh layouts retain the original helper.
    """

    def gather(
        local_tensor: Any,
        mesh: Any,
        dim: int,
        length: int | None = None,
    ) -> Any:
        import torch.distributed as dist

        side = int(mesh.layout.shape[1])
        if not (int(mesh.layout.shape[0]) == 1 and side >= 3):
            return original(local_tensor, mesh, dim, length)
        normalized_dim = dim if dim >= 0 else local_tensor.ndim + dim
        local_width = int(local_tensor.shape[normalized_dim])
        padded_length = side * local_width
        output_length = padded_length if length is None else int(length)
        if output_length < 0 or output_length > padded_length:
            raise ValueError(
                f"row gather length must be in [0, {padded_length}], "
                f"got {output_length}"
            )

        def allocate():
            source = local_tensor.movedim(normalized_dim, 0).contiguous()
            gathered = source.new_empty((padded_length,) + tuple(source.shape[1:]))
            result_shape = list(local_tensor.shape)
            result_shape[normalized_dim] = output_length
            return source, gathered, local_tensor.new_empty(result_shape)

        buffers = real_pairformer.run_group_rank_action_synchronized(
            allocate,
            group=mesh.group_row,
            description="OpenDDE-Kernel preallocated row all-gather",
        )
        if buffers is None:  # pragma: no cover - every rank runs the action
            raise RuntimeError("OpenDDE-Kernel row all-gather returned no buffers.")
        source, gathered, result = buffers
        dist.all_gather_into_tensor(gathered, source, group=mesh.group_row)
        del source
        source_view = gathered.narrow(0, 0, output_length).movedim(
            0, normalized_dim
        )
        result.copy_(source_view)
        del source_view, gathered
        return result

    return gather


@contextmanager
def opendde_foldcp_environment(plan: Any) -> Iterator[None]:
    """Publish a OpenDDE-Kernel CP plan to OpenDDE only for one model call."""

    previous = {key: os.environ.get(key) for key in _FOLDCP_ENVIRONMENT_KEYS}
    os.environ["OPENDDE_FOLDCP_MODE"] = "distributed"
    os.environ["OPENDDE_FOLDCP_SIZE_DP"] = "1"
    os.environ["OPENDDE_FOLDCP_SIZE_CP"] = str(plan.cp_size)
    if capacity_safe_trimul_enabled():
        os.environ[
            "OPENDDE_FOLDCP_TRIMUL_ALLOW_DETERMINISTIC_CHANNEL_CHUNK"
        ] = "1"
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _weights(module: Any) -> TriangleAttentionWeights:
    return TriangleAttentionWeights(
        norm_weight=module.layer_norm.weight,
        norm_bias=module.layer_norm.bias,
        triangle_bias_weight=module.linear.weight,
        q_weight=module.mha.linear_q.weight,
        k_weight=module.mha.linear_k.weight,
        v_weight=module.mha.linear_v.weight,
        output_weight=module.mha.linear_o.weight,
        gate_weight=module.mha.linear_g.weight,
    )


def _execution_from_opendde(mesh: Any, z_spec: Any) -> ExecutionContext:
    import torch.distributed as dist

    if tuple(mesh.layout.shape) != (1, int(mesh.layout.shape[1])):
        raise NotImplementedError("BioIR Pairformer integration requires a 1xP mesh")
    group = mesh.group_2d
    rank = dist.get_rank(group=group)
    world_size = dist.get_world_size(group=group)
    if world_size != int(mesh.layout.shape[1]):
        raise ValueError("OpenDDE mesh and process group sizes differ")
    pair_row_dim, _pair_col_dim = z_spec.pair_dims
    global_size = int(z_spec.original_shape[pair_row_dim])
    start, padded_stop = (int(value) for value in z_spec.col_range)
    stop = min(padded_stop, global_size)
    padded_size = (padded_stop - start) * world_size
    shard = PairShardSpec(
        global_size=global_size,
        rank=rank,
        world_size=world_size,
        start=start,
        stop=stop,
        padded_size=padded_size,
    )
    return ExecutionContext.ring(group, shard)


def _execution_from_opendde_training(group: Any, pair_spec: Any) -> ExecutionContext:
    """Translate OpenDDE's equal-width padded training shard contract."""

    import torch.distributed as dist

    rank = dist.get_rank(group=group)
    world_size = dist.get_world_size(group=group)
    shard = PairShardSpec.padded_for_rank(
        int(pair_spec.original_size), rank, world_size
    )
    if (
        int(pair_spec.padded_size) != shard.padded_size
        or int(pair_spec.local_size) != shard.padded_local_size
        or int(pair_spec.row_start) != rank * shard.padded_local_size
        or int(pair_spec.valid_rows) != shard.local_size
    ):
        raise ValueError("OpenDDE and OpenDDE-Kernel training shard metadata differ")
    return ExecutionContext.ring(group, shard)


def _ending_sharded_dropout_residual(
    column_input: Any,
    column_update: Any,
    execution: ExecutionContext,
    valid_rows: int,
    dropout: float,
    training: bool,
    fused_ops: Any,
):
    """Apply canonical ending DropoutRowwise without gathering pair activations."""

    import torch

    shard = execution.shard_spec
    if shard is None:
        raise ValueError("ending dropout requires pair-shard metadata")
    # Evaluation has no dropout mask or backward consumer.  Reuse the owned
    # column-layout input for the residual instead of allocating an
    # update-sized multiply and a second update-sized add result.
    if not training and not torch.is_grad_enabled():
        column_input.add_(column_update)
        return column_input

    dropout_shape = list(column_input.shape)
    dropout_shape[-3] = 1
    dropout_shape[-2] = shard.global_size
    dropout_ones = column_input.new_ones(dropout_shape)
    dropout_mask = fused_ops.dropout_add_rowwise(
        torch.zeros_like(dropout_ones),
        dropout_ones,
        dropout,
        training,
    )
    local_dropout_mask = dropout_mask.narrow(-2, shard.start, valid_rows)
    return column_input + column_update * local_dropout_mask


def _bioir_training_triangle_attention_residual(
    module: Any,
    z_local: Any,
    mask_local: Any,
    pair_spec: Any,
    *,
    group: Any,
    triangle_attention: str,
    chunk_size: int | None,
    dropout: float,
    training: bool,
    full_mask: Any = None,
    ending: bool,
    policy: ExecutionPolicy,
    fallback: Any,
    dispatch_observer: Any = None,
):
    """Inject OpenDDE-Kernel into OpenDDE's row-sharded training Pairformer API.

    OpenDDE training owns rows ``[N_local, N, C]`` while OpenDDE-Kernel's public
    Ring boundary owns columns ``[N, N_local, C]``.  A transpose therefore
    swaps starting/ending semantics without materializing the global pair
    tensor.  The ending direction still performs the mathematically required
    distributed row/column transpose inside OpenDDE-Kernel.
    """

    import torch
    import torch.distributed as dist

    if os.environ.get("LIFERNEL_CP_FULL_KEY_ATTENTION", "0") != "0":
        from opendde_kernel.integrations.cp_full_key_attention import try_update
        selected = try_update(module, z_local, mask_local, pair_spec, group=group,
                              ending=ending, policy=policy, training=training,
                              dispatch_observer=dispatch_observer)
        if selected is not None:
            return selected

    if (
        group is None
        or dist.get_world_size(group=group) == 1
        # Every rank must make the same dispatch decision.  When P > N,
        # OpenDDE's padded layout contains empty ranks; letting only those
        # ranks fall back would mismatch OpenDDE-Kernel's collectives and deadlock.
        or int(pair_spec.original_size) < dist.get_world_size(group=group)
        # The public OpenDDE-Kernel profile deliberately keeps cuEq as the
        # *unselected* component fallback.  OpenDDE therefore carries
        # ``triangle_attention="cuequivariance"`` into this callback even
        # for directions that the surrounding OpenDDE-Kernel scope selected.  Do
        # not interpret that legacy config value as a request to bypass the
        # already-selected OpenDDE-Kernel operator; doing so silently routed the
        # whole Pairformer back through cuEq and made crop-768 fail once the
        # optimizer state was resident.  Unknown kernels still fall back.
        or triangle_attention not in {"torch", "cuequivariance"}
        or z_local.ndim not in {3, 4}
        or (z_local.ndim == 4 and z_local.shape[0] != 1)
        or z_local.dtype not in {torch.float16, torch.bfloat16}
    ):
        if dispatch_observer is not None:
            dispatch_observer("fallback")
        return fallback(
            module,
            z_local,
            mask_local,
            pair_spec,
            group=group,
            triangle_attention=triangle_attention,
            chunk_size=chunk_size,
            dropout=dropout,
            training=training,
            full_mask=full_mask,
        )

    # ``chunk_size`` is an OpenDDE Torch implementation detail, not part of
    # the Triangle Attention mathematical contract.  The selected OpenDDE-Kernel
    # Ring implementation performs its own bounded local tiling, so forwarding
    # a large-N OpenDDE chunk request to the Torch fallback both duplicates
    # work and recreates the full softmax tensor that CP is meant to avoid.

    if dispatch_observer is not None:
        dispatch_observer("opendde_kernel")

    execution = _execution_from_opendde_training(group, pair_spec)
    valid_rows = execution.shard_spec.local_size
    if valid_rows == 0:  # guarded collectively above
        raise RuntimeError("empty OpenDDE-Kernel training shard reached unexpectedly")
    batched = z_local.ndim == 4
    pair_input = z_local.squeeze(0) if batched else z_local
    pair_mask = (
        None
        if mask_local is None
        else (mask_local.squeeze(0) if batched else mask_local)
    )
    row_input = pair_input[:valid_rows]
    row_mask = (
        row_input.new_ones(row_input.shape[:-1])
        if pair_mask is None
        else pair_mask[:valid_rows]
    )
    row_native_bytes = row_input.numel() * row_input.element_size()
    row_native_max_bytes = int(
        os.environ.get(
            "LIFERNEL_INFERENCE_ROW_NATIVE_MAX_BYTES",
            str(4 * 1024**3),
        )
    )
    if row_native_max_bytes < 0:
        raise ValueError(
            "LIFERNEL_INFERENCE_ROW_NATIVE_MAX_BYTES must be non-negative"
        )
    # The structural-token refiner can expand a residue input to roughly
    # twice as many pair rows.  P2/N1800 then makes a single BF16 local-row
    # activation about 5.9 GiB; retaining normalized/Q/K/V/output buffers and
    # asking the gate projection for one more activation OOMs an 80-GB GPU.
    # Inference already has a bounded Ring/two-pass implementation below, so
    # keep the lower-overhead row-native route only while its *actual* tensor
    # fits the explicit byte budget.  Training preserves its independently
    # qualified derivative path and fixed-crop contract.
    row_native_capacity_ok = training or (
        row_native_max_bytes > 0 and row_native_bytes <= row_native_max_bytes
    )
    exact_training_forward = (
        os.environ.get("LIFERNEL_TRAINING_EXACT_FORWARD", "0") == "1"
    )
    residual_applied = False
    if (
        not ending
        and training_row_native_starting_enabled()
        and not exact_training_forward
        and row_native_capacity_ok
    ):
        # OpenDDE already owns the complete rows needed by starting-node
        # attention.  Keep that ownership instead of entering OpenDDE-Kernel's
        # column boundary only to transpose to rows and back again.
        from opendde_kernel.distributed.bioir_ring import (
            bioir_training_local_rows_triangle_attention_update,
        )

        row_update = bioir_training_local_rows_triangle_attention_update(
            row_input,
            row_mask,
            _weights(module),
            execution,
            eps=module.layer_norm.eps,
        )
    else:
        column_input = row_input.transpose(-3, -2).contiguous()
        column_mask = row_mask.transpose(-2, -1).contiguous()
        column_update = triangle_attention_update(
            column_input,
            column_mask,
            _weights(module),
            # The layout transpose swaps the two triangle directions.  Keep
            # ``ending`` here so disabling row-native starting is a faithful
            # control rather than changing the attention semantics.
            starting=ending,
            chunk_size=None,
            eps=module.layer_norm.eps,
            inf=module.inf,
            mask_is_left_aligned=True,
            policy=policy,
            execution=execution,
        )
        fused_ops = import_module("opendde.model.modules.fused_ops")
        if ending:
            # Pairformer applies ending Attention after transposing the pair
            # tensor and therefore shares DropoutRowwise's mask over the
            # *transposed* row dimension.  Applying dropout after transposing
            # the update back (the old implementation) swaps the sharing
            # axis and is observably wrong whenever dropout is enabled.
            #
            # Materialise only the canonical O(N*C) dropout mask, not the
            # O(N^2*C) full pair tensor.  Every rank consumes the same RNG
            # extent and then selects its owned original rows, matching the
            # unsharded OpenDDE launch while keeping pair activations sharded.
            column_output = _ending_sharded_dropout_residual(
                column_input,
                column_update,
                execution,
                valid_rows,
                dropout,
                training,
                fused_ops,
            )
            output = column_output.transpose(-3, -2)
            if training or torch.is_grad_enabled():
                output = output.contiguous()
            residual_applied = True
        else:
            row_update = column_update.transpose(-3, -2).contiguous()
    if not residual_applied:
        fused_ops = import_module("opendde.model.modules.fused_ops")
        output = fused_ops.dropout_add_rowwise(
            row_input,
            row_update,
            dropout,
            training,
        )
    if valid_rows != int(pair_spec.local_size):
        output = torch.nn.functional.pad(
            output,
            (0, 0, 0, 0, 0, int(pair_spec.local_size) - valid_rows),
        )
    return output.unsqueeze(0) if batched else output


def _bioir_pairformer_block_pair_ops(
    block: Any,
    z_local: Any,
    mesh: Any,
    pair_mask_local: Any = None,
    z_spec: Any = None,
    chunk_size: int | None = None,
    release_cache: bool = False,
    *,
    policy: ExecutionPolicy,
    fallback: Any,
    real_pairformer_module: Any | None = None,
    sharded_block_ids: frozenset[int] = frozenset(),
    sharded_ending_module_ids: frozenset[int] = frozenset(),
):
    """Run one OpenDDE pair block, replacing only Triangle Attention."""

    import torch

    global _DEBUG_PAIR_OP_INDEX
    debug_finite = os.environ.get("LIFERNEL_DEBUG_FINITE") == "1"
    call_index = _DEBUG_PAIR_OP_INDEX if debug_finite else -1
    if debug_finite:
        _DEBUG_PAIR_OP_INDEX += 1

    def check_finite(label: str, tensor: Any) -> None:
        if not debug_finite:
            return
        finite = torch.isfinite(tensor)
        if bool(finite.all()):
            return
        count = int((~finite).sum().item())
        finite_values = tensor.detach()[finite]
        max_abs = (
            float(finite_values.abs().max().item()) if finite_values.numel() else float("nan")
        )
        raise RuntimeError(
            "OpenDDE-Kernel non-finite Pairformer state: "
            f"call={call_index}, stage={label}, count={count}, max_abs_finite={max_abs}"
        )

    forced_structural = (
        id(block) in sharded_block_ids
        or id(getattr(block, "tri_att_end", None)) in sharded_ending_module_ids
    )
    layout_shape = tuple(mesh.layout.shape)
    supported_shape = bool(layout_shape) and layout_shape[0] == 1
    supported_dtype = z_local.dtype in {torch.float16, torch.bfloat16}
    if (
        os.environ.get("LIFERNEL_DEBUG_STRUCTURAL_ENDING_DISPATCH") == "1"
        and not getattr(block, "_lifernel_structural_block_probe_logged", False)
    ):
        print(
            "OpenDDE-Kernel structural block probe: "
            f"block_id={id(block)} selected={forced_structural} "
            f"selected_count={len(sharded_block_ids)} "
            f"ending_selected={id(getattr(block, 'tri_att_end', None)) in sharded_ending_module_ids} "
            f"z_spec={z_spec is not None} layout={layout_shape} "
            f"shape={tuple(z_local.shape)} dtype={z_local.dtype}",
            flush=True,
        )
        block._lifernel_structural_block_probe_logged = True

    if z_spec is None or not supported_shape or not supported_dtype:
        return fallback(
            block,
            z_local,
            mesh,
            pair_mask_local,
            z_spec,
            chunk_size,
            release_cache,
        )

    real_pairformer = real_pairformer_module
    if real_pairformer is None:
        # OpenDDE renamed this package after the first Fold-CP integration.
        # Keep the fallback for older public builds, but bind all helper calls
        # to the same module whose block hook we replaced.  Importing only the
        # legacy path silently left the current ``foldcp_inference`` bridge on
        # Torch for structural-token samples.
        for module_name in (
            "opendde.distributed.foldcp_inference.real_pairformer",
            "opendde.distributed.foldcp.real_pairformer",
        ):
            try:
                real_pairformer = import_module(module_name)
                break
            except ModuleNotFoundError as error:
                if error.name != module_name:
                    raise
        if real_pairformer is None:
            raise RuntimeError("OpenDDE real Pairformer module is unavailable")
    canonical_batch = bool(real_pairformer._triatt_canonical_batch_enabled())
    if (
        not canonical_batch
        and os.environ.get("LIFERNEL_DEBUG_STRUCTURAL_ENDING_DISPATCH") == "1"
        and not getattr(block, "_lifernel_structural_block_dispatch_logged", False)
    ):
        print(
            "OpenDDE-Kernel structural block dispatch: "
            f"block_id={id(block)} selected={forced_structural} "
            f"selected_count={len(sharded_block_ids)} shape={tuple(z_local.shape)}",
            flush=True,
        )
        block._lifernel_structural_block_dispatch_logged = True
    if not forced_structural and not bioir_cp_batch_scope_selected(
        None,
        canonical_batch=canonical_batch,
    ):
        return fallback(
            block,
            z_local,
            mesh,
            pair_mask_local,
            z_spec,
            chunk_size,
            release_cache,
        )
    check_finite("input", z_local)
    z_local = real_pairformer.distributed_triangle_multiplication_update(
        block.tri_mul_out,
        z_local,
        mesh,
        pair_mask_local,
        residual_local=z_local,
        z_spec=z_spec,
    )
    check_finite("tri_mul_out", z_local)
    z_local = real_pairformer.distributed_triangle_multiplication_update(
        block.tri_mul_in,
        z_local,
        mesh,
        pair_mask_local,
        residual_local=z_local,
        z_spec=z_spec,
    )
    check_finite("tri_mul_in", z_local)

    execution = _execution_from_opendde(mesh, z_spec)
    shard = execution.shard_spec
    if shard is None:  # pragma: no cover - construction above always provides one
        raise RuntimeError("missing OpenDDE-Kernel shard metadata")
    global_size = shard.global_size
    local_size = shard.local_size
    selected_directions = (
        frozenset(("starting", "ending"))
        if forced_structural
        else selected_bioir_attention_directions()
    )
    exact_ending_library = os.environ.get("LIFERNEL_EXACT_ENDING_LIBRARY")
    exact_metadata_library = os.environ.get("LIFERNEL_EXACT_METADATA_LIBRARY")
    exact_ending_layout = selected_exact_ending_layout()
    exact_attention_directions = selected_exact_attention_directions()
    from opendde_kernel.execution_mode import explicit_inference_enabled

    differentiable = not explicit_inference_enabled() and (
        z_local.requires_grad
        or any(parameter.requires_grad for parameter in block.parameters())
    )
    if bool(exact_ending_library) != bool(exact_metadata_library):
        raise ValueError(
            "exact ending Attention requires both LIFERNEL_EXACT_ENDING_LIBRARY "
            "and LIFERNEL_EXACT_METADATA_LIBRARY"
        )

    for direction, attention in (
        ("starting", block.tri_att_start),
        ("ending", block.tri_att_end),
    ):
        use_exact_attention = (
            not differentiable
            and direction in exact_attention_directions
            and bool(exact_ending_library)
        )
        if direction not in selected_directions and not use_exact_attention:
            if direction == "starting":
                z_local = real_pairformer.distributed_triangle_attention_update(
                    attention,
                    z_local,
                    mesh,
                    pair_mask_local,
                    residual_local=z_local,
                    z_spec=z_spec,
                    chunk_size=chunk_size,
                )
            else:
                z_local = real_pairformer._one_by_p_triangle_attention_ending_update(
                    attention,
                    z_local,
                    mesh,
                    pair_mask_local,
                    z_spec=z_spec,
                    chunk_size=chunk_size,
                )
            check_finite(f"{direction}_original", z_local)
            continue

        z_valid = z_local[:global_size, :local_size]
        mask_valid = (
            None
            if pair_mask_local is None
            else pair_mask_local[:global_size, :local_size]
        )
        if use_exact_attention and direction == "starting":
            from opendde_kernel.distributed.bioir_ring import (
                bioir_distributed_triangle_attention_starting_update_exact,
            )
            from opendde_kernel.ops.exact_attention import (
                UnsupportedExactAttentionFamily,
            )

            debug_reference = None
            if os.environ.get("LIFERNEL_DEBUG_EXACT_FIRST_BLOCK") == "1":
                debug_state = z_local.clone()
                debug_reference = real_pairformer.distributed_triangle_attention_update(
                    attention,
                    debug_state,
                    mesh,
                    pair_mask_local,
                    residual_local=debug_state,
                    z_spec=z_spec,
                    chunk_size=chunk_size,
                )
            try:
                update = bioir_distributed_triangle_attention_starting_update_exact(
                    z_valid,
                    mask_valid,
                    _weights(attention),
                    execution,
                    eps=attention.layer_norm.eps,
                    inf=attention.inf,
                    mask_is_left_aligned=True,
                    exact_library_path=exact_ending_library,
                    exact_metadata_library_path=exact_metadata_library,
                )
            except UnsupportedExactAttentionFamily:
                z_local = real_pairformer.distributed_triangle_attention_update(
                    attention,
                    z_local,
                    mesh,
                    pair_mask_local,
                    residual_local=z_local,
                    z_spec=z_spec,
                    chunk_size=chunk_size,
                )
                check_finite(f"{direction}_exact_fallback", z_local)
            else:
                check_finite(f"{direction}_exact_update", update)
                z_valid.add_(update)
                check_finite(f"{direction}_exact_residual", z_valid)
                del update
                if debug_reference is not None:
                    import torch.distributed as dist

                    delta = z_local.float() - debug_reference.float()
                    different = int((z_local != debug_reference).sum())
                    print(
                        "LIFERNEL_EXACT_BLOCK_COMPARE",
                        {
                            "call": call_index,
                            "rank": dist.get_rank(),
                            "direction": direction,
                            "shape": tuple(z_local.shape),
                            "valid_shape": tuple(z_valid.shape),
                            "different": different,
                            "max_abs": float(delta.abs().max()),
                        },
                        flush=True,
                    )
                    if different:
                        raise RuntimeError("OpenDDE-Kernel exact block diagnostic stop")
            continue
        if use_exact_attention:
            if exact_ending_layout == "compact":
                from opendde_kernel.distributed.bioir_ring import (
                    bioir_distributed_triangle_attention_ending_update,
                )
                from opendde_kernel.ops.exact_attention import (
                    UnsupportedExactAttentionFamily,
                )

                try:
                    update = bioir_distributed_triangle_attention_ending_update(
                        z_valid,
                        mask_valid,
                        _weights(attention),
                        execution,
                        eps=attention.layer_norm.eps,
                        inf=attention.inf,
                        mask_is_left_aligned=True,
                        local_backend="exact-cuda",
                        exact_library_path=exact_ending_library,
                        exact_metadata_library_path=exact_metadata_library,
                    )
                except UnsupportedExactAttentionFamily:
                    pass
                else:
                    check_finite(f"{direction}_compact_update", update)
                    z_valid.add_(update)
                    check_finite(f"{direction}_compact_residual", z_valid)
                    del update
                    continue
            from opendde_kernel.ops.exact_attention import (
                exact_attention_core_bf16,
                select_exact_attention_schedule,
            )

            original_attention = real_pairformer._foldcp_attention

            def exact_attention(
                query,
                key,
                value,
                biases,
                _original_attention=original_attention,
            ):
                if (
                    query.dtype != torch.bfloat16
                    or query.shape[-1] != 32
                    or key.shape[-2] > 2048
                    or len(biases) != 2
                ):
                    return _original_attention(query, key, value, biases)
                exact_schedule = select_exact_attention_schedule(
                    query,
                    value,
                    metadata_library_path=exact_metadata_library,
                )
                if exact_schedule is None:
                    return _original_attention(query, key, value, biases)
                return exact_attention_core_bf16(
                    query,
                    key.transpose(-1, -2),
                    biases[0],
                    biases[1],
                    value,
                    library_path=exact_ending_library,
                    schedule=exact_schedule,
                )

            real_pairformer._foldcp_attention = exact_attention
            try:
                z_local = real_pairformer._one_by_p_triangle_attention_ending_update(
                    attention,
                    z_local,
                    mesh,
                    pair_mask_local,
                    z_spec=z_spec,
                    chunk_size=chunk_size,
                )
            finally:
                real_pairformer._foldcp_attention = original_attention
            check_finite(f"{direction}_exact_residual", z_local)
            continue
        else:
            update = triangle_attention_update(
                z_valid,
                mask_valid,
                _weights(attention),
                starting=bool(attention.starting),
                chunk_size=None,
                eps=attention.layer_norm.eps,
                inf=attention.inf,
                mask_is_left_aligned=True,
                policy=policy,
                execution=execution,
            )
        check_finite(f"{direction}_update", update)
        if differentiable:
            updated_valid = z_valid + update
            pad_rows = z_local.shape[0] - updated_valid.shape[0]
            pad_columns = z_local.shape[1] - updated_valid.shape[1]
            if pad_rows or pad_columns:
                import torch.nn.functional as F

                z_local = F.pad(
                    updated_valid,
                    (0, 0, 0, pad_columns, 0, pad_rows),
                )
            else:
                z_local = updated_valid
            z_valid = z_local[:global_size, :local_size]
        else:
            z_valid.add_(update)
        check_finite(f"{direction}_residual", z_valid)
        del update

    z_local = real_pairformer.distributed_pair_transition_update(
        block.pair_transition,
        z_local,
        mesh,
        residual_local=z_local,
        z_spec=z_spec,
    )
    check_finite("pair_transition", z_local)
    if release_cache:
        real_pairformer._foldcp_release_pairformer_block_cache()
    return z_local.contiguous()


@contextmanager
def opendde_bioir_pairformer_scope(
    policy: ExecutionPolicy,
    *,
    sharded_block_ids: frozenset[int] = frozenset(),
    sharded_ending_module_ids: frozenset[int] = frozenset(),
) -> Iterator[None]:
    """Temporarily inject OpenDDE-Kernel Attention into one OpenDDE model call.

    OpenDDE v1.1.1 has no callback argument at this internal block boundary.
    The lock makes the bounded replacement safe against concurrent model calls
    in one Python process.  Distributed workers are separate processes.
    """

    attribute = "_distributed_pairformer_block_pair_ops"
    with _PAIRFORMER_SCOPE_LOCK:
        patched: list[tuple[Any, Any, Any | None]] = []
        for module_name in (
            "opendde.distributed.foldcp_inference.real_pairformer",
            "opendde.distributed.foldcp.real_pairformer",
        ):
            try:
                real_pairformer = import_module(module_name)
            except ModuleNotFoundError as error:
                if error.name != module_name:
                    raise
                continue
            if not hasattr(real_pairformer, attribute):
                continue
            original = getattr(real_pairformer, attribute)
            row_gather_attribute = "_ring_gather_by_row"
            original_row_gather = getattr(
                real_pairformer,
                row_gather_attribute,
                None,
            )
            replacement = partial(
                _bioir_pairformer_block_pair_ops,
                policy=policy,
                fallback=original,
                real_pairformer_module=real_pairformer,
                sharded_block_ids=sharded_block_ids,
                sharded_ending_module_ids=sharded_ending_module_ids,
            )
            setattr(real_pairformer, attribute, replacement)
            if (
                original_row_gather is not None
                and preallocated_row_gather_enabled()
            ):
                setattr(
                    real_pairformer,
                    row_gather_attribute,
                    _make_preallocated_row_gather(
                        original_row_gather,
                        real_pairformer,
                    ),
                )
            patched.append((real_pairformer, original, original_row_gather))
        if not patched:
            raise RuntimeError("this OpenDDE build exposes no Pairformer pair-op hook")
        if os.environ.get("LIFERNEL_DEBUG_STRUCTURAL_ENDING_DISPATCH") == "1":
            print(
                "OpenDDE-Kernel Pairformer hooks: "
                + ", ".join(module.__name__ for module, _, _ in patched),
                flush=True,
            )
        try:
            yield
        finally:
            for real_pairformer, original, original_row_gather in reversed(patched):
                setattr(real_pairformer, attribute, original)
                if original_row_gather is not None:
                    setattr(
                        real_pairformer,
                        "_ring_gather_by_row",
                        original_row_gather,
                    )


@contextmanager
def opendde_bioir_training_pairformer_scope(
    policy: ExecutionPolicy,
    *,
    sharded_ending_module_ids: frozenset[int] = frozenset(),
) -> Iterator[None]:
    """Inject OpenDDE-Kernel into OpenDDE's unified row-sharded train/infer block.

    This adapter targets the ``forward_foldcp_local`` API used by the
    train/infer-unified OpenDDE branch.  It is deliberately separate from the
    public v1.1.1 inference adapter because the two releases expose different
    internal boundaries.
    """

    pairformer = import_module("opendde.model.modules.pairformer")
    foldcp_pairformer = import_module("opendde.distributed.foldcp.pairformer")
    start_attribute = "distributed_triangle_attention_residual"
    end_attribute = "distributed_triangle_attention_end_residual"
    transition_attribute = "distributed_pair_transition"
    trimul_wgrad_attribute = "_owner_routed_triangle_parameter_gradients"
    selected_directions = selected_bioir_attention_directions()
    patch_start = "starting" in selected_directions
    patch_all_end = "ending" in selected_directions
    patch_end = patch_all_end or bool(sharded_ending_module_ids)
    with (
        _PAIRFORMER_SCOPE_LOCK,
        opendde_training_parameter_grad_compatibility(),
        opendde_fast_owner_ring_training(policy),
    ):
        original_start = getattr(pairformer, start_attribute)
        original_end = getattr(pairformer, end_attribute)
        original_transition = getattr(pairformer, transition_attribute, None)
        original_trimul_wgrad = getattr(
            foldcp_pairformer, trimul_wgrad_attribute, None
        )
        # The model-level adapter and an instance-level checkpoint wrapper can
        # legitimately nest.  Reuse the outer replacement so an unsupported
        # call cannot build an unnecessary chain of fallback partials.
        if (
            (not patch_start or getattr(original_start, "_lifernel_training_scope", False))
            and (not patch_end or getattr(original_end, "_lifernel_training_scope", False))
        ):
            yield
            return
        replacement_start = partial(
            _bioir_training_triangle_attention_residual,
            ending=False,
            policy=policy,
            fallback=original_start,
        )
        def replacement_end(module: Any, *args: Any, **kwargs: Any):
            # The release route keeps main-trunk ending Attention on the
            # higher-accuracy fallback, but structural-token refinement can
            # be much longer than the residue crop.  OpenDDE's fallback
            # gathers that tensor to full shape during backward, defeating CP
            # and OOMing high-atom samples.  Select by stable module identity,
            # never by a tuned N threshold, so only the capacity-critical
            # refiner retains OpenDDE-Kernel's row-sharded ending path.
            forced_structural = id(module) in sharded_ending_module_ids
            if (
                forced_structural
                and os.environ.get(
                    "LIFERNEL_DEBUG_STRUCTURAL_ENDING_DISPATCH", "0"
                )
                == "1"
                and not getattr(module, "_lifernel_structural_dispatch_logged", False)
            ):
                z_local = args[0] if args else None
                print(
                    "OpenDDE-Kernel structural ending dispatch: "
                    f"shape={getattr(z_local, 'shape', None)} "
                    f"dtype={getattr(z_local, 'dtype', None)} "
                    f"triangle_attention={kwargs.get('triangle_attention')} "
                    f"chunk_size={kwargs.get('chunk_size')}",
                    flush=True,
                )
                module._lifernel_structural_dispatch_logged = True
            if not patch_all_end and not forced_structural:
                return original_end(module, *args, **kwargs)
            return _bioir_training_triangle_attention_residual(
                module,
                *args,
                ending=True,
                policy=policy,
                fallback=original_end,
                **kwargs,
            )
        replacement_start._lifernel_training_scope = True
        replacement_end._lifernel_training_scope = True
        if patch_start:
            setattr(
                pairformer,
                start_attribute,
                replacement_start,
            )
        if patch_end:
            setattr(
                pairformer,
                end_attribute,
                replacement_end,
            )
        local_transition_mode = _local_pair_transition_backward_mode()
        if (
            local_transition_mode == 0
            and policy.numerical_mode.value == "fast"
            and opendde_fast_local_pair_transition_enabled()
        ):
            local_transition_mode = (
                6
                if opendde_fast_canonical_parameter_gradients_enabled()
                else 1
            )
        if original_transition is not None and local_transition_mode:
            setattr(
                pairformer,
                transition_attribute,
                _make_local_pair_transition_backward(
                    original_transition,
                    mode=local_transition_mode,
                ),
            )
        if (
            original_trimul_wgrad is not None
            and policy.numerical_mode.value == "fast"
            and opendde_fast_local_trimul_parameter_gradients_enabled()
        ):
            setattr(
                foldcp_pairformer,
                trimul_wgrad_attribute,
                _make_local_trimul_parameter_gradients(foldcp_pairformer),
            )
        try:
            yield
        finally:
            if patch_start:
                setattr(pairformer, start_attribute, original_start)
            if patch_end:
                setattr(pairformer, end_attribute, original_end)
            if original_transition is not None:
                setattr(pairformer, transition_attribute, original_transition)
            if original_trimul_wgrad is not None:
                setattr(
                    foldcp_pairformer,
                    trimul_wgrad_attribute,
                    original_trimul_wgrad,
                )


@contextmanager
def opendde_bioir_runtime_pairformer_scope(
    policy: ExecutionPolicy,
    *,
    sharded_ending_module_ids: frozenset[int] = frozenset(),
    sharded_block_ids: frozenset[int] = frozenset(),
) -> Iterator[None]:
    """Patch every supported OpenDDE Pairformer boundary present at runtime."""

    pairformer = import_module("opendde.model.modules.pairformer")
    has_training_api = hasattr(
        getattr(pairformer, "PairformerBlock", object),
        "forward_foldcp_local",
    )
    has_public_inference_api = False
    for module_name in (
        "opendde.distributed.foldcp_inference.real_pairformer",
        "opendde.distributed.foldcp.real_pairformer",
    ):
        try:
            real_pairformer = import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name:
                raise
            continue
        has_public_inference_api = has_public_inference_api or hasattr(
            real_pairformer,
            "_distributed_pairformer_block_pair_ops",
        )
    if not has_training_api and not has_public_inference_api:
        raise RuntimeError("this OpenDDE build exposes no supported Pairformer hook")
    with ExitStack() as stack:
        if has_training_api:
            stack.enter_context(
                opendde_bioir_training_pairformer_scope(
                    policy,
                    sharded_ending_module_ids=sharded_ending_module_ids,
                )
            )
        if has_public_inference_api:
            stack.enter_context(
                opendde_bioir_pairformer_scope(
                    policy,
                    sharded_block_ids=sharded_block_ids,
                    sharded_ending_module_ids=sharded_ending_module_ids,
                )
            )
        yield
