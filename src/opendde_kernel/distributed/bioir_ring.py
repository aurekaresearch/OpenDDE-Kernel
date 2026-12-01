"""OpenDDE-Kernel-owned arbitrary-P Ring around a BioIR local attention block."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from opendde_kernel.parallel import ExecutionContext, OperatorParallelMode, PairShardSpec

_COMPILED_BIOIR_BACKWARD_TILE = None
_COMPILED_BIOIR_BF16_BACKWARD_TILE = None
_DEBUG_BIOIR_BACKWARD_CALLS = 0
_LOCAL_WORLD_ONE_GROUP = object()


@dataclass(frozen=True)
class RingAttentionResult:
    """Local query output and final FP32 LSE in OpenDDE-Kernel layout."""

    output: object
    lse: object


@dataclass
class _PendingGather:
    source: object
    parts: list
    work: object
    dim: int

    def finish(self):
        import torch

        self.work.wait()
        parts = self.parts
        result = torch.cat(parts, dim=self.dim)
        self.source = None
        self.parts = []
        self.work = None
        return result


# PyTorch's frozen CUDA BF16 linear path partitions the flattened row axis
# before the cuBLASLt launch at this grid-derived boundary (65,534 x 16).  A
# very small final segment can select a different numerical family.  Exact CP
# must preserve those public segment boundaries without materializing P=1.
_PUBLIC_BF16_LINEAR_SEGMENT_ROWS = 65_534 * 16
_PUBLIC_BF16_LINEAR_STABLE_ROWS = 12_288


_TRIANGLE_WEIGHT_NAMES = (
    "norm_weight",
    "norm_bias",
    "triangle_bias_weight",
    "q_weight",
    "k_weight",
    "v_weight",
    "output_weight",
    "gate_weight",
)


def _qkv_gradient_pack_shapes_match(gradients) -> bool:
    """Return whether Q/K/V gradients share one stackable layout."""

    return len(gradients) >= 3 and all(
        gradient.shape == gradients[0].shape for gradient in gradients[1:3]
    )


def _training_sharded_core_enabled() -> bool:
    """Whether to distribute only the O(N^3) Torch attention core."""

    return os.environ.get("LIFERNEL_TRAINING_RING_SHARD_CORE", "0") == "1"


def _training_fast_local_ending_enabled() -> bool:
    """Use BioIR forward plus local Torch backward for ending attention."""

    return os.environ.get("LIFERNEL_TRAINING_RING_FAST_LOCAL_ENDING", "0") == "1"


def _training_fast_local_ending_backend() -> str:
    """Select the local ending core without changing the public default.

    ``two-pass`` is a bounded research alternative to the BioIR forward core.
    It keeps the existing 1xP projection/gather/gate shell so an A/B test
    isolates attention arithmetic rather than changing the whole module at
    once.
    """

    engine = os.environ.get("LIFERNEL_TRAINING_FORWARD_ENGINE", "bioir").strip().lower()
    if engine not in {"bioir", "cueq", "two-pass"}:
        # ``native`` is supported by the row-local starting path, but the
        # column-sharded ending entry does not yet have an equivalent layout
        # adapter. Fail closed instead of silently benchmarking BioIR.
        raise ValueError(
            "fast local ending requires LIFERNEL_TRAINING_FORWARD_ENGINE "
            "to be 'bioir', 'cueq', or 'two-pass'"
        )
    return engine


def _training_fast_local_starting_enabled() -> bool:
    """Transpose to row ownership and run a fully local starting update."""

    return os.environ.get("LIFERNEL_TRAINING_RING_FAST_LOCAL_STARTING", "0") == "1"


def _training_bioir_consistent_backward_enabled() -> bool:
    """Differentiate the BioIR forward state instead of a Torch replay."""

    return os.environ.get("LIFERNEL_TRAINING_BIOIR_CONSISTENT_BACKWARD", "0") == "1"


def _training_exact_forward_enabled() -> bool:
    """Use the bitwise-validated exact BF16 core in training forward.

    The enclosing custom autograd bridge still replays the frozen public
    Torch operation for backward. This remains opt-in until same-N/same-P
    training and trajectory gates pass.
    """

    return os.environ.get("LIFERNEL_TRAINING_EXACT_FORWARD", "0") == "1"


def _training_exact_library_paths() -> tuple[str, str]:
    operator = os.environ.get("LIFERNEL_EXACT_ENDING_LIBRARY")
    metadata = os.environ.get("LIFERNEL_EXACT_METADATA_LIBRARY")
    if not operator or not metadata:
        raise ValueError(
            "LIFERNEL_TRAINING_EXACT_FORWARD requires both "
            "LIFERNEL_EXACT_ENDING_LIBRARY and "
            "LIFERNEL_EXACT_METADATA_LIBRARY"
        )
    return operator, metadata


def _resolve_bioir_backward_engine(
    requested: str,
    sequence: int,
    *,
    bias_head_stride: int | None = None,
) -> str:
    """Choose a derivative whose validated ABI accepts the current layout."""

    if requested not in {
        "auto",
        "inductor",
        "native",
        "dual",
        "native-fast",
        "cudnn",
        "efficient",
        "cueq",
    }:
        raise ValueError(
            "LIFERNEL_BIOIR_BACKWARD_ENGINE must be auto, inductor, native, "
            "dual, native-fast, cudnn, efficient, or cueq"
        )
    efficient_min_sequence = int(
        os.environ.get("LIFERNEL_BIOIR_EFFICIENT_MIN_SEQUENCE", "64")
    )
    if efficient_min_sequence < 1:
        raise ValueError(
            "LIFERNEL_BIOIR_EFFICIENT_MIN_SEQUENCE must be positive"
        )
    if requested == "native-fast":
        return "dual"
    if requested in {"inductor", "native", "dual", "cudnn", "cueq"}:
        return requested
    # Product auto mode must remain a OpenDDE-Kernel-owned derivative. Prefer the
    # accepted AOT native derivative when the installed library is present;
    # source-only environments retain the analytical fallback. cuEq is an
    # explicit benchmark/diagnostic engine only, and CUDA 13's private
    # efficient derivative can emit non-finite gradients for masked rows.
    if requested == "auto":
        configured_library = os.environ.get("LIFERNEL_CUDA_LIBRARY")
        native_library = (
            Path(configured_library).expanduser()
            if configured_library
            else Path(__file__).resolve().parents[1]
            / "lib"
            / "lifernel_cuda.so"
        )
        return "native" if native_library.is_file() else "inductor"
    efficient_supported = sequence >= efficient_min_sequence
    if efficient_supported:
        return "efficient"
    return "inductor"


def _bioir_backward_full_query_min() -> int:
    full_query_min = int(
        os.environ.get("LIFERNEL_BIOIR_BACKWARD_FULL_QUERY_MIN", "768")
    )
    if full_query_min < 1:
        raise ValueError("BioIR full-query threshold must be positive")
    return full_query_min


def _use_strided_ending_backward(sequence: int) -> bool:
    """Avoid transpose copies below the measured strided-kernel crossover."""

    mode = os.environ.get("LIFERNEL_BIOIR_BACKWARD_STRIDED_ENDING", "auto")
    if mode not in {"auto", "0", "1"}:
        raise ValueError(
            "LIFERNEL_BIOIR_BACKWARD_STRIDED_ENDING must be auto, 0, or 1"
        )
    if mode != "auto":
        return mode == "1"
    max_sequence = int(
        os.environ.get("LIFERNEL_BIOIR_BACKWARD_STRIDED_MAX_SEQUENCE", "400")
    )
    if max_sequence < 1:
        raise ValueError(
            "LIFERNEL_BIOIR_BACKWARD_STRIDED_MAX_SEQUENCE must be positive"
        )
    return sequence <= max_sequence


def _resolve_bioir_backward_finite_mask(
    engine: str,
    *,
    mask_is_full: bool,
    queries: int,
) -> bool:
    """Select the validated finite padding mask for large fused derivatives."""

    mode = os.environ.get("LIFERNEL_BIOIR_BACKWARD_FINITE_MASK", "auto")
    if mode not in {"auto", "0", "1"}:
        raise ValueError(
            "LIFERNEL_BIOIR_BACKWARD_FINITE_MASK must be auto, 0, or 1"
        )
    if engine != "efficient" or mask_is_full:
        return False
    if mode != "auto":
        return mode == "1"
    return queries >= _bioir_backward_full_query_min()


def _resolve_bioir_backward_tiles(
    engine: str,
    *,
    rows: int,
    queries: int,
    heads: int,
    keys: int,
    full_query_is_safe: bool,
) -> tuple[int, int]:
    """Choose derivative tiles from the actual score-workspace lifetime.

    The efficient derivative benefits from keeping the complete query range in
    one launch: splitting queries repeats K/V-gradient accumulation.  Bound the
    query range only when one outer row would exceed the configured workspace,
    then derive the outer tile from the remaining budget.  The analytical
    Inductor fallback keeps its smaller compile-friendly query tile.
    """

    workspace_bytes = int(
        os.environ.get(
            "LIFERNEL_BIOIR_BACKWARD_WORKSPACE_BYTES",
            str(1024 * 1024 * 1024),
        )
    )
    if workspace_bytes < 1:
        raise ValueError("BioIR backward workspace must be positive")

    score_bytes_per_element = (
        4 if engine in {"efficient", "native", "dual"} else 16
    )
    score_bytes_per_query = max(
        1,
        score_bytes_per_element * heads * keys,
    )
    full_query_min = _bioir_backward_full_query_min()
    automatic_query_tile = (
        queries
        if engine == "inductor" and queries < full_query_min
        else
        min(queries, max(1, workspace_bytes // score_bytes_per_query))
        if engine in {"native", "dual"}
        else
        min(queries, max(1, workspace_bytes // score_bytes_per_query))
        if (
            engine == "efficient"
            and full_query_is_safe
            and queries >= full_query_min
        )
        else min(queries, 128)
    )
    query_tile = int(
        os.environ.get(
            "LIFERNEL_BIOIR_BACKWARD_QUERY_TILE",
            str(automatic_query_tile),
        )
    )
    if query_tile < 1:
        raise ValueError("BioIR backward tiles must be positive")
    query_tile = min(query_tile, queries)

    score_bytes_per_outer = max(1, score_bytes_per_query * query_tile)
    automatic_outer_tile = max(
        1,
        min(rows, workspace_bytes // score_bytes_per_outer),
    )
    outer_tile = int(
        os.environ.get(
            "LIFERNEL_BIOIR_BACKWARD_OUTER_TILE",
            str(automatic_outer_tile),
        )
    )
    if outer_tile < 1:
        raise ValueError("BioIR backward tiles must be positive")
    return query_tile, min(outer_tile, rows)


def _differentiable_replicated_ragged_gather(local, dim, execution):
    return _replicated_ragged_gather_autograd_function().apply(
        local,
        dim,
        execution,
    )


class _ReplicatedRaggedGatherMethods:
    @staticmethod
    def forward(ctx, local, dim, execution):
        shard = execution.shard_spec
        normalized_dim = dim if dim >= 0 else local.ndim + dim
        ctx.dim = normalized_dim
        ctx.execution = execution
        return _all_gather_ragged_dim(
            local,
            normalized_dim,
            shard,
            execution.process_group,
        )

    @staticmethod
    def backward(ctx, grad_output):
        import torch.distributed as dist

        shard = ctx.execution.shard_spec
        # Every rank consumed the replicated tensor for different output rows.
        # Sum those contributions, then return only the source-owned slice.
        full_gradient = grad_output.contiguous()
        dist.all_reduce(
            full_gradient,
            op=dist.ReduceOp.SUM,
            group=ctx.execution.process_group,
        )
        return (
            full_gradient.narrow(
                ctx.dim,
                shard.start,
                shard.local_size,
            ).contiguous(),
            None,
            None,
        )


@lru_cache(maxsize=1)
def _replicated_ragged_gather_autograd_function():
    import torch

    class _ReplicatedRaggedGather(torch.autograd.Function):
        forward = staticmethod(_ReplicatedRaggedGatherMethods.forward)
        backward = staticmethod(_ReplicatedRaggedGatherMethods.backward)

    return _ReplicatedRaggedGather


def _training_local_rows_torch_update(
    x_rows,
    mask_rows,
    params,
    execution: ExecutionContext,
    *,
    eps: float,
    inf: float,
):
    """Differentiable starting-style update for independent local outer rows."""

    import math

    import torch

    from opendde_kernel.reference.triangle_attention import _softmax_no_cast
    from opendde_kernel.reference.triangle_multiplication import _layer_norm, _linear

    weights = dict(zip(_TRIANGLE_WEIGHT_NAMES, params))
    no_heads = int(weights["triangle_bias_weight"].shape[0])
    projected = int(weights["q_weight"].shape[0])
    hidden = projected // no_heads
    normalized = _layer_norm(
        x_rows,
        weights["norm_weight"],
        weights["norm_bias"],
        eps,
    )

    def project(weight):
        value = _linear(normalized, weight)
        return value.view(*value.shape[:-1], no_heads, hidden).transpose(-2, -3)

    query = project(weights["q_weight"])
    key = project(weights["k_weight"])
    value = project(weights["v_weight"])
    local_bias_projection = _linear(
        normalized,
        weights["triangle_bias_weight"],
    )
    full_bias_projection = _differentiable_replicated_ragged_gather(
        local_bias_projection,
        0,
        execution,
    )
    triangle_bias = full_bias_projection.permute(2, 0, 1).unsqueeze(0)
    query /= math.sqrt(hidden)
    key = key.transpose(-1, -2)
    attention = torch.matmul(query, key)
    attention += (inf * (mask_rows - 1))[:, None, None, :]
    attention += triangle_bias
    attention = _softmax_no_cast(attention, -1)
    update = torch.matmul(attention, value).transpose(-2, -3)
    gate_logits = _linear(normalized, weights["gate_weight"])
    gate_logits = gate_logits.view(*gate_logits.shape[:-1], no_heads, hidden)
    update = update * torch.sigmoid(gate_logits)
    update = update.reshape(*update.shape[:-2], projected)
    update = _linear(update, weights["output_weight"])
    return update.contiguous()


def _training_local_rows_bioir_update(
    x_rows,
    mask_rows,
    params,
    execution: ExecutionContext,
    *,
    eps: float,
    consistent_backward: bool = False,
    return_normalized: bool = False,
    inference_core=None,
):
    """BioIR update for independent local outer rows.

    The ordinary path is forward-only and is used by the enclosing Ring
    autograd bridge.  ``consistent_backward`` installs a tiled analytical
    backward derived from the exact output/LSE returned by that BioIR launch.
    """

    import torch

    from opendde_kernel.backends.bioir import (
        _bioir_triangle_attention_block_canonical,
        fused_gated_linear,
    )
    from opendde_kernel.ops.native_triangle_attention import (
        native_triangle_attention_canonical,
    )
    from opendde_kernel.reference.triangle_multiplication import _layer_norm, _linear

    weights = dict(zip(_TRIANGLE_WEIGHT_NAMES, params))
    no_heads = int(weights["triangle_bias_weight"].shape[0])
    projected = int(weights["q_weight"].shape[0])
    hidden = projected // no_heads
    forward_engine = os.environ.get(
        "LIFERNEL_TRAINING_FORWARD_ENGINE", "bioir"
    ).strip().lower()
    if inference_core is not None:
        if consistent_backward or torch.is_grad_enabled():
            raise ValueError("an inference core cannot replace a differentiable attention path")
        forward_engine = "native"
    if forward_engine not in {"bioir", "cueq", "native", "two-pass"}:
        raise ValueError(
            "LIFERNEL_TRAINING_FORWARD_ENGINE must be 'bioir', 'cueq', "
            "'native', or 'two-pass'"
        )
    normalized = _layer_norm(
        x_rows,
        weights["norm_weight"],
        weights["norm_bias"],
        eps,
    )

    def project(weight):
        value = _linear(normalized, weight)
        return value.view(*value.shape[:-1], no_heads, hidden)

    fused_qkvg = (
        forward_engine == "two-pass"
        and normalized.dtype is torch.bfloat16
        and os.environ.get("LIFERNEL_RESEARCH_TWO_PASS_TRAINING_QKVG", "0")
        == "1"
    )
    gate_logits = None
    if fused_qkvg:
        from opendde_kernel.ops.head_major_projection import (
            project_bioir_qkvg_weights_training,
        )

        query, key, value, gate_logits = project_bioir_qkvg_weights_training(
            normalized,
            weights["q_weight"],
            weights["k_weight"],
            weights["v_weight"],
            weights["gate_weight"],
            heads=no_heads,
            head_dim=hidden,
        )
    else:
        query = project(weights["q_weight"])
        key = project(weights["k_weight"])
        value = project(weights["v_weight"])
    local_bias_projection = _linear(
        normalized,
        weights["triangle_bias_weight"],
    )
    full_bias_projection = (
        _differentiable_replicated_ragged_gather(
            local_bias_projection,
            0,
            execution,
        )
        if consistent_backward
        else _all_gather_ragged_dim(
            local_bias_projection,
            0,
            execution.shard_spec,
            execution.process_group,
        )
    )
    triangle_bias = full_bias_projection.permute(2, 0, 1).unsqueeze(0)
    sequence = int(query.shape[-3])
    padded_sequence = ((sequence + 7) // 8) * 8
    query = _pad_dim(query.unsqueeze(0), padded_sequence, -3)
    key = _pad_dim(key.unsqueeze(0), padded_sequence, -3)
    value = _pad_dim(value.unsqueeze(0), padded_sequence, -3)
    padded_mask = _pad_dim(mask_rows.unsqueeze(0), padded_sequence, -1)
    triangle_bias = _pad_dim(triangle_bias, padded_sequence, -2)
    triangle_bias = _pad_dim(triangle_bias, padded_sequence, -1)
    if forward_engine == "two-pass":
        import math

        from opendde_kernel.ops.two_pass_attention import (
            two_pass_attention_training,
        )

        lengths = (padded_mask > 0.5).sum(
            dim=-1, dtype=torch.int32
        ).contiguous()
        attention_output = two_pass_attention_training(
            query,
            key,
            value,
            triangle_bias.contiguous(),
            lengths,
            query_scale=1.0 / math.sqrt(hidden),
        )
    elif forward_engine == "cueq":
        import math

        from cuequivariance_ops_torch import triangle_attention

        cueq_mask = (padded_mask > 0.5)[:, :, None, None, :]
        attention_output = triangle_attention(
            query.permute(0, 1, 3, 2, 4).contiguous(),
            key.permute(0, 1, 3, 2, 4).contiguous(),
            value.permute(0, 1, 3, 2, 4).contiguous(),
            triangle_bias.unsqueeze(1).contiguous(),
            mask=cueq_mask,
            scale=1.0 / math.sqrt(hidden),
            return_aux=False,
        ).permute(0, 1, 3, 2, 4).contiguous()
    elif forward_engine == "native":
        core = native_triangle_attention_canonical if inference_core is None else inference_core
        attention_output = core(
            query,
            key,
            value,
            padded_mask,
            triangle_bias,
            save_backward_state=consistent_backward,
        )
    else:
        attention_output = (
            _bioir_attention_with_consistent_backward(
                query,
                key,
                value,
                padded_mask,
                triangle_bias,
            )
            if consistent_backward
            else _bioir_triangle_attention_block_canonical(
                query,
                key,
                value,
                padded_mask,
                triangle_bias,
            ).output
        )
    if inference_core is not None:
        # The explicit core above is forward-only and already rejects grad
        # and consistent-backward execution. These attention inputs are dead
        # after its launch; retaining them through gate/output projection can
        # add several full row slabs to the inference high-water mark.
        del query, key, value, padded_mask, triangle_bias
        del local_bias_projection, full_bias_projection
    attention_output = attention_output.squeeze(0)[..., :sequence, :, :]
    # The OpenDDE-Kernel-owned native/two-pass engines must not enter BioIR merely
    # for the elementwise gate.  Besides violating the self-hosted backend
    # contract, doing so loads the complete optional BioIR runtime in every
    # CP worker.  Keep the external fused helper only for the explicit BioIR
    # engine; the self-hosted paths use the same differentiable Torch sigmoid
    # boundary as their backward replay.
    if consistent_backward or forward_engine != "bioir":
        if gate_logits is None:
            gate_logits = _linear(normalized, weights["gate_weight"])
        gate_logits = gate_logits.view(*x_rows.shape[:-1], no_heads, hidden)
        update = attention_output * gate_logits.sigmoid()
        update = update.reshape(*x_rows.shape[:-1], projected)
    else:
        update = fused_gated_linear(
            normalized,
            weights["gate_weight"],
            attention_output.reshape(*x_rows.shape[:-1], projected),
        )
    output = _linear(update, weights["output_weight"]).contiguous()
    if return_normalized:
        return output, normalized
    return output


def _layer_norm_parameter_gradients_fp32(x, grad_normalized, eps):
    """Recompute LayerNorm dweight/dbias with FP32 local reductions.

    The distributed row-local training bridge normally lets autocast produce
    BF16 LayerNorm parameter gradients and only then reduces them across CP
    ranks.  The repeated P4 precision tail is already present before that
    collective, so changing only the collective dtype cannot remove it.  This
    helper reconstructs the public LayerNorm normalized input in FP32 and
    performs the two parameter reductions in FP32 before the cross-rank sum.
    """

    import torch
    import torch.nn.functional as F

    normalized_fp32 = F.layer_norm(
        x.float(),
        (x.shape[-1],),
        weight=None,
        bias=None,
        eps=eps,
    )
    grad_fp32 = grad_normalized.float()
    reduce_dims = tuple(range(x.ndim - 1))
    weight_grad = (grad_fp32 * normalized_fp32).sum(dim=reduce_dims)
    bias_grad = grad_fp32.sum(dim=reduce_dims)
    return weight_grad, bias_grad


def bioir_training_local_rows_triangle_attention_update(
    x_rows,
    mask_rows,
    weights,
    execution: ExecutionContext,
    *,
    eps: float = 1e-5,
):
    """Differentiate a row-owned BioIR update without a CP transpose.

    Unified OpenDDE training already owns ``[N_local, N, C]`` rows for its
    starting-node attention.  Routing those rows through the public
    column-sharded boundary would transpose locally, run the same row-local
    update, and transpose back.  This boundary keeps the existing BioIR
    forward/consistent-backward contract while removing those redundant
    copies.  Parameter gradients retain the canonical CP all-reduce.
    """

    import torch.distributed as dist

    if execution.parallel_mode is not OperatorParallelMode.RING:
        raise ValueError("row-local training update requires a CP execution context")
    shard = execution.shard_spec
    if shard is None:
        raise ValueError("row-local training update requires a pair shard")
    if x_rows.ndim != 3 or x_rows.shape[:2] != (
        shard.local_size,
        shard.global_size,
    ):
        raise ValueError("row-local training update expects [N_local,N,C]")
    if mask_rows is None:
        mask_rows = x_rows.new_ones(x_rows.shape[:-1])
    if mask_rows.shape != x_rows.shape[:-1]:
        raise ValueError("row-local mask must match x_rows without channels")
    if dist.get_world_size(group=execution.process_group) != shard.world_size:
        raise ValueError("execution group and pair shard world sizes must match")
    params = tuple(getattr(weights, name) for name in _TRIANGLE_WEIGHT_NAMES)
    # OpenDDE may already checkpoint the enclosing Pairformer block.  Wrapping
    # the complete update in a second custom-autograd replay then recomputes
    # LayerNorm, all projections, gating and the output projection once more
    # during backward.  At P=1 that replay has no communication benefit and
    # was measured to dominate both latency and peak temporary memory.  Keep
    # the ordinary PyTorch graph for the inexpensive shell and install the
    # custom derivative only around the BioIR Attention core.  Multi-rank
    # execution retains the enclosing bridge until its parameter-gradient
    # reduction is moved to the direct path as well.
    direct_autograd = os.environ.get(
        "LIFERNEL_TRAINING_DIRECT_AUTOGRAD", "0"
    ) == "1"
    if direct_autograd and shard.world_size == 1:
        return _training_local_rows_bioir_update(
            x_rows,
            mask_rows,
            params,
            execution,
            eps=eps,
            consistent_backward=True,
        )
    return _training_local_rows_autograd_function().apply(
        x_rows,
        mask_rows,
        *params,
        execution,
        eps,
    )


class _TrainingLocalRowsAttentionMethods:
    @staticmethod
    def forward(ctx, x_rows, mask_rows, *args):
        import torch

        from opendde_kernel.execution_mode import explicit_inference_mode

        execution, eps = args[-2:]
        params = args[:-2]
        # This custom Function owns the backward contract for the complete
        # row-local update.  Its internal forward must therefore use the
        # forward-only BioIR primitives even though its inputs require grad.
        # Make that choice explicit instead of depending on ambient grad mode;
        # activation checkpoint replay otherwise selects a different graph.
        with explicit_inference_mode():
            output = _training_local_rows_bioir_update(
                x_rows,
                mask_rows,
                params,
                execution,
                eps=eps,
            )
        ctx.execution = execution
        ctx.eps = eps
        ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.save_for_backward(x_rows, mask_rows, *params)
        return output.contiguous()

    @staticmethod
    def backward(ctx, grad_output):
        import torch

        if torch.is_grad_enabled():
            raise RuntimeError(
                "OpenDDE-Kernel row-local training supports first-order gradients only"
            )
        x_rows, mask_rows, *params = ctx.saved_tensors
        replay_input = x_rows.detach().requires_grad_(True)
        replay_params = [
            value.detach().requires_grad_(value.requires_grad) for value in params
        ]
        fp32_layer_norm_wgrad = os.environ.get(
            "LIFERNEL_RESEARCH_FP32_ATTENTION_LAYER_NORM_WGRAD", "0"
        )
        if fp32_layer_norm_wgrad not in {"0", "1"}:
            raise ValueError(
                "LIFERNEL_RESEARCH_FP32_ATTENTION_LAYER_NORM_WGRAD must be 0 or 1"
            )
        # P2's existing BF16 path is already within the cuEq precision band;
        # the repeatable reduction tail begins at P4.  Route by CP topology,
        # never by a benchmark-specific N.
        use_fp32_layer_norm_wgrad = (
            fp32_layer_norm_wgrad == "1"
            and ctx.execution.shard_spec.world_size >= 4
        )
        with torch.enable_grad(), torch.autocast(
            "cuda",
            enabled=ctx.autocast_enabled,
            dtype=ctx.autocast_dtype,
        ):
            replay_result = _training_local_rows_bioir_update(
                replay_input,
                mask_rows,
                replay_params,
                ctx.execution,
                eps=ctx.eps,
                consistent_backward=True,
                return_normalized=use_fp32_layer_norm_wgrad,
            )
            if use_fp32_layer_norm_wgrad:
                replayed, normalized = replay_result
            else:
                replayed = replay_result
            differentiable = [
                index
                for index, value in enumerate(replay_params)
                if value.requires_grad
            ]
            gradient_inputs = [
                replay_input,
                *(replay_params[index] for index in differentiable),
            ]
            if use_fp32_layer_norm_wgrad:
                gradient_inputs.append(normalized)
            computed = torch.autograd.grad(
                replayed,
                gradient_inputs,
                grad_output,
                create_graph=False,
                allow_unused=False,
            )
        local_parameter_grads = [None] * len(params)
        parameter_computed = (
            computed[1:-1] if use_fp32_layer_norm_wgrad else computed[1:]
        )
        for index, value in zip(differentiable, parameter_computed):
            local_parameter_grads[index] = value
        if use_fp32_layer_norm_wgrad:
            norm_weight_index = _TRIANGLE_WEIGHT_NAMES.index("norm_weight")
            norm_bias_index = _TRIANGLE_WEIGHT_NAMES.index("norm_bias")
            norm_weight_grad, norm_bias_grad = (
                _layer_norm_parameter_gradients_fp32(
                    replay_input,
                    computed[-1],
                    ctx.eps,
                )
            )
            local_parameter_grads[norm_weight_index] = norm_weight_grad
            local_parameter_grads[norm_bias_index] = norm_bias_grad
        parameter_grads = _all_reduce_parameter_gradients(
            local_parameter_grads,
            params,
            ctx.execution,
        )
        return (
            computed[0].contiguous(),
            None,
            *parameter_grads,
            None,
            None,
        )


@lru_cache(maxsize=1)
def _training_local_rows_autograd_function():
    import torch

    class _TrainingLocalRowsAttention(torch.autograd.Function):
        forward = staticmethod(_TrainingLocalRowsAttentionMethods.forward)
        backward = staticmethod(_TrainingLocalRowsAttentionMethods.backward)

    return _TrainingLocalRowsAttention


def _bioir_attention_with_consistent_backward(q, k, v, mask, pair_bias):
    """BioIR forward plus a bounded-memory analytical first derivative."""

    return _bioir_attention_autograd_function().apply(q, k, v, mask, pair_bias)


def _bioir_attention_backward_tile_impl(
    query,
    key,
    value,
    bias,
    mask,
    lse,
    output,
    grad_output,
    scale: float,
):
    """Pure tile expression; Inductor fuses its pointwise softmax derivative."""

    import torch

    score = torch.matmul(query, key.transpose(-1, -2)) * scale
    score = score + bias.unsqueeze(0)
    score = score.masked_fill(~mask[:, None, None, :], -torch.inf)
    probability = torch.exp(score - lse)
    grad_probability = torch.matmul(grad_output, value.transpose(-1, -2))
    delta = (grad_output * output).sum(dim=-1, keepdim=True)
    grad_score = probability * (grad_probability - delta)
    return (
        torch.matmul(grad_score, key) * scale,
        torch.matmul(grad_score.transpose(-1, -2), query) * scale,
        torch.matmul(probability.transpose(-1, -2), grad_output),
        grad_score.sum(dim=0),
    )


def _bioir_attention_backward_bf16_tile_impl(
    query,
    key,
    value,
    bias,
    mask,
    lse,
    output,
    grad_output,
    scale: float,
):
    """Tensor-Core analytical derivative with explicit FP32 statistics.

    This experimental Fast family keeps the softmax state and shared-bias
    reduction in FP32, but rounds the operands of the four tensor contractions
    to the projection dtype.  It is OpenDDE-Kernel-owned and independent of cuEq;
    acceptance requires its errors to stay below the same-cell cuEq reference.
    """

    import torch

    score = torch.matmul(query, key.transpose(-1, -2)).float() * scale
    score = score + bias.unsqueeze(0)
    score = score.masked_fill(~mask[:, None, None, :], -torch.inf)
    probability = torch.exp(score - lse)
    grad_probability = torch.matmul(
        grad_output,
        value.transpose(-1, -2),
    ).float()
    delta = (grad_output.float() * output.float()).sum(
        dim=-1,
        keepdim=True,
    )
    grad_score = probability * (grad_probability - delta)
    native_grad_score = grad_score.to(dtype=query.dtype)
    native_probability = probability.to(dtype=value.dtype)
    return (
        torch.matmul(native_grad_score, key) * scale,
        torch.matmul(native_grad_score.transpose(-1, -2), query) * scale,
        torch.matmul(native_probability.transpose(-1, -2), grad_output),
        grad_score.sum(dim=0),
    )


def _bioir_attention_backward_tile(*args):
    import torch

    use_bf16_gemm = (
        os.environ.get("LIFERNEL_BIOIR_BACKWARD_BF16_GEMM", "0") == "1"
        and args[0].dtype == torch.bfloat16
    )
    implementation = (
        _bioir_attention_backward_bf16_tile_impl
        if use_bf16_gemm
        else _bioir_attention_backward_tile_impl
    )
    if os.environ.get("LIFERNEL_BIOIR_BACKWARD_COMPILE", "1") != "1":
        return implementation(*args)
    global _COMPILED_BIOIR_BACKWARD_TILE, _COMPILED_BIOIR_BF16_BACKWARD_TILE
    compiled = (
        _COMPILED_BIOIR_BF16_BACKWARD_TILE
        if use_bf16_gemm
        else _COMPILED_BIOIR_BACKWARD_TILE
    )
    if compiled is None:
        dynamic = os.environ.get(
            "LIFERNEL_BIOIR_BACKWARD_DYNAMIC", "1"
        ) == "1"
        compiled = torch.compile(
            implementation,
            fullgraph=True,
            dynamic=dynamic,
        )
        if use_bf16_gemm:
            _COMPILED_BIOIR_BF16_BACKWARD_TILE = compiled
        else:
            _COMPILED_BIOIR_BACKWARD_TILE = compiled
    return compiled(*args)


def _bioir_attention_backward_native_tile(
    query,
    key,
    value,
    bias,
    mask,
    lse,
    output,
    grad_output,
    scale: float,
):
    """Call the AOT dynamic derivative; never compile per sequence length."""

    from opendde_kernel.ops.bioir_backward import bioir_attention_backward_native

    return bioir_attention_backward_native(
        query,
        key,
        value,
        bias,
        mask,
        lse,
        output,
        grad_output,
        scale,
    )


def _bioir_attention_backward_dual_tile(
    query,
    key,
    value,
    bias,
    mask,
    lse,
    output,
    grad_output,
    scale: float,
):
    """Call the explicit research dual-mainloop derivative."""

    from opendde_kernel.ops.bioir_backward import (
        bioir_attention_backward_dual_mainloop,
    )

    return bioir_attention_backward_dual_mainloop(
        query,
        key,
        value,
        bias,
        mask,
        lse,
        output,
        grad_output,
        scale,
    )


def _bioir_attention_backward_cudnn_tile(
    query,
    key,
    value,
    bias,
    mask,
    lse,
    output,
    grad_output,
    scale: float,
):
    """Call the explicit public-cuDNN fused derivative research route."""

    from opendde_kernel.ops.cudnn_attention_backward import cudnn_attention_backward

    return cudnn_attention_backward(
        query,
        key,
        value,
        bias,
        mask,
        lse,
        output,
        grad_output,
        scale,
        trusted_prefix_mask=True,
    )


def _bioir_attention_backward_efficient_tile(
    query,
    key,
    value,
    bias,
    mask,
    lse,
    output,
    grad_output,
    seed,
    offset,
    mask_is_full: bool,
    finite_mask: bool,
    scale: float,
):
    """Use CUDA 13's fused SDPA derivative with BioIR forward state.

    The private ATen ABI expects ``[outer, heads, sequence, channels]`` and a
    query-major physical layout for ``output``.  BioIR's canonical contiguous
    ``[outer, sequence, heads, channels]`` output provides exactly that layout
    after a zero-copy permute; making it contiguous changes the ABI contract.
    """

    import torch

    if not query.is_cuda:
        raise RuntimeError("fused BioIR backward requires CUDA tensors")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("fused BioIR backward requires FP16/BF16 projections")

    # The private CUDA-13 ABI requires aligned sequence dimensions and bias
    # strides.  Real protein lengths are commonly odd (for example N=221),
    # and routing those calls to the differentiable SDPA compatibility path
    # materializes an O(N^3) score tensor.  Pad only this derivative tile to
    # the validated width, mask the synthetic keys, and trim every gradient
    # before returning.  Synthetic queries have zero upstream gradient, so
    # they contribute exactly zero to dK/dV/dBias.
    query_length = int(query.shape[-2])
    key_length = int(key.shape[-2])
    padded_query_length = ((query_length + 7) // 8) * 8
    padded_key_length = ((key_length + 7) // 8) * 8
    needs_padding = (
        padded_query_length != query_length
        or padded_key_length != key_length
        or int(bias.stride(-3)) % 4 != 0
    )
    if needs_padding:
        query = _pad_dim(query, padded_query_length, -2)
        output = _pad_dim(output, padded_query_length, -2)
        grad_output = _pad_dim(grad_output, padded_query_length, -2)
        lse = _pad_dim(lse, padded_query_length, -1)
        key = _pad_dim(key, padded_key_length, -2)
        value = _pad_dim(value, padded_key_length, -2)
        mask = _pad_dim(mask, padded_key_length, -1)
        bias = _pad_dim(bias, padded_query_length, -2)
        bias = _pad_dim(bias, padded_key_length, -1)
        # Padding introduces masked keys even when the original row was full.
        # A finite BF16 sentinel avoids the private derivative's NaN-prone
        # all/-inf kernel family while still underflowing padded probability
        # to exactly zero.
        mask_is_full = False
        finite_mask = True
    try:
        efficient_backward = (
            torch.ops.aten._scaled_dot_product_efficient_attention_backward.default
        )
    except (AttributeError, RuntimeError) as error:
        raise RuntimeError(
            "LIFERNEL_BIOIR_BACKWARD_ENGINE=efficient requires the fused "
            "PyTorch SDPA backward ABI validated on PyTorch 2.12/CUDA 13"
        ) from error
    if mask_is_full:
        attention_bias = bias.unsqueeze(0).expand(mask.shape[0], -1, -1, -1)
    else:
        # CUDA-13's private derivative picks an unstable kernel family for
        # large-query -inf masks.  BF16's lowest finite value still makes the
        # masked probability underflow exactly to zero.  The caller enables
        # this only through the measured large-query capability gate.
        mask_fill = (
            torch.finfo(query.dtype).min
            if finite_mask
            else -torch.inf
        )
        mask_bias = torch.zeros(
            mask.shape[0],
            1,
            1,
            mask.shape[-1],
            device=mask.device,
            dtype=query.dtype,
        ).masked_fill_(~mask[:, None, None, :], mask_fill)
        attention_bias = bias.unsqueeze(0) + mask_bias
        del mask_bias
    # CUDA 13's validated derivative accepts the shared triangle bias with a
    # stride-zero outer dimension.  Keeping that view avoids materializing an
    # O(rows * heads * queries * keys) tensor.  The explicit zero remains a
    # diagnostic fallback for future private-ABI changes.
    if os.environ.get("LIFERNEL_BIOIR_BACKWARD_BROADCAST_BIAS", "1") != "1":
        attention_bias = attention_bias.contiguous()
    # The efficient engine only runs at its validated sequence capability
    # boundary (64 by default); shorter rows use the analytical fallback.
    # N=64--1024 and P=1/2/4 stay finite without pre-scaling, avoiding one
    # full grad-output temporary plus three post-scale passes.  Keep the
    # power-of-two override for future CUDA/kernel families that need it.
    gradient_scale = float(
        os.environ.get("LIFERNEL_BIOIR_BACKWARD_GRAD_SCALE", "1")
    )
    if gradient_scale < 1 or not gradient_scale.is_integer() or (
        int(gradient_scale) & (int(gradient_scale) - 1)
    ):
        raise ValueError(
            "LIFERNEL_BIOIR_BACKWARD_GRAD_SCALE must be a positive "
            "power-of-two integer"
        )
    scaled_grad_output = (
        grad_output
        if gradient_scale == 1
        else grad_output / gradient_scale
    )
    query_grad, key_grad, value_grad, bias_grad = (
        efficient_backward(
            scaled_grad_output,
            query,
            key,
            value,
            attention_bias,
            output,
            lse,
            seed,
            offset,
            0.0,
            [True, True, True, True],
            False,
            scale=scale,
        )
    )
    if gradient_scale == 1:
        # Accumulate directly into FP32 instead of first materializing an
        # outer-row-sized FP32 copy of the fused derivative's BF16 dBias.
        # For Triangle Attention that temporary is O(rows * heads * Q * K)
        # and can be several GiB even though the required shared-bias gradient
        # is only [heads, Q, K].  ``sum(dtype=float32)`` preserves the same
        # conversion-before-reduction semantics while allowing ATen to fuse
        # the conversion into the reduction kernel.
        result = (
            query_grad,
            key_grad,
            value_grad,
            bias_grad.sum(dim=0, dtype=torch.float32),
        )
        if needs_padding:
            result = (
                result[0][..., :query_length, :],
                result[1][..., :key_length, :],
                result[2][..., :key_length, :],
                result[3][..., :query_length, :key_length],
            )
        return result
    # The caller ultimately returns projection gradients in the projection
    # dtype.  Because ``gradient_scale`` is constrained to a power of two,
    # restoring it in the fused derivative's native dtype is an exact exponent
    # adjustment whenever the final target value is representable.  Expanding
    # dQ/dK/dV to FP32 first only doubles their memory traffic and creates
    # O(rows * Q * heads * D) temporaries that are immediately cast back.
    # Keep a diagnostic fallback while the private CUDA ABI remains versioned.
    native_rescale = os.environ.get(
        "LIFERNEL_BIOIR_BACKWARD_NATIVE_GRAD_RESCALE", "1"
    ) == "1"
    if native_rescale:
        query_grad.mul_(gradient_scale)
        key_grad.mul_(gradient_scale)
        value_grad.mul_(gradient_scale)
    else:
        query_grad = query_grad.float().mul_(gradient_scale)
        key_grad = key_grad.float().mul_(gradient_scale)
        value_grad = value_grad.float().mul_(gradient_scale)
    result = (
        query_grad,
        key_grad,
        value_grad,
        bias_grad.sum(dim=0, dtype=torch.float32).mul_(gradient_scale),
    )
    if needs_padding:
        result = (
            result[0][..., :query_length, :],
            result[1][..., :key_length, :],
            result[2][..., :key_length, :],
            result[3][..., :query_length, :key_length],
        )
    return result


def _bioir_attention_backward_cueq(
    query,
    key,
    value,
    bias,
    mask,
    lse,
    output,
    grad_output,
    scale: float,
):
    """Differentiate BioIR forward state with cuEq's public shared-bias op.

    BioIR stores ``[B,I,Q,H,D]`` while cuEq's public operator consumes
    ``[B,I,H,Q,D]``.  The layout normalization is explicit here; importantly,
    cuEq keeps triangle bias shared across ``I`` and reduces its gradient in
    the kernel instead of materializing an ``[I,H,Q,K]`` temporary.
    """

    import torch

    try:
        import cuequivariance_ops_torch  # noqa: F401 - registers custom ops
    except ImportError as error:
        raise RuntimeError(
            "LIFERNEL_BIOIR_BACKWARD_ENGINE=cueq requires the optional "
            "cuequivariance_ops_torch package"
        ) from error

    query_length = int(query.shape[-3])
    key_length = int(key.shape[-3])
    padded_key_length = ((key_length + 7) // 8) * 8

    cueq_q = query.permute(0, 1, 3, 2, 4).contiguous()
    cueq_k = key.permute(0, 1, 3, 2, 4).contiguous()
    cueq_v = value.permute(0, 1, 3, 2, 4).contiguous()
    cueq_output = output.permute(0, 1, 3, 2, 4).contiguous()
    cueq_grad_output = grad_output.permute(0, 1, 3, 2, 4).contiguous()
    cueq_bias = bias.unsqueeze(1).float().contiguous()
    cueq_mask = mask[:, :, None, None, :].to(dtype=torch.bool).contiguous()
    cueq_lse = lse[..., 0].permute(0, 1, 3, 2).contiguous()
    if padded_key_length != key_length:
        # cuEq accepts arbitrary query lengths; only the K/bias row stride
        # must be aligned.  Padding Q/output/LSE as well copies several
        # outer-row-sized tensors and creates synthetic query work.  Keep Q
        # compact and pad only K/V/mask plus the bias's last dimension.
        cueq_k = _pad_dim(cueq_k, padded_key_length, -2)
        cueq_v = _pad_dim(cueq_v, padded_key_length, -2)
        cueq_mask = _pad_dim(cueq_mask, padded_key_length, -1)
        cueq_bias = _pad_dim(cueq_bias, padded_key_length, -1)
    q_grad, k_grad, v_grad, bias_grad = (
        torch.ops.cuequivariance.triangle_attention_bwd(
            cueq_grad_output,
            cueq_output,
            cueq_q,
            cueq_k,
            cueq_v,
            cueq_bias,
            cueq_mask,
            None,
            cueq_lse,
            scale,
        )
    )
    k_grad = k_grad[..., :key_length, :]
    v_grad = v_grad[..., :key_length, :]
    bias_grad = bias_grad[..., :query_length, :key_length]
    return (
        q_grad.permute(0, 1, 3, 2, 4),
        k_grad.permute(0, 1, 3, 2, 4),
        v_grad.permute(0, 1, 3, 2, 4),
        bias_grad[:, 0],
    )


class _BioIRAttentionAutogradMethods:
    @staticmethod
    def forward(ctx, q, k, v, mask, pair_bias):
        from opendde_kernel.backends.bioir import (
            _bioir_rectangular_triangle_attention_block_canonical,
            _bioir_triangle_attention_block_canonical,
        )

        forward = (
            _bioir_triangle_attention_block_canonical
            if q.shape[-3] == k.shape[-3]
            else _bioir_rectangular_triangle_attention_block_canonical
        )
        block = forward(
            q,
            k,
            v,
            mask,
            pair_bias,
        )
        ctx.save_for_backward(q, k, v, mask, pair_bias, block.output, block.lse)
        return block.output

    @staticmethod
    def backward(ctx, grad_output):
        global _DEBUG_BIOIR_BACKWARD_CALLS

        import math

        import torch

        if torch.is_grad_enabled():
            raise RuntimeError("BioIR Attention bridge supports first-order gradients only")
        q, k, v, mask, pair_bias, output, lse = ctx.saved_tensors
        debug_call_limit = int(
            os.environ.get("LIFERNEL_DEBUG_BIOIR_BACKWARD_CALL_LIMIT", "1")
        )
        debug_this_call = (
            os.environ.get("LIFERNEL_FAIL_ON_NONFINITE_GRAD", "0") == "1"
            and _DEBUG_BIOIR_BACKWARD_CALLS < debug_call_limit
        )
        _DEBUG_BIOIR_BACKWARD_CALLS += 1
        if q.ndim != 5 or pair_bias.ndim != 4:
            raise RuntimeError("unexpected BioIR Attention backward layout")
        batch, rows, queries, heads, head_dim = q.shape
        keys = int(k.shape[-3])
        requested_engine = os.environ.get(
            "LIFERNEL_BIOIR_BACKWARD_ENGINE", "auto"
        )
        working_mask = mask.to(dtype=torch.bool)
        # CUDA 13's private efficient derivative is not numerically robust for
        # the short padded rows exercised by small real complexes: a valid
        # N=16 BF16 call can return NaN dV although the analytical FP32 path is
        # finite.  Keep the fused route for the medium/large rows where it was
        # validated and where launch amortization matters; use the consistent
        # analytical derivative below this capability boundary.  This is a
        # backend guard, not a shape-specialized fast path.
        engine = _resolve_bioir_backward_engine(
            requested_engine,
            keys,
            bias_head_stride=int(pair_bias.stride(-3)),
        )
        analytical_bf16_gemm = (
            engine == "inductor"
            and q.dtype == torch.bfloat16
            and os.environ.get(
                "LIFERNEL_BIOIR_BACKWARD_BF16_GEMM", "0"
            )
            == "1"
        )
        needs_q, needs_k, needs_v, _needs_mask, needs_bias = ctx.needs_input_grad
        if engine == "cueq":
            with torch.autocast("cuda", enabled=False):
                q_grad, k_grad, v_grad, bias_grad = (
                    _bioir_attention_backward_cueq(
                        q,
                        k,
                        v,
                        pair_bias,
                        working_mask,
                        lse,
                        output,
                        grad_output,
                        1.0 / math.sqrt(head_dim),
                    )
                )
            return (
                q_grad.to(dtype=q.dtype) if needs_q else None,
                k_grad.to(dtype=k.dtype) if needs_k else None,
                v_grad.to(dtype=v.dtype) if needs_v else None,
                None,
                bias_grad.to(dtype=pair_bias.dtype) if needs_bias else None,
            )
        if engine == "cudnn":
            if batch != 1:
                raise ValueError(
                    "the first cuDNN fused backward route requires batch size one"
                )
            with torch.autocast("cuda", enabled=False):
                q_grad, k_grad, v_grad, bias_grad = (
                    _bioir_attention_backward_cudnn_tile(
                        q[0].permute(0, 2, 1, 3),
                        k[0].permute(0, 2, 1, 3),
                        v[0].permute(0, 2, 1, 3),
                        pair_bias[0],
                        working_mask[0],
                        lse[0, ..., 0].float().permute(0, 2, 1),
                        output[0].permute(0, 2, 1, 3),
                        grad_output[0].permute(0, 2, 1, 3),
                        1.0 / math.sqrt(head_dim),
                    )
                )
            return (
                q_grad.permute(0, 2, 1, 3).unsqueeze(0).to(dtype=q.dtype)
                if needs_q
                else None,
                k_grad.permute(0, 2, 1, 3).unsqueeze(0).to(dtype=k.dtype)
                if needs_k
                else None,
                v_grad.permute(0, 2, 1, 3).unsqueeze(0).to(dtype=v.dtype)
                if needs_v
                else None,
                None,
                bias_grad.unsqueeze(0).to(dtype=pair_bias.dtype)
                if needs_bias
                else None,
            )
        # Analytical/native routes use these host-side booleans to select
        # finite-mask tiling.  cuEq and cuDNN return above and must not pay a
        # device synchronization at every Pairformer block merely to compute
        # a property their fused contracts do not consume.
        valid_mask_rows = working_mask.any(dim=-1)
        mask_is_full = bool(valid_mask_rows.any()) and bool(
            working_mask[valid_mask_rows].all()
        )
        finite_mask = _resolve_bioir_backward_finite_mask(
            engine,
            mask_is_full=mask_is_full,
            queries=queries,
        )
        query_tile, outer_tile = _resolve_bioir_backward_tiles(
            engine,
            rows=rows,
            queries=queries,
            heads=heads,
            keys=keys,
            full_query_is_safe=mask_is_full or finite_mask,
        )

        # A complete, unpadded attention tile already has the exact gradient
        # tensors autograd needs.  Returning their layout views directly avoids
        # allocating FP32 whole-problem accumulation buffers and then copying
        # the single result into them.  Tiled and padded cases retain the
        # accumulation path below.  This is selected from the resolved tile
        # budget, not from a sequence-length special case.
        if (
            engine in {"efficient", "native", "dual"}
            and batch == 1
            and query_tile == queries
            and outer_tile >= rows
            and bool(valid_mask_rows.all())
        ):
            local_q = q[0].permute(0, 2, 1, 3)
            local_k = k[0].permute(0, 2, 1, 3)
            local_v = v[0].permute(0, 2, 1, 3)
            local_output = output[0].permute(0, 2, 1, 3)
            local_grad_output = grad_output[0].permute(0, 2, 1, 3)
            local_lse = lse[0, ..., 0].float().permute(0, 2, 1).contiguous()
            with torch.autocast("cuda", enabled=False):
                if engine in {"native", "dual"}:
                    backward = (
                        _bioir_attention_backward_native_tile
                        if engine == "native"
                        else _bioir_attention_backward_dual_tile
                    )
                    q_grad, k_grad, v_grad, bias_grad = (
                        backward(
                            local_q,
                            local_k,
                            local_v,
                            pair_bias[0].float(),
                            working_mask[0],
                            local_lse,
                            local_output,
                            local_grad_output,
                            1.0 / math.sqrt(head_dim),
                        )
                    )
                else:
                    seed = torch.zeros((), device=q.device, dtype=torch.int64)
                    offset = torch.zeros((), device=q.device, dtype=torch.int64)
                    q_grad, k_grad, v_grad, bias_grad = (
                        _bioir_attention_backward_efficient_tile(
                            local_q,
                            local_k,
                            local_v,
                            pair_bias[0],
                            working_mask[0],
                            local_lse,
                            local_output,
                            local_grad_output,
                            seed,
                            offset,
                            mask_is_full,
                            finite_mask,
                            1.0 / math.sqrt(head_dim),
                        )
                    )
            return (
                q_grad.permute(0, 2, 1, 3).unsqueeze(0).to(dtype=q.dtype)
                if needs_q
                else None,
                k_grad.permute(0, 2, 1, 3).unsqueeze(0).to(dtype=k.dtype)
                if needs_k
                else None,
                v_grad.permute(0, 2, 1, 3).unsqueeze(0).to(dtype=v.dtype)
                if needs_v
                else None,
                None,
                bias_grad.unsqueeze(0).to(dtype=pair_bias.dtype)
                if needs_bias
                else None,
            )

        native_grad_buffers = (
            engine in {"efficient", "native", "dual"}
            and os.environ.get(
                "LIFERNEL_BIOIR_BACKWARD_NATIVE_GRAD_BUFFERS", "1"
            ) == "1"
        )
        # dQ tiles are disjoint, so they never need cross-tile accumulation.
        # dK/dV need FP32 accumulation only when several query tiles contribute
        # to the same outer row.  Store final-dtype gradients directly in all
        # other cases instead of writing a whole FP32 tensor and immediately
        # casting it back at the autograd boundary.
        q_grad_dtype = q.dtype if native_grad_buffers else torch.float32
        kv_grad_dtype = (
            k.dtype
            if native_grad_buffers and query_tile == queries
            else torch.float32
        )
        q_grad = torch.zeros(q.shape, device=q.device, dtype=q_grad_dtype)
        k_grad = torch.zeros(k.shape, device=k.device, dtype=kv_grad_dtype)
        v_grad = torch.zeros(v.shape, device=v.device, dtype=kv_grad_dtype)
        bias_grad = torch.zeros(
            pair_bias.shape,
            device=pair_bias.device,
            dtype=torch.float32,
        )
        scale = 1.0 / math.sqrt(head_dim)
        seed = (
            torch.zeros((), device=q.device, dtype=torch.int64)
            if engine == "efficient"
            else None
        )
        offset = (
            torch.zeros((), device=q.device, dtype=torch.int64)
            if engine == "efficient"
            else None
        )
        with torch.autocast("cuda", enabled=False):
            for batch_index in range(batch):
                bias = pair_bias[batch_index]
                for outer_start in range(0, rows, outer_tile):
                    outer_stop = min(outer_start + outer_tile, rows)
                    local_k_unfiltered = k[
                        batch_index, outer_start:outer_stop
                    ].permute(
                        0, 2, 1, 3
                    )
                    local_v_unfiltered = v[
                        batch_index, outer_start:outer_stop
                    ].permute(
                        0, 2, 1, 3
                    )
                    local_mask = working_mask[
                        batch_index, outer_start:outer_stop
                    ]
                    # Equal-width CP padding can leave a final outer row with
                    # no valid K/V element.  BioIR correctly makes that row
                    # unobservable in forward, but the CUDA SDPA derivative
                    # is undefined for an all -inf score row and returns NaN.
                    # Do not feed such structural padding to either backward
                    # engine; its input, K/V and bias derivatives are exactly
                    # zero under the surrounding masked Pairformer contract.
                    valid_outer = local_mask.any(dim=-1)
                    if not bool(valid_outer.any()):
                        continue
                    filters_padding = not bool(valid_outer.all())
                    local_k = (
                        local_k_unfiltered[valid_outer]
                        if filters_padding
                        else local_k_unfiltered
                    )
                    local_v = (
                        local_v_unfiltered[valid_outer]
                        if filters_padding
                        else local_v_unfiltered
                    )
                    local_mask = (
                        local_mask[valid_outer]
                        if filters_padding
                        else local_mask
                    )
                    local_k_grad = torch.zeros_like(local_k, dtype=kv_grad_dtype)
                    local_v_grad = torch.zeros_like(local_v, dtype=kv_grad_dtype)
                    for query_start in range(0, queries, query_tile):
                        query_stop = min(query_start + query_tile, queries)
                        local_q_unfiltered = q[
                            batch_index,
                            outer_start:outer_stop,
                            query_start:query_stop,
                        ].permute(0, 2, 1, 3)
                        local_output_unfiltered = output[
                            batch_index,
                            outer_start:outer_stop,
                            query_start:query_stop,
                        ].permute(0, 2, 1, 3)
                        local_grad_output_unfiltered = grad_output[
                            batch_index,
                            outer_start:outer_stop,
                            query_start:query_stop,
                        ].permute(0, 2, 1, 3)
                        local_lse_unfiltered = lse[
                            batch_index,
                            outer_start:outer_stop,
                            query_start:query_stop,
                            :,
                            0,
                        ].float().permute(0, 2, 1).contiguous()
                        if filters_padding:
                            local_q = local_q_unfiltered[valid_outer]
                            local_output = local_output_unfiltered[valid_outer]
                            local_grad_output = local_grad_output_unfiltered[
                                valid_outer
                            ]
                            local_lse = local_lse_unfiltered[valid_outer]
                        else:
                            local_q = local_q_unfiltered
                            local_output = local_output_unfiltered
                            local_grad_output = local_grad_output_unfiltered
                            local_lse = local_lse_unfiltered
                        backward_tile = {
                            "efficient": _bioir_attention_backward_efficient_tile,
                            "native": _bioir_attention_backward_native_tile,
                            "dual": _bioir_attention_backward_dual_tile,
                        }.get(engine, _bioir_attention_backward_tile)
                        native_precision = (
                            engine in {"efficient", "native", "dual"}
                            or analytical_bf16_gemm
                        )
                        (
                            local_q_grad,
                            query_local_k_grad,
                            query_local_v_grad,
                            query_bias_grad,
                        ) = backward_tile(
                            local_q
                            if native_precision
                            else local_q.float(),
                            local_k
                            if native_precision
                            else local_k.float(),
                            local_v
                            if native_precision
                            else local_v.float(),
                            bias[:, query_start:query_stop, :]
                            if engine == "efficient"
                            else bias[:, query_start:query_stop, :].float(),
                            local_mask,
                            local_lse
                            if engine == "efficient"
                            else local_lse.unsqueeze(-1),
                            local_output
                            if native_precision
                            else local_output.float(),
                            local_grad_output
                            if native_precision
                            else local_grad_output.float(),
                            *(
                                (seed, offset, mask_is_full, finite_mask)
                                if engine == "efficient"
                                else ()
                            ),
                            scale,
                        )
                        if os.environ.get(
                            "LIFERNEL_CHECK_EVERY_BIOIR_TILE", "0"
                        ) == "1":
                            tile_gradients = {
                                "q": local_q_grad,
                                "k": query_local_k_grad,
                                "v": query_local_v_grad,
                                "bias": query_bias_grad,
                            }
                            invalid = [
                                name
                                for name, gradient in tile_gradients.items()
                                if not bool(torch.isfinite(gradient).all())
                            ]
                            if invalid:
                                raise FloatingPointError(
                                    "non-finite BioIR tile gradients: "
                                    f"batch={batch_index}, "
                                    f"outer={outer_start}:{outer_stop}, "
                                    f"query={query_start}:{query_stop}, "
                                    f"invalid={invalid}"
                                )
                        if filters_padding:
                            local_q_grad_unfiltered = torch.zeros_like(
                                local_q_unfiltered,
                                dtype=q_grad_dtype,
                            )
                            local_q_grad_unfiltered[valid_outer] = local_q_grad
                        else:
                            local_q_grad_unfiltered = local_q_grad
                        q_grad[
                            batch_index,
                            outer_start:outer_stop,
                            query_start:query_stop,
                        ].copy_(local_q_grad_unfiltered.permute(0, 2, 1, 3))
                        if query_tile == queries:
                            local_k_grad.copy_(query_local_k_grad)
                            local_v_grad.copy_(query_local_v_grad)
                        else:
                            local_k_grad.add_(query_local_k_grad)
                            local_v_grad.add_(query_local_v_grad)
                        bias_grad[
                            batch_index, :, query_start:query_stop, :
                        ].add_(query_bias_grad)
                    if filters_padding:
                        local_k_grad_unfiltered = torch.zeros_like(
                            local_k_unfiltered,
                            dtype=kv_grad_dtype,
                        )
                        local_v_grad_unfiltered = torch.zeros_like(
                            local_v_unfiltered,
                            dtype=kv_grad_dtype,
                        )
                        local_k_grad_unfiltered[valid_outer] = local_k_grad
                        local_v_grad_unfiltered[valid_outer] = local_v_grad
                    else:
                        local_k_grad_unfiltered = local_k_grad
                        local_v_grad_unfiltered = local_v_grad
                    k_grad[
                        batch_index, outer_start:outer_stop
                    ].copy_(local_k_grad_unfiltered.permute(0, 2, 1, 3))
                    v_grad[
                        batch_index, outer_start:outer_stop
                    ].copy_(local_v_grad_unfiltered.permute(0, 2, 1, 3))
        if debug_this_call:
            final_gradients = {
                "q": q_grad,
                "k": k_grad,
                "v": v_grad,
                "bias": bias_grad,
            }
            invalid = [
                name
                for name, gradient in final_gradients.items()
                if not bool(torch.isfinite(gradient).all())
            ]
            if invalid:
                raise FloatingPointError(
                    f"non-finite BioIR attention gradients: invalid={invalid}"
                )
            cast_overflow = {
                name: float(gradient.abs().max())
                for name, gradient, target in (
                    ("q", q_grad, q),
                    ("k", k_grad, k),
                    ("v", v_grad, v),
                    ("bias", bias_grad, pair_bias),
                )
                if target.dtype in (torch.float16, torch.bfloat16)
                and float(gradient.abs().max()) > torch.finfo(target.dtype).max
            }
            if cast_overflow:
                raise FloatingPointError(
                    "BioIR attention gradients overflow target dtype on cast: "
                    f"max_abs={cast_overflow}"
                )
        return (
            q_grad.to(dtype=q.dtype) if needs_q else None,
            k_grad.to(dtype=k.dtype) if needs_k else None,
            v_grad.to(dtype=v.dtype) if needs_v else None,
            None,
            bias_grad.to(dtype=pair_bias.dtype) if needs_bias else None,
        )


@lru_cache(maxsize=1)
def _bioir_attention_autograd_function():
    import torch

    class _BioIRAttentionAutograd(torch.autograd.Function):
        forward = staticmethod(_BioIRAttentionAutogradMethods.forward)
        backward = staticmethod(_BioIRAttentionAutogradMethods.backward)

    return _BioIRAttentionAutograd


def _all_reduce_parameter_gradients(parameter_grads, params, execution):
    import torch
    import torch.distributed as dist

    differentiable = [
        index for index, value in enumerate(params) if value.requires_grad
    ]
    if not differentiable:
        return [None] * len(params)
    if not all(params[index].dtype == params[differentiable[0]].dtype
               for index in differentiable):
        raise ValueError("fast local training requires one parameter gradient dtype")
    fp32_reduce = os.environ.get(
        "LIFERNEL_RESEARCH_FP32_ATTENTION_PARAMETER_REDUCE", "0"
    )
    if fp32_reduce not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_RESEARCH_FP32_ATTENTION_PARAMETER_REDUCE must be 0 or 1"
        )
    fp32_reduce = (
        fp32_reduce == "1"
        or os.environ.get(
            "LIFERNEL_RESEARCH_FP32_ATTENTION_LAYER_NORM_WGRAD", "0"
        )
        == "1"
    ) and execution.shard_spec.world_size >= 4
    flat = torch.cat(
        [
            (
                parameter_grads[index].float()
                if fp32_reduce
                else parameter_grads[index]
            ).reshape(-1)
            for index in differentiable
        ]
    ).contiguous()
    dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=execution.process_group)
    reduced = [None] * len(params)
    offset = 0
    for index in differentiable:
        count = params[index].numel()
        reduced[index] = (
            flat.narrow(0, offset, count)
            .view(params[index].shape)
            .to(dtype=params[index].dtype)
        )
        offset += count
    return reduced


def _pair_columns_to_rows_raw(tensor, execution: ExecutionContext):
    """Exchange ragged ``[N, N_local, ...]`` columns into local full rows."""

    import torch
    import torch.distributed as dist

    from opendde_kernel.distributed.streamed_ring_update import owned_exchange_budget
    budget=owned_exchange_budget(tensor,execution) if not torch.is_grad_enabled() else 0
    if budget:
        from opendde_kernel.distributed.bounded_pair_transpose import exchange
        return exchange(tensor.transpose(0,1),execution,budget=budget)

    shard = execution.shard_spec
    tile = shard.padded_local_size
    if tensor.shape[0] != shard.global_size or tensor.shape[1] != shard.local_size:
        raise ValueError("column shard must have shape [N, N_local, ...]")
    local_columns = _pad_dim(tensor, tile, 1)
    send_parts = []
    for destination in range(shard.world_size):
        peer = shard.for_peer(destination)
        send_parts.append(
            _pad_dim(local_columns[peer.start : peer.stop], tile, 0)
        )
    send = torch.stack(send_parts, dim=0).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=execution.process_group)
    row_parts = []
    for origin in range(shard.world_size):
        peer = shard.for_peer(origin)
        row_parts.append(received[origin, : shard.local_size, : peer.local_size])
    return torch.cat(row_parts, dim=1).contiguous()


def _pair_rows_to_columns_raw(tensor, execution: ExecutionContext):
    """Exchange ragged ``[N_local, N, ...]`` rows into local full columns."""

    import torch
    import torch.distributed as dist

    from opendde_kernel.distributed.streamed_ring_update import owned_exchange_budget
    budget=owned_exchange_budget(tensor,execution) if not torch.is_grad_enabled() else 0
    if budget:
        from opendde_kernel.distributed.bounded_pair_transpose import exchange
        return exchange(tensor,execution,budget=budget).transpose(0,1).contiguous()

    shard = execution.shard_spec
    tile = shard.padded_local_size
    if tensor.shape[0] != shard.local_size or tensor.shape[1] != shard.global_size:
        raise ValueError("row shard must have shape [N_local, N, ...]")
    local_rows = _pad_dim(tensor, tile, 0)
    send_parts = []
    for destination in range(shard.world_size):
        peer = shard.for_peer(destination)
        send_parts.append(
            _pad_dim(local_rows[:, peer.start : peer.stop], tile, 1)
        )
    send = torch.stack(send_parts, dim=0).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=execution.process_group)
    column_parts = []
    for origin in range(shard.world_size):
        peer = shard.for_peer(origin)
        column_parts.append(received[origin, : peer.local_size, : shard.local_size])
    return torch.cat(column_parts, dim=0).contiguous()


def _training_outer_sharded_attention_core(
    query,
    key,
    value,
    mask_bias,
    triangle_bias,
    execution: ExecutionContext,
):
    """Run independent attention outer rows on their owning CP rank.

    Projections and their public launch geometry stay outside this function.
    Only score/softmax/PV, the O(N^3) part and dominant saved activation, is
    split across ranks.  The custom backward recomputes the same local rows and
    explicitly restores full dQ/dK/dV for the surrounding canonical graph.
    """

    if mask_bias is None:
        raise ValueError("training outer-sharded core requires an explicit mask bias")
    return _training_outer_sharded_autograd_function().apply(
        query,
        key,
        value,
        mask_bias,
        triangle_bias,
        execution,
    )


def _training_true_ring_enabled() -> bool:
    """Enable the experimental projected Ring forward/backward path."""

    return os.environ.get("LIFERNEL_TRAINING_TRUE_RING", "0") == "1"


def _training_ring_pipeline_enabled(world_size: int) -> bool:
    """Overlap Ring payloads only when enough middle stages can amortize it."""

    configured = os.environ.get("LIFERNEL_TRAINING_RING_PIPELINE", "auto")
    if configured not in {"auto", "0", "1"}:
        raise ValueError("LIFERNEL_TRAINING_RING_PIPELINE must be auto, 0, or 1")
    if configured != "auto":
        return configured == "1"
    # P=2 has only one transfer and P=3 only one fully overlappable middle
    # stage. Keeping the receive buffers live across compute increased peak
    # memory without enough hidden communication in both measured cases.
    return world_size >= 4


def _resolve_training_ring_backward_engine(
    local_keys: int,
    *,
    bias_head_stride: int,
) -> str:
    """Resolve the derivative for one distributed Ring stage.

    P1/full-row and Ring stages have different contraction geometry.  Keep
    the accepted fused Ring derivative as the default; native Ring support is
    explicit until it also wins the same-P starting gate.
    """

    # CUDA 13's private efficient derivative passed isolated tiles but can
    # return asynchronously corrupted gradients in a full P4 replay.  The
    # failure first surfaces one block later at the final valid token and is
    # hidden by anomaly-mode synchronization.  Use OpenDDE-Kernel's packaged native
    # derivative as the production default; ``efficient`` remains an explicit
    # diagnostic comparison only.
    requested = os.environ.get(
        "LIFERNEL_TRAINING_RING_BACKWARD_ENGINE", "native"
    )
    engine = _resolve_bioir_backward_engine(
        requested,
        local_keys,
        bias_head_stride=bias_head_stride,
    )
    if engine == "cueq":
        raise ValueError(
            "true Ring training requires a OpenDDE-Kernel-owned or PyTorch "
            "derivative; cuEq is a benchmark-only local engine"
        )
    return engine


def _start_rotate_ring_payload(tensors, group, *, tag_base: int):
    """Start moving one owned payload to the previous rank."""

    import torch.distributed as dist

    world_size = dist.get_world_size(group=group)
    if world_size == 1:
        return list(tensors), []
    rank = dist.get_rank(group=group)
    send_peer = _global_peer(dist, group, (rank - 1) % world_size)
    recv_peer = _global_peer(dist, group, (rank + 1) % world_size)
    received = [tensor.new_empty(tensor.shape) for tensor in tensors]
    operations = []
    for offset, (sending, destination) in enumerate(zip(tensors, received)):
        tag = tag_base + offset
        operations.extend(
            (
                dist.P2POp(dist.isend, sending, send_peer, group, tag),
                dist.P2POp(dist.irecv, destination, recv_peer, group, tag),
            )
        )
    return received, dist.batch_isend_irecv(operations)


def _finish_ring_payload(received, works):
    """Wait for one previously launched Ring payload."""

    for work in works:
        work.wait()
    return received


def _rotate_ring_payload(tensors, group, *, tag_base: int):
    """Synchronously rotate a payload; diagnostics use the pipelined primitive."""

    received, works = _start_rotate_ring_payload(
        tensors,
        group,
        tag_base=tag_base,
    )
    return _finish_ring_payload(received, works)


class _TrainingBioIRRingCoreMethods:
    """Projected starting-attention Ring with rank-local gradient ownership."""

    @staticmethod
    def forward(ctx, query, key, value, mask, pair_bias, execution):
        result = bioir_ring_triangle_attention(
            query,
            key,
            value,
            mask,
            pair_bias,
            execution,
            mask_is_left_aligned=True,
            inputs_are_bioir_canonical=True,
        )
        ctx.execution = execution
        ctx.save_for_backward(
            query,
            key,
            value,
            mask,
            pair_bias,
            result.output,
            result.lse,
        )
        return result.output

    @staticmethod
    def backward(ctx, grad_output):
        import math

        import torch
        import torch.distributed as dist

        if torch.is_grad_enabled():
            raise RuntimeError("training Ring core supports first-order gradients only")
        query, key, value, mask, pair_bias, output, lse = ctx.saved_tensors
        execution = ctx.execution
        shard = execution.shard_spec
        group = execution.process_group
        if shard is None:
            raise ValueError("training Ring core requires a pair shard")
        if query.shape[0] != 1:
            raise ValueError("training Ring core currently requires batch size one")
        world_size = dist.get_world_size(group=group)
        if world_size != shard.world_size:
            raise ValueError("training Ring core shard and process group differ")
        pipeline = _training_ring_pipeline_enabled(world_size)

        ring_engine = _resolve_training_ring_backward_engine(
            shard.padded_local_size,
            bias_head_stride=int(pair_bias.stride(-3)),
        )

        tile = shard.padded_local_size
        # CUDA-13's private efficient ABI requires aligned Q/K strides.  The
        # OpenDDE-Kernel native ABI accepts dynamic rectangles, but an unaligned
        # local Ring width can send its five cuBLAS contractions to a much
        # slower algorithm family (for example a 193-wide P2 shard).  Use the
        # same shape-independent Tensor-Core alignment for both high-throughput
        # engines; the analytical fallback remains compact.
        align_backward_tiles = ring_engine in {
            "efficient",
            "native",
            "dual",
            "cudnn",
        }
        backward_query_tile = (
            ((tile + 7) // 8) * 8 if align_backward_tiles else tile
        )
        backward_key_tile = (
            ((tile + 7) // 8) * 8 if align_backward_tiles else tile
        )
        query_padded = _pad_dim(query, backward_query_tile, -3)
        output_padded = _pad_dim(output, backward_query_tile, -3)
        grad_output_padded = _pad_dim(
            grad_output.contiguous(), backward_query_tile, -3
        )
        lse_padded = _pad_dim(lse, backward_query_tile, -3)
        current_key = _pad_dim(key, backward_key_tile, -3)
        current_value = _pad_dim(value, backward_key_tile, -3)
        current_mask = _pad_dim(mask, backward_key_tile, -1)
        current_bias = _pad_dim(pair_bias, backward_key_tile, -1)

        query_grad = torch.zeros_like(query_padded)
        seed = (
            torch.zeros((), device=query.device, dtype=torch.int64)
            if ring_engine == "efficient"
            else None
        )
        offset = (
            torch.zeros((), device=query.device, dtype=torch.int64)
            if ring_engine == "efficient"
            else None
        )
        scale = 1.0 / math.sqrt(query.shape[-1])
        query_slice = slice(shard.start, shard.stop)

        local_query = query_padded[0].permute(0, 2, 1, 3)
        local_output = output_padded[0].permute(0, 2, 1, 3)
        local_grad_output = grad_output_padded[0].permute(0, 2, 1, 3)
        local_lse = lse_padded[0, ..., 0].float().permute(0, 2, 1).contiguous()

        incoming_gradients = None
        for step in range(world_size):
            next_inputs = None
            input_works = None
            if pipeline and step + 1 < world_size:
                next_inputs, input_works = _start_rotate_ring_payload(
                    (current_key, current_value, current_mask, current_bias),
                    group,
                    tag_base=40,
                )
            local_bias = _pad_dim(
                current_bias[..., query_slice, :], backward_query_tile, -2
            )[0]
            local_mask = current_mask[0].to(dtype=torch.bool)
            mask_is_full = bool(local_mask.all())
            finite_mask = _resolve_bioir_backward_finite_mask(
                ring_engine,
                mask_is_full=mask_is_full,
                queries=backward_query_tile,
            )
            with torch.autocast("cuda", enabled=False):
                if ring_engine == "efficient":
                    q_grad, k_grad, v_grad, bias_grad = (
                        _bioir_attention_backward_efficient_tile(
                            local_query,
                            current_key[0].permute(0, 2, 1, 3),
                            current_value[0].permute(0, 2, 1, 3),
                            local_bias,
                            local_mask,
                            local_lse,
                            local_output,
                            local_grad_output,
                            seed,
                            offset,
                            mask_is_full,
                            finite_mask,
                            scale,
                        )
                    )
                elif ring_engine in {"native", "dual"}:
                    backward = (
                        _bioir_attention_backward_native_tile
                        if ring_engine == "native"
                        else _bioir_attention_backward_dual_tile
                    )
                    q_grad, k_grad, v_grad, bias_grad = (
                        backward(
                            local_query,
                            current_key[0].permute(0, 2, 1, 3),
                            current_value[0].permute(0, 2, 1, 3),
                            local_bias.float(),
                            local_mask,
                            local_lse,
                            local_output,
                            local_grad_output,
                            scale,
                        )
                    )
                elif ring_engine == "cudnn":
                    q_grad, k_grad, v_grad, bias_grad = (
                        _bioir_attention_backward_cudnn_tile(
                            local_query,
                            current_key[0].permute(0, 2, 1, 3),
                            current_value[0].permute(0, 2, 1, 3),
                            local_bias,
                            local_mask,
                            local_lse,
                            local_output,
                            local_grad_output,
                            scale,
                        )
                    )
                else:
                    q_grad, k_grad, v_grad, bias_grad = (
                        _bioir_attention_backward_tile(
                            local_query.float(),
                            current_key[0].permute(0, 2, 1, 3).float(),
                            current_value[0].permute(0, 2, 1, 3).float(),
                            local_bias.float(),
                            local_mask,
                            local_lse.unsqueeze(-1),
                            local_output.float(),
                            local_grad_output.float(),
                            scale,
                        )
                    )
            query_grad[0].add_(q_grad.permute(0, 2, 1, 3))
            if incoming_gradients is None:
                current_key_grad = (
                    k_grad.permute(0, 2, 1, 3).unsqueeze(0).contiguous()
                )
                current_value_grad = (
                    v_grad.permute(0, 2, 1, 3).unsqueeze(0).contiguous()
                )
                current_bias_grad = torch.zeros_like(
                    current_bias,
                    dtype=torch.float32,
                )
            else:
                received_gradients, gradient_works = incoming_gradients
                (
                    current_key_grad,
                    current_value_grad,
                    current_bias_grad,
                ) = _finish_ring_payload(received_gradients, gradient_works)
                current_key_grad[0].add_(k_grad.permute(0, 2, 1, 3))
                current_value_grad[0].add_(v_grad.permute(0, 2, 1, 3))
            current_bias_grad[0, :, query_slice, :].add_(
                bias_grad[:, : shard.local_size]
            )
            del q_grad, k_grad, v_grad, bias_grad, local_bias, local_mask
            if step + 1 < world_size:
                if not pipeline:
                    next_inputs, input_works = _start_rotate_ring_payload(
                        (current_key, current_value, current_mask, current_bias),
                        group,
                        tag_base=40,
                    )
                incoming_gradients = _start_rotate_ring_payload(
                    (
                        current_key_grad,
                        current_value_grad,
                        current_bias_grad,
                    ),
                    group,
                    tag_base=60,
                )
                if not pipeline:
                    received_gradients, gradient_works = incoming_gradients
                    incoming_gradients = (
                        _finish_ring_payload(received_gradients, gradient_works),
                        [],
                    )
                current_key, current_value, current_mask, current_bias = (
                    _finish_ring_payload(next_inputs, input_works)
                )

        if world_size > 1:
            current_key_grad, current_value_grad, current_bias_grad = (
                _rotate_ring_payload(
                    (current_key_grad, current_value_grad, current_bias_grad),
                    group,
                    tag_base=60,
                )
            )
        return (
            query_grad[..., : shard.local_size, :, :],
            current_key_grad[..., : shard.local_size, :, :],
            current_value_grad[..., : shard.local_size, :, :],
            None,
            current_bias_grad[..., : shard.local_size].to(dtype=pair_bias.dtype),
            None,
        )


@lru_cache(maxsize=1)
def _training_bioir_ring_core_autograd_function():
    import torch

    class _TrainingBioIRRingCore(torch.autograd.Function):
        forward = staticmethod(_TrainingBioIRRingCoreMethods.forward)
        backward = staticmethod(_TrainingBioIRRingCoreMethods.backward)

    return _TrainingBioIRRingCore


def _training_true_ring_projected_update(
    x_local,
    mask_local,
    params,
    execution,
    *,
    eps: float,
    differentiable_core: bool,
):
    """Run starting Triangle Attention without changing column ownership."""

    from opendde_kernel.reference.triangle_multiplication import _layer_norm, _linear

    weights = dict(zip(_TRIANGLE_WEIGHT_NAMES, params))
    heads = int(weights["triangle_bias_weight"].shape[0])
    projected = int(weights["q_weight"].shape[0])
    head_dim = projected // heads
    normalized = _layer_norm(
        x_local,
        weights["norm_weight"],
        weights["norm_bias"],
        eps,
    )

    def project(weight):
        projected_value = _linear(normalized, weight)
        return projected_value.view(
            *projected_value.shape[:-1], heads, head_dim
        ).unsqueeze(0)

    query = project(weights["q_weight"])
    key = project(weights["k_weight"])
    value = project(weights["v_weight"])
    pair_bias = _linear(
        normalized, weights["triangle_bias_weight"]
    ).permute(2, 0, 1).unsqueeze(0)
    if differentiable_core:
        attention_output = _training_bioir_ring_core_autograd_function().apply(
            query,
            key,
            value,
            mask_local.unsqueeze(0),
            pair_bias,
            execution,
        )
    else:
        attention_output = bioir_ring_triangle_attention(
            query,
            key,
            value,
            mask_local.unsqueeze(0),
            pair_bias,
            execution,
            mask_is_left_aligned=True,
            inputs_are_bioir_canonical=True,
        ).output
    attention_output = attention_output.squeeze(0)
    gate = _linear(normalized, weights["gate_weight"]).view(
        *x_local.shape[:-1], heads, head_dim
    )
    update = (attention_output * gate.sigmoid()).reshape(
        *x_local.shape[:-1], projected
    )
    return _linear(update, weights["output_weight"]).contiguous()


def _training_transpose_bias_enabled(execution: ExecutionContext) -> bool:
    """Route dScore by key ownership when P amortizes the all-to-all."""

    import torch.distributed as dist

    configured = os.environ.get(
        "LIFERNEL_TRAINING_RING_TRANSPOSE_BIAS",
        "auto",
    )
    if configured not in {"auto", "0", "1"}:
        raise ValueError(
            "LIFERNEL_TRAINING_RING_TRANSPOSE_BIAS must be auto, 0, or 1"
        )
    return (
        dist.get_world_size(group=execution.process_group) >= 3
        if configured == "auto"
        else configured == "1"
    )


def _transpose_reduce_training_triangle_bias_gradient(
    local,
    triangle_bias,
    outer_dim: int,
    execution: ExecutionContext,
):
    """Reduce broadcast dScore with O(1/P) communication per rank.

    Each source sends only the destination's key-column slab.  A destination
    restores global outer-row order, runs the canonical reduction geometry for
    its owned columns, and all-gathers only the O(N^2) reduced result.  Routing
    buffers are released before the canonical layout is allocated, avoiding
    the two full dScore buffers required by a direct all-gather.
    """

    import torch
    import torch.distributed as dist

    shard = execution.shard_spec
    group = execution.process_group
    original_shape = list(local.shape)
    original_shape[outer_dim] = shard.global_size
    tile = shard.padded_local_size
    padded_local = _pad_dim(local, tile, outer_dim)
    key_chunks = []
    for destination in range(shard.world_size):
        peer = shard.for_peer(destination)
        key_chunks.append(
            _pad_dim(
                padded_local[..., peer.start : peer.stop],
                tile,
                -1,
            )
        )
    send = torch.stack(key_chunks, dim=0).contiguous()
    del key_chunks, padded_local, local
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    del send
    source_rows = []
    for origin in range(shard.world_size):
        peer = shard.for_peer(origin)
        source_rows.append(
            received[origin].narrow(outer_dim, 0, peer.local_size)
        )
    owned_columns = torch.cat(source_rows, dim=outer_dim)
    del source_rows, received

    canonical_layout = owned_columns.new_empty(original_shape)
    canonical_layout[..., shard.start : shard.stop].copy_(
        owned_columns[..., : shard.local_size]
    )
    del owned_columns
    reduced = canonical_layout.sum_to_size(triangle_bias.shape)
    local_reduced = reduced[..., shard.start : shard.stop].contiguous()
    del canonical_layout, reduced
    return _all_gather_ragged_dim(
        local_reduced,
        -1,
        shard,
        group,
    )


class _TrainingOuterShardedAttentionMethods:
    @staticmethod
    def _local_core(query, key, value, mask_bias, triangle_bias):
        import torch

        from opendde_kernel.reference.triangle_attention import _softmax_no_cast

        attention = torch.matmul(query, key)
        attention += mask_bias
        attention += triangle_bias
        attention = _softmax_no_cast(attention, -1)
        return torch.matmul(attention, value)

    @staticmethod
    def forward(ctx, query, key, value, mask_bias, triangle_bias, execution):
        shard = execution.shard_spec
        if shard is None:
            raise ValueError("Ring execution context has no pair shard")
        outer_dim = query.ndim - 4
        for name, tensor in (("key", key), ("value", value), ("mask_bias", mask_bias)):
            if tensor.shape[outer_dim] != query.shape[outer_dim]:
                raise ValueError(f"{name} outer dimension must match query")
        local = lambda tensor: tensor.narrow(
            outer_dim, shard.start, shard.local_size
        )
        local_output = _TrainingOuterShardedAttentionMethods._local_core(
            local(query),
            local(key),
            local(value),
            local(mask_bias),
            triangle_bias,
        )
        ctx.execution = execution
        ctx.outer_dim = outer_dim
        import torch

        ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.save_for_backward(query, key, value, mask_bias, triangle_bias)
        return _all_gather_ragged_dim(
            local_output,
            outer_dim,
            shard,
            execution.process_group,
        )

    @staticmethod
    def backward(ctx, grad_output):
        import torch

        if torch.is_grad_enabled():
            raise RuntimeError(
                "OpenDDE-Kernel sharded Attention supports first-order gradients only"
            )

        query, key, value, mask_bias, triangle_bias = ctx.saved_tensors
        execution = ctx.execution
        shard = execution.shard_spec
        outer_dim = ctx.outer_dim
        local = lambda tensor: tensor.narrow(
            outer_dim, shard.start, shard.local_size
        )
        create_graph = False
        with torch.enable_grad(), torch.autocast(
            "cuda",
            enabled=ctx.autocast_enabled,
            dtype=ctx.autocast_dtype,
        ):
            local_query = local(query).detach().requires_grad_(True)
            local_key = local(key).detach().requires_grad_(True)
            local_value = local(value).detach().requires_grad_(True)
            # Preserve one dScore contribution per global outer row.  Reducing
            # the broadcast bias inside each rank and then all-reducing changes
            # BF16 summation grouping and perturbs LayerNorm/bias gradients.
            # Gathering these row contributions before the canonical
            # sum_to_size keeps the frozen P=1 reduction order.
            local_score_shape = (*local_query.shape[:-1], local_key.shape[-1])
            local_triangle_bias = triangle_bias.expand(local_score_shape)
            if ctx.needs_input_grad[4]:
                local_triangle_bias = (
                    local_triangle_bias.contiguous().detach().requires_grad_(True)
                )
            local_output = _TrainingOuterShardedAttentionMethods._local_core(
                local_query,
                local_key,
                local_value,
                local(mask_bias),
                local_triangle_bias,
            )
            gradient_inputs = [local_query, local_key, local_value]
            if ctx.needs_input_grad[4]:
                gradient_inputs.append(local_triangle_bias)
            gradients = torch.autograd.grad(
                local_output,
                gradient_inputs,
                local(grad_output),
                create_graph=create_graph,
                allow_unused=False,
            )
        packed_gather_mode = os.environ.get(
            "LIFERNEL_PACK_QKV_GRAD_GATHER",
            "auto",
        )
        if packed_gather_mode not in {"auto", "0", "1"}:
            raise ValueError(
                "LIFERNEL_PACK_QKV_GRAD_GATHER must be auto, 0, or 1"
            )
        packed_local_bytes = sum(
            gradient.numel() * gradient.element_size()
            for gradient in gradients[:3]
        )
        packed_gather_max_bytes = int(
            os.environ.get(
                "LIFERNEL_PACK_QKV_GRAD_GATHER_MAX_BYTES",
                str(64 * 1024 * 1024),
            )
        )
        if packed_gather_max_bytes < 1:
            raise ValueError(
                "LIFERNEL_PACK_QKV_GRAD_GATHER_MAX_BYTES must be positive"
            )
        # The projected Torch core keeps K in transposed ``[..., D, K]``
        # layout while Q/V use ``[..., Q, D]``.  Some square geometries hide
        # that distinction, but the tensors still cannot be stacked unless
        # every dimension agrees.  Treat packing as an optimisation with an
        # explicit layout capability check; the three independent gathers
        # below are the correct fallback for transposed K gradients.
        packed_shapes_match = _qkv_gradient_pack_shapes_match(gradients)
        if packed_gather_mode == "1" and not packed_shapes_match:
            raise ValueError(
                "LIFERNEL_PACK_QKV_GRAD_GATHER=1 requires identical Q/K/V "
                "gradient layouts"
            )
        use_packed_gather = packed_shapes_match and (
            packed_gather_mode == "1"
            or (
                packed_gather_mode == "auto"
                and packed_local_bytes <= packed_gather_max_bytes
            )
        )
        if use_packed_gather:
            # Q/K/V have identical shapes and row ownership.  Pack their
            # local gradients into one NCCL payload so the backward pays one
            # collective launch instead of three.  This changes no arithmetic
            # or reduction order: the collective only copies disjoint outer
            # rows, and unbind returns views of the same gathered bytes.
            packed_local_gradients = torch.stack(
                tuple(gradient.contiguous() for gradient in gradients[:3]),
                dim=0,
            )
            packed_gradients = _all_gather_ragged_dim(
                packed_local_gradients,
                outer_dim + 1,
                shard,
                execution.process_group,
            )
            query_grad, key_grad, value_grad = packed_gradients.unbind(0)
        else:
            query_grad, key_grad, value_grad = (
                _all_gather_ragged_dim(
                    gradient.contiguous(),
                    outer_dim,
                    shard,
                    execution.process_group,
                )
                for gradient in gradients[:3]
            )
        triangle_bias_grad = None
        if ctx.needs_input_grad[4]:
            if _training_transpose_bias_enabled(execution):
                triangle_bias_grad = (
                    _transpose_reduce_training_triangle_bias_gradient(
                        gradients[3].contiguous(),
                        triangle_bias,
                        outer_dim,
                        execution,
                    )
                )
            else:
                full_triangle_bias_contributions = _all_gather_ragged_dim(
                    gradients[3].contiguous(),
                    outer_dim,
                    shard,
                    execution.process_group,
                )
                triangle_bias_grad = full_triangle_bias_contributions.sum_to_size(
                    triangle_bias.shape
                )
        return query_grad, key_grad, value_grad, None, triangle_bias_grad, None


@lru_cache(maxsize=1)
def _training_outer_sharded_autograd_function():
    import torch

    class _TrainingOuterShardedAttention(torch.autograd.Function):
        forward = staticmethod(_TrainingOuterShardedAttentionMethods.forward)
        backward = staticmethod(_TrainingOuterShardedAttentionMethods.backward)

    return _TrainingOuterShardedAttention


def _training_ring_attention_update(
    x_local,
    mask_local,
    weights,
    execution: ExecutionContext,
    *,
    starting: bool,
    eps: float,
    inf: float,
):
    """Differentiable Ring-CP bridge using canonical full-tensor replay.

    The forward collectives intentionally run outside autograd, matching the
    validated OpenDDE Ring-CP contract.  The custom backward gathers the
    complete output gradient and replays the public Torch operation, so every
    rank computes the same global parameter gradients while only returning its
    local pair-axis input gradient.  This is a correctness bridge for
    training; the BioIR/Ring inference kernels remain on their existing path.
    """

    import torch.distributed as dist

    shard = execution.shard_spec
    if shard is None:
        raise ValueError("Ring execution context has no pair shard")
    if mask_local is None:
        mask_local = x_local.new_ones(x_local.shape[:-1])
    if mask_local.shape != x_local.shape[:-1]:
        raise ValueError("local mask must match x_local without channels")
    group = execution.process_group
    # P=1 adapters deliberately use an opaque sentinel instead of creating a
    # real process group.  Resolve that local execution before entering any
    # torch.distributed API; c10d otherwise tries to call ``size()`` on the
    # sentinel during no-grad eval inside an otherwise differentiable run.
    if group is _LOCAL_WORLD_ONE_GROUP:
        world_size = 1
        rank = 0
    else:
        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
    if world_size != shard.world_size or rank != shard.rank:
        raise ValueError("execution group and pair shard rank metadata must match")
    if world_size == 1:
        if _training_exact_forward_enabled():
            return training_local_exact_triangle_attention_update(
                x_local,
                mask_local,
                weights,
                starting=starting,
                eps=eps,
                inf=inf,
            )
        from opendde_kernel.reference.triangle_attention import (
            triangle_attention_update_torch,
        )

        return triangle_attention_update_torch(
            x_local,
            starting=starting,
            mask=mask_local,
            **{name: getattr(weights, name) for name in _TRIANGLE_WEIGHT_NAMES},
            eps=eps,
            inf=inf,
        )

    params = tuple(getattr(weights, name) for name in _TRIANGLE_WEIGHT_NAMES)
    return _training_ring_autograd_function().apply(
        x_local,
        mask_local,
        *params,
        execution,
        starting,
        eps,
        inf,
    )


class _TrainingRingTriangleAttentionMethods:
    @staticmethod
    def forward(ctx, x_local, mask_local, *args):
        import torch

        execution, starting, eps, inf = args[-4:]
        params = args[:-4]
        shard = execution.shard_spec
        exact_requested = _training_exact_forward_enabled()
        exact_forward = False
        if exact_requested:
            from opendde_kernel.api import TriangleAttentionWeights
            from opendde_kernel.ops.exact_attention import (
                UnsupportedExactAttentionFamily,
            )

            exact_library, exact_metadata = _training_exact_library_paths()
            exact_weights = TriangleAttentionWeights(*params)
            try:
                if starting:
                    output = bioir_distributed_triangle_attention_starting_update_exact(
                        x_local,
                        mask_local,
                        exact_weights,
                        execution,
                        eps=eps,
                        inf=inf,
                        exact_library_path=exact_library,
                        exact_metadata_library_path=exact_metadata,
                        _inside_training_bridge=True,
                    )
                else:
                    output = bioir_distributed_triangle_attention_ending_update(
                        x_local,
                        mask_local,
                        exact_weights,
                        execution,
                        eps=eps,
                        inf=inf,
                        local_backend="exact-cuda",
                        exact_library_path=exact_library,
                        exact_metadata_library_path=exact_metadata,
                        _inside_training_bridge=True,
                    )
            except UnsupportedExactAttentionFamily:
                # Unknown public cuBLASLt numerical families retain the
                # canonical Torch route rather than accepting numerical drift.
                pass
            else:
                exact_forward = True
        fast_local_starting = (
            not exact_requested
            and starting
            and _training_fast_local_starting_enabled()
        )
        fast_local_ending = (
            not exact_requested
            and not starting
            and _training_fast_local_ending_enabled()
        )
        true_ring = (
            not exact_requested
            and starting
            and _training_true_ring_enabled()
            and shard.padded_local_size >= 64
        )
        if exact_forward:
            pass
        elif true_ring:
            output = _training_true_ring_projected_update(
                x_local,
                mask_local,
                params,
                execution,
                eps=eps,
                differentiable_core=False,
            )
        elif fast_local_starting:
            from opendde_kernel.execution_mode import explicit_inference_mode

            row_input = _pair_columns_to_rows_raw(x_local, execution)
            row_mask = _pair_columns_to_rows_raw(
                mask_local.unsqueeze(-1), execution
            ).squeeze(-1)
            # The enclosing custom Function owns replay/backward.  Its inner
            # fused forward is intentionally forward-only and must not infer
            # a second autograd contract from requires_grad inputs.
            with explicit_inference_mode():
                row_output = _training_local_rows_bioir_update(
                    row_input,
                    row_mask,
                    params,
                    execution,
                    eps=eps,
                )
            output = _pair_rows_to_columns_raw(row_output, execution)
        elif fast_local_ending:
            from opendde_kernel.api import TriangleAttentionWeights
            from opendde_kernel.execution_mode import explicit_inference_mode

            # The enclosing custom Function owns replay/backward.  Match the
            # starting fast path and make the inner forward-only contract
            # explicit so fused projection/gate kernels do not reject the
            # requires-grad parameter objects retained for replay.
            with explicit_inference_mode():
                output = bioir_distributed_triangle_attention_ending_update(
                    x_local,
                    mask_local,
                    TriangleAttentionWeights(*params),
                    execution,
                    eps=eps,
                    inf=inf,
                    local_backend=_training_fast_local_ending_backend(),
                    # Without this guard the differentiable public entry
                    # recursively installs the bridge again.
                    _inside_training_bridge=True,
                )
        else:
            full_x = _all_gather_ragged_dim(
                x_local, -2, shard, execution.process_group
            )
            full_mask = _all_gather_ragged_dim(
                mask_local, -1, shard, execution.process_group
            )
            from opendde_kernel.reference.triangle_attention import (
                triangle_attention_update_torch,
            )

            output = triangle_attention_update_torch(
                full_x,
                starting=starting,
                mask=full_mask,
                **dict(zip(_TRIANGLE_WEIGHT_NAMES, params)),
                eps=eps,
                inf=inf,
                _attention_core_impl=(
                    lambda query, key, value, mask_bias, triangle_bias:
                    _training_outer_sharded_attention_core(
                        query,
                        key,
                        value,
                        mask_bias,
                        triangle_bias,
                        execution,
                    )
                ) if _training_sharded_core_enabled() else None,
            )
        ctx.execution = execution
        ctx.starting = starting
        ctx.eps = eps
        ctx.inf = inf
        ctx.fast_local_starting = fast_local_starting
        ctx.fast_local_ending = fast_local_ending
        ctx.true_ring = true_ring
        ctx.exact_forward = exact_forward
        ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.save_for_backward(x_local, mask_local, *params)
        # A narrow view would keep the complete N x N output storage alive in
        # the caller, defeating even this correctness bridge's local-output
        # contract.  Materialize only the owned slab before full output dies.
        return (
            output.contiguous()
            if exact_forward
            or true_ring
            or fast_local_starting
            or fast_local_ending
            else output.narrow(-2, shard.start, shard.local_size).contiguous()
        )

    @staticmethod
    def backward(ctx, grad_output):
        import torch

        if torch.is_grad_enabled():
            raise RuntimeError(
                "OpenDDE-Kernel Ring training supports first-order gradients only"
            )

        x_local, mask_local, *params = ctx.saved_tensors
        execution = ctx.execution
        shard = execution.shard_spec
        create_graph = False
        if ctx.true_ring:
            replay_input = x_local.detach().requires_grad_(True)
            replay_params = [
                value.detach().requires_grad_(value.requires_grad)
                for value in params
            ]
            with torch.enable_grad(), torch.autocast(
                "cuda",
                enabled=ctx.autocast_enabled,
                dtype=ctx.autocast_dtype,
            ):
                replayed = _training_true_ring_projected_update(
                    replay_input,
                    mask_local,
                    replay_params,
                    execution,
                    eps=ctx.eps,
                    differentiable_core=True,
                )
                differentiable = [
                    index
                    for index, value in enumerate(replay_params)
                    if value.requires_grad
                ]
                computed = torch.autograd.grad(
                    replayed,
                    [
                        replay_input,
                        *(replay_params[index] for index in differentiable),
                    ],
                    grad_output,
                    create_graph=create_graph,
                    allow_unused=False,
                )
            local_parameter_grads = [None] * len(params)
            for index, value in zip(differentiable, computed[1:]):
                local_parameter_grads[index] = value
            parameter_grads = _all_reduce_parameter_gradients(
                local_parameter_grads,
                params,
                execution,
            )
            return (
                computed[0].contiguous(),
                None,
                *parameter_grads,
                None,
                None,
                None,
                None,
            )
        if ctx.fast_local_starting or ctx.fast_local_ending:
            if ctx.fast_local_starting:
                row_input = _pair_columns_to_rows_raw(x_local, execution)
                row_mask = _pair_columns_to_rows_raw(
                    mask_local.unsqueeze(-1), execution
                ).squeeze(-1)
                row_grad_output = _pair_columns_to_rows_raw(
                    grad_output, execution
                )
            else:
                strided_ending = _use_strided_ending_backward(x_local.shape[-3])
                row_input = x_local.transpose(-3, -2)
                row_mask = mask_local.transpose(-2, -1)
                row_grad_output = grad_output.transpose(-3, -2)
                if not strided_ending:
                    row_input = row_input.contiguous()
                    row_mask = row_mask.contiguous()
                    row_grad_output = row_grad_output.contiguous()
            replay_input = row_input.detach().requires_grad_(True)
            replay_params = [
                value.detach().requires_grad_(value.requires_grad)
                for value in params
            ]
            with torch.enable_grad(), torch.autocast(
                "cuda",
                enabled=ctx.autocast_enabled,
                dtype=ctx.autocast_dtype,
            ):
                replayed = (
                    _training_local_rows_bioir_update(
                        replay_input,
                        row_mask,
                        replay_params,
                        execution,
                        eps=ctx.eps,
                        consistent_backward=True,
                    )
                    if _training_bioir_consistent_backward_enabled()
                    else _training_local_rows_torch_update(
                        replay_input,
                        row_mask,
                        replay_params,
                        execution,
                        eps=ctx.eps,
                        inf=ctx.inf,
                    )
                )
                differentiable = [
                    index
                    for index, value in enumerate(replay_params)
                    if value.requires_grad
                ]
                computed = torch.autograd.grad(
                    replayed,
                    [replay_input, *(replay_params[index] for index in differentiable)],
                    row_grad_output,
                    create_graph=create_graph,
                    allow_unused=False,
                )
            local_parameter_grads = [None] * len(params)
            for index, value in zip(differentiable, computed[1:]):
                local_parameter_grads[index] = value
            parameter_grads = _all_reduce_parameter_gradients(
                local_parameter_grads,
                params,
                execution,
            )
            input_gradient = (
                _pair_rows_to_columns_raw(computed[0].contiguous(), execution)
                if ctx.fast_local_starting
                else computed[0].transpose(-3, -2).contiguous()
            )
            return (
                input_gradient,
                None,
                *parameter_grads,
                None,
                None,
                None,
                None,
            )
        full_grad = _all_gather_ragged_dim(
            grad_output, -2, shard, execution.process_group
        )
        full_x = _all_gather_ragged_dim(
            x_local, -2, shard, execution.process_group
        )
        full_mask = _all_gather_ragged_dim(
            mask_local, -1, shard, execution.process_group
        )
        if ctx.starting:
            replay_input = full_x.detach().requires_grad_(True)
            replay_mask = full_mask
            localize = lambda grad: grad.narrow(-2, shard.start, shard.local_size)
        else:
            replay_input = full_x.detach().requires_grad_(True)
            replay_mask = full_mask
            localize = lambda grad: grad.narrow(-2, shard.start, shard.local_size)
        replay_params = [
            value.detach().requires_grad_(value.requires_grad)
            for value in params
        ]
        with torch.enable_grad(), torch.autocast(
            "cuda",
            enabled=ctx.autocast_enabled,
            dtype=ctx.autocast_dtype,
        ):
            from opendde_kernel.reference.triangle_attention import (
                triangle_attention_update_torch,
            )

            replayed = triangle_attention_update_torch(
                replay_input,
                starting=ctx.starting,
                mask=replay_mask,
                **dict(zip(_TRIANGLE_WEIGHT_NAMES, replay_params)),
                eps=ctx.eps,
                inf=ctx.inf,
                _attention_core_impl=(
                    lambda query, key, value, mask_bias, triangle_bias:
                    _training_outer_sharded_attention_core(
                        query,
                        key,
                        value,
                        mask_bias,
                        triangle_bias,
                        execution,
                    )
                ) if (
                    ctx.exact_forward or _training_sharded_core_enabled()
                ) else None,
            )
            grad_inputs = [replay_input]
            grad_indices = [0]
            for index, value in enumerate(replay_params, start=1):
                if value.requires_grad:
                    grad_inputs.append(value)
                    grad_indices.append(index)
            computed = torch.autograd.grad(
                replayed,
                grad_inputs,
                full_grad,
                create_graph=create_graph,
                allow_unused=False,
            )
        # Do not let the leaf's local .grad retain the replayed full-gradient
        # storage through a view.
        input_grad = localize(computed[0]).contiguous()
        parameter_grads = [None] * len(params)
        for index, value in zip(grad_indices[1:], computed[1:]):
            parameter_grads[index - 1] = value
        # x, mask, eight weights, and four non-tensor metadata arguments.
        return (input_grad, None, *parameter_grads, None, None, None, None)


@lru_cache(maxsize=1)
def _training_ring_autograd_function():
    """Construct the PyTorch Function only when a training call needs it."""

    import torch

    class _TrainingRingTriangleAttention(torch.autograd.Function):
        forward = staticmethod(_TrainingRingTriangleAttentionMethods.forward)
        backward = staticmethod(_TrainingRingTriangleAttentionMethods.backward)

    return _TrainingRingTriangleAttention


class _TrainingLocalExactTriangleAttentionMethods:
    """Exact BF16 forward with the frozen Torch graph replayed in backward.

    A local call must not require ``torch.distributed`` initialization.  The
    exact inference implementation already has allocation-free world-size-one
    collective bypasses, so a private one-rank execution descriptor is enough
    to share the exact projection/core/epilogue implementation with Ring CP.
    """

    @staticmethod
    def forward(ctx, x, mask, *args):
        import torch

        from opendde_kernel.api import TriangleAttentionWeights
        from opendde_kernel.execution_mode import explicit_inference_mode
        from opendde_kernel.ops.exact_attention import UnsupportedExactAttentionFamily

        starting, eps, inf = args[-3:]
        params = args[:-3]
        shard = PairShardSpec.for_rank(int(x.shape[-2]), 0, 1)
        execution = ExecutionContext.ring(_LOCAL_WORLD_ONE_GROUP, shard)
        exact_library, exact_metadata = _training_exact_library_paths()
        weights = TriangleAttentionWeights(*params)
        if x.ndim == 3:
            exact_x = x
            exact_mask = mask
            restore_batch = False
        elif x.ndim == 4 and x.shape[0] == 1:
            exact_x = x.squeeze(0)
            exact_mask = mask.squeeze(0)
            restore_batch = True
        else:
            raise ValueError(
                "local exact training expects [N,N,C] or batch-one [1,N,N,C]"
            )
        exact_forward = False
        try:
            # This custom Function owns the backward replay.  Its inner exact
            # call is forward-only even though the saved inputs and weights
            # require gradients.  Without this explicit mode the distributed
            # entry point selects the training bridge again and recurses into
            # the private world-size-one execution descriptor.
            with explicit_inference_mode():
                if starting:
                    output = bioir_distributed_triangle_attention_starting_update_exact(
                        exact_x,
                        exact_mask,
                        weights,
                        execution,
                        eps=eps,
                        inf=inf,
                        exact_library_path=exact_library,
                        exact_metadata_library_path=exact_metadata,
                    )
                else:
                    output = bioir_distributed_triangle_attention_ending_update(
                        exact_x,
                        exact_mask,
                        weights,
                        execution,
                        eps=eps,
                        inf=inf,
                        local_backend="exact-cuda",
                        exact_library_path=exact_library,
                        exact_metadata_library_path=exact_metadata,
                    )
        except UnsupportedExactAttentionFamily:
            from opendde_kernel.reference.triangle_attention import (
                triangle_attention_update_torch,
            )

            output = triangle_attention_update_torch(
                x,
                starting=starting,
                mask=mask,
                **dict(zip(_TRIANGLE_WEIGHT_NAMES, params)),
                eps=eps,
                inf=inf,
            )
        else:
            exact_forward = True
            if restore_batch:
                output = output.unsqueeze(0)
        ctx.starting = starting
        ctx.eps = eps
        ctx.inf = inf
        ctx.exact_forward = exact_forward
        ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.save_for_backward(x, mask, *params)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        import torch

        if torch.is_grad_enabled():
            raise RuntimeError(
                "OpenDDE-Kernel local exact training supports first-order gradients only"
            )
        x, mask, *params = ctx.saved_tensors
        replay_input = x.detach().requires_grad_(x.requires_grad)
        replay_params = [
            value.detach().requires_grad_(value.requires_grad) for value in params
        ]
        with torch.enable_grad(), torch.autocast(
            "cuda",
            enabled=ctx.autocast_enabled,
            dtype=ctx.autocast_dtype,
        ):
            from opendde_kernel.reference.triangle_attention import (
                triangle_attention_update_torch,
            )

            replayed = triangle_attention_update_torch(
                replay_input,
                starting=ctx.starting,
                mask=mask,
                **dict(zip(_TRIANGLE_WEIGHT_NAMES, replay_params)),
                eps=ctx.eps,
                inf=ctx.inf,
            )
            grad_inputs = []
            grad_slots = []
            if replay_input.requires_grad:
                grad_inputs.append(replay_input)
                grad_slots.append(0)
            for index, value in enumerate(replay_params, start=1):
                if value.requires_grad:
                    grad_inputs.append(value)
                    grad_slots.append(index)
            computed = torch.autograd.grad(
                replayed,
                grad_inputs,
                grad_output,
                create_graph=False,
                allow_unused=False,
            )
        gradients = [None] * (1 + len(params))
        for slot, value in zip(grad_slots, computed):
            gradients[slot] = value
        return (*gradients[:1], None, *gradients[1:], None, None, None)


@lru_cache(maxsize=1)
def _training_local_exact_autograd_function():
    import torch

    class _TrainingLocalExactTriangleAttention(torch.autograd.Function):
        forward = staticmethod(_TrainingLocalExactTriangleAttentionMethods.forward)
        backward = staticmethod(_TrainingLocalExactTriangleAttentionMethods.backward)

    return _TrainingLocalExactTriangleAttention


def training_local_exact_triangle_attention_update(
    x,
    mask,
    weights,
    *,
    starting: bool,
    eps: float,
    inf: float,
):
    """Run the one-rank exact forward/Torch-replay-backward contract."""

    if mask is None:
        mask = x.new_ones(x.shape[:-1])
    if mask.shape != x.shape[:-1]:
        raise ValueError("mask must match x without channels")
    params = tuple(getattr(weights, name) for name in _TRIANGLE_WEIGHT_NAMES)
    return _training_local_exact_autograd_function().apply(
        x,
        mask,
        *params,
        starting,
        eps,
        inf,
    )


def inference_local_exact_triangle_attention_update(
    x,
    mask,
    weights,
    *,
    starting: bool,
    eps: float,
    inf: float,
    exact_library_path,
    exact_metadata_library_path,
):
    """Run the one-rank exact inference implementation without autograd replay.

    The public OpenDDE P=1 adapter patches individual Triangle Attention
    modules rather than entering the distributed Pairformer hook.  Reuse the
    already validated world-size-one Ring implementations so explicit exact
    libraries exercise the same projection segmentation, schedule selection,
    normalization boundary, and epilogue as CP instead of silently retaining
    the BioIR fast core.
    """

    if exact_library_path is None or exact_metadata_library_path is None:
        raise ValueError("local exact inference requires both operator libraries")
    if x.ndim == 3:
        exact_x = x
        exact_mask = mask
        restore_batch = False
    elif x.ndim == 4 and x.shape[0] == 1:
        exact_x = x.squeeze(0)
        exact_mask = None if mask is None else mask.squeeze(0)
        restore_batch = True
    else:
        raise ValueError(
            "local exact inference expects [N,N,C] or batch-one [1,N,N,C]"
        )
    shard = PairShardSpec.for_rank(int(exact_x.shape[-2]), 0, 1)
    execution = ExecutionContext.ring(_LOCAL_WORLD_ONE_GROUP, shard)
    if starting:
        output = bioir_distributed_triangle_attention_starting_update_exact(
            exact_x,
            exact_mask,
            weights,
            execution,
            eps=eps,
            inf=inf,
            exact_library_path=exact_library_path,
            exact_metadata_library_path=exact_metadata_library_path,
        )
    else:
        output = bioir_distributed_triangle_attention_ending_update(
            exact_x,
            exact_mask,
            weights,
            execution,
            eps=eps,
            inf=inf,
            local_backend="exact-cuda",
            exact_library_path=exact_library_path,
            exact_metadata_library_path=exact_metadata_library_path,
        )
    return output.unsqueeze(0) if restore_batch else output


def _public_linear_local_offsets(
    global_size: int,
    shard: PairShardSpec,
    *,
    starting: bool,
) -> tuple[int, ...]:
    """Map public flattened-linear boundaries into one local pair shard."""

    local_elements = global_size * shard.local_size
    offsets = {0, local_elements}
    total_elements = global_size * global_size
    for boundary in range(
        _PUBLIC_BF16_LINEAR_SEGMENT_ROWS,
        total_elements,
        _PUBLIC_BF16_LINEAR_SEGMENT_ROWS,
    ):
        if starting:
            row, column = divmod(boundary, global_size)
            local_column = min(
                max(column - shard.start, 0),
                shard.local_size,
            )
            local_offset = row * shard.local_size + local_column
        else:
            global_offset = shard.start * global_size
            local_offset = min(
                max(boundary - global_offset, 0),
                local_elements,
            )
        offsets.add(local_offset)
    return tuple(sorted(offsets))


def _linear_preserving_public_segments(
    input_tensor,
    weight,
    shard: PairShardSpec,
    *,
    starting: bool,
):
    """Run a local BF16 projection with public P=1 segment semantics."""

    import torch

    from opendde_kernel.reference.triangle_multiplication import _linear

    offsets = _public_linear_local_offsets(
        shard.global_size,
        shard,
        starting=starting,
    )
    if len(offsets) == 2:
        return _linear(input_tensor, weight)
    flat_input = input_tensor.reshape(-1, input_tensor.shape[-1])
    output = flat_input.new_empty((flat_input.shape[0], weight.shape[0]))
    projected_weight = weight.to(dtype=flat_input.dtype).transpose(0, 1)
    with torch.autocast(device_type=flat_input.device.type, enabled=False):
        for begin, end in pairwise(offsets):
            torch.mm(
                flat_input[begin:end],
                projected_weight,
                out=output[begin:end],
            )
    # A starting shard intersects the public final segment column-wise.  When
    # that segment is small, each rank's compact intersection can select a
    # different cuBLASLt family (for example algo31 M=2081 versus algo21
    # M=410 on the frozen CUDA 13 runtime). Recreate only that small public
    # segment with zero dummy rows, then retain this rank's independent rows.
    # This keeps P=1 arithmetic without gathering or recomputing the N^2 body.
    tail_rows = (shard.global_size * shard.global_size) % (
        _PUBLIC_BF16_LINEAR_SEGMENT_ROWS
    )
    replay_limit = shard.world_size * (
        _PUBLIC_BF16_LINEAR_STABLE_ROWS + shard.global_size
    )
    if (
        starting
        and input_tensor.shape[-1] == 128
        and weight.shape == (128, 128)
        and 0 < tail_rows <= replay_limit
    ):
        tail_boundary = shard.global_size * shard.global_size - tail_rows
        row, column = divmod(tail_boundary, shard.global_size)
        local_column = min(
            max(column - shard.start, 0),
            shard.local_size,
        )
        local_tail_start = row * shard.local_size + local_column
        local_tail_rows = flat_input.shape[0] - local_tail_start
        if 0 < local_tail_rows < tail_rows:
            local_indices = torch.arange(
                local_tail_start,
                flat_input.shape[0],
                device=flat_input.device,
            )
            global_indices = (
                torch.div(
                    local_indices,
                    shard.local_size,
                    rounding_mode="floor",
                )
                * shard.global_size
                + shard.start
                + torch.remainder(local_indices, shard.local_size)
            )
            tail_indices = global_indices - tail_boundary
            tail_input = flat_input.new_zeros((tail_rows, flat_input.shape[1]))
            tail_input[tail_indices] = flat_input[local_indices]
            tail_output = _linear(tail_input, weight)
            output[local_indices] = tail_output[tail_indices]
    return output.view(*input_tensor.shape[:-1], weight.shape[0])


def _streaming_two_pass_ending_update(
    normalized,
    mask_transposed,
    weights,
    execution: ExecutionContext,
    *,
    no_heads: int,
    head_dim: int,
):
    """Bound Q/K/V/gate residency for a large inference ending update."""

    import math

    import torch
    import torch.distributed as dist

    from opendde_kernel.ops.two_pass_attention import two_pass_attention_split
    from opendde_kernel.reference.triangle_multiplication import _linear

    shard = execution.shard_spec
    if shard is None:
        raise ValueError("streaming ending update requires a pair shard")
    local_bias = _linear(
        normalized,
        weights.triangle_bias_weight,
    ).permute(2, 0, 1)
    tile = shard.padded_local_size
    local_bias_rows = _pad_dim(local_bias, tile, 1).permute(1, 0, 2).contiguous()
    world_size = dist.get_world_size(group=execution.process_group)
    local_size_tensor = torch.tensor(
        [shard.local_size], device=local_bias_rows.device, dtype=torch.int64
    )
    gathered_size_tensors = [
        torch.empty_like(local_size_tensor) for _ in range(world_size)
    ]
    dist.all_gather(
        gathered_size_tensors,
        local_size_tensor,
        group=execution.process_group,
    )
    peer_local_sizes = [int(item.item()) for item in gathered_size_tensors]
    if sum(peer_local_sizes) != shard.global_size:
        raise ValueError("streaming ending shards do not cover the global axis")
    gathered_parts = [
        local_bias_rows.new_empty(local_bias_rows.shape)
        for _ in range(world_size)
    ]
    dist.all_gather(
        gathered_parts,
        local_bias_rows,
        group=execution.process_group,
    )
    full_bias = torch.cat(
        [
            part[: peer_local_sizes[origin]]
            for origin, part in enumerate(gathered_parts)
        ],
        dim=0,
    ).permute(1, 0, 2).unsqueeze(0).contiguous()
    del (
        gathered_parts,
        gathered_size_tensors,
        local_bias_rows,
        local_bias,
        local_size_tensor,
    )

    rows = int(normalized.shape[0])
    row_chunk = int(
        os.environ.get("LIFERNEL_ENDING_PROJECTION_CHUNK_ROWS", "64")
    )
    if row_chunk < 1:
        raise ValueError("LIFERNEL_ENDING_PROJECTION_CHUNK_ROWS must be positive")
    projected = no_heads * head_dim
    output = torch.empty(
        (*normalized.shape[:-1], weights.output_weight.shape[0]),
        dtype=normalized.dtype,
        device=normalized.device,
    )
    for begin in range(0, rows, row_chunk):
        end = min(begin + row_chunk, rows)
        chunk = normalized[begin:end]

        def project(weight):
            value = _linear(chunk, weight)
            return value.view(*value.shape[:-1], no_heads, head_dim).unsqueeze(0)

        query = project(weights.q_weight)
        key = project(weights.k_weight)
        value = project(weights.v_weight)
        lengths = (mask_transposed[begin:end] > 0.5).sum(
            dim=-1, dtype=torch.int32
        ).unsqueeze(0).contiguous()
        attention = two_pass_attention_split(
            query,
            key,
            value,
            full_bias,
            lengths,
            query_scale=1.0 / math.sqrt(head_dim),
            block_n=int(os.environ.get("LIFERNEL_RESEARCH_TRITON_BLOCK_N", "32")),
        )
        # The forward-only core has consumed these private projection inputs.
        # Free them before gate/output projection staging reaches its peak.
        del query, key, value, lengths
        gate = _linear(chunk, weights.gate_weight)
        update = attention.squeeze(0).reshape(end - begin, shard.global_size, projected)
        update.mul_(gate.sigmoid())
        output[begin:end].copy_(_linear(update, weights.output_weight))
        del attention, gate, update
    return output


def bioir_distributed_triangle_attention_ending_update(
    x_local,
    mask_local,
    weights,
    execution: ExecutionContext,
    *,
    eps: float = 1e-5,
    inf: float = 1e9,
    mask_is_left_aligned: bool = True,
    local_backend: str = "bioir",
    exact_library_path=None,
    exact_metadata_library_path=None,
    _inside_training_bridge: bool = False,
):
    """Run an ending-node update on a 1xP column-sharded pair tensor.

    Transposing ``[N, N_local, C]`` gives ``[N_local, N, C]``: every rank
    already owns the complete attention axis. Only the projected triangle
    bias is sharded across its query axis, so gather that H-channel tensor and
    keep Q/K/V computation entirely local.
    """

    import torch
    import torch.distributed as dist

    from opendde_kernel.backends.bioir import (
        _bioir_triangle_attention_block_canonical,
        fused_gated_linear,
    )
    from opendde_kernel.execution_mode import explicit_inference_enabled
    from opendde_kernel.reference.triangle_multiplication import _layer_norm, _linear

    if execution.parallel_mode is not OperatorParallelMode.RING:
        raise ValueError("distributed ending update requires a CP execution context")
    if not mask_is_left_aligned:
        raise ValueError("BioIR distributed ending update requires prefix masks")
    shard = execution.shard_spec
    if shard is None:
        raise ValueError("distributed ending update requires a pair shard")
    if (
        x_local.ndim != 3
        or x_local.shape[0] != shard.global_size
        or x_local.shape[1] != shard.local_size
    ):
        raise ValueError("ending update expects an unbatched [N,N_local,C] shard")
    # ``_TrainingRingTriangleAttentionMethods.forward`` deliberately invokes
    # this exact forward while its parameters still require gradients.  Do
    # not dispatch back into the same autograd bridge from inside that call:
    # doing so recurses until Python's recursion limit instead of executing
    # the exact local core.  Ordinary external differentiable calls continue
    # to enter the bridge exactly once.
    if not _inside_training_bridge and not explicit_inference_enabled() and (
            x_local.requires_grad
            or any(
                getattr(getattr(weights, name), "requires_grad", False)
                for name in (
                    "norm_weight",
                    "norm_bias",
                    "triangle_bias_weight",
                    "q_weight",
                    "k_weight",
                    "v_weight",
                    "output_weight",
                    "gate_weight",
                )
            )
    ):
        return _training_ring_attention_update(
            x_local,
            mask_local,
            weights,
            execution,
            starting=False,
            eps=eps,
            inf=inf,
        )
    if mask_local is None:
        mask_local = x_local.new_ones(x_local.shape[:-1])
    if mask_local.shape != x_local.shape[:-1]:
        raise ValueError("local mask must match x_local without channels")

    no_heads = int(weights.triangle_bias_weight.shape[0])
    projected = int(weights.q_weight.shape[0])
    if projected % no_heads:
        raise ValueError("projected channels must divide evenly across heads")
    head_dim = projected // no_heads
    requested_engine = os.environ.get(
        "LIFERNEL_INFERENCE_FORWARD_ENGINE", ""
    ).strip().lower()
    if local_backend == "bioir" and requested_engine:
        local_backend = requested_engine
    if local_backend not in {"bioir", "cueq", "two-pass", "exact-cuda"}:
        raise ValueError(
            "ending local_backend must be 'bioir', 'cueq', 'two-pass', or "
            "'exact-cuda'"
        )

    exact_attention_core_bf16 = None
    exact_schedule = None
    schedule_was_cached = False
    if local_backend == "exact-cuda":
        from opendde_kernel.ops.exact_attention import (
            UnsupportedExactAttentionFamily,
            cached_exact_attention_schedule,
            exact_attention_core_bf16,
            select_exact_attention_schedule,
        )

        if exact_library_path is None:
            raise ValueError("exact-cuda ending requires an explicit library path")
        if exact_metadata_library_path is None:
            raise ValueError(
                "exact-cuda ending requires an explicit metadata library path"
            )
        if x_local.dtype != torch.bfloat16 or head_dim != 32:
            raise UnsupportedExactAttentionFamily(
                "exact-cuda ending currently requires BF16 D32"
            )
        if shard.global_size > 2048:
            raise UnsupportedExactAttentionFamily(
                "exact-cuda ending currently supports N <= 2048"
            )
        schedule_was_cached, exact_schedule = cached_exact_attention_schedule(
            metadata_library_path=exact_metadata_library_path,
            device=x_local.device,
            dtype=x_local.dtype,
            batches=shard.local_size * no_heads,
            keys=shard.global_size,
            queries=shard.global_size,
            head_dim=head_dim,
        )
        if schedule_was_cached and exact_schedule is None:
            raise UnsupportedExactAttentionFamily(
                "compact ending has no exact core for this cuBLASLt family"
            )

    x_transposed = x_local.transpose(-3, -2).contiguous()
    mask_transposed = mask_local.transpose(-2, -1).contiguous()
    normalized = _layer_norm(
        x_transposed, weights.norm_weight, weights.norm_bias, eps
    )
    # Normalization owns its output; no later branch reads this layout copy.
    del x_transposed

    normalized_bytes = normalized.numel() * normalized.element_size()
    streaming_threshold = int(
        os.environ.get(
            "LIFERNEL_ENDING_PROJECTION_STREAM_THRESHOLD_BYTES",
            str(4 * 1024**3),
        )
    )
    if streaming_threshold < 0:
        raise ValueError(
            "LIFERNEL_ENDING_PROJECTION_STREAM_THRESHOLD_BYTES must be "
            "non-negative"
        )
    if (
        local_backend in {"two-pass", "bioir"}
        # The standalone OpenDDE inference runner uses torch.inference_mode()
        # but does not enter OpenDDE-Kernel's task-local ContextVar.  Treat both
        # signals as forward-only; requiring only the latter left production
        # CP inference on the full Q/K/V allocation path.
        and (explicit_inference_enabled() or not torch.is_grad_enabled())
        and streaming_threshold > 0
        and normalized_bytes >= streaming_threshold
    ):
        streamed = _streaming_two_pass_ending_update(
            normalized,
            mask_transposed,
            weights,
            execution,
            no_heads=no_heads,
            head_dim=head_dim,
        )
        # The caller consumes the update elementwise before the next operator.
        # Materialising this layout-only transpose duplicates the complete
        # local pair shard (5.90 GiB at P2/N1800) after the streamed core has
        # already finished.  Keep it as a view; differentiable paths do not
        # enter this forward-only branch.
        return streamed.transpose(-3, -2)

    def project(weight):
        value = (
            _linear_preserving_public_segments(
                normalized,
                weight,
                shard,
                starting=False,
            )
            if local_backend == "exact-cuda"
            else _linear(normalized, weight)
        )
        return value.view(*value.shape[:-1], no_heads, head_dim).unsqueeze(0)

    from opendde_kernel.ops.head_major_projection import (
        direct_bioir_qkv_usable,
        project_bioir_qkv,
    )

    projected_qkv = None
    if local_backend == "bioir" and direct_bioir_qkv_usable():
        projected_qkv = project_bioir_qkv(
            normalized, weights, heads=no_heads, head_dim=head_dim
        )
        query, key, value = (
            item.unsqueeze(0) for item in projected_qkv.unbind(0)
        )
    else:
        query = project(weights.q_weight)
    query_core = None
    if local_backend == "exact-cuda":
        import math

        query_core = query.squeeze(0).permute(0, 2, 1, 3).contiguous()
        query_core /= math.sqrt(head_dim)
        # The metadata probe depends only on the batched GEMM geometry and
        # layout. Ending Q and V have the same shape, dtype, and strides, so Q
        # lets an unsupported family fail closed before K/V and bias work.
        if not schedule_was_cached:
            exact_schedule = select_exact_attention_schedule(
                query_core,
                query_core,
                metadata_library_path=exact_metadata_library_path,
            )
            if exact_schedule is None:
                raise UnsupportedExactAttentionFamily(
                    "compact ending has no exact core for this cuBLASLt family"
                )
    if projected_qkv is None:
        key = project(weights.k_weight)
        value = project(weights.v_weight)

    local_bias = (
        _linear_preserving_public_segments(
            normalized,
            weights.triangle_bias_weight,
            shard,
            starting=False,
        )
        if local_backend == "exact-cuda"
        else _linear(normalized, weights.triangle_bias_weight)
    ).permute(2, 0, 1)
    tile = shard.padded_local_size
    local_bias_rows = _pad_dim(local_bias, tile, 1).permute(1, 0, 2).contiguous()
    world_size = shard.world_size
    rank = shard.rank
    if world_size != 1:
        world_size = dist.get_world_size(group=execution.process_group)
        rank = dist.get_rank(group=execution.process_group)
    if world_size != shard.world_size or rank != shard.rank:
        raise ValueError("execution group and pair shard rank metadata must match")
    if world_size == 1:
        # The projected rows already cover both global pair axes.  Avoid two
        # NCCL calls, the device scalar round-trip, and duplicate O(H*N^2)
        # receive/cat buffers while retaining the kernel's contiguous layout.
        full_bias = local_bias.unsqueeze(0).contiguous()
        del local_bias_rows, local_bias
    else:
        local_size_tensor = torch.tensor(
            [shard.local_size], device=local_bias_rows.device, dtype=torch.int64
        )
        gathered_size_tensors = [
            torch.empty_like(local_size_tensor) for _ in range(world_size)
        ]
        dist.all_gather(
            gathered_size_tensors,
            local_size_tensor,
            group=execution.process_group,
        )
        peer_local_sizes = [int(item.item()) for item in gathered_size_tensors]
        if sum(peer_local_sizes) != shard.global_size:
            raise ValueError(
                "distributed ending shards do not cover the global pair axis"
            )
        gathered_parts = [
            local_bias_rows.new_empty(local_bias_rows.shape)
            for _ in range(world_size)
        ]
        dist.all_gather(
            gathered_parts,
            local_bias_rows,
            group=execution.process_group,
        )
        gathered_rows = torch.cat(
            [
                part[: peer_local_sizes[origin]]
                for origin, part in enumerate(gathered_parts)
            ],
            dim=0,
        )
        full_bias = gathered_rows.permute(1, 0, 2).unsqueeze(0).contiguous()
        del (
            gathered_parts,
            gathered_rows,
            gathered_size_tensors,
            local_size_tensor,
            local_bias_rows,
            local_bias,
        )
    if local_backend == "bioir":
        block = _bioir_triangle_attention_block_canonical(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            mask_transposed.unsqueeze(0),
            full_bias,
        )
        attention_output = block.output
        del block, query, key, value, projected_qkv
    elif local_backend in {"cueq", "two-pass"}:
        import math

        lengths = (mask_transposed > 0.5).sum(
            dim=-1, dtype=torch.int32
        ).unsqueeze(0).contiguous()
        if local_backend == "two-pass":
            from opendde_kernel.ops.two_pass_attention import (
                two_pass_attention_split,
                two_pass_attention_training,
            )

            if explicit_inference_enabled():
                attention_output = two_pass_attention_split(
                    query.contiguous(),
                    key.contiguous(),
                    value.contiguous(),
                    full_bias,
                    lengths,
                    query_scale=1.0 / math.sqrt(head_dim),
                    block_n=int(
                        os.environ.get("LIFERNEL_RESEARCH_TRITON_BLOCK_N", "32")
                    ),
                )
            else:
                attention_output = two_pass_attention_training(
                    query.contiguous(),
                    key.contiguous(),
                    value.contiguous(),
                    full_bias,
                    lengths,
                    query_scale=1.0 / math.sqrt(head_dim),
                )
        else:
            from cuequivariance_ops_torch import triangle_attention

            attention_output = triangle_attention(
                query.permute(0, 1, 3, 2, 4).contiguous(),
                key.permute(0, 1, 3, 2, 4).contiguous(),
                value.permute(0, 1, 3, 2, 4).contiguous(),
                full_bias.unsqueeze(1),
                mask=(mask_transposed > 0.5)[None, :, None, None, :],
                scale=1.0 / math.sqrt(head_dim),
                return_aux=False,
            ).permute(0, 1, 3, 2, 4).contiguous()
        del query, key, value, projected_qkv, lengths
    else:
        if (
            exact_attention_core_bf16 is None
            or query_core is None
            or exact_schedule is None
        ):
            raise RuntimeError("exact-cuda dispatch reached an incomplete state")
        key_core = key.squeeze(0).permute(0, 2, 1, 3).contiguous()
        value_core = value.squeeze(0).permute(0, 2, 1, 3).contiguous()
        mask_bias = (inf * (mask_transposed - 1))[:, None, None, :]
        attention_output = exact_attention_core_bf16(
            query_core,
            key_core.transpose(-1, -2),
            mask_bias,
            full_bias,
            value_core,
            library_path=exact_library_path,
            schedule=exact_schedule,
        ).permute(0, 2, 1, 3).unsqueeze(0)
    if local_backend in {"exact-cuda", "two-pass"}:
        gate_logits = _linear_preserving_public_segments(
            normalized,
            weights.gate_weight,
            shard,
            starting=False,
        )
        update = attention_output.squeeze(0).reshape(
            shard.local_size, shard.global_size, projected
        ) * torch.sigmoid(gate_logits)
        update = _linear_preserving_public_segments(
            update,
            weights.output_weight,
            shard,
            starting=False,
        )
    else:
        update = fused_gated_linear(
            normalized,
            weights.gate_weight,
            attention_output.squeeze(0).reshape(
                shard.local_size, shard.global_size, projected
            ),
        )
        update = _linear(update, weights.output_weight)
    return update.transpose(-3, -2).contiguous()


def bioir_distributed_triangle_attention_starting_update_exact(
    x_local,
    mask_local,
    weights,
    execution: ExecutionContext,
    *,
    eps: float = 1e-5,
    inf: float = 1e9,
    mask_is_left_aligned: bool = True,
    exact_library_path=None,
    exact_metadata_library_path=None,
    _inside_training_bridge: bool = False,
):
    """Run an exact-core starting update after gathering the K/V axis.

    This is an explicit inference research path.  Each rank retains only its
    local query slab, gathers the global K/V axis once, and invokes the same
    conservative numerical-family dispatcher as the exact ending path.  An
    uneven padded gather changes the public GEMM geometry, so it is rejected
    until an exact variable-size collective/layout contract is implemented.
    """

    import math
    import os

    import torch
    import torch.distributed as dist

    from opendde_kernel.execution_mode import explicit_inference_enabled
    from opendde_kernel.ops.exact_attention import (
        UnsupportedExactAttentionFamily,
        cached_exact_attention_schedule,
        exact_attention_core_bf16,
        select_exact_attention_schedule_for_contiguous_geometry,
    )
    from opendde_kernel.reference.triangle_multiplication import _layer_norm

    if execution.parallel_mode is not OperatorParallelMode.RING:
        raise ValueError("distributed starting update requires a CP execution context")
    if not mask_is_left_aligned:
        raise ValueError("exact distributed starting update requires prefix masks")
    shard = execution.shard_spec
    if shard is None:
        raise ValueError("distributed starting update requires a pair shard")
    if (
        x_local.ndim != 3
        or x_local.shape[0] != shard.global_size
        or x_local.shape[1] != shard.local_size
    ):
        raise ValueError("starting update expects an unbatched [N,N_local,C] shard")
    # The custom training autograd bridge calls this function to obtain its
    # exact forward while retaining parameter objects for the later replay.
    # Bypass only the recursive bridge dispatch for that internal call.
    if not _inside_training_bridge and not explicit_inference_enabled() and (
        x_local.requires_grad
        or any(
            getattr(getattr(weights, name), "requires_grad", False)
            for name in (
                "norm_weight",
                "norm_bias",
                "triangle_bias_weight",
                "q_weight",
                "k_weight",
                "v_weight",
                "output_weight",
                "gate_weight",
            )
        )
    ):
        return _training_ring_attention_update(
            x_local,
            mask_local,
            weights,
            execution,
            starting=True,
            eps=eps,
            inf=inf,
        )
    if exact_library_path is None or exact_metadata_library_path is None:
        raise ValueError("exact distributed starting requires both operator libraries")
    if mask_local is None:
        mask_local = x_local.new_ones(x_local.shape[:-1])
    if mask_local.shape != x_local.shape[:-1]:
        raise ValueError("local mask must match x_local without channels")

    no_heads = int(weights.triangle_bias_weight.shape[0])
    projected = int(weights.q_weight.shape[0])
    if projected % no_heads:
        raise ValueError("projected channels must divide evenly across heads")
    head_dim = projected // no_heads
    if x_local.dtype != torch.bfloat16 or head_dim != 32:
        raise UnsupportedExactAttentionFamily(
            "exact gathered starting currently requires BF16 D32"
        )
    if shard.global_size > 2048:
        raise UnsupportedExactAttentionFamily(
            "exact gathered starting currently supports N <= 2048"
        )
    world_size = shard.world_size
    rank = shard.rank
    if world_size != 1:
        world_size = dist.get_world_size(group=execution.process_group)
        rank = dist.get_rank(group=execution.process_group)
    if world_size != shard.world_size or rank != shard.rank:
        raise ValueError("execution group and pair shard rank metadata must match")

    schedule_was_cached, exact_schedule = cached_exact_attention_schedule(
        metadata_library_path=exact_metadata_library_path,
        device=x_local.device,
        dtype=x_local.dtype,
        batches=shard.global_size * no_heads,
        keys=shard.global_size,
        queries=shard.local_size,
        head_dim=head_dim,
    )
    if schedule_was_cached and exact_schedule is None:
        raise UnsupportedExactAttentionFamily(
            "gathered starting has no exact core for this cuBLASLt family"
        )
    defer_schedule_probe = False
    if not schedule_was_cached:
        try:
            exact_schedule = select_exact_attention_schedule_for_contiguous_geometry(
                x_local,
                metadata_library_path=exact_metadata_library_path,
                batches=shard.global_size * no_heads,
                keys=shard.global_size,
                queries=shard.local_size,
                head_dim=head_dim,
            )
        except AttributeError as error:
            # Early exact-metadata artifacts predate the allocation-free
            # geometry query. They still expose query_spec, so defer probing
            # until the already-required gathered V tensor exists.
            if "query_contiguous_spec" not in str(error):
                raise
            defer_schedule_probe = True
        if exact_schedule is None and not defer_schedule_probe:
            raise UnsupportedExactAttentionFamily(
                "gathered starting has no exact core for this cuBLASLt family"
            )

    normalized = _layer_norm(
        x_local, weights.norm_weight, weights.norm_bias, eps
    )

    def project(weight):
        value = _linear_preserving_public_segments(
            normalized,
            weight,
            shard,
            starting=True,
        )
        return value.view(*value.shape[:-1], no_heads, head_dim).unsqueeze(0)

    query = project(weights.q_weight)
    query_core = query.squeeze(0).permute(0, 2, 1, 3).contiguous()
    query_core /= math.sqrt(head_dim)
    key = project(weights.k_weight)
    value = project(weights.v_weight)
    prepack_key_value = os.environ.get("LIFERNEL_EXACT_STARTING_PREPACK_KV", "1") != "0"
    if prepack_key_value:
        # Move the local 1/P slabs into the core's BHQD layout before the
        # collective. The gathered result is already the final packed layout,
        # avoiding two full-size post-gather permute/copies.
        key_local_core = key.squeeze(0).permute(0, 2, 1, 3).contiguous()
        del key
        key_core = _all_gather_ragged_dim(
            key_local_core,
            -2,
            shard,
            execution.process_group,
        )
        del key_local_core
        value_local_core = value.squeeze(0).permute(0, 2, 1, 3).contiguous()
        del value
        value_core = _all_gather_ragged_dim(
            value_local_core,
            -2,
            shard,
            execution.process_group,
        )
        del value_local_core
    else:
        full_key = _all_gather_ragged_dim(
            key,
            -3,
            shard,
            execution.process_group,
        )
        full_value = _all_gather_ragged_dim(
            value,
            -3,
            shard,
            execution.process_group,
        )
        key_core = full_key.squeeze(0).permute(0, 2, 1, 3).contiguous()
        value_core = full_value.squeeze(0).permute(0, 2, 1, 3).contiguous()
    if defer_schedule_probe:
        from opendde_kernel.ops.exact_attention import select_exact_attention_schedule

        exact_schedule = select_exact_attention_schedule(
            query_core,
            value_core,
            metadata_library_path=exact_metadata_library_path,
        )
        if exact_schedule is None:
            raise UnsupportedExactAttentionFamily(
                "gathered starting has no exact core for this cuBLASLt family"
            )
    full_mask = _all_gather_ragged_dim(
        mask_local.unsqueeze(0),
        -1,
        shard,
        execution.process_group,
    )
    pair_bias = _linear_preserving_public_segments(
        normalized,
        weights.triangle_bias_weight,
        shard,
        starting=True,
    )
    pair_bias = pair_bias.permute(2, 0, 1).unsqueeze(0)
    full_bias = _all_to_all_compact_local_bias_rows(
        pair_bias, shard, execution.process_group
    )
    mask_bias = (inf * (full_mask.squeeze(0) - 1))[:, None, None, :]
    attention_output = exact_attention_core_bf16(
        query_core,
        key_core.transpose(-1, -2),
        mask_bias,
        full_bias,
        value_core,
        library_path=exact_library_path,
        schedule=exact_schedule,
    ).permute(0, 2, 1, 3).unsqueeze(0)
    gate_logits = _linear_preserving_public_segments(
        normalized,
        weights.gate_weight,
        shard,
        starting=True,
    )
    update = attention_output.squeeze(0).reshape(
        shard.global_size, shard.local_size, projected
    ) * torch.sigmoid(gate_logits)
    return _linear_preserving_public_segments(
        update,
        weights.output_weight,
        shard,
        starting=True,
    )


def bioir_ring_triangle_attention_update(
    x_local,
    mask_local,
    weights,
    execution: ExecutionContext,
    *,
    eps: float = 1e-5,
    inf: float = 1e9,
    mask_is_left_aligned: bool = True,
):
    """Run a complete unbatched starting-node update on a 1xP pair shard.

    This first integration boundary deliberately accepts caller-owned weights
    rather than an OpenDDE module.  Model adapters map their modules here, so
    the Ring and BioIR dependency remain outside model source code.
    """

    import os

    import torch

    from opendde_kernel.execution_mode import explicit_inference_enabled
    from opendde_kernel.reference.triangle_multiplication import _layer_norm, _linear

    if not explicit_inference_enabled() and (
            x_local.requires_grad
            or any(
                getattr(getattr(weights, name), "requires_grad", False)
                for name in (
                    "norm_weight",
                    "norm_bias",
                    "triangle_bias_weight",
                    "q_weight",
                    "k_weight",
                    "v_weight",
                    "output_weight",
                    "gate_weight",
                )
            )
    ):
        return _training_ring_attention_update(
            x_local,
            mask_local,
            weights,
            execution,
            starting=True,
            eps=eps,
            inf=inf,
        )
    shard = execution.shard_spec
    if shard is None:
        raise ValueError("Ring update requires a pair shard")
    if x_local.ndim != 3:
        raise ValueError("first BioIR Ring update supports unbatched [N,N_local,C]")
    if x_local.shape[-3] != shard.global_size:
        raise ValueError("the source-row axis must retain the global N")
    if x_local.shape[-2] != shard.local_size:
        raise ValueError("the local pair axis does not match the shard")
    if mask_local is None:
        mask_local = x_local.new_ones(x_local.shape[:-1])
    if mask_local.shape != x_local.shape[:-1]:
        raise ValueError("local mask must match x_local without channels")

    no_heads = int(weights.triangle_bias_weight.shape[0])
    projected = int(weights.q_weight.shape[0])
    if projected % no_heads:
        raise ValueError("projected channels must divide evenly across heads")
    head_dim = projected // no_heads

    from opendde_kernel.distributed.streamed_ring_update import projection_rows as choose_projection_rows
    projection_rows = choose_projection_rows(x_local,shape=(shard.global_size,shard.padded_local_size,x_local.shape[2]))
    if (projection_rows > 0 and x_local.shape[0] > projection_rows
            and not torch.is_grad_enabled() and x_local.is_cuda
            and not torch.cuda.is_current_stream_capturing()):
        from opendde_kernel.distributed.streamed_ring_update import update
        return update(x_local,mask_local,weights,execution,rows=projection_rows,
            eps=eps,core=bioir_ring_triangle_attention,
            mask_is_left_aligned=mask_is_left_aligned)

    normalized = _layer_norm(
        x_local, weights.norm_weight, weights.norm_bias, eps
    )
    debug_finite = os.environ.get("LIFERNEL_DEBUG_FINITE") == "1"
    def check_finite(label, tensor):
        if debug_finite and not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(
                f"starting update {label} is non-finite: "
                f"count={int((~torch.isfinite(tensor)).sum())}"
            )

    check_finite("normalized", normalized)

    def project(weight):
        value = _linear(normalized, weight)
        value = value.view(*value.shape[:-1], no_heads, head_dim)
        return value.unsqueeze(0)

    from opendde_kernel.ops.head_major_projection import (
        direct_bioir_qkv_usable,
        project_bioir_qkv,
    )

    normalized_bytes = normalized.numel() * normalized.element_size()
    projection_stream_threshold = int(
        os.environ.get(
            "LIFERNEL_STARTING_PROJECTION_STREAM_THRESHOLD_BYTES",
            str(2 * 1024**3),
        )
    )
    if projection_stream_threshold < 0:
        raise ValueError(
            "LIFERNEL_STARTING_PROJECTION_STREAM_THRESHOLD_BYTES must be "
            "non-negative"
        )
    release_kv_after_attention = (
        projection_stream_threshold > 0
        and normalized_bytes >= projection_stream_threshold
        and not torch.is_grad_enabled()
    )
    if direct_bioir_qkv_usable() and not release_kv_after_attention:
        projected_qkv = project_bioir_qkv(
            normalized, weights, heads=no_heads, head_dim=head_dim
        )
        query, key, value = (
            item.unsqueeze(0) for item in projected_qkv.unbind(0)
        )
    else:
        projected_qkv = None
        query = project(weights.q_weight)
        key = project(weights.k_weight)
        value = project(weights.v_weight)
    pair_bias_source = _linear(
        normalized, weights.triangle_bias_weight
    ).permute(2, 0, 1).unsqueeze(0)
    ring = bioir_ring_triangle_attention(
        query,
        key,
        value,
        mask_local.unsqueeze(0),
        pair_bias_source,
        execution,
        mask_is_left_aligned=mask_is_left_aligned,
        inputs_are_bioir_canonical=True,
    )
    del query, key, value, projected_qkv
    check_finite("ring_output", ring.output)
    check_finite("ring_lse", ring.lse)

    update = ring.output.squeeze(0)
    inference_engine = os.environ.get(
        "LIFERNEL_INFERENCE_FORWARD_ENGINE", "bioir"
    ).strip().lower()
    if inference_engine == "two-pass":
        gate_logits = _linear(normalized, weights.gate_weight)
        update = update.reshape(*update.shape[:-2], projected)
        if not torch.is_grad_enabled() and not update.requires_grad:
            # Ring returns an update buffer owned by this call.  Forward-only
            # inference never needs its ungated contents, irrespective of
            # whether Q/K/V used fused or separate projection.  Reuse it for
            # the gated result instead of allocating another complete local
            # pair shard at the capacity boundary.
            gate_logits.sigmoid_()
            update.mul_(gate_logits)
            del gate_logits, normalized
        else:
            update = update * torch.sigmoid(gate_logits)
    else:
        from opendde_kernel.backends.bioir import fused_gated_linear

        update = fused_gated_linear(
            normalized,
            weights.gate_weight,
            update.reshape(*update.shape[:-2], projected),
        )
    check_finite("gated_output", update)
    update = _linear(update, weights.output_weight)
    check_finite("output_projection", update)
    return update


def _pad_dim(tensor, size: int, dim: int):
    if tensor.shape[dim] > size:
        raise ValueError("tensor is wider than the Ring padding width")
    if tensor.shape[dim] == size:
        return tensor.contiguous()
    shape = list(tensor.shape)
    shape[dim] = size
    padded = tensor.new_zeros(shape)
    index = [slice(None)] * tensor.ndim
    index[dim] = slice(0, tensor.shape[dim])
    padded[tuple(index)] = tensor
    return padded


def _global_peer(dist, group, group_rank: int) -> int:
    get_global_rank = getattr(dist, "get_global_rank", None)
    if get_global_rank is None:
        return group_rank
    return get_global_rank(group, group_rank)


def _ring_exchange_inplace_chunked(
    tensor,
    *,
    send_peer: int,
    recv_peer: int,
    group,
) -> None:
    """Rotate one contiguous payload without a second full-size allocation.

    The regular Ring path intentionally double-buffers the next payload so
    communication overlaps local attention.  At very large N that receive
    buffer, rather than the sharded attention computation, becomes the
    capacity limit.  This capacity route exchanges fixed-size flat chunks and
    overwrites a chunk only after its send has completed.  Peak staging memory
    is therefore bounded by ``LIFERNEL_RING_EXCHANGE_CHUNK_BYTES`` instead of
    the complete K/V tensor.
    """

    import os

    import torch.distributed as dist

    if not tensor.is_contiguous():
        raise ValueError("chunked in-place Ring payload must be contiguous")
    flat = tensor.view(-1)
    if flat.numel() == 0:
        return
    chunk_bytes = max(
        tensor.element_size(),
        int(
            os.environ.get(
                "LIFERNEL_RING_EXCHANGE_CHUNK_BYTES",
                str(64 * 1024**2),
            )
        ),
    )
    chunk_elements = max(1, chunk_bytes // tensor.element_size())
    for offset in range(0, flat.numel(), chunk_elements):
        count = min(chunk_elements, flat.numel() - offset)
        sending = flat.narrow(0, offset, count)
        receiving = sending.new_empty(count)
        works = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, sending, send_peer, group, 0),
                dist.P2POp(dist.irecv, receiving, recv_peer, group, 0),
            ]
        )
        for work in works:
            work.wait()
        sending.copy_(receiving)


def _all_gather_dim(tensor, dim: int, group):
    """Gather equal padded slabs along an arbitrary tensor dimension."""

    import torch
    import torch.distributed as dist

    world_size = dist.get_world_size(group=group)
    parts = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(parts, tensor, group=group)
    return torch.cat(parts, dim=dim)


def _all_gather_ragged_dim(
    tensor,
    dim: int,
    shard: PairShardSpec,
    group,
):
    """Gather uneven CP slabs through equal-width NCCL payloads."""

    import torch
    import torch.distributed as dist

    normalized_dim = dim if dim >= 0 else tensor.ndim + dim
    if tensor.shape[normalized_dim] != shard.local_size:
        raise ValueError("ragged gather input width does not match the local shard")
    # P=1 is already the complete, compact tensor.  Entering NCCL here used to
    # allocate an equally large receive buffer and a second cat output for no
    # communication at all.  Besides launch overhead, that transient copy is
    # material for the O(N^2) K/V, mask, and bias tensors used by exact
    # Triangle Attention.  Preserve the caller's tensor and storage exactly.
    if shard.world_size == 1:
        return tensor
    padded = _pad_dim(tensor, shard.padded_local_size, normalized_dim)
    parts = [torch.empty_like(padded) for _ in range(shard.world_size)]
    dist.all_gather(parts, padded, group=group)
    compact = []
    for origin, part in enumerate(parts):
        peer = shard.for_peer(origin)
        compact.append(part.narrow(normalized_dim, 0, peer.local_size))
    return torch.cat(compact, dim=normalized_dim)


def _start_all_gather_dim(tensor, dim: int, group) -> _PendingGather:
    """Queue an equal-size gather without synchronizing the caller stream."""

    import torch
    import torch.distributed as dist

    world_size = dist.get_world_size(group=group)
    parts = [torch.empty_like(tensor) for _ in range(world_size)]
    work = dist.all_gather(parts, tensor, group=group, async_op=True)
    return _PendingGather(source=tensor, parts=parts, work=work, dim=dim)


def _all_to_all_local_bias_rows(
    tensor,
    shard: PairShardSpec,
    group,
):
    """Route only each destination's query rows from every K-slab owner."""

    import torch
    import torch.distributed as dist

    world_size = dist.get_world_size(group=group)
    tile = shard.padded_local_size
    chunks = []
    for destination in range(world_size):
        peer = shard.for_peer(destination)
        chunks.append(_pad_dim(tensor[..., peer.start : peer.stop, :], tile, -2))
    send = torch.stack(chunks, dim=0).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    batch, heads = tensor.shape[:2]
    return (
        received.permute(1, 2, 3, 0, 4)
        .contiguous()
        .view(batch, heads, tile, world_size * tile)
    )


def _all_to_all_compact_local_bias_rows(
    tensor,
    shard: PairShardSpec,
    group,
):
    """Route uneven query/key slabs and remove communication padding."""

    import torch
    import torch.distributed as dist

    if shard.world_size == 1:
        return tensor
    world_size = dist.get_world_size(group=group)
    if world_size != shard.world_size:
        raise ValueError("execution group and pair shard world size must match")
    tile = shard.padded_local_size
    chunks = []
    for destination in range(world_size):
        peer = shard.for_peer(destination)
        chunk = tensor[..., peer.start : peer.stop, :]
        chunk = _pad_dim(chunk, tile, -2)
        chunks.append(_pad_dim(chunk, tile, -1))
    send = torch.stack(chunks, dim=0).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    compact = []
    for origin in range(world_size):
        peer = shard.for_peer(origin)
        compact.append(
            received[origin, ..., : shard.local_size, : peer.local_size]
        )
    return torch.cat(compact, dim=-1)


def _bioir_row_pipelined_gathered_attention(
    query,
    key,
    value,
    mask,
    pair_bias,
    shard: PairShardSpec,
    group,
    *,
    row_chunk_size: int,
) -> RingAttentionResult:
    """Overlap row-chunk K/V gathers with rectangular BioIR compute.

    The full-key gathered algorithm is retained for each independent triangle
    row, but only ``row_chunk_size`` rows are resident at once. While BioIR
    consumes one row chunk, NCCL gathers the next one. Pair bias is shared by
    all triangle rows and is therefore routed once outside the pipeline.
    """

    import torch

    from opendde_kernel.backends.bioir import (
        _bioir_rectangular_triangle_attention_block_canonical,
    )

    if row_chunk_size < 1:
        raise ValueError("LIFERNEL_BIOIR_ROW_PIPELINE_ROWS must be positive")
    rows = int(query.shape[1])
    local_queries = query[..., : shard.local_size, :, :]
    local_full_bias = _all_to_all_compact_local_bias_rows(
        pair_bias,
        shard,
        group,
    )[..., : shard.local_size, :]
    # Equal-size K/V gathers retain at most one padded key lane.  Match that
    # width after the compact all-to-all without ever padding a complete
    # N*N*H*D projected tensor.
    local_full_bias = _pad_dim(
        local_full_bias,
        shard.world_size * shard.padded_local_size,
        -1,
    )
    # Inference owns the projected Q buffer and consumes every independent
    # outer-row chunk exactly once.  Reuse that dead buffer for the final
    # output instead of requiring a second multi-GiB allocation at large N.
    # Training retains an independent tensor because autograd may save Q.
    output = (
        torch.empty_like(local_queries)
        if torch.is_grad_enabled()
        else local_queries
    )
    lse = torch.empty(
        *local_queries.shape[:-1],
        1,
        dtype=torch.float32,
        device=query.device,
    )

    def start(begin: int, stop: int):
        # Uneven CP shards differ by at most one key lane.  Padding the full
        # projected K/V before entering this pipeline costs 3.65 GiB at the
        # P4/N2000 structural-token shape.  Pad only the current independent
        # row chunk so NCCL still sees equal peer payloads.
        key_chunk = _pad_dim(
            key[:, begin:stop], shard.padded_local_size, -3
        )
        value_chunk = _pad_dim(
            value[:, begin:stop], shard.padded_local_size, -3
        )
        packed_kv = torch.stack(
            (
                key_chunk,
                value_chunk,
            ),
            dim=0,
        )
        mask_chunk = _pad_dim(
            mask[:, begin:stop].contiguous(),
            shard.padded_local_size,
            -1,
        )
        return (
            _start_all_gather_dim(packed_kv, -3, group),
            _start_all_gather_dim(mask_chunk, -1, group),
        )

    begin = 0
    stop = min(rows, row_chunk_size)
    pending = start(begin, stop)
    while begin < rows:
        full_kv = pending[0].finish()
        full_key, full_value = full_kv[0], full_kv[1]
        full_mask = pending[1].finish()
        next_begin = stop
        next_stop = min(rows, next_begin + row_chunk_size)
        next_pending = (
            None if next_begin >= rows else start(next_begin, next_stop)
        )
        block = _bioir_rectangular_triangle_attention_block_canonical(
            local_queries[:, begin:stop].contiguous(),
            full_key,
            full_value,
            full_mask,
            local_full_bias,
        )
        output[:, begin:stop].copy_(block.output)
        lse[:, begin:stop].copy_(block.lse)
        del block, full_kv, full_key, full_value, full_mask
        begin, stop, pending = next_begin, next_stop, next_pending
    return RingAttentionResult(output=output, lse=lse)


def bioir_ring_triangle_attention(
    query_local,
    key_local,
    value_local,
    mask_source_local,
    pair_bias_source_local,
    execution: ExecutionContext,
    *,
    mask_is_left_aligned: bool,
    inputs_are_bioir_canonical: bool = False,
    preserve_pair_bias: bool = False,
) -> RingAttentionResult:
    """Compute one starting-node Triangle Attention core with a 1xP Ring.

    Tensor contracts:

    * Q/K/V use OpenDDE-Kernel layout ``[B,I,H,J,D]`` by default.  The complete
      update passes ``[B,I,J,H,D]`` directly to avoid a duplicate QKV layout.
    * Q owns the caller rank's contiguous query shard.
    * K/V own the caller rank's contiguous key shard.
    * mask is ``[B,I,K_local]``.
    * pair bias source is ``[B,H,Q_global,K_local]``.  Keeping all query rows
      at the key owner lets the payload rotate once; each destination selects
      only its local query rows without gathering an N x N bias tensor.

    Communication is launched before local compute at every step.  BioIR owns
    only the local forward kernel; OpenDDE-Kernel owns process groups, the Ring, and
    online-softmax composition.  The fast merge follows Ring arrival order to
    avoid retaining P output blocks. Compatibility mode must use the unchanged
    Torch path when cross-P bitwise identity is required.
    """

    import os

    import torch
    import torch.distributed as dist

    from opendde_kernel.distributed.online_softmax import (
        merge_attention_output_lse,
        merge_attention_output_lse_compiled,
        merge_attention_output_lse_fp32_compiled,
        merge_attention_output_lse_inplace,
    )

    if execution.parallel_mode is not OperatorParallelMode.RING:
        raise ValueError("BioIR Ring attention requires a Ring execution context")
    if not mask_is_left_aligned:
        raise ValueError("BioIR Ring attention requires left-aligned prefix masks")
    group = execution.process_group
    shard = execution.shard_spec
    if shard is None:
        raise ValueError("Ring execution context has no pair shard")
    world_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)
    debug_finite = os.environ.get("LIFERNEL_DEBUG_FINITE") == "1"
    merge_mode = os.environ.get("LIFERNEL_RING_MERGE", "compiled").strip().lower()
    distribution_mode = os.environ.get(
        "LIFERNEL_BIOIR_DISTRIBUTION", "ring"
    ).strip().lower()
    local_engine = os.environ.get(
        "LIFERNEL_INFERENCE_FORWARD_ENGINE", "bioir"
    ).strip().lower()
    if local_engine not in {"bioir", "cueq", "two-pass"}:
        raise ValueError(
            "LIFERNEL_INFERENCE_FORWARD_ENGINE must be 'bioir', 'cueq', or "
            "'two-pass' "
            f"for Ring inference; got {local_engine!r}"
        )
    if distribution_mode not in {"ring", "gathered", "gathered-row-pipeline"}:
        raise ValueError(
            "LIFERNEL_BIOIR_DISTRIBUTION must be 'ring', 'gathered', or "
            "'gathered-row-pipeline'; "
            f"got {distribution_mode!r}"
        )
    if merge_mode not in {
        "eager",
        "compiled",
        "compiled-fp32",
        "compiled-inplace",
    }:
        raise ValueError(
            "LIFERNEL_RING_MERGE must be 'eager', 'compiled', "
            "'compiled-fp32', or 'compiled-inplace'; "
            f"got {merge_mode!r}"
        )
    if world_size != shard.world_size or rank != shard.rank:
        raise ValueError("execution shard does not match the process group")
    sequence_dim = -3 if inputs_are_bioir_canonical else -2
    if query_local.shape[sequence_dim] != shard.local_size:
        raise ValueError("local query width does not match the shard specification")
    if key_local.shape != value_local.shape:
        raise ValueError("local K/V tensors must have identical shapes")
    if key_local.shape[sequence_dim] != shard.local_size:
        raise ValueError("local key width does not match the shard specification")
    if mask_source_local.shape[-1] != shard.local_size:
        raise ValueError("local mask width does not match the shard specification")
    if pair_bias_source_local.shape[-2] != shard.global_size:
        raise ValueError("pair bias must retain the complete global query axis")
    if pair_bias_source_local.shape[-1] != shard.local_size:
        raise ValueError("local pair-bias key width does not match the shard")

    # BioIR CuTeDSL currently requires square Q/K/V widths. Uneven arbitrary-P
    # shards therefore use one uniform ceil(N/P) tile with invalid lanes masked
    # out. Compute remains O(N^2/P) per rank; only the final partial tile pads.
    tile = shard.padded_local_size
    # Convert once at the Ring boundary. Re-transposing/copying every block
    # erased the expected compute saving at medium N.
    if inputs_are_bioir_canonical:
        query_canonical = query_local.contiguous()
        key_canonical = key_local.contiguous()
        value_canonical = value_local.contiguous()
    else:
        query_canonical = query_local.transpose(-2, -3).contiguous()
        key_canonical = key_local.transpose(-2, -3).contiguous()
        value_canonical = value_local.transpose(-2, -3).contiguous()
    projection_bytes = query_canonical.numel() * query_canonical.element_size()
    auto_pipeline_threshold = int(
        os.environ.get(
            "LIFERNEL_AUTO_ROW_PIPELINE_THRESHOLD_BYTES",
            str(2 * 1024**3),
        )
    )
    if auto_pipeline_threshold < 0:
        raise ValueError(
            "LIFERNEL_AUTO_ROW_PIPELINE_THRESHOLD_BYTES must be non-negative"
        )
    if (
        distribution_mode == "ring"
        and auto_pipeline_threshold > 0
        and projection_bytes >= auto_pipeline_threshold
        and not torch.is_grad_enabled()
    ):
        # A full per-step Ring output is as large as Q.  At the expanded
        # P2/N1800 structural shape that extra 5.9-GiB allocation is the only
        # remaining capacity failure after streaming the ending projections.
        # P4/N2000 has a 3.65-GiB local Q buffer, so the former 4-GiB gate
        # missed the same failure by construction; enter the reuse pipeline
        # once a local projection is at least 2 GiB.
        # The already-qualified row pipeline consumes Q once and reuses that
        # dead buffer for output, while gathering K/V a bounded row chunk at a
        # time.  Keep ordinary Ring scheduling for smaller cells.
        distribution_mode = "gathered-row-pipeline"
        local_engine = "bioir"
    if distribution_mode == "gathered-row-pipeline":
        if local_engine != "bioir":
            raise ValueError(
                "the gathered-row-pipeline research route currently requires "
                "the BioIR local kernel"
            )
        row_chunk_size = int(
            os.environ.get("LIFERNEL_BIOIR_ROW_PIPELINE_ROWS", "256")
        )
        result = _bioir_row_pipelined_gathered_attention(
            query_canonical,
            key_canonical,
            value_canonical,
            mask_source_local,
            pair_bias_source_local,
            shard,
            group,
            row_chunk_size=row_chunk_size,
        )
        output, lse = result.output, result.lse
        if not inputs_are_bioir_canonical:
            output = output.transpose(-2, -3).contiguous()
            lse = lse.transpose(-2, -3).contiguous()
        return RingAttentionResult(output=output, lse=lse)

    query_padded = _pad_dim(query_canonical, tile, -3)
    current_key = _pad_dim(key_canonical, tile, -3)
    current_value = _pad_dim(value_canonical, tile, -3)
    current_mask = _pad_dim(mask_source_local, tile, -1)
    current_bias = _pad_dim(pair_bias_source_local, tile, -1)

    if distribution_mode == "gathered":
        # Research candidate: one optimized rectangular local kernel removes
        # P-dependent online merges and the low-throughput square local tile.
        # It deliberately remains opt-in because full K/V residency trades
        # capacity for speed.  The unchanged Ring remains the default.
        if local_engine != "bioir":
            raise ValueError(
                "the gathered research route currently requires the BioIR "
                "rectangular local kernel"
            )
        from opendde_kernel.backends.bioir import (
            _bioir_rectangular_triangle_attention_block_canonical,
        )

        full_key = _all_gather_dim(current_key, -3, group)
        full_value = _all_gather_dim(current_value, -3, group)
        full_mask = _all_gather_dim(current_mask, -1, group)
        local_full_bias = _all_to_all_local_bias_rows(current_bias, shard, group)
        query_unpadded = query_canonical[..., : shard.local_size, :, :]
        local_full_bias = local_full_bias[..., : shard.local_size, :]
        block = _bioir_rectangular_triangle_attention_block_canonical(
            query_unpadded,
            full_key,
            full_value,
            full_mask,
            local_full_bias,
        )
        output = block.output
        lse = block.lse
        if not inputs_are_bioir_canonical:
            output = output.transpose(-2, -3).contiguous()
            lse = lse.transpose(-2, -3).contiguous()
        return RingAttentionResult(output=output, lse=lse)

    if debug_finite:
        lengths = (current_mask > 0.5).sum(dim=-1)
        print(
            "OpenDDE-Kernel Ring input: "
            f"rank={rank}, q={tuple(query_padded.shape)}, "
            f"q_finite={bool(torch.isfinite(query_padded).all())}, "
            f"k_finite={bool(torch.isfinite(current_key).all())}, "
            f"v_finite={bool(torch.isfinite(current_value).all())}, "
            f"bias_finite={bool(torch.isfinite(current_bias).all())}, "
            f"kv_lengths=[{int(lengths.min())},{int(lengths.max())}]",
            flush=True,
        )
    output = None
    lse = None

    send_peer = _global_peer(dist, group, (rank - 1) % world_size)
    recv_peer = _global_peer(dist, group, (rank + 1) % world_size)
    low_memory_setting = os.environ.get(
        "LIFERNEL_RING_LOW_MEMORY", "auto"
    ).strip().lower()
    if low_memory_setting not in {"0", "1", "auto"}:
        raise ValueError("LIFERNEL_RING_LOW_MEMORY must be '0', '1', or 'auto'")
    low_memory_ring = low_memory_setting == "1" or (
        low_memory_setting == "auto"
        and shard.global_size
        >= int(os.environ.get("LIFERNEL_RING_LOW_MEMORY_MIN_N", "1800"))
    )
    if low_memory_ring:
        # ``_pad_dim`` can return the caller-owned mask unchanged.  Unlike the
        # projected K/V and bias, that mask is reused by later model modules,
        # so give only this small payload private mutable storage.
        current_mask = current_mask.clone()

    for step in range(world_size):
        works = None
        next_payload = None
        if step + 1 < world_size and not low_memory_ring:
            next_key = current_key.new_empty(current_key.shape)
            next_value = current_value.new_empty(current_value.shape)
            next_mask = current_mask.new_empty(current_mask.shape)
            next_bias = current_bias.new_empty(current_bias.shape)
            operations = []
            for tag, sending, receiving in (
                (0, current_key, next_key),
                (1, current_value, next_value),
                (2, current_mask, next_mask),
                (3, current_bias, next_bias),
            ):
                operations.extend(
                    (
                        dist.P2POp(dist.isend, sending, send_peer, group, tag),
                        dist.P2POp(dist.irecv, receiving, recv_peer, group, tag),
                    )
                )
            works = dist.batch_isend_irecv(operations)
            next_payload = (next_key, next_value, next_mask, next_bias)

        query_slice = slice(shard.start, shard.stop)
        local_bias = _pad_dim(current_bias[..., query_slice, :], tile, -2)
        if local_engine == "two-pass":
            import math

            from opendde_kernel.ops.two_pass_attention import two_pass_attention_split

            lengths = (current_mask > 0.5).sum(
                dim=-1, dtype=torch.int32
            ).contiguous()
            # The structural-token refiner can nearly double the residue-token
            # width.  At P=2 a single full-outer two-pass call then retains an
            # output-sized buffer plus O(I*Q*H) FP32 max/sum state.  The rows in
            # the outer I axis are independent, so stream that axis into a
            # preallocated output/LSE pair once the local output exceeds the
            # capacity threshold.  This preserves the per-row arithmetic and
            # rank merge order while bounding the temporary stats workspace.
            output_bytes = query_padded.numel() * query_padded.element_size()
            outer_chunk = int(os.environ.get("LIFERNEL_RING_OUTER_CHUNK", "128"))
            chunk_threshold = int(
                os.environ.get(
                    "LIFERNEL_RING_OUTER_CHUNK_THRESHOLD_BYTES",
                    str(2 * 1024**3),
                )
            )
            use_outer_chunks = (
                output_bytes >= chunk_threshold
                and outer_chunk > 0
                and query_padded.shape[1] > outer_chunk
                and not torch.is_grad_enabled()
            )
            common_kwargs = dict(
                query_scale=1.0 / math.sqrt(query_padded.shape[-1]),
                block_n=int(
                    os.environ.get("LIFERNEL_RESEARCH_TRITON_BLOCK_N", "32")
                ),
                return_lse=True,
            )
            if use_outer_chunks:
                block_output = torch.empty_like(query_padded)
                block_lse = torch.empty(
                    (*query_padded.shape[:-1], 1),
                    device=query_padded.device,
                    dtype=torch.float32,
                )
                bias_contiguous = local_bias.contiguous()
                for outer_begin in range(0, query_padded.shape[1], outer_chunk):
                    outer_end = min(
                        outer_begin + outer_chunk, query_padded.shape[1]
                    )
                    chunk_output, chunk_lse = two_pass_attention_split(
                        query_padded[:, outer_begin:outer_end],
                        current_key[:, outer_begin:outer_end],
                        current_value[:, outer_begin:outer_end],
                        bias_contiguous,
                        lengths[:, outer_begin:outer_end],
                        **common_kwargs,
                    )
                    block_output[:, outer_begin:outer_end].copy_(chunk_output)
                    block_lse[:, outer_begin:outer_end].copy_(chunk_lse)
                    del chunk_output, chunk_lse
            else:
                block_output, block_lse = two_pass_attention_split(
                    query_padded,
                    current_key,
                    current_value,
                    local_bias.contiguous(),
                    lengths,
                    **common_kwargs,
                )
            block = RingAttentionResult(output=block_output, lse=block_lse)
        elif local_engine == "cueq":
            import math

            from cuequivariance_ops_torch import triangle_attention

            # cuEq's public layout is [B,I,H,Q,D], whereas the Ring boundary
            # deliberately keeps BioIR canonical [B,I,Q,H,D].  Request the
            # normalization auxiliary so OpenDDE-Kernel can merge independently
            # normalized K shards without changing the CP orchestration.
            cueq_output, cueq_lse, _ = triangle_attention(
                query_padded.permute(0, 1, 3, 2, 4).contiguous(),
                current_key.permute(0, 1, 3, 2, 4).contiguous(),
                current_value.permute(0, 1, 3, 2, 4).contiguous(),
                local_bias.unsqueeze(1).contiguous(),
                mask=(current_mask > 0.5)[:, :, None, None, :],
                scale=1.0 / math.sqrt(query_padded.shape[-1]),
                return_aux=True,
            )
            block = RingAttentionResult(
                output=cueq_output.permute(0, 1, 3, 2, 4).contiguous(),
                # Ring merge keeps a singleton value axis so its weights
                # broadcast over D exactly like BioIR/two-pass auxiliaries.
                lse=cueq_lse.permute(0, 1, 3, 2).unsqueeze(-1).contiguous(),
            )
        else:
            from opendde_kernel.backends.bioir import (
                _bioir_triangle_attention_block_canonical,
            )

            block = _bioir_triangle_attention_block_canonical(
                query_padded,
                current_key,
                current_value,
                current_mask,
                local_bias,
            )
        if debug_finite and (
            not bool(torch.isfinite(block.output).all())
            or not bool(torch.isfinite(block.lse).all())
        ):
            raise RuntimeError(
                "BioIR local block returned non-finite state: "
                f"rank={rank}, step={step}, "
                f"output_nonfinite={int((~torch.isfinite(block.output)).sum())}, "
                f"lse_nonfinite={int((~torch.isfinite(block.lse)).sum())}"
            )
        if output is None:
            output, lse = block.output, block.lse
        else:
            # Neither implementation is a promoted compatibility path.  The
            # compiled form is the less memory-intensive fast candidate; eager
            # remains an explicit diagnostic until a purpose-built CUDA merge
            # replaces both choices.
            # The out-of-place compiled merge returns another output-sized
            # BF16 tensor.  Structural-token expansion can make that single
            # allocation several GiB even though the resident Ring state
            # itself fits.  Merge independent outer rows in bounded chunks,
            # then copy each fresh (non-aliasing) compiled result back outside
            # the graph.  This retains the reproducible read-only compiled
            # expression while avoiding the unsafe full-size allocation.
            merge_chunk = int(
                os.environ.get("LIFERNEL_RING_MERGE_OUTER_CHUNK", "64")
            )
            merge_chunk_threshold = int(
                os.environ.get(
                    "LIFERNEL_RING_MERGE_CHUNK_THRESHOLD_BYTES",
                    str(2 * 1024**3),
                )
            )
            chunk_compiled_merge = (
                not debug_finite
                and merge_mode == "compiled"
                and not torch.is_grad_enabled()
                and merge_chunk > 0
                and output.shape[1] > merge_chunk
                and output.numel() * output.element_size()
                >= merge_chunk_threshold
            )
            if chunk_compiled_merge:
                for outer_begin in range(0, output.shape[1], merge_chunk):
                    outer_end = min(outer_begin + merge_chunk, output.shape[1])
                    merged_output, merged_lse = merge_attention_output_lse_compiled(
                        output[:, outer_begin:outer_end],
                        lse[:, outer_begin:outer_end],
                        block.output[:, outer_begin:outer_end],
                        block.lse[:, outer_begin:outer_end],
                    )
                    output[:, outer_begin:outer_end].copy_(merged_output)
                    lse[:, outer_begin:outer_end].copy_(merged_lse)
                    del merged_output, merged_lse
            else:
                merge = merge_attention_output_lse
                if not debug_finite and merge_mode == "compiled":
                    merge = merge_attention_output_lse_compiled
                elif not debug_finite and merge_mode == "compiled-fp32":
                    merge = merge_attention_output_lse_fp32_compiled
                elif not debug_finite and merge_mode == "compiled-inplace":
                    merge = merge_attention_output_lse_inplace
                output, lse = merge(output, lse, block.output, block.lse)
            if debug_finite and (
                not bool(torch.isfinite(output).all())
                or not bool(torch.isfinite(lse).all())
            ):
                raise RuntimeError(
                    "OpenDDE-Kernel Ring merge returned non-finite state: "
                    f"rank={rank}, step={step}, "
                    f"output_nonfinite={int((~torch.isfinite(output)).sum())}, "
                    f"lse_nonfinite={int((~torch.isfinite(lse)).sum())}, "
                    f"left_lse_range=[{float(block.lse.min())},{float(block.lse.max())}]"
                )

        if works is not None:
            for work in works:
                work.wait()
            current_key, current_value, current_mask, current_bias = next_payload
        elif step + 1 < world_size:
            # Capacity path: local compute has finished consuming this peer's
            # payload, so rotate it in bounded chunks and reuse its storage.
            # All ranks exchange tensors in the same order.
            for tensor in (
                current_key,
                current_value,
                current_mask,
                current_bias,
            ):
                _ring_exchange_inplace_chunked(
                    tensor,
                    send_peer=send_peer,
                    recv_peer=recv_peer,
                    group=group,
                )

    if low_memory_ring and preserve_pair_bias and world_size > 1:
        # The in-place Ring has advanced the bias P-1 times. Complete its
        # rotation before a streamed caller reuses its original bias shard.
        # Ragged peers must all participate, even if padding made a private
        # bias buffer on some of them.
        _ring_exchange_inplace_chunked(
            current_bias, send_peer=send_peer, recv_peer=recv_peer, group=group,
        )

    output = output.to(dtype=query_padded.dtype)
    output = output[..., : shard.local_size, :, :]
    lse = lse[..., : shard.local_size, :, :]
    if not inputs_are_bioir_canonical:
        output = output.transpose(-2, -3)
        lse = lse.transpose(-2, -3)
    return RingAttentionResult(
        output=output,
        lse=lse,
    )
