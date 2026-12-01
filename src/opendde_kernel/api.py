"""Versioned functional facade for OpenDDE-Kernel operators.

PyTorch is imported only after an operator is called. Importing ``opendde_kernel``
therefore remains safe in CPU-only tooling and does not initialize CUDA.
"""

from __future__ import annotations

import os
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any

from opendde_kernel.capability import Capability
from opendde_kernel.parallel import ExecutionContext, OperatorParallelMode
from opendde_kernel.policy import Backend, ExecutionPolicy, NumericalMode

API_VERSION = 1

# A separate sigmoid result costs one more value-sized allocation and another
# full read/write pass.  The native fused forward/backward amortizes its custom
# launch once one local value tensor reaches this size; below it, retaining the
# public Torch expression is faster.  This is deliberately a byte boundary,
# not an N/P special case, so sharded and non-standard channel layouts make the
# same decision from their actual local work.
_TRAINING_SIGMOID_FUSION_MIN_BYTES = 64 * 1024**2

# Direct contraction-layout writes replace two value-sized layout copies in
# forward and their inverse traffic in backward.  Below this local byte count,
# the tiled transpose launch costs more than the traffic it removes.  As with
# the sigmoid boundary, use local bytes so the decision scales naturally with
# dtype, channel width and future sharding rather than naming an N or P.
_TRAINING_PACKED_GATE_MIN_BYTES = 16 * 1024**2

# Research-only inference cache used while the high-accuracy Triton candidate
# crosses the real OpenDDE E2E gate.  It is deliberately bounded and keyed by
# storage/version so model weight mutation cannot reuse stale packed values.
_RESEARCH_QKVG_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_RESEARCH_QKVG_CACHE_LIMIT = 256
_RESEARCH_TRIMUL_OUTPUT_BOUNDARY_HITS = 0
_RESEARCH_STAGED_TRIMUL_HITS = 0
_RESEARCH_STAGED_TRIMUL_CACHE: dict[tuple[str, float], tuple[Any, Any, Any]] = {}
_RESEARCH_TRIMUL_INPUT_CONTRACTION_CACHE: dict[str, Any] = {}
_RESEARCH_PACKED_TRIMUL_BACKWARD_APPLY = None
_RESEARCH_PACKED_TRIMUL_BACKWARD_HITS = 0
_PAIR_TRANSITION_SWIGLU_APPLY = None
_PAIR_TRANSITION_PACKED_SWIGLU_APPLY = None


def _flashpairformer_requested() -> bool:
    from opendde_kernel.ops.flashpairformer_attention import flashpairformer_requested

    return flashpairformer_requested()


def _research_index_selected(index: int | None, setting: str) -> bool:
    """Parse a bounded block/range selector for numerical scheduling probes."""

    if index is None or index < 0 or not setting.strip():
        return False
    for item in setting.split(","):
        bounds = item.strip().split("-", 1)
        start = int(bounds[0])
        stop = start if len(bounds) == 1 else int(bounds[1])
        if start <= index <= stop:
            return True
    return False


def opendde_fast_packed_trimul_backward_enabled(
    value: str | None = None,
) -> bool:
    """Whether Fast OpenDDE training may use the packed TriMul derivative.

    The public switch selects one validated schedule.  The lower-level
    ``LIFERNEL_RESEARCH_*`` controls remain available only for ablations and
    are deliberately not required by applications.
    """

    setting = (
        os.environ.get("LIFERNEL_OPENDDE_FAST_PACKED_TRIMUL_BACKWARD", "0")
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    if normalized not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_OPENDDE_FAST_PACKED_TRIMUL_BACKWARD must be 0 or 1; "
            f"got {setting!r}"
        )
    return normalized == "1"


def opendde_fast_packed_pair_transition_enabled(
    value: str | None = None,
) -> bool:
    """Whether Fast OpenDDE may combine PairTransition's two input GEMMs."""

    setting = (
        os.environ.get("LIFERNEL_OPENDDE_FAST_PACKED_PAIR_TRANSITION", "0")
        if value is None
        else value
    )
    normalized = setting.strip().lower()
    if normalized not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_OPENDDE_FAST_PACKED_PAIR_TRANSITION must be 0 or 1; "
            f"got {setting!r}"
        )
    return normalized == "1"


def research_trimul_output_boundary_hits() -> int:
    """Return research-only evidence that the real adapter route was hit."""

    return _RESEARCH_TRIMUL_OUTPUT_BOUNDARY_HITS


def research_staged_trimul_hits() -> int:
    """Return research-only evidence that staged TriMul fusion was selected."""

    return _RESEARCH_STAGED_TRIMUL_HITS


def research_packed_trimul_backward_hits() -> int:
    """Return research-only evidence for the packed TriMul derivative."""

    return _RESEARCH_PACKED_TRIMUL_BACKWARD_HITS


def pair_transition_swiglu(activation, gate):
    """Exact-BF16 PairTransition activation with a fused derivative.

    This is intentionally internal to the OpenDDE adapter for now.  It keeps
    the two public Linear projections unchanged and fuses only the materialized
    ``silu(activation) * gate`` boundary whose BF16 semantics are validated.
    """

    global _PAIR_TRANSITION_SWIGLU_APPLY
    if _PAIR_TRANSITION_SWIGLU_APPLY is None:
        import torch

        from opendde_kernel.ops.cuda_library import load_cuda_library

        # The public operator must not depend on another OpenDDE-Kernel CUDA op
        # happening to run first.  Training benchmarks previously loaded this
        # library through TriMul; real inference reaches PairTransition first.
        load_cuda_library()

        class PairTransitionSwiGLU(torch.autograd.Function):
            @staticmethod
            def forward(ctx, activation, gate):
                ctx.save_for_backward(activation, gate)
                return torch.ops.lifernel.pair_transition_swiglu(activation, gate)

            @staticmethod
            def backward(ctx, grad_output):
                activation, gate = ctx.saved_tensors
                return torch.ops.lifernel.pair_transition_swiglu_backward(
                    grad_output, activation, gate
                )

        _PAIR_TRANSITION_SWIGLU_APPLY = PairTransitionSwiGLU.apply
    return _PAIR_TRANSITION_SWIGLU_APPLY(activation, gate)


def pair_transition_packed_swiglu(packed):
    """Exact-BF16 SwiGLU over one contiguous ``[gate | activation]`` tensor."""

    global _PAIR_TRANSITION_PACKED_SWIGLU_APPLY
    if _PAIR_TRANSITION_PACKED_SWIGLU_APPLY is None:
        import torch

        from opendde_kernel.ops.cuda_library import load_cuda_library

        load_cuda_library()

        class PairTransitionPackedSwiGLU(torch.autograd.Function):
            @staticmethod
            def forward(ctx, packed_value):
                ctx.save_for_backward(packed_value)
                return torch.ops.lifernel.pair_transition_packed_swiglu(
                    packed_value
                )

            @staticmethod
            def backward(ctx, grad_output):
                (packed_value,) = ctx.saved_tensors
                return torch.ops.lifernel.pair_transition_packed_swiglu_backward(
                    grad_output, packed_value
                )

        _PAIR_TRANSITION_PACKED_SWIGLU_APPLY = PairTransitionPackedSwiGLU.apply
    return _PAIR_TRANSITION_PACKED_SWIGLU_APPLY(packed)


def _research_packed_trimul_backward_apply():
    """Exact four-GEMM forward with a two-GEMM packed derivative."""

    global _RESEARCH_PACKED_TRIMUL_BACKWARD_APPLY
    if _RESEARCH_PACKED_TRIMUL_BACKWARD_APPLY is not None:
        return _RESEARCH_PACKED_TRIMUL_BACKWARD_APPLY

    import torch

    class ExactForwardPackedBackward(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            normalized,
            expanded_mask,
            gate_a_weight,
            projection_a_weight,
            gate_b_weight,
            projection_b_weight,
            incoming,
        ):
            # Reuse the exact accepted training forward.  The prior research
            # bridge rebuilt these branches with plain eager multiplies; that
            # changed both the shared autocast edge and the contraction-layout
            # materialisation, so even a backward-only experiment degraded
            # forward precision.  Only the derivative below is experimental.
            from opendde_kernel.ops.pair_gate import pair_gate_packed

            ctx.product_fast = opendde_fast_packed_trimul_backward_enabled()
            shared_projection = (
                "1"
                if ctx.product_fast
                else os.environ.get(
                    "LIFERNEL_RESEARCH_PACKED_TRIMUL_SHARED_PROJECTION", "1"
                )
            )
            if shared_projection == "1":
                from opendde_kernel.ops.projection_input import shared_projection_linear

                project = shared_projection_linear(normalized)
            else:
                # Numerical localization control: retain the four independent
                # autocast/cast-back edges from the public Torch graph while
                # keeping the direct contraction-layout gate output.  If this
                # restores the Pairformer input gradient, the remaining work
                # is a fixed-order shared-cast derivative rather than a new
                # contraction kernel.
                project = lambda weight: torch.nn.functional.linear(normalized, weight)
            gate_a = torch.sigmoid(project(gate_a_weight))
            projection_a = project(projection_a_weight)
            gate_b = torch.sigmoid(project(gate_b_weight))
            projection_b = project(projection_b_weight)
            output_a, output_b = pair_gate_packed(
                expanded_mask,
                gate_a,
                projection_a,
                gate_b,
                projection_b,
                incoming=bool(incoming),
            )
            ctx.save_for_backward(
                normalized,
                expanded_mask,
                gate_a,
                projection_a,
                gate_b,
                projection_b,
                gate_a_weight,
                projection_a_weight,
                gate_b_weight,
                projection_b_weight,
            )
            return output_a, output_b

        @staticmethod
        def backward(ctx, grad_a, grad_b):
            (
                normalized,
                expanded_mask,
                gate_a,
                projection_a,
                gate_b,
                projection_b,
                gate_a_weight,
                projection_a_weight,
                gate_b_weight,
                projection_b_weight,
            ) = ctx.saved_tensors
            packed_native = False
            native_gate_backward = (
                "1"
                if ctx.product_fast
                else os.environ.get(
                    "LIFERNEL_RESEARCH_PACKED_TRIMUL_NATIVE_GATE_BACKWARD", "0"
                )
            )
            if native_gate_backward == "1":
                # Preserve the channel-major upstream layout emitted by the
                # contraction GEMMs.  The earlier Python prototype forced a
                # dense channel-last copy here; that copy also changed the
                # subsequent projection-gradient GEMM layout/algorithm.  The
                # native gate derivative keeps every public BF16 multiply
                # boundary and returns gradients with the upstream strides.
                packed_native = (
                    ctx.product_fast
                    or os.environ.get(
                        "LIFERNEL_RESEARCH_PACKED_TRIMUL_NATIVE_PACKED", "0"
                    )
                    == "1"
                )
                if packed_native:
                    grad_all_packed = torch.ops.lifernel.pair_gate_backward_packed(
                        expanded_mask,
                        gate_a,
                        projection_a,
                        gate_b,
                        projection_b,
                        grad_a,
                        grad_b,
                    )
                    hidden = gate_a.shape[-1]
                    (
                        grad_gate_a,
                        grad_projection_a,
                        grad_gate_b,
                        grad_projection_b,
                    ) = grad_all_packed.split(
                        hidden,
                        dim=-1,
                    )
                else:
                    (
                        grad_gate_a,
                        grad_projection_a,
                        grad_gate_b,
                        grad_projection_b,
                    ) = torch.ops.lifernel.pair_gate_backward(
                        expanded_mask,
                        gate_a,
                        projection_a,
                        gate_b,
                        projection_b,
                        grad_a,
                        grad_b,
                    )
                    grad_gate_a = torch.ops.aten.sigmoid_backward(grad_gate_a, gate_a)
                    grad_gate_b = torch.ops.aten.sigmoid_backward(grad_gate_b, gate_b)
            else:
                grad_a = grad_a.contiguous()
                grad_b = grad_b.contiguous()
                first_a = expanded_mask * gate_a
                first_b = expanded_mask * gate_b
                grad_projection_a = grad_a * first_a
                grad_projection_b = grad_b * first_b
                grad_gate_a = (grad_a * projection_a) * expanded_mask
                grad_gate_b = (grad_b * projection_b) * expanded_mask
                grad_gate_a = torch.ops.aten.sigmoid_backward(grad_gate_a, gate_a)
                grad_gate_b = torch.ops.aten.sigmoid_backward(grad_gate_b, gate_b)

            original_shape = normalized.shape
            channel = original_shape[-1]
            normalized_2d = normalized.reshape(-1, channel)
            hidden = grad_gate_a.shape[-1]
            layout_aware_gradients = (
                os.environ.get(
                    "LIFERNEL_RESEARCH_PACKED_TRIMUL_LAYOUT_AWARE_GRADS", "0"
                )
                == "1"
                and original_shape[0] == 1
            )

            def projection_gradient_2d(gradient):
                if not layout_aware_gradients:
                    return gradient.reshape(-1, hidden)
                # The native derivative preserves contraction-major physical
                # storage.  Expose it as a transposed [M,H] matrix view so the
                # following GEMMs do not first copy all N^2*H values back to
                # channel-last layout.
                return gradient.movedim(-1, 0).reshape(hidden, -1).transpose(0, 1)

            if packed_native:
                grad_all_2d = grad_all_packed.reshape(-1, 4 * hidden)
                (
                    grad_gate_a_2d,
                    grad_projection_a_2d,
                    grad_gate_b_2d,
                    grad_projection_b_2d,
                ) = grad_all_2d.split(hidden, dim=-1)
                grad_a_2d = grad_all_2d[:, : 2 * hidden]
                grad_b_2d = grad_all_2d[:, 2 * hidden :]
            else:
                grad_gate_a_2d = projection_gradient_2d(grad_gate_a)
                grad_projection_a_2d = projection_gradient_2d(grad_projection_a)
                grad_gate_b_2d = projection_gradient_2d(grad_gate_b)
                grad_projection_b_2d = projection_gradient_2d(grad_projection_b)
                grad_a_2d = torch.cat(
                    (grad_gate_a_2d, grad_projection_a_2d),
                    dim=-1,
                )
                grad_b_2d = torch.cat(
                    (grad_gate_b_2d, grad_projection_b_2d),
                    dim=-1,
                )
            weight_a = torch.cat((gate_a_weight, projection_a_weight), dim=0)
            weight_b = torch.cat((gate_b_weight, projection_b_weight), dim=0)
            # A custom autograd backward executes outside the forward autocast
            # context. The real OpenDDE model keeps FP32 master parameters,
            # while the accepted projection derivative is BF16. Recreate the
            # public autocast boundary explicitly for dInput; module-only
            # benchmarks that converted parameters themselves to BF16 did not
            # expose this production combination.
            input_gradient_weight_a = weight_a.to(dtype=grad_a_2d.dtype)
            input_gradient_weight_b = weight_b.to(dtype=grad_b_2d.dtype)
            packed_input_grad = (
                "2"
                if ctx.product_fast
                else os.environ.get("LIFERNEL_RESEARCH_PACKED_TRIMUL_INPUT_GRAD", "1")
            )
            if packed_input_grad == "2":
                if not packed_native:
                    grad_all_2d = torch.cat((grad_a_2d, grad_b_2d), dim=-1)
                weight_all = torch.cat(
                    (input_gradient_weight_a, input_gradient_weight_b), dim=0
                )
                grad_normalized = torch.nn.functional.linear(
                    grad_all_2d, weight_all.t()
                ).reshape(original_shape)
            elif packed_input_grad == "1":
                grad_normalized = (
                    torch.nn.functional.linear(grad_a_2d, input_gradient_weight_a.t())
                    + torch.nn.functional.linear(grad_b_2d, input_gradient_weight_b.t())
                ).reshape(original_shape)
            else:
                # Research control: retain the public four-GEMM derivative
                # ordering while independently measuring packed weight grads.
                grad_normalized = (
                    torch.nn.functional.linear(
                        grad_gate_a_2d,
                        gate_a_weight.to(dtype=grad_gate_a_2d.dtype).t(),
                    )
                    + torch.nn.functional.linear(
                        grad_projection_a_2d,
                        projection_a_weight.to(dtype=grad_projection_a_2d.dtype).t(),
                    )
                    + torch.nn.functional.linear(
                        grad_gate_b_2d,
                        gate_b_weight.to(dtype=grad_gate_b_2d.dtype).t(),
                    )
                    + torch.nn.functional.linear(
                        grad_projection_b_2d,
                        projection_b_weight.to(dtype=grad_projection_b_2d.dtype).t(),
                    )
                ).reshape(original_shape)

            packed_weight_grad = (
                "1"
                if ctx.product_fast
                else os.environ.get("LIFERNEL_RESEARCH_PACKED_TRIMUL_WEIGHT_GRAD", "1")
            )
            if packed_weight_grad == "1":
                if not packed_native:
                    grad_all_2d = torch.cat((grad_a_2d, grad_b_2d), dim=-1)
                # Autocast is not active while a custom autograd backward is
                # executed.  OpenDDE's LayerNorm can therefore leave the
                # saved normalized activation in FP32 while the accepted
                # packed gate derivative is BF16.  Match the public autocast
                # projection boundary explicitly before the weight-gradient
                # GEMM instead of relying on an ambient autocast context.
                projection_input_2d = normalized_2d.to(dtype=grad_all_2d.dtype)
                grad_weights = torch.matmul(
                    grad_all_2d.transpose(0, 1),
                    projection_input_2d,
                )
                (
                    grad_gate_a_weight,
                    grad_projection_a_weight,
                    grad_gate_b_weight,
                    grad_projection_b_weight,
                ) = grad_weights.split(hidden, dim=0)
            else:
                # Research control: isolate the numerical and latency effect
                # of the one-GEMM packed parameter derivative.
                grad_gate_a_weight = torch.matmul(
                    grad_gate_a_2d.transpose(0, 1),
                    normalized_2d,
                )
                grad_projection_a_weight = torch.matmul(
                    grad_projection_a_2d.transpose(0, 1),
                    normalized_2d,
                )
                grad_gate_b_weight = torch.matmul(
                    grad_gate_b_2d.transpose(0, 1),
                    normalized_2d,
                )
                grad_projection_b_weight = torch.matmul(
                    grad_projection_b_2d.transpose(0, 1),
                    normalized_2d,
                )
            return (
                grad_normalized,
                None,
                grad_gate_a_weight,
                grad_projection_a_weight,
                grad_gate_b_weight,
                grad_projection_b_weight,
                None,
            )

    _RESEARCH_PACKED_TRIMUL_BACKWARD_APPLY = ExactForwardPackedBackward.apply
    return _RESEARCH_PACKED_TRIMUL_BACKWARD_APPLY


def _research_staged_trimul_functions(direction: str, eps: float):
    """Build compiler islands whose forward semantics were proven bitwise."""

    key = (direction, float(eps))
    cached = _RESEARCH_STAGED_TRIMUL_CACHE.get(key)
    if cached is not None:
        return cached

    import torch

    from opendde_kernel.reference.triangle_multiplication import (
        _combine_projections,
        _layer_norm,
        _linear,
    )

    def input_projections(
        normalized,
        gate_a_weight,
        projection_a_weight,
        gate_b_weight,
        projection_b_weight,
    ):
        return (
            torch.sigmoid(_linear(normalized, gate_a_weight)),
            _linear(normalized, projection_a_weight),
            torch.sigmoid(_linear(normalized, gate_b_weight)),
            _linear(normalized, projection_b_weight),
        )

    def combine(a, b):
        return _combine_projections(a, b, direction)

    def output_branches(
        update,
        gate_input,
        norm_weight,
        norm_bias,
        output_weight,
        gate_weight,
        _runtime_eps,
    ):
        del _runtime_eps
        normalized_update = _layer_norm(update, norm_weight, norm_bias, float(eps))
        return (
            _linear(normalized_update, output_weight),
            _linear(gate_input, gate_weight),
        )

    compiled = (
        torch.compile(input_projections, fullgraph=True, dynamic=False),
        torch.compile(combine, fullgraph=True, dynamic=False),
        torch.compile(output_branches, fullgraph=True, dynamic=False),
    )
    _RESEARCH_STAGED_TRIMUL_CACHE[key] = compiled
    return compiled


def _research_compiled_trimul_input_contraction(direction: str):
    """Compile only the projection/gate/contraction derivative boundary.

    The forward of this boundary is bitwise to the public BF16 graph.  Unlike
    the old staged route, output normalization/projections and their backward
    remain outside Inductor so their more sensitive gradient reductions keep
    the Torch ordering.
    """

    cached = _RESEARCH_TRIMUL_INPUT_CONTRACTION_CACHE.get(direction)
    if cached is not None:
        return cached

    import torch

    from opendde_kernel.reference.triangle_multiplication import _combine_projections

    def input_contraction(
        normalized,
        expanded_mask,
        gate_a_weight,
        projection_a_weight,
        gate_b_weight,
        projection_b_weight,
    ):
        # This boundary is entered only after the public wrapper has resolved
        # BF16/autocast policy.  Keeping dtype-control context managers and
        # weight casts outside the fullgraph is required for the same forward
        # GEMM dispatch as OpenDDE's native BF16 Linear modules.
        a = expanded_mask * torch.sigmoid(
            torch.nn.functional.linear(normalized, gate_a_weight)
        )
        a = a * torch.nn.functional.linear(normalized, projection_a_weight)
        b = expanded_mask * torch.sigmoid(
            torch.nn.functional.linear(normalized, gate_b_weight)
        )
        b = b * torch.nn.functional.linear(normalized, projection_b_weight)
        return _combine_projections(a, b, direction)

    compiled = torch.compile(input_contraction, fullgraph=True, dynamic=False)
    _RESEARCH_TRIMUL_INPUT_CONTRACTION_CACHE[direction] = compiled
    return compiled


def _research_packed_qkvg_weight(weights: TriangleAttentionWeights) -> Any:
    import torch

    tensors = (
        weights.q_weight,
        weights.k_weight,
        weights.v_weight,
        weights.gate_weight,
    )
    # A differentiable concatenation belongs to one forward graph.  Caching it
    # across optimizer steps retains every old packed value until the global
    # LRU fills (hundreds of MiB for a full Pairformer), and couples gradient
    # accumulation micro-batches through one non-leaf autograd node.  Packing
    # the small parameter matrices once per training forward is bounded and
    # keeps each graph independently owned.  The cache is inference-only, as
    # its declaration and lifecycle contract originally intended.
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
        return torch.cat(tensors, dim=0)
    key = tuple(
        (
            int(tensor.data_ptr()),
            tuple(tensor.shape),
            str(tensor.dtype),
            str(tensor.device),
            int(getattr(tensor, "_version", 0)),
        )
        for tensor in tensors
    )
    packed = _RESEARCH_QKVG_CACHE.get(key)
    if packed is None:
        packed = torch.cat(tensors, dim=0)
        _RESEARCH_QKVG_CACHE[key] = packed
        # A no-grad packed tensor does not retain its source parameters.  Drop
        # the cache entry with the model so sequential seeds/models do not
        # accumulate packed GPU weights until the LRU limit is reached.
        weakref.finalize(
            tensors[0],
            _RESEARCH_QKVG_CACHE.pop,
            key,
            None,
        )
        if len(_RESEARCH_QKVG_CACHE) > _RESEARCH_QKVG_CACHE_LIMIT:
            _RESEARCH_QKVG_CACHE.popitem(last=False)
    else:
        _RESEARCH_QKVG_CACHE.move_to_end(key)
    return packed


@dataclass(frozen=True)
class TriangleMultiplicationWeights:
    """Caller-owned tensors for a complete Triangle Multiplication update."""

    norm_in_weight: Any
    norm_in_bias: Any
    p_a_weight: Any
    g_a_weight: Any
    p_b_weight: Any
    g_b_weight: Any
    norm_out_weight: Any
    norm_out_bias: Any
    p_out_weight: Any
    g_out_weight: Any


@dataclass(frozen=True)
class TriangleAttentionWeights:
    """Caller-owned tensors for a complete Triangle Attention update."""

    norm_weight: Any
    norm_bias: Any
    triangle_bias_weight: Any
    q_weight: Any
    k_weight: Any
    v_weight: Any
    output_weight: Any
    gate_weight: Any


def triangle_multiplicative_update_capability(
    *,
    policy: ExecutionPolicy | None = None,
    execution: ExecutionContext | None = None,
) -> Capability:
    """Describe the currently available Triangle Multiplication path."""

    policy = ExecutionPolicy() if policy is None else policy
    execution = ExecutionContext.local() if execution is None else execution
    if execution.parallel_mode is OperatorParallelMode.RING:
        return Capability(
            supported=False,
            backend=policy.backend.value,
            reason="the 1xP Ring implementation is not available yet",
        )
    if policy.backend is Backend.CUDA:
        return Capability(
            supported=True,
            backend="cuda",
            reason=(
                "experimental FP32/BF16 CUDA projection/gate/layout fusion "
                "with Torch normalization and contraction; opt-in only"
            ),
        )
    return Capability(
        supported=True,
        backend="torch",
        reason=(
            "explicit Torch reference"
            if policy.backend is Backend.TORCH
            else "auto selected the Torch reference"
        ),
    )


def triangle_multiplicative_update(
    x: Any,
    mask: Any | None,
    weights: TriangleMultiplicationWeights,
    *,
    direction: str,
    eps: float = 1e-5,
    policy: ExecutionPolicy | None = None,
    execution: ExecutionContext | None = None,
    api_version: int = API_VERSION,
) -> Any:
    """Run Triangle Multiplicative Update with caller-owned tensor weights.

    OpenDDE-Kernel does not own ``nn.Parameter`` objects; adapters pass the model's
    existing weights to this functional facade.
    """

    if api_version != API_VERSION:
        raise ValueError(
            f"unsupported API version {api_version}; expected {API_VERSION}"
        )
    policy = ExecutionPolicy() if policy is None else policy
    if not isinstance(weights, TriangleMultiplicationWeights):
        raise TypeError("weights must be TriangleMultiplicationWeights")
    execution = ExecutionContext.local() if execution is None else execution
    capability = triangle_multiplicative_update_capability(
        policy=policy,
        execution=execution,
    )
    if not capability.supported:
        raise NotImplementedError(capability.reason)
    from opendde_kernel.reference.triangle_multiplication import (
        triangle_multiplicative_update_torch,
    )

    fusion = {}
    if policy.backend is Backend.CUDA:
        import torch

        from opendde_kernel.ops.packed_dual_projection import dual_projection_layout
        from opendde_kernel.ops.pair_gate import pair_gate, pair_gate_packed
        from opendde_kernel.ops.sigmoid_multiply import sigmoid_multiply

        def training_sigmoid_multiply(value, logits):
            global _RESEARCH_TRIMUL_OUTPUT_BOUNDARY_HITS
            if (
                os.environ.get("LIFERNEL_RESEARCH_EXACT_TRIMUL_OUTPUT_BRANCH", "0")
                == "1"
            ):
                _RESEARCH_TRIMUL_OUTPUT_BOUNDARY_HITS += 1
            if (
                torch.is_grad_enabled()
                and value.numel() * value.element_size()
                >= _TRAINING_SIGMOID_FUSION_MIN_BYTES
            ):
                return sigmoid_multiply(value, logits)
            return value * torch.sigmoid(logits)

        if os.environ.get("LIFERNEL_RESEARCH_EXACT_TRIMUL_OUTPUT_BRANCH", "0") == "1":
            # Keep the two producer GEMMs and their BF16 outputs outside a
            # surrounding Pairformer Inductor graph.  This is intentionally a
            # research gate until the same-N/P cuEq precision/performance gate
            # is passed.
            training_sigmoid_multiply = torch.compiler.disable(
                training_sigmoid_multiply
            )

        def training_pair_gate(mask, gate_a, projection_a, gate_b, projection_b):
            if (
                torch.is_grad_enabled()
                and gate_a.numel() * gate_a.element_size()
                >= _TRAINING_PACKED_GATE_MIN_BYTES
                and os.environ.get("LIFERNEL_RESEARCH_DISABLE_PACKED_GATE", "0") != "1"
            ):
                return pair_gate_packed(
                    mask,
                    gate_a,
                    projection_a,
                    gate_b,
                    projection_b,
                    incoming=direction == "incoming",
                )
            return pair_gate(mask, gate_a, projection_a, gate_b, projection_b)

        def projected_pair(normalized, mask, ga, pa, gb, pb, requested_direction):
            projection_dtype = normalized.dtype
            narrow_output = (
                torch.is_autocast_enabled()
                and torch.get_autocast_dtype("cuda") is torch.bfloat16
                and projection_dtype is torch.bfloat16
                and mask.dtype is torch.float32
            )
            return (
                dual_projection_layout(
                    normalized,
                    ga.to(dtype=projection_dtype),
                    pa.to(dtype=projection_dtype),
                    mask,
                    swapped=requested_direction == "incoming",
                    narrow_bf16_output=narrow_output,
                ),
                dual_projection_layout(
                    normalized,
                    gb.to(dtype=projection_dtype),
                    pb.to(dtype=projection_dtype),
                    mask,
                    swapped=requested_direction == "outgoing",
                    narrow_bf16_output=narrow_output,
                ),
            )

        if not x.is_cuda or x.dtype not in {torch.float32, torch.bfloat16}:
            raise NotImplementedError(
                "CUDA TriMul fusion requires FP32/BF16 CUDA input"
            )
        if (
            torch.is_autocast_enabled()
            and torch.get_autocast_dtype("cuda") != torch.bfloat16
        ):
            raise NotImplementedError("CUDA TriMul fusion only supports BF16 autocast")
        # Inference uses the packed projection/layout path.  Training retains
        # the public projection GEMMs, but writes the two ordered
        # (mask * sigmoid(gate)) * projection chains directly in contraction
        # layout.  Its custom backward restores the public dense gradient
        # layouts without a separate full-tensor transpose.
        fusion = {
            "_projected_pair_impl": projected_pair,
            "_pair_gate_impl": training_pair_gate,
            "_sigmoid_multiply_impl": training_sigmoid_multiply,
        }
        strided_layernorm_directions = {
            item.strip()
            for item in os.environ.get(
                "LIFERNEL_RESEARCH_STRIDED_LAYERNORM_DIRECTIONS",
                "outgoing,incoming",
            ).split(",")
            if item.strip()
        }
        product_channel_major_layernorm = (
            os.environ.get("LIFERNEL_OPENDDE_FAST_CHANNEL_MAJOR_LAYERNORM", "0") == "1"
            and torch.is_grad_enabled()
            and direction == "incoming"
        )
        if product_channel_major_layernorm:
            from opendde_kernel.ops.channel_major_layer_norm import (
                channel_major_layer_norm,
            )

            fusion["_layer_norm_impl"] = channel_major_layer_norm
        elif (
            os.environ.get("LIFERNEL_RESEARCH_STRIDED_LAYERNORM", "0") == "1"
            and direction in strided_layernorm_directions
        ):
            from strided_layernorm_candidate import (
                direct_channel_major_layer_norm,
            )

            fusion["_layer_norm_impl"] = direct_channel_major_layer_norm
        if (
            torch.is_grad_enabled()
            and x.dtype is torch.float32
            and torch.is_autocast_enabled()
            and torch.get_autocast_dtype("cuda") is torch.bfloat16
        ):
            from opendde_kernel.ops.projection_input import shared_projection_linear

            fusion["_projection_linear_factory"] = shared_projection_linear

        cueq_dual_gemm_trimul = (
            os.environ.get("LIFERNEL_RESEARCH_CUEQ_DUAL_GEMM_TRIMUL", "0") == "1"
        )
        if cueq_dual_gemm_trimul:
            from cuequivariance_ops_torch.gated_gemm_torch import (
                fused_sigmoid_gated_dual_gemm,
            )

            def cueq_dual_input_branches(
                normalized,
                expanded_mask,
                gate_a_weight,
                projection_a_weight,
                gate_b_weight,
                projection_b_weight,
            ):
                projected = fused_sigmoid_gated_dual_gemm(
                    normalized,
                    torch.cat((gate_a_weight, gate_b_weight), dim=0),
                    torch.cat((projection_a_weight, projection_b_weight), dim=0),
                    expanded_mask.squeeze(-1),
                    transpose_out=False,
                    b1=None,
                    b2=None,
                    precision=-1,
                )
                return projected.chunk(2, dim=-1)

            fusion.pop("_input_projection_impl", None)
            fusion.pop("_pair_gate_impl", None)
            fusion["_input_branches_impl"] = cueq_dual_input_branches

    if os.environ.get("LIFERNEL_RESEARCH_EXACT_TRIMUL_OUTPUT_BRANCH", "0") == "1":
        import torch

        def exact_training_sigmoid_multiply(value, logits):
            global _RESEARCH_TRIMUL_OUTPUT_BOUNDARY_HITS
            _RESEARCH_TRIMUL_OUTPUT_BOUNDARY_HITS += 1
            return value * torch.sigmoid(logits)

        # The OpenDDE adapter deliberately uses the BioIR policy for
        # Triangle Attention and retains the functional Torch TriMul.  Place
        # the research boundary at the common functional exit rather than in
        # the CUDA-only branch, otherwise the real adapter route never sees
        # it.  This graph break is an experiment, not a product default.
        fusion["_sigmoid_multiply_impl"] = torch.compiler.disable(
            exact_training_sigmoid_multiply
        )

    if os.environ.get("LIFERNEL_RESEARCH_STAGED_TRIMUL", "0") == "1":
        global _RESEARCH_STAGED_TRIMUL_HITS
        _RESEARCH_STAGED_TRIMUL_HITS += 1
        (
            input_projection_impl,
            combine_impl,
            output_branches_impl,
        ) = _research_staged_trimul_functions(direction, eps)
        fusion["_input_projection_impl"] = input_projection_impl
        from opendde_kernel.ops.pair_gate import pair_gate

        fusion["_pair_gate_impl"] = pair_gate
        fusion["_combine_impl"] = combine_impl
        fusion["_output_branches_impl"] = output_branches_impl

    compiled_input_contraction_directions = {
        item.strip()
        for item in os.environ.get(
            "LIFERNEL_RESEARCH_COMPILED_TRIMUL_DIRECTIONS", "outgoing,incoming"
        ).split(",")
        if item.strip()
    }
    if (
        os.environ.get("LIFERNEL_RESEARCH_COMPILED_TRIMUL_INPUT_CONTRACTION", "0")
        == "1"
        and direction in compiled_input_contraction_directions
    ):
        # Keep the output-side normalization, projections and gate on their
        # exact Torch edges.  The full staged compiler was faster, but its
        # output-side backward pushed whole-Pairformer input error above cuEq.
        fusion.pop("_input_projection_impl", None)
        fusion.pop("_input_branches_impl", None)
        fusion.pop("_pair_gate_impl", None)
        fusion.pop("_combine_impl", None)
        fusion.pop("_output_branches_impl", None)
        fusion["_input_contraction_impl"] = _research_compiled_trimul_input_contraction(
            direction
        )

    if os.environ.get("LIFERNEL_RESEARCH_PACKED_TRIMUL_INPUT", "0") == "1":
        import torch

        def packed_input_projection(
            normalized,
            gate_a_weight,
            projection_a_weight,
            gate_b_weight,
            projection_b_weight,
        ):
            packed_weight = torch.cat(
                (
                    gate_a_weight,
                    projection_a_weight,
                    gate_b_weight,
                    projection_b_weight,
                ),
                dim=0,
            )
            gate_a, projection_a, gate_b, projection_b = torch.nn.functional.linear(
                normalized, packed_weight
            ).chunk(4, dim=-1)
            return (
                torch.sigmoid(gate_a),
                projection_a,
                torch.sigmoid(gate_b),
                projection_b,
            )

        fusion["_input_projection_impl"] = packed_input_projection
        # Preserve the public two-rounding gate boundary for this upper-bound
        # experiment.  The packed projection should be judged independently
        # of the slower layout-restoring custom gate backward.
        fusion.pop("_input_branches_impl", None)
        fusion.pop("_pair_gate_impl", None)

    product_packed_backward = (
        policy.numerical_mode is NumericalMode.FAST
        and opendde_fast_packed_trimul_backward_enabled()
        and os.environ.get("LIFERNEL_RESEARCH_CUEQ_DUAL_GEMM_TRIMUL", "0") != "1"
    )
    if (
        product_packed_backward
        or os.environ.get("LIFERNEL_RESEARCH_PACKED_TRIMUL_BACKWARD", "0") == "1"
    ) and os.environ.get("LIFERNEL_RESEARCH_CUEQ_DUAL_GEMM_TRIMUL", "0") != "1":
        global _RESEARCH_PACKED_TRIMUL_BACKWARD_HITS
        _RESEARCH_PACKED_TRIMUL_BACKWARD_HITS += 1
        packed_backward_apply = _research_packed_trimul_backward_apply()

        def exact_forward_packed_backward(
            normalized,
            expanded_mask,
            gate_a_weight,
            projection_a_weight,
            gate_b_weight,
            projection_b_weight,
        ):
            return packed_backward_apply(
                normalized,
                expanded_mask,
                gate_a_weight,
                projection_a_weight,
                gate_b_weight,
                projection_b_weight,
                direction == "incoming",
            )

        fusion.pop("_input_projection_impl", None)
        fusion.pop("_pair_gate_impl", None)
        fusion["_input_branches_impl"] = exact_forward_packed_backward

    return triangle_multiplicative_update_torch(
        x,
        direction=direction,
        mask=mask,
        norm_in_weight=weights.norm_in_weight,
        norm_in_bias=weights.norm_in_bias,
        p_a_weight=weights.p_a_weight,
        g_a_weight=weights.g_a_weight,
        p_b_weight=weights.p_b_weight,
        g_b_weight=weights.g_b_weight,
        norm_out_weight=weights.norm_out_weight,
        norm_out_bias=weights.norm_out_bias,
        p_out_weight=weights.p_out_weight,
        g_out_weight=weights.g_out_weight,
        eps=eps,
        **fusion,
    )


def triangle_attention_update_capability(
    *,
    policy: ExecutionPolicy | None = None,
    execution: ExecutionContext | None = None,
) -> Capability:
    """Describe the currently available Triangle Attention path."""

    policy = ExecutionPolicy() if policy is None else policy
    execution = ExecutionContext.local() if execution is None else execution
    from opendde_kernel.execution_mode import explicit_inference_enabled

    engine_key = (
        "LIFERNEL_INFERENCE_FORWARD_ENGINE"
        if explicit_inference_enabled()
        else "LIFERNEL_TRAINING_FORWARD_ENGINE"
    )
    selected_engine = os.environ.get(engine_key, "bioir").strip().lower()
    self_hosted = selected_engine in {"native", "two-pass"}
    if execution.parallel_mode is OperatorParallelMode.RING:
        if (
            policy.backend is Backend.BIOIR
            and policy.numerical_mode is NumericalMode.FAST
            and self_hosted
        ):
            return Capability(
                supported=True,
                backend=f"opendde_kernel-{selected_engine}-ring",
                reason=(
                    "OpenDDE-Kernel arbitrary-P Ring with a self-hosted local "
                    f"{selected_engine} Triangle Attention core"
                ),
            )
        available = find_spec("bionemo_ir") is not None
        if (
            policy.backend is Backend.BIOIR
            and policy.numerical_mode is NumericalMode.FAST
            and available
        ):
            return Capability(
                supported=True,
                backend="bioir-ring",
                reason=(
                    "OpenDDE-Kernel arbitrary-P inference Ring with BioIR local "
                    "Triangle Attention blocks"
                ),
            )
        return Capability(
            supported=False,
            backend=policy.backend.value,
            reason=(
                "BioIR fast inference is the only implemented 1xP Ring path"
                if available
                else "bionemo_ir is not installed in this environment"
            ),
        )
    if policy.backend is Backend.BIOIR:
        if policy.numerical_mode is not NumericalMode.COMPATIBILITY and self_hosted:
            return Capability(
                supported=True,
                backend=f"opendde_kernel-{selected_engine}",
                reason=(
                    "self-hosted OpenDDE-Kernel Triangle Attention selected by "
                    f"{engine_key}={selected_engine}"
                ),
            )
        available = find_spec("bionemo_ir") is not None
        return Capability(
            supported=available,
            backend="bioir",
            reason=(
                "optional BioIR projected-QKV Triangle Attention bridge"
                if available
                else "bionemo_ir is not installed in this environment"
            ),
        )
    if policy.backend is Backend.CUDA:
        return Capability(
            supported=True,
            backend="cuda",
            reason=(
                "experimental shared projection storage and raw-mask ordered bias/softmax "
                "fusion with Torch contractions; opt-in only"
            ),
        )
    return Capability(
        supported=True,
        backend="torch",
        reason=(
            "explicit Torch reference"
            if policy.backend is Backend.TORCH
            else "auto selected the Torch reference"
        ),
    )


def triangle_attention_update(
    x: Any,
    mask: Any | None,
    weights: TriangleAttentionWeights,
    *,
    starting: bool,
    chunk_size: int | None = None,
    eps: float = 1e-5,
    inf: float = 1e9,
    mask_is_left_aligned: bool = False,
    save_backward_state: bool | None = None,
    policy: ExecutionPolicy | None = None,
    execution: ExecutionContext | None = None,
    site_index: int | None = None,
    api_version: int = API_VERSION,
    residual: Any = None,
) -> Any:
    """Run a complete starting- or ending-node Triangle Attention update.

    ``residual`` (inference only; the pair tensor the update is added to, any strides with a unit channel stride) makes the
    result ``residual + update`` with the stock rounding (bf16 GEMM output, then the bf16 add).  Where the local reference path
    serves the call unchunked, the add runs in the output GEMM's epilogue (``ops.residual_projection``: one pass instead of
    three); every other path adds it afterwards.  A transposed ``residual`` view yields a transposed view of a row-major result.

    ``save_backward_state=False`` is the explicit inference contract.  It
    executes the same selected forward under ``no_grad`` so neither OpenDDE-Kernel
    nor an optional backend retains Q/K/V, output or row statistics for a
    derivative that will never run.  ``None`` infers training from tensor
    ``requires_grad`` state (rather than ambient grad mode), which keeps
    activation-checkpoint forward and replay on the same operator family.
    """

    # Import before backend-specific branches.  Importing this name only in
    # some branches makes it a function-local binding for every branch and
    # leaves the ordinary inference path unbound.
    from opendde_kernel.execution_mode import explicit_inference_enabled

    if api_version != API_VERSION:
        raise ValueError(
            f"unsupported API version {api_version}; expected {API_VERSION}"
        )
    if save_backward_state is False:
        import torch

        from opendde_kernel.execution_mode import explicit_inference_mode

        with explicit_inference_mode(), torch.no_grad():
            return triangle_attention_update(
                x,
                mask,
                weights,
                starting=starting,
                chunk_size=chunk_size,
                eps=eps,
                inf=inf,
                mask_is_left_aligned=mask_is_left_aligned,
                save_backward_state=None,
                policy=policy,
                execution=execution,
                site_index=site_index,
                api_version=api_version,
                residual=residual,
            )
    if save_backward_state is True:
        import torch

        if not torch.is_grad_enabled():
            raise RuntimeError("save_backward_state=True requires PyTorch grad mode")
    policy = ExecutionPolicy() if policy is None else policy
    if not isinstance(weights, TriangleAttentionWeights):
        raise TypeError("weights must be TriangleAttentionWeights")
    execution = ExecutionContext.local() if execution is None else execution
    capability = triangle_attention_update_capability(
        policy=policy,
        execution=execution,
    )
    training_ring = False
    if execution.parallel_mode is OperatorParallelMode.RING:
        import torch

        from opendde_kernel.execution_mode import explicit_inference_enabled

        training_ring = not explicit_inference_enabled() and (
            x.requires_grad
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
        )
    if not capability.supported and not training_ring:
        raise NotImplementedError(capability.reason)
    if execution.parallel_mode is OperatorParallelMode.RING:
        if chunk_size is not None:
            raise NotImplementedError(
                "BioIR Ring owns its local tiling; chunk_size must be None"
            )
        from opendde_kernel.distributed.bioir_ring import (
            bioir_distributed_triangle_attention_ending_update,
            bioir_ring_triangle_attention_update,
        )

        distributed_update = (
            bioir_ring_triangle_attention_update
            if starting
            else bioir_distributed_triangle_attention_ending_update
        )
        ring_update = distributed_update(
            x,
            mask,
            weights,
            execution,
            eps=eps,
            inf=inf,
            mask_is_left_aligned=mask_is_left_aligned,
        )
        return ring_update if residual is None else residual + ring_update
    if policy.backend is Backend.BIOIR and chunk_size is None:
        import torch

        from opendde_kernel.execution_mode import explicit_inference_enabled

        exact_training = (
            os.environ.get("LIFERNEL_TRAINING_EXACT_FORWARD", "0") == "1"
            and not explicit_inference_enabled()
            and (
                x.requires_grad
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
            )
        )
        if exact_training:
            from opendde_kernel.distributed.bioir_ring import (
                training_local_exact_triangle_attention_update,
            )

            exact_update = training_local_exact_triangle_attention_update(
                x,
                mask,
                weights,
                starting=starting,
                eps=eps,
                inf=inf,
            )
            return exact_update if residual is None else residual + exact_update
    import torch

    from opendde_kernel.reference.triangle_attention import triangle_attention_update_torch

    fusion = {}
    fp8_residual_fused = False                   # the fp8 attention member added the residual inside its output GEMM
    if (
        policy.backend is Backend.BIOIR
        and policy.numerical_mode is not NumericalMode.COMPATIBILITY
    ):
        import functools

        import torch

        if not x.is_cuda or x.dtype not in {
            torch.float16,
            torch.bfloat16,
            torch.float32,
        }:
            raise NotImplementedError(
                "BioIR Triangle Attention requires FP16/BF16/FP32 CUDA input"
            )
        from opendde_kernel.backends.bioir import (
            fused_gated_linear,
            fused_gated_linear_training_recompute,
            projected_triangle_attention,
        )

        legacy_two_pass_requested = (
            os.environ.get("LIFERNEL_RESEARCH_TRITON_TWO_PASS", "0") == "1"
        )
        configured_two_pass = os.environ.get("LIFERNEL_FAST_TWO_PASS")
        product_two_pass_enabled = (
            torch.is_grad_enabled()
            if configured_two_pass is None
            else configured_two_pass == "1"
        ) and policy.numerical_mode is NumericalMode.FAST
        if product_two_pass_enabled and torch.is_grad_enabled():
            from opendde_kernel.ops.flash_pair_bias_backward import (
                flash_pair_bias_available,
            )

            product_two_pass_enabled = flash_pair_bias_available()
        research_two_pass_requested = (
            legacy_two_pass_requested or product_two_pass_enabled
        )
        research_two_pass_block_n = int(
            os.environ.get("LIFERNEL_RESEARCH_TRITON_BLOCK_N", "32")
        )
        if research_two_pass_block_n not in {32, 64}:
            raise ValueError("LIFERNEL_RESEARCH_TRITON_BLOCK_N must be 32 or 64")
        projected_width = int(weights.q_weight.shape[0])
        heads = int(weights.triangle_bias_weight.shape[0])
        effective_bf16 = x.dtype is torch.bfloat16 or (
            x.dtype is torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") is torch.bfloat16
        )
        research_fused_bias = (
            policy.numerical_mode is NumericalMode.FAST
            # The current fused boundary owns a local projection derivative.
            # Until its CP parameter-gradient reduction contract is explicit,
            # never let a torchrun worker silently substitute it for the
            # validated distributed path.
            and int(os.environ.get("WORLD_SIZE", "1")) == 1
            and os.environ.get("LIFERNEL_RESEARCH_FUSED_LN_BIAS_PROJECTION", "0") == "1"
        )
        product_fused_bias = (
            policy.numerical_mode is NumericalMode.FAST
            and int(os.environ.get("WORLD_SIZE", "1")) == 1
            and torch.is_grad_enabled()
            and os.environ.get("LIFERNEL_FAST_PAIR_BIAS_BACKWARD", "1") == "1"
        )
        if research_fused_bias:
            from fused_ln_bias_projection_candidate import (
                fused_ln_bias_projection_with_normalized,
            )

            fusion["_normalized_triangle_bias_impl"] = (
                fused_ln_bias_projection_with_normalized
            )
        elif product_fused_bias:
            from opendde_kernel.ops.triangle_bias_boundary import (
                triangle_bias_with_normalized,
            )

            fusion["_normalized_triangle_bias_impl"] = triangle_bias_with_normalized
        direct_qkv_projection = None
        from opendde_kernel.ops.head_major_projection import (
            direct_bioir_qkv_usable,
            project_bioir_qkv_weights,
            project_bioir_qkv_weights_training,
            project_bioir_qkvg_weights_training,
            project_torch_qkvg_weights_training_packed_input,
        )

        if (
            direct_bioir_qkv_usable()
            and chunk_size is None
            and effective_bf16
            and projected_width % heads == 0
            and projected_width // heads == 32
        ):
            head_dim = projected_width // heads

            def direct_qkv_projection(query_input, q_weight, k_weight, v_weight):
                training_direct = (
                    os.environ.get("LIFERNEL_RESEARCH_TRAINING_DIRECT_QKV", "0") == "1"
                    and torch.is_grad_enabled()
                    and (
                        query_input.requires_grad
                        or q_weight.requires_grad
                        or k_weight.requires_grad
                        or v_weight.requires_grad
                    )
                )
                projection = (
                    project_bioir_qkv_weights_training
                    if training_direct
                    else project_bioir_qkv_weights
                )
                packed = projection(
                    query_input,
                    q_weight,
                    k_weight,
                    v_weight,
                    heads=heads,
                    head_dim=head_dim,
                )
                return tuple(item.flatten(-2) for item in packed.unbind(0))

        direct_qkvg_projection = None
        qkvg_gate_cache: list[Any | None] = [None]
        if (
            direct_bioir_qkv_usable()
            and chunk_size is None
            and effective_bf16
            and projected_width % heads == 0
            and projected_width // heads == 32
        ):
            head_dim = projected_width // heads

            def direct_qkvg_projection(query_input, q_weight, k_weight, v_weight):
                projected = project_bioir_qkvg_weights_training(
                    query_input,
                    q_weight,
                    k_weight,
                    v_weight,
                    weights.gate_weight,
                    heads=heads,
                    head_dim=head_dim,
                )
                qkvg_gate_cache[0] = projected[3]
                return tuple(item.flatten(-2) for item in projected[:3])

            def direct_qkvg_gate(_query_input, _gate_weight, attention_output):
                gate = qkvg_gate_cache[0]
                if gate is None:
                    raise RuntimeError("QKVG projection did not populate gate")
                return attention_output.view_as(gate) * torch.sigmoid(gate)

            def torch_qkvg_packed_input_projection(
                query_input, q_weight, k_weight, v_weight
            ):
                projected = project_torch_qkvg_weights_training_packed_input(
                    query_input,
                    q_weight,
                    k_weight,
                    v_weight,
                    weights.gate_weight,
                )
                qkvg_gate_cache[0] = projected[3]
                return projected[:3]

        research_two_pass = (
            research_two_pass_requested
            and mask_is_left_aligned
            and effective_bf16
            and projected_width % heads == 0
            and projected_width // heads == 32
        )
        if research_two_pass:
            from opendde_kernel.ops.two_pass_attention import (
                two_pass_attention_split,
                two_pass_attention_training,
            )

            packed_qkvg = _research_packed_qkvg_weight(weights)
            gate_cache: list[Any | None] = [None]

            def qkvg_projection(query_input, _q_weight, _k_weight, _v_weight):
                import torch.nn.functional as F

                projected = F.linear(query_input, packed_qkvg)
                width = weights.q_weight.shape[0]
                query, key, value, gate = projected.split((width,) * 4, dim=-1)
                gate_cache[0] = gate
                return query, key, value

            def projected_two_pass(query, key, value, mask, pair_bias, _inf):
                import math

                from opendde_kernel.backends.bioir import _canonical_inputs

                differentiable = torch.is_grad_enabled() and (
                    query.requires_grad or key.requires_grad or value.requires_grad
                )
                from opendde_kernel.ops.flashpairformer_attention import (
                    flashpairformer_available,
                    flashpairformer_requested,
                )

                flashpairformer_wanted = (
                    flashpairformer_requested()
                    and flashpairformer_available(query.device)
                )
                if (
                    not differentiable
                    and flashpairformer_wanted
                    and os.environ.get(
                        "LIFERNEL_FLASHPAIRFORMER_PROJECTED_LAYOUT", "1"
                    )
                    == "1"
                ):
                    # Q/K/V already have the FlashPairformer members' native
                    # [..., I,H,S,D] layout here.  The generic BioIR bridge
                    # would transpose+copy all three tensors and the output,
                    # then immediately undo those copies at this caller.
                    from opendde_kernel.ops.flashpairformer_attention import (
                        flashpairformer_attention_projected,
                    )

                    return flashpairformer_attention_projected(
                        query, key, value, mask, pair_bias
                    )

                q, k, v, canonical_mask, bias, restore = _canonical_inputs(
                    query, key, value, mask, pair_bias
                )
                canonical_mask = canonical_mask.contiguous()
                bias = bias.contiguous()
                lengths = (
                    (canonical_mask > 0.5).sum(dim=-1, dtype=torch.int32).contiguous()
                )
                heads = query.shape[-3]
                hidden = query.shape[-1]
                if flashpairformer_wanted:
                    # The FlashPairformer dataflow consumes the same canonical
                    # projections as OpenDDE-Kernel's two-pass family.  Dispatch at
                    # this product boundary rather than in the generic BioIR
                    # bridge: unified Fast installs this projected closure
                    # directly, so routing only in ``backends.bioir`` would
                    # leave the real OpenDDE training path unchanged.
                    from opendde_kernel.ops.flashpairformer_attention import (
                        flashpairformer_attention,
                    )

                    output = flashpairformer_attention(
                        q,
                        k,
                        v,
                        canonical_mask.to(dtype=torch.bool).contiguous(),
                        bias,
                        save_backward_state=differentiable,
                    )
                    return restore(output)
                # The packaged Flash-style derivative currently has no mask
                # input. It is correct for the accepted crop-training cells,
                # whose local rows are full length. Prefix-masked inference is
                # supported by the two-pass forward; differentiable padded
                # batches fail closed to BioIR instead of silently producing
                # gradients for masked keys.
                if differentiable and not bool(torch.all(lengths == q.shape[2]).item()):
                    return projected_triangle_attention(
                        query,
                        key,
                        value,
                        mask,
                        pair_bias,
                        _inf,
                        numerical_mode=policy.numerical_mode,
                        mask_is_left_aligned=mask_is_left_aligned,
                    )
                if differentiable:
                    # Keep the gate/output projection outside the custom
                    # derivative until the precise core's F+B gate passes.
                    output = two_pass_attention_training(
                        q,
                        k,
                        v,
                        bias.contiguous(),
                        lengths,
                        query_scale=1.0 / math.sqrt(hidden),
                    )
                else:
                    raw_gate = gate_cache[0]
                    if raw_gate is None:
                        raise RuntimeError("QKVG projection did not populate gate")
                    gate_projected = raw_gate.view(*raw_gate.shape[:-1], heads, hidden)
                    canonical_gate = (
                        gate_projected.unsqueeze(0).contiguous()
                        if gate_projected.ndim == 4
                        else gate_projected.contiguous()
                    )
                    if (
                        os.environ.get(
                            "LIFERNEL_RESEARCH_NATIVE_TWO_PASS_CONSUMER", "0"
                        )
                        == "1"
                    ):
                        from opendde_kernel.ops.native_triangle_attention import (
                            native_triangle_attention_canonical,
                        )

                        output = native_triangle_attention_canonical(
                            q,
                            k,
                            v,
                            canonical_mask.to(dtype=torch.bool),
                            bias,
                            strategy=2,
                            save_backward_state=False,
                        )
                        output = (
                            output.to(torch.bfloat16)
                            * torch.sigmoid(canonical_gate).to(torch.bfloat16)
                        ).to(torch.bfloat16)
                    else:
                        output = two_pass_attention_split(
                            q,
                            k,
                            v,
                            bias.contiguous(),
                            lengths,
                            query_scale=1.0 / math.sqrt(hidden),
                            num_stages=3,
                            num_warps=4,
                            block_n=research_two_pass_block_n,
                            consumer_block_n=(
                                128
                                if _research_index_selected(
                                    site_index,
                                    os.environ.get(
                                        "LIFERNEL_RESEARCH_PV_K128_MAIN_BLOCKS",
                                        "",
                                    ),
                                )
                                else int(
                                    os.environ.get(
                                        "LIFERNEL_RESEARCH_TWO_PASS_CONSUMER_BLOCK_N",
                                        str(research_two_pass_block_n),
                                    )
                                )
                            ),
                            gate=canonical_gate,
                        )
                return restore(output)

            def identity_gate(_query_input, _gate_weight, attention_output):
                return attention_output

            def cached_training_gate(_query_input, _gate_weight, attention_output):
                gate = gate_cache[0]
                if gate is None:
                    raise RuntimeError("QKVG projection did not populate gate")
                return attention_output * torch.sigmoid(gate)

            fusion.update(
                {
                    "_projected_attention_impl": projected_two_pass,
                    "_pack_triangle_bias": True,
                }
            )
            training_qkvg = torch.is_grad_enabled() and (
                product_two_pass_enabled
                or os.environ.get("LIFERNEL_RESEARCH_TWO_PASS_TRAINING_QKVG", "0")
                == "1"
            )
            if training_qkvg:
                # One differentiable wide GEMM replaces four independent
                # Q/K/V/gate projections.  Keep this behind a research gate:
                # the backward reduction order changes and must beat both the
                # complete-layer speed and gradient-error gates before it can
                # become a product contract.
                fusion.update(
                    {
                        "_qkv_projection_impl": qkvg_projection,
                        "_gated_linear_impl": cached_training_gate,
                    }
                )
            elif not torch.is_grad_enabled():
                fusion.update(
                    {
                        "_qkv_projection_impl": qkvg_projection,
                        # The legacy split consumer fuses the gate into its
                        # output.  FlashPairformer returns the plain attention
                        # value, so apply the gate once at the public module
                        # boundary instead of silently dropping it during the
                        # checkpoint no-grad pass.
                        "_gated_linear_impl": (
                            cached_training_gate
                            if _flashpairformer_requested()
                            else identity_gate
                        ),
                    }
                )
        else:
            fusion["_projected_attention_impl"] = functools.partial(
                projected_triangle_attention,
                numerical_mode=policy.numerical_mode,
                mask_is_left_aligned=mask_is_left_aligned,
            )
            if policy.numerical_mode is NumericalMode.FAST:
                training_direct_qkv = (
                    os.environ.get("LIFERNEL_RESEARCH_TRAINING_DIRECT_QKV", "0") == "1"
                    and torch.is_grad_enabled()
                )
                training_direct_qkvg = (
                    os.environ.get("LIFERNEL_RESEARCH_TRAINING_DIRECT_QKVG", "0") == "1"
                    and torch.is_grad_enabled()
                )
                training_torch_qkvg_packed_input = (
                    os.environ.get(
                        "LIFERNEL_RESEARCH_TRAINING_TORCH_QKVG_PACKED_INPUT",
                        "0",
                    )
                    == "1"
                    and torch.is_grad_enabled()
                )
                training_sigmoid_fusion = (
                    os.environ.get("LIFERNEL_RESEARCH_TRAINING_SIGMOID_FUSION", "0")
                    == "1"
                    and torch.is_grad_enabled()
                )
                training_bioir_gate_recompute = (
                    os.environ.get(
                        "LIFERNEL_RESEARCH_TRAINING_BIOIR_GATE_RECOMPUTE", "0"
                    )
                    == "1"
                    and torch.is_grad_enabled()
                )
                if training_sigmoid_fusion:
                    from opendde_kernel.ops.sigmoid_multiply import sigmoid_multiply

                    fusion["_sigmoid_multiply_impl"] = sigmoid_multiply
                if training_bioir_gate_recompute:
                    fusion["_gated_linear_impl"] = fused_gated_linear_training_recompute
                elif not torch.is_grad_enabled() and (
                    explicit_inference_enabled()
                    or not (x.requires_grad or weights.gate_weight.requires_grad)
                ):
                    fusion["_gated_linear_impl"] = fused_gated_linear
                packed_inference_qkvg = (
                    not torch.is_grad_enabled()
                    and chunk_size is None
                    and effective_bf16
                    and _flashpairformer_requested()
                    and os.environ.get("LIFERNEL_PACKED_QKVG_PROJECTION", "1") == "1"
                )
                if packed_inference_qkvg:
                    # One cuBLAS GEMM for q|k|v|gate instead of the packaged CUTLASS sm80 projection plus a separate gate
                    # GEMM (the sm80 kernel runs at ~300 TF/s on H200 where cuBLAS reaches ~630).  The FlashPairformer
                    # members read the [.., S, H, D] column views of the packed result in place, and the gate is applied
                    # with one fused sigmoid-multiply once the attention output is back.  Architecture-neutral: cuBLAS
                    # picks its kernel per device.
                    packed_qkvg_inference = _research_packed_qkvg_weight(weights)
                    inference_gate_cache: list[Any | None] = [None]
                    projection_width = int(weights.q_weight.shape[0])

                    def packed_qkvg_projection(query_input, _q_weight, _k_weight, _v_weight):
                        import torch.nn.functional as F

                        projected = F.linear(query_input, packed_qkvg_inference)
                        query, key, value, gate = projected.split((projection_width,) * 4, dim=-1)
                        inference_gate_cache[0] = gate
                        return query, key, value

                    def packed_qkvg_gate(_query_input, _gate_weight, attention_output):
                        gate = inference_gate_cache[0]
                        inference_gate_cache[0] = None
                        if gate is None:
                            raise RuntimeError("packed QKVG projection did not populate the gate")
                        from opendde_kernel.ops.diffusion_block_elementwise import gated

                        return gated(attention_output.reshape(gate.shape), gate)

                    fusion["_qkv_projection_impl"] = packed_qkvg_projection
                    fusion["_gated_linear_impl"] = packed_qkvg_gate
                    # opt-in (LIFERNEL_FP8=1 / LIFERNEL_FP8=triangle_attention): the packed q|k|v|gate GEMM and the output
                    # projection on e4m3 tensor cores with per-row activation / per-channel weight scales (numerics approx).
                    # ops.fp8_attention fuses the quantisation into the LayerNorm (+ bias) and gate passes and adds the pair
                    # residual in the fp8 output GEMM (full-row calls); ops.fp8_projection (separate quantise passes) serves
                    # the chunked path.
                    from opendde_kernel.ops import fp8_attention as _fp8_attention

                    fp8_hooks = None
                    if chunk_size is None and _fp8_attention.requested() and _fp8_attention.supported(x.device):
                        fp8_hooks = _fp8_attention.fp8_triangle_attention_hooks(
                            weights, x.device,
                            residual=residual if not torch.is_grad_enabled() else None, starting=starting,
                        )
                        if fp8_hooks is not None and residual is not None and not torch.is_grad_enabled():
                            fp8_residual_fused = True
                    if fp8_hooks is None:
                        from opendde_kernel.ops.fp8_projection import fp8_triangle_attention_hooks

                        fp8_hooks = fp8_triangle_attention_hooks(weights, x.device)
                    if fp8_hooks is not None:
                        fusion.update(fp8_hooks)
                    if (
                        fusion.get("_normalized_triangle_bias_impl") is None
                        and os.environ.get("LIFERNEL_TRITON_LAYERNORM", "1") == "1"
                    ):
                        # torch's LayerNorm under autocast writes an fp32 [N, N, C] tensor that every projection then casts
                        # back to bf16 (2.8 ms per direction at N=1204 on H200 for 0.55 ms of traffic).  One Triton pass with
                        # fp32 statistics writes the bf16 result directly; the bias projection stays the cuBLAS GEMM below --
                        # except where that 16-column GEMM is the expensive part: on the RTX PRO 5000 (cc 12.0) cuBLAS serves it
                        # with four 64x64-tile launches (6.9 ms per direction at N=1211, C=512, five times the operand's read time),
                        # so there the LayerNorm pass also computes the bias head-major while the rows are in registers
                        # (ops.triangle_bias_layernorm: same rounding points, fp32-accumulated dot; LIFERNEL_FUSED_LN_BIAS=1 forces
                        # it on every part, 0 disables it).
                        def triton_normalized(value, norm_weight, norm_bias, _bias_weight, eps):
                            # the row-blocked kernel of ops.row_layer_norm when it admits the input (1.26 vs 1.63 ms at N=1211,
                            # C=512 on the H20; strided / transposed input read in place), else the one-row-per-program kernel
                            from opendde_kernel.ops import row_layer_norm
                            from opendde_kernel.ops.diffusion_block_elementwise import layernorm_cast

                            if (row_layer_norm.source_norm_enabled()
                                    and value.dtype is torch.bfloat16 and not torch.is_grad_enabled()):
                                # This functional path bypasses OpenFoldLayerNorm.forward.
                                # Match its BF16 affine casts before the normalization;
                                # raw FP32 parameter storage is not its effective dtype.
                                return row_layer_norm.layer_norm_rows(
                                    value, norm_weight.to(value.dtype), norm_bias.to(value.dtype),
                                    eps, out_dtype=torch.bfloat16), None
                            if row_layer_norm.admits(value):
                                return row_layer_norm.layer_norm_rows(value, norm_weight, norm_bias, eps, out_dtype=torch.bfloat16), None
                            return layernorm_cast(value, norm_weight, eps, torch.bfloat16, bias=norm_bias), None

                        def fused_normalized_bias(value, norm_weight, norm_bias, bias_weight, eps):
                            from opendde_kernel.ops import triangle_bias_layernorm as _tb

                            if _tb.admits(value, bias_weight):
                                normalized, head_major = _tb.layer_norm_triangle_bias(value, norm_weight, norm_bias, eps, bias_weight)
                                return normalized, head_major.unsqueeze(-4)       # [.., 1, H, I, J], the attention consumer's layout
                            return triton_normalized(value, norm_weight, norm_bias, bias_weight, eps)

                        # Opt-in for now (LIFERNEL_FUSED_LN_BIAS=1): the kernel is 1.4 ms per direction faster than the LayerNorm +
                        # cuBLAS pair on the RTX PRO 5000, but its bias logits differ from cuBLAS's by one bf16 ulp in ~4e-4 of the
                        # elements, and on 7ait that moved one of five samples 2.0 A (CA RMSD) away from the stock run where the
                        # rest of this branch stays within 0.04-0.22 A.  Numerics class is unchanged (bf16 ulp); the default stays
                        # on the cuBLAS projection until a wider accuracy set says otherwise.
                        _fused_ln_bias = os.environ.get("LIFERNEL_FUSED_LN_BIAS", "0").strip().lower()
                        fusion["_normalized_triangle_bias_impl"] = (
                            fused_normalized_bias if _fused_ln_bias in ("1", "on", "true", "yes") else triton_normalized
                        )
                elif training_torch_qkvg_packed_input:
                    fusion["_qkv_projection_impl"] = torch_qkvg_packed_input_projection
                    fusion["_gated_linear_impl"] = direct_qkvg_gate
                elif training_direct_qkvg:
                    fusion["_qkv_projection_impl"] = direct_qkvg_projection
                    fusion["_gated_linear_impl"] = direct_qkvg_gate
                elif not torch.is_grad_enabled() or training_direct_qkv:
                    fusion["_qkv_projection_impl"] = direct_qkv_projection
    elif policy.backend is Backend.CUDA:
        import functools

        import torch

        from opendde_kernel.ops.bias_softmax import bias_softmax, mask_bias_softmax
        from opendde_kernel.ops.packed_qkv import packed_qkv_projection
        from opendde_kernel.ops.sigmoid_multiply import sigmoid_multiply

        def training_sigmoid_multiply(value, logits):
            if (
                torch.is_grad_enabled()
                and value.numel() * value.element_size()
                >= _TRAINING_SIGMOID_FUSION_MIN_BYTES
            ):
                return sigmoid_multiply(value, logits)
            return value * torch.sigmoid(logits)

        if not x.is_cuda or x.dtype not in {torch.float32, torch.bfloat16}:
            raise NotImplementedError(
                "CUDA Triangle Attention fusion requires FP32/BF16 CUDA input"
            )
        if (
            torch.is_autocast_enabled()
            and torch.get_autocast_dtype("cuda") != torch.bfloat16
        ):
            raise NotImplementedError(
                "CUDA Triangle Attention fusion only supports BF16 autocast"
            )
        if x.shape[-2] > 9216:
            raise NotImplementedError(
                "CUDA Triangle Attention fusion currently supports N <= 9216"
            )
        effective_bf16 = x.dtype is torch.bfloat16 or (
            torch.is_autocast_enabled()
            and torch.get_autocast_dtype("cuda") is torch.bfloat16
        )
        # The raw-mask boundary is also valid in training when the mask is
        # metadata: its autograd keeps the public softmax derivative and bias
        # reduction but removes the score-sized mask-bias allocation. QKV
        # preserves the public GEMM geometry; training storage reuse keeps
        # each original projection's independent cast-back gradient edge.
        # FP32 stays on Torch because the fused reduction is not a stable win
        # across both Triangle Attention directions on the frozen A800 matrix.
        if effective_bf16:
            raw_mask_is_fp32 = (
                x.dtype is torch.float32
                if mask is None
                else mask.dtype is torch.float32
            )
            fusion = {}
            # Share only conversion storage. Concatenating the output width
            # can change GEMM rounding even on full, aligned chunks.
            if not torch.is_grad_enabled():
                fusion["_qkv_projection_impl"] = packed_qkv_projection
            if raw_mask_is_fp32 and (mask is None or not mask.requires_grad):
                # One fused raw-mask/two-bias pass followed by Torch's
                # optimized row softmax is faster than the register-heavy
                # single-kernel family on the validated medium/large rows,
                # while retaining the same reduction tree and gradients.
                fusion["_mask_bias_softmax_impl"] = functools.partial(
                    mask_bias_softmax,
                    implementation="auto",
                )
            elif not torch.is_grad_enabled():
                fusion["_bias_softmax_impl"] = functools.partial(
                    bias_softmax,
                    implementation="auto",
                )
                # Each projected bias element is reused across triangle rows.
                # On wide BF16 rows, one N^2*H layout conversion avoids strided
                # reads in the N^3*H ordered-add pass. Values/GEMMs stay intact;
                # keep the training bias gradient graph and narrow path intact.
                fusion["_pack_triangle_bias"] = x.shape[-2] * 2 >= 1024
            # Autocast would make the same BF16 input separately for the
            # triangle-bias, Q, K, V and gate Linears.  Reuse one explicit
            # conversion without changing any GEMM shape or accumulation once
            # the avoided traffic amortizes the retained converted tensor.
            # This is based on actual local bytes (and therefore applies to
            # arbitrary N/P/C), not a sequence-length special case.  Paired
            # A800 measurements put the crossover between 128 and 176 MiB.
            projection_bytes = x.numel() * x.element_size()
            if (
                not torch.is_grad_enabled()
                and x.dtype is torch.float32
                and projection_bytes >= 160 * 1024**2
            ):
                fusion["_projection_input_impl"] = lambda normalized: normalized.to(
                    dtype=torch.bfloat16
                )
            fusion["_sigmoid_multiply_impl"] = training_sigmoid_multiply
            if torch.is_grad_enabled() and x.dtype is torch.float32:
                from opendde_kernel.ops.projection_input import shared_projection_linear

                fusion["_projection_linear_factory"] = shared_projection_linear

    from opendde_kernel.ops.source_attention_scope import active_site

    diagnostic_source_site = active_site()
    if diagnostic_source_site is not None and (
        policy.backend is not Backend.BIOIR or torch.is_grad_enabled()
    ):
        raise ValueError("scoped source attention requires BIOIR inference ownership and no_grad")
    if (policy.backend is Backend.BIOIR and not torch.is_grad_enabled()
            and (os.environ.get("LIFERNEL_SOURCE_ATTENTION", "0") == "1"
                 or diagnostic_source_site is not None)):
        # Cover both the product projected bridge and the optional two-pass
        # closure. Installing only inside the latter misses ordinary inference.
        previous_projected = fusion.get("_projected_attention_impl")
        if previous_projected is not None:
            def source_projected(query, key, value, local_mask, pair_bias, local_inf):
                if query.dtype is torch.bfloat16:
                    from opendde_kernel.ops.source_bf16_attention import STATS, projected_attention

                    if diagnostic_source_site is not None and float(local_inf) != 1e9:
                        raise ValueError("scoped source attention qualifies only consumer inf=1e9")
                    result = projected_attention(query, key, value, local_mask, pair_bias)
                    if diagnostic_source_site is not None:
                        STATS["msa_scoped_calls"] = STATS.get("msa_scoped_calls", 0) + 1
                        sites = STATS.setdefault("msa_scoped_sites", {})
                        sites[diagnostic_source_site] = sites.get(diagnostic_source_site, 0) + 1
                    return result
                if diagnostic_source_site is not None:
                    raise ValueError("scoped source attention qualifies only BF16 QKV")
                return previous_projected(query, key, value, local_mask, pair_bias, local_inf)

            fusion["_projected_attention_impl"] = source_projected
        elif diagnostic_source_site is not None:
            raise RuntimeError("MSA source-core intervention requires an existing projected member")

    residual_consumed = [fp8_residual_fused]
    if residual is not None and chunk_size is None and not torch.is_grad_enabled() and "_output_projection_impl" not in fusion:

        def fused_output_projection(update, output_weight, _residual=residual, _starting=starting, _consumed=residual_consumed):
            # the reference computes the ending node in the transposed layout: present the residual in the same row order
            residual_rows = _residual if _starting else _residual.transpose(-2, -3)
            weight = output_weight if output_weight.dtype is update.dtype else output_weight.to(update.dtype)
            _consumed[0] = True
            from opendde_kernel.ops import residual_projection as _rp

            if _rp.admits(update, weight, residual_rows):
                return _rp.projection_with_residual(update, weight, residual_rows)
            return torch.nn.functional.linear(update, weight) + residual_rows      # the same two roundings, two passes

        fusion["_output_projection_impl"] = fused_output_projection
    update = triangle_attention_update_torch(
        x,
        starting=starting,
        mask=mask,
        norm_weight=weights.norm_weight,
        norm_bias=weights.norm_bias,
        triangle_bias_weight=weights.triangle_bias_weight,
        q_weight=weights.q_weight,
        k_weight=weights.k_weight,
        v_weight=weights.v_weight,
        output_weight=weights.output_weight,
        gate_weight=weights.gate_weight,
        chunk_size=chunk_size,
        eps=eps,
        inf=inf,
        **fusion,
    )
    if residual is not None and not residual_consumed[0]:
        update = residual + update
    return update
