"""Drop-in OpenDDE training launcher with OpenDDE-Kernel 1xP preparation.

The original OpenDDE source and training arguments stay unchanged; only the
Python module used by ``torchrun`` changes::

    LIFERNEL_BACKEND=bioir torchrun --standalone --nproc_per_node 4 \
      -m opendde_kernel.integrations.opendde_train_runner <OpenDDE train args>

Fast is deliberately opt-in.  Its public default engine is OpenDDE-Kernel's own
two-pass forward/native backward; native BioIR remains an explicit comparison
route.  ``auto`` and ``torch`` execute the unmodified OpenDDE trainer, so
installing OpenDDE-Kernel cannot silently change the P=1 numerical baseline.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import types
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from importlib import import_module
from typing import Any

from opendde_kernel.integrations.opendde_config import (
    configure_opendde_component_profile,
    configure_opendde_environment,
    configure_opendde_task_kernels,
    ensure_cueq_legacy_triangle_api,
    resolve_opendde_launch_config,
    selected_component_fallback_backend,
    selected_task_backend,
)
from opendde_kernel.integrations.opendde_runner import resolve_backend

_CANDIDATE_DEFAULTS = {
    "LIFERNEL_TRAINING_RING_FAST_LOCAL_STARTING": "1",
    "LIFERNEL_TRAINING_RING_FAST_LOCAL_ENDING": "1",
    "LIFERNEL_TRAINING_BIOIR_CONSISTENT_BACKWARD": "1",
    "LIFERNEL_BIOIR_BACKWARD_ENGINE": "auto",
    "LIFERNEL_PACK_QKV_GRAD_GATHER": "auto",
    "FOLDCP_RING_LOCAL_WGRAD": "1",
    "FOLDCP_RING_LOCAL_WGRAD_FP32": "1",
}
_MISSING = object()
_FOLDCP_PARAMETER_GRAD_KEY = "FOLDCP_SHARD_PARAMETER_GRADS"


@contextmanager
def _preserve_process_rng_state():
    """Keep backend preparation invisible to the caller's sampling RNG.

    OpenDDE constructs its model before constructing the data iterator.  A
    backend adapter may import/compile helpers or materialize scratch tensors
    while it patches that model.  None of those implementation details may
    advance Python, NumPy, or Torch RNG streams, otherwise selecting OpenDDE-Kernel
    changes the training samples before the first optimized operator runs.
    """

    import random

    import numpy as np
    import torch

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_initialized()
        else None
    )
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


class _SavedTensorToken:
    """Opaque autograd payload used by the opt-in saved-state audit."""

    __slots__ = ("nbytes", "released", "tensor")

    def __init__(self, tensor: Any, nbytes: int) -> None:
        self.tensor = tensor
        self.nbytes = nbytes
        self.released = False


def _saved_tensor_audit(trainer: Any):
    """Measure graph-retained tensor bytes without copying tensor storage.

    The hook is diagnostic-only.  Returning a small token keeps the original
    tensor alive exactly as autograd would, while allowing us to decrement the
    live-byte counter when backward first unpacks that saved value.
    """

    if os.environ.get("LIFERNEL_AUDIT_SAVED_TENSORS", "0") != "1":
        return nullcontext()

    import torch

    state = {
        "live": 0,
        "peak": 0,
        "total": 0,
        "count": 0,
        "by_shape": defaultdict(lambda: [0, 0]),
    }

    def pack(tensor: Any) -> _SavedTensorToken:
        nbytes = tensor.numel() * tensor.element_size()
        state["live"] += nbytes
        state["peak"] = max(state["peak"], state["live"])
        state["total"] += nbytes
        state["count"] += 1
        key = (str(tensor.dtype), tuple(tensor.shape))
        values = state["by_shape"][key]
        values[0] += 1
        values[1] += nbytes
        return _SavedTensorToken(tensor, nbytes)

    def unpack(token: _SavedTensorToken):
        if not token.released:
            state["live"] -= token.nbytes
            token.released = True
        return token.tensor

    class _AuditContext:
        def __enter__(self):
            self._hooks = torch.autograd.graph.saved_tensors_hooks(pack, unpack)
            self._hooks.__enter__()
            return self

        def __exit__(self, exc_type, exc, traceback):
            try:
                return self._hooks.__exit__(exc_type, exc, traceback)
            finally:
                trainer.print(
                    "OpenDDE-Kernel saved-tensor audit: "
                    f"count={state['count']} total={state['total'] / 2**30:.3f}GiB "
                    f"peak_live={state['peak'] / 2**30:.3f}GiB "
                    f"remaining={state['live'] / 2**30:.3f}GiB"
                )
                ordered = sorted(
                    state["by_shape"].items(),
                    key=lambda item: item[1][1],
                    reverse=True,
                )[:20]
                for (dtype, shape), (count, nbytes) in ordered:
                    trainer.print(
                        "  saved "
                        f"count={count} bytes={nbytes / 2**30:.3f}GiB "
                        f"dtype={dtype} shape={shape}"
                    )

    return _AuditContext()


def _tensor_bytes(value: Any) -> int:
    """Return the storage traffic represented by tensors in ``value``."""

    import torch

    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (tuple, list)):
        return sum(_tensor_bytes(item) for item in value)
    return 0


def _install_collective_audit(trainer: Any) -> None:
    """Count distributed calls by their OpenDDE/OpenDDE-Kernel Python call site."""

    if os.environ.get("LIFERNEL_AUDIT_COLLECTIVES", "0") != "1":
        return

    import torch.distributed as dist

    names = (
        "all_gather",
        "all_gather_into_tensor",
        "all_to_all_single",
        "all_reduce",
        "reduce_scatter_tensor",
        "send",
        "recv",
        "isend",
        "irecv",
    )
    originals = {name: getattr(dist, name) for name in names if hasattr(dist, name)}
    counters: dict[tuple[str, str, int, str], list[int]] = defaultdict(
        lambda: [0, 0, 0]
    )

    def caller() -> tuple[str, int, str]:
        helper_functions = {
            "_all_gather_dim",
            "_gather_pair_rows_no_autograd",
            "_gather_rows_no_autograd",
            "audited",
            "collect",
            "collect_async",
            "forward",
            "backward",
        }
        frame = inspect.currentframe()
        try:
            frame = frame.f_back if frame is not None else None
            while frame is not None:
                filename = frame.f_code.co_filename
                if filename == __file__:
                    frame = frame.f_back
                    continue
                if "opendde" in filename or "opendde_kernel" in filename:
                    if frame.f_code.co_name in helper_functions:
                        frame = frame.f_back
                        continue
                    return filename, frame.f_lineno, frame.f_code.co_name
                frame = frame.f_back
        finally:
            del frame
        return "<external>", 0, "<unknown>"

    def make_wrapper(name: str, original: Any):
        def audited(*args: Any, **kwargs: Any) -> Any:
            filename, line, function = caller()
            input_bytes = _tensor_bytes(args[1:] if len(args) > 1 else args)
            output_bytes = _tensor_bytes(args[0]) if args else 0
            values = counters[(name, filename, line, function)]
            values[0] += 1
            values[1] += input_bytes
            values[2] += output_bytes
            return original(*args, **kwargs)

        return audited

    for name, original in originals.items():
        setattr(dist, name, make_wrapper(name, original))
    trainer._lifernel_collective_audit_originals = originals
    trainer._lifernel_collective_audit_counters = counters


def _restore_collective_audit(trainer: Any) -> None:
    originals = trainer.__dict__.pop("_lifernel_collective_audit_originals", None)
    counters = trainer.__dict__.pop("_lifernel_collective_audit_counters", None)
    if originals is None or counters is None:
        return

    import torch.distributed as dist

    for name, original in originals.items():
        setattr(dist, name, original)
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank != 0:
        return
    trainer.print("OpenDDE-Kernel collective audit (rank 0 local calls):")
    ordered = sorted(
        counters.items(),
        key=lambda item: (item[1][1] + item[1][2], item[1][0]),
        reverse=True,
    )
    for (name, filename, line, function), (count, input_bytes, output_bytes) in ordered:
        short = filename.rsplit("/", 3)[-1]
        trainer.print(
            "  "
            f"{name} calls={count} input={input_bytes / 2**30:.3f}GiB "
            f"output={output_bytes / 2**30:.3f}GiB "
            f"at {short}:{line}:{function}"
        )


def resolve_training_topology(trainer: Any) -> tuple[bool, int, int]:
    """Read OpenDDE's already-validated DP/CP topology."""

    stage2 = getattr(trainer, "_lifernel_stage2_topology", None)
    if stage2 is not None:
        return stage2.cp_size > 1, stage2.cp_size, stage2.dp_size
    foldcp = getattr(trainer, "foldcp_config", None)
    if foldcp is not None:
        cp_enabled = bool(foldcp.enabled and int(foldcp.size_cp) > 1)
        return cp_enabled, int(foldcp.size_cp), int(foldcp.size_dp)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return False, 1, world_size


def _apply_static_workload_plan(configs: Any) -> int | None:
    """Apply the explicit pre-launch accumulation plan to OpenDDE's config."""

    planned = os.environ.get("LIFERNEL_GRADIENT_ACCUMULATION_STEPS")
    if planned in {None, ""}:
        return None
    accumulation = int(planned)
    if accumulation < 1:
        raise ValueError(
            "LIFERNEL_GRADIENT_ACCUMULATION_STEPS must be positive"
        )
    configs.iters_to_accumulate = accumulation
    return accumulation


def _install_cueq_cp_parameter_grad_compatibility(
    trainer: Any, *, selected_backend: str | None, cp_enabled: bool
) -> None:
    """Keep coupled LayerNorm leaves valid without disabling CP sharding.

    OpenDDE normally assigns individual parameter gradients to CP ranks by
    parameter index.  A fused ``NativeLayerNormBackward`` cannot be asked for
    only one member of its weight/bias pair: PyTorch returns an empty gradient
    for the omitted leaf and rejects its shape.  The compatibility wrapper
    expands *only* an owner's one-dimensional, same-shape neighbouring leaves
    while evaluating autograd, then keeps and reduces only the original owner
    gradients.  This preserves OpenDDE's memory-saving parameter sharding;
    unlike the old ``FOLDCP_SHARD_PARAMETER_GRADS=0`` workaround it does not
    make P4/crop768 materialize every parameter gradient on every rank.
    """

    if not cp_enabled:
        return
    if os.environ.get(_FOLDCP_PARAMETER_GRAD_KEY) == "0":
        return

    stage2 = getattr(trainer, "_lifernel_stage2_topology", None)
    nocp = getattr(trainer, "_lifernel_nocp_topology", None)
    if stage2 is not None and selected_backend == "opendde_kernel":
        pairformer = import_module("opendde_kernel._vendor.opendde_foldcp.pairformer")
        label = "OpenDDE-Kernel Stage2"
    elif nocp is not None and selected_backend in {"torch", "cueq"}:
        # A noCP consumer's reference adapter below uses our vendored CP
        # replay, not a nonexistent opendde.distributed.foldcp module.  The
        # local Torch kernels have the same coupled LayerNorm leaves as cuEq:
        # omitting this guard lets one rank fail while peers await collectives.
        pairformer = import_module("opendde_kernel._vendor.opendde_foldcp.pairformer")
        label = f"{selected_backend} noCP"
    elif selected_backend == "cueq":
        try:
            pairformer = import_module("opendde.distributed.foldcp.pairformer")
        except ModuleNotFoundError as error:
            if error.name in {
                "opendde",
                "opendde.distributed",
                "opendde.distributed.foldcp",
                "opendde.distributed.foldcp.pairformer",
            }:
                return
            raise
        label = "cuEq"
    else:
        return
    function_name = "_canonical_or_cp_sharded_grads"
    original = getattr(pairformer, function_name, None)
    if not callable(original):
        return
    if getattr(original, "_lifernel_coupled_parameter_compatibility", False):
        return

    expected_parameters = (
        "full_output",
        "full_input",
        "parameters",
        "full_grad",
        "group",
    )
    if tuple(inspect.signature(original).parameters) != expected_parameters:
        raise RuntimeError(
            "unsupported OpenDDE CP parameter-gradient helper signature; "
            "OpenDDE-Kernel will not install an unverified compatibility patch"
        )

    def compatible_parameter_grads(
        full_output: Any,
        full_input: Any,
        parameters: tuple[Any, ...],
        full_grad: Any,
        group: Any,
    ) -> tuple[Any, tuple[Any, ...]]:
        import torch
        import torch.distributed as dist

        world_size = dist.get_world_size(group)
        sharding_enabled = getattr(
            pairformer,
            "_shard_parameter_grads_enabled",
            lambda _world_size, _parameters: False,
        )(world_size, parameters)
        if not sharding_enabled:
            return original(full_output, full_input, parameters, full_grad, group)

        rank = dist.get_rank(group)
        owned_indices = tuple(
            index for index in range(len(parameters)) if index % world_size == rank
        )
        if stage2 is not None or nocp is not None:
            # PyTorch 2.12 does not reliably release a replay graph when
            # ``autograd.grad`` is asked for only a subset of its parameter
            # leaves.  The resulting live tensors accumulate across the 52
            # Stage2 Pairformer blocks and make crop768 OOM in a later
            # Attention replay.  Differentiate every leaf so the graph is
            # retired at the module boundary, then communicate only this
            # rank's owner slice below.  This retains exact owner reduction
            # and bounded memory; parameter-gradient compute sharding is a
            # separate optimization gate.
            required_indices = set(range(len(parameters)))
        else:
            required_indices = set(owned_indices)
            for index in owned_indices:
                parameter = parameters[index]
                if parameter.ndim != 1:
                    continue
                for neighbour in (index - 1, index + 1):
                    if neighbour < 0 or neighbour >= len(parameters):
                        continue
                    peer = parameters[neighbour]
                    if (
                        peer.ndim == 1
                        and peer.shape == parameter.shape
                        and peer.dtype == parameter.dtype
                        and peer.device == parameter.device
                    ):
                        required_indices.add(neighbour)

        ordered_required = tuple(sorted(required_indices))
        required_parameters = tuple(parameters[index] for index in ordered_required)
        gradients = torch.autograd.grad(
            full_output,
            (full_input, *required_parameters),
            grad_outputs=full_grad,
        )
        input_gradient = gradients[0]
        gradients_by_index = dict(zip(ordered_required, gradients[1:], strict=True))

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
        for index in owned_indices:
            gradient = gradients_by_index[index]
            flat.narrow(0, offsets[index], gradient.numel()).copy_(gradient.reshape(-1))
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
        parameter_gradients = tuple(
            flat.narrow(0, offsets[index], parameter.numel()).view_as(parameter)
            for index, parameter in enumerate(parameters)
        )
        return input_gradient, parameter_gradients

    compatible_parameter_grads.__dict__["_lifernel_coupled_parameter_compatibility"] = (
        True
    )
    setattr(pairformer, function_name, compatible_parameter_grads)
    trainer._lifernel_cueq_cp_parameter_grad_module = pairformer
    trainer._lifernel_cueq_cp_parameter_grad_original = original
    trainer.print(
        f"OpenDDE-Kernel enabled scoped {label}+CP LayerNorm gradient compatibility "
        "without disabling parameter-gradient sharding"
    )


def _restore_cueq_cp_parameter_grad_compatibility(trainer: Any) -> None:
    pairformer = trainer.__dict__.pop("_lifernel_cueq_cp_parameter_grad_module", None)
    original = trainer.__dict__.pop("_lifernel_cueq_cp_parameter_grad_original", None)
    if pairformer is None or original is None:
        return
    pairformer._canonical_or_cp_sharded_grads = original


def _set_candidate_defaults(trainer: Any, *, cp_enabled: bool | None = None) -> None:
    defaults = dict(_CANDIDATE_DEFAULTS)
    if (
        getattr(trainer, "_lifernel_nocp_topology", None) is not None
        or getattr(trainer, "_lifernel_stage2_topology", None) is not None
    ):
        # PyTorch 2.12 keeps replay tensors alive across successive custom
        # autograd nodes when only owner-selected parameter leaves are
        # requested.  At P4/crop768 that grows the backward working set until
        # a later Attention softmax cannot allocate its temporary.  The full
        # parameter-gradient request has passed the real crop768 capacity
        # gate; keep it as the Stage2 correctness default until owner routing
        # is rewritten without subset-autograd lifetime coupling.
        defaults["FOLDCP_SHARD_PARAMETER_GRADS"] = "0"
        # At crop768 the unchunked 16-head exact Attention replay asks for a
        # roughly 19.5 GiB softmax temporary after the rest of the model has
        # already made about 60 GiB live.  Heads are mathematically
        # independent, so replay one head at a time.  This
        # changes launch granularity only; it does not change reductions or
        # cross-head ordering.
        defaults["FOLDCP_ATTN_HEAD_FORWARD_CHUNK"] = "1"
        # One BF16 head at crop768 still materializes about 1.63 GiB when all
        # 192 local outer rows are replayed together.  Outer rows are
        # independent Attention batches; 64-row replay lowers that temporary
        # to roughly 0.54 GiB without changing softmax/query reductions.
        # Backward replay is selected from the actual tensor shape in the
        # vendored Attention core.  A small full replay avoids hundreds of
        # Python/autograd fragments, while larger calls retain the validated
        # 1-head x 64-row capacity path.  Explicit environment overrides keep
        # precedence for diagnostics and deployment tuning.
        # Stage3's automatic canonical-global-chunk replay preserves P1 chunk
        # boundaries by assigning large global outer spans to each CP rank.
        # At Stage2 crop768 that path allocates a 10.12 GiB score workspace
        # per rank and defeats the capacity purpose of CP.  Keep backward on
        # the actual local row shard; numerical drift is measured explicitly
        # by the Stage2 Torch gate rather than hidden behind an OOM.
        defaults["FOLDCP_CANONICAL_CHUNK_ATTN_BACKWARD"] = "0"
        defaults["FOLDCP_SHARD_ATTN_CORE_BACKWARD"] = "1"
        # The vendored Stage3 prefetch chain stores autograd contexts in a
        # process-global device map.  Stage2 checkpoint replay can leave a
        # context that was never traversed as the predecessor of the next
        # optimizer step; reading its freed ``saved_tensors`` then raises
        # "backward through the graph a second time".  Disable only this
        # latency-hiding hint until the chain is made step-scoped.  It does
        # not change the Pairformer math or the bounded-memory CP path.
        defaults["FOLDCP_PREFETCH_BACKWARD_INPUT"] = "0"
    # Backend semantics must not depend on which public launcher happened to
    # prepare the trainer.  The unified API exports RESOLVED_MODE, while the
    # direct OpenDDE integration historically exported only NUMERICAL_MODE.
    # Requiring UNIFIED_API here silently disabled the validated P2/P4 Ring
    # capacity path for the latter entry point and made identical ``optimal``
    # requests differ (crop768 could then OOM during diffusion replay).
    task_backend = selected_task_backend("training")
    # An explicit task backend is authoritative even when the compatibility
    # module (rather than ``opendde_kernel.enable``) is the entry point.  That module
    # intentionally records RESOLVED_MODE=compatibility when LIFERNEL_ENABLE
    # is absent, but configure_opendde_environment has already resolved an
    # explicit OpenDDE-Kernel task to its fast numerical engine.
    resolved_mode = (
        os.environ.get("LIFERNEL_NUMERICAL_MODE", "fast")
        if task_backend == "opendde_kernel"
        else os.environ.get(
            "LIFERNEL_RESOLVED_MODE",
            os.environ.get("LIFERNEL_NUMERICAL_MODE", "fast"),
        )
    ).strip().lower()
    unified_fast = (
        task_backend == "opendde_kernel"
        and resolved_mode in {"fast", "optimal"}
    ) or (
        os.environ.get("LIFERNEL_UNIFIED_API") == "1"
        and os.environ.get("LIFERNEL_RESOLVED_MODE") == "fast"
    )
    # v0.4 closes both Pairformer Attention directions with OpenDDE-Kernel.  The
    # former starting-native/ending-cuEq split existed because the sharded
    # ending residual applied DropoutRowwise on the wrong layout; the
    # corrected axis now beats the same-cell cuEq output/input-gradient error
    # at P2/P4 while retaining the capacity path.
    defaults["LIFERNEL_BIOIR_ATTENTION_DIRECTIONS"] = "both"
    if unified_fast:
        # The packaged two-pass/native derivative is now the validated
        # OpenDDE-Kernel-owned route.  Keep cuDNN/BioIR available as explicit
        # comparison backends, but do not make the public one-switch API
        # depend on their opaque kernels.
        defaults["LIFERNEL_BIOIR_BACKWARD_ENGINE"] = "native"
        # Activation checkpoint executes its first forward under no_grad.
        # Pin training to the validated two-pass family so checkpoint replay
        # cannot switch operator families when grad mode changes.
        defaults["LIFERNEL_FAST_TWO_PASS"] = "1"
        defaults["LIFERNEL_OPENDDE_FAST_PACKED_TRIMUL_BACKWARD"] = "1"
        defaults["LIFERNEL_OPENDDE_FAST_PACKED_PAIR_TRANSITION"] = "1"
        defaults["LIFERNEL_SHARE_DIFFUSION_TRAINING_PAIR_CACHE"] = "auto"
        # The former channel-major LayerNorm default no longer matches the
        # accepted c_z=512 packed layout: it falls back rather than hitting
        # the CUDA kernel and adds latency plus allocator pressure.  Retain
        # the explicit research switch, but do not enable it in production.
    if cp_enabled is True and unified_fast:
        # A multi-rank public mode must use the capacity path rather than
        # silently replaying a replicated local graph.  Keep the two local
        # parameter-gradient path now keeps the fast local/Ring dInput while
        # replaying only the projection dWs that dominate distributed error in
        # canonical global order.  P2/P4 gates show lower aggregate error than
        # the same-cell cuEq reference without giving up the capacity path.
        defaults["LIFERNEL_TRAINING_TRUE_RING"] = "1"
        defaults["LIFERNEL_OPENDDE_FAST_LOCAL_PAIR_TRANSITION"] = "1"
        # PairTransition has no cross-row dependency.  Keep its source tensor
        # row-sharded in Fast mode instead of gathering N^2*C immediately
        # before a row-local MLP.  P2/N384 and P4/N768 preserve the accepted
        # forward/backward error while P2 removes another full-pair exchange.
        defaults["FOLDCP_CANONICAL_PAIR_TRANSITION"] = "0"
        defaults["LIFERNEL_OPENDDE_FAST_LOCAL_TRIMUL_PARAMETER_GRADIENTS"] = "1"
        defaults["LIFERNEL_OPENDDE_FAST_CANONICAL_PARAMETER_GRADIENTS"] = "1"
        # The no-FoldCP adapter selects this Ring TriMul family only when the
        # local row shard is large enough to amortise communication.  These
        # flags make that selected family genuinely local in both directions;
        # smaller P1/P2 shapes remain on the cuEq TriMul path.
        defaults["FOLDCP_EXACT_LOCAL_TRI_MUL_TRAINING"] = "1"
        defaults["FOLDCP_EXACT_RING_TRI_MUL_CONTRACTION"] = "1"
        defaults["FOLDCP_RING_TRI_MUL"] = "1"
        defaults["FOLDCP_RING_TRI_MUL_BACKWARD"] = "1"
        defaults["FOLDCP_RING_OWNER_WGRAD"] = "1"
        defaults["FOLDCP_LOCAL_TRI_MUL_EXACT"] = "1"
        defaults["FOLDCP_EXACT_OWNER_RING_TRAINING"] = "1"
        # Install the conditioning wrapper in automatic mode for every CP
        # training run.  The wrapper is a no-op for ordinary lengths and only
        # switches to bounded row slabs when the *actual* pair length/workset
        # crosses its capacity threshold.  This keeps the fast crop-384/544
        # path unchanged while making crop-768 capacity automatic rather than
        # a deployment-only manual switch.
        defaults["LIFERNEL_CHUNK_DIFFUSION_CONDITIONING"] = "auto"
        auxiliary_capacity = os.environ.get(
            "LIFERNEL_OPENDDE_AUXILIARY_CAPACITY_PATHS", "0"
        ).strip()
        if auxiliary_capacity not in {"0", "1"}:
            raise ValueError(
                "LIFERNEL_OPENDDE_AUXILIARY_CAPACITY_PATHS must be 0 or 1"
            )
        if auxiliary_capacity == "1":
            # These are explicit whole-model capacity fallbacks rather than
            # Pairformer optimizations.  Do not attach their replay cost to
            # the public Pairformer-only profile by default.  Deployments
            # that prefer maximum crop capacity over E2E speed can opt in.
            defaults["LIFERNEL_CHECKPOINT_DIFFUSION_PAIR_TRANSITIONS"] = "1"
            defaults["LIFERNEL_CHUNK_DIFFUSION_CONDITIONING"] = "1"
    previous: dict[str, str | None] = {}
    for key, value in defaults.items():
        if key not in os.environ:
            previous[key] = None
            os.environ[key] = value
    trainer._lifernel_environment_previous = previous


def _restore_candidate_defaults(trainer: Any) -> None:
    previous = getattr(trainer, "_lifernel_environment_previous", {})
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:  # Reserved for a future caller-owned override snapshot.
            os.environ[key] = value
    trainer.__dict__.pop("_lifernel_environment_previous", None)


def _acceptance_snapshot(trainer: Any, *, kind: str) -> None:
    """Write a Triangle-Attention reproducibility certificate for one step.

    The SHA-256 covers every raw Triangle Attention parameter/gradient byte.
    Hashing the complete billion-parameter model made the acceptance trace
    CPU-bound while adding no evidence for this stage's minimal acceptance
    unit.  Full-model training trajectory is still covered by the E2E losses.
    A bounded deterministic sample is retained so fast routes can be compared
    quantitatively instead of yielding only a mismatched digest.  This is
    enabled only for precision jobs and is never included in performance
    timing.
    """

    path = os.environ.get("LIFERNEL_ACCEPTANCE_TRACE_PATH")
    if not path:
        return
    import torch

    digest = hashlib.sha256()
    tensor_count = 0
    numel = 0
    finite = True
    samples = []
    optimizer = getattr(trainer, "optimizer", None)
    for name, parameter in trainer.raw_model.named_parameters():
        if "tri_att" not in name and "triangle_attention" not in name:
            continue
        if kind == "optimizer":
            state = optimizer.state.get(parameter, {}) if optimizer is not None else {}
            named_values = tuple(
                (state_name, state_value)
                for state_name, state_value in sorted(state.items())
                if isinstance(state_value, torch.Tensor)
                and state_name in {"exp_avg", "exp_avg_sq"}
            )
        else:
            value = parameter.grad if kind == "gradient" else parameter
            named_values = ((kind, value),) if value is not None else ()
        for state_name, value in named_values:
            detached = value.detach().contiguous()
        # Flatten first because PyTorch cannot reinterpret a scalar directly
        # as a smaller element type.
            raw = detached.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
            qualified_name = f"{name}:{state_name}" if kind == "optimizer" else name
            digest.update(qualified_name.encode("utf-8"))
            digest.update(str(detached.dtype).encode("ascii"))
            digest.update(str(tuple(detached.shape)).encode("ascii"))
            digest.update(raw)
            tensor_count += 1
            numel += detached.numel()
            finite = finite and bool(torch.isfinite(detached).all())
            flat = detached.reshape(-1)
            count = min(16, flat.numel())
            if count:
                indices = (
                    torch.linspace(
                        0,
                        flat.numel() - 1,
                        count,
                        device=flat.device,
                        dtype=torch.float64,
                    )
                    .round()
                    .to(torch.long)
                )
                raw_values = flat.index_select(0, indices).float().cpu().tolist()
                # Keep the precision job alive when a candidate produces a
                # non-finite gradient.  The certificate already records
                # ``finite=False``; encode sampled non-finite values as JSON null
                # instead of letting strict JSON serialization hide the actual
                # numerical failure behind a tracing exception.
                values = [
                    value if math.isfinite(value) else None for value in raw_values
                ]
                samples.append(
                    {
                        "name": qualified_name,
                        "numel": flat.numel(),
                        "values": values,
                    }
                )
    record = {
        "kind": kind,
        "step": int(getattr(trainer, "step", -1)),
        "sha256": digest.hexdigest(),
        "tensor_count": tensor_count,
        "numel": numel,
        "finite": finite,
        "triangle_samples": samples,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")


def _install_acceptance_trace(trainer: Any) -> None:
    if not os.environ.get("LIFERNEL_ACCEPTANCE_TRACE_PATH"):
        return
    trainer_class = type(trainer)
    original_update = trainer_class.update
    original_optimizer_step = trainer_class._run_optimizer_step
    trainer._lifernel_trace_class = trainer_class
    trainer._lifernel_trace_original_update = original_update
    trainer._lifernel_trace_original_optimizer_step = original_optimizer_step

    def traced_update(self: Any) -> Any:
        # AF3Trainer calls update after GradScaler.unscale_, so this snapshot is
        # the exact pre-clipping gradient state used by the optimizer.
        _acceptance_snapshot(self, kind="gradient")
        # ``update`` returns the gradient norm consumed by OpenDDE's optimizer
        # guard.  The trace wrapper must be observational only: dropping this
        # value turns a valid step into ``torch.isfinite(None)`` for every
        # backend whenever acceptance tracing is enabled.
        return original_update(self)

    def traced_optimizer_step(self: Any) -> bool:
        updated = original_optimizer_step(self)
        _acceptance_snapshot(self, kind="weight")
        _acceptance_snapshot(self, kind="optimizer")
        return updated

    trainer_class.update = traced_update
    trainer_class._run_optimizer_step = traced_optimizer_step


def _restore_acceptance_trace(trainer: Any) -> None:
    trainer_class = trainer.__dict__.pop("_lifernel_trace_class", None)
    original_update = trainer.__dict__.pop("_lifernel_trace_original_update", None)
    original_optimizer_step = trainer.__dict__.pop(
        "_lifernel_trace_original_optimizer_step", None
    )
    if trainer_class is not None and original_update is not None:
        trainer_class.update = original_update
    if trainer_class is not None and original_optimizer_step is not None:
        trainer_class._run_optimizer_step = original_optimizer_step


def _install_checkpoint_suppression(trainer: Any) -> None:
    """Suppress the mandatory final 1B-parameter checkpoint in matrix jobs."""

    if os.environ.get("LIFERNEL_DISABLE_CHECKPOINT", "0") != "1":
        return
    trainer._lifernel_previous_save_checkpoint = trainer.__dict__.get(
        "save_checkpoint", _MISSING
    )

    def skip_checkpoint() -> None:
        trainer.print("OpenDDE-Kernel acceptance matrix: skipped full checkpoint")

    trainer.save_checkpoint = skip_checkpoint


def _restore_checkpoint_suppression(trainer: Any) -> None:
    if "_lifernel_previous_save_checkpoint" not in trainer.__dict__:
        return
    previous = trainer.__dict__.pop("_lifernel_previous_save_checkpoint", _MISSING)
    if previous is _MISSING:
        trainer.__dict__.pop("save_checkpoint", None)
    else:
        trainer.save_checkpoint = previous


def _install_evaluation_suppression(trainer: Any) -> None:
    """Skip final evaluation only in explicit one-step acceptance jobs."""

    if os.environ.get("LIFERNEL_DISABLE_EVAL", "0") != "1":
        return
    trainer._lifernel_previous_evaluate = trainer.__dict__.get("evaluate", _MISSING)

    def skip_evaluation(*_args: Any, **_kwargs: Any) -> None:
        trainer.print("OpenDDE-Kernel acceptance matrix: skipped final evaluation")

    trainer.evaluate = skip_evaluation


def _restore_evaluation_suppression(trainer: Any) -> None:
    if "_lifernel_previous_evaluate" not in trainer.__dict__:
        return
    previous = trainer.__dict__.pop("_lifernel_previous_evaluate", _MISSING)
    if previous is _MISSING:
        trainer.__dict__.pop("evaluate", None)
    else:
        trainer.evaluate = previous


def _install_nonfinite_gradient_guard(trainer: Any) -> None:
    """Optionally fail before grad clipping can spread one invalid gradient.

    This diagnostic is deliberately opt-in and runs after GradScaler unscale,
    immediately before OpenDDE's clipping step.  Reporting parameter names at
    that point distinguishes a kernel-local backward failure from the later
    all-parameter NaN contamination caused by a non-finite global norm.
    """

    if os.environ.get("LIFERNEL_FAIL_ON_NONFINITE_GRAD", "0") != "1":
        return
    import torch

    if os.environ.get("LIFERNEL_DETECT_ANOMALY", "0") == "1":
        trainer._lifernel_previous_anomaly_mode = torch.is_anomaly_enabled()
        torch.autograd.set_detect_anomaly(True)
    trainer_class = type(trainer)
    original_train_step = getattr(trainer_class, "train_step", None)
    original_update = trainer_class.update
    original_optimizer_step = trainer_class._run_optimizer_step
    trainer._lifernel_gradient_guard_class = trainer_class
    if original_train_step is not None:
        trainer._lifernel_original_train_step = original_train_step
    trainer._lifernel_original_update = original_update
    trainer._lifernel_original_optimizer_step = original_optimizer_step

    def traced_train_step(self: Any, batch: Any, is_update_step: bool) -> Any:
        formatter = getattr(self, "_format_train_batch_context", None)
        self._lifernel_current_batch_context = (
            formatter(batch) if callable(formatter) else "unavailable"
        )
        return original_train_step(self, batch, is_update_step)

    def guarded_update(self: Any) -> Any:
        invalid: list[str] = []
        for name, parameter in self.raw_model.named_parameters():
            gradient = parameter.grad
            if gradient is not None and not bool(torch.isfinite(gradient).all()):
                invalid.append(name)
        self.print(f"OpenDDE-Kernel gradient guard before clipping: invalid={len(invalid)}")
        if invalid:
            preview = ", ".join(invalid[:20])
            raise FloatingPointError(
                "non-finite gradients before clipping: "
                f"count={len(invalid)}, "
                f"batch=({getattr(self, '_lifernel_current_batch_context', 'unavailable')}), "
                f"first=[{preview}]"
            )
        # Preserve OpenDDE's gradient-norm return value.  Dropping it makes
        # the caller pass ``None`` to ``torch.isfinite`` even when every
        # gradient is valid, turning this opt-in diagnostic into a failure.
        update_result = original_update(self)

        invalid_after_clip = []
        for name, parameter in self.raw_model.named_parameters():
            gradient = parameter.grad
            if gradient is not None and not bool(torch.isfinite(gradient).all()):
                invalid_after_clip.append(name)
        self.print(
            f"OpenDDE-Kernel gradient guard after clipping: invalid={len(invalid_after_clip)}"
        )
        if invalid_after_clip:
            preview = ", ".join(invalid_after_clip[:20])
            raise FloatingPointError(
                "non-finite gradients after clipping: "
                f"count={len(invalid_after_clip)}, first=[{preview}]"
            )
        return update_result

    def guarded_optimizer_step(self: Any) -> bool:
        updated = original_optimizer_step(self)
        invalid_parameters = [
            name
            for name, parameter in self.raw_model.named_parameters()
            if not bool(torch.isfinite(parameter).all())
        ]
        self.print(
            "OpenDDE-Kernel gradient guard after optimizer: "
            f"invalid={len(invalid_parameters)}"
        )
        if invalid_parameters:
            preview = ", ".join(invalid_parameters[:20])
            raise FloatingPointError(
                "non-finite parameters after optimizer step: "
                f"count={len(invalid_parameters)}, first=[{preview}]"
            )
        return updated

    if original_train_step is not None:
        trainer_class.train_step = traced_train_step
    trainer_class.update = guarded_update
    trainer_class._run_optimizer_step = guarded_optimizer_step


def _restore_nonfinite_gradient_guard(trainer: Any) -> None:
    previous_anomaly_mode = trainer.__dict__.pop(
        "_lifernel_previous_anomaly_mode", None
    )
    if previous_anomaly_mode is not None:
        import torch

        torch.autograd.set_detect_anomaly(previous_anomaly_mode)
    trainer_class = trainer.__dict__.pop("_lifernel_gradient_guard_class", None)
    original_update = trainer.__dict__.pop("_lifernel_original_update", None)
    original_train_step = trainer.__dict__.pop(
        "_lifernel_original_train_step", None
    )
    original_optimizer_step = trainer.__dict__.pop(
        "_lifernel_original_optimizer_step", None
    )
    if trainer_class is not None and original_train_step is not None:
        trainer_class.train_step = original_train_step
    if trainer_class is not None and original_update is not None:
        trainer_class.update = original_update
    if trainer_class is not None and original_optimizer_step is not None:
        trainer_class._run_optimizer_step = original_optimizer_step


def _install_memory_stage_audit(trainer: Any) -> None:
    """Attribute allocator peaks to forward, loss, backward, and optimizer."""

    if os.environ.get("LIFERNEL_AUDIT_MEMORY_STAGES", "0") != "1":
        return
    import torch

    originals = {}
    history_path = os.environ.get("LIFERNEL_AUDIT_MEMORY_HISTORY_PATH")
    if history_path:
        # Every CP worker reaches the failure handler.  A shared snapshot path
        # makes ranks race while serialising different allocator states and
        # frequently leaves an unreadable pickle.  Allow an explicit format
        # field and make a plain path rank-local automatically.
        rank = os.environ.get("RANK", "0")
        local_rank = os.environ.get("LOCAL_RANK", rank)
        rendered_path = history_path.format(rank=rank, local_rank=local_rank)
        if (
            int(os.environ.get("WORLD_SIZE", "1")) > 1
            and rendered_path == history_path
        ):
            stem, suffix = os.path.splitext(rendered_path)
            rendered_path = f"{stem}.rank{rank}{suffix}"
        history_path = rendered_path
        trainer._lifernel_memory_history_path = history_path
        history_entries = int(
            os.environ.get("LIFERNEL_AUDIT_MEMORY_HISTORY_MAX_ENTRIES", "200000")
        )
        torch.cuda.memory._record_memory_history(
            context="all", stacks="python", max_entries=history_entries
        )
        trainer._lifernel_memory_history_enabled = True

    def report(self: Any, stage: str) -> None:
        torch.cuda.synchronize()
        self.print(
            "OpenDDE-Kernel memory-stage audit: "
            f"stage={stage} allocated={torch.cuda.memory_allocated() / 2**30:.3f}GiB "
            f"reserved={torch.cuda.memory_reserved() / 2**30:.3f}GiB "
            f"peak_allocated={torch.cuda.max_memory_allocated() / 2**30:.3f}GiB "
            f"peak_reserved={torch.cuda.max_memory_reserved() / 2**30:.3f}GiB"
        )
        dump_stage = os.environ.get(
            "LIFERNEL_AUDIT_MEMORY_HISTORY_DUMP_STAGE", "failure"
        )
        if stage == dump_stage and history_path:
            torch.cuda.memory._dump_snapshot(history_path)
            self.print(f"OpenDDE-Kernel memory history: {history_path}")
            torch.cuda.memory._record_memory_history(enabled=None)
            self.__dict__.pop("_lifernel_memory_history_enabled", None)
        torch.cuda.reset_peak_memory_stats()

    for name, stage in (("model_forward", "forward"), ("get_loss", "loss")):
        original = getattr(trainer, name)
        originals[name] = trainer.__dict__.get(name, _MISSING)

        def make_wrapper(bound: Any, label: str):
            def wrapped(self: Any, *args: Any, **kwargs: Any):
                torch.cuda.reset_peak_memory_stats()
                value = bound(*args, **kwargs)
                report(self, label)
                return value

            return wrapped

        setattr(trainer, name, types.MethodType(make_wrapper(original, stage), trainer))

    original_optimizer = trainer._run_optimizer_step
    originals["_run_optimizer_step"] = trainer.__dict__.get(
        "_run_optimizer_step", _MISSING
    )

    def optimizer_wrapper(self: Any, *args: Any, **kwargs: Any):
        # The previous reset happens when get_loss returns.  Everything since
        # then is the backward pass up to this optimizer boundary.
        report(self, "backward")
        value = original_optimizer(*args, **kwargs)
        report(self, "optimizer")
        return value

    trainer._run_optimizer_step = types.MethodType(optimizer_wrapper, trainer)
    trainer._lifernel_memory_audit_originals = originals


def _restore_memory_stage_audit(trainer: Any) -> None:
    if trainer.__dict__.pop("_lifernel_memory_history_enabled", False):
        import torch

        torch.cuda.memory._record_memory_history(enabled=None)
    trainer.__dict__.pop("_lifernel_memory_history_path", None)
    originals = trainer.__dict__.pop("_lifernel_memory_audit_originals", None)
    if originals is None:
        return
    for name, previous in originals.items():
        if previous is _MISSING:
            trainer.__dict__.pop(name, None)
        else:
            setattr(trainer, name, previous)


def _install_diffusion_pair_transition_checkpoint(trainer: Any) -> None:
    """Checkpoint the two quadratic diffusion-conditioning transitions.

    OpenDDE already checkpoints ``DiffusionConditioning.prepare_cache``.  At
    crop 768 its backward replay nevertheless retains the first transition's
    intermediates while materializing the second transition's roughly 1 GiB
    projection, which is the measured P4 capacity peak.  Nesting a
    non-reentrant checkpoint at the two transition boundaries preserves the
    operator sequence and values while trading one bounded recomputation for
    the otherwise-live hidden activations.

    The unified CP fast mode enables this by default after the crop-768
    capacity gate; callers may still explicitly set the environment variable
    to ``0`` for diagnosis.
    """

    setting = os.environ.get(
        "LIFERNEL_CHECKPOINT_DIFFUSION_PAIR_TRANSITIONS", "0"
    ).strip()
    if setting not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_CHECKPOINT_DIFFUSION_PAIR_TRANSITIONS must be 0 or 1"
        )
    if setting == "0":
        return

    import torch
    from torch.utils.checkpoint import checkpoint

    originals: list[tuple[Any, Any]] = []
    suffixes = (
        "diffusion_conditioning.transition_z1",
        "diffusion_conditioning.transition_z2",
    )
    for name, module in trainer.raw_model.named_modules():
        if not name.endswith(suffixes):
            continue
        original = module.forward

        def checkpointed(self: Any, x: Any, _original=original):
            if torch.is_grad_enabled() and x.requires_grad:
                return checkpoint(
                    _original,
                    x,
                    use_reentrant=False,
                )
            return _original(x)

        module.forward = types.MethodType(checkpointed, module)
        originals.append((module, original))

    if not originals:
        raise RuntimeError(
            "could not find OpenDDE diffusion conditioning pair transitions"
        )
    trainer._lifernel_diffusion_transition_originals = originals


def _restore_diffusion_pair_transition_checkpoint(trainer: Any) -> None:
    originals = trainer.__dict__.pop(
        "_lifernel_diffusion_transition_originals", ()
    )
    for module, original in originals:
        module.forward = original


def _diffusion_conditioning_tile_rows(
    module: Any,
    relp_feature: Any,
    z_trunk: Any,
    *,
    tile_bytes: int,
) -> tuple[int, int]:
    """Return a row tile and the conservative full temporary-byte estimate.

    ``DiffusionConditioning.prepare_cache`` is row-separable until its final
    return.  During checkpoint replay the stock implementation nevertheless
    materialises the projected trunk, relative-position projection, concat,
    LayerNorm output, projection output, and both Transition workspaces at
    full ``N x N`` shape.  The allocator history from the crop-768 P4 gate
    attributed several simultaneous 2--3 GiB allocations to exactly those
    lines.

    The factor below is a deliberately conservative *workspace* model, not a
    claim about tensor liveness inside every PyTorch release.  Its purpose is
    to derive a shape-independent row tile from a byte budget; it must never
    be used as reported memory telemetry.
    """

    import torch

    if not isinstance(relp_feature, torch.Tensor) or not isinstance(
        z_trunk, torch.Tensor
    ):
        return 0, 0
    if relp_feature.ndim < 3 or z_trunk.ndim < 3:
        return 0, 0
    rows = int(z_trunk.shape[-3])
    cols = int(z_trunk.shape[-2])
    if rows <= 0 or cols <= 0 or int(relp_feature.shape[-3]) != rows:
        return 0, 0
    output_channels = int(getattr(module, "c_z_pair_diffusion", z_trunk.shape[-1]))
    element_bytes = max(relp_feature.element_size(), z_trunk.element_size())
    # projected trunk + relpe + concat/LN + output + two Transition workspaces
    working_channels = 16 * output_channels
    bytes_per_row = max(1, cols * working_channels * element_bytes)
    full_temporary_bytes = rows * bytes_per_row
    tile_rows = max(1, min(rows, tile_bytes // bytes_per_row))
    # Tensor-core friendly row groups without encoding any input-size special
    # case.  Small budgets still retain at least one row.
    if tile_rows >= 8:
        tile_rows = max(8, (tile_rows // 8) * 8)
    return tile_rows, full_temporary_bytes


def _install_diffusion_conditioning_row_checkpoint(trainer: Any) -> None:
    """Bound DiffusionConditioning replay memory by checkpointing row slabs.

    The ordinary, no-grad checkpoint forward remains byte-for-byte the stock
    OpenDDE call.  Only the grad-enabled replay is divided along the pair-row
    dimension, whose operations are independent.  Each slab is itself a
    non-reentrant checkpoint, so backward never retains every slab's concat,
    LayerNorm, projection, and Transition temporaries simultaneously.

    This is an evidence-based capacity fix for the crop-768 P4 gate.  It does
    not shard the returned conditioning tensor and therefore does not claim a
    new asymptotic output-memory bound.
    """

    enabled = os.environ.get(
        "LIFERNEL_CHUNK_DIFFUSION_CONDITIONING", "0"
    ).strip()
    if enabled not in {"0", "1", "auto"}:
        raise ValueError(
            "LIFERNEL_CHUNK_DIFFUSION_CONDITIONING must be 0, 1, or auto"
        )
    if enabled == "0":
        return

    import torch
    from torch.utils.checkpoint import checkpoint

    tile_bytes = int(
        os.environ.get(
            "LIFERNEL_DIFFUSION_CONDITIONING_TILE_BYTES", str(384 * 2**20)
        )
    )
    min_workset_bytes = int(
        os.environ.get(
            "LIFERNEL_DIFFUSION_CONDITIONING_MIN_WORKSET_BYTES", str(1024 * 2**20)
        )
    )
    auto_min_workset_bytes = int(
        os.environ.get(
            "LIFERNEL_DIFFUSION_CONDITIONING_AUTO_MIN_WORKSET_BYTES",
            str(12 * 2**30),
        )
    )
    auto_min_rows = int(
        os.environ.get("LIFERNEL_DIFFUSION_CONDITIONING_AUTO_MIN_ROWS", "704")
    )
    large_workset_bytes = int(
        os.environ.get(
            "LIFERNEL_DIFFUSION_CONDITIONING_LARGE_WORKSET_BYTES",
            str(24 * 2**30),
        )
    )
    large_tile_bytes = int(
        os.environ.get(
            "LIFERNEL_DIFFUSION_CONDITIONING_LARGE_TILE_BYTES",
            str(96 * 2**20),
        )
    )
    finite_fallback = os.environ.get(
        "LIFERNEL_DIFFUSION_CONDITIONING_FINITE_FALLBACK", "0"
    ).strip().lower()
    if (
        tile_bytes <= 0
        or min_workset_bytes < 0
        or auto_min_workset_bytes < 0
        or auto_min_rows < 1
        or large_workset_bytes < 0
        or large_tile_bytes <= 0
        or finite_fallback not in {"0", "1", "auto"}
    ):
        raise ValueError(
            "invalid diffusion-conditioning byte/row/finiteness settings"
        )

    candidates = [
        module
        for name, module in trainer.raw_model.named_modules()
        if name.endswith("diffusion_conditioning")
        and callable(getattr(module, "prepare_cache", None))
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            "expected exactly one OpenDDE diffusion conditioning module, "
            f"found {len(candidates)}"
        )
    module = candidates[0]
    original = module.prepare_cache
    original_accepts_inplace_safe = (
        "inplace_safe" in inspect.signature(original).parameters
    )
    reported = False
    report = getattr(trainer, "print", lambda *_args, **_kwargs: None)

    def call_original(relp_feature: Any, z_trunk: Any, *, inplace_safe: bool):
        if original_accepts_inplace_safe:
            return original(
                relp_feature,
                z_trunk,
                inplace_safe=inplace_safe,
            )
        return original(relp_feature, z_trunk)

    def row_checkpointed(
        self: Any,
        relp_feature: Any,
        z_trunk: Any,
        inplace_safe: bool = False,
    ):
        nonlocal reported
        if (
            inplace_safe
            or not isinstance(relp_feature, torch.Tensor)
            or not isinstance(z_trunk, torch.Tensor)
        ):
            return call_original(
                relp_feature,
                z_trunk,
                inplace_safe=inplace_safe,
            )

        tile_rows, full_workset = _diffusion_conditioning_tile_rows(
            self,
            relp_feature,
            z_trunk,
            tile_bytes=tile_bytes,
        )
        # At the largest real crop the retained full output leaves only a few
        # MiB for each Transition workspace.  Select a smaller slab from the
        # measured full-workset size rather than hard-coding a crop or CP
        # degree.  Medium shapes keep the throughput-oriented default tile.
        if full_workset >= large_workset_bytes:
            tile_rows, _ = _diffusion_conditioning_tile_rows(
                self,
                relp_feature,
                z_trunk,
                tile_bytes=min(tile_bytes, large_tile_bytes),
            )
        rows = int(z_trunk.shape[-3]) if z_trunk.ndim >= 3 else 0
        workset_threshold = (
            auto_min_workset_bytes if enabled == "auto" else min_workset_bytes
        )
        if (
            tile_rows <= 0
            or tile_rows >= rows
            or full_workset < workset_threshold
            or (enabled == "auto" and rows < auto_min_rows)
        ):
            return call_original(relp_feature, z_trunk, inplace_safe=False)

        if not reported:
            report(
                "OpenDDE-Kernel bounded DiffusionConditioning replay: "
                f"rows={rows}, row_tile={tile_rows}, "
                f"estimated_full_workset={full_workset / 2**30:.3f}GiB, "
                f"tile_budget={tile_bytes / 2**20:.0f}MiB"
            )
            reported = True

        def prepare_row_slab(relp_slab: Any, z_slab: Any):
            z_pair_trunk = z_slab
            if self.compress_pair_z:
                z_pair_trunk = self.linear_no_bias_z_trunk(
                    self.layernorm_z_trunk(z_slab)
                )
            relp_projected = self.relpe(relp_slab)
            pair_z = torch.cat((z_pair_trunk, relp_projected), dim=-1)
            pair_z = self.linear_no_bias_z(self.layernorm_z(pair_z))
            pair_z = pair_z + self.transition_z1(pair_z)
            pair_z = pair_z + self.transition_z2(pair_z)
            return pair_z

        # OpenDDE's outer activation checkpoint executes its first forward
        # under no_grad.  Large full-crop samples can exhaust memory in that
        # first pass before the previously bounded backward replay is ever
        # reached.  Stream the same row-separable operations directly into the
        # final output tensor in no-grad mode, so only one slab workspace is
        # live.  The grad-enabled replay below retains the checkpointed slabs
        # needed for parameter and input gradients.
        if not torch.is_grad_enabled():
            result = None
            for start in range(0, rows, tile_rows):
                stop = min(rows, start + tile_rows)
                slab = prepare_row_slab(
                    relp_feature[..., start:stop, :, :],
                    z_trunk[..., start:stop, :, :],
                )
                if result is None:
                    output_shape = list(slab.shape)
                    output_shape[-3] = rows
                    result = slab.new_empty(output_shape)
                result[..., start:stop, :, :].copy_(slab)
            assert result is not None
            return result

        result = None
        for start in range(0, rows, tile_rows):
            stop = min(rows, start + tile_rows)
            relp_slab = relp_feature[..., start:stop, :, :]
            z_slab = z_trunk[..., start:stop, :, :]
            slab = checkpoint(
                prepare_row_slab,
                relp_slab,
                z_slab,
                use_reentrant=False,
            )
            if result is None:
                output_shape = list(slab.shape)
                output_shape[-3] = rows
                result = slab.new_empty(output_shape)
            # CopySlices remains differentiable.  Writing each checkpointed
            # slab directly into its final storage avoids the former peak in
            # which every slab output and a second full ``torch.cat`` result
            # coexisted.  The row order and per-row operator sequence remain
            # unchanged.
            result[..., start:stop, :, :].copy_(slab)
        assert result is not None

        # The bounded replay path is an optional memory optimization.  On a
        # small set of large real samples, an upstream fused/cache producer
        # has returned an all-nonfinite slab even though the original
        # DiffusionConditioning implementation is finite.  Do not let that
        # value reach the diffusion loop and turn the whole prediction into
        # NaN.  ``auto`` limits the check to the same large-workset regime in
        # which this path is selected; normal finite runs pay only one linear
        # isfinite scan of the returned tensor.  The fallback is deliberately
        # to the untouched OpenDDE implementation, preserving its numerics.
        check_finite = finite_fallback == "1" or (
            finite_fallback == "auto"
            and rows >= auto_min_rows
            and full_workset >= auto_min_workset_bytes
        )
        if check_finite and not bool(torch.isfinite(result).all()):
            report(
                "OpenDDE-Kernel bounded DiffusionConditioning produced non-finite "
                "values; falling back to the original implementation"
            )
            return call_original(
                relp_feature,
                z_trunk,
                inplace_safe=False,
            )
        return result

    module.prepare_cache = types.MethodType(row_checkpointed, module)
    trainer._lifernel_diffusion_conditioning_original = (module, original)


def _restore_diffusion_conditioning_row_checkpoint(trainer: Any) -> None:
    installed = trainer.__dict__.pop(
        "_lifernel_diffusion_conditioning_original", None
    )
    if installed is None:
        return
    module, original = installed
    module.prepare_cache = original


def _install_atom_pair_context_window_checkpoint(trainer: Any) -> None:
    """Bound the training token-pair to atom-pair gather workspace.

    OpenDDE already streams this operation during inference, but deliberately
    keeps one dense gather during training.  At crop768/6192 atoms that single
    gather is about 776 MiB and is materialised while the full differentiable
    diffusion graph is live.  Apply the identical gather, LayerNorm,
    projection and residual independently over atom-window slabs, using
    non-reentrant checkpointing so backward does not retain every dense
    ``c_z`` slab.  Small/medium worksets stay on the upstream implementation.
    """

    setting = os.environ.get("LIFERNEL_CHUNK_ATOM_PAIR_CONTEXT", "auto").strip()
    if setting not in {"0", "1", "auto"}:
        raise ValueError("LIFERNEL_CHUNK_ATOM_PAIR_CONTEXT must be 0, 1, or auto")
    if setting == "0":
        return

    import torch
    from torch.utils.checkpoint import checkpoint

    threshold_bytes = int(
        os.environ.get("LIFERNEL_ATOM_PAIR_CONTEXT_MIN_BYTES", str(512 * 2**20))
    )
    tile_bytes = int(
        os.environ.get("LIFERNEL_ATOM_PAIR_CONTEXT_TILE_BYTES", str(96 * 2**20))
    )
    if threshold_bytes < 0 or tile_bytes <= 0:
        raise ValueError("atom-pair context byte budgets must be non-negative/positive")

    installed: list[tuple[Any, Any]] = []
    reported = False
    report = getattr(trainer, "print", lambda *_args, **_kwargs: None)
    modules = getattr(trainer.raw_model, "modules", None)
    # Compatibility integrations may expose a lightweight model proxy rather
    # than a concrete ``torch.nn.Module``.  The optimization is optional and
    # must not make those otherwise valid training entry points unusable.
    if not callable(modules):
        return
    for module in modules():
        original = getattr(module, "_add_token_pair_context_to_atom_pair", None)
        if not callable(original):
            continue
        function_globals = getattr(getattr(original, "__func__", None), "__globals__", {})
        rearrange = function_globals.get("rearrange_qk_to_dense_trunk")
        gather = function_globals.get("gather_pair_embedding_in_dense_trunk")
        if not callable(rearrange) or not callable(gather):
            continue

        def windowed(
            self: Any,
            p_lm: Any,
            z: Any,
            atom_to_token_idx: Any,
            *,
            _original=original,
            _rearrange=rearrange,
            _gather=gather,
        ):
            nonlocal reported
            if (
                not self.training
                or not isinstance(z, torch.Tensor)
                or z.ndim < 3
            ):
                return _original(p_lm, z, atom_to_token_idx)

            idx_q, idx_k, _ = _rearrange(
                atom_to_token_idx,
                atom_to_token_idx,
                dim_q=-1,
                dim_k=-1,
                n_queries=self.n_queries,
                n_keys=self.n_keys,
                compute_mask=False,
            )
            n_windows = int(idx_q.shape[0])
            prefix_values = z.numel() // max(
                1, int(z.shape[-3]) * int(z.shape[-2]) * int(z.shape[-1])
            )
            bytes_per_window = (
                prefix_values
                * int(idx_q.shape[1])
                * int(idx_k.shape[1])
                * int(z.shape[-1])
                * z.element_size()
            )
            full_bytes = n_windows * bytes_per_window
            if (
                n_windows <= 1
                or (setting == "auto" and full_bytes < threshold_bytes)
            ):
                return _original(p_lm, z, atom_to_token_idx)

            window_tile = max(1, min(n_windows, tile_bytes // max(1, bytes_per_window)))
            if not reported:
                report(
                    "OpenDDE-Kernel bounded atom-pair context gather: "
                    f"windows={n_windows}, window_tile={window_tile}, "
                    f"dense_gather={full_bytes / 2**20:.1f}MiB"
                )
                reported = True

            p_lm_expanded = p_lm.unsqueeze(dim=-5)
            chunks = []
            for start in range(0, n_windows, window_tile):
                stop = min(start + window_tile, n_windows)
                p_target = [slice(None)] * p_lm_expanded.dim()
                p_target[-4] = slice(start, stop)
                p_chunk = p_lm_expanded[tuple(p_target)]
                idx_q_chunk = idx_q[start:stop]
                idx_k_chunk = idx_k[start:stop]

                def add_context(
                    z_value: Any,
                    p_value: Any,
                    _idx_q=idx_q_chunk,
                    _idx_k=idx_k_chunk,
                ):
                    # Bind the per-iteration indices now.  Non-reentrant
                    # checkpoint may call this function again after the loop
                    # has advanced; late-bound loop variables would otherwise
                    # replay every slab with the final window's indices.
                    z_chunk = _gather(z_value, _idx_q, _idx_k)
                    z_chunk = self.linear_no_bias_z(self.layernorm_z(z_chunk))
                    if z_chunk.dim() == p_value.dim() - 1:
                        z_chunk = z_chunk.unsqueeze(dim=-5)
                    return p_value + z_chunk

                if torch.is_grad_enabled():
                    chunk = checkpoint(
                        add_context,
                        z,
                        p_chunk,
                        use_reentrant=False,
                    )
                else:
                    chunk = add_context(z, p_chunk)
                chunks.append(chunk)
            return torch.cat(chunks, dim=-4)

        module._add_token_pair_context_to_atom_pair = types.MethodType(
            windowed, module
        )
        installed.append((module, original))

    if installed:
        trainer._lifernel_atom_pair_context_originals = installed


def _restore_atom_pair_context_window_checkpoint(trainer: Any) -> None:
    for module, original in trainer.__dict__.pop(
        "_lifernel_atom_pair_context_originals", ()
    ):
        module._add_token_pair_context_to_atom_pair = original


def _install_local_attention_mask_compaction(trainer: Any) -> None:
    """Avoid a dense ``N x N`` zero bias for large local Atom Attention.

    OpenDDE's local attention consumes only ``n_queries x n_keys`` windows,
    but its no-bias path first materialises a dense zero matrix and then
    unfolds it.  At crop768/6192 atoms that transient costs about 150 MiB per
    rank and is the last allocation at an already full training peak.  Build
    the mathematically identical padded-window mask directly.  Calls carrying
    a real attention bias and ordinary-size calls retain the upstream path.
    """

    setting = os.environ.get("LIFERNEL_COMPACT_LOCAL_ATTENTION_MASK", "auto")
    setting = setting.strip().lower()
    if setting not in {"0", "1", "auto"}:
        raise ValueError(
            "LIFERNEL_COMPACT_LOCAL_ATTENTION_MASK must be 0, 1, or auto"
        )
    if setting == "0":
        return

    # Lightweight compatibility adapters are allowed to prepare model
    # proxies without importing OpenDDE itself.  This optimization patches an
    # OpenDDE primitive and is therefore inapplicable to such proxies.
    if not callable(getattr(trainer.raw_model, "modules", None)):
        return

    import torch
    from opendde.model.modules import primitives

    if hasattr(primitives, "_lifernel_original_rearrange_to_dense_trunk"):
        return
    original = primitives.rearrange_to_dense_trunk
    threshold = int(
        os.environ.get("LIFERNEL_COMPACT_LOCAL_ATTENTION_MIN_N", "4096")
    )
    if threshold < 1:
        raise ValueError("LIFERNEL_COMPACT_LOCAL_ATTENTION_MIN_N must be positive")
    reported = False
    report = getattr(trainer, "print", lambda *_args, **_kwargs: None)

    def compact_rearrange(
        q: Any,
        k: Any,
        v: Any,
        n_queries: int,
        n_keys: int,
        attn_bias: Any = None,
        inf: float = 1e10,
    ):
        nonlocal reported
        n = int(q.shape[-2])
        if attn_bias is not None or (setting == "auto" and n < threshold):
            return original(
                q, k, v, n_queries, n_keys, attn_bias=attn_bias, inf=inf
            )

        q_trunked, kv_trunked, padding = primitives.rearrange_qk_to_dense_trunk(
            q=q,
            k=[k, v],
            dim_q=-2,
            dim_k=[-2, -2],
            n_queries=n_queries,
            n_keys=n_keys,
            compute_mask=False,
        )
        q_pad_length = int(padding["q_pad"])
        pad_left = int(padding["k_pad_left"])
        n_trunks = (n + n_queries - 1) // n_queries

        q_index = torch.arange(
            n_trunks * n_queries, device=q.device, dtype=torch.int64
        ).view(n_trunks, n_queries, 1)
        k_index = (
            torch.arange(n_trunks, device=q.device, dtype=torch.int64).view(
                n_trunks, 1, 1
            )
            * n_queries
            + torch.arange(n_keys, device=q.device, dtype=torch.int64).view(
                1, 1, n_keys
            )
            - pad_left
        )
        valid = (q_index < n) & (k_index >= 0) & (k_index < n)
        local_bias = q.new_zeros((n_trunks, n_queries, n_keys))
        local_bias.masked_fill_(~valid, -inf)
        local_bias = local_bias.view(
            *((1,) * len(q.shape[:-2])), n_trunks, n_queries, n_keys
        )
        if not reported:
            dense_mib = (
                (n + q_pad_length)
                * (n + int(padding["k_pad_left"]) + int(padding["k_pad_right"]))
                * q.element_size()
                / 2**20
            )
            compact_mib = local_bias.numel() * local_bias.element_size() / 2**20
            report(
                "OpenDDE-Kernel compact local-attention mask: "
                f"n={n}, dense={dense_mib:.1f} MiB, compact={compact_mib:.1f} MiB"
            )
            reported = True
        return (
            q_trunked,
            kv_trunked[0],
            kv_trunked[1],
            local_bias,
            q_pad_length,
        )

    primitives._lifernel_original_rearrange_to_dense_trunk = original
    primitives.rearrange_to_dense_trunk = compact_rearrange
    trainer._lifernel_local_attention_primitives = primitives


def _restore_local_attention_mask_compaction(trainer: Any) -> None:
    primitives = trainer.__dict__.pop(
        "_lifernel_local_attention_primitives", None
    )
    if primitives is None:
        return
    original = getattr(
        primitives, "_lifernel_original_rearrange_to_dense_trunk", None
    )
    if original is not None:
        primitives.rearrange_to_dense_trunk = original
        delattr(primitives, "_lifernel_original_rearrange_to_dense_trunk")


def _install_shape_comp_capacity_path(trainer: Any) -> None:
    """Bound large differentiable shape-complementarity loss temporaries.

    Stage3 computes the loss after the complete model forward while its
    activation graph is still live.  A fixed 128-token shape-complementarity
    chunk is harmless for ordinary crops but can be the final 2--20 MiB
    allocation that tips a crop-768 P4 rank over 80 GiB.  Token chunks are
    independent; reducing only their launch granularity preserves the loss
    formula and atom-reduction order.
    """

    setting = os.environ.get("LIFERNEL_SHAPE_COMP_CAPACITY_PATH", "auto").strip()
    if setting not in {"0", "1", "auto"}:
        raise ValueError("LIFERNEL_SHAPE_COMP_CAPACITY_PATH must be 0, 1, or auto")
    if setting == "0":
        return

    import torch

    loss = getattr(trainer, "loss", None)
    original = getattr(loss, "_compute_shape_comp_fields", None)
    configs = getattr(loss, "shape_comp_configs", None)
    if not callable(original) or configs is None:
        # OpenDDE variants without the shape-complementarity objective do not
        # need this capacity path.  Keep auto mode duck-typed so OpenDDE-Kernel can
        # still prepare lightweight trainers and alternate model revisions.
        if setting == "auto":
            return
        raise RuntimeError("could not find OpenDDE shape-complementarity loss")

    # Crop-768 real data can enter this loss with 704--768 structural tokens;
    # use the established large-input boundary rather than the nominal crop.
    min_tokens = int(os.environ.get("LIFERNEL_SHAPE_COMP_AUTO_MIN_TOKENS", "704"))
    bounded_chunk = int(os.environ.get("LIFERNEL_SHAPE_COMP_PAIR_CHUNK_SIZE", "8"))
    if min_tokens < 1 or bounded_chunk < 1:
        raise ValueError("shape-complementarity token/chunk thresholds must be positive")
    reported = False
    report = getattr(trainer, "print", lambda *_args, **_kwargs: None)

    def bounded_shape_comp(
        self: Any,
        feat_dict: Any,
        coordinate: Any,
        label_dict: Any = None,
        return_pair_map: bool = True,
    ):
        nonlocal reported
        token_index = feat_dict.get("token_index") if isinstance(feat_dict, dict) else None
        n_token = (
            int(token_index.shape[-1])
            if isinstance(token_index, torch.Tensor) and token_index.ndim > 0
            else 0
        )
        use_bounded = (
            isinstance(coordinate, torch.Tensor)
            and coordinate.requires_grad
            and (setting == "1" or n_token >= min_tokens)
        )
        if not use_bounded:
            return original(
                feat_dict=feat_dict,
                coordinate=coordinate,
                label_dict=label_dict,
                return_pair_map=return_pair_map,
            )

        previous_chunk = int(configs.pair_chunk_size)
        selected_chunk = min(previous_chunk, bounded_chunk)
        if selected_chunk >= previous_chunk:
            return original(
                feat_dict=feat_dict,
                coordinate=coordinate,
                label_dict=label_dict,
                return_pair_map=return_pair_map,
            )
        if not reported:
            report(
                "OpenDDE-Kernel bounded shape-complementarity loss: "
                f"tokens={n_token}, pair_chunk={selected_chunk} "
                f"(upstream={previous_chunk})"
            )
            reported = True
        configs.pair_chunk_size = selected_chunk
        try:
            # Release only inactive allocator blocks before the unusually
            # tight post-forward loss.  Live activations and tensor values are
            # untouched; ordinary shapes never pay this synchronization cost.
            if coordinate.is_cuda:
                torch.cuda.empty_cache()
            return original(
                feat_dict=feat_dict,
                coordinate=coordinate,
                label_dict=label_dict,
                return_pair_map=return_pair_map,
            )
        finally:
            configs.pair_chunk_size = previous_chunk

    loss._compute_shape_comp_fields = types.MethodType(bounded_shape_comp, loss)
    trainer._lifernel_shape_comp_original = (loss, original)


def _restore_shape_comp_capacity_path(trainer: Any) -> None:
    installed = trainer.__dict__.pop("_lifernel_shape_comp_original", None)
    if installed is None:
        return
    loss, original = installed
    loss._compute_shape_comp_fields = original


def _restore_reference_cp_environment(trainer: Any) -> None:
    previous = trainer.__dict__.pop("_lifernel_reference_cp_environment", {})
    for name, value in previous.items():
        if value is _MISSING:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _install_reference_cp_adapter(
    trainer: Any, *, backend: str, cp_size: int, dp_size: int
) -> None:
    """Use the same CP partition with explicit Torch/cuEq local kernels.

    A noCP consumer only creates CP groups through the topology hook. Without
    this adapter its original Pairformer remains fully replicated: that is
    neither a CP capacity reference nor a valid same-sharding speed control.
    Historical consumers with their own FoldCP retain their source adapter.
    """
    if getattr(trainer, "_lifernel_nocp_topology", None) is None:
        return
    from opendde_kernel.integrations.opendde_stage2_pairformer import (
        OpenDDENoCPPairformerAdapter,
    )
    from opendde_kernel.model_api import prepare
    from opendde_kernel.parallel import ParallelConfig
    from opendde_kernel.policy import ExecutionPolicy

    names = (
        "LIFERNEL_NOCP_PAIRFORMER_ATTENTION_IMPL",
        "LIFERNEL_NOCP_PAIRFORMER_TRIMUL_IMPL",
    )
    previous = {name: os.environ.get(name, _MISSING) for name in names}
    trainer._lifernel_reference_cp_environment = previous
    for name in names:
        os.environ[name] = backend
    try:
        policy = ExecutionPolicy(backend="torch", numerical_mode="compatibility")
        prepare(
            trainer.raw_model,
            adapter=OpenDDENoCPPairformerAdapter(policy=policy, trimul_policy=policy),
            parallel=ParallelConfig(mode="cp", cp_size=cp_size, dp_size=dp_size),
        )
    except Exception:
        _restore_reference_cp_environment(trainer)
        raise
    trainer._lifernel_prepared_model = trainer.raw_model
    trainer.print(
        "OpenDDE-Kernel reference CP adapter: "
        f"local_attention={backend}, local_trimul={backend}, cp_size={cp_size}; "
        "framework CP, not a native distributed backend"
    )


def prepare_trainer(trainer: Any) -> None:
    """Prepare one initialized trainer for the explicit BF16 Fast route."""

    cp_enabled, cp_size, dp_size = resolve_training_topology(trainer)
    dtype = str(getattr(trainer.configs, "dtype", "fp32")).lower()
    selected_backend = selected_task_backend("training")
    if selected_backend in {"torch", "cueq"}:
        backend = None
    else:
        backend = resolve_backend(
            dtype=dtype,
            cp_enabled=cp_enabled,
            # A task-scoped OpenDDE-Kernel selection must not be shadowed by the
            # process-wide legacy backend used by the independently selected
            # inference task.
            requested=(
                "bioir"
                if selected_backend == "opendde_kernel"
                else resolve_opendde_launch_config().backend
            ),
        )
    _install_checkpoint_suppression(trainer)
    _install_evaluation_suppression(trainer)
    _install_acceptance_trace(trainer)
    if backend is None:
        _install_cueq_cp_parameter_grad_compatibility(
            trainer,
            selected_backend=selected_backend,
            cp_enabled=cp_enabled,
        )
        try:
            _install_nonfinite_gradient_guard(trainer)
            _install_memory_stage_audit(trainer)
            if cp_enabled and selected_backend in {"torch", "cueq"}:
                _install_reference_cp_adapter(
                    trainer, backend=selected_backend, cp_size=cp_size, dp_size=dp_size
                )
            trainer.print(
                "OpenDDE-Kernel selected OpenDDE training backend: "
                f"{selected_backend or 'torch'} "
                f"(dtype={dtype}, dp_size={dp_size}, cp_size={cp_size})"
            )
        except Exception:
            _restore_reference_cp_environment(trainer)
            _restore_cueq_cp_parameter_grad_compatibility(trainer)
            raise
        return
    from opendde_kernel.model_api import prepare
    from opendde_kernel.parallel import ParallelConfig, ParallelMode
    from opendde_kernel.policy import ExecutionPolicy

    attention_policy = ExecutionPolicy(
        backend=backend,
        numerical_mode=os.environ.get("LIFERNEL_NUMERICAL_MODE", "fast"),
        deterministic=False,
    )
    trimul_policy = ExecutionPolicy(
        # The local Fast gate has an explicit autocast-safe packed projection
        # backward for the production c_z=512 shape.  Use that OpenDDE-Kernel-owned
        # route on P1; CP keeps the separately validated row-sharded/Ring
        # TriMul implementation below.
        backend="cuda" if cp_enabled is not True else "torch",
        numerical_mode=(
            os.environ.get("LIFERNEL_NUMERICAL_MODE", "fast")
            if cp_enabled is not True
            else "compatibility"
        ),
        deterministic=cp_enabled is True,
    )
    _set_candidate_defaults(trainer, cp_enabled=cp_enabled)
    try:
        from opendde_kernel.integrations.opendde_training_cache import (
            install as install_shared_training_cache,
        )

        install_shared_training_cache(trainer)
        _install_cueq_cp_parameter_grad_compatibility(
            trainer,
            selected_backend=selected_backend,
            cp_enabled=cp_enabled,
        )
        _install_diffusion_pair_transition_checkpoint(trainer)
        _install_diffusion_conditioning_row_checkpoint(trainer)
        _install_atom_pair_context_window_checkpoint(trainer)
        _install_local_attention_mask_compaction(trainer)
        _install_shape_comp_capacity_path(trainer)
        parallel_mode = (
            ParallelMode.CP
            if cp_enabled
            else ParallelMode.DP
            if dp_size > 1
            else ParallelMode.SINGLE
        )
        # The DDP-only Stage2 runtime marks the raw model during ``init_model``.
        # Select from that explicit contract rather than importing OpenDDE here:
        # unit tooling and downstream launchers may prepare a model through an
        # adapter without the OpenDDE package importable in the current process.
        if (
            getattr(trainer, "_lifernel_nocp_topology", None) is None
            and getattr(trainer, "_lifernel_stage2_topology", None) is None
        ):
            from opendde_kernel.integrations.opendde_v1_1_1 import OpenDDEUnifiedAdapter

            adapter = OpenDDEUnifiedAdapter(
                policy=attention_policy,
                trimul_policy=trimul_policy,
            )
        else:
            from opendde_kernel.integrations.opendde_stage2_pairformer import (
                OpenDDENoCPPairformerAdapter,
            )

            adapter = OpenDDENoCPPairformerAdapter(
                policy=attention_policy,
                trimul_policy=trimul_policy,
            )
        prepare(
            trainer.raw_model,
            adapter=adapter,
            parallel=ParallelConfig(
                mode=parallel_mode,
                cp_size=cp_size,
                dp_size=dp_size,
            ),
        )
        if os.environ.get("LIFERNEL_DIFFUSION_PAIR_BIAS_FUSION", "0") == "1":
            from opendde_kernel.integrations.opendde_diffusion_fusion import (
                install_opendde_diffusion_pair_bias_fusion,
            )

            fusion_status = install_opendde_diffusion_pair_bias_fusion(
                trainer.raw_model
            )
            trainer.print(
                "OpenDDE-Kernel training diffusion pair-bias fusion: "
                f"installed={fusion_status.installed}"
            )
        _install_collective_audit(trainer)
        _install_nonfinite_gradient_guard(trainer)
        _install_memory_stage_audit(trainer)
    except Exception:
        from opendde_kernel.integrations.opendde_training_cache import (
            restore as restore_shared_training_cache,
        )

        restore_shared_training_cache(trainer)
        _restore_cueq_cp_parameter_grad_compatibility(trainer)
        _restore_local_attention_mask_compaction(trainer)
        _restore_atom_pair_context_window_checkpoint(trainer)
        _restore_diffusion_conditioning_row_checkpoint(trainer)
        _restore_shape_comp_capacity_path(trainer)
        _restore_diffusion_pair_transition_checkpoint(trainer)
        _restore_candidate_defaults(trainer)
        raise
    trainer._lifernel_prepared_model = trainer.raw_model
    flashpairformer_enabled = (
        selected_backend == "opendde_kernel"
        and os.environ.get("LIFERNEL_FLASHPAIRFORMER_SM80", "0") == "1"
    )
    forward_provider = (
        "opendde_kernel-native-flashpairformer-sm80"
        if flashpairformer_enabled
        else f"opendde_kernel-{os.environ.get('LIFERNEL_COMPUTE_ENGINE', 'unknown')}"
        if selected_backend == "opendde_kernel"
        else selected_backend or "source"
    )
    trimul_route = os.environ.get("LIFERNEL_PAIRFORMER_TRIMUL_ROUTE", "opendde_kernel")
    transition_route = os.environ.get(
        "LIFERNEL_PAIRFORMER_TRANSITION_ROUTE", "opendde_kernel"
    )
    trainer.print(
        "OpenDDE-Kernel prepared OpenDDE training: "
        f"adapter={os.environ.get('LIFERNEL_ADAPTER', 'opendde')}, "
        "engine="
        f"{os.environ.get('LIFERNEL_COMPUTE_ENGINE', 'unknown')}, "
        f"requested_backend={selected_backend or 'source'}, "
        f"forward_provider={forward_provider}, "
        "trimul_provider="
        f"{'source' if trimul_route == 'source' else 'opendde_kernel'}, "
        "transition_provider="
        f"{'source-opendde' if transition_route == 'source' else 'opendde_kernel'}, "
        f"policy_abi={attention_policy.backend.value}, "
        "bioir_whole_module_delegate_requested=false, "
        f"mode={'cp' if cp_enabled else 'single'}, cp_size={cp_size}, "
        f"backward={os.environ['LIFERNEL_BIOIR_BACKWARD_ENGINE']}, "
        f"true_ring={os.environ.get('LIFERNEL_TRAINING_TRUE_RING', '0')}, "
        "profile="
        f"{os.environ.get('LIFERNEL_COMPONENT_PROFILE', 'task-wide')}, "
        "fallback="
        f"{selected_component_fallback_backend(selected_backend) or 'torch'}"
    )


def restore_trainer(trainer: Any) -> None:
    """Restore the model and every launcher-owned environment default."""

    from opendde_kernel.integrations.opendde_training_cache import (
        restore as restore_shared_training_cache,
    )

    restore_shared_training_cache(trainer)
    _restore_reference_cp_environment(trainer)
    _restore_collective_audit(trainer)
    _restore_memory_stage_audit(trainer)
    _restore_nonfinite_gradient_guard(trainer)
    _restore_acceptance_trace(trainer)
    _restore_checkpoint_suppression(trainer)
    _restore_evaluation_suppression(trainer)
    _restore_diffusion_pair_transition_checkpoint(trainer)
    _restore_local_attention_mask_compaction(trainer)
    _restore_atom_pair_context_window_checkpoint(trainer)
    _restore_diffusion_conditioning_row_checkpoint(trainer)
    _restore_shape_comp_capacity_path(trainer)
    model = trainer.__dict__.pop("_lifernel_prepared_model", None)
    if model is not None:
        if hasattr(model, "_lifernel_diffusion_pair_bias_patches_v1"):
            from opendde_kernel.integrations.opendde_diffusion_fusion import (
                uninstall_opendde_diffusion_pair_bias_fusion,
            )

            uninstall_opendde_diffusion_pair_bias_fusion(model)
        from opendde_kernel.model_api import prepared_state, unprepare

        nocp_adapter = getattr(model, "_lifernel_nocp_pairformer_adapter", None)
        if nocp_adapter is None:
            nocp_adapter = getattr(model, "_lifernel_stage2_pairformer_adapter", None)
        if nocp_adapter is not None:
            trainer.print(
                "OpenDDE-Kernel no-FoldCP Pairformer audit: "
                f"triangle_attention_calls={nocp_adapter.calls}, "
                f"stack_calls={getattr(nocp_adapter, 'stack_calls', 0)}, "
                "fast_attention_calls="
                f"{getattr(nocp_adapter, 'fast_attention_calls', 0)}, "
                "fallback_attention_calls="
                f"{getattr(nocp_adapter, 'fallback_attention_calls', 0)}, "
                "local_single_attention_calls="
                f"{getattr(nocp_adapter, 'local_single_attention_calls', 0)}, "
                f"trimul_dispatch={getattr(nocp_adapter, 'trimul_dispatch_counts', {})}, "
                "auxiliary_attention_dispatch="
                f"{getattr(nocp_adapter, 'auxiliary_attention_dispatch_counts', {})}"
            )
        if prepared_state(model) is not None:
            unprepare(model)
        if hasattr(model, "_lifernel_stage2_pairformer_adapter"):
            delattr(model, "_lifernel_stage2_pairformer_adapter")
        if hasattr(model, "_lifernel_nocp_pairformer_adapter"):
            delattr(model, "_lifernel_nocp_pairformer_adapter")
    _restore_candidate_defaults(trainer)
    _restore_cueq_cp_parameter_grad_compatibility(trainer)


def install_training_runner_hook() -> bool:
    """Wrap the official trainer lifecycle without editing OpenDDE.

    Returns ``False`` for inference-only OpenDDE releases.  Import failures
    from dependencies of an existing training runner remain actionable errors.
    """

    try:
        from runner.train import AF3Trainer
    except ModuleNotFoundError as error:
        if error.name in {"runner", "runner.train"}:
            return False
        raise

    from opendde_kernel.integrations.opendde_dpcp import (
        install_opendde_dpcp_compatibility,
    )
    from opendde_kernel.integrations.opendde_stage2_dpcp import (
        install_opendde_nocp_dpcp,
    )

    install_opendde_dpcp_compatibility(AF3Trainer)
    install_opendde_nocp_dpcp(AF3Trainer)

    if hasattr(AF3Trainer, "_lifernel_original_init"):
        return True
    original_init = AF3Trainer.__init__
    original_run = AF3Trainer.run
    AF3Trainer._lifernel_original_init = original_init
    AF3Trainer._lifernel_original_run = original_run

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        selected_backend = selected_task_backend("training")
        component_fallback = configure_opendde_component_profile(selected_backend)
        configs = args[0] if args else kwargs.get("configs")
        if configs is None:
            raise TypeError("OpenDDE trainer configuration is required")
        planned_accumulation = _apply_static_workload_plan(configs)
        if selected_backend in {"torch", "cueq"} or component_fallback is not None:
            if (component_fallback or selected_backend) == "cueq":
                ensure_cueq_legacy_triangle_api()
            # OpenDDE-Kernel wrappers select supported sites only when OpenDDE
            # presents its Torch semantic call.  The fallback belongs inside
            # that wrapper; configuring the whole model to cuEq here bypasses
            # OpenDDE-Kernel entirely on P1 and makes the hit report a false claim.
            configure_opendde_task_kernels(
                configs,
                selected_backend,
                component_fallback,
            )
        original_init(self, *args, **kwargs)
        if planned_accumulation is not None:
            self.print(
                "OpenDDE-Kernel static workload plan: "
                f"{os.environ['LIFERNEL_PLAN_EVIDENCE']}, "
                f"DP={os.environ['LIFERNEL_DP_SIZE']}, "
                f"CP={os.environ['LIFERNEL_CP_SIZE']}, "
                f"gradient_accumulation={planned_accumulation}, "
                f"global_batch={os.environ['LIFERNEL_TARGET_GLOBAL_BATCH_SIZE']}"
            )
        # Backend preparation is an implementation detail. Preserve every
        # process RNG stream so enabling OpenDDE-Kernel cannot silently select a
        # different first (or subsequent) training sample.
        with _preserve_process_rng_state():
            prepare_trainer(self)

    def run_training(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            with _saved_tensor_audit(self):
                try:
                    return original_run(self, *args, **kwargs)
                except Exception:
                    history_path = self.__dict__.get(
                        "_lifernel_memory_history_path"
                    )
                    if (
                        history_path
                        and self.__dict__.get(
                            "_lifernel_memory_history_enabled", False
                        )
                    ):
                        import torch

                        # Preserve the failing allocator state.  The normal
                        # audit used to dump only after a successful backward,
                        # which erased the one snapshot needed to diagnose an
                        # OOM.  This branch is audit-only and adds no sync or
                        # allocation to production training.
                        torch.cuda.memory._dump_snapshot(history_path)
                        self.print(
                            "OpenDDE-Kernel memory history after training failure: "
                            f"{history_path}"
                        )
                    raise
        finally:
            restore_trainer(self)

    AF3Trainer.__init__ = init
    AF3Trainer.run = run_training
    return True


def uninstall_training_runner_hook() -> None:
    """Restore the original trainer lifecycle when it was hooked."""

    try:
        from runner.train import AF3Trainer
    except ModuleNotFoundError as error:
        if error.name in {"runner", "runner.train"}:
            return
        raise

    original_init = getattr(AF3Trainer, "_lifernel_original_init", None)
    original_run = getattr(AF3Trainer, "_lifernel_original_run", None)
    if original_init is None or original_run is None:
        return
    AF3Trainer.__init__ = original_init
    AF3Trainer.run = original_run
    delattr(AF3Trainer, "_lifernel_original_init")
    delattr(AF3Trainer, "_lifernel_original_run")
    from opendde_kernel.integrations.opendde_dpcp import (
        uninstall_opendde_dpcp_compatibility,
    )
    from opendde_kernel.integrations.opendde_stage2_dpcp import (
        uninstall_opendde_stage2_dpcp,
    )

    uninstall_opendde_dpcp_compatibility()
    uninstall_opendde_stage2_dpcp()


def _prepare_training_runner_imports() -> None:
    """Install public-backend aliases before OpenDDE imports model modules.

    OpenDDE v1.1.1 imports the historical cuEq Triangle namespace while
    importing ``runner.train``.  Installing the process-local alias inside
    ``AF3Trainer.__init__`` is therefore too late and used to make packaged
    training depend on a research-only ``PYTHONPATH`` shim.  Resolve the same
    public component fallback here, before importing the runner; the later
    trainer hook remains idempotent and configures the concrete model object.
    """

    selected_backend = selected_task_backend("training")
    component_fallback = configure_opendde_component_profile(selected_backend)
    if selected_backend == "cueq" or component_fallback == "cueq":
        ensure_cueq_legacy_triangle_api()


def run() -> None:
    # Keep direct use of this compatibility entry point consistent with the
    # unified launcher and the in-process ``opendde_kernel.enable`` API.
    configure_opendde_environment("training")
    from opendde_kernel.native_preflight import validate_selected_native_runtime

    validate_selected_native_runtime("training")
    _prepare_training_runner_imports()
    module = os.environ.get("LIFERNEL_OPENDDE_TRAIN_RUNNER", "runner.train")
    training_runner = import_module(module)
    install_training_runner_hook()
    main = getattr(training_runner, "main", None)
    if not callable(main):
        raise TypeError(f"OpenDDE training runner {module!r} exposes no main()")
    main()


if __name__ == "__main__":
    run()
