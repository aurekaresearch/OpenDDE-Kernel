"""Drop-in OpenDDE batch-inference launcher with OpenDDE-Kernel model preparation.

Usage mirrors OpenDDE's runner; only the module name changes::

    torchrun --standalone --nproc_per_node 4 \
      -m opendde_kernel.integrations.opendde_runner pred ...

The OpenDDE source tree and command-line schema remain unchanged.
"""

from __future__ import annotations

import atexit
import importlib
import inspect
import json
import os
import runpy
import sys
import types
from typing import Any

from opendde_kernel.integrations.opendde_config import (
    configure_opendde_component_profile,
    configure_opendde_environment,
    configure_opendde_task_kernels,
    ensure_cueq_legacy_triangle_api,
    resolve_opendde_launch_config,
    selected_task_backend,
)

_NOCP_INFERENCE_ORIGINALS: dict[str, Any] = {}


def _install_passthrough_pairformer_cuda_report(model: Any, printer=print) -> None:
    """Time the unchanged main Pairformer for Torch/cuEq controls.

    CUDA events are collected only at process exit, so enabling this report
    does not insert a synchronization into the measured forward path.
    """

    if (
        os.environ.get("LIFERNEL_REPORT_PAIRFORMER_CUDA_TIME", "0") != "1"
        or hasattr(model, "_lifernel_passthrough_pairformer_cuda_report")
    ):
        return
    pairformer = getattr(model, "pairformer_stack", None)
    if pairformer is None:
        return
    import torch

    original = pairformer.forward
    events: list[tuple[Any, Any]] = []

    def forward(self: Any, *args: Any, **kwargs: Any):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = original(*args, **kwargs)
        end.record()
        events.append((start, end))
        return output

    pairformer.forward = types.MethodType(forward, pairformer)
    model._lifernel_passthrough_pairformer_cuda_report = original

    def report() -> None:
        if events:
            torch.cuda.synchronize()
        printer(
            "LIFERNEL_PASSTHROUGH_PAIRFORMER_CUDA_MS="
            + json.dumps([float(start.elapsed_time(end)) for start, end in events])
        )

    atexit.register(report)


def _install_inference_time_report(model: Any, printer=print) -> None:
    """Report OpenDDE's own trunk/diffusion/confidence timing boundary.

    This is deliberately opt-in and wraps only the returned timing dictionary;
    it does not add CUDA synchronization or alter the model computation.
    """

    if (
        os.environ.get("LIFERNEL_REPORT_INFERENCE_TIMES", "0") != "1"
        or hasattr(model, "_lifernel_inference_time_report")
    ):
        return
    original = model.forward

    def forward(self: Any, *args: Any, **kwargs: Any):
        output = original(*args, **kwargs)
        if isinstance(output, tuple) and len(output) >= 3:
            log_dict = output[2]
            raw_timings = (
                log_dict.get("time", {})
                if isinstance(log_dict, dict)
                else {}
            )
            timings = {
                key: float(value)
                for key, value in raw_timings.items()
                if isinstance(value, (int, float))
            }
            cycles = int(getattr(self, "N_cycle", 1))
            steps = int(self.configs.sample_diffusion.get("N_step", 1))
            timings["cycles"] = cycles
            timings["diffusion_steps"] = steps
            if "pairformer" in timings and cycles:
                timings["pairformer_per_cycle"] = timings["pairformer"] / cycles
            if "diffusion" in timings and steps:
                timings["diffusion_per_step"] = timings["diffusion"] / steps
            printer(
                "LIFERNEL_INFERENCE_TIMES="
                + json.dumps(timings, sort_keys=True)
            )
        return output

    model.forward = types.MethodType(forward, model)
    model._lifernel_inference_time_report = original


def _initialize_nocp_inference_process_group() -> Any | None:
    """Initialize noCP inference before OpenDDE shards the input jobs.

    Stage3-noCP's training runner initializes NCCL, but its batch-inference
    runner only reads ``RANK/WORLD_SIZE`` and treats every torchrun worker as
    an independent data-parallel consumer.  OpenDDE-Kernel CP needs the opposite:
    ranks in one CP group must receive the same job and enter collectives
    together.  Establish the real process group here, then expose DP
    coordinates only to OpenDDE's job scheduler.  OpenDDE-Kernel's topology builder
    continues to use ``torch.distributed`` and therefore retains the real
    global rank/world size.
    """

    if not _uses_nocp_opendde():
        return
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return
    cp_size = int(os.environ.get("LIFERNEL_CP_SIZE", "0"))
    if cp_size <= 0 or world_size % cp_size:
        raise RuntimeError(
            "distributed stage3-noCP inference requires LIFERNEL_CP_SIZE "
            f"to divide WORLD_SIZE; got cp_size={cp_size}, world_size={world_size}"
        )

    import torch
    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    owned_group = None
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device("cuda", local_rank),
        )
        owned_group = dist.group.WORLD

    try:
        wrapper = importlib.import_module("opendde.utils.distributed").DIST_WRAPPER
        global_rank = dist.get_rank()
        dp_size = world_size // cp_size
        wrapper.rank = global_rank // cp_size
        wrapper.world_size = dp_size
    except BaseException:
        _close_owned_nocp_inference_process_group(owned_group)
        raise
    return owned_group


def _close_owned_nocp_inference_process_group(owned_group: Any | None) -> None:
    """Release only the CLI-created world group, never a caller's group."""

    if owned_group is None:
        return
    import torch.distributed as dist

    if dist.is_initialized() and dist.group.WORLD is owned_group:
        # No final barrier: a failed rank must not wait for a peer still
        # blocked in model collectives. torchrun remains the job error owner.
        dist.destroy_process_group(owned_group)


def _isolate_nocp_preprocess_output_for_cp_rank() -> None:
    """Prevent CP peers from concurrently truncating one preprocessing JSON.

    The noCP CLI names preprocessing files with its DP-visible rank.  OpenDDE-Kernel
    intentionally exposes the same DP rank to every member of a CP group, so
    those processes would otherwise open the same ``jobs_rank*.json`` with
    ``w`` concurrently.  Non-owner ranks need the same job but never publish
    predictions; give only their preprocessing/output scratch a private hidden
    directory while preserving the owner's user-visible destination.
    """

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    cp_size = int(os.environ.get("LIFERNEL_CP_SIZE", "1"))
    global_rank = int(os.environ.get("RANK", "0"))
    if world_size <= 1 or cp_size <= 1 or global_rank % cp_size == 0:
        return
    for index, argument in enumerate(sys.argv[:-1]):
        if argument not in {"-o", "--out_dir"}:
            continue
        output = sys.argv[index + 1]
        sys.argv[index + 1] = os.path.join(
            output,
            ".lifernel_cp_scratch",
            f"rank{global_rank}",
        )
        return


def _install_inference_diffusion_conditioning_rows(model: Any, printer=print) -> None:
    """Bound large-N DiffusionConditioning temporaries without changing math.

    The stock no-CP inference path constructs the complete relative-position
    projection, concatenated pair tensor, LayerNorm result and output
    projection at once.  All of those operations are independent across pair
    rows.  Execute only that prefix in row slabs, concatenate in the original
    order, then call OpenDDE's unchanged in-place transition implementation.
    Existing supported shapes stay on the original method.
    """

    import torch

    candidates = [
        module
        for name, module in model.named_modules()
        if name.endswith("diffusion_conditioning")
        and callable(getattr(module, "prepare_cache", None))
    ]
    if len(candidates) != 1:
        return
    module = candidates[0]
    original = module.prepare_cache
    original_accepts_inplace_safe = (
        "inplace_safe" in inspect.signature(original).parameters
    )
    threshold_bytes = int(
        os.environ.get(
            "LIFERNEL_INFERENCE_DIFFUSION_CHUNK_THRESHOLD_BYTES",
            str(8 * 2**30),
        )
    )
    tile_bytes = int(
        os.environ.get(
            "LIFERNEL_INFERENCE_DIFFUSION_TILE_BYTES",
            str(512 * 2**20),
        )
    )
    if threshold_bytes < 0 or tile_bytes <= 0:
        raise ValueError("inference diffusion byte budgets must be non-negative/positive")
    reported = False

    def call_original(relp_feature: Any, z_trunk: Any, *, inplace_safe: bool):
        if original_accepts_inplace_safe:
            return original(
                relp_feature,
                z_trunk,
                inplace_safe=inplace_safe,
            )
        return original(relp_feature, z_trunk)

    def row_tiled(
        self: Any,
        relp_feature: Any,
        z_trunk: Any,
        inplace_safe: bool = False,
    ):
        nonlocal reported
        if not isinstance(z_trunk, torch.Tensor) or z_trunk.ndim < 3:
            return call_original(
                relp_feature,
                z_trunk,
                inplace_safe=inplace_safe,
            )
        rows = int(z_trunk.shape[-3])
        cols = int(z_trunk.shape[-2])
        output_channels = int(self.c_z_pair_diffusion)
        # The dense concat/LayerNorm boundary has 2*C FP32 values per pair.
        full_bytes = rows * cols * 2 * output_channels * 4
        if full_bytes <= threshold_bytes or rows <= 1:
            return call_original(
                relp_feature,
                z_trunk,
                inplace_safe=inplace_safe,
            )
        bytes_per_row = max(1, cols * 2 * output_channels * 4)
        tile_rows = max(1, min(rows, tile_bytes // bytes_per_row))
        if tile_rows >= 8:
            tile_rows = max(8, (tile_rows // 8) * 8)
        if tile_rows >= rows:
            return call_original(
                relp_feature,
                z_trunk,
                inplace_safe=inplace_safe,
            )
        if not reported:
            printer(
                "OpenDDE-Kernel bounded inference DiffusionConditioning: "
                f"rows={rows}, row_tile={tile_rows}, "
                f"dense_boundary={full_bytes / 2**30:.3f}GiB"
            )
            reported = True

        # With structural-token expansion and residue-space public outputs,
        # ``z_trunk`` is used only to build the cached diffusion conditioning:
        # sample_diffusion receives ``z_trunk=None`` once this cache exists,
        # while the later confidence head consumes the distinct residue-space
        # ``pair_z`` selected before expansion.  Reuse that dead structural
        # buffer when the projection has the identical shape.  At P4/N2000
        # this avoids allocating a second 14.59-GiB pair tensor on every rank.
        reuse_structural_trunk = (
            not torch.is_grad_enabled()
            and bool(getattr(model, "enable_structural_token_expansion", False))
            and getattr(model, "pair_output_space", None) == "residue"
            and not bool(self.compress_pair_z)
            and int(z_trunk.shape[-1]) == output_channels
            and z_trunk.dtype == self.linear_no_bias_z.weight.dtype
        )
        pair_z = z_trunk if reuse_structural_trunk else None
        for start in range(0, rows, tile_rows):
            stop = min(rows, start + tile_rows)
            z_slab = z_trunk[..., start:stop, :, :]
            z_pair_trunk = z_slab
            if self.compress_pair_z:
                z_pair_trunk = self.linear_no_bias_z_trunk(
                    self.layernorm_z_trunk(z_slab)
                )
            relp_slab = relp_feature[..., start:stop, :, :]
            pair_slab = torch.cat(
                (z_pair_trunk, self.relpe(relp_slab)),
                dim=-1,
            )
            projected = self.linear_no_bias_z(self.layernorm_z(pair_slab))
            if pair_z is None:
                output_shape = list(projected.shape)
                output_shape[-3] = rows
                pair_z = projected.new_empty(output_shape)
            pair_z[..., start:stop, :, :].copy_(projected)
        assert pair_z is not None
        return self._apply_pair_z_transitions(pair_z)

    module.prepare_cache = types.MethodType(row_tiled, module)
    model._lifernel_inference_diffusion_conditioning_original = (module, original)


def freeze_inference_model(model: Any) -> None:
    """Mark a runner-owned inference model as non-differentiable.

    OpenDDE executes prediction under ``no_grad`` but leaves checkpoint
    parameters with ``requires_grad=True``.  OpenDDE-Kernel intentionally uses the
    latter to distinguish activation-checkpoint forwards from real inference,
    so the dedicated inference launcher must make its lifecycle explicit.
    Training launchers never call this helper.
    """

    model.requires_grad_(False)


def register_bioir_exit_report(model: Any, printer=print) -> None:
    """Emit one final hit/fallback report after a real inference process.

    Delegate construction alone is not execution evidence.  The opt-in exit
    report is intentionally delayed until all samples/steps have completed so
    ``calls`` and ``fallbacks`` describe the real run rather than model setup.
    """

    # A BioIR run must explain which modules actually executed and which ones
    # fell back.  Reporting is therefore on by default for the explicit BioIR
    # adapter; callers that need silent stdout can opt out with ``=0``.
    if os.environ.get("LIFERNEL_REPORT_BIOIR_MODULES", "1") != "1":
        return

    def report() -> None:
        from opendde_kernel.integrations.opendde_bioir_modules import (
            bioir_module_coverage,
            bioir_module_report,
        )

        printer(
            "LIFERNEL_BIOIR_MODULE_REPORT="
            + json.dumps(bioir_module_report(model), sort_keys=True)
        )
        printer(
            "LIFERNEL_BIOIR_COVERAGE="
            + json.dumps(bioir_module_coverage(model), sort_keys=True)
        )

    atexit.register(report)


def register_nocp_pairformer_exit_report(model: Any, printer=print) -> None:
    """Report no-FoldCP installation and observed distributed calls.

    The legacy BioIR report tracks whole-module delegates and is intentionally
    empty for OpenDDE-Kernel's native noCP adapter.  Keep a separate report so an
    empty BioIR list is never mistaken for evidence that OpenDDE-Kernel did not
    prepare or execute its Pairformer route.
    """

    def report() -> None:
        from opendde_kernel.model_api import prepared_state

        adapter = getattr(model, "_lifernel_nocp_pairformer_adapter", None)
        state = prepared_state(model)
        if adapter is None and state is not None:
            adapter = state.adapter
        local_adapter = getattr(adapter, "_local_adapter", None)
        if local_adapter is not None:
            collect_pairformer_cuda_ms = getattr(
                local_adapter, "collect_pairformer_cuda_ms", None
            )
            if callable(collect_pairformer_cuda_ms):
                collect_pairformer_cuda_ms()
        try:
            from opendde_kernel.ops.flashpairformer_attention import (
                flashpairformer_attention_calls,
                flashpairformer_member_name,
            )

            flashpairformer_calls = flashpairformer_attention_calls()
            flashpairformer_calls["member"] = flashpairformer_member_name()
        except ImportError:
            flashpairformer_calls = {"inference": 0, "training": 0, "member": None}
        try:
            from opendde_kernel.ops.layout_resident_trimul import (
                STATS as layout_trimul_stats,
            )

            layout_trimul_report = {
                "calls": int(layout_trimul_stats.calls),
                "fallbacks": int(layout_trimul_stats.fallback),
                "import_error": layout_trimul_stats.import_error,
                "provider": layout_trimul_stats.provider,
            }
        except ImportError as error:
            layout_trimul_report = {
                "calls": 0,
                "fallbacks": 0,
                "import_error": f"{type(error).__name__}: {error}",
                "provider": None,
            }
        payload = {
            "adapter": getattr(
                getattr(adapter, "metadata", None),
                "adapter_id",
                type(adapter).__name__ if adapter is not None else None,
            ),
            "distributed_attention_calls": int(
                getattr(adapter, "calls", 0)
            ),
            "distributed_stack_calls": int(
                getattr(adapter, "stack_calls", 0)
            ),
            "auxiliary_attention_dispatch": dict(
                getattr(adapter, "auxiliary_attention_dispatch_counts", {})
            ),
            "inference_cp_bypass_calls": int(
                getattr(adapter, "inference_cp_bypass_calls", 0)
            ),
            "inference_cp_bypass_attention_calls": int(
                getattr(adapter, "inference_cp_bypass_attention_calls", 0)
            ),
            "installed_local_modules": len(
                getattr(local_adapter, "_patched", {})
            ),
            "local_pairformer_stack_calls": int(
                getattr(local_adapter, "pairformer_stack_calls", 0)
            ),
            "local_pairformer_cuda_ms": list(
                getattr(local_adapter, "pairformer_cuda_ms", ())
            ),
            "local_triangle_attention_calls": dict(
                getattr(local_adapter, "triangle_attention_calls", {})
            ),
            "flashpairformer_sm80_calls": flashpairformer_calls,
            "flashpairformer_calls": flashpairformer_calls,
            "layout_resident_trimul": layout_trimul_report,
        }
        printer(
            "LIFERNEL_NOCP_PAIRFORMER_REPORT="
            + json.dumps(payload, sort_keys=True)
        )

    atexit.register(report)


def _uses_nocp_opendde() -> bool:
    """Return whether this OpenDDE distribution removed native Fold-CP."""

    try:
        importlib.import_module("opendde.distributed.foldcp.config")
    except ModuleNotFoundError as error:
        target = "opendde.distributed.foldcp.config"
        if error.name == target or (
            error.name is not None and target.startswith(f"{error.name}.")
        ):
            return True
        raise
    return False


def _install_nocp_inference_ownership(
    topology: Any,
    inference_runner: Any | None = None,
) -> None:
    """Make OpenDDE inference shard jobs by DP while CP ranks cooperate."""

    # A single-process run has no ownership to rewrite.  In particular, the
    # latest stage3-noCP runner constructs features directly through
    # ``InferenceFeaturizer`` and no longer ships the historical
    # ``infer_dataloader`` module.  Importing that removed compatibility hook
    # made otherwise ordinary P1 inference fail after the model was loaded.
    if int(getattr(topology, "cp_size", 1)) == 1:
        return

    try:
        loader = importlib.import_module(
            "opendde.data.inference.infer_dataloader"
        )
    except ModuleNotFoundError as error:
        removed_loader = "opendde.data.inference.infer_dataloader"
        if error.name != removed_loader:
            raise
        # stage3-noCP@dd23d031 shards ``batch_inference`` jobs directly with
        # DIST_WRAPPER.  ``_initialize_nocp_inference_process_group`` already
        # exposes DP coordinates there, so every rank in a CP group receives
        # the same job.  All ranks must execute the model, but only cp_rank0
        # may write the gathered prediction.
        if (
            inference_runner is not None
            and int(getattr(topology, "cp_rank", 0)) != 0
        ):
            dumper = inference_runner.dumper
            key = "stage3_dumper_dump"
            if key not in _NOCP_INFERENCE_ORIGINALS:
                _NOCP_INFERENCE_ORIGINALS[key] = (dumper, dumper.dump)
                dumper.dump = lambda *args, **kwargs: None
        return
    runner = importlib.import_module("runner.inference")
    if "loader_coordinates" not in _NOCP_INFERENCE_ORIGINALS:
        _NOCP_INFERENCE_ORIGINALS["loader_coordinates"] = (
            loader._data_parallel_coordinates
        )
        from opendde_kernel.integrations.opendde_stage2_dpcp import (
            opendde_nocp_data_parallel_coordinates,
        )

        loader._data_parallel_coordinates = (
            opendde_nocp_data_parallel_coordinates
        )
    if "sampler_owns" not in _NOCP_INFERENCE_ORIGINALS:
        original_owns = runner._sampler_owns_inference_sample
        _NOCP_INFERENCE_ORIGINALS["sampler_owns"] = original_owns

        def cp_owner_writes(sampler: Any, data: Any) -> bool:
            return topology.cp_rank == 0 and original_owns(sampler, data)

        runner._sampler_owns_inference_sample = cp_owner_writes


def _restore_nocp_inference_ownership() -> None:
    relative_position = sys.modules.get("opendde_kernel.ops.relative_position")
    if relative_position is not None:
        relative_position.restore_relative_position_rows()
    if "stage3_dumper_dump" in _NOCP_INFERENCE_ORIGINALS:
        dumper, original_dump = _NOCP_INFERENCE_ORIGINALS[
            "stage3_dumper_dump"
        ]
        dumper.dump = original_dump
    if "loader_coordinates" in _NOCP_INFERENCE_ORIGINALS:
        loader = importlib.import_module(
            "opendde.data.inference.infer_dataloader"
        )
        loader._data_parallel_coordinates = _NOCP_INFERENCE_ORIGINALS[
            "loader_coordinates"
        ]
    if "sampler_owns" in _NOCP_INFERENCE_ORIGINALS:
        runner = importlib.import_module("runner.inference")
        runner._sampler_owns_inference_sample = _NOCP_INFERENCE_ORIGINALS[
            "sampler_owns"
        ]
    _NOCP_INFERENCE_ORIGINALS.clear()


def resolve_backend(
    *, dtype: str, cp_enabled: bool, requested: str = "auto"
) -> str | None:
    """Choose an OpenDDE route without changing its numerical baseline.

    ``None`` means that the unmodified OpenDDE path owns the call.  ``auto``
    deliberately remains on that compatibility path until a candidate has
    passed the full OpenDDE accuracy, speed, and memory acceptance matrix.
    Users may opt in explicitly to the current BF16 OpenDDE-Kernel Fast route.  The
    legacy ``bioir`` backend token names the adapter family; the actual engine
    is reported separately and defaults to ``opendde_kernel-two-pass``.
    """

    request = requested.strip().lower()
    if request not in {"auto", "torch", "bioir"}:
        raise ValueError(
            f"LIFERNEL_BACKEND must be one of auto, torch, or bioir; got {requested!r}"
        )
    if request == "torch":
        return None
    if request == "auto":
        return None
    if dtype != "bf16":
        raise ValueError(
            "LIFERNEL_BACKEND=bioir currently requires OpenDDE --dtype bf16; "
            f"got {dtype!r}. Use LIFERNEL_BACKEND=auto/torch to preserve the "
            "original OpenDDE FP32 path."
        )
    return "bioir"


def configure_lifernel_inference_topology(
    *, cp_enabled: bool, selected_backend: str | None
) -> None:
    """Choose the validated OpenDDE-Kernel inference capability for one topology.

    The legacy two-pass ending route increased pair materialisation/copy time
    and worsened the long-loop numerical gate, so the compatibility default
    remains starting-only.  The public FlashPairformer SM80 member has a
    stride-aware ending path and has passed the same-N/P module and E2E gate;
    when explicitly enabled it owns both directions.  Explicit environment
    overrides retain precedence for research and rollout control.

    This helper deliberately does not affect the explicit BioIR backend.  Its
    component policy is owned by the BioIR adapter and remains independently
    configurable.
    """

    engine = os.environ.get("LIFERNEL_INFERENCE_FORWARD_ENGINE", "")
    lifernel_selected = selected_backend == "opendde_kernel" or engine in {
        "two-pass",
        "native",
        "exact",
    }
    if not lifernel_selected:
        return
    from opendde_kernel.ops.flashpairformer_attention import flashpairformer_requested

    directions = "both" if flashpairformer_requested() else "starting"
    os.environ.setdefault("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", directions)
    os.environ.setdefault("LIFERNEL_OPENDDE_FAST_PACKED_PAIR_TRANSITION", "1")
    if cp_enabled:
        # Structural refinement is a separate numerical contract.  The
        # current CP acceptance gate covers the canonical main Pairformer;
        # do not silently extrapolate it to every pair stack.
        os.environ.setdefault("LIFERNEL_BIOIR_MODULE_SCOPE", "main")


def _runner_report(runner: Any, message: str) -> None:
    reporter = getattr(runner, "print", None)
    (reporter if callable(reporter) else print)(message)


def _configure_inference_model_boundary(
    configs: Any,
) -> tuple[str | None, str | None, str | None]:
    """Configure kernels before either old or new OpenDDE constructs a model."""

    selected_backend = selected_task_backend("inference")
    component_fallback = configure_opendde_component_profile(selected_backend)
    # Optimal is deliberately more than a task-wide backend selector.  BioIR
    # owns the modules whose converted implementation accepts the current
    # OpenDDE call, while an unsupported BioIR call must retain the fastest
    # qualified source implementation.  cuEq already implements OpenDDE's
    # public Triangle operators, so use it behind the unchanged model
    # boundary instead of dropping all the way to Torch.  Explicit ``bioir``
    # remains an unmodified BioIR reference for honest A/B measurements.
    if (
        selected_backend == "bioir"
        and os.environ.get("LIFERNEL_RESOLVED_MODE") == "optimal"
        and importlib.util.find_spec("cuequivariance_torch") is not None
    ):
        component_fallback = "cueq"
    kernel = None
    if selected_backend is not None:
        if (component_fallback or selected_backend) == "cueq":
            ensure_cueq_legacy_triangle_api()
        kernel = configure_opendde_task_kernels(
            configs,
            selected_backend,
            component_fallback,
        )
        if selected_backend == "opendde_kernel" and component_fallback == "cueq":
            # The prepared Pairformer adapter owns its selected child modules
            # and applies ``component_fallback`` inside that boundary.  Keep
            # unwrapped auxiliary Attention on the qualified cuEq fallback by
            # default.  The structural-token refiner otherwise materialises a
            # multi-GiB Torch score tensor at N=500.  Keep an explicit Torch
            # override for isolation and preserve Torch for unowned TriMul,
            # whose cuEq route regresses this E2E profile.
            auxiliary_attention = os.environ.get(
                "LIFERNEL_UNWRAPPED_AUXILIARY_TRIANGLE_ATTENTION", "cueq"
            ).strip()
            if auxiliary_attention not in {"torch", "cueq"}:
                raise ValueError(
                    "LIFERNEL_UNWRAPPED_AUXILIARY_TRIANGLE_ATTENTION must be "
                    f"torch or cueq; got {auxiliary_attention!r}"
                )
            configs.triangle_attention = (
                "cuequivariance" if auxiliary_attention == "cueq" else "torch"
            )
            configs.triangle_multiplicative = kernel
    return selected_backend, component_fallback, kernel


def _inference_attention_policy_backend(
    backend: str, *, selected_backend: str | None, cp_enabled: bool
) -> str:
    """Keep auxiliary CP attention on the explicitly selected source core."""
    core = os.environ.get("LIFERNEL_NOCP_PAIRFORMER_ATTENTION_IMPL", "").strip()
    if cp_enabled and selected_backend == "opendde_kernel" and core in {"torch", "cueq"}:
        return "torch"
    return backend


def _prepare_constructed_inference_runner(
    runner: Any,
    *,
    selected_backend: str | None,
    component_fallback: str | None,
    kernel: str | None,
) -> None:
    """Prepare a model after either supported inference lifecycle builds it."""

    if selected_backend in {"torch", "cueq"}:
        # Keep the opt-in timing boundary available for passthrough controls.
        # Without this, OpenDDE-Kernel and cuEq E2E runs expose different timing
        # dictionaries and the Pairformer attribution cannot be compared on
        # the same model code path.
        _install_inference_time_report(
            runner.model, lambda message: _runner_report(runner, message)
        )
        _install_passthrough_pairformer_cuda_report(
            runner.model, lambda message: _runner_report(runner, message)
        )
        freeze_inference_model(runner.model)
        _runner_report(
            runner,
            "OpenDDE-Kernel selected OpenDDE inference backend: "
            f"{selected_backend} (triangle kernels={kernel})",
        )
        return

    from opendde_kernel.model_api import prepare, prepared_state
    from opendde_kernel.parallel import ParallelConfig, ParallelMode
    from opendde_kernel.policy import ExecutionPolicy

    foldcp = getattr(runner, "foldcp_config", None)
    nocp = _uses_nocp_opendde()
    if nocp:
        from opendde_kernel.integrations.opendde_stage2_dpcp import (
            create_opendde_nocp_topology,
        )
        from opendde_kernel.integrations.opendde_stage2_pairformer import (
            OpenDDENoCPPairformerAdapter,
        )

        topology = create_opendde_nocp_topology()
        runner.model._lifernel_nocp_topology = topology
        runner.model._lifernel_stage2_topology = topology
        _install_nocp_inference_ownership(topology, inference_runner=runner)
        cp_size = topology.cp_size
        dp_size = topology.dp_size
        adapter = OpenDDENoCPPairformerAdapter(policy=None, trimul_policy=None)
    else:
        cp_size = int(foldcp.size_cp) if foldcp is not None else 1
        dp_size = int(foldcp.size_dp) if foldcp is not None else 1
        adapter = None
    cp_enabled = cp_size > 1
    configure_lifernel_inference_topology(
        cp_enabled=cp_enabled,
        selected_backend=selected_backend,
    )
    dtype = str(getattr(runner.configs, "dtype", "fp32")).lower()
    backend = resolve_backend(
        dtype=dtype,
        cp_enabled=cp_enabled,
        requested=(
            "bioir"
            if selected_backend in {"bioir", "opendde_kernel"}
            else resolve_opendde_launch_config().backend
        ),
    )
    if backend is None:
        _runner_report(
            runner,
            "OpenDDE-Kernel passthrough: preserving the original OpenDDE "
            f"path (dtype={dtype}, cp_size={cp_size})",
        )
        return
    attention_policy = ExecutionPolicy(
        backend=_inference_attention_policy_backend(
            backend, selected_backend=selected_backend, cp_enabled=cp_enabled
        ),
        numerical_mode=os.environ.get("LIFERNEL_NUMERICAL_MODE", "fast"),
        deterministic=False,
    )
    trimul_policy = ExecutionPolicy(
        backend="torch",
        numerical_mode="compatibility",
        deterministic=True,
    )
    if adapter is None:
        from opendde_kernel.integrations.consumer_contract import create_compatible_opendde_adapter
        adapter = create_compatible_opendde_adapter(
            policy=attention_policy,
            trimul_policy=trimul_policy,
        )
    else:
        adapter.policy = attention_policy
        adapter.trimul_policy = trimul_policy
    parallel = ParallelConfig(
        mode=(
            ParallelMode.CP
            if cp_enabled
            else ParallelMode.DP
            if dp_size > 1
            else ParallelMode.SINGLE
        ),
        cp_size=cp_size,
        dp_size=dp_size,
    )
    prepare_environment = dict(os.environ)
    if selected_backend is None:
        prepare_environment.pop("LIFERNEL_INFERENCE_BACKEND", None)
    else:
        prepare_environment["LIFERNEL_INFERENCE_BACKEND"] = selected_backend
    prepare(runner.model, adapter=adapter, parallel=parallel,
            environment=prepare_environment, task="inference")
    precision = prepared_state(runner.model).template_trimul_precision
    if precision is not None:
        _runner_report(runner, "OpenDDE-Kernel template TriMul precision prepare: "
                       + json.dumps(precision.report(), sort_keys=True))
        atexit.register(lambda: _runner_report(
            runner, "OpenDDE-Kernel template TriMul precision status: "
            + json.dumps(precision.report(), sort_keys=True)))
    try:
        from opendde_kernel import arch as _arch

        for line in _arch.report_lines():
            _runner_report(runner, f"OpenDDE-Kernel arch: {line}")
    except Exception as error:  # noqa: BLE001 - the report must never block preparation
        _runner_report(runner, f"OpenDDE-Kernel arch: report unavailable ({type(error).__name__}: {error})")
    if os.environ.get("LIFERNEL_DIFFUSION_PAIR_BIAS_FUSION", "1") == "1":
        from opendde_kernel.integrations.converged_runner import current_plan

        profile = current_plan()
        if profile is not None and profile.route == "sm90-medium" and not cp_enabled:
            from opendde_kernel.integrations.converged_sm90_diffusion import (
                install_opendde_diffusion_pair_bias_fusion,
            )

            fusion_status = install_opendde_diffusion_pair_bias_fusion(
                runner.model, p1_pair_view_max_tokens=1027,
            )
            if fusion_status.pair_view_memo is None:
                raise RuntimeError("reviewed SM90 pair-view cache failed to bind")
        else:
            from opendde_kernel.integrations.opendde_diffusion_fusion import (
                install_opendde_diffusion_pair_bias_fusion,
            )

            fusion_status = install_opendde_diffusion_pair_bias_fusion(runner.model)
        _runner_report(
            runner,
            "OpenDDE-Kernel diffusion fusion: "
            f"transformers={fusion_status.installed} merged_blocks={fusion_status.merged_weights} "
            f"pair_bias_cache={'on' if fusion_status.conditioning_hooks else 'off'} "
            f"normalize_reuse={fusion_status.normalize_hooks} "
            f"local_attention={'triton' if fusion_status.installed else 'off'}",
        )
        atexit.register(
            lambda: _runner_report(
                runner, f"OpenDDE-Kernel diffusion fusion status: {fusion_status}"
            )
        )
    diffusion_member = os.environ.get("LIFERNEL_CP_DIFFUSION_MEMBER", "own")
    if diffusion_member not in {"own", "bioir"}:
        raise ValueError("LIFERNEL_CP_DIFFUSION_MEMBER must be own or bioir")
    if diffusion_member == "bioir":
        if selected_backend != "opendde_kernel" or not nocp:
            raise ValueError("CP diffusion member requires the owned no-FoldCP adapter")
        import torch
        from opendde_kernel.integrations.diffusion_member import BioIRDiffusionBinding
        binding = BioIRDiffusionBinding(runner.model, torch)
        adapter._diffusion_member_binding = binding
        runner.model._lifernel_cp_diffusion_member_v1 = binding
        _runner_report(runner, "LIFERNEL_CP_DIFFUSION_MEMBER=" + json.dumps(binding.report(), sort_keys=True))
        atexit.register(lambda: _runner_report(runner,
            "LIFERNEL_CP_DIFFUSION_MEMBER=" + json.dumps(binding.report(), sort_keys=True)))
    def report(message: str) -> None:
        _runner_report(runner, message)
    if cp_enabled:
        _install_inference_diffusion_conditioning_rows(runner.model, report)
    if selected_backend == "opendde_kernel":
        from opendde_kernel.ops.relative_position import install_relative_position_rows

        installed = install_relative_position_rows(runner.model)
        report(f"OpenDDE-Kernel bounded exact relative-position features: modules={installed}, "
               "max_dense_int64_bytes=8589934592, row_tile=64")
    if nocp:
        register_nocp_pairformer_exit_report(runner.model, report)
    register_bioir_exit_report(runner.model, report)
    _install_inference_time_report(runner.model, report)
    if os.environ.get("LIFERNEL_RESEARCH_STRIDED_LAYERNORM", "0") == "1":
        from strided_layernorm_candidate import (
            install_direct_channel_major_layer_norms,
        )

        install_direct_channel_major_layer_norms(runner.model)
    freeze_inference_model(runner.model)
    if os.environ.get("LIFERNEL_PROFILE_FORWARD_TRACE"):
        from opendde_kernel.integrations.opendde_forward_profile import (
            install_forward_profile,
        )

        install_forward_profile(runner.model)
    from opendde_kernel.ops.flashpairformer_attention import (
        flashpairformer_member_name,
        flashpairformer_requested,
    )

    flashpairformer_member = flashpairformer_member_name()
    flashpairformer_enabled = (
        selected_backend == "opendde_kernel"
        and flashpairformer_requested()
        and flashpairformer_member is not None
    )
    attention_provider = (
        "external-bioir"
        if selected_backend == "bioir"
        else f"opendde_kernel-native-flashpairformer-{flashpairformer_member}"
        if flashpairformer_enabled
        else f"opendde_kernel-{os.environ.get('LIFERNEL_COMPUTE_ENGINE', 'unknown')}"
        if selected_backend == "opendde_kernel"
        else selected_backend or "source"
    )
    trimul_route = os.environ.get("LIFERNEL_PAIRFORMER_TRIMUL_ROUTE", "opendde_kernel")
    transition_route = os.environ.get(
        "LIFERNEL_PAIRFORMER_TRANSITION_ROUTE", "opendde_kernel"
    )
    trimul_provider = (
        f"source-{component_fallback or 'torch'}"
        if selected_backend == "opendde_kernel" and trimul_route == "source"
        else "opendde-kernel-layout-resident"
        if selected_backend == "opendde_kernel"
        and trimul_route == "layout_resident"
        else "opendde_kernel"
        if selected_backend == "opendde_kernel"
        else selected_backend or "source"
    )
    transition_provider = (
        "source-opendde"
        if selected_backend == "opendde_kernel" and transition_route == "source"
        else "opendde_kernel"
        if selected_backend == "opendde_kernel"
        else selected_backend or "source"
    )
    _runner_report(
        runner,
        "OpenDDE-Kernel prepared OpenDDE: "
        f"adapter={os.environ.get('LIFERNEL_ADAPTER', 'opendde')}, "
        f"engine={os.environ.get('LIFERNEL_COMPUTE_ENGINE', 'unknown')}, "
        f"requested_backend={selected_backend or 'source'}, "
        f"attention_provider={attention_provider}, "
        f"trimul_provider={trimul_provider}, "
        f"transition_provider={transition_provider}, "
        f"policy_abi={attention_policy.backend.value}, "
        "bioir_whole_module_delegate_requested="
        f"{str(selected_backend == 'bioir').lower()}, "
        f"mode={parallel.mode.value}, cp_size={cp_size}, "
        f"profile={os.environ.get('LIFERNEL_COMPONENT_PROFILE', 'task-wide')}, "
        f"fallback={component_fallback or 'torch'}",
    )


def install_runner_hook() -> bool:
    """Prepare Runner-owned models across both supported OpenDDE lifecycles."""

    try:
        from runner.inference import InferenceRunner
    except ModuleNotFoundError as error:
        if error.name in {"runner", "runner.inference"}:
            return False
        raise

    if hasattr(InferenceRunner, "_lifernel_original_init_model") or hasattr(
        InferenceRunner, "_lifernel_original_init"
    ):
        return True
    if hasattr(InferenceRunner, "init_model"):
        original = InferenceRunner.init_model
        InferenceRunner._lifernel_original_init_model = original

        def init_model(self: Any) -> None:
            selected, fallback, kernel = _configure_inference_model_boundary(
                self.configs
            )
            original(self)
            _prepare_constructed_inference_runner(
                self,
                selected_backend=selected,
                component_fallback=fallback,
                kernel=kernel,
            )

        InferenceRunner.init_model = init_model
        return True

    original_init = InferenceRunner.__init__
    InferenceRunner._lifernel_original_init = original_init

    def init(self: Any, configs: Any, *args: Any, **kwargs: Any) -> None:
        selected, fallback, kernel = _configure_inference_model_boundary(configs)
        original_init(self, configs, *args, **kwargs)
        _prepare_constructed_inference_runner(
            self,
            selected_backend=selected,
            component_fallback=fallback,
            kernel=kernel,
        )
        if hasattr(self, "_opendde_startup_thread_receipt"):
            from dataclasses import asdict

            _runner_report(self, "CONVERGED_STARTUP=" + json.dumps(
                dict(threads=self._opendde_startup_thread_receipt,
                     checkpoint=asdict(self._opendde_initialization_receipt)), sort_keys=True))

    InferenceRunner.__init__ = init
    return True


def uninstall_runner_hook() -> None:
    """Restore the original inference lifecycle when it was hooked."""

    try:
        from runner.inference import InferenceRunner
    except ModuleNotFoundError as error:
        if error.name in {"runner", "runner.inference"}:
            return
        raise

    original = getattr(InferenceRunner, "_lifernel_original_init_model", None)
    if original is not None:
        InferenceRunner.init_model = original
        delattr(InferenceRunner, "_lifernel_original_init_model")
    original_init = getattr(InferenceRunner, "_lifernel_original_init", None)
    if original_init is not None:
        InferenceRunner.__init__ = original_init
        delattr(InferenceRunner, "_lifernel_original_init")
    if original is None and original_init is None:
        return
    _restore_nocp_inference_ownership()


def _run_impl() -> None:
    # The unified launcher already configures this state, but the documented
    # legacy module entry point can also be invoked directly.  Resolve it here
    # as well so adapter/engine identity is never logged as ``unknown`` and
    # direct inference has the same environment contract as ``opendde_kernel.enable``.
    configure_opendde_environment("inference")
    from opendde_kernel.native_preflight import validate_selected_native_runtime

    validate_selected_native_runtime("inference")
    owned_group = _initialize_nocp_inference_process_group()
    try:
        _isolate_nocp_preprocess_output_for_cp_rank()
        module = os.environ.get("LIFERNEL_OPENDDE_RUNNER", "runner.batch_inference")
        from opendde_kernel.integrations.opendde_capacity import capacity_context
        from opendde_kernel.integrations.cp_startup import cp_startup_context

        with cp_startup_context() as startup:
            install_runner_hook()
            if startup is not None:
                startup.bind_runner_hook()
            with capacity_context():
                runpy.run_module(module, run_name="__main__")
    finally:
        _close_owned_nocp_inference_process_group(owned_group)


def run() -> None:
    from opendde_kernel.integrations.cp_inference_policy import candidate_context, resolve
    selected = resolve(os.environ)
    if selected is not None and selected[0] == 1 and os.environ.get("WORLD_SIZE", "1") == "1":
        from opendde_kernel.integrations.converged_runner import current_plan, run as single_run
        if current_plan() is None:
            # The inner call has a current plan, so this delegates exactly once.
            return single_run()
    with candidate_context():
        _run_impl()


if __name__ == "__main__":
    run()
