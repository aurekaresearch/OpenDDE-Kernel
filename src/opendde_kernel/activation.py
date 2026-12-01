"""Explicit process-local activation for drop-in model integrations.

Importing :mod:`opendde_kernel` remains side-effect free.  Applications that want
OpenDDE-Kernel call :func:`enable` once before constructing their model or runner;
their existing command line and distributed launcher remain unchanged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

from opendde_kernel.optimal import OptimalPlan, plan_opendde_optimal
from opendde_kernel.runtime.workload import WorkloadPlan, plan_workload


@dataclass(frozen=True)
class ActivationState:
    """The active public integration configuration."""

    enabled: bool
    mode: str
    integration: str
    inference_backend: str | None = None
    training_backend: str | None = None
    bioir_components: tuple[str, ...] = ()
    profile: str | None = None
    fallback_backend: str | None = None
    dp_size: int | None = None
    cp_size: int | None = None
    workload_plan: WorkloadPlan | None = None
    optimal_plan: OptimalPlan | None = None


_ENVIRONMENT_KEYS = (
    "LIFERNEL_ENABLE",
    "LIFERNEL_MODE",
    "LIFERNEL_BACKEND",
    "LIFERNEL_NUMERICAL_MODE",
    "LIFERNEL_TRAINING_FORWARD_ENGINE",
    "LIFERNEL_INFERENCE_FORWARD_ENGINE",
    "LIFERNEL_UNIFIED_API",
    "LIFERNEL_UNIFIED_TASK",
    "LIFERNEL_RESOLVED_MODE",
    "LIFERNEL_ADAPTER",
    "LIFERNEL_COMPUTE_ENGINE",
    "LIFERNEL_INFERENCE_BACKEND",
    "LIFERNEL_TRAINING_BACKEND",
    "LIFERNEL_BIOIR_MODULE_SCOPE",
    "LIFERNEL_BIOIR_COMPONENTS",
    "LIFERNEL_REQUESTED_BIOIR_COMPONENTS",
    "LIFERNEL_REQUESTED_BIOIR_MODULE_SCOPE",
    "LIFERNEL_BIOIR_ATTENTION_DIRECTIONS",
    "LIFERNEL_COMPONENT_PROFILE",
    "LIFERNEL_PAIRFORMER_BACKEND",
    "LIFERNEL_PAIRFORMER_TRIMUL_ROUTE",
    "LIFERNEL_PAIRFORMER_TRANSITION_ROUTE",
    "OPEN_DDE_KERNEL_FPF_TRIMUL_SOURCE",
    "LIFERNEL_FALLBACK_BACKEND",
    "LIFERNEL_UNSELECTED_TRIANGLE_ATTENTION",
    "LIFERNEL_EXACT_ENDING_LIBRARY",
    "LIFERNEL_EXACT_METADATA_LIBRARY",
    "LIFERNEL_EXACT_ATTENTION_DIRECTIONS",
    "LIFERNEL_DP_SIZE",
    "LIFERNEL_CP_SIZE",
    "LIFERNEL_WORKLOAD",
    "LIFERNEL_PROBLEM_SIZE",
    "LIFERNEL_TARGET_GLOBAL_BATCH_SIZE",
    "LIFERNEL_GRADIENT_ACCUMULATION_STEPS",
    "LIFERNEL_PLAN_EVIDENCE",
    "LIFERNEL_OPTIMAL_POLICY",
    "LIFERNEL_OPTIMAL_INFERENCE_ROUTE",
    "LIFERNEL_OPTIMAL_TRAINING_ROUTE",
    "LIFERNEL_OPENDDE_KERNEL_AUX_BIOIR",
    "BIOIR_KERNEL_CACHE_DIR",
    "BIOIR_TRITON_CACHE_DIR",
)
_MISSING = object()
_environment_before_enable: dict[str, str | object] | None = None
_state = ActivationState(enabled=False, mode="off", integration="opendde")
_inference_hook_active = False
_training_hook_active = False


def _configure_persistent_kernel_cache() -> None:
    """Select a stable cache before BioIR/Triton can be imported.

    BioIR otherwise defaults to a temporary directory, so a new container can
    pay the compilation cost again.  Release images may seed this directory at
    build time; ordinary installations retain it across Python processes.
    """

    root = Path(
        os.environ.get(
            "OPEN_DDE_KERNEL_CACHE_DIR",
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            / "opendde-kernel",
        )
    ).expanduser()
    bioir_root = root / "bioir"
    triton_root = bioir_root / "triton"
    bioir_root.mkdir(parents=True, exist_ok=True)
    triton_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("BIOIR_KERNEL_CACHE_DIR", str(bioir_root))
    os.environ.setdefault("BIOIR_TRITON_CACHE_DIR", str(triton_root))


def activation_state() -> ActivationState:
    """Return the current process-local activation state."""

    return _state


def enable(
    enabled: bool = True,
    *,
    mode: str | None = None,
    integration: str = "opendde",
    inference_backend: str | None = None,
    training_backend: str | None = None,
    bioir_components: str = "all",
    profile: str | None = None,
    fallback_backend: str = "auto",
    dp_size: int | None = None,
    cp_size: int | None = None,
    workload: str | None = None,
    problem_size: int | None = None,
    target_global_batch_size: int | None = None,
    check_dependencies: bool = True,
) -> ActivationState:
    """Enable OpenDDE-Kernel without changing the application's launch command.

    Call this function before OpenDDE constructs its inference runner or
    trainer.  It installs reversible lifecycle hooks around the existing
    OpenDDE classes; it does not initialize a process group or replace the
    caller's launcher.
    """

    if not enabled:
        return disable()
    # Community callers get the one supported production policy by simply
    # calling ``enable()``.  Explicit routing arguments are retained only for
    # controlled A/B tests and legacy integrations; they keep the historical
    # fast-mode semantics unless the caller explicitly names another mode.
    normalized_mode = (
        "optimal"
        if mode is None
        and inference_backend is None
        and training_backend is None
        and profile is None
        else "fast"
        if mode is None
        else mode.strip().lower()
    )
    if normalized_mode not in {"auto", "exact", "fast", "optimal"}:
        raise ValueError("mode must be auto, exact, fast, or optimal")
    normalized_integration = integration.strip().lower()
    if normalized_integration != "opendde":
        raise LookupError(
            f"unknown OpenDDE-Kernel integration {integration!r}; expected 'opendde'"
        )

    def normalize_backend(value: str | None, *, task: str) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if normalized == "lifernel":
            normalized = "opendde_kernel"
        if normalized not in {"torch", "cueq", "bioir", "opendde_kernel"}:
            raise ValueError(
                f"{task}_backend must be torch, cueq, bioir, or opendde_kernel; "
                f"got {value!r}"
            )
        if task == "training" and normalized == "bioir":
            raise ValueError(
                "BioIR is inference-only in this OpenDDE-Kernel release; use "
                "training_backend='cueq' or 'torch'"
            )
        return normalized

    normalized_profile = None if profile is None else profile.strip().lower()
    if normalized_profile not in {None, "pairformer"}:
        raise ValueError("profile must be 'pairformer' when provided")
    normalized_fallback = fallback_backend.strip().lower()
    if normalized_fallback not in {"auto", "torch", "cueq"}:
        raise ValueError("fallback_backend must be auto, torch, or cueq")
    for name, value in (("dp_size", dp_size), ("cp_size", cp_size)):
        if value is not None and (not isinstance(value, int) or value < 1):
            raise ValueError(f"{name} must be a positive integer or None")
    world_size_text = os.environ.get("WORLD_SIZE")
    workload_plan = None
    if (workload is None) != (problem_size is None):
        raise ValueError("workload and problem_size must be provided together")
    if workload is None and target_global_batch_size is not None:
        raise ValueError(
            "target_global_batch_size requires workload and problem_size"
        )
    if workload is not None:
        if cp_size is not None or dp_size is not None:
            raise ValueError(
                "automatic workload planning cannot be combined with explicit "
                "dp_size/cp_size"
            )
        world_size = int(world_size_text or "1")
        workload_plan = plan_workload(
            task=workload,
            problem_size=problem_size,
            world_size=world_size,
            target_global_batch_size=target_global_batch_size,
        )
        dp_size = workload_plan.dp_size
        cp_size = workload_plan.cp_size
    if cp_size is not None and world_size_text:
        world_size = int(world_size_text)
        if world_size % cp_size:
            raise ValueError("WORLD_SIZE must be divisible by cp_size")
        inferred_dp_size = world_size // cp_size
        if dp_size is not None and dp_size != inferred_dp_size:
            raise ValueError("dp_size * cp_size must equal WORLD_SIZE")

    optimal_plan = None
    if normalized_mode == "optimal":
        if any(
            value is not None
            for value in (inference_backend, training_backend, profile)
        ):
            raise ValueError(
                "mode='optimal' owns backend/profile selection; remove explicit "
                "inference_backend, training_backend, and profile"
            )
        optimal_plan = plan_opendde_optimal(
            cp_size=cp_size,
            module_available=lambda module: find_spec(module) is not None,
        )
        inference_backend = optimal_plan.inference.backend
        training_backend = optimal_plan.training.backend
        normalized_profile = optimal_plan.profile
        if optimal_plan.fallback_backend is not None:
            normalized_fallback = optimal_plan.fallback_backend

    normalized_inference_backend = normalize_backend(
        inference_backend, task="inference"
    )
    normalized_training_backend = normalize_backend(
        training_backend, task="training"
    )
    if normalized_profile is None and "opendde_kernel" in {
        normalized_inference_backend,
        normalized_training_backend,
    }:
        # OpenDDE-Kernel v0.2 is a Pairformer release.  Selecting it for either task
        # must not silently claim ownership of unfinished E2E components.
        normalized_profile = "pairformer"
    normalized_bioir_components = tuple(
        sorted(
            item.strip().lower()
            for item in bioir_components.split(",")
            if item.strip()
        )
    )
    from opendde_kernel.integrations.opendde_bioir_modules import (
        selected_bioir_components,
    )

    if normalized_profile == "pairformer":
        if (
            normalized_inference_backend is None
            and normalized_training_backend is None
        ):
            normalized_inference_backend = "opendde_kernel"
            normalized_training_backend = "opendde_kernel"
        elif "opendde_kernel" not in {
            normalized_inference_backend,
            normalized_training_backend,
        }:
            raise ValueError(
                "profile='pairformer' requires at least one task backend to "
                "be 'opendde_kernel'"
            )
        if normalized_fallback == "auto":
            normalized_fallback = (
                "cueq" if find_spec("cuequivariance_torch") is not None else "torch"
            )
    else:
        # The fallback selector is meaningful only for a component profile.
        normalized_fallback = None

    selected_bioir_components(",".join(normalized_bioir_components))
    if check_dependencies:
        requested = {
            backend
            for backend in (
                normalized_inference_backend,
                normalized_training_backend,
            )
            if backend not in {None, "torch"}
        }
        if normalized_fallback == "cueq":
            requested.add("cueq")
        modules = {"cueq": "cuequivariance_torch", "bioir": "bionemo_ir"}
        for backend in sorted(requested):
            if backend == "opendde_kernel":
                continue
            module = modules[backend]
            if find_spec(module) is None:
                raise ModuleNotFoundError(
                    f"{backend} backend requested but {module!r} is not "
                    "installed in this Python environment"
                )

    global _environment_before_enable, _state
    global _inference_hook_active, _training_hook_active
    if _state.enabled:
        if (
            _state.mode == normalized_mode
            and _state.integration == normalized_integration
            and _state.inference_backend == normalized_inference_backend
            and _state.training_backend == normalized_training_backend
            and _state.bioir_components == normalized_bioir_components
            and _state.profile == normalized_profile
            and _state.fallback_backend == normalized_fallback
            and _state.dp_size == dp_size
            and _state.cp_size == cp_size
            and _state.workload_plan == workload_plan
            and _state.optimal_plan == optimal_plan
        ):
            return _state
        disable()

    _environment_before_enable = {
        key: os.environ.get(key, _MISSING) for key in _ENVIRONMENT_KEYS
    }
    _configure_persistent_kernel_cache()
    os.environ["LIFERNEL_ENABLE"] = "1"
    os.environ["LIFERNEL_MODE"] = normalized_mode
    if dp_size is not None:
        os.environ["LIFERNEL_DP_SIZE"] = str(dp_size)
    if cp_size is not None:
        os.environ["LIFERNEL_CP_SIZE"] = str(cp_size)
    if workload_plan is not None:
        os.environ["LIFERNEL_WORKLOAD"] = workload_plan.task
        os.environ["LIFERNEL_PROBLEM_SIZE"] = str(workload_plan.problem_size)
        os.environ["LIFERNEL_TARGET_GLOBAL_BATCH_SIZE"] = str(
            workload_plan.target_global_batch_size
        )
        os.environ["LIFERNEL_GRADIENT_ACCUMULATION_STEPS"] = str(
            workload_plan.gradient_accumulation_steps
        )
        os.environ["LIFERNEL_PLAN_EVIDENCE"] = workload_plan.evidence_bucket
    if optimal_plan is not None:
        os.environ["LIFERNEL_OPTIMAL_POLICY"] = optimal_plan.policy
        os.environ["LIFERNEL_OPTIMAL_INFERENCE_ROUTE"] = (
            f"{optimal_plan.inference.backend}:{optimal_plan.inference.scope}"
        )
        os.environ["LIFERNEL_OPTIMAL_TRAINING_ROUTE"] = (
            f"{optimal_plan.training.backend}:{optimal_plan.training.scope}"
        )
        os.environ["LIFERNEL_OPENDDE_KERNEL_AUX_BIOIR"] = (
            "1" if "bioir-aux" in optimal_plan.inference.scope else "0"
        )
    if normalized_inference_backend is not None:
        os.environ["LIFERNEL_INFERENCE_BACKEND"] = normalized_inference_backend
    if normalized_training_backend is not None:
        os.environ["LIFERNEL_TRAINING_BACKEND"] = normalized_training_backend
    os.environ["LIFERNEL_REQUESTED_BIOIR_COMPONENTS"] = ",".join(
        normalized_bioir_components
    )
    os.environ["LIFERNEL_REQUESTED_BIOIR_MODULE_SCOPE"] = os.environ.get(
        "LIFERNEL_BIOIR_MODULE_SCOPE", "all"
    )
    if normalized_profile is not None:
        os.environ["LIFERNEL_COMPONENT_PROFILE"] = normalized_profile
        os.environ["LIFERNEL_PAIRFORMER_BACKEND"] = "opendde_kernel"
        os.environ["LIFERNEL_FALLBACK_BACKEND"] = normalized_fallback
    if "opendde_kernel" in {
        normalized_inference_backend,
        normalized_training_backend,
    }:
        # ``bioir`` is the historical name of the OpenDDE instance-adapter
        # family.  Keep it internal so old policy enums remain valid, while
        # both public task selectors and the reported compute engine identify
        # OpenDDE-Kernel's own two-pass forward/native backward implementation.
        os.environ["LIFERNEL_BACKEND"] = "bioir"
        os.environ["LIFERNEL_TRAINING_FORWARD_ENGINE"] = "two-pass"
        os.environ["LIFERNEL_INFERENCE_FORWARD_ENGINE"] = "two-pass"
    if normalized_inference_backend == "bioir":
        # Explicit BioIR inference is coverage-first.  Request every supported
        # structural delegate by default and let each delegate fail closed at
        # its real call boundary.  Known unsafe components (currently the
        # input embedder) remain visible Torch routes in the adapter report.
        os.environ["LIFERNEL_BACKEND"] = "bioir"
        os.environ["LIFERNEL_INFERENCE_FORWARD_ENGINE"] = "bioir"
        os.environ.setdefault("LIFERNEL_BIOIR_MODULE_SCOPE", "all")
        os.environ.setdefault("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", "both")
        os.environ["LIFERNEL_BIOIR_COMPONENTS"] = ",".join(
            normalized_bioir_components
        )
    elif normalized_inference_backend in {"torch", "cueq"}:
        # These routes use OpenDDE's native module configuration rather than
        # the BioIR instance adapter.
        os.environ["LIFERNEL_BACKEND"] = "torch"

    inference_hook_installed = False
    training_hook_installed = False
    try:
        from opendde_kernel.integrations.opendde_config import configure_opendde_runtime
        from opendde_kernel.integrations.opendde_runner import (
            install_runner_hook,
            uninstall_runner_hook,
        )
        from opendde_kernel.integrations.opendde_train_runner import (
            install_training_runner_hook,
            uninstall_training_runner_hook,
        )

        configure_opendde_runtime()
        inference_hook_installed = install_runner_hook()
        try:
            training_hook_installed = install_training_runner_hook()
        except ModuleNotFoundError:
            # Some OpenDDE inference installations keep ``runner.train`` in
            # the source tree without installing its optional data/training
            # dependencies.  A successfully installed inference hook remains
            # usable in that environment; an actual training invocation will
            # still surface the missing dependency at its ordinary import
            # boundary.  Do not hide the same error when no inference runner
            # is available, because then OpenDDE-Kernel has installed no usable
            # integration at all.
            if not inference_hook_installed:
                raise
            training_hook_installed = False
        if not inference_hook_installed and not training_hook_installed:
            raise ModuleNotFoundError(
                "OpenDDE-Kernel could not find a supported OpenDDE inference or "
                "training runner. Install a supported OpenDDE distribution in "
                "this Python environment, then call opendde_kernel.enable() before "
                "OpenDDE constructs its runner/model. OpenDDE does not need to "
                "be imported first."
            )
    except Exception:
        if training_hook_installed:
            uninstall_training_runner_hook()
        if inference_hook_installed:
            uninstall_runner_hook()
        _restore_environment()
        raise

    _state = ActivationState(
        enabled=True,
        mode=normalized_mode,
        integration=normalized_integration,
        inference_backend=normalized_inference_backend,
        training_backend=normalized_training_backend,
        bioir_components=normalized_bioir_components,
        profile=normalized_profile,
        fallback_backend=normalized_fallback,
        dp_size=dp_size,
        cp_size=cp_size,
        workload_plan=workload_plan,
        optimal_plan=optimal_plan,
    )
    _inference_hook_active = inference_hook_installed
    _training_hook_active = training_hook_installed
    return _state


def _restore_environment() -> None:
    global _environment_before_enable
    if _environment_before_enable is None:
        return
    for key, value in _environment_before_enable.items():
        if value is _MISSING:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)
    _environment_before_enable = None


def disable() -> ActivationState:
    """Disable future preparation and restore the original runner classes."""

    global _state, _inference_hook_active, _training_hook_active
    if _state.enabled:
        from opendde_kernel.integrations.opendde_runner import uninstall_runner_hook
        from opendde_kernel.integrations.opendde_train_runner import (
            uninstall_training_runner_hook,
        )

        if _training_hook_active:
            uninstall_training_runner_hook()
        if _inference_hook_active:
            uninstall_runner_hook()
    _training_hook_active = False
    _inference_hook_active = False
    _restore_environment()
    _state = ActivationState(enabled=False, mode="off", integration="opendde")
    return _state
