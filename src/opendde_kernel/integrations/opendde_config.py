"""One public configuration surface for OpenDDE inference and training."""

from __future__ import annotations

import os
import sys
import types
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_MODES = {"auto", "exact", "fast", "optimal", "off"}
_TASK_BACKENDS = {"torch", "cueq", "bioir", "opendde_kernel"}


def ensure_cueq_legacy_triangle_api() -> None:
    """Expose the cuEq 0.11 ops through OpenDDE's historical import path.

    OpenDDE v1.1.1 imports both triangle kernels from
    ``cuequivariance_torch.primitives.triangle``.  cuEq 0.11 publishes the
    implementations from ``cuequivariance_ops_torch`` instead.  Keep the
    compatibility alias process-local so applications do not need to patch
    either project or pin an older cuEq release.
    """

    # Import the public Python facade first.  Besides being the stable package
    # boundary, it initializes cuEq's packaged CUDA-library search paths before
    # the lower-level ops extension is loaded in a clean interpreter.
    root = import_module("cuequivariance_torch")
    current = import_module("cuequivariance_ops_torch")
    required = ("triangle_attention", "triangle_multiplicative_update")
    missing = [name for name in required if not hasattr(current, name)]
    if missing:
        raise ImportError(
            "installed cuequivariance_ops_torch is missing required OpenDDE "
            "kernels: " + ", ".join(missing)
        )

    primitives_name = "cuequivariance_torch.primitives"
    triangle_name = f"{primitives_name}.triangle"
    primitives = sys.modules.get(primitives_name)
    if primitives is None:
        primitives = types.ModuleType(primitives_name)
        primitives.__path__ = []  # type: ignore[attr-defined]
        sys.modules[primitives_name] = primitives
    triangle = sys.modules.get(triangle_name)
    if triangle is None:
        triangle = types.ModuleType(triangle_name)
        sys.modules[triangle_name] = triangle
    for name in required:
        if not hasattr(triangle, name):
            setattr(triangle, name, getattr(current, name))
    primitives.triangle = triangle
    root.primitives = primitives


@dataclass(frozen=True)
class OpenDDELaunchConfig:
    enabled: bool
    mode: str
    backend: str
    numerical_mode: str
    explicit_backend: bool

    @property
    def adapter(self) -> str:
        """Public model-integration boundary, independent of the GPU engine."""

        return "opendde"


def selected_task_backend(
    task: str,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Return the explicit public backend for one OpenDDE task.

    ``None`` preserves the historical mode-based OpenDDE-Kernel route.  BioIR is
    intentionally inference-only in the compatibility release.
    """

    if task not in {"inference", "training"}:
        raise ValueError(f"unknown OpenDDE task {task!r}")
    env = os.environ if environ is None else environ
    value = env.get(f"LIFERNEL_{task.upper()}_BACKEND")
    if value is None:
        return None
    backend = value.strip().lower()
    if backend == "lifernel":
        backend = "opendde_kernel"
    if backend not in _TASK_BACKENDS:
        raise ValueError(
            f"LIFERNEL_{task.upper()}_BACKEND must be torch, cueq, bioir, or opendde_kernel"
        )
    if task == "training" and backend == "bioir":
        raise ValueError(
            "BioIR is inference-only in this OpenDDE-Kernel release; use cueq or torch"
        )
    return backend


def selected_component_fallback_backend(
    task_backend: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Return the fallback used outside a component-scoped OpenDDE-Kernel route.

    ``None`` means task-wide routing.  The first public component profile owns
    only the main Pairformer and leaves OpenDDE's other supported triangular
    sites on cuEq (or Torch when cuEq is unavailable).
    """

    # Component ownership is task-local.  An omitted task selector must keep
    # the historical route for that task instead of inheriting OpenDDE-Kernel from
    # the independently selected inference/training task.
    if task_backend != "opendde_kernel":
        return None
    env = os.environ if environ is None else environ
    profile = env.get("LIFERNEL_COMPONENT_PROFILE")
    if profile is None:
        return None
    if profile.strip().lower() != "pairformer":
        raise ValueError(
            f"LIFERNEL_COMPONENT_PROFILE must be pairformer; got {profile!r}"
        )
    backend = env.get("LIFERNEL_FALLBACK_BACKEND", "auto").strip().lower()
    if backend not in {"auto", "torch", "cueq"}:
        raise ValueError(
            f"LIFERNEL_FALLBACK_BACKEND must be auto, torch, or cueq; got {backend!r}"
        )
    cueq_available = find_spec("cuequivariance_torch") is not None
    if backend == "auto":
        backend = "cueq" if cueq_available else "torch"
        if isinstance(env, MutableMapping):
            env["LIFERNEL_FALLBACK_BACKEND"] = backend
    elif backend == "cueq" and not cueq_available:
        raise ModuleNotFoundError(
            "fallback_backend='cueq' requires cuequivariance_torch; install "
            "cuEq or use fallback_backend='auto'/'torch'"
        )
    return backend


def configure_opendde_component_profile(
    task_backend: str | None,
    environ: MutableMapping[str, str] | None = None,
) -> str | None:
    """Activate component-scoped settings only for a OpenDDE-Kernel-owned task."""

    env = os.environ if environ is None else environ
    if task_backend == "bioir":
        # A process can construct more than one runner during tests or model
        # evaluation.  Restore the user's BioIR selection after a OpenDDE-Kernel
        # task narrowed the shared adapter environment to Pairformer.
        env["LIFERNEL_BIOIR_COMPONENTS"] = env.get(
            "LIFERNEL_REQUESTED_BIOIR_COMPONENTS", "all"
        )
        env["LIFERNEL_BIOIR_MODULE_SCOPE"] = env.get(
            "LIFERNEL_REQUESTED_BIOIR_MODULE_SCOPE", "all"
        )
        env.pop("LIFERNEL_UNSELECTED_TRIANGLE_ATTENTION", None)
        return None
    fallback = selected_component_fallback_backend(task_backend, env)
    if fallback is None:
        return None
    auxiliary_bioir = env.get(
        "LIFERNEL_OPENDDE_KERNEL_AUX_BIOIR",
        "0",
    ).strip().lower() not in {"", "0", "false", "no", "off"}
    if auxiliary_bioir:
        # Optimal inference keeps the independently faster OpenDDE-Kernel
        # Pairformer/refiner operators, but does not force their unowned
        # surroundings back through slower source modules.  Deliberately omit
        # ``pairformer`` (whole-stack BioIR delegate) and ``input`` (failed its
        # numerical gate); the remaining delegates preserve the native
        # Pairformer boundary while accelerating the measured E2E bottlenecks.
        env["LIFERNEL_BIOIR_MODULE_SCOPE"] = "all"
        env["LIFERNEL_BIOIR_COMPONENTS"] = (
            "attention,msa,template,diffusion,distogram,confidence"
        )
    else:
        env["LIFERNEL_BIOIR_MODULE_SCOPE"] = "main"
        # ``attention`` selects the OpenDDE-Kernel-owned child-operator route.
        # The historical value ``pairformer`` constructs BioIR's opaque
        # whole-stack delegate and defeats the native ownership contract.
        env["LIFERNEL_BIOIR_COMPONENTS"] = "attention"
    env["LIFERNEL_UNSELECTED_TRIANGLE_ATTENTION"] = (
        "cuequivariance" if fallback == "cueq" else "torch"
    )
    return fallback


def configure_opendde_triangle_kernels(configs: object, backend: str) -> str:
    """Apply a Torch/cuEq kernel choice to an OpenDDE config object."""

    if backend not in {"torch", "cueq", "bioir", "opendde_kernel"}:
        raise ValueError(f"unknown OpenDDE backend {backend!r}")
    kernel = "cuequivariance" if backend == "cueq" else "torch"
    # OpenDDE exposes a mutable config object rather than a shared protocol.
    setattr(configs, "triangle_attention", kernel)  # noqa: B010
    setattr(configs, "triangle_multiplicative", kernel)  # noqa: B010
    return kernel


def configure_opendde_task_kernels(
    configs: object,
    selected_backend: str,
    component_fallback: str | None,
) -> str:
    """Configure a task without bypassing component-scoped adapters.

    OpenDDE-Kernel owns selected Triangle Attention sites through the original Torch
    semantic boundary.  Its fallback is an adapter decision, not a global
    OpenDDE kernel choice.  Triangle Multiplication is still unowned in this
    release and may use the explicitly requested cuEq fallback independently.
    """

    # A component-scoped OpenDDE-Kernel route must leave every *unselected* call
    # site on the requested fallback.  The main Pairformer wrapper forces its
    # selected children back through the Torch-semantic boundary before the
    # instance-local OpenDDE-Kernel operators run.  Configuring the whole model to
    # Torch here used to slow MSA, confidence and structural-refiner Attention
    # even though those modules were outside the Pairformer profile.
    configured_backend = (
        component_fallback
        if selected_backend == "opendde_kernel" and component_fallback is not None
        else selected_backend
    )
    kernel = configure_opendde_triangle_kernels(configs, configured_backend)
    return kernel


def resolve_opendde_compute_engine(
    config: OpenDDELaunchConfig,
    *,
    task: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Return an unambiguous public label for the actual compute engine.

    ``backend=bioir`` is retained as a legacy dispatch-family value because
    existing scripts and adapters rely on it.  It must not be reported as the
    implementation identity: Fast normally uses OpenDDE-Kernel's own two-pass core,
    while native BioIR is an explicit A/B route.
    """

    env = os.environ if environ is None else environ
    if config.backend == "torch":
        return "torch"
    if config.backend == "bioir" and (
        config.mode == "exact" or config.numerical_mode == "exact"
    ):
        return "opendde_kernel-exact"
    engine_key = (
        "LIFERNEL_TRAINING_FORWARD_ENGINE"
        if task == "training"
        else "LIFERNEL_INFERENCE_FORWARD_ENGINE"
    )
    raw_engine = env.get(engine_key)
    if raw_engine is None and task is None:
        training = env.get("LIFERNEL_TRAINING_FORWARD_ENGINE")
        inference = env.get("LIFERNEL_INFERENCE_FORWARD_ENGINE")
        raw_engine = training if training == inference else inference or training
    raw_engine = (raw_engine or "bioir").strip().lower()
    labels = {
        "two-pass": "opendde_kernel-two-pass",
        "native": "opendde_kernel-native",
        "exact": "opendde_kernel-exact",
        "bioir": "bioir",
        "cueq": "cueq",
        "torch": "torch",
    }
    return labels.get(raw_engine, f"opendde_kernel-{raw_engine}")


def _boolean(value: str | None, *, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in _TRUE:
        return True
    if normalized in _FALSE:
        return False
    raise ValueError(
        "LIFERNEL_ENABLE must be a boolean (1/0, true/false, yes/no, on/off); "
        f"got {value!r}"
    )


def resolve_opendde_launch_config(
    environ: Mapping[str, str] | None = None,
) -> OpenDDELaunchConfig:
    """Resolve the stable public mode while preserving legacy overrides.

    ``auto`` and ``exact`` intentionally keep the frozen Torch numerical path
    until a packaged exact accelerator is selected.  ``fast`` remains an
    explicit opt-in until the current compute engine passes the documented
    target/family holdout; do not bake a transient experiment count into the
    public configuration contract.
    """

    env = os.environ if environ is None else environ
    raw_mode = env.get("LIFERNEL_MODE", "auto").strip().lower()
    if raw_mode not in _MODES:
        raise ValueError(
            "LIFERNEL_MODE must be auto, exact, fast, optimal, or off; "
            f"got {raw_mode!r}"
        )
    # Setting a mode is itself an opt-in; otherwise LIFERNEL_ENABLE controls
    # whether the unified launcher is active.
    enabled = _boolean(env.get("LIFERNEL_ENABLE"), default="LIFERNEL_MODE" in env)
    explicit_backend = "LIFERNEL_BACKEND" in env
    if explicit_backend:
        backend = env["LIFERNEL_BACKEND"].strip().lower()
        numerical_mode = env.get("LIFERNEL_NUMERICAL_MODE", "fast")
        return OpenDDELaunchConfig(
            enabled=enabled,
            mode=raw_mode,
            backend=backend,
            numerical_mode=numerical_mode,
            explicit_backend=True,
        )
    if not enabled or raw_mode == "off":
        backend = "torch"
        numerical_mode = "compatibility"
    elif raw_mode == "fast":
        backend = "bioir"
        numerical_mode = "fast"
    elif raw_mode == "optimal":
        # The public Optimal route is resolved by ``opendde_kernel.enable`` where
        # optional dependency availability is known.  A bare environment-only
        # request fails closed rather than silently guessing a backend.
        backend = "torch"
        numerical_mode = "compatibility"
    elif raw_mode == "exact":
        from opendde_kernel.ops.exact_attention import exact_attention_available

        # A binary wheel with the accepted strict core can accelerate Exact
        # locally.  Source checkouts or lightweight wheels without both AOT
        # artifacts continue to fail closed to the frozen Torch path.
        exact_core = env.get("LIFERNEL_EXACT_ENDING_LIBRARY")
        exact_metadata = env.get("LIFERNEL_EXACT_METADATA_LIBRARY")
        packaged_exact = exact_attention_available(exact_core, exact_metadata)
        backend = "bioir" if packaged_exact else "torch"
        numerical_mode = "compatibility"
    else:
        # Exact acceleration still requires explicit exact artifacts.  The
        # always-available exact implementation is the frozen OpenDDE Torch
        # path, so safe modes fail closed to it rather than approximate BioIR.
        backend = "torch"
        numerical_mode = "compatibility"
    return OpenDDELaunchConfig(
        enabled=enabled,
        mode=raw_mode,
        backend=backend,
        numerical_mode=numerical_mode,
        explicit_backend=False,
    )


def configure_opendde_environment(
    task: str,
    environ: MutableMapping[str, str] | None = None,
) -> OpenDDELaunchConfig:
    """Apply one resolved configuration before importing an OpenDDE runner."""

    if task not in {"inference", "training"}:
        raise ValueError(f"unknown OpenDDE task {task!r}")
    env = os.environ if environ is None else environ
    explicit_numerical_mode = "LIFERNEL_NUMERICAL_MODE" in env
    config = configure_opendde_runtime(env)
    env["LIFERNEL_UNIFIED_TASK"] = task
    task_backend = selected_task_backend(task, env)
    if (
        env.get("LIFERNEL_RESOLVED_MODE") == "optimal"
        and task_backend != "opendde_kernel"
    ):
        # The Optimal plan can select BioIR for inference and OpenDDE-Kernel for
        # training in the same process environment.  Do not let the training
        # component profile override BioIR's qualified full-inference route.
        env.pop("LIFERNEL_COMPONENT_PROFILE", None)
    if (
        env.get("LIFERNEL_RESOLVED_MODE") == "optimal"
        and task_backend == "opendde_kernel"
    ):
        env.setdefault("LIFERNEL_PAIRFORMER_MAIN_ROUTE", "opendde_kernel")
        env.setdefault("LIFERNEL_PAIRFORMER_AUXILIARY_SCOPE", "structural")
        env.setdefault("LIFERNEL_FLASHPAIRFORMER_SM80", "1")
        env.setdefault("LIFERNEL_OPENDDE_FAST_PACKED_PAIR_TRANSITION", "1")
        env.setdefault("LIFERNEL_OPENDDE_FAST_PACKED_TRIMUL_BACKWARD", "1")
    if task == "inference" and task_backend == "opendde_kernel":
        # The P1 Refiner gate shows that OpenDDE-Kernel's native Attention is
        # beneficial, while replacing the already-qualified source
        # TriMul/Transition adds roughly a second of CUDA time across the
        # four structural blocks.  Route ownership per operator instead of
        # treating a selected Pairformer stack as all-or-nothing.  This is an
        # explicit OpenDDE-Kernel route; ``optimal`` remains free to select BioIR.
        # Training retains OpenDDE-Kernel's independently qualified backward.
        env.setdefault("LIFERNEL_PAIRFORMER_MAIN_ROUTE", "opendde_kernel")
        # The MSA module's pair stack runs the same TriangleAttention / TriMul / Transition contract as the main stack; on
        # the 8-job H200 test set (2026-11-05, RESULT §11) its members reproduce the cuEq route's metrics within rerun noise
        # and save 6 % of the whole inference, so it is admitted by default.  "structural" alone restores the previous scope.
        env.setdefault("LIFERNEL_PAIRFORMER_AUXILIARY_SCOPE", "msa,structural")
        env.setdefault("LIFERNEL_FLASHPAIRFORMER_SM80", "1")
        env.setdefault("LIFERNEL_PAIRFORMER_TRIMUL_ROUTE", "layout_resident")
        # The pair transition now has a fused inference member (ops/pair_transition: one GEMM with the SwiGLU epilogue
        # instead of two GEMMs plus two full passes over the 4C hidden tensors); the route falls back to the source module
        # where that member is unavailable (LIFERNEL_PAIR_TRANSITION_FUSED=0, no Triton, fp32 sites).
        env.setdefault("LIFERNEL_PAIRFORMER_TRANSITION_ROUTE", "opendde_kernel")
    # Keep the environment-only launcher contract identical to
    # ``opendde_kernel.enable``.  Without these task-local engine defaults an
    # explicit ``LIFERNEL_INFERENCE_BACKEND=bioir`` selected the BioIR adapter
    # but silently executed OpenDDE-Kernel's two-pass core, corrupting both user
    # expectations and benchmark labels.
    if task_backend == "bioir":
        env["LIFERNEL_BACKEND"] = "bioir"
        if not explicit_numerical_mode:
            env["LIFERNEL_NUMERICAL_MODE"] = "fast"
        env.setdefault("LIFERNEL_INFERENCE_FORWARD_ENGINE", "bioir")
        env.setdefault("LIFERNEL_BIOIR_MODULE_SCOPE", "all")
        env.setdefault("LIFERNEL_BIOIR_ATTENTION_DIRECTIONS", "both")
        env.setdefault("LIFERNEL_BIOIR_COMPONENTS", "all")
    elif task_backend == "opendde_kernel":
        env["LIFERNEL_BACKEND"] = "bioir"
        if not explicit_numerical_mode:
            env["LIFERNEL_NUMERICAL_MODE"] = "fast"
        env.setdefault(
            f"LIFERNEL_{task.upper()}_FORWARD_ENGINE",
            "two-pass",
        )
        if task == "training":
            # Early training recycles run under no_grad and therefore use
            # the inference engine selector. Legacy API activation initialized
            # both engines; preserve that contract without enabling the
            # optimal planner (which must not overwrite explicit controls).
            env.setdefault("LIFERNEL_INFERENCE_FORWARD_ENGINE", "two-pass")
    env["LIFERNEL_COMPUTE_ENGINE"] = (
        "opendde_kernel-two-pass"
        if task_backend == "opendde_kernel"
        else task_backend
        if task_backend is not None
        else resolve_opendde_compute_engine(config, task=task, environ=env)
    )
    return config


def configure_opendde_runtime(
    environ: MutableMapping[str, str] | None = None,
) -> OpenDDELaunchConfig:
    """Apply task-independent settings for in-process API activation."""

    env = os.environ if environ is None else environ
    config = resolve_opendde_launch_config(env)
    if not config.explicit_backend:
        env["LIFERNEL_BACKEND"] = config.backend
        env["LIFERNEL_NUMERICAL_MODE"] = config.numerical_mode
        if config.enabled and config.mode == "exact" and config.backend == "bioir":
            from opendde_kernel.ops.exact_attention import exact_attention_library_paths

            exact_core, exact_metadata = exact_attention_library_paths(
                env.get("LIFERNEL_EXACT_ENDING_LIBRARY"),
                env.get("LIFERNEL_EXACT_METADATA_LIBRARY"),
            )
            env["LIFERNEL_EXACT_ENDING_LIBRARY"] = str(exact_core)
            env["LIFERNEL_EXACT_METADATA_LIBRARY"] = str(exact_metadata)
            env.setdefault("LIFERNEL_EXACT_ATTENTION_DIRECTIONS", "both")
        if config.enabled and config.mode == "fast":
            # ``bioir`` remains the public adapter family because it owns the
            # OpenDDE injection boundary.  The accepted Fast Attention core is
            # nevertheless OpenDDE-Kernel's own two-pass forward/backward.  Keep an
            # explicit low-level override for research A/B runs, but make the
            # ordinary one-switch API independent of BioIR's opaque core.
            env.setdefault("LIFERNEL_TRAINING_FORWARD_ENGINE", "two-pass")
            env.setdefault("LIFERNEL_INFERENCE_FORWARD_ENGINE", "two-pass")
    env["LIFERNEL_UNIFIED_API"] = "1" if config.enabled else "0"
    env["LIFERNEL_RESOLVED_MODE"] = config.mode
    env["LIFERNEL_ADAPTER"] = config.adapter
    env["LIFERNEL_COMPUTE_ENGINE"] = resolve_opendde_compute_engine(config, environ=env)
    return config
