"""Explicit model preparation facade with reversible instance-local state."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from opendde_kernel.integrations import ModelAdapter
from opendde_kernel.parallel import ParallelConfig, ParallelMode, ResourcePlan
from opendde_kernel.policy import ExecutionPolicy
from opendde_kernel.runtime import plan_resources, read_external_launch

_STATE_ATTRIBUTE = "_lifernel_prepared_state_v1"
_TEMPLATE_PRECISION_STATE = "_opendde_template_trimul_affine_v1"


@dataclass(frozen=True)
class TemplateTriMulPreparation:
    """Ownership and live counters for one bounded inference compatibility fix."""

    status: Any = None
    owned: bool = False
    reason: str = "not_requested"

    def report(self) -> dict[str, Any]:
        counters = self.status.report() if self.status is not None else {
            "installed": 0, "calls": 0, "fallbacks": {},
        }
        return dict(counters, owned_by_prepare=self.owned, reason=self.reason)


@dataclass(frozen=True)
class PreparedState:
    plan: ResourcePlan
    adapter_id: str
    adapter: ModelAdapter
    template_trimul_precision: TemplateTriMulPreparation | None = None
    pairformer_math_profile: str = "current"


def _template_trimul_precision_request(task, environment):
    """Only an explicit OWN fast/optimal inference profile requests this fix.

    Backend.BIOIR is an internal ABI shared with the reference. It cannot
    establish ownership. Legacy task=None and training retain their old path.
    """
    if task != "inference":
        return False
    if environment.get("LIFERNEL_PAIRFORMER_COMPAT", "current").strip().lower() in {"6f6a2ca", "template-6f6a2ca"}:
        return False
    from opendde_kernel.integrations.opendde_config import (
        resolve_opendde_launch_config,
        selected_task_backend,
    )

    if selected_task_backend("inference", environment) != "opendde_kernel":
        return False
    if environment.get("LIFERNEL_COMPONENT_PROFILE", "").strip().lower() != "pairformer":
        return False
    mode = environment.get("LIFERNEL_MODE", "auto").strip().lower()
    if mode not in {"fast", "optimal"}:
        # The normal environment-only OWN launcher can leave raw mode absent
        # (or auto) after resolving its explicit internal BIOIR/fast ABI.
        # Raw exact/off must still win over stale fast/backend settings.
        if mode != "auto":
            return False
        resolved = resolve_opendde_launch_config(environment)
        if not (resolved.explicit_backend and resolved.backend == "bioir"
                and resolved.numerical_mode.strip().lower() == "fast"):
            return False
    if environment.get("LIFERNEL_NUMERICAL_MODE", "fast").strip().lower() != "fast":
        return False
    setting = environment.get("OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_AFFINE", "auto").strip().lower()
    if setting not in {"auto", "off"}:
        raise ValueError("OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_AFFINE must be auto or off")
    return setting == "auto"


def _prepare_template_trimul_precision(model, *, member="affine"):
    template = getattr(model, "template_embedder", None)
    if getattr(template, "_lifernel_bioir_template_delegate_v1", None) is not None:
        return TemplateTriMulPreparation(reason="template_delegate_bypasses_source")
    previous = model.__dict__.get(_TEMPLATE_PRECISION_STATE)
    if previous is not None:
        # An earlier explicit installer remains caller-owned, even if its
        # idempotent install function would return the same status object.
        return TemplateTriMulPreparation(previous, False, "external_binding")
    if template is None:
        return TemplateTriMulPreparation(reason="no_template")
    from opendde_kernel.ops.template_trimul_precision import install_template_trimul_affine_compat

    # Keep the historical default call/report stable. Strict is an explicit
    # candidate member, selected from the caller's environment snapshot only.
    status = (install_template_trimul_affine_compat(model) if member == "affine"
              else install_template_trimul_affine_compat(model, member=member))
    owned = model.__dict__.get(_TEMPLATE_PRECISION_STATE) is status
    return TemplateTriMulPreparation(status, owned,
                                    "installed" if status.installed else "no_eligible_modules")


def _load_adapter(
    adapter: str | ModelAdapter,
    policy: ExecutionPolicy,
) -> ModelAdapter:
    if not isinstance(adapter, str):
        if not isinstance(adapter, ModelAdapter):
            raise TypeError("adapter must be an adapter ID or ModelAdapter instance")
        return adapter
    if adapter not in {"opendde", "opendde-v1.1.1", "opendde-unified"}:
        raise LookupError(f"unknown built-in adapter: {adapter}")
    if adapter == 'opendde':
        from opendde_kernel.integrations.consumer_contract import create_compatible_opendde_adapter
        return create_compatible_opendde_adapter(policy)
    from opendde_kernel.integrations.opendde_v1_1_1 import (
        OpenDDEUnifiedAdapter,
        OpenDDEV111Adapter,
    )

    adapter_type = (
        OpenDDEUnifiedAdapter if adapter == "opendde-unified" else OpenDDEV111Adapter
    )
    return adapter_type(policy=policy)


def prepare(
    model: Any,
    *,
    adapter: str | ModelAdapter,
    parallel: ParallelConfig | None = None,
    policy: ExecutionPolicy | None = None,
    worker_count: int | None = None,
    environment: Mapping[str, str] | None = None,
    task: str | None = None,
) -> Any:
    """Prepare one caller-owned model without changing model source files.

    An existing external launcher is read but never initialized here. Without
    external rank metadata, explicit ``devices`` determine worker count;
    otherwise a single worker is assumed.

    ``task=None`` retains legacy preparation. Explicit ``task='inference'``
    permits the bounded template-affine compatibility fix only for an OWN
    fast/optimal Pairformer profile; reference and training tasks do not opt in.
    """

    if task not in {None, "inference", "training"}:
        raise ValueError("task must be inference, training, or None")
    if hasattr(model, _STATE_ATTRIBUTE):
        raise RuntimeError("model is already prepared by OpenDDE-Kernel")
    parallel = ParallelConfig() if parallel is None else parallel
    policy = ExecutionPolicy() if policy is None else policy
    environment = os.environ if environment is None else environment
    from opendde_kernel.integrations.legacy_pairformer import (
        requested_profile, preparation_scope, validate_runtime_profile,
    )

    pairformer_profile = requested_profile(environment, task=task)
    validate_runtime_profile(pairformer_profile, os.environ, model)
    if pairformer_profile != "current":
        from opendde_kernel.integrations.opendde_config import selected_task_backend

        if selected_task_backend("inference", environment) != "opendde_kernel":
            raise ValueError("6f6a2ca Pairformer compatibility belongs only to the OWN inference route")
    precision_requested = _template_trimul_precision_request(task, environment)
    precision_member = "affine"
    if precision_requested:
        precision_member = environment.get("OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_MEMBER", "affine").strip().lower()
        if precision_member not in {"affine", "strict_bf16", "source_bf16"}:
            raise ValueError("OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_MEMBER must be affine, strict_bf16 or source_bf16")
    launch = read_external_launch(environment)
    inferred_workers = (
        launch.world_size
        if launch is not None
        else (len(parallel.devices) if parallel.devices is not None else 1)
    )
    if worker_count is None:
        worker_count = inferred_workers
    elif launch is not None and worker_count != launch.world_size:
        raise ValueError("worker_count conflicts with the external launcher")
    selected_adapter = _load_adapter(adapter, policy)
    plan = plan_resources(parallel, worker_count)
    if pairformer_profile != "current" and plan.mode is ParallelMode.CP:
        raise ValueError("6f6a2ca Pairformer compatibility is initially a single-device/DP experiment")
    try:
        with preparation_scope(pairformer_profile):
            prepared = selected_adapter.prepare(model, plan)
    except BaseException as preparation_error:
        # Adapters can install instance wrappers before a later check fails.
        # Do not publish prepared state or replace the original failure with
        # an error from cleanup; failed cleanup must remain explicit.
        try:
            restore = getattr(selected_adapter, "restore", None)
            if callable(restore):
                restore()
            else:
                preparation_error.add_note(
                    "Adapter prepare rollback unavailable: no callable restore; "
                    "the model may remain partially prepared."
                )
        except BaseException as rollback_error:
            preparation_error.add_note(
                "Adapter prepare rollback failed: "
                f"{type(rollback_error).__name__}: {rollback_error}; "
                "the model may remain partially prepared."
            )
        raise
    if prepared is not model:
        restore = getattr(selected_adapter, "restore", None)
        if callable(restore):
            restore()
        raise RuntimeError("v0.1 adapters must preserve the original model instance")
    precision = None
    if precision_requested:
        try:
            precision = _prepare_template_trimul_precision(model, member=precision_member)
        except Exception:
            restore = getattr(selected_adapter, "restore", None)
            if callable(restore):
                restore()
            raise
    setattr(
        model,
        _STATE_ATTRIBUTE,
        PreparedState(plan, selected_adapter.metadata.adapter_id, selected_adapter, precision, pairformer_profile),
    )
    return model


def prepared_state(model: Any) -> PreparedState | None:
    return getattr(model, _STATE_ATTRIBUTE, None)


def unprepare(model: Any) -> Any:
    """Restore an explicitly prepared model instance."""

    state = prepared_state(model)
    if state is None:
        raise RuntimeError("model is not prepared by OpenDDE-Kernel")
    restore = getattr(state.adapter, "restore", None)
    if not callable(restore):
        raise TypeError(f"adapter {state.adapter_id!r} is not reversible")
    precision = state.template_trimul_precision
    if precision is not None and precision.owned:
        from opendde_kernel.ops.template_trimul_precision import uninstall_template_trimul_affine_compat

        if not uninstall_template_trimul_affine_compat(model):
            raise RuntimeError("template TriMul precision ownership changed; restore later wrappers first")
    restore()
    delattr(model, _STATE_ATTRIBUTE)
    return model
