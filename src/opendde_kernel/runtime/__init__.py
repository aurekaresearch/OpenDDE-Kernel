"""Explicit runtime contracts with no import-time worker side effects."""

from opendde_kernel.runtime.inference import (
    InferenceResult,
    execute_rank_inference_work,
    gather_inference_result_manifest,
)
from opendde_kernel.runtime.launcher import ExternalLaunch, read_external_launch
from opendde_kernel.runtime.planner import plan_resources
from opendde_kernel.runtime.scheduling import (
    InferenceWorkItem,
    ordered_result_ids,
    partition_inference_work,
    validate_work_items,
)
from opendde_kernel.runtime.shape_aware import (
    ActiveShapeAwareCP,
    ShapeAwareGroupRegistry,
    activate_shape_aware_wave,
    active_shape_aware_cp,
)
from opendde_kernel.runtime.training import BatchShardSpec
from opendde_kernel.runtime.workload import (
    ShapeAwareAssignment,
    ShapeAwareWave,
    WorkloadPlan,
    WorkloadShape,
    plan_shape_aware_waves,
    plan_workload,
    recommended_cp_size,
)

__all__ = (
    "ActiveShapeAwareCP",
    "BatchShardSpec",
    "ExternalLaunch",
    "InferenceResult",
    "InferenceWorkItem",
    "ShapeAwareAssignment",
    "ShapeAwareGroupRegistry",
    "ShapeAwareWave",
    "WorkloadPlan",
    "WorkloadShape",
    "activate_shape_aware_wave",
    "active_shape_aware_cp",
    "execute_rank_inference_work",
    "gather_inference_result_manifest",
    "ordered_result_ids",
    "partition_inference_work",
    "plan_resources",
    "plan_shape_aware_waves",
    "plan_workload",
    "read_external_launch",
    "recommended_cp_size",
    "validate_work_items",
)
