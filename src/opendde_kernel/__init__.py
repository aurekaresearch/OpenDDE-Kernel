"""OpenDDE-Kernel public contracts and lazy functional operator APIs.

Importing this namespace does not load PyTorch, CUDA, NCCL, or OpenDDE.
"""

from opendde_kernel._version import __version__


def opendde_inference_context(configs):
    """Optional native OpenDDE CLI integration; activation occurs on entry."""
    from opendde_kernel.integrations.opendde_native import opendde_inference_context as context
    return context(configs)
from opendde_kernel.activation import ActivationState, activation_state, disable, enable
from opendde_kernel.api import (
    API_VERSION,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
    triangle_attention_update,
    triangle_attention_update_capability,
    triangle_multiplicative_update,
    triangle_multiplicative_update_capability,
)
from opendde_kernel.capability import Capability
from opendde_kernel.fingerprint import (
    SemanticContractError,
    SemanticFingerprint,
    callable_semantic_fingerprint,
    require_semantic_fingerprint,
)
from opendde_kernel.integrations.opendde_bioir_modules import (
    bioir_module_coverage,
    bioir_module_report,
)
from opendde_kernel.model_api import PreparedState, prepare, prepared_state, unprepare
from opendde_kernel.optimal import OptimalPlan, OptimalTaskRoute
from opendde_kernel.parallel import (
    ExecutionContext,
    OperatorParallelMode,
    PairShardSpec,
    ParallelConfig,
    ParallelMode,
    ResourcePlan,
)
from opendde_kernel.policy import ActivationPolicy, Backend, ExecutionPolicy, NumericalMode
from opendde_kernel.runtime import (
    ActiveShapeAwareCP,
    BatchShardSpec,
    ExternalLaunch,
    InferenceResult,
    InferenceWorkItem,
    ShapeAwareAssignment,
    ShapeAwareGroupRegistry,
    ShapeAwareWave,
    WorkloadPlan,
    WorkloadShape,
    activate_shape_aware_wave,
    active_shape_aware_cp,
    execute_rank_inference_work,
    gather_inference_result_manifest,
    ordered_result_ids,
    partition_inference_work,
    plan_resources,
    plan_shape_aware_waves,
    plan_workload,
    read_external_launch,
    recommended_cp_size,
)

__all__ = (
    "API_VERSION",
    "ActivationPolicy",
    "ActivationState",
    "ActiveShapeAwareCP",
    "Backend",
    "BatchShardSpec",
    "Capability",
    "ExecutionContext",
    "ExecutionPolicy",
    "ExternalLaunch",
    "InferenceResult",
    "InferenceWorkItem",
    "NumericalMode",
    "OperatorParallelMode",
    "OptimalPlan",
    "OptimalTaskRoute",
    "PairShardSpec",
    "ParallelConfig",
    "ParallelMode",
    "PreparedState",
    "ResourcePlan",
    "SemanticContractError",
    "SemanticFingerprint",
    "ShapeAwareAssignment",
    "ShapeAwareGroupRegistry",
    "ShapeAwareWave",
    "TriangleAttentionWeights",
    "TriangleMultiplicationWeights",
    "WorkloadPlan",
    "WorkloadShape",
    "__version__",
    "opendde_inference_context",
    "activate_shape_aware_wave",
    "activation_state",
    "active_shape_aware_cp",
    "bioir_module_coverage",
    "bioir_module_report",
    "callable_semantic_fingerprint",
    "disable",
    "enable",
    "execute_rank_inference_work",
    "gather_inference_result_manifest",
    "ordered_result_ids",
    "partition_inference_work",
    "plan_resources",
    "plan_shape_aware_waves",
    "plan_workload",
    "prepare",
    "prepared_state",
    "read_external_launch",
    "recommended_cp_size",
    "require_semantic_fingerprint",
    "triangle_attention_update",
    "triangle_attention_update_capability",
    "triangle_multiplicative_update",
    "triangle_multiplicative_update_capability",
    "unprepare",
)
