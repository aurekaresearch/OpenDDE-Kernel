"""Opt-in OpenDDE v1.1.1 adapter for implemented OpenDDE-Kernel operators."""

from __future__ import annotations

import inspect
import os
from functools import wraps
from importlib import import_module
from types import MethodType
from typing import Any

from opendde_kernel.api import (
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
    opendde_fast_packed_pair_transition_enabled,
    opendde_fast_packed_trimul_backward_enabled,
    pair_transition_packed_swiglu,
    pair_transition_swiglu,
    triangle_attention_update,
    triangle_multiplicative_update,
)
from opendde_kernel.integrations.base import AdapterMetadata
from opendde_kernel.parallel import ParallelMode, ResourcePlan
from opendde_kernel.policy import Backend, ExecutionPolicy

_SUPPORTED_VERSION = "1.1.1"
_TRIMUL_MODULE = "opendde.model.triangular.triangular"
_TRIMUL_CLASSES = {
    "TriangleMultiplicationOutgoing": "outgoing",
    "TriangleMultiplicationIncoming": "incoming",
}
_TRIATT_CLASS = "TriangleAttention"
_MISSING = object()

# Full-row FlashPairformer Triangle Attention keeps about seven [N, N, C] bf16
# tensors alive at its peak: the normalized input, the packed q|k|v|gate
# projection (4), the attention value and the gated value.  Measured on H200:
# +24.2 GiB at N=1897 and +88.5 GiB at N=3631 (C=512), against 7*N*N*C*2 B =
# 24.0 / 88.0 GiB.  Row-chunked, the normalized input and the output buffer stay
# full size and about six row slices are live per chunk.
_FULL_ROW_PAIR_COPIES = 7
_CHUNKED_FULL_PAIR_COPIES = 2
_CHUNKED_ROW_COPIES = 6
_ROW_CHUNK_QUANTUM = 64


def _flashpairformer_row_chunk(x: Any, chunk_size: int | None) -> int | None:
    """Row chunk for frozen-inference FlashPairformer Triangle Attention.

    The full-row launch (``None``) is the fast path, but its working set grows
    as ~7 N^2 C and has no capacity guard: the structural-token refiner reaches
    N=3631 on a 1897-token job and needs +88 GiB where OpenDDE's chunked
    cuEquivariance path needs +28 GiB.  Keep the full-row launch whenever it
    fits in the memory the caching allocator can still hand out, otherwise use
    the largest row chunk that fits (never below OpenDDE's own chunk).
    """
    import torch

    if os.environ.get("LIFERNEL_FLASHPAIRFORMER_FULL_ROW", "auto") == "1" or not x.is_cuda:
        return None
    n_rows, n_cols, channels = (int(v) for v in x.shape[-3:])
    batch = 1
    for v in x.shape[:-3]:
        batch *= int(v)
    element = 2  # the projections run in bf16 under this route
    pair_bytes = batch * n_rows * n_cols * channels * element
    free, _total = torch.cuda.mem_get_info(x.device)
    available = free + torch.cuda.memory_reserved(x.device) - torch.cuda.memory_allocated(x.device)
    budget = float(os.environ.get("LIFERNEL_FLASHPAIRFORMER_MEMORY_FRACTION", "0.75")) * available
    if _FULL_ROW_PAIR_COPIES * pair_bytes <= budget:
        return None
    row_bytes = pair_bytes // n_rows
    rows = int((budget - _CHUNKED_FULL_PAIR_COPIES * pair_bytes) // (_CHUNKED_ROW_COPIES * row_bytes))
    rows = rows // _ROW_CHUNK_QUANTUM * _ROW_CHUNK_QUANTUM
    floor = chunk_size if chunk_size is not None else _ROW_CHUNK_QUANTUM
    if rows >= n_rows:
        return None
    return max(rows, floor)


def _with_residual(module, x, mask, **options):
    """Add a residual exactly once and release the temporary binding on errors."""
    module._lifernel_residual = x
    module._lifernel_residual_consumed = False
    try:
        update = module(x, mask=mask, **options)
        return update if getattr(module, "_lifernel_residual_consumed", False) else x + update
    finally:
        vars(module).pop("_lifernel_residual_consumed", None)
        vars(module).pop("_lifernel_residual", None)


def _current_trimul_forward(implementation):
    """The public TriMul API takes the backend directly after the mask."""
    def forward(self, z, mask=None, triangle_multiplicative="torch"):
        return implementation(
            self, z, mask, triangle_multiplicative=triangle_multiplicative
        )

    return forward


def _call_versioned_opendde_method(
    function: Any, /, *args: Any, **kwargs: Any
) -> Any:
    """Call an OpenDDE method across source-compatible signature changes.

    OpenDDE-Kernel preserves the source module as the fallback boundary.  Newer
    OpenDDE revisions removed lifecycle-only keywords such as
    ``inplace_safe`` from some Triangle modules, while the v1.1.1 adapter
    still receives them from older callers. Only known retired allocation
    hints may be removed; active numerical arguments are passed unchanged or
    rejected, never silently ignored.
    """

    from .consumer_contract import call_source_compatible
    return call_source_compatible(function, *args, **kwargs)


def selected_bioir_module_scope(value: str | None = None) -> str:
    """Return the explicit OpenDDE module-family research scope.

    ``all`` preserves the historical candidate. ``trunk`` keeps the template,
    MSA and main Pairformer stacks on BioIR while leaving the structural
    refiner and confidence head on Torch. ``main`` accelerates only the main
    48-block Pairformer stack.  These are structural model roles, never N/P
    benchmark dispatch rules.
    """

    setting = (
        os.environ.get("LIFERNEL_BIOIR_MODULE_SCOPE", "all") if value is None else value
    )
    normalized = setting.strip().lower()
    if normalized not in {"all", "trunk", "main"}:
        raise ValueError(
            f"LIFERNEL_BIOIR_MODULE_SCOPE must be all, trunk, or main; got {setting!r}"
        )
    return normalized


def bioir_module_site_selected(site_name: str, scope: str) -> bool:
    """Whether one named OpenDDE site belongs to the selected model scope."""

    scope = selected_bioir_module_scope(scope)
    if scope == "all":
        return True
    components = tuple(part for part in site_name.split(".") if part)
    main_pairformer = (
        any(part in {"pairformer", "pairformer_stack"} for part in components)
        and not {
            "template_embedder",
            "msa_module",
            "confidence_head",
            "structural_token_refiner",
        }.intersection(components)
    )
    if scope == "main":
        return main_pairformer
    return main_pairformer or any(
        part in {"template_embedder", "msa_module"} for part in components
    )


def pairformer_profile_site_selected(site_name: str, *, standalone: bool) -> bool:
    """Select native Pairformer sites with an explicit auxiliary allow-list.

    Auxiliary stacks reuse the same Python operator classes but can have
    independent residual contracts.  The main stack is always selected.  MSA
    PairStack and the structural-token refiner use the identical
    Triangle-Attention/TriMul/Transition contract and can be admitted
    explicitly after their own module and E2E gates.  Other auxiliary stacks
    remain fail-closed.  A directly adapted standalone operator remains a
    supported operator-level entry.
    """

    if standalone:
        return True

    # A bare OpenDDE model exposes ``pairformer_stack`` at the root, while the
    # real trainer can retain one or more transparent containers around it
    # (for example ``model.pairformer_stack``).  Matching only the first path
    # component silently left the P1 E2E trunk on Torch Attention and made its
    # backward materialize a 10+ GiB score/softmax tensor.  Select the stable
    # main-stack component wherever it appears, but fail closed for auxiliary
    # stacks that reuse the same Pairformer classes under a different semantic
    # contract.
    components = tuple(part for part in site_name.split(".") if part)
    auxiliary_roots = {
        "template_embedder",
        "msa_module",
        "confidence_head",
        "structural_token_refiner",
    }
    auxiliary = auxiliary_roots.intersection(components)
    if auxiliary:
        requested = {
            item.strip()
            for item in os.environ.get(
                "LIFERNEL_PAIRFORMER_AUXILIARY_SCOPE", ""
            ).split(",")
            if item.strip()
        }
        unknown = requested - {"msa", "structural"}
        if unknown:
            raise ValueError(
                "LIFERNEL_PAIRFORMER_AUXILIARY_SCOPE currently supports only "
                f"msa and structural; got {sorted(unknown)!r}"
            )
        return (
            auxiliary == {"msa_module"} and "msa" in requested
        ) or (
            auxiliary == {"structural_token_refiner"}
            and "structural" in requested
        )
    main_route = os.environ.get(
        "LIFERNEL_PAIRFORMER_MAIN_ROUTE", "opendde_kernel"
    ).strip().lower()
    if main_route == "lifernel":
        main_route = "opendde_kernel"
    if main_route not in {"opendde_kernel", "source"}:
        raise ValueError(
            "LIFERNEL_PAIRFORMER_MAIN_ROUTE must be opendde_kernel or source; "
            f"got {main_route!r}"
        )
    return main_route == "opendde_kernel" and any(
        part in {"pairformer", "pairformer_stack"} for part in components
    )


def pairformer_profile_stack_selected(site_name: str) -> bool:
    """Whether *site_name* is the main Pairformer stack itself."""

    if not pairformer_profile_site_selected(site_name, standalone=False):
        return False
    return site_name.rsplit(".", 1)[-1] in {"pairformer", "pairformer_stack"}


def _pairformer_profile_operator_route(operator: str) -> str:
    """Return the explicit operator route inside a selected Pairformer stack.

    The profile used to force every child through OpenDDE-Kernel merely because the
    enclosing stack was selected.  That made a faster Attention core lose at
    E2E when the still-unqualified local TriMul path replaced a faster cuEq
    implementation.  Keep ownership decisions independent per operator while
    preserving the historical all-OpenDDE-Kernel default.
    """

    environment_key = f"LIFERNEL_PAIRFORMER_{operator.upper()}_ROUTE"
    value = os.environ.get(environment_key, "opendde_kernel").strip().lower()
    if value == "lifernel":
        value = "opendde_kernel"
    supported = {"layout_resident", "opendde_kernel", "source"}
    if value not in supported:
        raise ValueError(
            f"{environment_key} must be one of {sorted(supported)!r}; "
            f"got {value!r}"
        )
    return value


def pairformer_capacity_attention_site_selected(site_name: str) -> bool:
    """Select the atom-expanded structural-refiner Attention capacity path.

    The structural refiner is not part of the main Pairformer performance
    profile, but its Triangle Attention sees the atom-expanded sequence.  At
    c_z=512 a crop-384 sample can therefore enter backward with roughly 2.8k
    atoms and make Torch materialize another 10+ GiB score/softmax tensor.
    Keep this exception attention-only; its TriMul/transition contracts remain
    on the configured fallback until they have their own acceptance gate.
    """

    enabled = os.environ.get(
        "LIFERNEL_OPENDDE_AUXILIARY_CAPACITY_PATHS", "0"
    ).strip()
    if enabled not in {"0", "1"}:
        raise ValueError(
            "LIFERNEL_OPENDDE_AUXILIARY_CAPACITY_PATHS must be 0 or 1"
        )
    if enabled == "0":
        return False
    components = tuple(part for part in site_name.split(".") if part)
    return "structural_token_refiner" in components


def _selected_main_blocks(
    value: str | None,
    *,
    environment_key: str,
) -> frozenset[int] | None:
    setting = (os.environ.get(environment_key, "") if value is None else value).strip()
    if not setting:
        return None
    blocks: set[int] = set()
    for item in setting.split(","):
        bounds = item.strip().split("-", 1)
        try:
            start = int(bounds[0])
            stop = start if len(bounds) == 1 else int(bounds[1])
        except ValueError as error:
            raise ValueError(
                f"{environment_key} must contain integers or ranges"
            ) from error
        if start < 0 or stop < start:
            raise ValueError(f"invalid {environment_key} range")
        blocks.update(range(start, stop + 1))
    return frozenset(blocks)


def selected_bioir_main_blocks(value: str | None = None) -> frozenset[int] | None:
    """Parse an optional main-Pairformer block set for sensitivity diagnosis."""

    return _selected_main_blocks(
        value,
        environment_key="LIFERNEL_BIOIR_MAIN_BLOCKS",
    )


def selected_exact_main_blocks(value: str | None = None) -> frozenset[int] | None:
    """Parse blocks assigned to the bitwise exact local Attention core."""

    return _selected_main_blocks(
        value,
        environment_key="LIFERNEL_EXACT_MAIN_BLOCKS",
    )


def bioir_main_block_selected(
    site_name: str,
    selected: frozenset[int] | None,
) -> bool:
    """Apply a research block filter only to the main Pairformer stack."""

    prefix = "pairformer_stack.blocks."
    if selected is None or not site_name.startswith(prefix):
        return True
    suffix = site_name[len(prefix) :]
    block_text, separator, _rest = suffix.partition(".")
    if not separator or not block_text.isdigit():
        raise ValueError(f"unexpected main Pairformer site name {site_name!r}")
    return int(block_text) in selected


class OpenDDEV111Adapter:
    """Replace supported methods on one model instance, never globally."""

    metadata = AdapterMetadata(
        adapter_id="opendde-v1.1.1",
        model_family="OpenDDE",
    )

    def __init__(
        self,
        policy: ExecutionPolicy | None = None,
        *,
        trimul_policy: ExecutionPolicy | None = None,
    ) -> None:
        self.policy = ExecutionPolicy() if policy is None else policy
        if (
            trimul_policy is None
            and self.policy.backend is Backend.BIOIR
            and self.policy.numerical_mode.value == "fast"
            and opendde_fast_packed_trimul_backward_enabled()
        ):
            # Keep BioIR for Triangle Attention while routing only TriMul to
            # OpenDDE-Kernel's own CUDA operator.  Applications opt in once and do
            # not need to construct a second policy or patch OpenDDE.
            trimul_policy = ExecutionPolicy(
                backend=Backend.CUDA,
                numerical_mode=self.policy.numerical_mode,
                allow_tf32=self.policy.allow_tf32,
                deterministic=self.policy.deterministic,
                workspace_limit_bytes=self.policy.workspace_limit_bytes,
                activation_policy=self.policy.activation_policy,
            )
        self.trimul_policy = self.policy if trimul_policy is None else trimul_policy
        self._row_layernorm_patched: list = []
        self._patched: dict[int, tuple[Any, Any]] = {}
        self.pairformer_stack_calls = 0
        self.pairformer_cuda_ms: list[float] = []
        self._pairformer_cuda_events: list[tuple[Any, Any]] = []
        self.triangle_attention_calls = {
            "opendde_kernel": 0,
            "exact": 0,
            "fallback": 0,
            "source_non_torch": 0,
        }

    def collect_pairformer_cuda_ms(self) -> list[float]:
        """Materialize deferred Pairformer timings without serializing calls.

        Recording CUDA events is asynchronous.  Synchronizing every measured
        stack call used to turn an opt-in diagnostic into a scheduling change
        and could make the measured E2E path slower than the product path.
        Settle all pending events once, when the runner emits its final report.
        """

        if not self._pairformer_cuda_events:
            return self.pairformer_cuda_ms
        import torch

        torch.cuda.synchronize()
        self.pairformer_cuda_ms.extend(
            float(start.elapsed_time(end))
            for start, end in self._pairformer_cuda_events
        )
        self._pairformer_cuda_events.clear()
        return self.pairformer_cuda_ms

    @staticmethod
    def _model_modules(model: Any) -> tuple[Any, ...]:
        modules = getattr(model, "modules", None)
        if not callable(modules):
            return (model,)
        return tuple(modules())

    @staticmethod
    def _direction(module: Any) -> str | None:
        module_type = type(module)
        if module_type.__module__ != _TRIMUL_MODULE:
            return None
        return _TRIMUL_CLASSES.get(module_type.__name__)

    @staticmethod
    def _is_triangle_attention(module: Any) -> bool:
        module_type = type(module)
        return (
            module_type.__module__ == _TRIMUL_MODULE
            and module_type.__name__ == _TRIATT_CLASS
        )

    @staticmethod
    def _is_pair_transition(module: Any) -> bool:
        """Recognize OpenDDE's gated PairTransition by its stable contract."""

        return all(
            hasattr(module, attribute)
            for attribute in (
                "c_in",
                "layernorm1",
                "linear_no_bias_a",
                "linear_no_bias_b",
                "linear_no_bias",
            )
        )

    @staticmethod
    def _is_pairformer_stack(module: Any) -> bool:
        module_type = type(module)
        return (
            module_type.__module__ == "opendde.model.modules.pairformer"
            and module_type.__name__ == "PairformerStack"
        )

    @staticmethod
    def _is_msa_module(module: Any) -> bool:
        module_type = type(module)
        return (
            module_type.__module__ == "opendde.model.modules.pairformer"
            and module_type.__name__ == "MSAModule"
        )

    @staticmethod
    def _is_template_embedder(module: Any) -> bool:
        module_type = type(module)
        return (
            module_type.__module__ == "opendde.model.modules.pairformer"
            and module_type.__name__ == "TemplateEmbedder"
        )

    @staticmethod
    def _is_confidence_head(module: Any) -> bool:
        module_type = type(module)
        return (
            module_type.__module__ == "opendde.model.modules.confidence"
            and module_type.__name__ == "ConfidenceHead"
        )

    @staticmethod
    def _is_diffusion_module(module: Any) -> bool:
        module_type = type(module)
        return (
            module_type.__module__ == "opendde.model.modules.diffusion"
            and module_type.__name__ == "DiffusionModule"
        )

    @staticmethod
    def _is_input_embedder(module: Any) -> bool:
        module_type = type(module)
        return (
            module_type.__module__ == "opendde.model.modules.embedders"
            and module_type.__name__ == "InputFeatureEmbedder"
        )

    @staticmethod
    def _is_distogram_head(module: Any) -> bool:
        module_type = type(module)
        return (
            module_type.__module__ == "opendde.model.modules.head"
            and module_type.__name__ == "DistogramHead"
        )

    @classmethod
    def _logical_attention_directions(
        cls,
        modules: tuple[Any, ...],
    ) -> dict[int, str]:
        """Map Triangle Attention children to their Pairformer role.

        OpenDDE v1.1.1 implements ending-node Attention by transposing the
        pair tensor around ``tri_att_end``.  That child therefore retains
        ``starting=True`` just like ``tri_att_start``.  The child's internal
        flag describes its local tensor contract, not its logical Pairformer
        direction, so backend selection must use the parent attribute.
        """

        directions: dict[int, str] = {}
        for parent in modules:
            for attribute, direction in (
                ("tri_att_start", "starting"),
                ("tri_att_end", "ending"),
            ):
                child = getattr(parent, attribute, None)
                if child is None or not cls._is_triangle_attention(child):
                    continue
                key = id(child)
                previous = directions.get(key)
                if previous is not None and previous != direction:
                    raise RuntimeError(
                        "one Triangle Attention module is shared by both "
                        "Pairformer directions"
                    )
                directions[key] = direction
        return directions

    @classmethod
    def _logical_attention_sites(
        cls,
        modules: tuple[Any, ...],
    ) -> dict[int, tuple[str, int]]:
        """Identify Pairformer direction and stable block order for tracing."""

        sites: dict[int, tuple[str, int]] = {}
        block_index = 0
        for parent in modules:
            children = tuple(
                (attribute, direction, getattr(parent, attribute, None))
                for attribute, direction in (
                    ("tri_att_start", "starting"),
                    ("tri_att_end", "ending"),
                )
            )
            owned = tuple(
                (direction, child)
                for _attribute, direction, child in children
                if child is not None and cls._is_triangle_attention(child)
            )
            if not owned:
                continue
            for direction, child in owned:
                key = id(child)
                previous = sites.get(key)
                value = (direction, block_index)
                if previous is not None and previous != value:
                    raise RuntimeError(
                        "one Triangle Attention module is shared by multiple "
                        "Pairformer sites"
                    )
                sites[key] = value
            block_index += 1
        return sites

    @staticmethod
    def _check_version() -> None:
        opendde = import_module("opendde")
        version = getattr(opendde, "__version__", None)
        if version != _SUPPORTED_VERSION:
            raise RuntimeError(
                f"OpenDDE {_SUPPORTED_VERSION} is required; found {version!r}"
            )

    def can_handle(self, model: Any) -> bool:
        return any(
            self._direction(module) is not None or self._is_triangle_attention(module)
            for module in self._model_modules(model)
        )

    @classmethod
    def _structural_refiner_ending_module_ids(cls, model: Any) -> frozenset[int]:
        """Return capacity-critical structural-refiner ending sites.

        Structural-token expansion can produce an internal Pairformer length
        far above the residue crop.  In CP training OpenDDE's canonical ending
        replay gathers those rows back to full shape.  Keep the release's
        accurate main-trunk fallback, while identifying only this separate
        refiner stack for OpenDDE-Kernel's row-sharded ending implementation.
        """

        named_modules = getattr(model, "named_modules", None)
        if callable(named_modules):
            named = tuple(named_modules())
            if os.environ.get("LIFERNEL_DEBUG_STRUCTURAL_ENDING_DISPATCH") == "1":
                candidates = tuple(
                    (name, type(module).__module__, type(module).__name__)
                    for name, module in named
                    if "structural_token_refiner" in name
                    and name.endswith("tri_att_end")
                )
                print(
                    f"OpenDDE-Kernel structural ending candidates: {candidates}",
                    flush=True,
                )
            selected = frozenset(
                id(module)
                for name, module in named
                if "structural_token_refiner." in f"{name}."
                and name.endswith(".tri_att_end")
                and cls._is_triangle_attention(module)
            )
            if selected:
                return selected

        # Small test doubles and unwrapped OpenDDE instances may expose the
        # stack directly without implementing named_modules().
        stack = getattr(model, "structural_token_refiner", None)
        blocks = getattr(stack, "blocks", ()) if stack is not None else ()
        return frozenset(
            id(attention)
            for block in blocks
            if (attention := getattr(block, "tri_att_end", None)) is not None
            and cls._is_triangle_attention(attention)
        )

    @staticmethod
    def _structural_refiner_block_ids(model: Any) -> frozenset[int]:
        named_modules = getattr(model, "named_modules", None)
        if callable(named_modules):
            named = dict(named_modules())
            selected = frozenset(
                id(named[parent_name])
                for name in named
                if "structural_token_refiner." in f"{name}."
                and name.endswith(".tri_att_end")
                and (parent_name := name.rsplit(".", 1)[0]) in named
            )
            if selected:
                return selected
        stack = getattr(model, "structural_token_refiner", None)
        return frozenset(id(block) for block in getattr(stack, "blocks", ()))

    def prepare(self, model: Any, plan: ResourcePlan) -> Any:
        """Install OpenDDE-Kernel paths on one OpenDDE model instance.

        Single/DP patch supported local modules.  CP additionally wraps this
        model call in a bounded Pairformer injection scope; OpenDDE retains
        its sharding and non-attention operators while OpenDDE-Kernel supplies the
        BioIR-backed arbitrary-P Triangle Attention updates.
        """

        self._check_version()
        from opendde_kernel.ops.source_attention_scope import research_scope, selected_site

        diagnostic_source_scope = research_scope()
        if diagnostic_source_scope and (plan.mode is ParallelMode.CP or getattr(model, "training", False)):
            raise ValueError("MSA source-core diagnosis requires an eval single/DP model")
        from opendde_kernel.ops.flashpairformer_attention import (
            flashpairformer_requested,
        )

        if flashpairformer_requested():
            # Source checkouts otherwise JIT-build the SM80 extension (or the
            # Triton JIT compiles the sm90 Gluon member) inside the first real
            # Pairformer call.  That made a faster steady-state stack appear
            # slower in E2E because the one-time compilation was charged to the
            # first sample.  Wheels load their packaged .so here as well, making
            # both deployment forms obey the same preparation contract.
            from opendde_kernel.ops.flashpairformer_attention import (
                preload_flashpairformer_attention,
            )

            preload_flashpairformer_attention()
        if plan.mode is ParallelMode.CP:
            if self.policy.backend is not Backend.BIOIR:
                raise NotImplementedError(
                    "OpenDDE CP preparation currently requires backend='bioir'"
                )
            from opendde_kernel.integrations.opendde_bioir_modules import (
                record_foldcp_components,
            )

            foldcp_status = record_foldcp_components(model)
            sharded_ending_module_ids = self._structural_refiner_ending_module_ids(
                model
            )
            sharded_block_ids = self._structural_refiner_block_ids(model)
            key = id(model)
            previous_instance_forward = model.__dict__.get("forward", _MISSING)
            original_forward = model.forward

            def model_forward(
                model_self,
                *args,
                _original=original_forward,
                _policy=self.policy,
                _sharded_ending_module_ids=sharded_ending_module_ids,
                _sharded_block_ids=sharded_block_ids,
                **kwargs,
            ):
                from opendde_kernel.integrations.opendde_bioir_pairformer import (
                    opendde_bioir_runtime_pairformer_scope,
                    opendde_foldcp_environment,
                )

                with (
                    opendde_foldcp_environment(plan),
                    opendde_bioir_runtime_pairformer_scope(
                        _policy,
                        sharded_ending_module_ids=_sharded_ending_module_ids,
                        sharded_block_ids=_sharded_block_ids,
                    ),
                ):
                    result = _original(*args, **kwargs)
                if foldcp_status is not None:
                    # Count only completed model calls.  This is evidence that
                    # the mixed OpenDDE Ring + BioIR local-Attention scope ran,
                    # not a claim that the full Pairformer used BioIR.
                    foldcp_status.calls += 1
                return result

            model.forward = MethodType(model_forward, model)
            self._patched[key] = (model, previous_instance_forward)
            # CP acceleration is deliberately bounded to OpenDDE's distributed
            # Pairformer pair-op hook above.  Do not also replace every
            # TriangleAttention instance in the model: confidence/template
            # modules can run outside the BF16 Pairformer autocast contract and
            # are not sharded by this execution context.
            return model
        patched = 0
        modules = self._model_modules(model)
        named_modules = getattr(model, "named_modules", None)
        module_names = (
            {id(module): name for name, module in named_modules()}
            if callable(named_modules)
            else {id(model): ""}
        )
        full_pairformer_prefixes: set[str] = set()
        if self.policy.backend is Backend.BIOIR:
            from opendde_kernel.integrations.opendde_bioir_modules import (
                install_confidence_delegate,
                install_diffusion_delegate,
                install_distogram_delegate,
                install_input_embedder_delegate,
                install_msa_delegate,
                install_pairformer_delegate,
                install_template_delegate,
                record_disabled_component,
                record_missing_component,
                record_unavailable_components,
                selected_bioir_components,
            )

            requested_components = selected_bioir_components()
            # The BioIR input embedder is finite in isolation but its real
            # OpenDDE output drives downstream BF16 trunk activations to NaN.
            # Keep it visible as an explicit Torch route until the numerical
            # contract is repaired; ``all`` must never silently emit bad data.
            validated_components = requested_components - {"input"}
            if "input" in requested_components:
                record_disabled_component(
                    model,
                    "input",
                    "e2e_numerical_gate_failed",
                )
            observed_whole_components: set[str] = set()
            record_unavailable_components(
                model,
                {
                    "attention",
                    "pairformer",
                    "msa",
                    "template",
                    "diffusion",
                    "distogram",
                    "confidence",
                },
            )
            if "input" in validated_components:
                for candidate in modules:
                    site = module_names.get(id(candidate), "")
                    if site != "input_embedder" or not self._is_input_embedder(
                        candidate
                    ):
                        continue
                    observed_whole_components.add("input")
                    previous_instance_forward = candidate.__dict__.get(
                        "forward", _MISSING
                    )
                    installed, _original_forward = install_input_embedder_delegate(
                        root_model=model,
                        module=candidate,
                        site=site,
                    )
                    if installed:
                        self._patched[id(candidate)] = (
                            candidate,
                            previous_instance_forward,
                        )
                        full_pairformer_prefixes.add(f"{site}.")
            if "pairformer" in validated_components:
                for candidate in modules:
                    site = module_names.get(id(candidate), "")
                    # The initial whole-module gate is deliberately restricted
                    # to OpenDDE's main recycling trunk.  Template/confidence
                    # stacks have distinct precision and call contracts and
                    # remain visible Torch fallbacks until separately proven.
                    if site != "pairformer_stack" or not self._is_pairformer_stack(
                        candidate
                    ):
                        continue
                    observed_whole_components.add("pairformer")
                    previous_instance_forward = candidate.__dict__.get(
                        "forward", _MISSING
                    )
                    installed, _original_forward = install_pairformer_delegate(
                        root_model=model,
                        stack=candidate,
                        site=site,
                    )
                    if installed:
                        self._patched[id(candidate)] = (
                            candidate,
                            previous_instance_forward,
                        )
                        full_pairformer_prefixes.add(f"{site}.")
            if "template" in validated_components:
                for candidate in modules:
                    site = module_names.get(id(candidate), "")
                    if site != "template_embedder" or not self._is_template_embedder(
                        candidate
                    ):
                        continue
                    observed_whole_components.add("template")
                    previous_instance_forward = candidate.__dict__.get(
                        "forward", _MISSING
                    )
                    installed, _original_forward = install_template_delegate(
                        root_model=model,
                        module=candidate,
                        site=site,
                    )
                    if installed:
                        self._patched[id(candidate)] = (
                            candidate,
                            previous_instance_forward,
                        )
                        full_pairformer_prefixes.add(f"{site}.")
            if "msa" in validated_components:
                for candidate in modules:
                    site = module_names.get(id(candidate), "")
                    if site != "msa_module" or not self._is_msa_module(candidate):
                        continue
                    observed_whole_components.add("msa")
                    previous_instance_forward = candidate.__dict__.get(
                        "forward", _MISSING
                    )
                    installed, _original_forward = install_msa_delegate(
                        root_model=model,
                        module=candidate,
                        site=site,
                    )
                    if installed:
                        self._patched[id(candidate)] = (
                            candidate,
                            previous_instance_forward,
                        )
                        full_pairformer_prefixes.add(f"{site}.")
            if "confidence" in validated_components:
                for candidate in modules:
                    site = module_names.get(id(candidate), "")
                    if site != "confidence_head" or not self._is_confidence_head(
                        candidate
                    ):
                        continue
                    observed_whole_components.add("confidence")
                    previous_instance_forward = candidate.__dict__.get(
                        "forward", _MISSING
                    )
                    installed, _original_forward = install_confidence_delegate(
                        root_model=model,
                        module=candidate,
                        site=site,
                    )
                    if installed:
                        self._patched[id(candidate)] = (
                            candidate,
                            previous_instance_forward,
                        )
                        full_pairformer_prefixes.add(f"{site}.")
            if "diffusion" in validated_components:
                for candidate in modules:
                    site = module_names.get(id(candidate), "")
                    if site != "diffusion_module" or not self._is_diffusion_module(
                        candidate
                    ):
                        continue
                    observed_whole_components.add("diffusion")
                    previous_instance_forward = candidate.__dict__.get(
                        "forward", _MISSING
                    )
                    installed, _original_forward = install_diffusion_delegate(
                        root_model=model,
                        module=candidate,
                        site=site,
                    )
                    if installed:
                        self._patched[id(candidate)] = (
                            candidate,
                            previous_instance_forward,
                        )
                        full_pairformer_prefixes.add(f"{site}.")
            if "distogram" in validated_components:
                for candidate in modules:
                    site = module_names.get(id(candidate), "")
                    if site != "distogram_head" or not self._is_distogram_head(
                        candidate
                    ):
                        continue
                    observed_whole_components.add("distogram")
                    previous_instance_forward = candidate.__dict__.get(
                        "forward", _MISSING
                    )
                    installed, _original_forward = install_distogram_delegate(
                        root_model=model,
                        module=candidate,
                        site=site,
                    )
                    if installed:
                        self._patched[id(candidate)] = (
                            candidate,
                            previous_instance_forward,
                        )
                        full_pairformer_prefixes.add(f"{site}.")
            for component in (
                validated_components
                & {
                    "input",
                    "pairformer",
                    "msa",
                    "template",
                    "diffusion",
                    "distogram",
                    "confidence",
                }
                - observed_whole_components
            ):
                record_missing_component(model, component)
        profile_stacks: list = []
        if os.environ.get("LIFERNEL_COMPONENT_PROFILE") == "pairformer":
            for candidate in modules:
                site = module_names.get(id(candidate), "")
                if (
                    not pairformer_profile_stack_selected(site)
                    or not self._is_pairformer_stack(candidate)
                ):
                    continue
                if id(candidate) in self._patched:
                    # An explicit whole-stack delegate owns this site.  The
                    # native Pairformer profile never enters this branch, but
                    # keep the guard fail-safe for research overrides.
                    continue
                previous_instance_forward = candidate.__dict__.get("forward", _MISSING)
                original_forward = candidate.forward
                signature = inspect.signature(original_forward)
                profile_trimul_route = _pairformer_profile_operator_route("trimul")

                def pairformer_forward(
                    module_self,
                    *args,
                    _original=original_forward,
                    _signature=signature,
                    _adapter=self,
                    _profile_trimul_route=profile_trimul_route,
                    **kwargs,
                ):
                    # OpenDDE's task-level config is intentionally cuEq so
                    # auxiliary stacks keep their optimized fallback.  Force
                    # only the main Pairformer back through its ordinary
                    # child calls, where the instance-local OpenDDE-Kernel wrappers
                    # below own Attention/TriMul/transition.
                    bound = _signature.bind_partial(*args, **kwargs)
                    if "triangle_attention" in _signature.parameters:
                        bound.arguments["triangle_attention"] = "torch"
                    if (
                        "triangle_multiplicative" in _signature.parameters
                        and _profile_trimul_route == "opendde_kernel"
                    ):
                        # The source route preserves OpenDDE's selected
                        # implementation (cuEq when installed, Torch for a
                        # Torch fallback).  Do not turn operator ownership
                        # into an undeclared hard dependency on cuEq.
                        bound.arguments["triangle_multiplicative"] = "torch"
                    _adapter.pairformer_stack_calls += 1
                    if os.environ.get("LIFERNEL_REPORT_PAIRFORMER_CUDA_TIME", "0") != "1":
                        return _original(*bound.args, **bound.kwargs)
                    import torch

                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    output = _original(*bound.args, **bound.kwargs)
                    end.record()
                    _adapter._pairformer_cuda_events.append((start, end))
                    return output

                candidate.forward = MethodType(pairformer_forward, candidate)
                self._patched[id(candidate)] = (
                    candidate,
                    previous_instance_forward,
                )
                profile_stacks.append(candidate)
        logical_attention_directions = self._logical_attention_directions(modules)
        logical_attention_sites = self._logical_attention_sites(modules)
        standalone_triangle_attention = self._is_triangle_attention(model)
        standalone_pair_transition = self._is_pair_transition(model)
        exact_library_available = bool(os.environ.get("LIFERNEL_EXACT_ENDING_LIBRARY"))
        exact_metadata_available = bool(
            os.environ.get("LIFERNEL_EXACT_METADATA_LIBRARY")
        )
        unselected_triangle_attention = os.environ.get(
            "LIFERNEL_UNSELECTED_TRIANGLE_ATTENTION", "torch"
        ).strip()
        if unselected_triangle_attention not in {"torch", "cuequivariance"}:
            raise ValueError(
                "LIFERNEL_UNSELECTED_TRIANGLE_ATTENTION must be torch or "
                f"cuequivariance; got {unselected_triangle_attention!r}"
            )
        if exact_library_available != exact_metadata_available:
            raise ValueError(
                "local exact Attention requires both "
                "LIFERNEL_EXACT_ENDING_LIBRARY and "
                "LIFERNEL_EXACT_METADATA_LIBRARY"
            )
        for module in modules:
            direction = self._direction(module)
            is_triangle_attention = self._is_triangle_attention(module)
            is_pair_transition = self._is_pair_transition(module)
            module_site_name = module_names.get(id(module), "")
            force_profile_route = (
                os.environ.get("LIFERNEL_COMPONENT_PROFILE") == "pairformer"
                and pairformer_profile_site_selected(
                    module_site_name,
                    standalone=module is model,
                )
            )
            capacity_attention_site = (
                is_triangle_attention
                and pairformer_capacity_attention_site_selected(module_site_name)
            )
            if (
                os.environ.get("LIFERNEL_COMPONENT_PROFILE") == "pairformer"
                and not capacity_attention_site
                and not pairformer_profile_site_selected(
                    module_site_name,
                    standalone=module is model,
                )
            ):
                # The main stack wrapper above forces only its child calls
                # through Torch-semantics entry points. Template/MSA and other
                # auxiliary stacks retain OpenDDE's configured cuEq/Torch
                # route instead of being mistaken for the native main stack.
                continue
            if any(
                module_site_name.startswith(prefix)
                for prefix in full_pairformer_prefixes
            ):
                # The enclosing BioIR Pairformer owns this call.  Patching its
                # children as well would create an unobservable double route
                # and make the hit report misleading.
                continue
            use_pair_transition_route = (
                is_pair_transition
                and _pairformer_profile_operator_route("transition") == "opendde_kernel"
                and self.policy.backend is Backend.BIOIR
                and self.policy.numerical_mode.value == "fast"
                and (
                    opendde_fast_packed_trimul_backward_enabled()
                    or opendde_fast_packed_pair_transition_enabled()
                )
                and (
                    standalone_pair_transition
                    or module_site_name.endswith("pair_transition")
                )
                and (
                    bioir_module_site_selected(
                        module_site_name,
                        selected_bioir_module_scope(),
                    )
                    or (
                        os.environ.get("LIFERNEL_COMPONENT_PROFILE")
                        == "pairformer"
                        and pairformer_profile_site_selected(
                            module_site_name,
                            standalone=module is model,
                        )
                    )
                )
            )
            if (
                direction is not None
                and force_profile_route
                and _pairformer_profile_operator_route("trimul") == "source"
            ):
                # The enclosing stack passes ``cuequivariance`` for this
                # explicitly source-owned operator.  Leaving the instance
                # untouched is important: wrapping it and then calling the
                # source would retain Python dispatch overhead in every block.
                continue
            if (
                direction is None
                and not is_triangle_attention
                and not use_pair_transition_route
            ):
                continue
            module_direction = (
                logical_attention_directions.get(id(module))
                if is_triangle_attention
                else None
            )
            module_site_index = logical_attention_sites.get(id(module), ("", -1))[1]
            use_bioir_route = False
            use_exact_route = False
            if is_triangle_attention and self.policy.backend is Backend.BIOIR:
                from opendde_kernel.integrations.opendde_bioir_pairformer import (
                    selected_bioir_attention_directions,
                    selected_exact_attention_directions,
                )

                if module_direction is None:
                    # Whole-model preparation is intentionally bounded to the
                    # Pairformer-owned Triangle Attention sites whose layout
                    # and BF16 contract have been validated.  Template,
                    # confidence, and other auxiliary modules can share the
                    # same Python class but do not share that contract.  A
                    # directly adapted standalone TriangleAttention remains a
                    # supported operator-level entry point.
                    if not standalone_triangle_attention:
                        continue
                    module_direction = (
                        "starting"
                        if bool(getattr(module, "starting", True))
                        else "ending"
                    )
                    module_site_index = 0
                    module_site_name = module_names.get(id(module), "standalone")
                site_selected = (
                    capacity_attention_site
                    or bioir_module_site_selected(
                        module_site_name,
                        selected_bioir_module_scope(),
                    )
                    or (
                        os.environ.get("LIFERNEL_COMPONENT_PROFILE")
                        == "pairformer"
                        and pairformer_profile_site_selected(
                            module_site_name,
                            standalone=module is model,
                        )
                    )
                )
                use_bioir_route = (
                    site_selected
                    and module_direction in selected_bioir_attention_directions()
                    and bioir_main_block_selected(
                        module_site_name,
                        selected_bioir_main_blocks(),
                    )
                )
                use_exact_route = (
                    site_selected
                    and exact_library_available
                    and module_direction in selected_exact_attention_directions()
                    and bioir_main_block_selected(
                        module_site_name,
                        selected_exact_main_blocks(),
                    )
                )
                use_unselected_route = (
                    site_selected
                    and module_direction is not None
                    and unselected_triangle_attention != "torch"
                )
                if (
                    not use_bioir_route
                    and not use_exact_route
                    and not use_unselected_route
                ):
                    continue
            key = id(module)
            if key in self._patched:
                continue
            previous_instance_forward = module.__dict__.get("forward", _MISSING)
            original_forward = module.forward
            policy = self.trimul_policy if direction is not None else self.policy

            if use_pair_transition_route:

                def forward(
                    module_self,
                    x,
                    *args,
                    _original=original_forward,
                    **kwargs,
                ):
                    if args or kwargs:
                        return _original(x, *args, **kwargs)
                    import torch

                    # OpenDDE reuses PairTransition in the FP32 confidence
                    # head with autocast disabled.  The native gate is a
                    # validated BF16 optimization only; auxiliary FP32 sites
                    # must preserve the original module unchanged.
                    if x.dtype is not torch.bfloat16:
                        return _original(x)
                    original_shape = x.shape
                    flattened = x.reshape(-1, original_shape[-1])
                    fused_transition = None
                    if not torch.is_grad_enabled():
                        from opendde_kernel.ops import pair_transition as _pair_transition

                        if _pair_transition.enabled() and _pair_transition.FAMILY.available(flattened.device):
                            # The ``pair_transition`` kernel family (opendde_kernel.arch): LayerNorm (the module's own) ->
                            # one Triton GEMM with the SwiGLU epilogue -> output GEMM; the outer loop below still bounds
                            # the hidden tensor by chunking rows.
                            _w_ab = _pair_transition.module_interleaved_weight(module_self, torch.bfloat16)

                            def fused_transition(rows, _w_ab=_w_ab, out=None):
                                return _pair_transition.pair_transition_forward(
                                    rows, module_self.layernorm1, _w_ab, module_self.linear_no_bias.weight, chunk_rows=0, out=out
                                )

                    packed_enabled = fused_transition is None and (
                        opendde_fast_packed_pair_transition_enabled()
                        or os.environ.get(
                            "LIFERNEL_RESEARCH_PACKED_TRANSITION", "0"
                        )
                        == "1"
                    )
                    packed_weight = (
                        torch.cat(
                            (
                                module_self.linear_no_bias_b.weight,
                                module_self.linear_no_bias_a.weight,
                            ),
                            dim=0,
                        )
                        if packed_enabled
                        else None
                    )

                    def transition_rows(rows):
                        if fused_transition is not None:
                            return fused_transition(rows)
                        normalized = module_self.layernorm1(rows)
                        if packed_weight is not None:
                            # Read the shared input once by issuing the two
                            # input projections as one GEMM.  OpenDDE-Kernel's own
                            # exact-BF16 SwiGLU retains a real backward.
                            packed = torch.nn.functional.linear(
                                normalized, packed_weight
                            )
                            hidden = pair_transition_packed_swiglu(packed)
                        else:
                            activation = module_self.linear_no_bias_a(normalized)
                            gate = module_self.linear_no_bias_b(normalized)
                            hidden = pair_transition_swiglu(activation, gate)
                        return module_self.linear_no_bias(hidden)

                    # A full N^2 x 8C packed projection is 11.0 GiB at
                    # N=1200/C=512.  It is short-lived but determines the
                    # inference capacity ceiling.  Rows are independent, so
                    # bound only inference temporaries while leaving the
                    # accepted checkpoint-training graph unchanged.  The
                    # default still gives each GEMM 524k rows, large enough to
                    # saturate A800; callers can override or disable with 0.
                    chunk_rows = int(
                        os.environ.get(
                            "LIFERNEL_PAIR_TRANSITION_INFERENCE_CHUNK_ROWS",
                            "524288",
                        )
                    )
                    if chunk_rows < 0:
                        raise ValueError(
                            "LIFERNEL_PAIR_TRANSITION_INFERENCE_CHUNK_ROWS "
                            "must be non-negative"
                        )
                    if (
                        not torch.is_grad_enabled()
                        and chunk_rows
                        and flattened.shape[0] > chunk_rows
                    ):
                        output = torch.empty_like(flattened)
                        for start in range(0, flattened.shape[0], chunk_rows):
                            stop = min(start + chunk_rows, flattened.shape[0])
                            if fused_transition is not None:
                                # The fused member's output GEMM writes the chunk's rows in place (one 0.5 GiB copy per chunk saved).
                                fused_transition(flattened[start:stop], out=output[start:stop])
                            else:
                                output[start:stop].copy_(
                                    transition_rows(flattened[start:stop])
                                )
                    else:
                        output = transition_rows(flattened)
                    return output.reshape(*original_shape[:-1], module_self.c_in)

            elif direction is not None:

                def forward(
                    module_self,
                    z,
                    mask=None,
                    inplace_safe=False,
                    _add_with_inplace=False,
                    _inplace_chunk_size=256,
                    triangle_multiplicative="torch",
                    *,
                    _direction=direction,
                    _original=original_forward,
                    _policy=policy,
                    _force_profile_route=force_profile_route,
                ):
                    # Block-level residual protocol (``_patch_inference_blocks``): the fused block forward stores the residual
                    # in ``_lifernel_residual``; when the layout-resident kernel serves the call it adds the residual in its
                    # epilogue and this forward sets ``_lifernel_residual_consumed``.  Every other path returns the plain
                    # update and the block adds it, exactly like the stock block.  (The stock TriMul forward has no
                    # ``inplace_safe`` / ``_add_with_inplace`` parameters -- ``_call_versioned_opendde_method`` filters them
                    # away -- so a fallback must never be asked to add the residual through those flags.)
                    residual_input = module_self.__dict__.pop("_lifernel_residual", None)
                    module_self._lifernel_residual_consumed = False
                    if residual_input is not None:
                        inplace_safe = False
                        _add_with_inplace = False
                    if (
                        _pairformer_profile_operator_route("trimul")
                        == "layout_resident"
                    ):
                        from opendde_kernel.ops.layout_resident_trimul import (
                            layout_resident_trimul_forward,
                        )

                        fuse_residual = bool(inplace_safe and _add_with_inplace) or (
                            residual_input is not None and residual_input is z
                        )
                        candidate = layout_resident_trimul_forward(
                            module_self,
                            z,
                            mask,
                            direction=_direction,
                            residual=fuse_residual,
                        )
                        if candidate is not None:
                            module_self._lifernel_residual_consumed = (
                                residual_input is not None and fuse_residual
                            )
                            return candidate
                        # The optional inference kernel did not admit this
                        # call.  Preserve OpenDDE's selected source backend
                        # (normally cuEq) rather than falling through to the
                        # profile's Torch compatibility policy.
                        return _call_versioned_opendde_method(
                            _original,
                            z,
                            mask=mask,
                            inplace_safe=inplace_safe,
                            _add_with_inplace=_add_with_inplace,
                            _inplace_chunk_size=_inplace_chunk_size,
                            triangle_multiplicative=triangle_multiplicative,
                        )
                    if (
                        (
                            triangle_multiplicative != "torch"
                            and not _force_profile_route
                        )
                        or (_add_with_inplace and not inplace_safe)
                        or (inplace_safe and _policy.backend is not Backend.CUDA)
                    ):
                        if _policy.backend is Backend.CUDA:
                            raise NotImplementedError(
                                "CUDA TriMul fusion does not implement this cuEq/residual "
                                "module contracts; use the explicit Torch policy for these paths"
                            )
                        return _call_versioned_opendde_method(
                            _original,
                            z,
                            mask=mask,
                            inplace_safe=inplace_safe,
                            _add_with_inplace=_add_with_inplace,
                            _inplace_chunk_size=_inplace_chunk_size,
                            triangle_multiplicative=triangle_multiplicative,
                        )
                    weights = TriangleMultiplicationWeights(
                        norm_in_weight=module_self.layer_norm_in.weight,
                        norm_in_bias=module_self.layer_norm_in.bias,
                        p_a_weight=module_self.linear_a_p.weight,
                        g_a_weight=module_self.linear_a_g.weight,
                        p_b_weight=module_self.linear_b_p.weight,
                        g_b_weight=module_self.linear_b_g.weight,
                        norm_out_weight=module_self.layer_norm_out.weight,
                        norm_out_bias=module_self.layer_norm_out.bias,
                        p_out_weight=module_self.linear_z.weight,
                        g_out_weight=module_self.linear_g.weight,
                    )
                    if inplace_safe:
                        from opendde_kernel.ops.inplace_projection import (
                            inplace_projection_epilogue,
                        )
                        from opendde_kernel.reference.triangle_multiplication_inplace import (
                            triangle_multiplicative_update_inplace,
                        )

                        return triangle_multiplicative_update_inplace(
                            z,
                            mask,
                            weights,
                            direction=_direction,
                            chunk_size=_inplace_chunk_size,
                            with_add=_add_with_inplace,
                            eps=module_self.layer_norm_in.eps,
                            projection_epilogue=inplace_projection_epilogue,
                            compact_projection_storage=True,
                        )
                    return triangle_multiplicative_update(
                        z,
                        mask,
                        weights,
                        direction=_direction,
                        eps=module_self.layer_norm_in.eps,
                        policy=_policy,
                    )

                if tuple(inspect.signature(original_forward).parameters) == (
                    "z", "mask", "triangle_multiplicative"
                ):
                    forward = _current_trimul_forward(forward)

            else:

                def forward(
                    module_self,
                    x,
                    mask=None,
                    chunk_size=None,
                    triangle_attention="torch",
                    inplace_safe=False,
                    *,
                    _original=original_forward,
                    _policy=policy,
                    _logical_direction=module_direction,
                    _site_index=module_site_index,
                    _site_name=module_site_name,
                    _use_bioir_route=use_bioir_route,
                    _use_exact_route=use_exact_route,
                    _unselected_triangle_attention=unselected_triangle_attention,
                    _adapter=self,
                    _force_profile_route=force_profile_route,
                    _diagnostic_source_site=(
                        module_site_name if selected_site(module_site_name, diagnostic_source_scope) else None
                    ),
                ):
                    # Residual protocol (inference, the vendored P=1 Pairformer functions): the caller leaves the pair tensor
                    # the update is added to in ``_lifernel_residual``; when this forward folds it into the output GEMM it sets
                    # ``_lifernel_residual_consumed`` and returns ``x + update`` (same rounding as the separate add).
                    residual_input = module_self.__dict__.pop("_lifernel_residual", None)
                    module_self._lifernel_residual_consumed = False
                    if triangle_attention != "torch" and not _force_profile_route:
                        _adapter.triangle_attention_calls["source_non_torch"] += 1
                        return _call_versioned_opendde_method(
                            _original,
                            x,
                            mask=mask,
                            chunk_size=chunk_size,
                            triangle_attention=triangle_attention,
                            inplace_safe=inplace_safe,
                        )
                    weights = TriangleAttentionWeights(
                        norm_weight=module_self.layer_norm.weight,
                        norm_bias=module_self.layer_norm.bias,
                        triangle_bias_weight=module_self.linear.weight,
                        q_weight=module_self.mha.linear_q.weight,
                        k_weight=module_self.mha.linear_k.weight,
                        v_weight=module_self.mha.linear_v.weight,
                        output_weight=module_self.mha.linear_o.weight,
                        gate_weight=module_self.mha.linear_g.weight,
                    )
                    exact_library = os.environ.get("LIFERNEL_EXACT_ENDING_LIBRARY")
                    exact_metadata = os.environ.get("LIFERNEL_EXACT_METADATA_LIBRARY")
                    if bool(exact_library) != bool(exact_metadata):
                        raise ValueError(
                            "local exact Attention requires both "
                            "LIFERNEL_EXACT_ENDING_LIBRARY and "
                            "LIFERNEL_EXACT_METADATA_LIBRARY"
                        )
                    import torch

                    use_exact = (
                        _use_exact_route
                        and bool(exact_library)
                        and not (
                            torch.is_grad_enabled()
                            and (
                                x.requires_grad
                                or any(
                                    parameter.requires_grad
                                    for parameter in module_self.parameters()
                                )
                            )
                        )
                    )
                    if use_exact:
                        _adapter.triangle_attention_calls["exact"] += 1
                        from opendde_kernel.distributed.bioir_ring import (
                            inference_local_exact_triangle_attention_update,
                        )
                        from opendde_kernel.ops.exact_attention import (
                            UnsupportedExactAttentionFamily,
                        )

                        try:
                            candidate = inference_local_exact_triangle_attention_update(
                                x,
                                mask,
                                weights,
                                # OpenDDE may express the logical ending site by
                                # transposing around a starting-form child module.
                                # Preserve the child module's actual input contract.
                                starting=bool(module_self.starting),
                                eps=module_self.layer_norm.eps,
                                inf=module_self.inf,
                                exact_library_path=exact_library,
                                exact_metadata_library_path=exact_metadata,
                            )
                        except UnsupportedExactAttentionFamily:
                            # Confidence/template sites can share the same
                            # class while running FP32 or a different head
                            # geometry. Explicit exact mode must preserve the
                            # frozen Torch result for those unsupported sites,
                            # not silently route them through approximate BioIR.
                            candidate = _call_versioned_opendde_method(
                                _original,
                                x,
                                mask=mask,
                                chunk_size=chunk_size,
                                triangle_attention="torch",
                                inplace_safe=inplace_safe,
                            )
                    elif _use_bioir_route:
                        _adapter.triangle_attention_calls["opendde_kernel"] += 1
                        effective_chunk_size = chunk_size
                        if (
                            os.environ.get("LIFERNEL_FLASHPAIRFORMER_SM80", "0")
                            == "1"
                            and not (
                                x.requires_grad
                                or any(
                                    parameter.requires_grad
                                    for parameter in module_self.parameters()
                                )
                            )
                        ):
                            # OpenDDE's historical 256-row inference chunk was
                            # a capacity workaround for materialized attention.
                            # FlashPairformer streams scores and reuses K/V
                            # across multiple query rows; retaining that outer
                            # chunk repeats projections/bias preparation and
                            # destroys the measured full-row throughput.  A
                            # frozen inference model has no backward state, so
                            # consume all rows in one launch when the ~7 N^2 C
                            # working set fits; otherwise the largest row
                            # chunk that does (the structural-token refiner
                            # reaches N=3631 on 1897-token jobs).
                            effective_chunk_size = _flashpairformer_row_chunk(
                                x, chunk_size
                            )
                        fuse_residual = (
                            residual_input is not None
                            and effective_chunk_size is None
                            and not torch.is_grad_enabled()
                        )
                        if _diagnostic_source_site is not None:
                            from opendde_kernel.ops.source_attention_scope import source_attention_scope

                            with source_attention_scope(_diagnostic_source_site):
                                candidate = triangle_attention_update(
                                    x, mask, weights, starting=module_self.starting,
                                    chunk_size=effective_chunk_size, eps=module_self.layer_norm.eps,
                                    inf=module_self.inf, mask_is_left_aligned=True, policy=_policy,
                                    site_index=_site_index,
                                    residual=residual_input if fuse_residual else None,
                                )
                        else:
                            candidate = triangle_attention_update(
                                x,
                                mask,
                                weights,
                                starting=module_self.starting,
                                chunk_size=effective_chunk_size,
                                eps=module_self.layer_norm.eps,
                                inf=module_self.inf,
                                mask_is_left_aligned=True,
                                policy=_policy,
                                site_index=_site_index,
                                residual=residual_input if fuse_residual else None,
                            )
                        module_self._lifernel_residual_consumed = fuse_residual
                    else:
                        _adapter.triangle_attention_calls["fallback"] += 1
                        candidate = _call_versioned_opendde_method(
                            _original,
                            x,
                            mask=mask,
                            chunk_size=chunk_size,
                            triangle_attention=_unselected_triangle_attention,
                            inplace_safe=inplace_safe,
                        )
                    reference = None
                    if os.environ.get("LIFERNEL_TRACE_ATTENTION_NUMERICS"):
                        import torch

                        if reference is None:
                            with torch.no_grad():
                                reference = _call_versioned_opendde_method(
                                    _original,
                                    x,
                                    mask=mask,
                                    chunk_size=chunk_size,
                                    triangle_attention="torch",
                                    inplace_safe=False,
                                )
                        from opendde_kernel.integrations.opendde_bioir_pairformer import (
                            record_attention_numerical_trace,
                        )

                        record_attention_numerical_trace(
                            reference,
                            candidate,
                            direction=_logical_direction,
                            site_index=_site_index,
                            site_name=_site_name,
                            input_tensor=x,
                            mask=mask,
                            weights=weights,
                        )
                    if reference is not None:
                        del reference
                    return candidate

            module.forward = MethodType(forward, module)
            if direction is None and not use_pair_transition_route:
                module._lifernel_supports_residual = True          # (the residual protocol above, read by the vendored P=1 functions)
            self._patched[key] = (module, previous_instance_forward)
            patched += 1
        if patched == 0 and not self._patched:
            raise TypeError(
                "no supported OpenDDE v1.1.1 Triangle Multiplication modules"
            )
        for stack in profile_stacks:                 # after the child modules carry their residual-protocol flags
            self._patch_inference_blocks(stack)
        from opendde_kernel.ops.row_layer_norm import install_row_layer_norms

        # The remaining bf16 pair-sized LayerNorms of the model (AttentionPairBias' pair bias, the MSA stack, ...): the row
        # kernel (fp32 statistics, same rounding points, bf16-ulp class) in place of torch's one-block-per-row kernel
        # (4.2 -> 1.3 ms at N=1211, C=512 on the H20).  LIFERNEL_FAST_LAYERNORM=0 leaves every module untouched.
        if not self._row_layernorm_patched:
            self._row_layernorm_patched = install_row_layer_norms(model)
        if (os.environ.get("LIFERNEL_SOURCE_ATTENTION", "0") == "1"
                or os.environ.get("LIFERNEL_SOURCE_TEMPLATE_ATTENTION", "0") == "1"):
            from opendde_kernel.ops.source_bf16_attention import STATS as source_attention_stats

            # The template-only flag reuses this native consumer selector while
            # leaving the functional main/MSA attention policy unchanged.
            # Template Attention is outside the functional main/MSA adapter.
            # Its consumer selector otherwise remains cuEq even when the
            # explicit source profile was selected for the functional core.
            for name, child in model.named_modules():
                if not (name.startswith("template_embedder.") and name.endswith(".mha")):
                    continue
                if (type(child).__module__ != "opendde.model.triangular.layers"
                        or type(child).__name__ != "Attention"):
                    raise TypeError("source template attention requires the known consumer Attention class")
                if id(child) in self._patched:
                    continue
                original_attention = child.forward
                if not {"q_x", "kv_x", "biases", "triangle_attention"}.issubset(inspect.signature(original_attention).parameters):
                    raise TypeError("unsupported source template attention signature")
                previous = child.__dict__.get("forward", _MISSING)

                def source_template_attention(module_self, q_x, kv_x, biases=None,
                                              triangle_attention="torch", *, _original=original_attention):
                    import torch

                    if torch.is_grad_enabled() or module_self.training:
                        raise RuntimeError("source template attention profile requires eval/no_grad")
                    source_attention_stats["template_calls"] += 1
                    return _original(q_x, kv_x, biases=biases, triangle_attention="torch")

                child.forward = MethodType(source_template_attention, child)
                self._patched[id(child)] = (child, previous)
                source_attention_stats["template_installed"] += 1
        return model

    @staticmethod
    def _is_pairformer_block(module: Any) -> bool:
        module_type = type(module)
        return (
            module_type.__module__ == "opendde.model.modules.pairformer"
            and module_type.__name__ == "PairformerBlock"
            and all(hasattr(module, name) for name in ("tri_mul_out", "tri_mul_in", "tri_att_start", "tri_att_end", "pair_transition", "c_s", "p_drop"))
        )

    def _patch_inference_blocks(self, stack: Any) -> None:
        """Give every ``PairformerBlock`` of the main stack an inference forward that fuses the residual adds into the producing
        kernels (``LIFERNEL_PAIR_RESIDUAL_FUSION=0`` keeps the stock block forward).

        The stock block runs ``z = z + Module(z)`` four times and materialises ``z.transpose(-2, -3)`` twice around the ending
        attention: seven N*N*C passes that are pure data movement (27 ms of a 310 ms block at N=1211, C=512 on the RTX PRO 5000).
        Here the Triangle Multiplication and Triangle Attention modules receive the residual through the ``_lifernel_residual``
        protocol: the layout-resident TriMul kernel adds it in its C' epilogue and the attention output GEMM adds it in its
        epilogue (``ops.residual_projection``); a module that did not consume the residual (any fallback: N <= 100, grad, a
        non-square or 4-D ``z``, a chunked attention) returns the plain update and the add happens here.  The stock OpenDDE
        TriMul forward has no ``inplace_safe`` / ``_add_with_inplace`` parameters, so the block never relies on those flags
        (``_call_versioned_opendde_method`` would silently drop them and the residual with them).  The ending node reads the
        transposed view in place and writes its result straight back into the row-major layout.  Every fused add keeps the stock rounding (bf16 update, one bf16
        add); the block output is bitwise what the stock block produces.  Training, grad mode, batched inputs and modules this
        adapter did not patch take the stock forward unchanged."""
        blocks = getattr(stack, "blocks", None)
        if blocks is None:
            return
        for block in blocks:
            if not self._is_pairformer_block(block) or id(block) in self._patched:
                continue
            if not all(getattr(getattr(block, name, None), "_lifernel_supports_residual", False) for name in ("tri_att_start", "tri_att_end")):
                continue
            previous_instance_forward = block.__dict__.get("forward", _MISSING)
            original_block_forward = block.forward

            @wraps(type(block).forward)
            def block_forward(
                module_self,
                *args,
                _original=original_block_forward,
                _signature=inspect.signature(original_block_forward),
                **kwargs,
            ):
                import torch

                if (
                    module_self.training
                    or torch.is_grad_enabled()
                    or os.environ.get("LIFERNEL_PAIR_RESIDUAL_FUSION", "1") != "1"
                ):
                    return _original(*args, **kwargs)

                call = _signature.bind(*args, **kwargs)
                call.apply_defaults()
                params = call.arguments
                z = params["z"]
                if z.dim() != 3 or params.get("inplace_safe", False):
                    return _original(*args, **kwargs)
                s, pair_mask = params["s"], params["pair_mask"]
                triangle_multiplicative = params["triangle_multiplicative"]
                triangle_attention = params["triangle_attention"]
                chunk_size = params["chunk_size"]
                extra_attn_bias = params["extra_attn_bias"]
                del args, kwargs, call, params

                z = _with_residual(module_self.tri_mul_out, z, pair_mask,
                                   triangle_multiplicative=triangle_multiplicative)
                z = _with_residual(module_self.tri_mul_in, z, pair_mask,
                                   triangle_multiplicative=triangle_multiplicative)
                z = _with_residual(module_self.tri_att_start, z, pair_mask,
                                   triangle_attention=triangle_attention, chunk_size=chunk_size)
                z_t = _with_residual(
                    module_self.tri_att_end,
                    z.transpose(-2, -3),
                    pair_mask.transpose(-1, -2) if pair_mask is not None else None,
                    triangle_attention=triangle_attention, chunk_size=chunk_size,
                )
                z = z_t.transpose(-2, -3)
                if not z.is_contiguous():
                    z = z.contiguous()
                z = z + module_self.pair_transition(z)
                if module_self.c_s > 0:
                    s = s + module_self.attention_pair_bias(
                        a=s,
                        s=None,
                        z=z,
                        extra_attn_bias=extra_attn_bias,
                    )
                    s = s + module_self.single_transition(s)
                return s, z

            block.forward = MethodType(block_forward, block)
            self._patched[id(block)] = (block, previous_instance_forward)

    def restore(self) -> None:
        """Restore every instance changed by this adapter."""

        if self._row_layernorm_patched:
            from opendde_kernel.ops.row_layer_norm import restore_row_layer_norms

            restore_row_layer_norms(self._row_layernorm_patched)
            self._row_layernorm_patched = []
        for module, previous in self._patched.values():
            if hasattr(module, "_lifernel_bioir_pairformer_delegate_v1"):
                from opendde_kernel.integrations.opendde_bioir_modules import (
                    release_pairformer_delegate,
                )

                release_pairformer_delegate(module)
            if hasattr(module, "_lifernel_bioir_msa_delegate_v1"):
                from opendde_kernel.integrations.opendde_bioir_modules import (
                    release_msa_delegate,
                )

                release_msa_delegate(module)
            if hasattr(module, "_lifernel_bioir_template_delegate_v1"):
                from opendde_kernel.integrations.opendde_bioir_modules import (
                    release_template_delegate,
                )

                release_template_delegate(module)
            if hasattr(module, "_lifernel_bioir_confidence_delegate_v1"):
                from opendde_kernel.integrations.opendde_bioir_modules import (
                    release_confidence_delegate,
                )

                release_confidence_delegate(module)
            if hasattr(module, "_lifernel_bioir_diffusion_delegate_v1"):
                from opendde_kernel.integrations.opendde_bioir_modules import (
                    release_diffusion_delegate,
                )

                release_diffusion_delegate(module)
            if hasattr(module, "_lifernel_bioir_input_delegate_v1"):
                from opendde_kernel.integrations.opendde_bioir_modules import (
                    release_input_embedder_delegate,
                )

                release_input_embedder_delegate(module)
            if hasattr(module, "_lifernel_bioir_distogram_delegate_v1"):
                from opendde_kernel.integrations.opendde_bioir_modules import (
                    release_distogram_delegate,
                )

                release_distogram_delegate(module)
            if previous is _MISSING:
                module.__dict__.pop("forward", None)
            else:
                module.forward = previous
        self._patched.clear()

    @property
    def patched_module_count(self) -> int:
        return len(self._patched)


class OpenDDEUnifiedAdapter(OpenDDEV111Adapter):
    """Structurally gated adapter for OpenDDE's unified train/infer branch."""

    metadata = AdapterMetadata(
        adapter_id="opendde-unified",
        model_family="OpenDDE",
    )

    def __init__(
        self,
        policy: ExecutionPolicy | None = None,
        *,
        trimul_policy: ExecutionPolicy | None = None,
    ) -> None:
        super().__init__(policy, trimul_policy=trimul_policy)
        self._checkpoint_patched: dict[int, tuple[Any, Any]] = {}
        self._bridge_methods_patched: dict[str, tuple[Any, Any]] = {}
        self._channel_major_layernorm_patched: list[tuple[Any, bool, Any]] = []
        self._owns_parameter_grad_environment = False
        self._fast_owner_ring_environment_scope: Any | None = None
        self._local_trimul_wgrad_patch: tuple[Any, Any] | None = None

    @staticmethod
    def _check_version() -> None:
        pairformer = import_module("opendde.model.modules.pairformer")
        block = getattr(pairformer, "PairformerBlock", None)
        if block is None or not hasattr(block, "forward_foldcp_local"):
            raise RuntimeError(
                "OpenDDE unified adapter requires PairformerBlock.forward_foldcp_local"
            )

    def prepare(self, model: Any, plan: ResourcePlan) -> Any:
        if plan.mode is ParallelMode.CP:
            from opendde_kernel.integrations.opendde_bioir_pairformer import (
                _make_local_trimul_parameter_gradients,
                opendde_fast_local_trimul_parameter_gradients_enabled,
                opendde_fast_owner_ring_training,
                opendde_parameter_grad_compatibility_enabled,
            )

            if self._fast_owner_ring_environment_scope is None:
                # Owner-wgrad and activation-prelaunch are consumed by
                # OpenDDE's autograd backward after ``model.forward`` has
                # returned.  A forward-only context silently disables the
                # validated schedule during the expensive half of training.
                # Keep this bounded to the complete prepared-model lifetime;
                # the context records only previously absent variables and
                # therefore preserves every explicit user setting.
                owner_ring_scope = opendde_fast_owner_ring_training(self.policy)
                owner_ring_scope.__enter__()
                self._fast_owner_ring_environment_scope = owner_ring_scope

            if (
                self._local_trimul_wgrad_patch is None
                and self.policy.numerical_mode.value == "fast"
                and opendde_fast_local_trimul_parameter_gradients_enabled()
            ):
                # The OpenDDE autograd Function resolves this helper during
                # backward, after the per-forward injection scope has exited.
                # Keep the research replacement instance-local in lifetime,
                # just like the owner-Ring environment lease above.
                foldcp_pairformer = import_module(
                    "opendde.distributed.foldcp.pairformer"
                )
                attribute = "_owner_routed_triangle_parameter_gradients"
                previous = getattr(foldcp_pairformer, attribute)
                setattr(
                    foldcp_pairformer,
                    attribute,
                    _make_local_trimul_parameter_gradients(foldcp_pairformer),
                )
                self._local_trimul_wgrad_patch = (foldcp_pairformer, previous)

            parameter_grad_key = "FOLDCP_SHARD_PARAMETER_GRADS"
            if (
                parameter_grad_key not in os.environ
                and opendde_parameter_grad_compatibility_enabled()
            ):
                # This must cover the later checkpoint backward, not only the
                # dynamic forward scope.  The adapter owns and restores the
                # value for its complete prepared lifetime.
                os.environ[parameter_grad_key] = "0"
                self._owns_parameter_grad_environment = True
        try:
            prepared = super().prepare(model, plan)
        except Exception:
            self._restore_parameter_grad_environment()
            self._restore_fast_owner_ring_environment()
            self._restore_local_trimul_wgrad_patch()
            raise
        if plan.mode is not ParallelMode.CP:
            return prepared

        # The unified branch already owns its CP mesh and calls
        # ``forward_foldcp_local`` explicitly.  The v1.1.1 model-level wrapper
        # is therefore both redundant and unsafe here: during trainer
        # evaluation it can also activate the public inference hook, whose
        # gathered Pairformer layout is not the unified branch's local-row
        # layout.  Restore the original model forward and keep only the
        # instance-local block wrappers below.
        model_key = id(model)
        patched_model = self._patched.pop(model_key, None)
        if patched_model is not None:
            patched_module, previous = patched_model
            if previous is _MISSING:
                patched_module.__dict__.pop("forward", None)
            else:
                patched_module.forward = previous

        # Current OpenDDE runs both the main and structural Pairformer through
        # ``distributed_pairformer_stack_single_bridge_update``.  Those calls
        # do not pass through ``PairformerBlock.forward_foldcp_local``, so the
        # checkpoint-safe block wrappers below cannot select OpenDDE-Kernel for this
        # path.  Patch only the two CP-local model methods, rather than the
        # whole model.forward, to cover the bridge without affecting eval or
        # non-CP execution.
        sharded_ending_module_ids = self._structural_refiner_ending_module_ids(model)
        sharded_block_ids = self._structural_refiner_block_ids(model)
        for method_name in (
            "_maybe_get_pairformer_output_foldcp_local",
            "_maybe_expand_to_structural_tokens_foldcp_local",
        ):
            original_method = getattr(model, method_name, None)
            if (
                not callable(original_method)
                or method_name in self._bridge_methods_patched
            ):
                continue
            previous_method = model.__dict__.get(method_name, _MISSING)

            def bridge_safe_forward(
                model_self,
                *args,
                _original=original_method,
                _method_name=method_name,
                _policy=self.policy,
                _sharded_ending_module_ids=sharded_ending_module_ids,
                _sharded_block_ids=sharded_block_ids,
                **kwargs,
            ):
                from opendde_kernel.integrations.opendde_bioir_pairformer import (
                    opendde_bioir_pairformer_scope,
                )

                with opendde_bioir_pairformer_scope(
                    _policy,
                    sharded_ending_module_ids=_sharded_ending_module_ids,
                    sharded_block_ids=_sharded_block_ids,
                ):
                    result = _original(*args, **kwargs)

                # Structural-token expansion is a separate OpenDDE path from
                # the ordinary Pairformer stack.  On a few large samples the
                # optimized CP path has produced a non-finite result on only
                # some ranks; letting those ranks continue creates divergent
                # CP state and eventually turns the whole prediction into
                # NaN.  In inference mode, agree across the distributed job
                # and rerun that method outside the OpenDDE-Kernel scope.  The
                # guard is opt-in for training because scanning a full pair
                # tensor there would add an avoidable hot-path cost.
                import torch

                finite_fallback = os.environ.get(
                    "LIFERNEL_STRUCTURAL_FINITE_FALLBACK", "0"
                ).strip().lower()
                if (
                    _method_name != "_maybe_expand_to_structural_tokens_foldcp_local"
                    or finite_fallback not in {"0", "1", "auto"}
                    or (
                        finite_fallback == "auto"
                        and torch.is_grad_enabled()
                    )
                ):
                    return result

                def contains_nonfinite(value: Any) -> bool:
                    if isinstance(value, torch.Tensor):
                        return not bool(torch.isfinite(value).all())
                    if isinstance(value, (tuple, list)):
                        return any(contains_nonfinite(item) for item in value)
                    if isinstance(value, dict):
                        return any(contains_nonfinite(item) for item in value.values())
                    return False

                bad = contains_nonfinite(result)
                device = next(
                    (
                        item.device
                        for item in args
                        if isinstance(item, torch.Tensor)
                    ),
                    None,
                )
                if (
                    device is not None
                    and torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                ):
                    flag = torch.tensor(
                        [int(bad)],
                        device=device,
                        dtype=torch.int32,
                    )
                    torch.distributed.all_reduce(
                        flag,
                        op=torch.distributed.ReduceOp.MAX,
                    )
                    bad = bool(flag.item())
                if not bad:
                    return result
                print(
                    "OpenDDE-Kernel structural-token result was non-finite; "
                    "falling back to the original OpenDDE path",
                    flush=True,
                )
                return _original(*args, **kwargs)

            setattr(model, method_name, MethodType(bridge_safe_forward, model))
            self._bridge_methods_patched[method_name] = (model, previous_method)

        # torch.utils.checkpoint replays the block during backward after the
        # outer model.forward scope has exited.  Patch only this model's block
        # instances so both the first pass and replay enter the same bounded
        # OpenDDE-Kernel scope without globally owning OpenDDE state.
        patched = 0
        for module in self._model_modules(model):
            original = getattr(module, "forward_foldcp_local", None)
            if not callable(original):
                continue
            key = id(module)
            if key in self._checkpoint_patched:
                continue
            previous = module.__dict__.get("forward_foldcp_local", _MISSING)

            def checkpoint_safe_forward(
                module_self,
                *args,
                _original=original,
                _policy=self.policy,
                _sharded_ending_module_ids=sharded_ending_module_ids,
                **kwargs,
            ):
                from opendde_kernel.integrations.opendde_bioir_pairformer import (
                    opendde_bioir_training_pairformer_scope,
                )

                with opendde_bioir_training_pairformer_scope(
                    _policy,
                    sharded_ending_module_ids=_sharded_ending_module_ids,
                ):
                    return _original(*args, **kwargs)

            module.forward_foldcp_local = MethodType(
                checkpoint_safe_forward,
                module,
            )
            self._checkpoint_patched[key] = (module, previous)
            patched += 1
        if patched == 0 and not self._checkpoint_patched:
            super().restore()
            self._restore_parameter_grad_environment()
            self._restore_fast_owner_ring_environment()
            self._restore_local_trimul_wgrad_patch()
            raise TypeError("no unified OpenDDE Pairformer blocks found")
        if (
            self.policy.numerical_mode.value == "fast"
            and os.environ.get("LIFERNEL_OPENDDE_FAST_CHANNEL_MAJOR_LAYERNORM", "0")
            == "1"
            and not self._channel_major_layernorm_patched
        ):
            from opendde_kernel.ops.channel_major_layer_norm import (
                install_channel_major_layer_norms,
            )

            self._channel_major_layernorm_patched = install_channel_major_layer_norms(
                model
            )
        return prepared

    def restore(self) -> None:
        if self._channel_major_layernorm_patched:
            from opendde_kernel.ops.channel_major_layer_norm import (
                restore_channel_major_layer_norms,
            )

            restore_channel_major_layer_norms(self._channel_major_layernorm_patched)
            self._channel_major_layernorm_patched.clear()
        for module, previous in self._checkpoint_patched.values():
            if previous is _MISSING:
                module.__dict__.pop("forward_foldcp_local", None)
            else:
                module.forward_foldcp_local = previous
        self._checkpoint_patched.clear()
        for method_name, (module, previous) in self._bridge_methods_patched.items():
            if previous is _MISSING:
                module.__dict__.pop(method_name, None)
            else:
                setattr(module, method_name, previous)
        self._bridge_methods_patched.clear()
        super().restore()
        self._restore_parameter_grad_environment()
        self._restore_fast_owner_ring_environment()
        self._restore_local_trimul_wgrad_patch()

    def _restore_parameter_grad_environment(self) -> None:
        if self._owns_parameter_grad_environment:
            os.environ.pop("FOLDCP_SHARD_PARAMETER_GRADS", None)
            self._owns_parameter_grad_environment = False

    def _restore_fast_owner_ring_environment(self) -> None:
        scope = self._fast_owner_ring_environment_scope
        if scope is None:
            return
        self._fast_owner_ring_environment_scope = None
        scope.__exit__(None, None, None)

    def _restore_local_trimul_wgrad_patch(self) -> None:
        patch = self._local_trimul_wgrad_patch
        if patch is None:
            return
        module, previous = patch
        module._owner_routed_triangle_parameter_gradients = previous
        self._local_trimul_wgrad_patch = None
