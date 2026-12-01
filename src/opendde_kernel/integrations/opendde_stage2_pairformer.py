"""Pairformer CP bridge for no-FoldCP OpenDDE models.

The upstream model keeps its original full-tensor API.  OpenDDE-Kernel replaces
the stack call at runtime, shards pair rows once, keeps every Pairformer block
on that persistent shard, and gathers only at the stack boundary.  The model
source and its parameters remain untouched.
"""

from __future__ import annotations

import inspect
import os
from importlib import import_module
from types import MethodType
from typing import Any

from opendde_kernel.fingerprint import (
    SemanticContractError,
    callable_semantic_fingerprint,
)
from opendde_kernel.integrations.base import AdapterMetadata
from opendde_kernel.parallel import (
    ExecutionContext,
    PairShardSpec,
    ParallelMode,
    ResourcePlan,
)
from opendde_kernel.policy import Backend, ExecutionPolicy
from opendde_kernel.runtime.shape_aware import active_shape_aware_cp

# OpenDDE beta/stage3-nocp@6ef386ac. The persistent CP stack reconstructs the
# block schedule explicitly, so unlike P1 atomic wrappers it may only run when
# these scheduling bodies retain the exact semantics that were validated.
_STAGE3_NOCP_CONTRACTS = {
    # OpenDDE beta/stage3-nocp@6ef386ac.
    (
        "self",
        "s",
        "z",
        "pair_mask",
        "triangle_multiplicative",
        "triangle_attention",
        "inplace_safe",
        "chunk_size",
        "extra_attn_bias",
    ): (
        "b7ba8ac7a384ddd0314c9d21d1276ca7374c7278bd63ab7b1c4b0e8b36163412",
        "f35e578e19430034f1f2e5cdff35d4041e40bcd3747487d5347643a08090671a",
    ),
    # OpenDDE beta/stage3-nocp@dd23d031.  This refactor removed the
    # inference-only inplace_safe plumbing while keeping the training
    # Pairformer arithmetic and public tensor contract unchanged.
    (
        "self",
        "s",
        "z",
        "pair_mask",
        "triangle_multiplicative",
        "triangle_attention",
        "chunk_size",
        "extra_attn_bias",
    ): (
        "d84dd3e227615363466e0634016526dc0630adeff68d091e776d1aac324043d8",
        "c6e0d51a25270ad7fd4b5c5c74e2d2089a8d51c2d688514c3a577f5ad9475833",
    ),
}


def _require_supported_fingerprint(
    function: Any,
    *,
    expected_digest: str,
    label: str,
) -> None:
    # A whole-stack replacement owns Python control flow, not merely the list
    # of executable tokens. Preserve block/statement boundaries; a reindent can
    # change the schedule even if the legacy public token digest stays equal.
    observed = callable_semantic_fingerprint(
        function, algorithm="python-structured-token-sha256-v2"
    )
    if observed.digest != expected_digest:
        raise SemanticContractError(
            f"{label} changed: expected semantic fingerprint "
            f"{expected_digest}, observed {observed.digest}. OpenDDE-Kernel did not "
            "replace this structure; register and validate a matching adapter."
        )


def _contract_for_block_forward(function: Any) -> tuple[str, str]:
    parameters = tuple(inspect.signature(function).parameters)
    contract = _STAGE3_NOCP_CONTRACTS.get(parameters)
    if contract is None:
        raise SemanticContractError(
            "unsupported OpenDDE noCP PairformerBlock.forward signature; "
            f"supported {tuple(_STAGE3_NOCP_CONTRACTS)}, found {parameters}"
        )
    return contract


def _active_cp_coordinates(topology: Any) -> tuple[Any, int, int]:
    """Resolve the scoped CP subgroup without changing the static default."""

    active = active_shape_aware_cp()
    if active is None:
        return topology.group_cp, topology.cp_rank, topology.cp_size
    return active.process_group, active.cp_rank, active.cp_size


def _padded_cp_has_empty_rank(n_token: int, cp_size: int) -> bool:
    """Return whether equal-width ceil sharding gives a rank no real rows."""

    if cp_size <= 1:
        return False
    tile = (int(n_token) + int(cp_size) - 1) // int(cp_size)
    return (int(cp_size) - 1) * tile >= int(n_token)


def _should_bypass_inference_cp(
    *,
    n_token: int,
    cp_size: int,
    training: bool,
) -> bool:
    """Keep under-filled inference shapes off the distributed stack.

    The full pair tensor still exists at the public Pairformer boundary, so
    inference may collectively run the unchanged local stack before any row
    sharding occurs.  This is useful only for latency: training must retain
    the distributed graph and its gradient/loss semantics.  Same-environment
    rank-max controls place the crossover between N800/N1000 for P2 and
    N700/N800 for P4, so each topology has its own conservative boundary.
    """

    if int(cp_size) <= 1:
        return False
    if training:
        return False
    if os.environ.get("LIFERNEL_MODE", "").strip().lower() != "optimal":
        return False
    if (
        os.environ.get("LIFERNEL_FALLBACK_BACKEND", "cueq").strip().lower()
        != "cueq"
    ):
        return False
    raw_threshold = os.environ.get("LIFERNEL_INFERENCE_CP_LOCAL_BYPASS_MAX_N")
    if raw_threshold is None:
        threshold = {2: 800, 4: 700}.get(int(cp_size), 0)
        return int(n_token) <= threshold
    try:
        threshold = int(raw_threshold)
    except ValueError as error:
        raise ValueError(
            "LIFERNEL_INFERENCE_CP_LOCAL_BYPASS_MAX_N must be an integer"
        ) from error
    if threshold < 0:
        raise ValueError(
            "LIFERNEL_INFERENCE_CP_LOCAL_BYPASS_MAX_N must be non-negative"
        )
    return int(n_token) <= threshold


def _use_local_ring_trimul_auto(*, world_size: int, local_size: int) -> bool:
    """Select the measured training break-even for local Ring TriMul."""

    return int(world_size) >= 4 and int(local_size) >= 192


def _requires_local_ring_trimul_capacity(
    *, block: Any, world_size: int, original_size: int
) -> bool:
    """Keep a full cuEq TriMul temporary out of capacity-limited CP cells."""

    if int(world_size) <= 1:
        return False
    channels = max(
        int(block.tri_mul_out.c_hidden),
        int(block.tri_mul_in.c_hidden),
    )
    full_projection_bytes = int(original_size) ** 2 * channels * 4
    threshold = int(
        os.environ.get(
            "FOLDCP_OWNED_CHANNEL_PROJECTION_THRESHOLD_BYTES",
            str(4 * 1024**3),
        )
    )
    return full_projection_bytes > threshold


def _valid_pair_token_count(pair_mask: Any, padded_n: int) -> int:
    """Return the real token count encoded by a padded square pair mask."""

    if pair_mask is None or getattr(pair_mask, "ndim", 0) < 2:
        return int(padded_n)
    diagonal = pair_mask.diagonal(dim1=-2, dim2=-1)
    if diagonal.ndim > 1:
        diagonal = diagonal.reshape(-1, diagonal.shape[-1]).amax(dim=0)
    return int((diagonal > 0).sum().item())


def _local_single_rows(value: Any, spec: Any) -> Any:
    """Return this CP rank's padded token rows from a replicated tensor."""

    from torch.nn import functional
    from opendde_kernel.integrations.cp_owned_pair_cache import ownership
    owner=ownership(value)
    if owner is not None:
        if (owner.n,owner.start,owner.length)!=(spec.original_size,spec.row_start,spec.valid_rows):
            raise ValueError('local single bias ownership differs')
        return functional.pad(value,(0,0,0,spec.local_size-spec.valid_rows)).contiguous()

    valid = value.narrow(-2, int(spec.row_start), int(spec.valid_rows))
    padding = int(spec.local_size) - int(spec.valid_rows)
    if padding:
        valid = functional.pad(valid, (0, 0, 0, padding))
    return valid.contiguous()


def _distributed_attention_pair_bias(
    module: Any,
    s: Any,
    z_local: Any,
    spec: Any,
    group: Any,
    extra_attn_bias: Any = None,
) -> Any:
    """Run Pairformer's single update with local query rows.

    K/V and the single state remain replicated (O(N*C)); only Q rows and pair
    bias stay on their owning rank.  Backward sums the compact replicated
    single/parameter gradients, while the O(N^2*C) pair gradient remains row
    sharded.  This removes the per-block full-pair gather without changing the
    OpenDDE module or its parameter layout.
    """

    import torch
    import torch.distributed as dist

    from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import (
        gather_replicated_pair_rows,
    )

    def local_forward(single: Any, pair_local: Any) -> Any:
        normalized = module.layernorm_a(single)
        query_local = _local_single_rows(normalized, spec)
        local_bias = extra_attn_bias
        if local_bias is not None:
            from opendde_kernel.integrations.cp_owned_pair_cache import ownership
            if ownership(local_bias) is None and local_bias.shape[-2:] != (spec.original_size, spec.original_size):
                raise ValueError('CP structural bias must end in full query/key axes')
            local_bias = _local_single_rows(local_bias, spec)
        return module.standard_multihead_attention(
            query_local,
            normalized,
            pair_local,
            extra_attn_bias=local_bias,
        )

    class DistributedAttentionPairBias(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, single: Any, pair_local: Any, *parameters: Any):
            ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
            ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
            ctx.save_for_backward(single, pair_local, *parameters)
            local_output = local_forward(single, pair_local)
            return gather_replicated_pair_rows(
                local_output,
                spec,
                row_dim=-2,
                group=group,
            )

        @staticmethod
        def backward(ctx: Any, full_gradient: Any):
            single, pair_local, *parameters = ctx.saved_tensors
            local_gradient = _local_single_rows(full_gradient, spec)
            with (
                torch.enable_grad(),
                torch.autocast(
                    "cuda",
                    enabled=ctx.autocast_enabled,
                    dtype=ctx.autocast_dtype,
                ),
            ):
                single_replay = single.detach().requires_grad_(True)
                pair_replay = pair_local.detach().requires_grad_(True)
                local_output = local_forward(single_replay, pair_replay)
                gradients = torch.autograd.grad(
                    local_output,
                    (single_replay, pair_replay, *parameters),
                    grad_outputs=local_gradient,
                )

            # Each rank owns disjoint query rows.  Sum the replicated single
            # and compact parameter partials in FP32; keep dPair row-local.
            single_gradient = gradients[0].float()
            dist.all_reduce(single_gradient, op=dist.ReduceOp.SUM, group=group)
            single_gradient = single_gradient.to(dtype=single.dtype)
            parameter_gradients = gradients[2:]
            offsets: list[int] = []
            offset = 0
            for gradient in parameter_gradients:
                offsets.append(offset)
                offset += gradient.numel()
            flat = torch.empty(offset, device=single.device, dtype=torch.float32)
            for start, gradient in zip(offsets, parameter_gradients, strict=True):
                flat.narrow(0, start, gradient.numel()).copy_(gradient.reshape(-1))
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
            reduced = tuple(
                flat.narrow(0, start, parameter.numel())
                .view_as(parameter)
                .to(dtype=parameter.dtype)
                for start, parameter in zip(offsets, parameters, strict=True)
            )
            return single_gradient, gradients[1], *reduced

    return DistributedAttentionPairBias.apply(
        s,
        z_local,
        *tuple(module.parameters()),
    )


def _large_tensor_safe_attention_pair_bias(
    module: Any,
    single: Any,
    pair: Any,
    extra_attn_bias: Any | None,
    *,
    reuse_pair_input: bool = False,
) -> Any:
    """Preserve upstream attention while chunking only an unsafe pair LN."""

    chunk_threshold = int(
        os.environ.get(
            "FOLDCP_LAYERNORM_CHUNK_THRESHOLD_ELEMENTS",
            str((1 << 31) - 1),
        )
    )
    if pair.numel() <= chunk_threshold:
        return module(
            a=single,
            s=None,
            z=pair,
            extra_attn_bias=extra_attn_bias,
        )

    from opendde.model.utils import permute_final_dims

    from opendde_kernel._vendor.opendde_foldcp.pairformer import (
        _large_tensor_safe_layer_norm,
    )

    if module.has_s or module.cross_attention_mode:
        return module(
            a=single,
            s=None,
            z=pair,
            extra_attn_bias=extra_attn_bias,
        )

    normalized = module.layernorm_a(single)
    pair_normalized = _large_tensor_safe_layer_norm(
        module.layernorm_z,
        pair,
        reuse_input=reuse_pair_input,
    )
    bias = module.linear_nobias_z(pair_normalized)
    bias = permute_final_dims(bias, [2, 0, 1])
    if extra_attn_bias is not None:
        while len(extra_attn_bias.shape) < len(bias.shape) - 1:
            extra_attn_bias = extra_attn_bias.unsqueeze(dim=0)
        if len(extra_attn_bias.shape) == len(bias.shape) - 1:
            extra_attn_bias = extra_attn_bias.unsqueeze(dim=-3)
        bias = bias + extra_attn_bias.to(dtype=bias.dtype, device=bias.device)
    bias = module._align_bias_to_query(bias, normalized, n_pair_dims=2)
    return module.attention(
        q_x=normalized,
        kv_x=normalized,
        attn_bias=bias,
    )


class OpenDDENoCPLocalAdapter:
    """Construct the local adapter after validating the noCP Pairformer ABI.

    Stage3-noCP intentionally reports OpenDDE 1.1.0 even though its Pairformer
    contract is newer than the public v1.1.1 integration.  A version-string
    bypass would be unsafe.  This factory verifies the exact callable surface
    OpenDDE-Kernel replaces and only then delegates to the mature local adapter.
    """

    @classmethod
    def create(
        cls,
        policy: ExecutionPolicy,
        trimul_policy: ExecutionPolicy | None = None,
    ):
        pairformer = import_module("opendde.model.modules.pairformer")
        block = getattr(pairformer, "PairformerBlock", None)
        stack = getattr(pairformer, "PairformerStack", None)
        if block is None or stack is None:
            raise RuntimeError("OpenDDE noCP Pairformer classes are unavailable")
        parameters = tuple(inspect.signature(block.forward).parameters)
        contract = _STAGE3_NOCP_CONTRACTS.get(parameters)
        if contract is None:
            raise RuntimeError(
                "unsupported OpenDDE noCP PairformerBlock.forward signature; "
                f"supported {tuple(_STAGE3_NOCP_CONTRACTS)}, found {parameters}"
            )
        block_digest, stack_digest = contract
        _require_supported_fingerprint(
            block.forward,
            expected_digest=block_digest,
            label="OpenDDE Stage3-noCP PairformerBlock.forward",
        )
        _require_supported_fingerprint(
            stack.forward,
            expected_digest=stack_digest,
            label="OpenDDE Stage3-noCP PairformerStack.forward",
        )

        from opendde_kernel.integrations.opendde_v1_1_1 import OpenDDEV111Adapter

        adapter = OpenDDEV111Adapter(
            policy=policy,
            trimul_policy=trimul_policy,
        )
        # Version is not the compatibility contract for this private noCP
        # branch; the exact Pairformer ABI and semantic fingerprints above
        # are. Bind the exemption to this adapter instance so public v1.1.1
        # adapters remain strict.
        adapter._check_version = lambda: None
        return adapter


def _replicated_pair_shard(value: Any, *, shard: PairShardSpec, group: Any):
    """Select one padded pair-axis shard with a replicated-gradient inverse.

    Every Stage2 CP rank executes the same full model and therefore receives
    the same downstream gradient.  The inverse must assemble one contribution
    from each CP owner, not sum the duplicate full-model losses.
    """

    import torch
    import torch.distributed as dist

    class ReplicatedPairShard(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, full_value: Any):
            ctx.group = group
            ctx.shard = shard
            return full_value.narrow(-2, shard.start, shard.local_size).contiguous()

        @staticmethod
        def backward(ctx: Any, local_gradient: Any):
            shape = list(local_gradient.shape)
            shape[-2] = shard.padded_local_size
            padded = local_gradient.new_zeros(shape)
            if shard.local_size:
                padded[..., : shard.local_size, :] = local_gradient
            pieces = [torch.empty_like(padded) for _ in range(shard.world_size)]
            dist.all_gather(pieces, padded, group=ctx.group)
            compact = [
                piece.narrow(-2, 0, shard.for_peer(peer).local_size)
                for peer, piece in enumerate(pieces)
            ]
            full = torch.cat(compact, dim=-2)
            return full.contiguous()

    return ReplicatedPairShard.apply(value)


def _replicated_pair_gather(value: Any, *, shard: PairShardSpec, group: Any):
    """Gather a local update while discarding duplicate loss copies backward."""

    import torch
    import torch.distributed as dist

    class ReplicatedPairGather(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, local_value: Any):
            ctx.shard = shard
            shape = list(local_value.shape)
            shape[-2] = shard.padded_local_size
            padded = local_value.new_zeros(shape)
            if shard.local_size:
                padded[..., : shard.local_size, :] = local_value
            pieces = [torch.empty_like(padded) for _ in range(shard.world_size)]
            dist.all_gather(pieces, padded, group=group)
            compact = [
                piece.narrow(-2, 0, shard.for_peer(peer).local_size)
                for peer, piece in enumerate(pieces)
            ]
            return torch.cat(compact, dim=-2).contiguous()

        @staticmethod
        def backward(ctx: Any, full_gradient: Any):
            return full_gradient.narrow(-2, shard.start, shard.local_size).contiguous()

    return ReplicatedPairGather.apply(value)


class OpenDDEStage2PairformerAdapter:
    metadata = AdapterMetadata(
        adapter_id="opendde-nocp-pairformer",
        model_family="OpenDDE",
    )

    def __init__(
        self,
        policy: ExecutionPolicy | None = None,
        *,
        trimul_policy: ExecutionPolicy | None = None,
    ) -> None:
        self.policy = ExecutionPolicy() if policy is None else policy
        self.trimul_policy = trimul_policy
        self._patched: list[tuple[Any, Any]] = []
        self._attribute_patches: list[tuple[Any, str, Any]] = []
        self._local_adapter: Any | None = None
        self._input_mean_binding: Any | None = None
        self._diffusion_member_binding: Any | None = None
        self.calls = 0
        self.stack_calls = 0
        self.fast_attention_calls = 0
        self.fallback_attention_calls = 0
        self._local_pair_transition: Any | None = None
        self._local_trimul_wgrad: Any | None = None
        self.trimul_dispatch_counts = {"torch": 0, "cuequivariance": 0}
        self.auxiliary_attention_dispatch_counts = {"torch": 0, "cuequivariance": 0, "opendde_kernel": 0}
        self.local_single_attention_calls = 0
        self.inference_cp_bypass_calls = 0
        self.inference_cp_bypass_attention_calls = 0
        self._inference_cp_bypass_active = False

    def _record_attention_dispatch(self, selected: str) -> None:
        if selected == "opendde_kernel":
            self.fast_attention_calls += 1
        elif selected == "fallback":
            self.fallback_attention_calls += 1
        else:  # Fail loudly if a new dispatch state is added without telemetry.
            raise ValueError(f"unknown Triangle Attention dispatch: {selected}")

    @staticmethod
    def _validate_persistent_stack_contract(stack: Any) -> None:
        """Fail before patching if an upstream stack/block schedule changed."""

        if "forward" in getattr(stack, "__dict__", {}):
            raise RuntimeError(
                "PairformerStack has an instance-local forward override; "
                "persistent CP replacement was not installed"
            )
        blocks = tuple(getattr(stack, "blocks", ()))
        if not blocks:
            raise RuntimeError("PairformerStack contains no blocks")
        block_digest, stack_digest = _contract_for_block_forward(
            type(blocks[0]).forward
        )
        _require_supported_fingerprint(
            type(stack).forward,
            expected_digest=stack_digest,
            label="OpenDDE Stage3-noCP PairformerStack.forward",
        )
        for index, block in enumerate(blocks):
            if "forward" in getattr(block, "__dict__", {}):
                raise RuntimeError(
                    f"Pairformer block {index} has an instance-local forward "
                    "override; persistent CP replacement was not installed"
                )
            observed_contract = _contract_for_block_forward(type(block).forward)
            if observed_contract != (block_digest, stack_digest):
                raise SemanticContractError(
                    "one PairformerStack mixes unsupported OpenDDE contracts"
                )
            _require_supported_fingerprint(
                type(block).forward,
                expected_digest=block_digest,
                label=f"OpenDDE Stage3-noCP PairformerBlock[{index}].forward",
            )

    def _block_forward(
        self,
        block: Any,
        s: Any,
        z_local: Any,
        *,
        pair_mask_local: Any,
        pair_mask_full: Any,
        pair_spec: Any,
        cp_group: Any,
        triangle_multiplicative: str,
        triangle_attention: str,
        chunk_size: int | None,
        extra_attn_bias: Any,
    ) -> tuple[Any, Any]:
        import torch

        debug_finite = os.environ.get("LIFERNEL_DEBUG_FINITE") == "1"

        def check_finite(stage: str, tensor: Any) -> None:
            if not debug_finite or max(tensor.shape[-3:-1]) <= 2048:
                return
            flat = tensor.detach().reshape(-1)
            invalid = 0
            max_abs = 0.0
            for start in range(0, flat.numel(), 8 * 1024 * 1024):
                chunk = flat[start : start + 8 * 1024 * 1024]
                finite = torch.isfinite(chunk)
                invalid += int((~finite).sum().item())
                if bool(finite.any()):
                    chunk_max = float(
                        torch.where(finite, chunk.abs(), 0).max().item()
                    )
                    max_abs = max(max_abs, chunk_max)
            if invalid == 0 and max_abs <= 1.0e6:
                return
            failure = "non-finite" if invalid else "extreme finite"
            raise RuntimeError(
                f"OpenDDE-Kernel {failure} noCP Pairformer state: "
                f"stage={stage}, count={invalid}, "
                f"max_abs_finite={max_abs}, shape={tuple(tensor.shape)}"
            )

        from opendde_kernel._vendor.opendde_foldcp.pairformer import (
            distributed_pair_transition,
            distributed_triangle_attention_end_residual,
            distributed_triangle_attention_residual,
            distributed_triangle_multiplication_residual,
        )
        from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import (
            gather_replicated_pair_rows,
        )
        from opendde_kernel.integrations.opendde_bioir_pairformer import (
            _bioir_training_triangle_attention_residual,
            _make_local_pair_transition_backward,
            opendde_fast_canonical_parameter_gradients_enabled,
            opendde_fast_local_pair_transition_enabled,
        )

        attention_impl = (
            os.environ.get("LIFERNEL_NOCP_PAIRFORMER_ATTENTION_IMPL", "opendde_kernel")
            .strip()
            .lower()
        )
        if attention_impl == "lifernel":
            attention_impl = "opendde_kernel"
        if attention_impl not in {"opendde_kernel", "cueq", "torch"}:
            raise ValueError(
                "LIFERNEL_NOCP_PAIRFORMER_ATTENTION_IMPL must be "
                "'opendde_kernel', 'cueq', or 'torch'"
            )

        trimul_impl = (
            os.environ.get("LIFERNEL_NOCP_PAIRFORMER_TRIMUL_IMPL", "auto")
            .strip()
            .lower()
        )
        if trimul_impl not in {"auto", "cueq", "torch"}:
            raise ValueError(
                "LIFERNEL_NOCP_PAIRFORMER_TRIMUL_IMPL must be "
                "'auto', 'cueq', or 'torch'"
            )
        effective_triangle_multiplicative = triangle_multiplicative
        if trimul_impl != "auto":
            effective_triangle_multiplicative = (
                "cuequivariance" if trimul_impl == "cueq" else "torch"
            )
        elif (
            attention_impl == "opendde_kernel"
            and self.policy.numerical_mode.value == "fast"
            # The local-row/Ring TriMul route is a CP optimization.  Without
            # this guard, P1/crop384 also matched ``local_size >= 256`` and
            # silently replaced its requested cuEq fallback with the slower
            # Torch path, erasing the Attention gain at E2E level.
            and torch.distributed.get_world_size(cp_group) > 1
            # Current Stage3-noCP real-data measurements supersede the older
            # synthetic P2 break-even: at crop544 (272 local rows), the local
            # Ring/Torch TriMul makes the complete training step 2.7% slower
            # than the same-cell cuEq TriMul route.  P4/crop600 and crop768
            # still amortise this communication and retain the capacity path.
            # Keep P2 on the requested cuEq fallback until a OpenDDE-Kernel-owned
            # TriMul wins the complete-step gate, rather than encoding the
            # disproved local-row threshold in the public ``auto`` policy.
            and (
                _use_local_ring_trimul_auto(
                    world_size=torch.distributed.get_world_size(cp_group),
                    local_size=pair_spec.local_size,
                )
                or _requires_local_ring_trimul_capacity(
                    block=block,
                    world_size=torch.distributed.get_world_size(cp_group),
                    original_size=pair_spec.original_size,
                )
            )
        ):
            effective_triangle_multiplicative = "torch"
        self.trimul_dispatch_counts[effective_triangle_multiplicative] += 1

        check_finite("input", z_local)

        with torch.autograd.profiler.record_function(
            "opendde_kernel.nocp_pairformer.tri_mul_out"
        ):
            z_local = distributed_triangle_multiplication_residual(
                block.tri_mul_out,
                z_local,
                pair_mask_local,
                pair_spec,
                group=cp_group,
                triangle_multiplicative=effective_triangle_multiplicative,
                dropout=block.p_drop,
                training=block.training,
                full_mask=pair_mask_full,
            )
        check_finite("tri_mul_out", z_local)
        with torch.autograd.profiler.record_function(
            "opendde_kernel.nocp_pairformer.tri_mul_in"
        ):
            z_local = distributed_triangle_multiplication_residual(
                block.tri_mul_in,
                z_local,
                pair_mask_local,
                pair_spec,
                group=cp_group,
                triangle_multiplicative=effective_triangle_multiplicative,
                dropout=block.p_drop,
                training=block.training,
                full_mask=pair_mask_full,
            )
        check_finite("tri_mul_in", z_local)
        # Reuse the validated v0.4 local-row/Ring Attention path instead of
        # replaying the vendored exact implementation for every block.  The
        # original distributed functions remain the capability fallback, so
        # an unsupported dtype/layout never changes model semantics silently.
        if attention_impl in {"cueq", "torch"}:
            attention_kernel = "cuequivariance" if attention_impl == "cueq" else "torch"
            self._record_attention_dispatch("fallback")
            with torch.autograd.profiler.record_function(
                "opendde_kernel.nocp_pairformer.tri_att_start"
            ):
                z_local = distributed_triangle_attention_residual(
                    block.tri_att_start,
                    z_local,
                    pair_mask_local,
                    pair_spec,
                    group=cp_group,
                    triangle_attention=attention_kernel,
                    chunk_size=chunk_size,
                    dropout=block.p_drop,
                    training=block.training,
                    full_mask=pair_mask_full,
                )
            self._record_attention_dispatch("fallback")
            with torch.autograd.profiler.record_function(
                "opendde_kernel.nocp_pairformer.tri_att_end"
            ):
                z_local = distributed_triangle_attention_end_residual(
                    block.tri_att_end,
                    z_local,
                    pair_mask_local,
                    pair_spec,
                    group=cp_group,
                    triangle_attention=attention_kernel,
                    chunk_size=chunk_size,
                    dropout=block.p_drop,
                    training=block.training,
                    full_mask=pair_mask_full,
                )
        else:
            with torch.autograd.profiler.record_function(
                "opendde_kernel.nocp_pairformer.tri_att_start"
            ):
                z_local = _bioir_training_triangle_attention_residual(
                    block.tri_att_start,
                    z_local,
                    pair_mask_local,
                    pair_spec,
                    group=cp_group,
                    triangle_attention=triangle_attention,
                    chunk_size=chunk_size,
                    dropout=block.p_drop,
                    training=block.training,
                    full_mask=pair_mask_full,
                    ending=False,
                    policy=self.policy,
                    fallback=distributed_triangle_attention_residual,
                    dispatch_observer=self._record_attention_dispatch,
                )
            check_finite("tri_att_start", z_local)
            with torch.autograd.profiler.record_function(
                "opendde_kernel.nocp_pairformer.tri_att_end"
            ):
                z_local = _bioir_training_triangle_attention_residual(
                    block.tri_att_end,
                    z_local,
                    pair_mask_local,
                    pair_spec,
                    group=cp_group,
                    triangle_attention=triangle_attention,
                    chunk_size=chunk_size,
                    dropout=block.p_drop,
                    training=block.training,
                    full_mask=pair_mask_full,
                    ending=True,
                    policy=self.policy,
                    fallback=distributed_triangle_attention_end_residual,
                    dispatch_observer=self._record_attention_dispatch,
                )
            check_finite("tri_att_end", z_local)
        with torch.autograd.profiler.record_function(
            "opendde_kernel.nocp_pairformer.pair_transition"
        ):
            transition_fn = distributed_pair_transition
            if (
                torch.distributed.get_world_size(cp_group) > 1
                and self.policy.numerical_mode.value == "fast"
                and opendde_fast_local_pair_transition_enabled()
            ):
                if self._local_pair_transition is None:
                    self._local_pair_transition = _make_local_pair_transition_backward(
                        distributed_pair_transition,
                        mode=(
                            6
                            if opendde_fast_canonical_parameter_gradients_enabled()
                            else 1
                        ),
                    )
                transition_fn = self._local_pair_transition
            transition = transition_fn(
                block.pair_transition,
                z_local,
                pair_spec,
                group=cp_group,
            )
        from ._capacity.v040_update_residual_reuse import reuse_transition
        reused_transition = reuse_transition(z_local,transition,block.training)
        z_local = z_local + transition if reused_transition is None else reused_transition
        check_finite("pair_transition", z_local)
        del transition

        if block.c_s > 0:
            if s is None:
                raise ValueError("Pairformer single update requires s")
            check_finite("single_input", s)
            local_single = os.environ.get(
                "LIFERNEL_NOCP_LOCAL_SINGLE_ATTENTION", "auto"
            )
            if local_single not in {"auto", "0", "1"}:
                raise ValueError(
                    "LIFERNEL_NOCP_LOCAL_SINGLE_ATTENTION must be auto, 0 or 1"
                )
            use_local_single = (
                local_single != "0"
                and attention_impl == "opendde_kernel"
                and self.policy.numerical_mode.value == "fast"
                and torch.distributed.get_world_size(cp_group) > 1
                and (extra_attn_bias is None or (
                    os.environ.get('LIFERNEL_CP_STRUCTURAL_SINGLE_ROWS', '0') == '1'
                    and not block.training and not torch.is_grad_enabled()
                    and (tuple(extra_attn_bias.shape[-2:]) == (pair_spec.original_size, pair_spec.original_size)
                         or getattr(extra_attn_bias,'_lifernel_owned_pair_rows_v1',None) is not None)
                ))
                and (local_single == "1" or int(pair_spec.local_size) >= 192
                     or getattr(extra_attn_bias,'_lifernel_owned_pair_rows_v1',None) is not None)
            )
            if use_local_single:
                with torch.autograd.profiler.record_function(
                    "opendde_kernel.nocp_pairformer.single_attention_local"
                ):
                    single_update = _distributed_attention_pair_bias(
                        block.attention_pair_bias,
                        s,
                        z_local,
                        pair_spec,
                        cp_group,
                        extra_attn_bias=extra_attn_bias,
                    )
                self.local_single_attention_calls += 1
            else:
                with torch.autograd.profiler.record_function(
                    "opendde_kernel.nocp_pairformer.single_pair_gather"
                ):
                    z_full = gather_replicated_pair_rows(
                        z_local,
                        pair_spec,
                        row_dim=-3,
                        group=cp_group,
                    )
                with torch.autograd.profiler.record_function(
                    "opendde_kernel.nocp_pairformer.single_attention"
                ):
                    single_update = _large_tensor_safe_attention_pair_bias(
                        block.attention_pair_bias,
                        s,
                        z_full,
                        extra_attn_bias,
                        # ``z_full`` is a private gather result and is deleted
                        # immediately below.  In inference, let chunked
                        # LayerNorm reuse its 14.59-GiB storage rather than
                        # allocating an identical normalized pair tensor.
                        reuse_pair_input=True,
                    )
                del z_full
            check_finite("single_attention_update", single_update)
            s = s + single_update
            check_finite("single_attention_residual", s)
            del single_update
            with torch.autograd.profiler.record_function(
                "opendde_kernel.nocp_pairformer.single_transition"
            ):
                s = s + block.single_transition(s)
            check_finite("single_transition", s)
        self.calls += 2
        return s, z_local

    def _patch_model_inference_route(self, model: Any, topology: Any) -> None:
        """Choose one CP/local route before any expandable child module runs."""

        original = model.forward
        adapter = self

        def forward(module_self: Any, *args: Any, **kwargs: Any):
            feature_dict = args[0] if args else kwargs.get("input_feature_dict")
            token_index = (
                feature_dict.get("token_index")
                if isinstance(feature_dict, dict)
                else None
            )
            previous = adapter._inference_cp_bypass_active
            if token_index is None or not hasattr(token_index, "shape"):
                adapter._inference_cp_bypass_active = False
            else:
                adapter._inference_cp_bypass_active = (
                    _should_bypass_inference_cp(
                        n_token=int(token_index.shape[-1]),
                        cp_size=int(topology.cp_size),
                        training=bool(module_self.training),
                    )
                )
            try:
                return original(*args, **kwargs)
            finally:
                adapter._inference_cp_bypass_active = previous

        model.forward = MethodType(forward, model)
        self._patched.append((model, original))

        self._install_input_mean_binding(model)

        if os.environ.get("LIFERNEL_CP_REPLICATED_INPUT_OWNER", "0") == "1":
            import torch

            embedder = model.input_embedder
            original_embed = embedder.forward

            def embed_forward(module_self: Any, *args: Any, **kwargs: Any):
                # Keep the existing per-rank computation and RNG consumption.
                # One CP owner defines the replicated state before recycling.
                value = original_embed(*args, **kwargs)
                if module_self.training or torch.is_grad_enabled():
                    return value
                group, _rank, size = _active_cp_coordinates(topology)
                if size <= 1:
                    return value
                if (not isinstance(value, torch.Tensor) or not value.is_cuda
                        or value.ndim != 2 or value.requires_grad
                        or not value.is_contiguous()):
                    raise RuntimeError("unsupported replicated CP input embedding")
                source = 0 if group is None else torch.distributed.get_global_rank(group, 0)
                torch.distributed.broadcast(value, src=source, group=group)
                print(
                    "LIFERNEL_CP_REPLICATED_INPUT_OWNER "
                    f"source={source} shape={tuple(value.shape)} dtype={value.dtype}",
                    flush=True,
                )
                return value

            embedder.forward = MethodType(embed_forward, embedder)
            self._patched.append((embedder, original_embed))

    def _patch_stack(self, stack: Any, topology: Any, *, input_consumed: bool = False) -> None:
        from opendde.model.utils import checkpoint_blocks

        from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import (
            gather_replicated_pair_rows,
            shard_pair_rows,
        )

        original = stack.forward
        original_accepts_inplace_safe = (
            "inplace_safe" in inspect.signature(original).parameters
        )
        adapter = self

        def forward(
            module_self: Any,
            s: Any,
            z: Any,
            pair_mask: Any,
            triangle_multiplicative: str = "torch",
            triangle_attention: str = "torch",
            inplace_safe: bool = False,
            chunk_size: int | None = None,
            extra_attn_bias: Any = None,
        ):
            # OpenDDE marks inference as ``inplace_safe=True`` so its original
            # single-rank stack may reuse buffers.  OpenDDE-Kernel's persistent CP
            # stack is independently out-of-place and returns a reconstructed
            # full tensor at the same public boundary; inheriting that flag
            # here used to bypass the entire main Pairformer during inference.
            # Unknown/non-square layouts still fail safely to the host model.
            from opendde_kernel.integrations import cp_owned_pair_cache as owned_pair
            incoming=owned_pair.ownership(z)
            if z.ndim != 3 or (incoming is None and z.shape[-3] != z.shape[-2]):
                original_kwargs = {
                    "triangle_multiplicative": triangle_multiplicative,
                    "triangle_attention": triangle_attention,
                    "chunk_size": chunk_size,
                    "extra_attn_bias": extra_attn_bias,
                }
                if original_accepts_inplace_safe:
                    original_kwargs["inplace_safe"] = inplace_safe
                return original(s, z, pair_mask, **original_kwargs)
            cp_group, _cp_rank, _cp_size = _active_cp_coordinates(topology)
            inference_only = not module_self.training
            if inference_only and adapter._inference_cp_bypass_active:
                original_kwargs = {
                    "triangle_multiplicative": "cuequivariance",
                    "triangle_attention": "cuequivariance",
                    "chunk_size": chunk_size,
                    "extra_attn_bias": extra_attn_bias,
                }
                if original_accepts_inplace_safe:
                    original_kwargs["inplace_safe"] = inplace_safe
                adapter.inference_cp_bypass_calls += 1
                return original(s, z, pair_mask, **original_kwargs)
            # ``optimal`` is the production throughput policy, not an
            # implementation-identity promise.  On P1 the distributed wrapper
            # has no memory/communication benefit and measured ~2.6 s of E2E
            # overhead at crop384 even when its child Attention already used
            # cuEq.  Bypass the entire wrapper at this public boundary and let
            # OpenDDE execute the qualified cuEq Pairformer directly.  P2/P4
            # retain OpenDDE-Kernel's real CP sharding; ``fast`` remains available
            # for benchmarking the self-owned kernels themselves.
            if (
                int(_cp_size) == 1
                and os.environ.get("LIFERNEL_MODE", "").strip().lower()
                == "optimal"
                and os.environ.get("LIFERNEL_FALLBACK_BACKEND", "cueq")
                .strip()
                .lower()
                == "cueq"
            ):
                original_kwargs = {
                    "triangle_multiplicative": "cuequivariance",
                    "triangle_attention": "cuequivariance",
                    "chunk_size": chunk_size,
                    "extra_attn_bias": extra_attn_bias,
                }
                if original_accepts_inplace_safe:
                    original_kwargs["inplace_safe"] = inplace_safe
                return original(s, z, pair_mask, **original_kwargs)
            # Inference/eval cannot skip the sample as the training loop does.
            # For an ultra-short complex, ceil row sharding can give the final
            # CP rank no real query row (N=5/P4 -> 2/2/1/0), after which ranks
            # enter different collective sequences.  Every rank sees the same
            # public N/P, so collectively run the unchanged host block.  The
            # scalar mask read is restricted to this tiny boundary geometry.
            padded_n = int(z.shape[-3]) if incoming is None else incoming.n
            valid_n = padded_n
            if padded_n <= 2 * int(_cp_size):
                valid_n = _valid_pair_token_count(pair_mask, padded_n)
            if _padded_cp_has_empty_rank(valid_n, int(_cp_size)):
                original_kwargs = {
                    "triangle_multiplicative": "torch",
                    "triangle_attention": "torch",
                    "chunk_size": chunk_size,
                    "extra_attn_bias": extra_attn_bias,
                }
                if original_accepts_inplace_safe:
                    original_kwargs["inplace_safe"] = inplace_safe
                return original(s, z, pair_mask, **original_kwargs)
            if incoming is None:
                z_local, pair_spec = shard_pair_rows(z,row_dim=-3,group=cp_group)
            else:
                from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import make_pair_row_shard_spec
                import torch.nn.functional as F
                pair_spec=make_pair_row_shard_spec(incoming.n,group=cp_group)
                if (incoming.rank,incoming.size,incoming.start,incoming.length)!=(
                        _cp_rank,_cp_size,pair_spec.row_start,pair_spec.valid_rows):
                    raise ValueError('structural producer/refiner ownership differs')
                z_local=F.pad(z,(0,0,0,0,0,pair_spec.local_size-pair_spec.valid_rows))
            pair_mask_full = (
                pair_mask if pair_mask is not None else (
                    z.new_ones(z.shape[:-1]) if incoming is None else
                    z.new_ones((1,1)).expand(pair_spec.original_size,pair_spec.original_size))
            )
            pair_mask_local, _ = shard_pair_rows(
                pair_mask_full,
                row_dim=-2,
                group=cp_group,
            )
            from opendde_kernel._vendor.opendde_foldcp.pairformer import (
                prime_trivial_mask_cache,
            )

            prime_trivial_mask_cache(pair_mask_full, pair_mask_local)

            from opendde_kernel.integrations._capacity.v040_stack_output_reuse import in_consumed_refiner_call,in_direct_consumed_stack
            released_input=False
            if (incoming is None and input_consumed and inference_only and not __import__('torch').is_grad_enabled()
                    and os.environ.get('LIFERNEL_CP_RELEASE_REFINER_INPUT_AFTER_SHARD','0')=='1'
                    and in_consumed_refiner_call(module_self)
                    and in_direct_consumed_stack(module_self)
                    and z.is_cuda and not __import__('torch').cuda.is_current_stream_capturing()
                    and z.numel()*z.element_size()>=8*1024**3):
                # Frozen consuming callers have dropped their bindings. Keep
                # private local rows, then release the dead replicated input.
                torch=__import__('torch')
                if torch._C._overlaps(z,z_local):z_local=z_local.clone()
                released_bytes=z.numel()*z.element_size()
                z=None;released_input=True
                print('LIFERNEL_CP_RELEASED_REFINER_INPUT='+str(released_bytes),flush=True)

            blocks = []
            for block in module_self.blocks:

                def run_block(s_value: Any, z_value: Any, *, current=block):
                    return adapter._block_forward(
                        current,
                        s_value,
                        z_value,
                        pair_mask_local=pair_mask_local,
                        pair_mask_full=pair_mask_full,
                        pair_spec=pair_spec,
                        cp_group=cp_group,
                        triangle_multiplicative=triangle_multiplicative,
                        triangle_attention=triangle_attention,
                        chunk_size=chunk_size,
                        extra_attn_bias=extra_attn_bias,
                    )

                blocks.append(run_block)

            blocks_per_ckpt = module_self.blocks_per_ckpt
            if not __import__("torch").is_grad_enabled():
                blocks_per_ckpt = None
            s, z_local = checkpoint_blocks(
                blocks,
                args=(s, z_local),
                blocks_per_ckpt=blocks_per_ckpt,
            )
            from opendde_kernel.integrations._capacity.v040_stack_output_reuse import (
                gather_into_consumed_input,
                in_consumed_refiner_call,
            )
            from opendde_kernel.integrations import cp_owned_pair_cache as owned_pair
            from .cp_owned_trunk_rows import selected as owned_trunk_selected
            keep_trunk_rows=incoming is not None and owned_trunk_selected()
            if (owned_pair.selected() and inference_only and (
                    (input_consumed and in_consumed_refiner_call(module_self)) or keep_trunk_rows)):
                # The next reviewed consumer conditions rows and gathers only
                # bounded atom windows. Do not rebuild a full structural pair.
                n=pair_spec.original_size;start=_cp_rank*pair_spec.local_size
                length=max(0,min(pair_spec.local_size,n-start))
                result=z_local[:length].contiguous()
                owned_pair.mark(result,owned_pair.PairRows(n,start,length,_cp_rank,_cp_size,cp_group))
                adapter.stack_calls += 1
                return s,result
            reused = None if released_input else gather_into_consumed_input(
                z, z_local, pair_spec, group=cp_group,
                owned=input_consumed and inference_only and in_consumed_refiner_call(module_self),
            )
            z = reused if reused is not None else gather_replicated_pair_rows(
                z_local, pair_spec, row_dim=-3, group=cp_group,
            )
            adapter.stack_calls += 1
            return s, z

        stack.forward = MethodType(forward, stack)
        self._patched.append((stack, original))

    def can_handle(self, model: Any) -> bool:
        return any(
            type(module).__name__ == "PairformerStack" for module in model.modules()
        )

    def _patch_attention(self, attention: Any, topology: Any) -> None:
        from opendde_kernel.api import triangle_attention_update
        from opendde_kernel.integrations.opendde_bioir_pairformer import _weights

        original = attention.forward
        original_accepts_inplace_safe = (
            "inplace_safe" in inspect.signature(original).parameters
        )
        policy = self.policy
        adapter = self

        def forward(
            module_self: Any,
            x: Any,
            mask: Any = None,
            chunk_size: int | None = None,
            triangle_attention: str = "torch",
            inplace_safe: bool = False,
        ):
            if (
                policy.backend is Backend.TORCH
                and not module_self.training
                and triangle_attention == "torch"
            ):
                # Auxiliary input is already replicated. Inference has no
                # Torch Ring operator, and a source reference must not enter
                # the native Ring core merely to preserve the wrapper.
                adapter.auxiliary_attention_dispatch_counts["torch"] += 1
                original_kwargs = dict(
                    mask=mask, chunk_size=chunk_size, triangle_attention="torch"
                )
                if original_accepts_inplace_safe:
                    original_kwargs["inplace_safe"] = inplace_safe
                return original(x, **original_kwargs)
            if policy.backend is Backend.TORCH and triangle_attention == "cuequivariance":
                # The compatibility policy describes the CP wrapper, not a
                # request to replace the caller's cuEq kernel with Torch.
                # cuEq owns this replicated auxiliary module; main-stack CP
                # ownership is unchanged. The former unconditional dispatch
                # silently made cuEq controls use Torch for MSA/aux Attention.
                adapter.auxiliary_attention_dispatch_counts["cuequivariance"] += 1
                original_kwargs = dict(mask=mask, chunk_size=chunk_size,
                    triangle_attention="cuequivariance")
                if original_accepts_inplace_safe:
                    original_kwargs["inplace_safe"] = inplace_safe
                return original(x, **original_kwargs)
            if (
                not module_self.training
                and adapter._inference_cp_bypass_active
            ):
                original_kwargs = {
                    "mask": mask,
                    "chunk_size": chunk_size,
                    "triangle_attention": "cuequivariance",
                }
                if original_accepts_inplace_safe:
                    original_kwargs["inplace_safe"] = inplace_safe
                adapter.inference_cp_bypass_attention_calls += 1
                adapter.auxiliary_attention_dispatch_counts["cuequivariance"] += 1
                return original(x, **original_kwargs)
            del triangle_attention, inplace_safe
            # OpenDDE training uses an unbatched [N,N,C] pair tensor.  Keep a
            # fail-closed fallback for other public layouts until they receive
            # an explicit numerical/performance gate.
            if x.ndim != 3 or x.shape[-3] != x.shape[-2]:
                adapter.auxiliary_attention_dispatch_counts["torch"] += 1
                original_kwargs = {
                    "mask": mask,
                    "chunk_size": chunk_size,
                    "triangle_attention": "torch",
                }
                if original_accepts_inplace_safe:
                    original_kwargs["inplace_safe"] = False
                return original(x, **original_kwargs)
            starting = bool(getattr(module_self, "starting", True))
            if not starting:
                x = x.transpose(-2, -3)
                if mask is not None:
                    mask = mask.transpose(-1, -2)
            n_token = int(x.shape[-2])
            cp_group, cp_rank, cp_size = _active_cp_coordinates(topology)
            shard = PairShardSpec.padded_for_rank(
                n_token,
                cp_rank,
                cp_size,
            )
            local_x = _replicated_pair_shard(
                x,
                shard=shard,
                group=cp_group,
            )
            if mask is None:
                local_mask = x.new_ones((x.shape[-3], shard.local_size))
            else:
                local_mask = mask[:, shard.start : shard.stop].contiguous()
            execution = ExecutionContext.ring(cp_group, shard)
            adapter.auxiliary_attention_dispatch_counts[
                "torch" if policy.backend is Backend.TORCH else "opendde_kernel"
            ] += 1
            local_update = triangle_attention_update(
                local_x,
                local_mask,
                _weights(module_self),
                # Ending attention is explicitly transposed above, so the
                # distributed kernel always sees a starting-node layout.
                starting=True,
                chunk_size=None,
                eps=module_self.layer_norm.eps,
                inf=module_self.inf,
                mask_is_left_aligned=True,
                policy=policy,
                execution=execution,
            )
            adapter.calls += 1
            update = _replicated_pair_gather(
                local_update,
                shard=shard,
                group=cp_group,
            )
            if not starting:
                update = update.transpose(-2, -3)
            return update

        attention.forward = MethodType(forward, attention)
        self._patched.append((attention, original))

    def _install_input_mean_binding(self, model: Any) -> None:
        if os.environ.get("LIFERNEL_CP_INPUT_SOURCE_MEAN", "0") != "1":
            return
        if self._input_mean_binding is not None:
            raise RuntimeError("input source mean already owned by this adapter")
        import torch
        from opendde_kernel.integrations.input_source_mean import InputSourceMeanBinding
        self._input_mean_binding = InputSourceMeanBinding(model, torch)

    def prepare(self, model: Any, plan: ResourcePlan) -> Any:
        if not self.can_handle(model):
            raise TypeError("no OpenDDE PairformerStack found")
        from opendde_kernel.ops.flashpairformer_attention import (
            flashpairformer_requested,
            preload_flashpairformer_attention,
        )

        if flashpairformer_requested():
            # Load the SM80 extension / compile the sm90 Gluon member during
            # preparation so the first Pairformer call is not charged for it.
            preload_flashpairformer_attention()
        if plan.mode is not ParallelMode.CP:
            self._local_adapter = OpenDDENoCPLocalAdapter.create(
                self.policy,
                self.trimul_policy,
            )
            result = self._local_adapter.prepare(model, plan)
            self._install_input_mean_binding(model)
            return result

        topology = getattr(model, "_lifernel_nocp_topology", None)
        if topology is None:  # Backward compatibility with the Stage2 RC.
            topology = getattr(model, "_lifernel_stage2_topology", None)
        if topology is None:
            raise RuntimeError("no-FoldCP topology was not installed on the model")
        if (topology.dp_size, topology.cp_size) != (plan.dp_size, plan.cp_size):
            raise RuntimeError("Stage2 trainer and OpenDDE-Kernel resource plans differ")
        discovered_stacks = [
            stack
            for stack in model.modules()
            if type(stack).__name__ == "PairformerStack"
        ]
        # Stage3-noCP may intentionally configure the Template Pairformer with
        # ``n_blocks=0`` while the main Pairformer remains populated.  An empty
        # stack has no computation to replace and is not an incompatible model
        # edit; exclude it from both validation and patching.  The non-empty
        # stacks still retain the strict semantic fingerprint gate below.
        stacks = [
            stack for stack in discovered_stacks if tuple(getattr(stack, "blocks", ()))
        ]
        if not stacks:
            raise TypeError("no non-empty Stage2 PairformerStack modules found")
        # Validate every whole-stack replacement before changing any module or
        # process-global helper. Model edits therefore fail closed without a
        # partially installed adapter.
        for stack in stacks:
            self._validate_persistent_stack_contract(stack)
        # The no-FoldCP adapter owns a vendored distributed Pairformer rather
        # than OpenDDE's removed FoldCP module.  Install the validated compact
        # local-wgrad implementation on that exact module; patching the old
        # OpenDDE namespace would silently leave this path on owner-routed
        # full N^2 activation exchange.
        if self.policy.numerical_mode.value == "fast":
            from opendde_kernel._vendor.opendde_foldcp import (
                pairformer as vendored_pairformer,
            )
            from opendde_kernel.integrations.opendde_bioir_pairformer import (
                _make_local_trimul_parameter_gradients,
                opendde_fast_local_trimul_parameter_gradients_enabled,
            )

            if opendde_fast_local_trimul_parameter_gradients_enabled():
                attribute = "_owner_routed_triangle_parameter_gradients"
                original = getattr(vendored_pairformer, attribute)
                setattr(
                    vendored_pairformer,
                    attribute,
                    _make_local_trimul_parameter_gradients(vendored_pairformer),
                )
                self._local_trimul_wgrad = getattr(vendored_pairformer, attribute)
                self._attribute_patches.append(
                    (vendored_pairformer, attribute, original)
                )
        stack_descendants = {
            id(descendant) for stack in stacks for descendant in stack.modules()
        }
        self._patch_model_inference_route(model, topology)
        from opendde_kernel.integrations._capacity.v040_stack_output_reuse import (
            consumer_owns_refiner_input,
            scoped_refiner_call,
        )
        for stack in stacks:
            consumed=consumer_owns_refiner_input(model, stack)
            self._patch_stack(stack, topology,input_consumed=consumed)
            if consumed:
                if os.environ.get('LIFERNEL_CP_RELEASE_REFINER_INPUT_AFTER_SHARD','0')=='1':
                    from opendde_kernel.integrations._capacity.v040_stack_output_reuse import consuming_methods
                    old_expansion=model.expand_to_structural_tokens
                    old_refiner=model.run_structural_token_refiner
                    model.expand_to_structural_tokens,model.run_structural_token_refiner=consuming_methods(model,stack)
                    self._attribute_patches.append((model,'expand_to_structural_tokens',old_expansion))
                    self._attribute_patches.append((model,'run_structural_token_refiner',old_refiner))
                original_refiner=model.run_structural_token_refiner
                model.run_structural_token_refiner=scoped_refiner_call(original_refiner,stack)
                self._attribute_patches.append((model,'run_structural_token_refiner',original_refiner))
        from opendde_kernel.integrations import cp_owned_pair_cache as owned_pair
        if owned_pair.selected():
            from . import cp_owned_structural_expansion
            cp_owned_structural_expansion.install(self,model,topology,_active_cp_coordinates)
        from opendde_kernel.integrations import cp_msa_pair_stack
        cp_msa_pair_stack.install(self,model,topology,_active_cp_coordinates)
        from . import cp_owned_trunk_rows
        cp_owned_trunk_rows.install(self,model,topology,_active_cp_coordinates)
        # Stage2 also owns Triangle Attention modules outside the main
        # PairformerStack (notably each MSA block's standalone PairformerBlock
        # and Template paths).  Those call sites otherwise retain the full
        # single-rank O(N^3) Torch softmax backward and make P4/crop768 request
        # another 10.12 GiB.  Patch the remaining module-level calls with the
        # same CP kernel; main-stack calls bypass ``forward`` through
        # ``_block_forward``, so installing the wrapper there is harmless.
        for attention in model.modules():
            if type(attention).__name__ not in {
                "TriangleAttention",
                "TriangleAttentionEndingNode",
            }:
                continue
            if id(attention) in stack_descendants:
                continue
            self._patch_attention(attention, topology)
        if not self._patched:
            raise TypeError("no Stage2 PairformerStack modules found")
        model._lifernel_nocp_pairformer_adapter = self
        # Retain the old marker for existing wheel consumers and diagnostics.
        model._lifernel_stage2_pairformer_adapter = self
        return model

    def restore(self) -> None:
        if self._diffusion_member_binding is not None:
            binding = self._diffusion_member_binding
            binding.restore()
            if getattr(binding.model, "_lifernel_cp_diffusion_member_v1", None) is binding:
                delattr(binding.model, "_lifernel_cp_diffusion_member_v1")
            self._diffusion_member_binding = None
        if self._input_mean_binding is not None:
            self._input_mean_binding.restore()
            self._input_mean_binding = None
        if self._local_adapter is not None:
            self._local_adapter.restore()
            self._local_adapter = None
        for module, original in reversed(self._patched):
            module.forward = original
        self._patched.clear()
        for owner, attribute, original in reversed(self._attribute_patches):
            setattr(owner, attribute, original)
        self._attribute_patches.clear()
        self._local_trimul_wgrad = None
        self._inference_cp_bypass_active = False


# Public generic name; retain the Stage2 name as a source-compatible alias.
OpenDDENoCPPairformerAdapter = OpenDDEStage2PairformerAdapter
