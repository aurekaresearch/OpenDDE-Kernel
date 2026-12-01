"""Opt-in complete-K row/channel/row TriMul reusing the single-card family."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path

EXPECTED_SOURCE = "312bfa91a2d23e69adbafa0242e9bed8738fab7f9dd6543350b0b65703d45093"
EXPECTED_LAYOUT = "899553fff2555d454a0fa1c9eebb7d9e660f6f90b16d91fbace3f3cc13490ae6"


def guard(*, outgoing, training, grad, cp, ndim, bf16, channels, hidden, n, cuda, autocast, maximum_n=2048):
    if not outgoing: return "incoming"
    if training or grad: return "training_or_grad"
    if cp <= 1 or n < cp: return "group_size"
    if ndim != 3: return f"input_ndim:{ndim}"
    if not bf16: return "input_dtype"
    if channels != 512 or hidden != channels: return "channels"
    # Predeclared from the losing N197 versus winning N517/N1094 component
    # screens, not a fixture identity or a post-hoc per-case winner switch.
    if not 384 <= n <= maximum_n: return "size_guard"
    if not cuda or not autocast: return "compute_policy"
    return None


class CPOwnedTriMulControl:
    def __init__(self, torch, owner=None, *, compact=False, channel=False,
                 source_actual_modules=()):
        if owner is None:
            from opendde_kernel._vendor.opendde_foldcp import pairformer as owner
            if hashlib.sha256(Path(owner.__file__).read_bytes()).hexdigest() != EXPECTED_SOURCE:
                raise RuntimeError("owned TriMul CP source differs")
        self.torch, self.owner = torch, owner
        self.compact, self.channel = compact or channel, channel
        self.source_actual_modules = frozenset(source_actual_modules)
        self.source_main_calls = 0
        self.numerical_policy = os.environ.get('LIFERNEL_CP_TRIMUL_NUMERICS', 'fast')
        if self.numerical_policy not in ('fast', 'source', 'source_canonical', 'source_actual'):
            raise ValueError('LIFERNEL_CP_TRIMUL_NUMERICS must be fast, source, source_canonical or source_actual')
        self.layout_copy_policy=os.environ.get('LIFERNEL_CP_TRIMUL_LAYOUT_COPY','torch')
        if self.layout_copy_policy not in ('torch','triton'):
            raise ValueError('LIFERNEL_CP_TRIMUL_LAYOUT_COPY must be torch or triton')
        if self.layout_copy_policy=='triton' and self.numerical_policy=='fast':
            raise ValueError('Triton source layout copy requires a source numerical policy')
        self.layout_copy_stats=dict(triton_calls=0,torch_fallback_calls=0,reasons={})
        # Explicit experimental extension, not a promoted default or a
        # fixture-specific selector. Keep the accepted 2048 default intact.
        self.maximum_n = int(os.environ.get('LIFERNEL_CP_TRIMUL_MAX_N', '2048'))
        if self.maximum_n < 384:
            raise ValueError('LIFERNEL_CP_TRIMUL_MAX_N must be at least 384')
        self.active = False
        self.calls = self.scopes = self.restored_scopes = 0
        self.retained, self.shapes, self.support = {}, {}, {}

    def retain(self, reason):
        self.retained[reason] = self.retained.get(reason, 0) + 1

    def invoke(self, original, module, z_local, mask_local, spec, **kwargs):
        torch = self.torch
        group = kwargs["group"]
        cp = torch.distributed.get_world_size(group)
        source_main = id(module) in self.source_actual_modules
        numerical_policy = 'source_actual' if source_main else self.numerical_policy
        from .cp_owned_pair_cache import selected as owned_pair_selected
        # The large capacity member preserves source rounding and actual-N
        # four-channel contraction geometry. It is distinct from the older
        # numerically rejected large fast extension, which is not promoted.
        large_capacity=(self.channel and spec.original_size>self.maximum_n
                        and owned_pair_selected())
        from .cp_owned_confidence_rows import selected as owned_boundary
        generic_confidence=owned_boundary() and z_local.dtype==torch.float32
        source_small = source_main and spec.original_size < 384
        if source_main and (not self.channel or generic_confidence or spec.original_size > self.maximum_n):
            raise RuntimeError("source Main TriMul requires the supported BF16 channel member")
        if source_small or generic_confidence or (large_capacity and (z_local.shape[-1]!=512 or module.c_hidden!=512)):
            if (kwargs['training'] or module.training or torch.is_grad_enabled()
                    or not z_local.is_cuda or z_local.dtype not in (torch.bfloat16,torch.float32)):
                raise RuntimeError('large generic row TriMul requires supported CUDA inference')
            from opendde_kernel.ops.cp_source_trimul_rows import source_triangle_rows
            full_mask=kwargs.get('full_mask')
            mask=(mask_local if mask_local is not None else
                  full_mask[spec.row_start:spec.row_start+spec.local_size] if full_mask is not None else None)
            result=source_triangle_rows(module,z_local,mask,spec,group)
            self.calls+=1
            if source_main:
                self.source_main_calls += 1
            name=f'N{spec.original_size}:C{z_local.shape[-1]}:H{module.c_hidden}:P{cp}:source_generic_rows'
            self.shapes[name]=self.shapes.get(name,0)+1
            return result
        reason = guard(outgoing=module._outgoing or self.compact,
            training=kwargs["training"] or module.training, grad=torch.is_grad_enabled(),
            cp=cp, ndim=z_local.ndim, bf16=z_local.dtype == torch.bfloat16,
            channels=z_local.shape[-1], hidden=module.c_hidden, n=spec.original_size,
            cuda=z_local.is_cuda,
            autocast=torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16,
            maximum_n=max(self.maximum_n,spec.original_size) if large_capacity else self.maximum_n)
        if reason is None and os.environ.get("LIFERNEL_TRIMUL_FUSED_RESIDUAL", "1") != "1":
            reason = "residual_policy"
        if reason is None:
            parent_limit = int(os.environ.get("OPEN_DDE_KERNEL_CP_LAYOUT_TRIMUL_MAX_N", "2048"))
            explicit_extension = (self.channel and parent_limit == 2048
                and 2048 < spec.original_size and (spec.original_size <= self.maximum_n or large_capacity))
            if (os.environ.get("LIFERNEL_PAIRFORMER_TRIMUL_ROUTE") != "layout_resident"
                    or (spec.original_size > parent_limit and not explicit_extension)):
                reason = "parent_route"
        if reason is None and (module.layer_norm_in.eps != 1e-5 or module.layer_norm_out.eps != 1e-5):
            reason = "normalization_eps"
        full_mask = kwargs.get("full_mask")
        if reason is None and ((mask_local is not None and mask_local.ndim != 2)
                or (mask_local is None and full_mask is not None and full_mask.ndim != 2)):
            reason = "mask_shape"
        if reason is not None:
            self.retain(reason)
            if source_main:
                raise RuntimeError("source Main TriMul cannot select the channel member: " + reason)
            if large_capacity:
                raise RuntimeError('row-owned large TriMul cannot gather a full input: '+reason)
            return original(module, z_local, mask_local, spec, **kwargs)
        from opendde_kernel.ops import layout_resident_trimul as layout
        if hashlib.sha256(Path(layout.__file__).read_bytes()).hexdigest() != EXPECTED_LAYOUT:
            raise RuntimeError("owned TriMul local source differs")
        kernels, trimul = layout._load_modules()
        if layout.STATS.provider != "bundled": raise RuntimeError("unqualified FPF override")
        member = layout.FAMILY.resolve(z_local.device)
        cfg = dict(trimul._select_cfg(torch.bfloat16, spec.original_size, z_local.shape[-1]),
                   pad=16, contract="cublas")
        cfg.pop("ln_mode", None)
        key = (id(group), spec.original_size, z_local.shape[-1])
        if key not in self.support:
            local = member.name == "fpf-fast" and cfg["A"].get("v") == 14 and cfg["C"].get("v") == 9
            value = torch.tensor(int(local), device=z_local.device, dtype=torch.int32)
            torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MIN, group=group)
            self.support[key] = bool(value.item())
        if not self.support[key]:
            self.retain("member_consensus")
            if source_main:
                raise RuntimeError("source Main TriMul lacks an agreed portable member")
            if large_capacity:
                raise RuntimeError('row-owned large TriMul lacks an agreed portable member')
            return original(module, z_local, mask_local, spec, **kwargs)
        from opendde_kernel.integrations import opendde_bioir_pairformer as bridge
        if not self.channel:
            raise RuntimeError('public work-sharing supports only the qualified channel member')
        from opendde_kernel.ops.cp_channel_trimul import owned_channel_cp as owned_cp
        execution = bridge._execution_from_opendde_training(group, spec)
        count = execution.shard_spec.local_size
        rows = z_local[:count]
        mask = (mask_local[:count].contiguous() if mask_local is not None else
                full_mask[execution.shard_spec.start:execution.shard_spec.stop].contiguous()
                if full_mask is not None else rows.new_ones(rows.shape[:-1]))
        packed = layout._packed_weights(module, kernels, torch.bfloat16)
        update = owned_cp(rows, mask, packed, cfg, execution, module._outgoing,
            source_math=large_capacity or numerical_policy in ('source', 'source_canonical', 'source_actual'),
            norm_in=module.layer_norm_in, norm_out=module.layer_norm_out,
            canonical_contraction=large_capacity or numerical_policy == 'source_canonical',
            actual_n_view_contraction=not large_capacity and numerical_policy == 'source_actual',
            source_layout_copy=self.layout_copy_policy=='triton',
            layout_copy_stats=self.layout_copy_stats)
        result = torch.zeros_like(z_local)
        result[:count].copy_(update)
        self.calls += 1
        if source_main:
            self.source_main_calls += 1
        direction = 'outgoing' if module._outgoing else 'incoming'
        name = f"N{spec.original_size}:C{z_local.shape[-1]}:P{cp}:{direction}"
        if large_capacity:name+=':capacity_source_canonical'
        self.shapes[name] = self.shapes.get(name, 0) + 1
        return result

    @contextmanager
    def context(self):
        if self.active: raise RuntimeError("owned TriMul scope cannot nest")
        original = self.owner.distributed_triangle_multiplication_residual
        def installed(*args, **kwargs): return self.invoke(original, *args, **kwargs)
        self.owner.distributed_triangle_multiplication_residual = installed
        self.active = True
        self.scopes += 1
        try:
            yield
        finally:
            owned = self.owner.distributed_triangle_multiplication_residual is installed
            if owned: self.owner.distributed_triangle_multiplication_residual = original
            self.active = False
            if not owned: raise RuntimeError("owned TriMul restoration ownership changed")
            self.restored_scopes += 1

    def report(self):
        if self.active or self.scopes != self.restored_scopes:
            raise RuntimeError("owned TriMul scope not restored")
        return dict(calls=self.calls, scopes=self.scopes, restored_scopes=self.restored_scopes,
                    numerical_policy=self.numerical_policy, maximum_n=self.maximum_n,
                    output_layout_copy=dict(requested=self.layout_copy_policy,
                        triton_calls=self.layout_copy_stats['triton_calls'],
                        torch_fallback_calls=self.layout_copy_stats['torch_fallback_calls'],
                        reasons=dict(self.layout_copy_stats['reasons'])),
                    shapes=dict(self.shapes), retained=dict(self.retained),
                    compact=self.compact,channel=self.channel,
                    scope=("row_channel_row_FPF_completeK_both_directions" if self.channel else
                           "compact_both_directions_owned_FPF_completeK_real_projectedB_gather" if self.compact
                           else "outgoing_owned_rows_FPF_completeK_real_projectedB_gather"))
