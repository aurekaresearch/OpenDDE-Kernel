"""One reversible capacity context for the frozen OpenDDE consumer.

No activation on import. Explicit Torch/cuEq/BioIR controls, P1 and training
are excluded. Unknown consumer bytes fail closed instead of partial patching.
Each input resets the one-shot ownership guard; no input tensors are retained.
"""
from contextlib import ExitStack, contextmanager
import os


def enabled(environ=None):
    env = os.environ if environ is None else environ
    return (env.get("LIFERNEL_INFERENCE_BACKEND") == "opendde_kernel"
            and int(env.get("LIFERNEL_CP_SIZE", "1")) > 1)


def _ignore(*args):
    # Do not retain tensors, inspect frames, synchronize, or write hot-path logs.
    pass


def _headroom(pairformer, torch):
    """Match the validated first large collective boundary, after receive allocation."""
    original = pairformer._launch_prepacked_contraction_row_redistribution
    original_collective = pairformer.dist.all_to_all_single
    used, active = False, False

    def collective(output, source, *args, **kwargs):
        nonlocal used
        if active and not used and not torch.is_grad_enabled():
            used = True
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return original_collective(output, source, *args, **kwargs)

    def launch(send, **kwargs):
        nonlocal active
        previous = active
        active = (not send.requires_grad and send.shape[-1] >= 2100)
        try:
            return original(send, **kwargs)
        finally:
            active = previous

    pairformer._launch_prepacked_contraction_row_redistribution = launch
    pairformer.dist.all_to_all_single = collective

    def restore():
        assert pairformer._launch_prepacked_contraction_row_redistribution is launch
        assert pairformer.dist.all_to_all_single is collective
        pairformer._launch_prepacked_contraction_row_redistribution = original
        pairformer.dist.all_to_all_single = original_collective
    def reset():
        nonlocal used
        used = False
    restore.reset = reset
    return restore


@contextmanager
def capacity_context():
    if not enabled():
        yield
        return
    import torch
    import torch.distributed as dist
    from opendde.model.opendde import OpenDDE
    from opendde.model.modules.diffusion import DiffusionConditioning, DiffusionModule
    from opendde.model.modules.transformer import AttentionPairBias
    from opendde_kernel._vendor.opendde_foldcp import pairformer
    from opendde_kernel._vendor.opendde_foldcp import training_pair_sharding
    from opendde_kernel.ops import relative_position
    from opendde_kernel.integrations.opendde_stage2_pairformer import OpenDDEStage2PairformerAdapter
    from ._capacity import (
        v040_cached_trunk_lifetime_candidate as trunk,
        v040_dead_trunk_features as dead_features,
        v040_compact_relp_candidate as relp,
        v040_diffusion_conv_rows_candidate as conv,
        v040_diffusion_norm_layout_candidate as norm,
        v040_fp32_sharded_attention_candidate as attention,
        v040_pair_boundary_candidate as boundary,
        v040_pair_cache_rows_candidate as cache,
        v040_post_diffusion_features_candidate as features,
        v040_readonly_shard_candidate as shard,
        v040_trimul_gate_lifetime_candidate as gate,
    )
    with ExitStack() as stack:
        from . import cp_owned_pair_cache as owned_pair
        if owned_pair.selected():
            from opendde.model.modules.transformer import AtomAttentionEncoder
            stack.callback(owned_pair.install_atom_gather(AtomAttentionEncoder))
        dead_release = os.environ.get('LIFERNEL_CP_RELEASE_DEAD_TRUNK_FEATURES', '0')
        if dead_release not in ('0', '1'):
            raise ValueError('LIFERNEL_CP_RELEASE_DEAD_TRUNK_FEATURES must be 0 or 1')
        if dead_release == '1':
            from runner.inference import InferenceRunner
            stack.callback(dead_features.install(InferenceRunner, torch))
        from . import cp_owned_confidence_rows as confidence_rows
        if confidence_rows.selected():
            from opendde.model.modules.confidence import ConfidenceHead
            from runner.inference import InferenceRunner
            stack.callback(confidence_rows.install_runner(InferenceRunner,torch))
            stack.callback(confidence_rows.install(ConfidenceHead))
        elif (os.environ.get('LIFERNEL_CP_CONFIDENCE_DISTANCE_INPLACE', '0') == '1'
                or int(os.environ.get('LIFERNEL_CP_CONFIDENCE_HEAD_ROWS', '0')) > 0):
            from opendde.model.modules.confidence import ConfidenceHead
            from ._capacity import v040_confidence_distance_lifetime
            stack.callback(v040_confidence_distance_lifetime.install(ConfidenceHead, torch))
        if not confidence_rows.selected() and os.environ.get('LIFERNEL_CP_CONFIDENCE_OUTPUT_OFFLOAD', '0') == '1':
            from opendde.model.modules.confidence import ConfidenceHead
            from ._capacity import v040_confidence_distance_lifetime
            stack.callback(v040_confidence_distance_lifetime.install_output(ConfidenceHead, torch))
        if os.environ.get("LIFERNEL_CP_SAMPLE_SHARD", "0") == "1":
            if os.environ.get("LIFERNEL_CP_REPLICATED_INPUT_OWNER", "0") != "1":
                raise ValueError("sample sharding requires replicated input ownership")
            from ._capacity import v040_sample_sharding_candidate
            stack.callback(v040_sample_sharding_candidate.install(OpenDDE, torch, dist))
        # Order matches the independently verified capacity chain. Any failed
        # fingerprint check unwinds all previously installed members.
        stack.callback(conv.install(AttentionPairBias, torch, _ignore))
        # Row-owned confidence must not reconstruct a complete FP32 feature
        # below the older 8-GiB capacity cutoff. Other CP routes retain it.
        stack.callback(attention.install(
            pairformer, torch, dist, _ignore,
            threshold_bytes=0 if confidence_rows.selected() else 8 * 1024**3,
        ))
        # These guards describe ownership and consumption, not a large-input
        # algorithm. Retaining smaller dead features wastes memory without
        # preserving any later read; each member still checks mode/cache/alias.
        stack.callback(features.install(OpenDDE, torch, _ignore, threshold_bytes=0))
        stack.callback(norm.install(DiffusionModule, torch, _ignore))
        stack.callback(trunk.install(OpenDDE, torch, _ignore, threshold_bytes=0))
        stack.callback(cache.install(OpenDDE, DiffusionConditioning, torch, _ignore))
        restore_shard = shard.install(training_pair_sharding, torch, _ignore)
        stack.callback(restore_shard)
        stack.callback(boundary.install(OpenDDEStage2PairformerAdapter, torch, _ignore))
        restore, _ = relp.install(relative_position, _ignore)
        stack.callback(restore)
        # The lifetime member compiles a copy of the original globals. Install
        # the communication boundary FIRST so that copy captures this wrapper,
        # not the stale original helper (the initial unified candidate bug).
        restore_headroom = _headroom(pairformer, torch)
        stack.callback(restore_headroom)
        restore, _ = gate.install(pairformer, _ignore)
        stack.callback(restore)
        original_loop = OpenDDE.main_inference_loop

        def inference_loop(self, *args, **kwargs):
            restore_shard.reset()
            restore_headroom.reset()
            from .cp_work_sharing import work_sharing_context
            with work_sharing_context(self):
                return original_loop(self, *args, **kwargs)

        OpenDDE.main_inference_loop = inference_loop
        def restore_loop():
            assert OpenDDE.main_inference_loop is inference_loop
            OpenDDE.main_inference_loop = original_loop
        stack.callback(restore_loop)
        if os.environ.get('LIFERNEL_CP_OBSERVE_CAPACITY_STAGES','0') == '1':
            from ._capacity import v040_memory_ledger
            stack.callback(v040_memory_ledger.install(OpenDDE,torch))
        yield
