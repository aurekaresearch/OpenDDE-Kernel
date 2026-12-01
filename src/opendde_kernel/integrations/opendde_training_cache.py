"""Call-scoped reuse of noise-independent OpenDDE training conditioning."""

from __future__ import annotations

import functools
import inspect
import os
from importlib import import_module
from typing import Any


def shared_pair_sampler(original: Any, target: Any, report: Any):
    """Share one differentiable pair-conditioning result across sample chunks.

    The pair result has no sample/noise axis. When conditioning is dropped,
    preserve OpenDDE's contract: zero s_inputs/s_trunk/z_trunk first. All reuse
    is confined to one sampler call;
    the autograd graph, not a process-global cache, owns its lifetime.
    """
    signature = inspect.signature(original)
    required = {
        "denoise_net", "use_conditioning", "pair_z", "z_trunk", "s_inputs",
        "s_trunk", "input_feature_dict", "N_sample", "diffusion_chunk_size",
    }
    if not required.issubset(signature.parameters):
        raise RuntimeError("Unsupported OpenDDE diffusion training sampler contract")

    @functools.wraps(original)
    def sample(*args: Any, **kwargs: Any):
        import torch
        from torch.utils.checkpoint import checkpoint

        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        chunk = values["diffusion_chunk_size"]
        if (
            values["denoise_net"] is not target
            or values["pair_z"] is not None
            or chunk is None
            or int(chunk) < 1
            or int(values["N_sample"]) <= int(chunk)
        ):
            return original(*args, **kwargs)
        z = values["z_trunk"]
        if not isinstance(z, torch.Tensor):
            return original(*args, **kwargs)
        conditioning = target.diffusion_conditioning
        # A stochastic pair producer is not covered by this reuse contract.
        if any(
            isinstance(module, torch.nn.modules.dropout._DropoutNd)
            and module.training and module.p > 0
            for module in conditioning.modules()
        ):
            raise RuntimeError("Cannot share stochastic diffusion pair conditioning")
        relp = values["input_feature_dict"]["relp"]
        conditioned = values["use_conditioning"]
        pair_input = z if conditioned else 0 * z
        if torch.is_grad_enabled():
            pair = checkpoint(
                conditioning.prepare_cache, relp, pair_input, use_reentrant=False
            )
        else:
            pair = conditioning.prepare_cache(relp, pair_input)
        # Moving these exact source multiplications out of the sample loop
        # retains zero input gradients. No detach or inference-only cache.
        if not conditioned:
            values["s_inputs"] = 0 * values["s_inputs"]
            values["s_trunk"] = 0 * values["s_trunk"]
        values["z_trunk"] = None
        values["pair_z"] = pair
        # The frozen source's False branch only zeroes inputs and rejects a
        # supplied cache. Inputs are already zero here; True accepts the cache
        # and executes exactly the same downstream conditioning operations.
        values["use_conditioning"] = True
        report(
            "OpenDDE-Kernel shared training diffusion pair cache: "
            f"samples={values['N_sample']}, chunk={chunk}, "
            f"conditioned={conditioned}, "
            f"pair_bytes={pair.numel() * pair.element_size()}"
        )
        return original(*bound.args, **bound.kwargs)

    return sample


def install(trainer: Any) -> None:
    setting = os.environ.get("LIFERNEL_SHARE_DIFFUSION_TRAINING_PAIR_CACHE", "0")
    if setting not in {"0", "1", "auto"}:
        raise ValueError("LIFERNEL_SHARE_DIFFUSION_TRAINING_PAIR_CACHE must be 0, 1, or auto")
    if setting == "0":
        return
    if hasattr(trainer, "_lifernel_shared_unconditioned_sampler"):
        return
    target = getattr(trainer.raw_model, "diffusion_module", None)
    if target is None or not hasattr(target, "diffusion_conditioning"):
        if setting == "auto":
            return
        raise RuntimeError("OpenDDE diffusion module not found for shared pair cache")
    owner = import_module("opendde.model.opendde")
    original = owner.sample_diffusion_training
    try:
        wrapper = shared_pair_sampler(original, target, trainer.print)
    except RuntimeError:
        if setting == "auto":
            trainer.print("OpenDDE-Kernel pair-cache reuse skipped: unsupported sampler contract")
            return
        raise
    owner.sample_diffusion_training = wrapper
    trainer._lifernel_shared_unconditioned_sampler = (owner, original, wrapper)


def restore(trainer: Any) -> None:
    installed = trainer.__dict__.pop("_lifernel_shared_unconditioned_sampler", None)
    if installed is not None:
        owner, original, wrapper = installed
        if owner.sample_diffusion_training is wrapper:
            owner.sample_diffusion_training = original
