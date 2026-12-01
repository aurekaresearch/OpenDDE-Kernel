"""Opt-in ownership release for BioIR's one-rollout prepared cache."""

from __future__ import annotations

import os
import weakref


FLAG = "LIFERNEL_BIOIR_RELEASE_ROLLOUT_CACHE"
CACHE = "_lifernel_bioir_diffusion_atom_cache_v1"
_ROOT_STATE = "_lifernel_bioir_rollout_cache_lifetime_v1"
_OWNER_STATE = "_lifernel_bioir_rollout_cache_owner_v1"


class _Owners:
    def __init__(self, root):
        self.root = weakref.ref(root)
        self.owners = {}
        self.inference_forwards = 0
        self.released_rollouts = 0
        self.handle = root.register_forward_hook(self.after_forward, always_call=True)

    def add(self, owner):
        key = id(owner)
        if key in self.owners and self.owners[key]() is owner:
            return
        state_ref = weakref.ref(self)

        def expired(ref):
            state = state_ref()
            if state is not None and state.owners.get(key) is ref:
                state.owners.pop(key)
                if not state.owners:
                    state.close()

        self.owners[key] = weakref.ref(owner, expired)
        object.__setattr__(owner, _OWNER_STATE, weakref.ref(self))

    def after_forward(self, model, args, output):
        import torch

        if model.training or torch.is_grad_enabled():
            return
        self.inference_forwards += 1
        for ref in tuple(self.owners.values()):
            owner = ref()
            cache = getattr(owner, CACHE, None) if owner is not None else None
            if isinstance(cache, dict):
                # Drop only this owner's rollout references, not tensor data,
                # metadata, graph caches, allocator pools, or hit/build stats.
                if cache.get("value") is not None or "inputs" in cache:
                    self.released_rollouts += 1
                cache["key"] = None
                cache["value"] = None
                cache.pop("inputs", None)

    def close(self):
        self.handle.remove()
        root = self.root()
        if root is not None and getattr(root, _ROOT_STATE, None) is self:
            delattr(root, _ROOT_STATE)


def install_rollout_cache_lifetime(root_model, owner) -> bool:
    """Attach one inference-only root hook; default OFF, no global registry."""
    enabled = os.environ.get(FLAG, "0")
    if enabled not in {"0", "1"}:
        raise ValueError(f"{FLAG} must be 0 or 1")
    if enabled == "0" or root_model is None:
        return False
    if not isinstance(getattr(owner, CACHE, None), dict):
        raise ValueError("owner has no BioIR one-rollout prepared cache")
    previous_ref = getattr(owner, _OWNER_STATE, None)
    previous = previous_ref() if isinstance(previous_ref, weakref.ReferenceType) else None
    if previous is not None and previous.root() not in (None, root_model):
        raise ValueError("rollout cache owner already belongs to another live root")
    state = getattr(root_model, _ROOT_STATE, None)
    if state is None:
        state = _Owners(root_model)
        object.__setattr__(root_model, _ROOT_STATE, state)
    elif not isinstance(state, _Owners):
        raise ValueError("conflicting rollout cache ownership state")
    state.add(owner)
    return True


def uninstall_rollout_cache_lifetime(owner) -> None:
    """Remove only this source owner's registration and the final empty hook."""
    ref = getattr(owner, _OWNER_STATE, None)
    state = ref() if isinstance(ref, weakref.ReferenceType) else None
    if state is not None:
        state.owners.pop(id(owner), None)
        if not state.owners:
            state.close()
    if hasattr(owner, _OWNER_STATE):
        delattr(owner, _OWNER_STATE)
