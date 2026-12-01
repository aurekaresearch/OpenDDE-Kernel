"""Default-OFF, instance-only diffusion coordinate-encoder mean policy.

Explicit installation is required. NEW source-order FP32 accumulation with
BF16 input/output is not relabelled native scatter acceptance. Input-embedder
source-order BF16 add/div remains a separate unchanged binding. No reference
outputs, fixtures, seed, GPU model names or consumer source copies are used.
"""

import dis
import functools
import inspect
from dataclasses import dataclass, field
from types import FunctionType, MethodType
from typing import Any

from opendde_kernel.integrations.stable_atom_aggregation import (
    StableAtomAggregationDeclined,
    _compiled,
    _compiling,
)
from opendde_kernel.ops.converged_ordered_mean import RequestPlan
from opendde_kernel.ops.stable_diffusion_atom_to_token import ordered_diffusion_mean

_ABSENT = object()


@dataclass
class StableDiffusionAggregationBinding:
    model: Any = field(repr=False)
    encoder: Any = field(repr=False)
    installed_model_forward: Any = field(repr=False)
    installed_encoder_forward: Any = field(repr=False)
    previous_model_forward: Any = field(repr=False)
    previous_encoder_forward: Any = field(repr=False)
    plan: Any = field(default=None, repr=False)
    calls: int = 0
    completed_requests: int = 0
    last_request: dict = field(default_factory=dict)
    restored: bool = False

    def report(self):
        return {"installed": not self.restored, "global_patch": False,
                "scope": "diffusion_module.atom_attention_encoder instance only",
                "policy": "NEW fixed source-order FP32 accumulator; BF16 input/output",
                "training_qualified": False, "calls": self.calls,
                "completed_requests": self.completed_requests,
                "active_request": self.plan is not None, "last_request": dict(self.last_request)}

    def restore(self):
        if self.restored:
            return
        if self.plan is not None:
            raise StableAtomAggregationDeclined("restore_during_active_request")
        if (self.model.__dict__.get("forward", _ABSENT) is not self.installed_model_forward
                or self.encoder.__dict__.get("forward", _ABSENT) is not self.installed_encoder_forward):
            raise StableAtomAggregationDeclined("restore_ownership_changed")
        for module, previous in ((self.model, self.previous_model_forward),
                                 (self.encoder, self.previous_encoder_forward)):
            if previous is _ABSENT:
                delattr(module, "forward")
            else:
                module.forward = previous
        self.restored = True


def install_stable_diffusion_atom_aggregation(model, mean=ordered_diffusion_mean):
    """Install only on an eval instance; one request plan per root forward.

    Unexpected implementation errors propagate. Context/ownership failures are
    typed refusals, never silent fallbacks to a different numerical policy.
    """
    import torch

    encoder = getattr(getattr(model, "diffusion_module", None), "atom_attention_encoder", None)
    if (not isinstance(model, torch.nn.Module) or not isinstance(encoder, torch.nn.Module)
            or getattr(encoder, "has_coords", None) is not True or not callable(mean)):
        raise StableAtomAggregationDeclined("missing_diffusion_coordinate_encoder_or_mean")

    modules = tuple(model.modules())

    def check_context():
        if any(module.training for module in modules):
            raise StableAtomAggregationDeclined("training_not_supported")
        if _compiling(torch) or any(_compiled(module) for module in (model, model.diffusion_module, encoder)):
            raise StableAtomAggregationDeclined("compiled_path_not_supported")
        if getattr(model.diffusion_module, "_lifernel_bioir_diffusion_delegate_v1", None) is not None:
            raise StableAtomAggregationDeclined("bioir_delegate_bypasses_source_encoder")

    check_context()
    aliases = [name for name, module in model.named_modules(remove_duplicate=False) if module is encoder]
    if aliases != ["diffusion_module.atom_attention_encoder"]:
        raise StableAtomAggregationDeclined("encoder_instance_shared_or_aliased")
    outer = getattr(getattr(model.diffusion_module, "f_forward", None), "__func__", None)
    if not isinstance(outer, FunctionType) or "atom_attention_encoder" not in outer.__code__.co_names:
        raise StableAtomAggregationDeclined("diffusion_bypasses_encoder")
    original_encoder, original_model = encoder.forward, model.forward
    function = getattr(original_encoder, "__func__", None)
    if (not isinstance(function, FunctionType) or getattr(original_encoder, "__self__", None) is not encoder
            or getattr(original_model, "__self__", None) is not model
            or function.__closure__ or hasattr(function, "__wrapped__")
            or getattr(function, "_stable_diffusion_aggregation_binding", None) is not None):
        raise StableAtomAggregationDeclined("unsupported_or_already_bound_forward")
    instructions = tuple(dis.get_instructions(function))
    if (any(op.opname in ("STORE_GLOBAL", "DELETE_GLOBAL") for op in instructions)
            or sum(op.opname == "LOAD_GLOBAL" and op.argval == "aggregate_atom_to_token"
                   for op in instructions) != 1):
        raise StableAtomAggregationDeclined("aggregate_symbol_coverage_not_one")
    aggregate = function.__globals__.get("aggregate_atom_to_token")
    try:
        signature = tuple(inspect.signature(aggregate).parameters)
    except (TypeError, ValueError):
        raise StableAtomAggregationDeclined("aggregate_signature_unavailable") from None
    if signature != ("x_atom", "atom_to_token_idx", "n_token", "reduce"):
        raise StableAtomAggregationDeclined("aggregate_signature_not_supported")

    binding = StableDiffusionAggregationBinding(model, encoder, None, None,
        model.__dict__.get("forward", _ABSENT), encoder.__dict__.get("forward", _ABSENT))

    def check_owner():
        if (model.__dict__.get("forward", _ABSENT) is not binding.installed_model_forward
                or encoder.__dict__.get("forward", _ABSENT) is not binding.installed_encoder_forward):
            raise StableAtomAggregationDeclined("execution_ownership_changed")

    def local_mean(x_atom, atom_to_token_idx, n_token=None, reduce="mean"):
        check_context()
        check_owner()
        if torch.is_grad_enabled() or binding.plan is None or reduce != "mean":
            raise StableAtomAggregationDeclined("active_no_grad_mean_request_required")
        value = mean(x_atom, atom_to_token_idx, n_token, binding.plan,
                     stats=binding.last_request["members"])
        binding.calls += 1
        binding.last_request["calls"] += 1
        return value

    namespace = dict(function.__globals__, aggregate_atom_to_token=local_mean)
    cloned = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    functools.update_wrapper(cloned, function)
    del cloned.__wrapped__
    cloned.__kwdefaults__ = function.__kwdefaults__
    cloned._stable_diffusion_aggregation_binding = binding
    binding.installed_encoder_forward = MethodType(cloned, encoder)

    def model_forward(model_self, *args, **kwargs):
        check_context()
        check_owner()
        if torch.is_grad_enabled() or binding.plan is not None:
            raise StableAtomAggregationDeclined("nonrecursive_no_grad_request_required")
        binding.plan = RequestPlan()
        binding.last_request = {"calls": 0, "members": {}, "verified": False}
        try:
            value = original_model(*args, **kwargs)
            if not binding.last_request["calls"]:
                raise StableAtomAggregationDeclined("aggregate_not_executed")
            binding.plan.verify(torch.equal)
            binding.last_request.update(verified=True, plan_builds=binding.plan.builds,
                                        plan_hits=binding.plan.hits)
            binding.completed_requests += 1
            return value
        finally:
            binding.plan = None

    binding.installed_model_forward = MethodType(model_forward, model)
    encoder.forward = binding.installed_encoder_forward
    model.forward = binding.installed_model_forward
    return binding
