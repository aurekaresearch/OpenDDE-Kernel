"""Opt-in, reversible InputFeatureEmbedder-only aggregation binding.

No activation on import; no consumer/torch global is modified. The consumer's
actual Python encoder forward is cloned, with exactly one global symbol rebound
in a private namespace. Its code, defaults, closure-free execution, module state
and parameter objects are retained. Unknown/decorated/compiled/shared-module
paths decline rather than copying a consumer forward or widening the scope.

``mean(x_atom, index, n_token)`` must implement the inference-only 2-D BF16
contract of ``ops.stable_atom_to_token.stable_mean``: fixed source-order BF16
rounding at EACH add and divide, zero empty tokens, count clamped to one. It must
validate its explicit prepared plan, mapping/count limits (including >256
atoms/token), dtype, shape and layout, or raise a typed decline. This binding
does not prepare plans, promote to FP32, infer acceptance, or handle training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import dis
import functools
import inspect
from types import FunctionType, MethodType
from typing import Any, Callable


class StableAtomAggregationDeclined(RuntimeError):
    """A supported instance-local inference binding could not be established."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


_ABSENT = object()


def _compiling(torch: Any) -> bool:
    compiler = getattr(torch, 'compiler', None)
    return bool(compiler is not None and compiler.is_compiling())


def _compiled(module: Any) -> bool:
    forward = getattr(module, 'forward', None)
    function = getattr(forward, '__func__', forward)
    return (hasattr(module, '_orig_mod')
            or getattr(module, '_compiled_call_impl', None) is not None
            or hasattr(function, '_torchdynamo_orig_callable'))


@dataclass
class StableAtomAggregationBinding:
    """Ownership receipt; restoring never overwrites a later owner's binding."""

    encoder: Any = field(repr=False)
    original_forward: Any = field(repr=False)
    installed_forward: Any = field(repr=False)
    previous_instance_forward: Any = field(repr=False)
    calls: int = 0
    restored: bool = False

    def report(self) -> dict[str, Any]:
        return {'installed': not self.restored, 'calls': self.calls,
                'scope': 'input_embedder.atom_attention_encoder instance only',
                'policy': 'fixed-source-order BF16 add/div; injected prepared mean',
                'global_patch': False, 'training_qualified': False}

    def restore(self) -> None:
        if self.restored:
            return
        if self.encoder.__dict__.get('forward', _ABSENT) is not self.installed_forward:
            raise StableAtomAggregationDeclined('restore_ownership_changed')
        if self.previous_instance_forward is _ABSENT:
            delattr(self.encoder, 'forward')
        else:
            self.encoder.forward = self.previous_instance_forward
        self.restored = True


def install_stable_atom_aggregation(
    model: Any, mean: Callable[[Any, Any, int | None], Any],
) -> StableAtomAggregationBinding:
    """Bind an explicitly supplied prepared mean; all unsupported paths raise.

    Caller owns numerical qualification and preparation. No silent fallback is
    taken: an unsupported callable/consumer/context raises a typed decline;
    exceptions from the injected implementation otherwise propagate unchanged.
    Module/parameter identity and state_dict membership are not changed.
    """
    import torch

    if not callable(mean):
        raise StableAtomAggregationDeclined('mean_not_callable')
    embedder = getattr(model, 'input_embedder', None)
    encoder = getattr(embedder, 'atom_attention_encoder', None)
    if not isinstance(model, torch.nn.Module) or not isinstance(encoder, torch.nn.Module):
        raise StableAtomAggregationDeclined('missing_input_embedder_encoder')
    if model.training or any(module.training for module in embedder.modules()):
        raise StableAtomAggregationDeclined('training_not_supported')
    if getattr(encoder, 'has_coords', None) is not False:
        raise StableAtomAggregationDeclined('coordinate_encoder_not_supported')
    if _compiling(torch) or any(_compiled(module) for module in (model, embedder, encoder)):
        raise StableAtomAggregationDeclined('compiled_path_not_supported')
    aliases = [name for name, module in model.named_modules(remove_duplicate=False)
               if module is encoder]
    if aliases != ['input_embedder.atom_attention_encoder']:
        raise StableAtomAggregationDeclined('encoder_instance_shared_or_aliased')
    outer = getattr(embedder.forward, '__func__', None)
    if not isinstance(outer, FunctionType) or 'atom_attention_encoder' not in outer.__code__.co_names:
        raise StableAtomAggregationDeclined('input_embedder_bypasses_encoder')
    original = encoder.forward
    function = getattr(original, '__func__', None)
    if not isinstance(function, FunctionType) or getattr(original, '__self__', None) is not encoder:
        raise StableAtomAggregationDeclined('encoder_forward_not_python_bound_method')
    if getattr(function, '_stable_atom_aggregation_binding', None) is not None:
        raise StableAtomAggregationDeclined('already_bound')
    if function.__closure__ or hasattr(function, '__wrapped__'):
        raise StableAtomAggregationDeclined('wrapped_or_closure_forward_not_supported')
    instructions = tuple(dis.get_instructions(function))
    if any(op.opname in ('STORE_GLOBAL', 'DELETE_GLOBAL') for op in instructions):
        raise StableAtomAggregationDeclined('forward_writes_globals')
    if sum(op.opname == 'LOAD_GLOBAL' and op.argval == 'aggregate_atom_to_token'
           for op in instructions) != 1:
        raise StableAtomAggregationDeclined('aggregate_symbol_coverage_not_one')
    aggregate = function.__globals__.get('aggregate_atom_to_token')
    try:
        parameters = tuple(inspect.signature(aggregate).parameters)
    except (TypeError, ValueError):
        raise StableAtomAggregationDeclined('aggregate_signature_unavailable') from None
    if parameters != ('x_atom', 'atom_to_token_idx', 'n_token', 'reduce'):
        raise StableAtomAggregationDeclined('aggregate_signature_not_supported')

    binding: StableAtomAggregationBinding

    def local_mean(x_atom, atom_to_token_idx, n_token=None, reduce='mean'):
        if (model.training or any(module.training for module in embedder.modules())
                or torch.is_grad_enabled()):
            raise StableAtomAggregationDeclined('inference_no_grad_required')
        if _compiling(torch) or any(_compiled(module) for module in (model, embedder, encoder)):
            raise StableAtomAggregationDeclined('compiled_path_not_supported')
        if reduce != 'mean':
            raise StableAtomAggregationDeclined('only_mean_supported')
        result = mean(x_atom, atom_to_token_idx, n_token)
        binding.calls += 1
        return result

    namespace = dict(function.__globals__)
    namespace['aggregate_atom_to_token'] = local_mean
    cloned = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    functools.update_wrapper(cloned, function)
    # This is the same code, not a wrapper: keep signature/default metadata exact.
    del cloned.__wrapped__
    cloned.__kwdefaults__ = function.__kwdefaults__
    installed = MethodType(cloned, encoder)
    binding = StableAtomAggregationBinding(
        encoder, original, installed, encoder.__dict__.get('forward', _ABSENT))
    cloned._stable_atom_aggregation_binding = binding
    encoder.forward = installed
    return binding
