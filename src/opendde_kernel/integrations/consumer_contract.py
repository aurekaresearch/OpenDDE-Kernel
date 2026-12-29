"""Conservative call adaptation for independently evolving consumers.

Only explicitly retired allocation hints may disappear. Tensor inputs,
backend selectors and active residual/conditioning controls must never be
silently discarded to make a new signature appear compatible.
"""
import inspect


class SemanticContractError(RuntimeError):
    """The consumer lacks an interface a selected optimization needs."""


def create_compatible_opendde_adapter(policy, *, trimul_policy=None):
    """Resolve the consumer's executed API once, not its release label.

    Native Fold-CP and noCP distributions require different ownership
    adapters. Their existing tensor/scheduling guards remain authoritative;
    an unknown structure is rejected before any model mutation. The explicit
    legacy ``opendde-v1.1.1`` adapter retains its historical strict contract.
    """
    from importlib import import_module
    pairformer = import_module('opendde.model.modules.pairformer')
    block = getattr(pairformer, 'PairformerBlock', None)
    stack = getattr(pairformer, 'PairformerStack', None)
    if block is None or stack is None or not callable(getattr(block, 'forward', None)):
        raise RuntimeError('OpenDDE Pairformer capability contract unavailable; use the original model backend')
    if callable(getattr(block, 'forward_foldcp_local', None)):
        from .opendde_v1_1_1 import OpenDDEUnifiedAdapter
        return OpenDDEUnifiedAdapter(policy=policy, trimul_policy=trimul_policy)
    from .opendde_stage2_pairformer import OpenDDENoCPLocalAdapter
    return OpenDDENoCPLocalAdapter.create(policy=policy, trimul_policy=trimul_policy)


def call_source_compatible(function, /, *args, removed_hints=(), **kwargs):
    parameters = inspect.signature(function).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
        return function(*args, **kwargs)
    supported = {p.name for p in parameters}
    permitted = {'inplace_safe', '_inplace_chunk_size'} | set(removed_hints)
    forwarded = {}
    for name, value in kwargs.items():
        if name in supported:
            forwarded[name] = value
        elif name in permitted:
            continue
        elif name == '_add_with_inplace' and value is False:
            continue
        elif name in {'extra_attn_bias', 'pair_z_spec', 'atom_window_spec',
                      'foldcp_attention_bias', 'chunk_size'} and value is None:
            continue
        else:
            # Let Python reject unsupported active arguments before the source
            # function body executes. Do not catch a TypeError from its body.
            forwarded[name] = value
    return function(*args, **forwarded)
