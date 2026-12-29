"""Opt-in composition of qualified single-device members on CP-owned work.

No activation on import. The original public CP route remains default until
this packaged composition has its own GPU qualification. No device name, seed,
sample count or recycle count is part of the dispatch contract.
"""
from contextlib import ExitStack, contextmanager
import json
import os


def enabled(environ=None):
    env = os.environ if environ is None else environ
    selected = env.get('LIFERNEL_CP_LOCAL_ACCELERATION', '0')
    if selected not in {'0', '1'}:
        raise ValueError('LIFERNEL_CP_LOCAL_ACCELERATION must be 0 or 1')
    owned_cp = (env.get('LIFERNEL_INFERENCE_BACKEND') == 'opendde_kernel'
                and (selected == '1' or env.get('LIFERNEL_CP_SOURCE_TRUNK_PAIR', '0') != '0')
                and int(env.get('LIFERNEL_CP_SIZE', '1')) > 1)
    if owned_cp:
        from .cp_source_main_pair import validate_trunk_request
        validate_trunk_request(env, local_acceleration_default='0')
    return owned_cp and selected == '1'


@contextmanager
def work_sharing_context(model):
    if not enabled():
        yield
        return
    import torch
    if model.training or torch.is_grad_enabled():
        # Explicitly preserve training; this is a forward-only member family.
        yield
        return
    from .cp_owned_transition import CPOwnedTransitionControl
    from .cp_msa_local import CPMSALocalControl
    from .cp_owned_trimul import CPOwnedTriMulControl
    from . import cp_source_main_pair

    source_trunk = cp_source_main_pair.requested(trunk=True)
    source_pair = cp_source_main_pair.requested() or source_trunk
    flag = os.environ.get("OPENDDE_KERNEL_CP_INT8_TRANSITION", "0")
    if flag not in ("0", "1"):
        raise ValueError("OPENDDE_KERNEL_CP_INT8_TRANSITION must be 0 or 1")
    modules = ()
    if flag == "1":
        if source_trunk or os.environ.get("OPENDDE_KERNEL_NUMERIC_MODE", "fast").strip().lower() != "fast":
            raise ValueError("CP INT8 transition requires fast mode")
        modules = tuple(b.pair_transition for b in model.pairformer_stack.blocks)
    transition = CPOwnedTransitionControl(torch, int8_modules=modules)
    msa = CPMSALocalControl(torch)
    with ExitStack() as stack:
        source_ids = ()
        if source_pair:
            source_ids, attention_calls = stack.enter_context(
                cp_source_main_pair.context(model, torch, include_msa=source_trunk)
            )
        trimul = CPOwnedTriMulControl(torch, channel=True, source_actual_modules=source_ids)
        stack.enter_context(transition.context())
        stack.enter_context(msa.context(model))
        stack.enter_context(trimul.context())
        yield
    print('LIFERNEL_CP_WORK_SHARING=' + json.dumps(dict(
        transition=transition.report(), msa=msa.report(), trimul=trimul.report(),
        scope='owned_rows_transition_local_MSA_channel_sharded_TriMul'), sort_keys=True), flush=True)
    if source_trunk:
        print('LIFERNEL_CP_SOURCE_TRUNK_PAIR=' + json.dumps(dict(
            trimul=trimul.source_main_calls, template=attention_calls['template'],
            attention={d: attention_calls[d] for d in ('starting', 'ending')},
            torch_outer_chunk=32), sort_keys=True), flush=True)
    elif source_pair:
        print('LIFERNEL_CP_SOURCE_MAIN_PAIR=' + json.dumps(dict(
            trimul=trimul.source_main_calls, attention=attention_calls, torch_outer_chunk=32),
            sort_keys=True), flush=True)
