"""Opt-in source arithmetic for row-owned trunk inference."""
from contextlib import contextmanager
from contextvars import ContextVar
import os

_TRUNK_CALLS = ContextVar("source_trunk_calls", default=None)
_TEMPLATE_SOURCE_ENV = {
    "LIFERNEL_NOCP_PAIRFORMER_ATTENTION_IMPL": "torch",
    "LIFERNEL_NOCP_PAIRFORMER_TRIMUL_IMPL": "torch",
    "LIFERNEL_NOCP_LOCAL_SINGLE_ATTENTION": "0",
    "LIFERNEL_FLASHPAIRFORMER": "0",
    "LIFERNEL_FLASHPAIRFORMER_SM80": "0",
    "LIFERNEL_PAIRFORMER_TRIMUL_ROUTE": "source",
    "LIFERNEL_PAIRFORMER_TRANSITION_ROUTE": "source",
    "LIFERNEL_OPENDDE_FAST_LOCAL_PAIR_TRANSITION": "0",
    "LIFERNEL_OPENDDE_FAST_PACKED_PAIR_TRANSITION": "0",
    "LIFERNEL_DIFFUSION_PAIR_BIAS_FUSION": "0",
    "LIFERNEL_CP_LOCAL_ACCELERATION": "0",
    "LIFERNEL_CP_STREAM_DIFFUSION_BIAS": "0",
    "LIFERNEL_CP_REPLICATED_INPUT_OWNER": "1",
    "LIFERNEL_CP_INPUT_SOURCE_MEAN": "1",
    "LIFERNEL_CP_SAMPLE_SHARD": "1",
    "LIFERNEL_CP_RELEASE_AFTER_SAMPLING": "0",
    "LIFERNEL_CP_FULL_KEY_ATTENTION": "0",
    "LIFERNEL_CP_EXACT_PROJECTION_WAVE": "4",
    "LIFERNEL_FP8": "0",
}


def requested(*, trunk=False, environ=None):
    env = os.environ if environ is None else environ
    key = "LIFERNEL_CP_SOURCE_TRUNK_PAIR" if trunk else "LIFERNEL_CP_SOURCE_MAIN_PAIR"
    value = env.get(key, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{key} must be 0 or 1")
    return value == "1"


def validate_trunk_request(environ, *, local_acceleration_default):
    if not requested(trunk=True, environ=environ):
        return
    prerequisites = {
        "LIFERNEL_CP_LOCAL_ACCELERATION": local_acceleration_default,
        "LIFERNEL_CP_OWNED_TRUNK_ROWS": "0",
        "LIFERNEL_CP_OWNED_DIFFUSION_PAIR": "0",
        "LIFERNEL_CP_DIFFUSION_QUERY_SHARD": "0",
    }
    missing = [f"{key}=1" for key, default in prerequisites.items()
               if environ.get(key, default) != "1"]
    if missing:
        raise ValueError("LIFERNEL_CP_SOURCE_TRUNK_PAIR=1 requires " + ", ".join(missing))


@contextmanager
def template_context(triangle_multiplicative, triangle_attention):
    calls = _TRUNK_CALLS.get()
    if calls is None:
        yield triangle_multiplicative, triangle_attention
        return

    # These settings reproduce the source arithmetic within the existing
    # row-owned Template call, including its smaller Pairformer stack.
    previous = {key: os.environ.get(key) for key in _TEMPLATE_SOURCE_ENV}
    os.environ.update(_TEMPLATE_SOURCE_ENV)
    try:
        yield "torch", "torch"
        calls["template"] += 1
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _owned_attention_residual(module, z, mask, spec, group, *, ending):
    from opendde_kernel._vendor.opendde_foldcp import pairformer

    if ending:
        columns = pairformer.pair_rows_to_columns(z, spec, group=group)
        end_rows = columns.transpose(-3, -2).contiguous()
        del columns
        if mask is not None:
            columns = pairformer.pair_rows_to_columns(mask.unsqueeze(-1), spec, group=group)
            mask = columns.squeeze(-1).transpose(-2, -1).contiguous()
            del columns
        update = pairformer._triangle_attention_start_local_forward(
            module, end_rows, mask, spec, group, triangle_attention="torch", chunk_size=32,
        )
        del end_rows, mask
        columns = pairformer.pair_rows_to_columns(update, spec, group=group)
        del update
        update = columns.transpose(-3, -2).contiguous()
        del columns
    else:
        update = pairformer._triangle_attention_start_local_forward(
            module, z, mask, spec, group, triangle_attention="torch", chunk_size=32,
        )
    update[spec.valid_rows:].zero_()
    return z + update


@contextmanager
def context(model, torch, *, include_msa=False):
    from . import opendde_bioir_pairformer as adapter

    blocks = tuple(getattr(getattr(model, "pairformer_stack", None), "blocks", ()))
    if not blocks:
        raise TypeError("source Main Pairformer arithmetic requires a populated pairformer_stack")
    if include_msa:
        msa_blocks = tuple(module.pair_stack for module in model.msa_module.modules()
                           if type(module).__name__ == "MSABlock")
        if not msa_blocks or any(block.c_s != 0 for block in msa_blocks):
            raise TypeError("source trunk arithmetic requires the MSA pair-only blocks")
        blocks += msa_blocks
    trimul_ids = frozenset(id(member) for block in blocks
                         for member in (block.tri_mul_out, block.tri_mul_in))
    directions = {id(member): ending for block in blocks
                  for member, ending in ((block.tri_att_start, False), (block.tri_att_end, True))}
    calls = {"starting": 0, "ending": 0}
    if include_msa:
        calls["template"] = 0
    original = adapter._bioir_training_triangle_attention_residual

    def attention(module, z, mask, spec, *, ending, fallback, policy,
                  triangle_attention, dispatch_observer=None, **options):
        identity = id(module)
        if identity not in directions:
            return original(
                module, z, mask, spec, ending=ending, fallback=fallback, policy=policy,
                triangle_attention=triangle_attention, dispatch_observer=dispatch_observer, **options,
            )
        group = options["group"]
        if (directions[identity] != ending or options["training"] or module.training
                or torch.is_grad_enabled() or not z.is_cuda or z.dtype != torch.bfloat16
                or z.ndim != 3 or group is None or torch.distributed.get_world_size(group) < 2):
            raise RuntimeError("source triangle attention requires row-sharded CUDA BF16 inference")
        if mask is None and options.get("full_mask") is not None:
            mask = options["full_mask"].narrow(0, spec.row_start, spec.valid_rows)
            if spec.valid_rows != spec.local_size:
                mask = torch.nn.functional.pad(mask, (0, 0, 0, spec.local_size - spec.valid_rows))
        result = _owned_attention_residual(module, z, mask, spec, group, ending=ending)
        calls["ending" if ending else "starting"] += 1
        if dispatch_observer is not None:
            dispatch_observer("fallback")
        return result

    adapter._bioir_training_triangle_attention_residual = attention
    token = _TRUNK_CALLS.set(calls if include_msa else None)
    try:
        yield trimul_ids, calls
    finally:
        _TRUNK_CALLS.reset(token)
        if adapter._bioir_training_triangle_attention_residual is not attention:
            raise RuntimeError("source triangle attention scope ownership changed")
        adapter._bioir_training_triangle_attention_residual = original
