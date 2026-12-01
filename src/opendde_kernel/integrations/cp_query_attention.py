"""Inference query-row ownership with linear-size attention-output collectives.

The original BioIR attention backend performs each owned query against all
keys. No full pair-bias gather or layout copy is performed here. All CP ranks
must process the same complete sample batch; sample-axis sharding is excluded.
"""
from contextlib import contextmanager
from types import MethodType


def query_sharded_attention(original, q, k, v, biases, metadata, buffers, owner):
    torch = owner.torch
    if torch.is_grad_enabled() or metadata is not None:
        raise RuntimeError('query-sharded token attention requires global inference attention')
    if q.ndim < 3 or q.shape[-2] != owner.n or k.shape[-2] != owner.n or v.shape[-2] != owner.n:
        raise ValueError('query-sharded token attention sequence contract changed')
    if not biases or biases[-1].shape[-2:] != (owner.length, owner.columns):
        raise ValueError('query-sharded token bias is not row owned')
    heads = owner.heads
    if q.shape[-1] % heads:
        raise ValueError('attention width is not divisible by heads')
    head_dim = q.shape[-1] // heads
    batch = 1
    for dim in q.shape[:-2]:
        batch *= dim
    if owner.length:
        local_q = q.narrow(-2, owner.start, owner.length).contiguous()
        # Do not pass a reusable full-query output buffer to a local-query core.
        local = original(local_q, k, v, biases, metadata, None)
        local = local.reshape(batch, owner.length, heads, head_dim)
        rows = local.transpose(0, 1).contiguous()
    else:
        rows = q.new_empty((0, batch, heads, head_dim))
    padded = rows.new_zeros((owner.tile, batch, heads, head_dim))
    padded[:owner.length].copy_(rows)
    gathered = rows.new_empty((owner.size*owner.tile, batch, heads, head_dim))
    owner.dist.all_gather_into_tensor(gathered, padded, group=owner.group)
    result = gathered[:owner.n].transpose(0, 1).contiguous()
    owner.query_calls += 1
    owner.query_output_gather_bytes = max(owner.query_output_gather_bytes,
        gathered.numel()*gathered.element_size())
    return result


@contextmanager
def query_attention_context(transformer, owner):
    if getattr(owner, '_query_context_active', False):
        raise RuntimeError('query attention context must not nest')
    saved = []
    owner._query_context_active = True
    try:
        for layer in transformer.layers:
            attention = layer.pair_bias_attn
            original = attention._backend_attention
            had_instance = '_backend_attention' in attention.__dict__
            prior = attention.__dict__.get('_backend_attention')
            def invoke(self, q, k, v, biases, attn_metadata, buffers, _original=original):
                return query_sharded_attention(_original, q, k, v, biases, attn_metadata, buffers, owner)
            attention._backend_attention = MethodType(invoke, attention)
            saved.append((attention, had_instance, prior))
        yield
    finally:
        for attention, had_instance, prior in reversed(saved):
            if had_instance:
                attention._backend_attention = prior
            else:
                attention.__dict__.pop('_backend_attention', None)
        owner._query_context_active = False
