"""Explicit row ownership for the conditioned diffusion pair cache.

Only bounded atom-window values are reduced; this module never reconstructs a
full pair tensor. The Tensor is ordinary local storage, not a proxy that may
silently materialize global data. Unsupported consumers fail closed.
"""
from dataclasses import dataclass
import hashlib
import inspect
import os
import textwrap

ATTRIBUTE = '_lifernel_owned_pair_rows_v1'


def padded_cp_has_empty_rank(n_token: int, cp_size: int) -> bool:
    """Return whether equal-width ceil sharding gives a rank no real rows."""

    if cp_size <= 1:
        return False
    tile = (int(n_token) + int(cp_size) - 1) // int(cp_size)
    return (int(cp_size) - 1) * tile >= int(n_token)


@dataclass(frozen=True)
class PairRows:
    n: int
    start: int
    length: int
    rank: int
    size: int
    group: object


def selected():
    value=os.environ.get('LIFERNEL_CP_OWNED_DIFFUSION_PAIR','0')
    if value not in ('0','1'):
        raise ValueError('owned diffusion pair must be 0 or 1')
    if value == '1' and os.environ.get('LIFERNEL_CP_DIFFUSION_QUERY_SHARD','0') != '1':
        raise ValueError('owned diffusion pair requires query-row token attention')
    return value == '1'


def ownership(pair):
    return getattr(pair, ATTRIBUTE, None)


def mark(pair, spec):
    if pair.ndim != 3 or tuple(pair.shape[:2]) != (spec.length,spec.n):
        raise ValueError('invalid row-owned pair geometry')
    setattr(pair, ATTRIBUTE, spec)
    return pair


def gather_atom_window(pair, idx_q, idx_k):
    """Exactly one rank owns each query value, summed in a bounded window."""
    import torch
    import torch.distributed as dist
    spec=ownership(pair)
    if spec is None:
        raise ValueError('atom window requires explicit pair ownership')
    if torch.is_grad_enabled() or pair.requires_grad:
        raise ValueError('owned pair gather is inference only')
    if idx_q.ndim != 2 or idx_k.ndim != 2 or idx_q.shape[0] != idx_k.shape[0]:
        raise ValueError('atom window index geometry changed')
    q,k=idx_q.long(),idx_k.long()
    # Advanced indexing admits negative indices; preserve that behavior rather
    # than silently dropping queries owned by the last rank.
    torch._assert_async(((q>=-spec.n)&(q<spec.n)).all(),'atom query index outside global pair')
    torch._assert_async(((k>=-spec.n)&(k<spec.n)).all(),'atom key index outside global pair')
    q=torch.where(q<0,q+spec.n,q)
    k=torch.where(k<0,k+spec.n,k)
    valid=(q>=spec.start)&(q<spec.start+spec.length)
    if spec.length:
        local_q=(q-spec.start).clamp(0,spec.length-1)
        values=pair[local_q.unsqueeze(-1),k.unsqueeze(1),:]
        values=values.masked_fill(~valid[...,None,None],0)
    else:
        values=pair.new_zeros((*q.shape,k.shape[-1],pair.shape[-1]))
    dist.all_reduce(values,op=dist.ReduceOp.SUM,group=spec.group)
    return values


def install_atom_gather(encoder_class):
    """Replace only the pinned inference method's gather, not global aliases."""
    original=encoder_class._add_token_pair_context_to_atom_pair
    source=textwrap.dedent(inspect.getsource(original))
    expected='71a846dcf05eafe937d7877d8b226e5f276f2ebf3f7bf93ef09335e0618dd481'
    if hashlib.sha256(source.encode()).hexdigest()!=expected:
        raise ValueError('unreviewed atom pair context consumer')
    ordinary=original.__globals__['gather_pair_embedding_in_dense_trunk']
    def gather(x,idx_q,idx_k):
        return (ordinary(x,idx_q,idx_k) if ownership(x) is None
                else gather_atom_window(x,idx_q,idx_k))
    namespace=dict(original.__globals__,gather_pair_embedding_in_dense_trunk=gather)
    exec(compile(source,'<cp-owned-atom-window>','exec'),namespace)
    candidate=namespace[original.__name__]
    encoder_class._add_token_pair_context_to_atom_pair=candidate
    def restore():
        if encoder_class._add_token_pair_context_to_atom_pair is not candidate:
            raise RuntimeError('atom pair gather ownership changed')
        encoder_class._add_token_pair_context_to_atom_pair=original
    return restore
