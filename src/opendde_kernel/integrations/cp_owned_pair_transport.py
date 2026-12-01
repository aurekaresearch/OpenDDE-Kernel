"""Bounded transports between residue-row and structural-row ownership.

All ranks visit the same source stripes. Destinations may request different
parent rows: reducing different requests as if they were equal would be wrong.
No rank reconstructs the full residue feature tensor on its GPU.
"""
from .cp_owned_pair_cache import ownership, mark


def parent_rows(pair, parent, target, *, rows=32):
    import torch
    import torch.distributed as dist
    source=ownership(pair)
    if source is None or rows<1 or pair.requires_grad or torch.is_grad_enabled():
        raise ValueError('parent transport requires inference row ownership')
    if (source.size,source.rank,source.group)!=(target.size,target.rank,target.group):
        raise ValueError('parent transport groups differ')
    if parent.ndim!=1 or parent.numel()!=target.n or target.length<0:
        raise ValueError('parent transport geometry changed')
    parent=parent.to(device=pair.device,dtype=torch.long)
    torch._assert_async(((parent>=0)&(parent<source.n)).all(),'invalid residue parent')
    queries=parent[target.start:target.start+target.length]
    output=pair.new_empty((target.length,target.n,pair.shape[-1]))
    tile=(source.n+source.size-1)//source.size
    for owner in range(source.size):
        first=owner*tile;length=max(0,min(tile,source.n-first))
        global_rank=dist.get_global_rank(source.group,owner) if source.group is not None else owner
        for offset in range(0,length,rows):
            count=min(rows,length-offset)
            if source.rank==owner:
                stripe=pair[offset:offset+count].contiguous()
            else:
                stripe=pair.new_empty((count,source.n,pair.shape[-1]))
            dist.broadcast(stripe,src=global_rank,group=source.group)
            selected=(queries>=first+offset)&(queries<first+offset+count)
            positions=torch.nonzero(selected,as_tuple=False).flatten()
            # Empty local requests still take part in every broadcast.
            output[positions]=stripe[queries[positions]-first-offset][:,parent]
    return mark(output,target)


def transpose_rows(pair, *, rows=32):
    """Transpose the two pair axes while retaining the destination's row slab."""
    import torch
    import torch.distributed as dist
    spec=ownership(pair)
    if spec is None or rows<1 or pair.requires_grad or torch.is_grad_enabled():
        raise ValueError('pair transpose requires inference row ownership')
    output=torch.empty_like(pair)
    tile=(spec.n+spec.size-1)//spec.size
    for owner in range(spec.size):
        first=owner*tile;length=max(0,min(tile,spec.n-first))
        global_rank=dist.get_global_rank(spec.group,owner) if spec.group is not None else owner
        for offset in range(0,length,rows):
            count=min(rows,length-offset)
            # Destination column ranges differ. Broadcast each source stripe
            # in its complete key extent, then select this rank's columns.
            if spec.rank==owner:
                stripe=pair[offset:offset+count].contiguous()
            else:
                stripe=pair.new_empty((count,spec.n,pair.shape[-1]))
            dist.broadcast(stripe,src=global_rank,group=spec.group)
            output[:,first+offset:first+offset+count].copy_(
                stripe[:,spec.start:spec.start+spec.length].transpose(0,1))
    return mark(output,spec)
