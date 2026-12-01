"""Exact owned-outer-row transpose with bounded peer staging.

Input and output are both [local,N,...]; the global pair axes are swapped.
No full packed-send or receive tensor, and no full post-exchange transpose.
"""
import math
STATS=dict(calls=0,max_tile_bytes=0)

def exchange(value,execution,*,budget,device=None,output_rows=None):
    import torch
    import torch.distributed as dist
    if budget<=0 or torch.is_grad_enabled():raise ValueError('bounded transpose requires positive budget and no grad')
    shard=execution.shard_spec;group=execution.process_group
    assert tuple(value.shape[:2])==(shard.local_size,shard.global_size)
    tile=shard.padded_local_size;tail=tuple(value.shape[2:])
    unit=max(1,tile*math.prod(tail)*value.element_size())
    chunk=max(1,min(tile,budget//unit))
    target=value.device if device is None else torch.device(device)
    if target!=value.device and value.device.type!='cpu':
        raise ValueError('only explicit CPU staging may change exchange device')
    count=shard.local_size if output_rows is None else output_rows
    if not isinstance(count,int) or not shard.local_size<=count<=shard.padded_local_size:
        raise ValueError('transpose output rows must preserve the valid shard')
    result=torch.empty((count,shard.global_size,*tail),dtype=value.dtype,device=target)
    result[shard.local_size:].zero_()
    valid_result=result[:shard.local_size]
    rank=dist.get_rank(group);world=dist.get_world_size(group)
    resolver=getattr(dist,'get_global_rank',None)
    def peer(index):return index if resolver is None else resolver(group,index)
    for shift in range(world):
        destination=(rank+shift)%world;origin=(rank-shift)%world
        dst,src=shard.for_peer(destination),shard.for_peer(origin)
        for first in range(0,tile,chunk):
            count=min(chunk,tile-first)
            sending=result.new_zeros((count,tile,*tail))
            valid=max(0,min(count,shard.local_size-first))
            if valid and dst.local_size:
                sending[:valid,:dst.local_size].copy_(value[first:first+valid,dst.start:dst.stop])
            if shift==0:receiving=sending
            else:
                receiving=torch.empty_like(sending)
                works=dist.batch_isend_irecv([
                    dist.P2POp(dist.isend,sending,peer(destination),group,shift),
                    dist.P2POp(dist.irecv,receiving,peer(origin),group,shift)])
                for work in works:work.wait()
                del works,work
            valid=max(0,min(count,src.local_size-first))
            if valid and shard.local_size:
                valid_result[:,src.start+first:src.start+first+valid].copy_(receiving[:valid,:shard.local_size].transpose(0,1))
            STATS['max_tile_bytes']=max(STATS['max_tile_bytes'],sending.numel()*sending.element_size())
            del sending,receiving
    STATS['calls']+=1
    return result
