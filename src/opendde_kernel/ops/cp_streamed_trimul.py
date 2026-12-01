"""Channel-wave CP TriMul: bound overlapping projection/transport buffers.

Arithmetic and actual-N contractions reuse the qualified source-rounding
members. Channel waves change storage/communication, not reduction length.
"""
import torch
import torch.distributed as dist
import triton
from opendde_kernel._vendor.fpf_trimul import kernels as k


def streamed_channel_cp(rows,mask,weights,cfg,execution,outgoing,*,width=32,
                        source_math=False,norm_in=None,norm_out=None,
                        canonical_contraction=False,actual_n_view_contraction=False,
                        source_layout_copy=False,layout_copy_stats=None):
    from .cp_channel_trimul import norm_rows,_project_compact,contract_owned_planes,finish_compact
    shard,group=execution.shard_spec,execution.process_group
    n,count,c=shard.global_size,shard.local_size,rows.shape[-1]
    p=shard.world_size;cc=(c+p-1)//p
    rp,npad=k.plane_xs(shard.padded_local_size,16),k.plane_xs(n,16)
    ca=cfg['A']
    # Every wave must fill whole projection tiles; padding channels stay zero.
    if width<1 or (4*width)%ca['BN'] or cfg['A'].get('v')!=14 or cfg['C'].get('v')!=9 or cfg.get('fp8'):
        raise ValueError('unsupported streamed projection geometry')
    if source_math and not callable(norm_in):raise ValueError('source normalization required')
    norm=norm_in(rows).reshape(count*n,c) if source_math else norm_rows(rows,weights,cfg)
    if norm.dtype!=rows.dtype or not norm.is_contiguous():raise ValueError('normalization layout changed')
    packed=k._wPG(weights).view(2,c,2,c)
    local=torch.zeros(c,rp,npad,device=rows.device,dtype=rows.dtype)
    tiles=triton.cdiv(n,ca['BM']);flat=count*tiles>65535
    for first in range(0,cc,width):
        # Destinations select different channel intervals, all with equal padded
        # wave extent so NCCL sees identical message sizes on every rank.
        selected=packed.new_zeros((p,2,width,2,c))
        for destination in range(p):
            begin=destination*cc+first;valid=max(0,min(width,cc-first,c-begin))
            if valid:selected[destination,:,:valid].copy_(packed[:,begin:begin+valid])
        selected=selected.reshape(p*4*width,c)
        send=torch.zeros(p,2,width,rp,npad,device=rows.device,dtype=rows.dtype)
        channels=(p*4*width)//ca['BN']
        grid=(channels*count*tiles,) if flat else (channels,count*tiles)
        _project_compact[grid](norm,selected,mask,send,n,npad,rp,tiles,
            C=c,SOURCE_ROUND=source_math,BM=ca['BM'],BN=ca['BN'],BK=ca['BK'],
            CHANNEL_TILES=channels,FLAT_GRID=flat,num_warps=ca['num_warps'],num_stages=ca['num_stages'])
        del selected
        received=torch.empty_like(send)
        dist.all_to_all_single(received,send,group=group)
        del send
        operands=torch.zeros(2,width,npad,npad,device=rows.device,dtype=rows.dtype)
        for origin in range(p):
            peer=shard.for_peer(origin)
            if peer.local_size:operands[:,:,peer.start:peer.stop].copy_(received[origin,:,:,:peer.local_size])
        del received
        contracted=contract_owned_planes(operands,outgoing,n,canonical=canonical_contraction,
            actual_n_view=actual_n_view_contraction)
        del operands
        send=torch.zeros(p,width,rp,npad,device=rows.device,dtype=rows.dtype)
        for destination in range(p):
            peer=shard.for_peer(destination)
            if peer.local_size:send[destination,:,:peer.local_size].copy_(contracted[:,peer.start:peer.stop])
        del contracted
        received=torch.empty_like(send)
        dist.all_to_all_single(received,send,group=group)
        del send
        for origin in range(p):
            begin=origin*cc+first;valid=max(0,min(width,cc-first,c-begin))
            if valid:local[begin:begin+valid].copy_(received[origin,:valid])
        del received
    local_rpad=k.plane_xs(count,16)
    if local_rpad!=rp:local=local[:,:local_rpad].contiguous()
    return finish_compact(rows,norm,local,weights,cfg,source_math=source_math,norm_out=norm_out,
        source_layout_copy=source_layout_copy,layout_copy_stats=layout_copy_stats)
