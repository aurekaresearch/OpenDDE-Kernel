"""Copy an already host-staged contraction directly into GPU row ownership.

No arithmetic or dtype conversion. The old path uploaded the complete channel
product, then allocated an equally large row product. This opt-in keeps the
existing CPU staging but uploads only bounded channel/row tiles.
"""
import os

STATS = dict(calls=0,host_input_bytes=0,h2d_bytes=0,max_gpu_tile_bytes=0)

def report():return dict(STATS,scope='copy_only_existing_host_staging_not_extra_compute')

def admitted(device, value, *, owned):
    import torch
    return (os.environ.get('LIFERNEL_CP_STREAM_HOST_PRODUCT_ROWS','0')=='1'
            and owned and value.ndim==3 and value.device.type=='cpu'
            and not value.requires_grad and not torch.is_grad_enabled()
            and device.type=='cuda' and device.index==torch.cuda.current_device()
            and not torch.cuda.is_current_stream_capturing())

def redistribute(pair, value, *, channels, spec, group):
    import torch
    dist=torch.distributed;world=dist.get_world_size(group);rank=dist.get_rank(group)
    assert value.ndim==3 and value.device.type=='cpu' and not torch.is_grad_enabled()
    assert world>1 and value.shape[-2] in (spec.original_size,spec.padded_size)
    device=torch.device('cuda',torch.cuda.current_device())
    local_channels=value.shape[-3];rows=spec.local_size;columns=value.shape[-1]
    budget=int(os.environ.get('FOLDCP_ROW_REDISTRIBUTION_CHUNK_BYTES','0')) or 64*1024**2
    if budget<0:raise ValueError('row redistribution chunk bytes must be nonnegative')
    plane_bytes=rows*columns*value.element_size()
    chunk=max(1,min(local_channels,budget//max(1,plane_bytes)))
    host_output=os.environ.get('LIFERNEL_CP_STREAM_HOST_PRODUCT_OUTPUT','0')=='1'
    output=torch.empty((world*local_channels,rows,columns),dtype=value.dtype,device='cpu' if host_output else device)
    resolver=getattr(dist,'get_global_rank',None)
    def peer(index):return index if resolver is None else resolver(group,index)
    copied=0;largest=0
    for shift in range(world):
        destination=(rank+shift)%world;source=(rank-shift)%world
        start=destination*rows;valid=max(0,min(rows,value.shape[-2]-start))
        for first in range(0,local_channels,chunk):
            count=min(chunk,local_channels-first)
            if valid==rows:
                host=value.narrow(-3,first,count).narrow(-2,start,rows).contiguous()
            else:
                host=torch.zeros((count,rows,columns),dtype=value.dtype,device='cpu')
                if valid:host[:,:valid].copy_(value.narrow(-3,first,count).narrow(-2,start,valid))
            sending=host.to(device=device);del host
            destination_view=output.narrow(-3,source*local_channels+first,count)
            receiving=torch.empty_like(sending) if host_output else destination_view
            copied+=sending.numel()*sending.element_size();largest=max(largest,sending.numel()*sending.element_size())
            if shift==0:
                receiving.copy_(sending)
            else:
                works=dist.batch_isend_irecv([
                    dist.P2POp(dist.isend,sending,peer(destination),group,shift),
                    dist.P2POp(dist.irecv,receiving,peer(source),group,shift)])
                for work in works:work.wait()
                del works,work
            if host_output:destination_view.copy_(receiving.to(device='cpu'))
            del sending,receiving,destination_view
    STATS['calls']+=1;STATS['host_input_bytes']+=value.numel()*value.element_size()
    STATS['h2d_bytes']+=copied;STATS['max_gpu_tile_bytes']=max(STATS['max_gpu_tile_bytes'],largest)
    return pair._PendingContractionRowRedistribution(output,None,channels)
