"""Portable source-arithmetic TriMul on row/channel ownership, arbitrary C/H.

Only rank-owned rows are normalized/projected. Independent hidden channels
are redistributed for complete actual-N contraction, then returned to rows.
No rank reconstructs the complete input feature matrix.
"""


def source_triangle_rows(module,z_local,mask_local,spec,group,*,rows=32):
    import torch
    import torch.distributed as dist
    if torch.is_grad_enabled() or module.training or z_local.requires_grad or rows<1:
        raise ValueError('source row TriMul is inference only')
    size=dist.get_world_size(group)
    n,tile,valid=spec.original_size,spec.local_size,spec.valid_rows
    hidden=module.c_hidden;cc=(hidden+size-1)//size
    if z_local.ndim!=3 or tuple(z_local.shape[:2])!=(tile,n) or valid<1:
        raise ValueError('source row TriMul ownership geometry changed')
    normalized=module.layer_norm_in(z_local[:valid])
    send=z_local.new_zeros((size,2,cc,tile,n))
    for first in range(0,valid,rows):
        end=min(first+rows,valid);x=normalized[first:end]
        mask=mask_local[first:end].unsqueeze(-1) if mask_local is not None else 1
        a=(mask*module.sigmoid(module.linear_a_g(x)))*module.linear_a_p(x)
        b=(mask*module.sigmoid(module.linear_b_g(x)))*module.linear_b_p(x)
        for owner in range(size):
            start=owner*cc;width=max(0,min(cc,hidden-start))
            if width:
                send[owner,0,:width,first:end].copy_(a[...,start:start+width].permute(2,0,1))
                send[owner,1,:width,first:end].copy_(b[...,start:start+width].permute(2,0,1))
        del a,b,x
    received=torch.empty_like(send)
    dist.all_to_all_single(received,send,group=group);del send
    operands=z_local.new_zeros((2,cc,n,n))
    for origin in range(size):
        start=origin*tile;length=max(0,min(tile,n-start))
        if length:operands[:,:,start:start+length].copy_(received[origin,:,:,:length])
    del received
    product=z_local.new_empty((cc,n,n))
    for first in range(0,cc,4):
        a=operands[0,first:first+4];b=operands[1,first:first+4]
        if module._outgoing:b=b.transpose(-1,-2)
        else:a=a.transpose(-1,-2)
        value=torch.matmul(a.contiguous(),b.contiguous())
        product[first:first+4].copy_(value)
        del a,b,value
    del operands
    send=z_local.new_zeros((size,cc,tile,n))
    for owner in range(size):
        start=owner*tile;length=max(0,min(tile,n-start))
        if length:send[owner,:,:length].copy_(product[:,start:start+length])
    del product
    received=torch.empty_like(send)
    dist.all_to_all_single(received,send,group=group);del send
    local=received.view(size*cc,tile,n)[:hidden]
    result=torch.zeros_like(z_local)
    for first in range(0,valid,rows):
        end=min(first+rows,valid)
        value=module.layer_norm_out(local[:,first:end].permute(1,2,0))
        value=module.linear_z(value)
        gate=module.sigmoid(module.linear_g(normalized[first:end]))
        result[first:end].copy_(z_local[first:end]+value*gate)
    return result
