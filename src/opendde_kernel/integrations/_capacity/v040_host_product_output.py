"""Bounded output transform for an already CPU-staged contraction.

Keep the complete contraction off GPU and stream its independent output rows.
No changed contraction, accumulation dtype, residual, or mask semantics.
This separate opt-in requires its own component and model qualification.
"""
import os

STATS=dict(calls=0,chunks=0,max_tile_bytes=0,output_bytes=0)

def requested():
    value=os.environ.get('LIFERNEL_CP_STREAM_HOST_PRODUCT_OUTPUT','0')
    if value not in ('0','1'):raise ValueError('host product output flag must be 0 or 1')
    return value=='1'

def finish(pair,module,product,z_local,spec):
    import torch
    assert requested() and product.device.type=='cpu' and product.ndim==3
    assert not torch.is_grad_enabled() and not module.training
    channels=int(module.c_hidden);output_channels=int(module.linear_z.weight.shape[0])
    rows,columns=product.shape[-2:]
    assert z_local.shape[-3:-1]==(rows,columns)
    assert output_channels==z_local.shape[-1]
    flat=product[:channels].permute(1,2,0).reshape(-1,channels)
    source=z_local.reshape(-1,z_local.shape[-1])
    output=torch.empty((rows,columns,output_channels),device=z_local.device,dtype=product.dtype)
    target=output.view(-1,output_channels)
    budget=int(os.environ.get('FOLDCP_OUTPUT_PROJECTION_CHUNK_BYTES',str(64*1024**2)))
    if budget<=0:raise ValueError('host product output chunk budget must be positive')
    chunk=max(1,budget//max(1,channels*product.element_size()))
    for first in range(0,flat.shape[0],chunk):
        stop=min(flat.shape[0],first+chunk)
        tile=flat[first:stop].to(device=z_local.device)
        normalized=pair._large_tensor_safe_layer_norm(module.layer_norm_out,tile,reuse_input=True)
        gate_input=pair._large_tensor_safe_layer_norm(module.layer_norm_in,source[first:stop],reuse_input=False)
        gate=module.linear_g(gate_input).sigmoid()
        result=module.linear_z(normalized)
        result.mul_(gate)
        target[first:stop].copy_(result)
        STATS['chunks']+=1
        STATS['max_tile_bytes']=max(STATS['max_tile_bytes'],tile.numel()*tile.element_size())
        del tile,normalized,gate_input,gate,result
    if spec.valid_rows<spec.local_size:output[spec.valid_rows:].zero_()
    STATS['calls']+=1;STATS['output_bytes']+=output.numel()*output.element_size()
    return output
