"""Inference row-to-channel projection exchange without replicated pair input.

The caller keeps the existing complete-N contraction and output transform.
Only independent row normalization/projection ownership changes. This member
is experimental and opt-in until full-model numerical/capacity verification.
"""
import os


def normalize_input(pair,module,value):
    """Keep a borrowed residual intact; stage independent normalized rows."""
    import torch
    minimum=int(os.environ.get('LIFERNEL_CP_HOST_TRIMUL_NORM_MIN_BYTES',str(1024**3)))
    if minimum<0:raise ValueError('host TriMul norm threshold must be nonnegative')
    if (os.environ.get('LIFERNEL_CP_STREAM_HOST_PRODUCT_OUTPUT','0')!='1'
            or value.numel()*value.element_size()<minimum):
        return pair._large_tensor_safe_layer_norm(module.layer_norm_in,value,reuse_input=False)
    assert not torch.is_grad_enabled() and not module.training and value.is_cuda
    budget=int(os.environ.get('FOLDCP_LAYERNORM_MAX_CHUNK_BYTES',str(64*1024**2)))
    if budget<=0:raise ValueError('host TriMul norm budget must be positive')
    flat=value.reshape(-1,value.shape[-1]);output=None
    chunk=max(1,budget//max(1,value.shape[-1]*value.element_size()))
    for first in range(0,flat.shape[0],chunk):
        tile=module.layer_norm_in(flat[first:first+chunk])
        if output is None:output=torch.empty(flat.shape,device='cpu',dtype=tile.dtype)
        output[first:first+chunk].copy_(tile)
        del tile
    if output is None:output=torch.empty_like(value,device='cpu').reshape(flat.shape)
    result=output.reshape_as(value)
    # The residual already stays live for the final addition. Recompute its
    # independent normalization tiles on CUDA rather than retransferring this
    # host cache once per destination and channel wave. The CPU cache retains
    # the established normalized dtype/shape contract and is an exact fallback.
    result._cp_norm_source=value
    result._cp_norm_module=module.layer_norm_in
    return result


def admitted(pair, module, value, mask, spec, group):
    import torch
    if os.environ.get('LIFERNEL_CP_STREAM_TRIMUL_PROJECTION', '0') != '1':
        return False
    if (module.training or torch.is_grad_enabled() or value.requires_grad
            or value.ndim != 3 or not value.is_cuda
            or os.environ.get('FOLDCP_VERIFY_CHANNEL_SHARDED_TRI_MUL', '0') == '1'
            or os.environ.get('FOLDCP_FAST_BF16_CHANNEL_PROJECTION', '0') == '1'
            or os.environ.get('FOLDCP_FUSE_EXACT_CHANNEL_PROJECTION', '1') != '1'
            or group is None or mask is None):
        return False
    dist = torch.distributed
    if dist.get_world_size(group) <= 1:
        return False
    # Match the parent's trivial-global-mask fused projection arithmetic.
    # Padded rows are not members of the global tensor and must be excluded.
    local_ok = bool(torch.all(mask[:spec.valid_rows] == 1))
    flag = torch.tensor(int(local_ok), device=value.device, dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def projection(pair, module, normalized, spec, group, *, a, local_offset, count):
    """Send each row owner's projected slabs to the complete-channel owner."""
    import torch
    dist = torch.distributed
    world = dist.get_world_size(group)
    n = spec.original_size
    local_channels = (module.c_hidden + world - 1)//world
    linear_g = module.linear_a_g if a else module.linear_b_g
    linear_p = module.linear_a_p if a else module.linear_b_p
    send = None
    for owner in range(world):
        start = owner*local_channels + local_offset
        if normalized.device.type=='cpu':
            # Same CUDA GEMMs and gated product, bounded over independent rows.
            budget=int(os.environ.get('FOLDCP_LAYERNORM_MAX_CHUNK_BYTES',str(64*1024**2)))
            if budget<=0:raise ValueError('host projection budget must be positive')
            chunk=max(1,budget//max(1,normalized.shape[1]*normalized.shape[2]*normalized.element_size()))
            piece=None
            for first in range(0,normalized.shape[0],chunk):
                if hasattr(normalized,'_cp_norm_source'):
                    source=normalized._cp_norm_source[first:first+chunk]
                    tile=normalized._cp_norm_module(source.reshape(-1,source.shape[-1])).reshape_as(source)
                    tile=tile.to(dtype=normalized.dtype)
                else:
                    tile=normalized[first:first+chunk].to(device=linear_g.weight.device)
                logits=pair._linear_output_channel_slice(linear_g,tile,start=start,count=count)
                values=pair._linear_output_channel_slice(linear_p,tile,start=start,count=count)
                projected=pair._GatedProductChannelMajor.apply(logits,values,False)
                if piece is None:piece=projected.new_empty((count,normalized.shape[0],n))
                piece[:,first:first+tile.shape[0]].copy_(projected)
                del tile,logits,values,projected
            if piece is None:piece=torch.empty((count,0,n),device=linear_g.weight.device,dtype=torch.float32)
        else:
            logits = pair._linear_output_channel_slice(linear_g, normalized, start=start, count=count)
            values = pair._linear_output_channel_slice(linear_p, normalized, start=start, count=count)
            piece = pair._GatedProductChannelMajor.apply(logits, values, False)
            del logits,values
        # Same sigmoid, FP32 product and layout kernel as the original owned
        # projection. Transpose only after canonical global rows are assembled.
        if send is None:
            send = piece.new_empty((world, *piece.shape))
        send[owner].copy_(piece)
        del piece
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    del send
    matrix = received.permute(1,0,2,3).reshape(count, world*spec.local_size, n)
    matrix = matrix[:, :n].contiguous()
    if module._outgoing != a:
        matrix = matrix.transpose(-1,-2).contiguous()
    return matrix
