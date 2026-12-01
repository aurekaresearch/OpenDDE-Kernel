"""Opt-in outer-row projection streaming for inference Ring attention.

Keep the complete key axis and existing Ring core, gate and output projection.
Only row-independent normalization and linear materialization are bounded.
"""
import os
import math


def projection_rows(x,*,shape=None):
    """Bound materialization for the explicitly selected owned-row candidate.

    Explicit 0 retains the historical control. No GPU-model or fixture dispatch;
    the automatic limit depends only on actual local shape and storage dtype.
    """
    explicit=os.environ.get('LIFERNEL_CP_RING_PROJECTION_ROWS')
    if explicit is not None:
        rows=int(explicit)
        if rows<0:raise ValueError('LIFERNEL_CP_RING_PROJECTION_ROWS must be nonnegative')
        return rows
    shape=x.shape if shape is None else shape
    if (os.environ.get('LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY','0')!='1'
            or math.prod(shape)*x.element_size()<2*1024**3):return 0
    row_bytes=shape[1]*shape[2]*x.element_size()
    rows=min(256,max(1,(512*1024**2)//max(1,row_bytes)))
    return rows//16*16 if rows>=16 else rows


def owned_exchange_budget(value,execution):
    """Same decision on every ragged peer; bound private all-to-all packing."""
    shard=execution.shard_spec
    size=shard.global_size*shard.padded_local_size*math.prod(value.shape[2:])*value.element_size()
    if os.environ.get('LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY','0')=='1' and size>=2*1024**3:
        return 256*1024**2
    return 0


def update(x, mask, weights, execution, *, rows, eps, core, mask_is_left_aligned):
    import torch
    from opendde_kernel.reference.triangle_multiplication import _layer_norm, _linear
    from opendde_kernel.backends.bioir import fused_gated_linear

    if rows < 1 or torch.is_grad_enabled():
        raise ValueError('streamed Ring projection requires positive rows and no grad')
    heads = int(weights.triangle_bias_weight.shape[0])
    projected = int(weights.q_weight.shape[0])
    hidden = projected//heads
    bias = None
    # This source has one small projected channel per head, not a complete
    # Q/K/V-width plane. Preserve all global query rows for bias rotation.
    for begin in range(0,x.shape[0],rows):
        end = min(begin+rows,x.shape[0])
        normalized = _layer_norm(x[begin:end],weights.norm_weight,weights.norm_bias,eps)
        part = _linear(normalized,weights.triangle_bias_weight)
        if bias is None:
            bias = part.new_empty((1,heads,x.shape[0],x.shape[1]))
        bias[:,:,begin:end].copy_(part.permute(2,0,1).unsqueeze(0))
        del normalized,part

    output = None
    two_pass = os.environ.get('LIFERNEL_INFERENCE_FORWARD_ENGINE','bioir').strip().lower()=='two-pass'
    for begin in range(0,x.shape[0],rows):
        end = min(begin+rows,x.shape[0])
        normalized = _layer_norm(x[begin:end],weights.norm_weight,weights.norm_bias,eps)
        def project(weight):
            value = _linear(normalized,weight)
            return value.view(*value.shape[:-1],heads,hidden).unsqueeze(0)
        query,key,value = project(weights.q_weight),project(weights.k_weight),project(weights.v_weight)
        result = core(query,key,value,mask[begin:end].unsqueeze(0),bias,execution,
            mask_is_left_aligned=mask_is_left_aligned,inputs_are_bioir_canonical=True,
            preserve_pair_bias=True)
        del query,key,value
        block = result.output.squeeze(0).reshape(end-begin,x.shape[1],projected)
        if two_pass:
            gate = _linear(normalized,weights.gate_weight)
            gate.sigmoid_()
            block.mul_(gate)
            del gate
        else:
            block = fused_gated_linear(normalized,weights.gate_weight,block)
        block = _linear(block,weights.output_weight)
        if output is None:
            output = block.new_empty((x.shape[0],*block.shape[1:]))
        output[begin:end].copy_(block)
        del block,result,normalized
    if output is None:
        raise ValueError('streamed Ring update requires nonempty outer rows')
    return output
