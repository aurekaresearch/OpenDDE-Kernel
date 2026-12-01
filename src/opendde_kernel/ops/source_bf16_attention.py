"""Opt-in bounded-workspace attention with the consumer's BF16 rounding order.

This compatibility member uses public PyTorch operations. It keeps the BF16
Q scaling, QK output, two separate bias additions, softmax output and PV output
boundaries. It is an inference diagnostic candidate, not a speed qualification.
"""
import math
import os
import torch

STATS = {"calls": 0, "outer_chunks": 0, "template_calls": 0, "template_installed": 0,
         "warp_softmax_calls": 0, "warp_softmax_fallbacks": 0}


def projected_attention(query, key, value, mask, pair_bias, *, outer_chunk=256):
    if torch.is_grad_enabled():
        raise ValueError("source BF16 attention requires no_grad")
    if query.ndim not in (4, 5) or query.dtype is not torch.bfloat16:
        raise ValueError("source BF16 attention requires [B,I,H,S,D] or [I,H,S,D] BF16")
    if key.shape != query.shape or value.shape != query.shape:
        raise ValueError("source BF16 attention requires matching Q/K/V")
    if any(x.dtype is not query.dtype or x.device != query.device for x in (key,value)):
        raise ValueError("source BF16 attention requires matching dtype/device")
    if outer_chunk < 1:
        raise ValueError("positive outer chunk required")
    squeeze = query.ndim == 4
    q,k,v = (x.unsqueeze(0) if squeeze else x for x in (query,key,value))
    batch,outer,heads,sequence,dim=q.shape
    # Match the consumer's usual 256-outer-row geometry where it fits. Bound
    # each score tensor to 4 GiB; the following softmax can retain a second
    # tensor of that size. This avoids an unbounded outer*S*S allocation.
    outer_chunk=min(outer_chunk,max(1,(4*1024**3)//(heads*sequence*sequence*2)))
    if mask.numel() != batch*outer*sequence or mask.device != query.device:
        raise ValueError("source attention requires a key mask per outer row")
    keep=mask.reshape(batch,outer,sequence).bool()
    bias=pair_bias.reshape(batch,heads,sequence,sequence)
    result=torch.empty((batch,outer,sequence,heads,dim),device=q.device,dtype=q.dtype).permute(0,1,3,2,4)
    with torch.autocast(device_type=q.device.type,enabled=False):
        for b in range(batch):
            for first in range(0,outer,outer_chunk):
                last=min(first+outer_chunk,outer)
                scaled=q[b,first:last]/math.sqrt(dim)
                scores=torch.matmul(scaled,k[b,first:last].transpose(-1,-2))
                # Each in-place add rounds independently to the BF16 score.
                mask_bias=(1e9*(keep[b,first:last].to(q.dtype)-1))[:,None,None,:]
                probabilities=None
                if os.environ.get("LIFERNEL_SOURCE_WARP_SOFTMAX", "0") == "1":
                    from opendde_kernel.ops.source_warp_softmax import bias_softmax
                    try:
                        probabilities=bias_softmax(scores,mask_bias,bias[b])
                        STATS["warp_softmax_calls"] += 1
                    except NotImplementedError:
                        STATS["warp_softmax_fallbacks"] += 1
                if probabilities is None:
                    scores.add_(mask_bias)
                    scores.add_(bias[b])
                    probabilities=torch.softmax(scores,dim=-1)
                result[b,first:last].copy_(torch.matmul(probabilities,v[b,first:last]))
                STATS["outer_chunks"] += 1
    STATS["calls"] += 1
    return result[0] if squeeze else result
