"""Opt-in persistent row ownership for the fixed consumer's MSA pair blocks."""
import inspect
import os
from functools import wraps
from types import MethodType

STATS=dict(installed=0,calls=0,fallbacks=0,shapes={})

def requested():
    value=os.environ.get('LIFERNEL_CP_MSA_PAIR_STACK_ROWS','0')
    if value not in ('0','1'):raise ValueError('MSA pair-stack rows flag must be 0 or 1')
    from .cp_owned_pair_cache import selected
    return value=='1' or selected()

def install(adapter,model,topology,coordinates):
    if not requested():return 0
    from .opendde_stage2_pairformer import _forward_contract
    from .consumer_contract import SemanticContractError
    found=[];seen=set()
    for parent in model.modules():
        if type(parent).__name__!='MSABlock':continue
        block=getattr(parent,'pair_stack',None)
        if block is None or type(block).__name__!='PairformerBlock' or block.c_s!=0:
            raise RuntimeError('MSA pair-stack contract differs from fixed consumer')
        try:
            _forward_contract(type(block).forward)
        except (AttributeError, SemanticContractError) as exc:
            raise RuntimeError("Unsupported MSA pair-stack interface") from exc
        if id(block) not in seen:seen.add(id(block));found.append(block)
    if not found:raise RuntimeError('requested MSA CP rows but no fixed MSABlock found')
    from .cp_owned_pair_cache import selected
    for block in found:_patch_one(adapter,block,topology,coordinates)
    if selected():
        for parent in model.modules():
            if type(parent).__name__=='MSABlock':_patch_msa_parent(adapter,parent,topology,coordinates)
    STATS['installed']+=len(found)
    return len(found)

def _patch_one(adapter,block,topology,coordinates):
    original=block.forward
    signature = inspect.signature(original)

    @wraps(type(block).forward)
    def forward(module, *args, **kwargs):
        import torch
        from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import shard_pair_rows,gather_replicated_pair_rows
        from opendde_kernel._vendor.opendde_foldcp.pairformer import prime_trivial_mask_cache
        group,rank,world=coordinates(topology)
        from .cp_owned_pair_cache import ownership,mark
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        params = call.arguments
        s, z, pair_mask = params["s"], params["z"], params["pair_mask"]
        owned=ownership(z)
        n=(int(z.shape[-3]) if z.ndim>=3 else 0) if owned is None else owned.n
        local=(n+world-1)//world
        eligible=(world>1 and n>0 and (world-1)*local<n and s is None
            and z.ndim==3 and (z.shape[0]==z.shape[1] or owned is not None) and z.is_cuda
            and not module.training and not torch.is_grad_enabled()
            and not z.requires_grad and params["extra_attn_bias"] is None)
        if not eligible:
            STATS['fallbacks']+=1
            return original(*args, **kwargs)
        if owned is None:
            rows,spec=shard_pair_rows(z,row_dim=-3,group=group)
        else:
            from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import make_pair_row_shard_spec
            spec=make_pair_row_shard_spec(n,group=group)
            rows=torch.nn.functional.pad(z,(0,0,0,0,0,spec.local_size-spec.valid_rows))
        mask=pair_mask if pair_mask is not None else z.new_ones((1,1)).expand(n,n)
        mask_rows,_=shard_pair_rows(mask,row_dim=-2,group=group)
        prime_trivial_mask_cache(mask,mask_rows)
        single,updated=adapter._block_forward(module,s,rows,pair_mask_local=mask_rows,
            pair_mask_full=mask,pair_spec=spec,cp_group=group,
            triangle_multiplicative=params["triangle_multiplicative"],
            triangle_attention=params["triangle_attention"],
            chunk_size=params["chunk_size"],extra_attn_bias=None)
        result=(mark(updated[:owned.length].contiguous(),owned) if owned is not None else
                gather_replicated_pair_rows(updated,spec,row_dim=-3,group=group))
        STATS['calls']+=1;key=f'N{n}:C{z.shape[-1]}:P{world}'
        STATS['shapes'][key]=STATS['shapes'].get(key,0)+1
        return single,result
    block.forward=MethodType(forward,block)
    adapter._patched.append((block,original))


def weighted_average_rows(module,m,z,spec):
    import torch
    import torch.distributed as dist
    x=module.layernorm_m(m)
    v=module.linear_no_bias_mv(x).reshape(*x.shape[:-1],module.n_heads,module.c)
    local_x=x[:,spec.start:spec.start+spec.length]
    g=torch.sigmoid(module.linear_no_bias_mg(local_x)).reshape(*local_x.shape[:-1],module.n_heads,module.c)
    bias=module.linear_no_bias_z(module.layernorm_z(z))
    w=module.softmax_w(bias)
    value=torch.einsum('ijh,mjhc->mihc',w,v)*g
    value=module.linear_no_bias_out(value.reshape(*value.shape[:-2],module.n_heads*module.c))
    tile=(spec.n+spec.size-1)//spec.size
    send=value.new_zeros((tile,m.shape[0],m.shape[-1]))
    send[:spec.length].copy_(value.transpose(0,1))
    received=value.new_empty((spec.size*tile,m.shape[0],m.shape[-1]))
    dist.all_gather_into_tensor(received,send,group=spec.group)
    return received[:spec.n].transpose(0,1).contiguous()


def outer_product_rows(module,m,spec,rows=32):
    normalized=module.layer_norm(m)
    a=module.linear_1(normalized).transpose(-2,-3)
    b=module.linear_2(normalized).transpose(-2,-3)
    # The pinned MSABlock calls OPM without a mask. Its normalization is the
    # exact MSA depth, represented and rounded in the original mask dtype.
    divisor=m.new_full((1,),m.shape[-3])+module.eps
    output=None
    for first in range(0,spec.length,rows):
        end=min(first+rows,spec.length)
        value=module._opm(a[spec.start+first:spec.start+end],b)/divisor
        if output is None:output=value.new_empty((spec.length,spec.n,value.shape[-1]))
        output[first:end].copy_(value)
    return output


def _patch_msa_parent(adapter,parent,topology,coordinates):
    original=parent.forward
    averaging=parent.msa_stack.msa_pair_weighted_averaging
    ordinary_average=averaging.forward
    def average(module,m,z):
        from .cp_owned_pair_cache import ownership
        spec=ownership(z)
        return ordinary_average(m,z) if spec is None else weighted_average_rows(module,m,z,spec)
    averaging.forward=MethodType(average,averaging)
    adapter._patched.append((averaging,ordinary_average))
    def forward(module,m,z,pair_mask,triangle_multiplicative='torch',triangle_attention='torch',chunk_size=None):
        import torch
        from .cp_owned_pair_cache import ownership,mark,PairRows
        from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import shard_pair_rows
        if module.training or torch.is_grad_enabled():
            raise RuntimeError('owned MSA parent is inference only')
        group,rank,size=coordinates(topology)
        spec=ownership(z)
        if spec is None:
            local,placement=shard_pair_rows(z,row_dim=-3,group=group)
            spec=PairRows(placement.original_size,placement.row_start,placement.valid_rows,rank,size,group)
            z=mark(local[:placement.valid_rows].contiguous(),spec)
        m=module.msa_stack(m,z)
        z=mark(z+outer_product_rows(module.outer_product_mean_msa,m,spec),spec)
        _,z=module.pair_stack(s=None,z=z,pair_mask=pair_mask,
            triangle_multiplicative=triangle_multiplicative,triangle_attention=triangle_attention,chunk_size=chunk_size)
        return (None if module.is_last_block else m),z
    parent.forward=MethodType(forward,parent)
    adapter._patched.append((parent,original))
