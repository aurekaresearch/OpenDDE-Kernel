"""Produce only CP-owned structural pair rows, before any N-squared output.

The frozen expander's existing row helpers define all arithmetic. Pair bias
and relative positions follow the same ownership as the feature tensor.
"""
import hashlib
import inspect
import os
import textwrap
from types import MethodType

from .cp_owned_pair_cache import padded_cp_has_empty_rank, ATTRIBUTE, PairRows, mark, ownership


def expand_owned(module, features, s_inputs, s, z, spec, *, rows=32):
    import torch
    if torch.is_grad_enabled() or module.training or z.ndim!=3 or rows<1:
        raise ValueError('owned structural expansion requires unbatched inference')
    parent=features['parent_residue_idx'].long()
    role=features['subtoken_role_id'].long()
    if parent.numel()!=spec.n or spec.length<0:
        raise ValueError('structural row ownership does not match input')
    inputs=module._gather_parent_single(s_inputs,parent)+module.single_input_role_embedding(role).to(s_inputs.dtype)
    single=module._gather_parent_single(s,parent)
    single=single+module.single_split_mlp(single)+module.single_role_embedding(role).to(single.dtype)
    if spec.length==0:
        output=z.new_empty((0,spec.n,z.shape[-1]));bias_out=z.new_empty((0,spec.n))
        mark(output,spec);setattr(bias_out,ATTRIBUTE,spec)
        return inputs,single,output,{'structural_pair_attn_bias':bias_out}
    context=module._build_structural_pair_context(input_feature_dict=features,role=role,parent=parent)
    from .cp_owned_pair_transport import parent_rows
    base=parent_rows(z,parent,spec,rows=rows) if ownership(z) is not None else None
    output=base;bias_out=None
    for first in range(spec.start,spec.start+spec.length,rows):
        end=min(first+rows,spec.start+spec.length)
        idx=torch.arange(first,end,device=parent.device)
        fields=module._build_structural_pair_features_for_rows(context=context,row_index=idx)
        value=(base[first-spec.start:end-spec.start] if base is not None else
            module._gather_parent_pair_rows(z=z,parent=parent,row_index=idx))
        delta=module._pair_project_by_role(z=value,role=role,pair_features=fields,row_index=idx)
        if delta is not None:value=value+delta
        value=value+module._make_pair_init_bias(fields,dtype=value.dtype)
        bias=module._make_attention_bias(fields,dtype=value.dtype)
        if output is None:output=value.new_empty((spec.length,spec.n,value.shape[-1]))
        if bias_out is None:
            bias_out=bias.new_empty((spec.length,spec.n))
        output[first-spec.start:end-spec.start].copy_(value)
        bias_out[first-spec.start:end-spec.start].copy_(bias)
    mark(output,spec);setattr(bias_out,ATTRIBUTE,spec)
    return inputs,single,output,{'structural_pair_attn_bias':bias_out}


def relative_owned(features,module,spec,*,rows=32):
    import torch
    from torch.nn import functional as F
    asym,residue,entity,token,sym=[features[k] for k in ('asym_id','residue_index','entity_id','token_index','sym_id')]
    r_max,s_max=module.r_max,module.s_max
    rc,sc=2*(r_max+1),2*(s_max+1)
    dtype=torch.bfloat16 if torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda')==torch.bfloat16 else torch.float32
    output=torch.empty((spec.length,spec.n,2*rc+1+sc),device=asym.device,dtype=dtype)
    with torch.no_grad():
        for first in range(spec.start,spec.start+spec.length,rows):
            end=min(first+rows,spec.start+spec.length)
            chain=(asym[first:end,None]==asym[None,:]).long()
            res=(residue[first:end,None]==residue[None,:]).long()
            ent=(entity[first:end,None]==entity[None,:]).long()
            dr=(residue[first:end,None]-residue[None,:]+r_max).clamp(0,2*r_max)*chain+(1-chain)*(2*r_max+1)
            frame=chain*res
            dt=(token[first:end,None]-token[None,:]+r_max).clamp(0,2*r_max)*frame+(1-frame)*(2*r_max+1)
            dc=(sym[first:end,None]-sym[None,:]+s_max).clamp(0,2*s_max)*ent+(1-ent)*(2*s_max+1)
            slab=output[first-spec.start:end-spec.start]
            slab[...,:rc].copy_(F.one_hot(dr,rc));slab[...,rc:2*rc].copy_(F.one_hot(dt,rc))
            slab[...,2*rc].copy_(ent);slab[...,2*rc+1:].copy_(F.one_hot(dc,sc))
    setattr(output,ATTRIBUTE,spec)
    features['relp']=output
    return features


def install(adapter,model,topology,coordinates):
    import torch
    if not model.enable_structural_token_expansion or not model.enable_structural_token_refiner or model.pair_output_space!='residue':
        raise ValueError('owned structural expansion requires residue confidence and refiner')
    module=model.structural_token_expander
    original=module.forward
    # Source identity is checked in addition to the enclosing consumer lock.
    source=textwrap.dedent(inspect.getsource(original))
    expected='1d331b2ba73aabc75f73987530fa23354489292a04c204411e4a6f8a5ea26299'
    if hashlib.sha256(source.encode()).hexdigest()!=expected:
        raise ValueError('unreviewed structural expander')
    def forward(self,input_feature_dict,s_inputs_res,s_res,z_res):
        if self.training or torch.is_grad_enabled():
            raise ValueError('owned structural expansion is inference only')
        group,rank,size=coordinates(topology)
        n=input_feature_dict['parent_residue_idx'].numel();tile=(n+size-1)//size
        spec=PairRows(n,rank*tile,max(0,min(tile,n-rank*tile)),rank,size,group)
        return expand_owned(self,input_feature_dict,s_inputs_res,s_res,z_res,spec,
            rows=int(os.environ.get('LIFERNEL_CP_EXPANSION_ROWS','32')))
    module.forward=MethodType(forward,module)
    adapter._attribute_patches.append((module,'forward',original))
    relative=model.relative_position_encoding
    ordinary=relative.generate_relp
    def generate(features):
        spec=ownership(features.get('structural_pair_attn_bias'))
        from .cp_owned_confidence_rows import selected as owned_boundary
        if spec is None and owned_boundary():
            group,rank,size=coordinates(topology)
            n=features['token_index'].shape[-1];tile=(n+size-1)//size
            if not padded_cp_has_empty_rank(n, size):
                spec=PairRows(n,rank*tile,min(tile,n-rank*tile),rank,size,group)
        return ordinary(features) if spec is None else relative_owned(features,relative,spec)
    relative.generate_relp=generate
    adapter._attribute_patches.append((relative,'generate_relp',ordinary))
