"""CP-owned normalized token-pair rows, gathered only as small per-layer biases.

The original FP32 conditioning cache remains intact for the source fallback.
Normalization receives exactly the BF16 values BioIR would materialize globally.
No GPU model, token count, seed, sample count or CP size is hard-coded.
"""
import json,os
from contextlib import contextmanager

ATTRIBUTE = '_lifernel_cp_sharded_token_bias_v1'

# These local builds preserve every upstream 0.2.1 operator payload byte;
# only dependency metadata/service entry points were curated and qualified.
# Do not accept arbitrary future local versions or a different upstream API.
BIOIR_OPERATOR_VERSIONS = frozenset((
    '0.2.1', '0.2.1+opendde1', '0.2.1+openddecu12', '0.2.1+openddecu13',
))


def require_bioir_operator_api(version):
    if version not in BIOIR_OPERATOR_VERSIONS:
        raise ValueError('unreviewed BioIR token bias API: '+version)


def selected():
    value=os.environ.get('LIFERNEL_CP_SHARDED_DIFFUSION_BIAS','0')
    if value not in ('0','1'):raise ValueError('sharded diffusion bias must be 0 or 1')
    query=os.environ.get('LIFERNEL_CP_DIFFUSION_QUERY_SHARD','0')
    if query not in ('0','1'):raise ValueError('query-sharded diffusion attention must be 0 or 1')
    return value=='1' or query=='1'


class ShardedPairBiases:
    """Sized repeatable lazy sequence; every CP rank must iterate together."""
    def __init__(self,transformer,pair,payload,group,rank,size,torch,dist,*,rows=16):
        from opendde_kernel.integrations.cp_owned_pair_cache import ownership
        spec=ownership(pair)
        from bionemo_ir._torch.layers.transformers.diffusion_transformer import (
            build_bias_mega_weight,layer_norm_transpose)
        if (torch.is_grad_enabled() or pair.requires_grad or not pair.is_cuda
                or pair.ndim!=3 or (spec is None and pair.shape[0]!=pair.shape[1]) or rows<1
                or size<2 or not 0<=rank<size):
            raise ValueError('sharded token bias requires an inference square CUDA pair')
        self.torch,self.dist,self.group=torch,dist,group
        self.transformer=transformer
        self.query_sharded=os.environ.get('LIFERNEL_CP_DIFFUSION_QUERY_SHARD','0')=='1'
        self.query_calls=0
        self.query_output_gather_bytes=0
        self.rank,self.size=rank,size;self.n=pair.shape[0] if spec is None else spec.n;self.channels=pair.shape[-1]
        self.tile=(self.n+size-1)//size;self.start=rank*self.tile
        self.length=max(0,min(self.tile,self.n-self.start))
        if spec is not None and (spec.start,spec.length,spec.rank,spec.size)!=(self.start,self.length,rank,size):
            raise ValueError('conditioned pair ownership differs from token attention')
        self.depth,self.heads=len(transformer.layers),transformer._num_heads
        multiple=transformer._bias_pad_multiple
        self.columns=((self.n+multiple-1)//multiple)*multiple if multiple>0 else self.n
        self.weight=build_bias_mega_weight(transformer.layers)
        if self.weight.dtype!=torch.bfloat16:
            raise ValueError('reviewed token bias path requires BioIR BF16 token weights')
        payload_offset=0 if payload is not None and ownership(payload) is not None else self.start
        self.payload=(payload[...,payload_offset:payload_offset+self.length,:].clone()
                      if self.query_sharded and payload is not None else payload)
        self.key=(pair.data_ptr(),tuple(pair.shape),pair.dtype,pair.device)
        self.transposed=torch.empty((self.channels,self.length*self.columns),
            device=pair.device,dtype=self.weight.dtype)
        destination=self.transposed.view(self.channels,self.length,self.columns)
        for first in range(0,self.length,rows):
            end=min(first+rows,self.length)
            offset=self.start if spec is None else 0
            stripe=pair[offset+first:offset+end].to(dtype=self.weight.dtype)
            normalized=layer_norm_transpose(stripe.reshape(-1,self.channels),None,None,
                eps=transformer._norm_eps,elementwise_affine=False,layout='nd->nd',rms_norm=False)
            destination[:,first:end,:self.n].copy_(
                normalized.reshape(-1,self.channels).t().reshape(self.channels,end-first,self.n))
            if self.columns!=self.n:destination[:,first:end,self.n:].zero_()
            del normalized,stripe
        self.calls=0

    def matches(self,pair):
        shape=tuple(pair.shape)
        if len(shape)==4 and shape[0]==1:shape=shape[1:]
        return (pair.data_ptr(),shape,pair.dtype,pair.device)==self.key

    def __len__(self):return self.depth

    def __iter__(self):
        for index in range(self.depth):yield self[index]

    @contextmanager
    def attention_context(self):
        if not self.query_sharded:
            yield
            return
        from opendde_kernel.integrations.cp_query_attention import query_attention_context
        with query_attention_context(self.transformer,self):
            yield

    def __getitem__(self,index):
        if not isinstance(index,int):raise TypeError('bias index must be an integer')
        if index<0:index+=self.depth
        if not 0<=index<self.depth:raise IndexError(index)
        torch=self.torch
        local=torch.mm(self.weight[index*self.heads:(index+1)*self.heads],self.transposed)
        if self.query_sharded:
            projected=local.reshape(1,self.heads,self.length,self.columns)
            if self.payload is not None:
                from opendde_kernel.integrations.opendde_bioir_modules import _merge_structural_pair_bias
                projected=_merge_structural_pair_bias([projected],self.payload)[0]
            self.calls+=1
            return projected
        local=local.reshape(self.heads,self.length,self.columns).permute(1,0,2).contiguous()
        if self.length!=self.tile:
            padded=local.new_zeros((self.tile,self.heads,self.columns))
            padded[:self.length].copy_(local)
        else:padded=local
        gathered=local.new_empty((self.size*self.tile,self.heads,self.columns))
        self.dist.all_gather_into_tensor(gathered,padded,group=self.group)
        projected=gathered[:self.n].permute(1,0,2).contiguous().unsqueeze(0)
        del gathered,padded,local
        self.calls+=1
        if self.payload is not None:
            from opendde_kernel.integrations.opendde_bioir_modules import _merge_structural_pair_bias
            projected=_merge_structural_pair_bias([projected],self.payload)[0]
        return projected


def prepare(model,cache,features,torch):
    if not selected():return
    threshold=int(os.environ.get('LIFERNEL_CP_SHARDED_DIFFUSION_BIAS_MIN_BYTES',4*1024**3))
    if threshold<0:raise ValueError('sharded bias threshold must be nonnegative')
    pair=cache.get('pair_z');module=model.diffusion_module
    from opendde_kernel.integrations.cp_owned_pair_cache import ownership
    owned=pair is not None and ownership(pair) is not None
    if (model.training or torch.is_grad_enabled() or pair is None or pair.requires_grad
            or not pair.is_cuda or pair.ndim!=3 or (not owned and pair.numel()*pair.element_size()<threshold)):return
    delegate=getattr(module,'_lifernel_bioir_diffusion_delegate_v1',None)
    if delegate is None:
        if owned:raise RuntimeError('owned pair cache requires the BioIR diffusion delegate')
        return
    from importlib.metadata import version
    require_bioir_operator_api(version('bionemo-ir'))
    import torch.distributed as dist
    from opendde_kernel.integrations.opendde_stage2_pairformer import _active_cp_coordinates
    group,rank,size=_active_cp_coordinates(model._lifernel_nocp_topology)
    if size<=1:return
    if getattr(module,ATTRIBUTE,None) is not None:
        raise RuntimeError('previous rollout token bias cache was not released')
    value=ShardedPairBiases(delegate.diffusion_transformer,pair,
        features.get('structural_pair_attn_bias'),group,rank,size,torch,dist,
        rows=max(1,int(os.environ.get('LIFERNEL_CP_STREAM_DIFFUSION_NORM_ROWS','16'))))
    setattr(module,ATTRIBUTE,value)
    print('LIFERNEL_CP_SHARDED_DIFFUSION_BIAS='+json.dumps(dict(cp=size,rank=rank,
        n=value.n,local_rows=value.length,normalized_shard_bytes=value.transposed.numel()*value.transposed.element_size(),
        full_cast_bytes=value.n*value.n*value.channels*2,query_sharded=value.query_sharded,
        scope='same_BioIR_cast_norm_and_per_layer_projection_row_owned')),flush=True)
