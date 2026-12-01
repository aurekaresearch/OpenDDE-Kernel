"""Opt-in copy-only refiner output assembly into an explicitly consumed input.

Never infer ownership from tensor size or a reference count. The integration
admits only the frozen consumer's structural-refiner call chain, whose input
is replaced by its return value. Training and unknown callers retain the
ordinary allocating gather. No parameter or reduction arithmetic changes.
"""
import ast
import hashlib
import inspect
import os
import sys
import textwrap
from types import MethodType
from contextvars import ContextVar
from functools import wraps

EXPECTED = {
    'run_structural_token_refiner': 'd25e364e1ef351b26ba4b3191b67eb6840babc8602733519fdf5833eda9361fa',
    'expand_to_structural_tokens': 'ac29c42198f362d4150829598ba4953eab4fb4a6ab4ac05caf9a42c958ad2682',
}
STATS = dict(calls=0,reused_output_bytes=0,max_tile_bytes=0)
_CONSUMED_REFINER = ContextVar('lifernel_consumed_refiner',default=None)
_DIRECT_CONSUMED_STACK = ContextVar('lifernel_direct_consumed_stack',default=None)

def in_consumed_refiner_call(stack):
    return _CONSUMED_REFINER.get() is stack

def in_direct_consumed_stack(stack):
    return _DIRECT_CONSUMED_STACK.get() is stack

def scoped_refiner_call(original, stack):
    if getattr(getattr(original,'__func__',original),'_cp_consuming_refiner',False):
        @wraps(original)
        def consuming(s,z,extra_attn_bias,chunk_size):
            values=[s,z,extra_attn_bias,chunk_size]
            s=z=extra_attn_bias=chunk_size=None
            token=_CONSUMED_REFINER.set(stack)
            try:return _consume_refiner(original,values)
            finally:_CONSUMED_REFINER.reset(token)
        return consuming
    @wraps(original)
    def call(*args, **kwargs):
        token=_CONSUMED_REFINER.set(stack)
        try:return original(*args,**kwargs)
        finally:_CONSUMED_REFINER.reset(token)
    return call


def _consume_refiner(function,values):
    return function(values.pop(0),values.pop(0),values.pop(0),values.pop(0))


def _consume_stack(stack,values,**kwargs):
    import torch
    owner=torch.nn.modules.module
    hooks=('_forward_hooks','_forward_pre_hooks','_backward_hooks','_backward_pre_hooks')
    global_hooks=('_global_forward_hooks','_global_forward_pre_hooks','_global_backward_hooks','_global_backward_pre_hooks')
    direct=(sys.version_info>=(3,14) and isinstance(stack,torch.nn.Module) and not stack.training and not torch.is_grad_enabled()
        and not getattr(stack,'_compiled_call_impl',None)
        and not any(getattr(stack,k,{}) for k in hooks)
        and not any(getattr(owner,k,{}) for k in global_hooks))
    expected={'pair_mask','triangle_multiplicative','triangle_attention','chunk_size','extra_attn_bias'}
    if not direct or set(kwargs)!=expected:return stack(s=values.pop(0),z=values.pop(0),**kwargs)
    # Module.__call__ itself retains the keyword tensor until forward returns.
    # Only the verified, hook-free eager inference call may bypass that frame.
    token=_DIRECT_CONSUMED_STACK.set(stack)
    try:return stack.forward(s=values.pop(0),z=values.pop(0),
        pair_mask=kwargs['pair_mask'],triangle_multiplicative=kwargs['triangle_multiplicative'],
        triangle_attention=kwargs['triangle_attention'],chunk_size=kwargs['chunk_size'],
        extra_attn_bias=kwargs['extra_attn_bias'])
    finally:_DIRECT_CONSUMED_STACK.reset(token)


def consuming_methods(model,stack):
    """Drop only frozen, consumed caller bindings; never mutate input storage."""
    if not consumer_owns_refiner_input(model,stack):
        raise ValueError('unknown consumed refiner call chain')
    run=model.run_structural_token_refiner
    expansion=model.expand_to_structural_tokens
    run_source=textwrap.dedent(inspect.getsource(run))
    old='''        return self.structural_token_refiner(
            s=s,
            z=z,
'''
    new='''        _cp_values=[s,z]
        s=z=None
        return _cp_consume_stack(self.structural_token_refiner,_cp_values,
'''
    if run_source.count(old)!=1:raise ValueError('refiner stack call boundary changed')
    namespace=dict(run.__func__.__globals__,_cp_consume_stack=_consume_stack)
    exec(compile(run_source.replace(old,new),'<cp-consumed-refiner>','exec'),namespace)
    candidate=namespace['run_structural_token_refiner'];candidate._cp_consuming_refiner=True
    expansion_source=textwrap.dedent(inspect.getsource(expansion))
    old='''        s, z = self.run_structural_token_refiner(
            s=s,
            z=z,
            extra_attn_bias=structural_feature_dict.get(
                "structural_pair_attn_bias", None
            ),
            chunk_size=chunk_size,
        )'''
    new='''        _cp_values=[s,z,structural_feature_dict.get("structural_pair_attn_bias",None),chunk_size]
        s=z=None
        s,z=_cp_consume_refiner(self.run_structural_token_refiner,_cp_values)'''
    if expansion_source.count(old)!=1:raise ValueError('expansion refiner call boundary changed')
    ns=dict(expansion.__func__.__globals__,_cp_consume_refiner=_consume_refiner)
    exec(compile(expansion_source.replace(old,new),'<cp-consumed-expansion>','exec'),ns)
    return MethodType(ns['expand_to_structural_tokens'],model),MethodType(candidate,model)

def consumer_owns_refiner_input(model, stack):
    if os.environ.get('LIFERNEL_CP_REUSE_REFINER_STACK_INPUT','0')!='1':
        return False
    if stack is not getattr(model,'structural_token_refiner',None):
        return False
    for name, expected in EXPECTED.items():
        method=getattr(model,name,None)
        if method is None: return False
        try:
            tree=ast.parse(textwrap.dedent(inspect.getsource(method)))
            node=tree.body[0]
            actual=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
        except (OSError,TypeError,IndentationError,SyntaxError):
            return False
        if actual!=expected:return False
    return True

def gather_into_consumed_input(original, local, spec, *, group, owned):
    """Return reused input, or None collectively when safety is unproven."""
    import torch
    if not owned or torch.is_grad_enabled():return None
    dist=torch.distributed;world=dist.get_world_size(group);rank=dist.get_rank(group)
    admitted=(original.ndim==local.ndim==3 and original.is_cuda and local.is_cuda
        and original.device==local.device and original.dtype==local.dtype
        and original.is_contiguous() and local.is_contiguous()
        and not original.requires_grad and not local.requires_grad
        and tuple(original.shape)==(spec.original_size,*local.shape[1:])
        and local.shape[0]==spec.local_size
        and not torch._C._overlaps(original,local)
        and not torch.cuda.is_current_stream_capturing())
    vote=torch.tensor(int(admitted),device=local.device,dtype=torch.int32)
    dist.all_reduce(vote,op=dist.ReduceOp.MIN,group=group)
    all_admitted=bool(vote.item());del vote
    if not all_admitted:return None
    budget=int(os.environ.get('LIFERNEL_CP_STACK_GATHER_CHUNK_BYTES',str(64*1024**2)))
    if budget<=0:raise ValueError('stack gather chunk budget must be positive')
    row_bytes=local.shape[1]*local.shape[2]*local.element_size()
    rows=max(1,min(spec.local_size,budget//max(1,row_bytes)))
    resolver=getattr(dist,'get_global_rank',None)
    def peer(index):return index if resolver is None else resolver(group,index)
    for shift in range(world):
        destination=(rank+shift)%world;source=(rank-shift)%world
        for first in range(0,spec.local_size,rows):
            count=min(rows,spec.local_size-first)
            sending=local.narrow(0,first,count)
            if shift:
                receiving=torch.empty_like(sending)
                works=dist.batch_isend_irecv([
                    dist.P2POp(dist.isend,sending,peer(destination),group,shift),
                    dist.P2POp(dist.irecv,receiving,peer(source),group,shift)])
                for work in works:work.wait()
                del works,work
            else:receiving=sending
            start=source*spec.local_size+first
            valid=max(0,min(count,spec.original_size-start))
            if valid:original.narrow(0,start,valid).copy_(receiving.narrow(0,0,valid))
            STATS['max_tile_bytes']=max(STATS['max_tile_bytes'],receiving.numel()*receiving.element_size())
            del sending,receiving
    STATS['calls']+=1
    STATS['reused_output_bytes']+=original.numel()*original.element_size()
    return original
