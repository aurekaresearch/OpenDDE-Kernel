"""Reuse a fresh TriMul update for inference residual addition, never its input."""
import hashlib,inspect,os,textwrap

EXPECTED='1d10377e0341ac5dceb4cf3ff005b3a4a51915cec4277612ed793076e90afdf9'
STATS=dict(calls=0,reused_bytes=0,fallbacks=0)

def reuse(pair,residual,update,training,*,flag='LIFERNEL_CP_STREAM_HOST_PRODUCT_OUTPUT'):
    import torch
    if os.environ.get(flag,'0')!='1':return None
    admitted=(not training and not torch.is_grad_enabled()
        and pair._PAIR_UPDATE_RECOMPUTE_CACHE.get() is None
        and residual.is_cuda and update.is_cuda and residual.device==update.device
        and residual.dtype==update.dtype and residual.shape==update.shape
        and not residual.requires_grad and not update.requires_grad
        and update.is_contiguous() and not torch._C._overlaps(residual,update))
    if not admitted:STATS['fallbacks']+=1;return None
    torch.add(residual,update,out=update)
    STATS['calls']+=1;STATS['reused_bytes']+=update.numel()*update.element_size()
    return update

def reuse_transition(residual,update,training):
    value=os.environ.get('LIFERNEL_CP_REUSE_TRANSITION_UPDATE','0')
    if value not in ('0','1'):raise ValueError('transition update reuse must be 0 or 1')
    if value!='1':return None
    import torch
    if training or torch.is_grad_enabled():return None
    # The reviewed CP transition functions return a private update. Never
    # consume an aliased input, partial-storage view or active recompute cache.
    if (update.storage_offset()!=0 or
            update.untyped_storage().nbytes()!=update.numel()*update.element_size()):return None
    from opendde_kernel._vendor.opendde_foldcp import pairformer as pair
    result=reuse(pair,residual,update,training,flag='LIFERNEL_CP_REUSE_TRANSITION_UPDATE')
    if result is not None:STATS['transition_calls']=STATS.get('transition_calls',0)+1
    return result

def install(pair):
    cls=pair._ExactTriangleMultiplicationResidual;original=cls.forward
    source=textwrap.dedent(inspect.getsource(original))
    if hashlib.sha256(source.encode()).hexdigest()!=EXPECTED:
        raise ValueError('Not the frozen TriMul residual boundary')
    marker='''        if _cache_dropped_pair_updates_enabled():
            output, dropped_update = dropout_add_rowwise_with_update(
                z_local,
                update,
'''
    if source.count(marker)!=1:raise ValueError('TriMul local residual boundary changed')
    prefix='''        reused_update = _v040_reuse_fresh_update(z_local,update,training)
        if reused_update is not None:
            return _record_pair_update(update_kind,reused_update)
'''
    source=source.replace(marker,prefix+marker).replace('@staticmethod\n','',1)
    namespace=dict(original.__globals__,_v040_reuse_fresh_update=lambda residual,update,training:reuse(pair,residual,update,training))
    exec(compile(source,'<v040-fresh-update-residual>','exec'),namespace)
    candidate=namespace['forward'];cls.forward=staticmethod(candidate)
    def restore():
        assert cls.forward is candidate
        cls.forward=staticmethod(original)
    return restore
