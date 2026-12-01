"""Explicit CP diagnostic policy: source-order BF16 atom mean, instance-only.

Keeps BF16 add/div rounding; selects a fixed order instead of atomic order.
Not enabled by import, and not a claim of native atomic bitwise equivalence.
"""
import hashlib
import inspect
from types import FunctionType,MethodType

EXPECTED='85f7ae06ce7c88b6223224ed98b8e353519863126ee89021cafeb49ea1d4cc5d'


def install(encoder):
    import torch
    from opendde_kernel.ops.source_ordered_mean import SourceOrderedMean
    if encoder.training or '_lifernel_cp_ordered_atom_mean' in encoder.__dict__:
        raise ValueError('ordered CP atom mean requires an unbound eval encoder')
    original=encoder._run_coords;function=original.__func__
    if hashlib.sha256(inspect.getsource(function).encode()).hexdigest()!=EXPECTED:
        raise ValueError('unreviewed BioIR coordinate encoder')
    aggregate=function.__globals__['_aggregate_atom_to_token']
    mean=SourceOrderedMean();cache={};stats=dict(calls=0,policy='source-order BF16 add/div;not native atomic order')
    def fixed(x,index,n_token,reduction=None):
        if x.dtype!=torch.bfloat16:return aggregate(x,index,n_token,reduction)
        if torch.is_grad_enabled() or encoder.training or x.ndim!=3 or index.ndim!=2:
            raise ValueError('ordered CP atom mean requires BF16 inference and a batched atom map')
        if index.shape[-1]!=x.shape[-2]:raise ValueError('atom map length mismatch')
        try:version=index._version
        except RuntimeError:version=None
        key=(index.data_ptr(),tuple(index.shape),tuple(index.stride()),index.dtype,index.device,version)
        if version is None or cache.get('key')!=key:
            if not torch.equal(index,index[:1].expand_as(index)):
                raise ValueError('CP atom mean expects the same atom map across samples')
            cache.clear();cache.update(key=key,owner=index,ids=index[0])
        output=mean(x,cache['ids'],n_token)
        stats['calls']+=1
        return output
    clone=FunctionType(function.__code__,dict(function.__globals__,_aggregate_atom_to_token=fixed),
        function.__name__,function.__defaults__,function.__closure__)
    clone.__kwdefaults__=function.__kwdefaults__
    encoder._run_coords=MethodType(clone,encoder)
    encoder._lifernel_cp_ordered_atom_mean=stats
    return stats
