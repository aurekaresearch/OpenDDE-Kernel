"""Opt-in source-order BF16 bias/softmax component for CUDA inference.

The per-lane element order and warp reductions match CUDA PersistentSoftmax.
This module does not change any model or architecture dispatch default.
"""
import torch
try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ModuleNotFoundError as exc:
    if not (exc.name == 'triton' or exc.name.startswith('triton.')):
        raise
    triton = tl = libdevice = None


if triton is not None:
    @triton.jit
    def _warp_sum(x):
        for delta in tl.static_range(5):
            offset = 16 >> delta
            other = tl.inline_asm_elementwise(
                'shfl.sync.bfly.b32 $0, $1, $2, 31, -1;',
                constraints='=f,f,r', args=[x,offset], dtype=tl.float32,
                is_pure=True,pack=1)
            x = x + other
        return x


    @triton.jit
    def _warp_max(x):
        for delta in tl.static_range(5):
            offset = 16 >> delta
            other = tl.inline_asm_elementwise(
                'shfl.sync.bfly.b32 $0, $1, $2, 31, -1;',
                constraints='=f,f,r', args=[x,offset], dtype=tl.float32,
                is_pure=True,pack=1)
            x = tl.maximum(x,other)
        return x


    @triton.jit
    def _rounded_logits(S,MB,PB,row,k,N:tl.constexpr,H:tl.constexpr,
                        mi:tl.constexpr,mh:tl.constexpr,mq:tl.constexpr,mk:tl.constexpr,
                        bi:tl.constexpr,bh:tl.constexpr,bq:tl.constexpr,bk:tl.constexpr,
                        ROWS:tl.constexpr):
        i=row//(H*N);h=(row//N)%H;q=row%N
        valid=(row<ROWS)&(k<N)
        s=tl.load(S+row*N+k,valid,0).to(tl.float32)
        mask=tl.load(MB+i*mi+h*mh+q*mq+k*mk,valid,0).to(tl.float32)
        bias=tl.load(PB+i*bi+h*bh+q*bq+k*bk,valid,0).to(tl.float32)
        s=(s+mask).to(tl.bfloat16).to(tl.float32)
        s=(s+bias).to(tl.bfloat16).to(tl.float32)
        return tl.where(valid,s,float('-inf'))


    @triton.jit
    def _kernel(S,MB,PB,P,N:tl.constexpr,H:tl.constexpr,ROWS:tl.constexpr,ITERS:tl.constexpr,
                mi:tl.constexpr,mh:tl.constexpr,mq:tl.constexpr,mk:tl.constexpr,
                bi:tl.constexpr,bh:tl.constexpr,bq:tl.constexpr,bk:tl.constexpr):
        row=(tl.program_id(0)*4+tl.arange(0,4))[:,None]
        lane=tl.arange(0,32)[None,:]
        maximum=tl.full((4,32),float('-inf'),tl.float32)
        elements=()
        for it in tl.static_range(ITERS):
            k=lane+it*32
            x=_rounded_logits(S,MB,PB,row,k,N,H,mi,mh,mq,mk,bi,bh,bq,bk,ROWS)
            elements=elements+(x,)
            maximum=tl.maximum(maximum,x)
        maximum=_warp_max(maximum)
        denominator=tl.full((4,32),0.,tl.float32)
        exponentials=()
        for it in tl.static_range(ITERS):
            ex=libdevice.exp(elements[it]-maximum)
            exponentials=exponentials+(ex,)
            denominator=denominator+ex
        denominator=_warp_sum(denominator)
        for it in tl.static_range(ITERS):
            k=lane+it*32
            value=tl.div_rn(exponentials[it],denominator)
            tl.store(P+row*N+k,value,(row<ROWS)&(k<N))

    @triton.jit
    def _plain_kernel(X,Y,N:tl.constexpr,ROWS:tl.constexpr,ITERS:tl.constexpr,SAFE:tl.constexpr):
        row=(tl.program_id(0)*4+tl.arange(0,4))[:,None]
        lane=tl.arange(0,32)[None,:]
        maximum=tl.full((4,32),float('-inf'),tl.float32)
        elements=()
        for it in tl.static_range(ITERS):
            k=lane+it*32
            x=tl.load(X+row*N+k,(row<ROWS)&(k<N),float('-inf')).to(tl.float32)
            elements=elements+(x,)
            maximum=tl.maximum(maximum,x)
        maximum=_warp_max(maximum)
        denominator=tl.full((4,32),0.,tl.float32)
        exponentials=()
        for it in tl.static_range(ITERS):
            ex=libdevice.exp(elements[it]-maximum)
            exponentials=exponentials+(ex,)
            denominator=denominator+ex
        denominator=_warp_sum(denominator)
        for it in tl.static_range(ITERS):
            k=lane+it*32
            value=tl.div_rn(exponentials[it],denominator)
            if SAFE:
                value=tl.where(maximum==float('-inf'),0.,value)
            tl.store(Y+row*N+k,value,(row<ROWS)&(k<N))


def _strides(t,target_shape):
    if t.ndim>4:
        raise ValueError('attention bias rank must not exceed score rank4')
    shape=(1,)*(4-t.ndim)+tuple(t.shape)
    strides=(0,)*(4-t.ndim)+tuple(t.stride())
    if any(n not in (1,target) for n,target in zip(shape,target_shape)):
        raise ValueError('attention bias shape is not broadcastable to scores')
    if any(s<0 for s in strides):
        raise NotImplementedError('negative bias strides are not admitted')
    effective=tuple(0 if n==1 else s for n,s in zip(shape,strides))
    if sum((n-1)*s for n,s in zip(target_shape,effective))>2**31-1:
        raise NotImplementedError('bias offsets exceed the int32 member contract')
    return effective


def bias_softmax(scores,mask_bias,pair_bias):
    if scores.ndim!=4:
        raise ValueError('attention scores require rank4')
    if scores.numel()>2**31-1:
        raise NotImplementedError('score offsets exceed the int32 member contract')
    ms,bs=_strides(mask_bias,scores.shape),_strides(pair_bias,scores.shape)
    if (torch.is_grad_enabled() or not scores.is_cuda or torch.version.hip is not None
            or scores.dtype is not torch.bfloat16 or not scores.is_contiguous()):
        raise NotImplementedError('requires contiguous CUDA BF16 [I,H,N,N] scores')
    if triton is None:
        raise NotImplementedError('Triton is unavailable; preserve native attention fallback')
    i,h,n,k=scores.shape
    if i<1 or h<1 or n!=k or not 129<=n<=1024:
        raise NotImplementedError('qualified persistent-warp geometry is 129..1024 keys')
    if any(t.device!=scores.device or t.dtype!=torch.bfloat16 for t in (mask_bias,pair_bias)):
        raise NotImplementedError('two biases must use source BF16 arithmetic')
    out=torch.empty_like(scores)
    _kernel[(triton.cdiv(i*h*n,4),)](scores,mask_bias,pair_bias,out,n,h,i*h*n,
        triton.next_power_of_2(n)//32,*ms,*bs,
        num_warps=4,num_stages=1,enable_fp_fusion=False)
    return out


def native_warp_softmax(logits,*,safe=False):
    """Source-order inference softmax, preserving FP32 or BF16 probability dtype.

    ``safe=True`` matches aten._safe_softmax's zero output on all-minus-inf rows.
    No Q scaling, bias conversion, or output dtype conversion is performed here.
    """
    if (torch.is_grad_enabled() or not logits.is_cuda or torch.version.hip is not None
            or logits.dtype not in (torch.float32,torch.bfloat16)
            or not logits.is_contiguous() or logits.ndim<1 or triton is None):
        raise NotImplementedError('requires no-grad contiguous CUDA FP32/BF16 logits and Triton')
    n=logits.shape[-1]
    if not 32<=n<=1024 or logits.numel()<n or logits.numel()>2**31-1:
        raise NotImplementedError('native warp softmax geometry or int32 offset contract exceeded')
    out=torch.empty_like(logits)
    rows=logits.numel()//n
    _plain_kernel[(triton.cdiv(rows,4),)](logits,out,n,rows,triton.next_power_of_2(n)//32,
        bool(safe),num_warps=4,num_stages=1,enable_fp_fusion=False)
    return out
