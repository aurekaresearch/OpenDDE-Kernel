"""Deterministic inference BF16 mean with rounding after every source-order add.

This implements the explicitly selected source-order policy, not native atomic
scatter semantics. The per-binding table cache requires tensor identity and a
tracked mutation version; inference tensors without a version are never cached.
"""
import torch
try:
 import triton
 import triton.language as tl
except ImportError:
 triton=None

if triton is not None:
 @triton.jit
 def _mean(X,T,D,O,N,C,WIDTH:tl.constexpr,xs:tl.constexpr,xa:tl.constexpr,xc:tl.constexpr,BLOCK:tl.constexpr):
  token=tl.program_id(0);sample=tl.program_id(1);c=tl.arange(0,BLOCK)
  total=tl.full((BLOCK,),0,tl.float32)
  for j in range(WIDTH):
   pick=tl.load(T+token*WIDTH+j)
   value=tl.load(X+sample*xs+tl.maximum(pick,0)*xa+c*xc,c<C,0).to(tl.float32)
   value=(value*(pick>=0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
   total=(total+value).to(tl.bfloat16).to(tl.float32)
  denominator=tl.load(D+token).to(tl.float32)
  value=tl.div_rn(total,denominator)
  tl.store(O+(sample*N+token)*C+c,value,c<C)

class SourceOrderedMean:
 def __init__(self):
  self._entry=None;self.calls=0;self.table_builds=0;self.cache_hits=0
 def __call__(self,x,ids,n_token=None,reduce='mean'):
  if (triton is None or not x.is_cuda or x.dtype is not torch.bfloat16 or x.ndim not in (2,3)
      or torch.is_grad_enabled() or reduce!='mean' or ids.ndim!=1 or ids.numel()!=x.shape[-2]
      or ids.device!=x.device or ids.dtype not in (torch.int32,torch.int64)):
   raise ValueError('source-order Triton mean requires CUDA BF16 no-grad 2D/3D input and matching integer ids')
  try:version=ids._version
  except RuntimeError:version=None
  signature=(ids.data_ptr(),ids.storage_offset(),tuple(ids.shape),tuple(ids.stride()),ids.dtype,ids.device)
  cached=self._entry
  if version is not None and cached is not None and cached[0] is ids and cached[1]==version and cached[2]==signature and cached[3]==n_token:
   _,_,_,_,table,den,n=cached;self.cache_hits+=1
  else:
   source=ids.detach().cpu().tolist();n=n_token or max(source)+1
   if n<=0 or any(t<0 or t>=n for t in source):raise ValueError('atom-to-token index outside declared token range')
   groups=[[] for _ in range(n)]
   for atom,token in enumerate(source):groups[token].append(atom)
   width=max(map(len,groups))
   if width==0:raise ValueError('empty atom input')
   table=torch.tensor([g+[-1]*(width-len(g)) for g in groups],device=x.device,dtype=torch.int64)
   den=torch.tensor([max(len(g),1) for g in groups],device=x.device,dtype=torch.bfloat16)
   self.table_builds+=1
   self._entry=(ids,version,signature,n_token,table,den,n) if version is not None else None
  samples=x.shape[0] if x.ndim==3 else 1;c=x.shape[-1]
  out=torch.empty((*x.shape[:-2],n,c),device=x.device,dtype=x.dtype)
  _mean[(n,samples)](x,table,den,out,n,c,WIDTH=table.shape[1],xs=x.stride(0) if x.ndim==3 else 0,xa=x.stride(-2),xc=x.stride(-1),BLOCK=triton.next_power_of_2(c),num_warps=4,enable_fp_fusion=False)
  self.calls+=1
  return out
