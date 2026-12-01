"""Opt-in local source QK/FP32 warp softmax with native batch128 PV.

FP32 parameters with BF16 autocast; TF32 native policy only. The full H20
N5341 block is bitwise equal in eager and CUDA graph mode. Whole-model
quality/performance must be measured separately; this member is default off.
Direct import requires PyTorch and Triton; the guarded dispatcher imports it
only when the existing accelerated route has admitted Triton.
"""
import math
import torch,triton
import triton.language as tl
from triton.language.extra import libdevice
from .source_warp_softmax import native_warp_softmax


STATS={"calls":0,"pv_chunks":0,"declines":0}

def supports(q,k,v,p,w,lnw,*,eps,n_queries,n_keys,out=None):
 """Metadata-only qualification. No implicit precision-policy override."""
 if (torch.is_grad_enabled() or not q.is_cuda or torch.version.hip is not None
     or q.ndim!=4 or q.shape!=k.shape or q.shape!=v.shape
     or q.dtype!=torch.bfloat16 or k.dtype!=q.dtype or v.dtype!=q.dtype
     or n_queries!=32 or n_keys!=128 or q.shape[-1]!=32
     or not torch.is_autocast_enabled('cuda')
     or torch.get_autocast_dtype('cuda')!=torch.bfloat16
     or not torch.backends.cuda.matmul.allow_tf32
     or torch.cuda.get_device_capability(q.device)!=(9,0)):
  return False
 ns,n,h,d=q.shape;nb=(n+31)//32
 if ns<1 or n<1 or h<1 or not math.isfinite(eps) or eps<=0:return False
 if p.shape not in ((1,nb,32,128,16),(ns,nb,32,128,16)):return False
 if w.shape!=(h,16) or lnw is None or lnw.shape!=(16,):return False
 tensors=(q,k,v,p,w,lnw)
 if any(t.device!=q.device or t.stride(-1)!=1 or any(s<0 for s in t.stride()) for t in tensors):return False
 if any(t.dtype!=torch.float32 for t in (p,w,lnw)):return False
 if any(sum((n-1)*s for n,s in zip(t.shape,t.stride()))>2**31-1 for t in tensors):return False
 if ns*h*nb*32*128>2**31-1:return False
 if out is not None and (out.shape!=q.shape or out.dtype!=q.dtype or out.device!=q.device or not out.is_contiguous()):return False
 return True

@triton.jit
def _qk(Q,K,B,S,N,NB,
 qn:tl.constexpr,qt:tl.constexpr,qh:tl.constexpr,kn:tl.constexpr,kt:tl.constexpr,kh:tl.constexpr,
 bn:tl.constexpr,bb:tl.constexpr,bi:tl.constexpr,bj:tl.constexpr,bh:tl.constexpr,H:tl.constexpr):
 block=tl.program_id(0);head=tl.program_id(1)%H;sample=tl.program_id(1)//H
 i=tl.arange(0,32);j=tl.arange(0,128);d=tl.arange(0,32);qi=block*32+i;ki=block*32-48+j
 q=tl.load(Q+sample*qn+qi[:,None]*qt+head*qh+d[None,:],qi[:,None]<N,0).to(tl.float32)
 k=tl.load(K+sample*kn+ki[:,None]*kt+head*kh+d[None,:],(ki[:,None]>=0)&(ki[:,None]<N),0).to(tl.float32)
 score=tl.trans(tl.dot(k,tl.trans(q),input_precision='tf32'))
 score=tl.inline_asm_elementwise('mov.b32 $0, $1;',constraints='=f,f',args=[score],dtype=tl.float32,is_pure=True,pack=1)
 bias=tl.load(B+sample*bn+block*bb+i[:,None]*bi+j[None,:]*bj+head*bh).to(tl.float32)
 mask=tl.where((ki>=0)&(ki<N),0.,-9982443520.0)
 bias=(bias+mask[None,:]).to(tl.bfloat16).to(tl.float32)
 score=score+bias
 context=(sample*H+head)*NB+block
 tl.store(S+context*32*128+i[:,None]*128+j[None,:],score)

def source_native_pv_local_attention(q,k,v,p,w,lnw,*,eps,n_queries,n_keys,out=None):
 if not supports(q,k,v,p,w,lnw,eps=eps,n_queries=n_queries,n_keys=n_keys,out=out):
  STATS["declines"]+=1
  raise NotImplementedError("source native-PV local contract is not admitted")
 STATS["calls"]+=1
 ns,n,h,d=q.shape;nb=triton.cdiv(n,32)
 # The dispatcher expands source-shared pair features to NS with stride zero.
 # Preserve the original single-sample normalization/projection geometry.
 pair=p[:1] if p.shape[0]>1 and p.stride(0)==0 else p
 bias=torch.nn.functional.linear(torch.nn.functional.layer_norm(pair,(pair.shape[-1],),lnw,None,eps),w)
 if bias.shape[0]==1 and ns!=1:bias=bias.expand(ns,*bias.shape[1:])
 scaled=q/(32**.5)
 scores=torch.empty((ns*h*nb,32,128),device=q.device,dtype=torch.float32)
 if out is None:out=torch.empty(q.shape,device=q.device,dtype=q.dtype)
 _qk[(nb,ns*h)](scaled,k,bias,scores,n,nb,*scaled.stride()[:3],*k.stride()[:3],*bias.stride(),H=h,num_warps=4,num_stages=1,enable_fp_fusion=False)
 prob=native_warp_softmax(scores,safe=True)
 # Native PV only: retain original flattened contexts and batch128 geometry.
 with torch.autocast('cuda',enabled=False):
  vv=v.float().transpose(1,2)
  vv=torch.nn.functional.pad(vv,(0,0,48,48+nb*32-n))
  windows=vv.unfold(2,128,32).permute(0,1,2,4,3).contiguous().view(ns*h*nb,128,32)
  flatp=prob.view(ns*h*nb,32,128)
  result=torch.cat([torch.bmm(flatp[i:i+128],windows[i:i+128])for i in range(0,ns*h*nb,128)],0)
  STATS["pv_chunks"]+=triton.cdiv(ns*h*nb,128)
  result=result.reshape(ns,h,nb*32,32)[:,:,:n].transpose(1,2)
  out.copy_(result)
 return out
