"""Native local math, same flattened chunk128, without dense NxN mask or repeated QKV casts."""
import torch

def run(q,k,v,p,w,lnw,*,eps,n_queries,n_keys,out=None):
 if (torch.is_grad_enabled() or not q.is_cuda or q.dtype is not torch.bfloat16
     or q.ndim!=4 or k.shape!=q.shape or v.shape!=q.shape
     or not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda') is not torch.bfloat16
     or n_queries!=32 or n_keys!=128 or q.shape[-1]!=32
     or any(t.device!=q.device for t in (k,v,p,w)) or k.dtype!=q.dtype or v.dtype!=q.dtype
     or p.dtype is not torch.float32 or w.dtype is not torch.float32):
  raise NotImplementedError('compact native local attention requires the qualified FP32-parameter/BF16-AMP inference contract')
 from opendde.model.modules.primitives import rearrange_qk_to_dense_trunk
 ns,n,h,d=q.shape;nq,nk=n_queries,n_keys;nb=(n+nq-1)//nq
 if n<=0 or p.shape not in ((1,nb,nq,nk,16),(ns,nb,nq,nk,16)) or w.shape!=(h,16):
  raise ValueError('local pair geometry mismatch')
 if lnw is not None and (lnw.shape!=(16,) or lnw.dtype!=torch.float32 or lnw.device!=q.device):
  raise NotImplementedError('FP32 native affine required')
 if out is not None and (out.shape!=q.shape or out.dtype!=q.dtype or out.device!=q.device):
  raise ValueError('output buffer mismatch')
 # Effective LayerNorm and projection dtypes match the original FP32/AMP consumer.
 bias=torch.nn.functional.linear(torch.nn.functional.layer_norm(p,(p.shape[-1],),lnw,None,eps),w).permute(0,4,1,2,3)
 q=(q/(d**.5)).transpose(1,2);k=k.transpose(1,2);v=v.transpose(1,2)
 qt,kv,padding=rearrange_qk_to_dense_trunk(q=q,k=[k,v],dim_q=-2,dim_k=[-2,-2],n_queries=nq,n_keys=nk,compute_mask=False)
 key_index=torch.arange(nb,device=q.device)[:,None]*nq-(nk-nq)//2+torch.arange(nk,device=q.device)[None,:]
 mask=torch.where((key_index>=0)&(key_index<n),0.,-1e10).to(q.dtype)
 bias=(bias+mask[None,None,:,None,:]).expand(ns,h,nb,nq,nk).reshape(-1,nq,nk)
 # Convert complete packed operands once. Under native SDPA math these are FP32.
 qf=qt.reshape(-1,nq,d).float();kf=kv[0].reshape(-1,nk,d).float();vf=kv[1].reshape(-1,nk,d).float()
 flat=torch.empty((ns*h*nb,nq,d),device=q.device,dtype=q.dtype)
 with torch.autocast('cuda',enabled=False):
  for first in range(0,flat.shape[0],128):
   last=min(first+128,flat.shape[0]);score=torch.bmm(qf[first:last],kf[first:last].transpose(-1,-2));score=score+bias[first:last]
   prob=torch.ops.aten._safe_softmax.default(score,-1);flat[first:last].copy_(torch.bmm(prob,vf[first:last]))
 y=flat.view(ns,h,nb*nq,d)[:,:,:n].transpose(1,2)
 if out is not None:out.copy_(y);return out
 return y
