"""Explicit instance-only source-order BF16 aggregation for both encoder sites.

The arithmetic below is the qualified inference control: BF16 is rounded after
EVERY add and after division. Installing this policy changes native unordered
scatter semantics; it is never activated on import or selected by default.
"""
import types
import os
import torch
from dataclasses import dataclass,field

class SourceAggregationDeclined(RuntimeError):pass

def ordered_input_mean(x_atom,atom_to_token_idx,n_token=None,reduce='mean'):
 assert reduce=='mean' and atom_to_token_idx.ndim==1
 ids=atom_to_token_idx.detach().cpu().tolist();n=n_token or max(ids)+1;groups=[[]for _ in range(n)]
 for i,t in enumerate(ids):groups[t].append(i)
 width=max(map(len,groups));table=torch.tensor([v+[-1]*(width-len(v))for v in groups],device=x_atom.device);den=torch.tensor([max(len(v),1)for v in groups],device=x_atom.device,dtype=x_atom.dtype).reshape(*([1]*(x_atom.ndim-2)),n,1)
 total=torch.zeros((*x_atom.shape[:-2],n,x_atom.shape[-1]),device=x_atom.device,dtype=x_atom.dtype)
 for j in range(width):
  pick=table[:,j];v=x_atom.index_select(-2,pick.clamp_min(0));total=total+v*pick.ge(0).reshape(*([1]*(v.ndim-2)),n,1)
 return total/den

@dataclass
class SourceOrderedAggregationBinding:
 model: object=field(repr=False)
 records: list=field(repr=False)
 calls: dict=field(default_factory=dict)
 restored: bool=False
 mean_impl: object=field(default=None,repr=False)
 def report(self):return dict(policy='source-order BF16 add/div at both named encoder means',calls=dict(self.calls),installed=not self.restored,global_patch=False,member=type(self.mean_impl).__name__ if self.mean_impl is not None else 'torch')
 def restore(self):
  if self.restored:return
  if any(enc.__dict__.get('forward') is not installed for enc,prior,installed in self.records):raise SourceAggregationDeclined('restore ownership changed')
  for enc,prior,installed in self.records:
   if prior is None:enc.__dict__.pop('forward',None)
   else:enc.forward=prior
  self.restored=True

def install_source_ordered_bf16_aggregation(model):
 if not isinstance(model,torch.nn.Module) or model.training:raise SourceAggregationDeclined('eval model required')
 prepared=[]
 for path in ['input_embedder.atom_attention_encoder','diffusion_module.atom_attention_encoder']:
  try:enc=model.get_submodule(path)
  except AttributeError:raise SourceAggregationDeclined('missing named encoder')from None
  fn=getattr(enc.forward,'__func__',None)
  if (type(enc).__module__!='opendde.model.modules.transformer' or type(enc).__name__!='AtomAttentionEncoder' or enc.training or not isinstance(fn,types.FunctionType) or fn.__closure__ is not None or 'aggregate_atom_to_token' not in fn.__globals__):raise SourceAggregationDeclined('unsupported encoder forward')
  prepared.append((path,enc,fn))
 if len({id(enc)for _,enc,_ in prepared})!=2:raise SourceAggregationDeclined('shared encoders unsupported')
 binding=SourceOrderedAggregationBinding(model,[])
 mean_impl=ordered_input_mean
 member=os.environ.get('LIFERNEL_SOURCE_ORDERED_MEAN_MEMBER','torch').strip().lower()
 if member not in {'torch','triton'}:raise SourceAggregationDeclined('unknown source-order mean member')
 if member=='triton':
  from opendde_kernel.ops.source_ordered_mean import SourceOrderedMean
  mean_impl=SourceOrderedMean()
  binding.mean_impl=mean_impl
 for path,enc,fn in prepared:
  def local_mean(x_atom,atom_to_token_idx,n_token=None,reduce='mean',_path=path,_enc=enc):
   if (model.training or _enc.training or torch.is_grad_enabled() or reduce!='mean' or x_atom.dtype is not torch.bfloat16 or x_atom.ndim not in (2,3) or atom_to_token_idx.ndim!=1 or atom_to_token_idx.numel()!=x_atom.shape[-2] or atom_to_token_idx.device!=x_atom.device or atom_to_token_idx.dtype not in (torch.int32,torch.int64)):raise SourceAggregationDeclined('BF16 no-grad mean contract required')
   binding.calls[_path]=binding.calls.get(_path,0)+1
   return mean_impl(x_atom,atom_to_token_idx,n_token,reduce)
  namespace=dict(fn.__globals__);namespace['aggregate_atom_to_token']=local_mean
  clone=types.FunctionType(fn.__code__,namespace,fn.__name__,fn.__defaults__,fn.__closure__);clone.__kwdefaults__=fn.__kwdefaults__;clone.__annotations__=fn.__annotations__
  prior=enc.__dict__.get('forward');installed=types.MethodType(clone,enc);enc.forward=installed;binding.records.append((enc,prior,installed))
 return binding
