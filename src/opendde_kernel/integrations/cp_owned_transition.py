"""Opt-in owned-row transition using the existing single-GPU member."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path

EXPECTED_SOURCE="312bfa91a2d23e69adbafa0242e9bed8738fab7f9dd6543350b0b65703d45093"


def guard(*,cp,n,training,grad,cuda,bf16,autocast,ndim,channels,hidden,fp8):
    if cp<=1 or n<cp:return "topology"
    if training or grad:return "training_or_grad"
    if not cuda or not bf16 or not autocast or fp8:return "compute_policy"
    if ndim!=3 or channels!=512 or hidden!=4*channels:return "geometry"
    if n<384:return "small_size"
    return None


class CPOwnedTransitionControl:
    def __init__(self,torch,owner=None):
        if owner is None:
            from opendde_kernel._vendor.opendde_foldcp import pairformer as owner
            if hashlib.sha256(Path(owner.__file__).read_bytes()).hexdigest()!=EXPECTED_SOURCE:
                raise RuntimeError("owned transition CP source differs")
        self.torch,self.owner=torch,owner
        self.calls=self.scopes=self.restored_scopes=0
        self.valid_rows=self.parent_global_rows=0
        self.active=False
        self.support={};self.retained={};self.shapes={};self.members={};self.weights={}

    def invoke(self,original,transition,z,spec,group=None):
        torch=self.torch
        if group is None:
            return original(transition,z,spec,group)
        cp=torch.distributed.get_world_size(group)
        reason=guard(cp=cp,n=spec.original_size,training=transition.training,grad=torch.is_grad_enabled(),
            cuda=z.is_cuda,bf16=z.dtype==torch.bfloat16,
            autocast=torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda")==torch.bfloat16,
            ndim=z.ndim,channels=z.shape[-1],hidden=transition.linear_no_bias_a.weight.shape[0],
            fp8=os.environ.get("LIFERNEL_FP8","0")!="0")
        if reason is not None:
            self.retained[reason]=self.retained.get(reason,0)+1
            return original(transition,z,spec,group)
        if tuple(z.shape[-3:-1])!=(spec.local_size,spec.original_size):
            raise RuntimeError("owned transition pair-row contract differs")
        from opendde_kernel.ops import pair_transition as ops
        key=(id(group),spec.original_size,z.shape[-1])
        if key not in self.support:
            supported=ops.FAMILY.available(z.device)
            flag=torch.tensor(int(supported),dtype=torch.int32,device=z.device)
            torch.distributed.all_reduce(flag,op=torch.distributed.ReduceOp.MIN,group=group)
            self.support[key]=bool(flag.item())
        if not self.support[key]:
            self.retained["member_consensus"]=self.retained.get("member_consensus",0)+1
            return original(transition,z,spec,group)
        member=ops.FAMILY.resolve(z.device)
        packed=ops.module_interleaved_weight(transition,torch.bfloat16)
        self.weights[id(transition)]=packed.numel()*packed.element_size()
        valid=spec.valid_rows
        result=torch.zeros_like(z)
        if valid:
            # Callable, not nn.Module: preserve the original LayerNorm rather
            # than silently selecting an additional row-LN optimization.
            normalized=lambda rows:transition.layernorm1(rows)
            update=ops.pair_transition_forward(z[:valid],normalized,packed,
                transition.linear_no_bias.weight,chunk_rows=262144)
            result[:valid].copy_(update)
        self.calls+=1
        self.valid_rows+=valid*spec.original_size
        self.parent_global_rows+=spec.original_size**2
        shape=f"N{spec.original_size}:C{z.shape[-1]}:P{cp}:valid{valid}"
        self.shapes[shape]=self.shapes.get(shape,0)+1
        self.members[member.name]=self.members.get(member.name,0)+1
        return result

    @contextmanager
    def context(self):
        if self.active:raise RuntimeError("owned transition scope cannot nest")
        original=self.owner.distributed_pair_transition
        def replacement(*args,**kwargs):return self.invoke(original,*args,**kwargs)
        self.owner.distributed_pair_transition=replacement
        self.active=True;self.scopes+=1
        try:yield
        finally:
            owned=self.owner.distributed_pair_transition is replacement
            if owned:self.owner.distributed_pair_transition=original
            self.active=False
            if not owned:raise RuntimeError("owned transition scope ownership changed")
            self.restored_scopes+=1

    def report(self):
        if self.active or self.scopes!=self.restored_scopes:
            raise RuntimeError("owned transition scope not restored")
        return dict(calls=self.calls,scopes=self.scopes,restored_scopes=self.restored_scopes,
            valid_flat_rows=self.valid_rows,parent_full_flat_rows=self.parent_global_rows,
            shapes=dict(self.shapes),retained=dict(self.retained),members=dict(self.members),
            cached_modules=len(self.weights),cached_weight_bytes=sum(self.weights.values()),
            scope="owned_valid_BF16_transition_original_LN_existing_single_card_member")
