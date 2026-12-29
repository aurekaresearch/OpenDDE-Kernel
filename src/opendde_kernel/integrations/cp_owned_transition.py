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
    # The smallest BF16 projection tile has BK=32, BN=64 interleaved.
    if ndim!=3 or channels<=0 or channels%32 or hidden<=0 or hidden%32:return "geometry"
    return None


class CPOwnedTransitionControl:
    def __init__(self,torch,owner=None,*,int8_modules=()):
        if owner is None:
            from opendde_kernel._vendor.opendde_foldcp import pairformer as owner
            if hashlib.sha256(Path(owner.__file__).read_bytes()).hexdigest()!=EXPECTED_SOURCE:
                raise RuntimeError("owned transition CP source differs")
        self.torch,self.owner=torch,owner
        self.calls=self.scopes=self.restored_scopes=0
        self.valid_rows=self.parent_global_rows=0
        self.int8_modules=frozenset(int8_modules)
        self.quantized={}
        self.int8_calls=0
        self.active=False
        self.support={};self.retained={};self.shapes={};self.members={};self.weights={}

    def _packed(self, module, kernels):
        a, b = module.linear_no_bias_a.weight, module.linear_no_bias_b.weight
        stamp = tuple((id(t), t.data_ptr(), t._version, t.device) for t in (a, b))
        cached = self.quantized.get(module)
        if cached is None or cached[0] != stamp:
            cached = (stamp, kernels.pack(self.torch.cat((a, b))))
            self.quantized[module] = cached
        return cached[1]

    def _write_rows(self, ops, module, z, valid, kernels=None):
        # Allocate once and only clear padding. No extra pair-sized update.
        torch = self.torch
        out = torch.empty_like(z, memory_format=torch.contiguous_format)
        if valid < len(z):
            out[valid:].zero_()
        if not valid:
            return out
        wo = module.linear_no_bias.weight
        hidden = wo.size(1)
        step = min(262144, max(1, (1 << 30) // (2 * hidden)))
        if kernels is None:
            packed = ops.module_interleaved_weight(module, torch.bfloat16)
            self.weights[id(module)] = packed.numel() * packed.element_size()
            ops.pair_transition_forward(z[:valid], lambda x: module.layernorm1(x),
                                        packed, wo, chunk_rows=step, out=out[:valid])
        else:
            packed = self._packed(module, kernels)
            self.weights[id(module)] = sum(t.numel() * t.element_size() for t in packed)
            flat, dst = z[:valid].flatten(0, 1), out[:valid].flatten(0, 1)
            weight = wo.to(torch.bfloat16).t()
            for start in range(0, len(flat), step):
                rows = slice(start, start + step)
                x = module.layernorm1(flat[rows])
                h = kernels.gated(x, packed, triangle_mode=False)
                torch.mm(h, weight, out=dst[rows])
                del x, h
            self.int8_calls += 1
        return out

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
        if reason is None:
            a, b, o = transition.linear_no_bias_a, transition.linear_no_bias_b, transition.linear_no_bias
            if (a.weight.shape != b.weight.shape or a.weight.size(1) != z.size(-1)
                    or o.weight.shape != a.weight.shape[::-1]
                    or any(m.bias is not None for m in (a,b,o))):
                reason = "projection_contract"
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
        valid=spec.valid_rows
        kernels = None
        if transition in self.int8_modules and z.shape[-1] <= 65536:
            from opendde_runtime.portable.ode_portable import kernels
        result = self._write_rows(ops, transition, z, valid, kernels)
        self.calls+=1
        self.valid_rows+=valid*spec.original_size
        self.parent_global_rows+=spec.original_size**2
        shape=f"N{spec.original_size}:C{z.shape[-1]}:P{cp}:valid{valid}"
        self.shapes[shape]=self.shapes.get(shape,0)+1
        name = member.name if kernels is None else "portable_int8_swiglu"
        self.members[name]=self.members.get(name,0)+1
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
            self.quantized.clear()
            self.active=False
            if not owned:raise RuntimeError("owned transition scope ownership changed")
            self.restored_scopes+=1

    def report(self):
        if self.active or self.scopes!=self.restored_scopes:
            raise RuntimeError("owned transition scope not restored")
        return dict(calls=self.calls,int8_calls=self.int8_calls,scopes=self.scopes,restored_scopes=self.restored_scopes,
            valid_flat_rows=self.valid_rows,parent_full_flat_rows=self.parent_global_rows,
            shapes=dict(self.shapes),retained=dict(self.retained),members=dict(self.members),
            cached_modules=len(self.weights),cached_weight_bytes=sum(self.weights.values()),
            scope="owned_valid_transition_original_LN_BF16_output")
