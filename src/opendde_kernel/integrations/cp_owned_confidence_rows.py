"""Pinned confidence arithmetic on CP-owned pair feature rows.

Only final head outputs are assembled, in bounded stripes through CPU storage.
The complete C-channel pair representation is never reconstructed on a GPU.
"""
import ast
from contextvars import ContextVar
import inspect
import os
import textwrap
from .cp_owned_pair_cache import padded_cp_has_empty_rank, ownership,mark

CONTEXT=ContextVar('cp_residue_confidence_rows',default=None)


def selected():
    flag=os.environ.get('LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY','0')
    if flag not in ('0','1'):raise ValueError('owned residue boundary must be0 or1')
    if flag=='1' and os.environ.get('LIFERNEL_CP_OWNED_TRUNK_ROWS','0')!='1':
        raise ValueError('owned residue boundary requires the owned trunk')
    return flag=='1'


def gather_output(value,spec,*,rows=32,to_device=True):
    """Assemble a final pair output via common bounded stripes, never features."""
    import torch
    import torch.distributed as dist
    if rows<1 or tuple(value.shape[:2])!=(spec.length,spec.n):
        raise ValueError('final pair output geometry changed')
    output=torch.empty((spec.n,spec.n,*value.shape[2:]),device='cpu',dtype=value.dtype)
    tile=(spec.n+spec.size-1)//spec.size
    for owner in range(spec.size):
        first=owner*tile;length=max(0,min(tile,spec.n-first))
        global_rank=dist.get_global_rank(spec.group,owner) if spec.group is not None else owner
        for offset in range(0,length,rows):
            count=min(rows,length-offset)
            stripe=(value[offset:offset+count].contiguous() if owner==spec.rank
                else value.new_empty((count,spec.n,*value.shape[2:])))
            dist.broadcast(stripe,src=global_rank,group=spec.group)
            output[first+offset:first+offset+count].copy_(stripe.to('cpu'))
    return output.to(value.device) if to_device else output


def pair_spec(value,single):
    spec=ownership(value) or CONTEXT.get()
    if spec is None or spec.n!=single.shape[-2] or tuple(value.shape[:2])!=(spec.length,spec.n):
        raise ValueError('confidence lost residue row placement')
    return spec


def initial_pair(module,s_inputs,spec):
    # Both original linear calls retain their full single-input GEMM geometry.
    left=module.linear_no_bias_s1(s_inputs)
    right=module.linear_no_bias_s2(s_inputs)
    return left[None,:,:]+right[spec.start:spec.start+spec.length,None,:]


def distance(coords,spec):
    import torch
    return torch.cdist(coords[spec.start:spec.start+spec.length],coords)


def project(module,value,symmetric,spec):
    import torch
    from .cp_owned_pair_transport import transpose_rows
    if ownership(value)!=spec:raise ValueError('confidence pair stack lost ownership')
    partner=transpose_rows(value,rows=32) if symmetric else None
    output=None
    for first in range(0,spec.length,32):
        end=min(first+32,spec.length)
        block=value[first:end].float()
        if symmetric:block=block+partner[first:end].float()
        with torch.amp.autocast('cuda',enabled=False):
            result=(module.linear_no_bias_pde(module.pde_ln(block)) if symmetric
                else module.linear_no_bias_pae(module.pae_ln(block)))
        if output is None:output=result.new_empty((spec.length,spec.n,result.shape[-1]))
        output[first:end].copy_(result)
    if output is None:raise ValueError('empty confidence rank is unsupported')
    del partner
    # The enclosing sample list already stages outputs on CPU. Do not copy
    # every assembled head CPU->GPU->CPU before its final public stack.
    return gather_output(output,spec,to_device=False)


def compile_rows(original,*,memory):
    from ._capacity.v040_confidence_distance_lifetime import is_pair_upcast, validate_head_input
    source=textwrap.dedent(inspect.getsource(original))
    tree=ast.parse(source);changes=[]
    def call(name,args):return ast.Call(func=ast.Name(id=name,ctx=ast.Load()),args=args,keywords=[])
    def name(value):return ast.Name(id=value,ctx=ast.Load())
    class Rewrite(ast.NodeTransformer):
        def visit_Assign(self,node):
            node=self.generic_visit(node)
            if len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):return node
            target=node.targets[0].id
            if not memory and target=='z_init':
                changes.append('initial');node.value=call('_row_initial',[name('self'),name('s_inputs'),name('_spec')])
            if target==('z_pair' if memory else 'z_trunk'):
                if (memory and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Attribute)
                        and node.value.func.attr == "to"):
                    if not is_pair_upcast(node.value):
                        raise ValueError("Unsupported confidence pair cast")
                    changes.append('head_cast')
                    return ast.Pass()
                node.value=call('_row_mark',[node.value,name('_spec')])
            if memory and target=='distance_pred':
                changes.append('distance');node.value=call('_row_distance',[name('x_pred_rep_coords'),name('_spec')])
            return node
        def visit_Call(self,node):
            node=self.generic_visit(node)
            if not memory and isinstance(node.func,ast.Attribute):
                if (node.func.attr=='append' and isinstance(node.func.value,ast.Name)
                        and node.func.value.id in ('plddt_preds','pae_preds','pde_preds','resolved_preds')):
                    changes.append('offload_'+node.func.value.id)
                    node.args=[call('_row_offload',node.args)]
                if (isinstance(node.func.value,ast.Name) and node.func.value.id=='torch'
                        and node.func.attr=='stack' and node.args and isinstance(node.args[0],ast.Name)
                        and node.args[0].id in ('plddt_preds','pae_preds','pde_preds','resolved_preds')):
                    changes.append('stack_'+node.args[0].id)
                    node.func=name('_row_stack')
                    node.keywords.append(ast.keyword(arg='device',value=ast.Attribute(
                        value=name('x_pred_coords'),attr='device',ctx=ast.Load())))
            if (memory and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
                    and node.func.value.id=='self'):
                if node.func.attr=='pairformer_stack':
                    changes.append('stack')
                    if len(node.args) >= 2:
                        node.args[1] = call('_row_mark', [node.args[1], name('_spec')])
                    else:
                        pair = next((kw for kw in node.keywords if kw.arg == 'z'), None)
                        if pair is None:
                            raise ValueError("Missing Pairformer z argument")
                        pair.value = call('_row_mark', [pair.value, name('_spec')])
                if node.func.attr in ('linear_no_bias_pae','linear_no_bias_pde'):
                    validate_head_input(node)
                    changes.append(node.func.attr)
                    return call('_row_project',[name('self'),name('z_pair'),
                        ast.Constant(node.func.attr=='linear_no_bias_pde'),name('_spec')])
            return node
    tree=Rewrite().visit(tree)
    required=(['distance','head_cast','stack','linear_no_bias_pae','linear_no_bias_pde'] if memory else
        ['initial']+[prefix+item for prefix in ('offload_','stack_')
            for item in ('plddt_preds','pae_preds','pde_preds','resolved_preds')])
    if sorted(changes)!=sorted(required):raise ValueError(('confidence row coverage changed',changes))
    spec=ast.Assign(targets=[ast.Name(id='_spec',ctx=ast.Store())],value=call('_row_spec',[
        name('z_pair' if memory else 'z_trunk'),name('s_trunk')]))
    tree.body[0].body.insert(0,spec)
    if not memory:
        loop=[node for node in tree.body[0].body if isinstance(node,ast.For)]
        if len(loop)!=1:raise ValueError('confidence output loop changed')
        loop[0].body.append(ast.Delete(targets=[ast.Name(id=item,ctx=ast.Del())
            for item in ('plddt_pred','pae_pred','pde_pred','resolved_pred')]))
    import torch
    def stack(values,dim,device):return torch.stack(values,dim=dim).to(device)
    namespace=dict(original.__globals__,_row_spec=pair_spec,_row_mark=mark,
        _row_initial=initial_pair,_row_distance=distance,_row_project=project,
        _row_offload=lambda value:value.to('cpu'),_row_stack=stack)
    ast.fix_missing_locations(tree)
    exec(compile(tree,'<cp-owned-confidence-rows>','exec'),namespace)
    return namespace[original.__name__]


def install(owner):
    ordinary_forward,ordinary_memory=owner.forward,owner.memory_efficient_forward
    forward,memory=compile_rows(ordinary_forward,memory=False),compile_rows(ordinary_memory,memory=True)
    def run(self,*args,**kwargs):
        return (ordinary_forward if CONTEXT.get() is None else forward)(self,*args,**kwargs)
    def sample(self,*args,**kwargs):
        return (ordinary_memory if CONTEXT.get() is None else memory)(self,*args,**kwargs)
    owner.forward,owner.memory_efficient_forward=run,sample
    def restore():
        if owner.forward is not run or owner.memory_efficient_forward is not sample:
            raise RuntimeError('row confidence scope ownership changed')
        owner.forward,owner.memory_efficient_forward=ordinary_forward,ordinary_memory
    return restore


def install_model(adapter,model):
    """Carry placement through the consumer's explicit AMP casting decorator."""
    from types import MethodType
    ordinary=model.run_confidence_head
    def confidence(self,*args,**kwargs):
        spec=ownership(kwargs.get('z_trunk'))
        if spec is None:return ordinary(*args,**kwargs)
        token=CONTEXT.set(spec)
        try:return ordinary(*args,**kwargs)
        finally:CONTEXT.reset(token)
    model.run_confidence_head=MethodType(confidence,model)
    adapter._attribute_patches.append((model,'run_confidence_head',ordinary))
    ordinary_contact=model.run_distogram_contact_stage
    def contact(self,*,pred_dict,pair_z):
        spec=ownership(pair_z)
        if spec is None:return ordinary_contact(pred_dict=pred_dict,pair_z=pair_z)
        import torch
        from .cp_owned_pair_transport import transpose_rows
        from opendde.model import opendde as consumer
        with torch.amp.autocast('cuda',enabled=False):
            logits=mark(self.distogram_head.linear(pair_z.float()),spec)
            logits=logits+transpose_rows(logits)
            configs = (self.configs.loss.distogram if getattr(self, 'training_capable', False)
                       else self.configs.confidence.distogram)
            params=consumer.sample_confidence.get_bin_params(configs)
            local=consumer.sample_confidence.compute_contact_prob(distogram_logits=logits,**params)
            result=gather_output(local,spec)
        pred_dict['contact_probs']=result
        return result
    model.run_distogram_contact_stage=MethodType(contact,model)
    adapter._attribute_patches.append((model,'run_distogram_contact_stage',ordinary_contact))


def copy_template_inputs(features,device,ordinary,torch,*,non_blocking=False):
    """Keep immutable source pair fields on CPU until owned-row consumption."""
    fields=('template_distogram','template_pseudo_beta_mask',
        'template_unit_vector','template_backbone_frame_mask')
    size=int(os.environ.get('LIFERNEL_CP_SIZE','1'))
    if (not isinstance(features,dict) or 'token_index' not in features
            or torch.device(device).type!='cuda' or torch.is_grad_enabled()):
        return ordinary(features,device,non_blocking=non_blocking)
    n=features['token_index'].shape[-1]
    if padded_cp_has_empty_rank(n, size):
        return ordinary(features,device,non_blocking=non_blocking)
    for key in fields:
        value=features.get(key)
        if value is not None and (not isinstance(value,torch.Tensor)
                or value.device.type!='cpu' or value.ndim<3 or tuple(value.shape[1:3])!=(n,n)):
            raise ValueError('unreviewed Template pair field layout')
    bonds=features.get('token_bonds')
    if bonds is not None and (not isinstance(bonds,torch.Tensor) or bonds.device.type!='cpu'
            or tuple(bonds.shape)!=(n,n)):
        raise ValueError('unreviewed token bond field layout')
    result={}
    for key,value in features.items():
        if key in fields or key=='token_bonds':result[key]=value
        elif isinstance(value,(dict,torch.Tensor)):
            result[key]=ordinary(value,device,non_blocking=non_blocking)
        else:result[key]=value
    return result


def install_runner(runner_class,torch):
    from ._capacity.v040_dead_trunk_features import _validate_runner
    _validate_runner(runner_class,runner_class.predict)
    import runner.inference as runner
    ordinary=runner.to_device
    def copy(value,device,non_blocking=False):
        return copy_template_inputs(value,device,ordinary,torch,non_blocking=non_blocking)
    runner.to_device=copy
    def restore():
        if runner.to_device is not copy:raise RuntimeError('Template input copier ownership changed')
        runner.to_device=ordinary
    return restore
