"""Reuse only the private first distance-add result in fixed-consumer inference.

The first z_pair addition remains out of place: its input is reused for each
sample. The second addition owns that fresh result and has no subsequent
reader of its pre-add value. Preserve both linear calls, dtype and add order.
"""
import ast
import inspect
import json
import os
import textwrap

STATS = dict(inplace_calls=0, fallback_calls=0)


def add_private_distance(module, pair, update, torch):
    if (not module.training and not torch.is_grad_enabled()
            and not pair.requires_grad and not update.requires_grad
            and pair.shape == update.shape and pair.dtype == update.dtype
            and pair.device == update.device and pair._base is None
            and pair.untyped_storage().data_ptr() != update.untyped_storage().data_ptr()):
        STATS['inplace_calls'] += 1
        return pair.add_(update)
    STATS['fallback_calls'] += 1
    return pair + update


def _distance_projection(statement):
    """Identify only out-of-place z_pair additions with a direct projection."""
    match statement:
        case ast.Assign(
            targets=[ast.Name(id="z_pair")],
            value=ast.BinOp(
                left=ast.Name(id="z_pair"), op=ast.Add(),
                right=ast.Call(func=ast.Attribute(value=ast.Name(id="self"), attr=name)),
            ),
        ):
            return name
    return None


def _rewrite_private_add(function):
    body = function.body
    matches = [i for i, stmt in enumerate(body)
               if _distance_projection(stmt) == "linear_no_bias_d_wo_onehot"]
    if len(matches) != 1:
        raise ValueError("Expected exactly one confidence addition")
    index = matches[0]
    # Only an immediately preceding fresh addition proves ownership. An
    # intervening statement could save an alias, even when pair._base is None.
    if not index or _distance_projection(body[index - 1]) != "linear_no_bias_d":
        return
    second = body[index].value
    # A projection receiving the temporary could keep its own reference.
    if any(isinstance(n, ast.Name) and n.id == "z_pair" for n in ast.walk(second.right)):
        return
    body[index].value = ast.Call(
        func=ast.Name(id="_capacity_private_distance_add", ctx=ast.Load()),
        args=[ast.Name(id="self", ctx=ast.Load()), second.left, second.right],
        keywords=[],
    )


def is_pair_upcast(value):
    """Only this FP32 conversion can be deferred to individual head rows."""
    match value:
        case ast.Call(func=ast.Attribute(value=ast.Name(id="z_pair"), attr="to"),
                      args=[dtype], keywords=[]):
            pass
        case ast.Call(func=ast.Attribute(value=ast.Name(id="z_pair"), attr="to"),
                      args=[], keywords=[ast.keyword(arg="dtype", value=dtype)]):
            pass
        case _:
            return False
    return (isinstance(dtype, ast.Attribute) and dtype.attr == "float32"
            and isinstance(dtype.value, ast.Name) and dtype.value.id == "torch")


def validate_head_input(call):
    """The row kernels implement only the two stock normalization formulas."""
    symmetric = call.func.attr == "linear_no_bias_pde"
    norm = "pde_ln" if symmetric else "pae_ln"
    match call:
        case ast.Call(args=[ast.Call(
            func=ast.Attribute(value=ast.Name(id="self"), attr=layer),
            args=[operand], keywords=[],
        )], keywords=[]) if layer == norm:
            if not symmetric and isinstance(operand, ast.Name) and operand.id == "z_pair":
                return
            if (symmetric and isinstance(operand, ast.BinOp) and isinstance(operand.op, ast.Add)
                    and isinstance(operand.left, ast.Name) and operand.left.id == "z_pair"):
                match operand.right:
                    case ast.Call(
                        func=ast.Attribute(value=ast.Name(id="z_pair"), attr="transpose"),
                        args=[ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=2)),
                              ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=3))],
                        keywords=[],
                    ):
                        return
    raise ValueError(f"Unsupported input to {call.func.attr}")


def compile_method(original, helper, *, head_projection=None, stream_pair_cast=False):
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    _rewrite_private_add(tree.body[0])
    heads = []
    casts=[]
    class Rewrite(ast.NodeTransformer):
        def visit_Call(self,node):
            node=self.generic_visit(node)
            if (head_projection is not None and isinstance(node.func,ast.Attribute)
                    and isinstance(node.func.value,ast.Name) and node.func.value.id=='self'
                    and node.func.attr in ('linear_no_bias_pae','linear_no_bias_pde')):
                validate_head_input(node)
                heads.append(node.func.attr)
                return ast.Call(func=ast.Name(id='_capacity_head_projection',ctx=ast.Load()),
                    args=[ast.Name(id='self',ctx=ast.Load()),ast.Name(id='z_pair',ctx=ast.Load()),
                          ast.Constant(value=node.func.attr=='linear_no_bias_pde')],keywords=[])
            return node
        def visit_Assign(self, node):
            if (stream_pair_cast and len(node.targets)==1
                    and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='z_pair'
                    and is_pair_upcast(node.value)):
                # Each head helper casts a bounded row stripe to FP32 before
                # doing the original sum/norm/linear. A full pair upcast here
                # is redundant and reintroduces the N² feature allocation.
                casts.append('rowwise_fp32_head_cast')
                return ast.Pass()
            return self.generic_visit(node)
    tree = Rewrite().visit(tree)
    if head_projection is not None and sorted(heads)!=['linear_no_bias_pae','linear_no_bias_pde']:
        raise ValueError('Fixed confidence output-head coverage changed')
    if stream_pair_cast and (head_projection is None or casts!=['rowwise_fp32_head_cast']):
        raise ValueError('Fixed confidence pair upcast coverage changed')
    namespace = dict(original.__globals__, _capacity_private_distance_add=helper,
        _capacity_head_projection=head_projection)
    ast.fix_missing_locations(tree)
    exec(compile(tree, '<capacity-private-confidence-distance-add>', 'exec'), namespace)
    return namespace[original.__name__]


def install(owner, torch):
    original = owner.memory_efficient_forward
    before = dict(STATS)
    rows=int(os.environ.get('LIFERNEL_CP_CONFIDENCE_HEAD_ROWS','0'))
    if rows<0:raise ValueError('LIFERNEL_CP_CONFIDENCE_HEAD_ROWS must be nonnegative')
    head_stats=dict(calls=0,chunks=0)
    distance_enabled=os.environ.get('LIFERNEL_CP_CONFIDENCE_DISTANCE_INPLACE','1')=='1'
    def eligible(module,value):
        return (rows>0 and not module.training and not torch.is_grad_enabled()
            and not value.requires_grad and value.is_cuda and value.ndim==3)
    def project(module,value,symmetric):
        if eligible(module,value):
            head_stats['calls']+=1
            head_stats['chunks']+=(value.shape[0]+rows-1)//rows
            return project_head_rows(module,value,torch,rows=rows,symmetric=symmetric)
        value=value.to(dtype=torch.float32)
        return (module.linear_no_bias_pde(module.pde_ln(value+value.transpose(-2,-3)))
                if symmetric else module.linear_no_bias_pae(module.pae_ln(value)))
    candidate = compile_method(original,
        lambda module, pair, update: (add_private_distance(module,pair,update,torch)
            if distance_enabled else pair+update),
        head_projection=project if rows > 0 else None, stream_pair_cast=rows > 0)
    owner.memory_efficient_forward = candidate
    def restore():
        if owner.memory_efficient_forward is not candidate:
            raise RuntimeError('confidence distance lifetime scope ownership changed')
        owner.memory_efficient_forward = original
        print('LIFERNEL_CP_CONFIDENCE_DISTANCE_LIFETIME=' + json.dumps(dict(
            inplace_calls=STATS['inplace_calls']-before['inplace_calls'],
            fallback_calls=STATS['fallback_calls']-before['fallback_calls'],
            restored=True,
            head_rows=rows,head_stats=head_stats,
            scope='private_second_distance_add_and_optin_rowwise_confidence_heads')), flush=True)
    return restore


def project_head_rows(module,value,torch,*,rows,symmetric):
    if rows<1 or value.ndim!=3:raise ValueError('expected unbatched pair and positive rows')
    output=None
    for start in range(0,value.shape[0],rows):
        end=min(start+rows,value.shape[0])
        block=value[start:end].to(dtype=torch.float32)
        if symmetric:
            block=block+value.transpose(-2,-3)[start:end].to(dtype=torch.float32)
        normalized=module.pde_ln(block) if symmetric else module.pae_ln(block)
        projected=(module.linear_no_bias_pde(normalized) if symmetric
                   else module.linear_no_bias_pae(normalized))
        if output is None:output=projected.new_empty((value.shape[0],*projected.shape[1:]))
        output[start:end].copy_(projected)
        del block,normalized,projected
    if output is None:raise ValueError('confidence pair is empty')
    return output


def compile_output_forward(original, offload, stack):
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    lists = {'plddt_preds','pae_preds','pde_preds','resolved_preds'}
    appended, stacked = [], []
    class Rewrite(ast.NodeTransformer):
        def visit_Call(self, node):
            node = self.generic_visit(node)
            if (isinstance(node.func, ast.Attribute) and node.func.attr == 'append'
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in lists):
                if len(node.args) != 1: raise ValueError('unknown confidence append')
                appended.append(node.func.value.id)
                node.args = [ast.Call(func=ast.Name(id='_capacity_offload_output',ctx=ast.Load()),
                    args=node.args,keywords=[])]
            if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value,ast.Name)
                    and node.func.value.id == 'torch' and node.func.attr == 'stack'
                    and node.args and isinstance(node.args[0],ast.Name) and node.args[0].id in lists):
                stacked.append(node.args[0].id)
                node.func = ast.Name(id='_capacity_stack_output',ctx=ast.Load())
                node.keywords.append(ast.keyword(arg='device',value=ast.Attribute(
                    value=ast.Name(id='x_pred_coords',ctx=ast.Load()),attr='device',ctx=ast.Load())))
            return node
    tree = Rewrite().visit(tree)
    if sorted(appended) != sorted(lists) or sorted(stacked) != sorted(lists):
        raise ValueError('confidence output coverage changed')
    body = tree.body[0].body
    markers = [i for i,node in enumerate(body) if isinstance(node,ast.Assign)
        and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
        and node.targets[0].id=='plddt_preds' and isinstance(node.value,ast.IfExp)
        and isinstance(node.value.body,ast.Call)]
    if len(markers)!=1: raise ValueError('confidence final stack boundary changed')
    body[markers[0]:markers[0]]=[ast.Delete(targets=[ast.Name(id='z_trunk',ctx=ast.Del())])]
    loop = [node for node in body if isinstance(node,ast.For) and isinstance(node.target,ast.Name)
            and node.target.id=='i']
    if len(loop)!=1: raise ValueError('confidence sample loop changed')
    loop[0].body.append(ast.Delete(targets=[ast.Name(id=name,ctx=ast.Del())for name in
        ('plddt_pred','pae_pred','pde_pred','resolved_pred')]))
    namespace=dict(original.__globals__,_capacity_offload_output=offload,_capacity_stack_output=stack)
    ast.fix_missing_locations(tree)
    exec(compile(tree,'<capacity-confidence-output-lifetime>','exec'),namespace)
    return namespace[original.__name__]


def install_output(owner, torch):
    original=owner.forward
    stats=dict(arrays=0,bytes=0)
    def offload(value):
        stats['arrays']+=1; stats['bytes']+=value.numel()*value.element_size()
        return value.to('cpu',non_blocking=False)
    def stack(values,dim,device):
        return torch.stack(values,dim=dim).to(device=device,non_blocking=False)
    candidate=compile_output_forward(original,offload,stack)
    def forward(self,*args,**kwargs):
        if self.training or torch.is_grad_enabled():return original(self,*args,**kwargs)
        return candidate(self,*args,**kwargs)
    owner.forward=forward
    def restore():
        if owner.forward is not forward:raise RuntimeError('confidence output scope ownership changed')
        owner.forward=original
        print('LIFERNEL_CP_CONFIDENCE_OUTPUT_LIFETIME='+json.dumps(dict(**stats,restored=True,
            scope='CPU_storage_only_same_output_order_dtype_device')),flush=True)
    return restore
