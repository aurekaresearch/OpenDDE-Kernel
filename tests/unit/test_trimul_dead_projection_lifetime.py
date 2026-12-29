"""Static no-use-after-release and arithmetic-invariance checks; GPU checks separate."""
import ast
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
REL='src/opendde_kernel/_vendor/fpf_trimul/kernels.py'

def function(text):
    return next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='trimul_forward')

def release(node):
    return isinstance(node,ast.If) and any(isinstance(n,ast.Delete) and
        {v.id for v in n.targets}=={'a','b','ab'} for n in node.body)

def test_no_uses_after_last_contraction():
    fn=function((ROOT/REL).read_text())
    idx=next(i for i,n in enumerate(fn.body) if release(n))
    assert ast.dump(fn.body[idx].test)==ast.dump(ast.parse('key is None',mode='eval').body)
    assert not any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id in {'a','b','ab'}
        for stmt in fn.body[idx+1:] for n in ast.walk(stmt))
    assert any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='empty'
        for stmt in fn.body[idx+1:] for n in ast.walk(stmt))

def test_release_only_discards_completed_projection_buffers():
    fn = function((ROOT / REL).read_text())
    steps = [node for node in fn.body if release(node)]
    assert len(steps) == 1
    assert len(steps[0].body) == 1
    assert not steps[0].orelse
    assert isinstance(steps[0].body[0], ast.Delete)
    contraction = fn.body[fn.body.index(steps[0]) - 1]
    calls = [ast.unparse(n) for n in ast.walk(contraction) if isinstance(n, ast.Call)]
    assert "torch.matmul(a, b.transpose(-1, -2), out=x)" in calls
    assert "torch.matmul(a.transpose(-1, -2), b, out=x)" in calls
    assert any(call.startswith("_k_contract[grid_b](a, b, x, Np,") for call in calls)


def test_served_output_ln_allocation_is_after_projection_release():
    fn=function((ROOT/REL).read_text())
    source=ast.unparse(fn)
    assert 'defer_output_ln=key is None' in source
    assert source.index('del a, b, ab') < source.index('if xo is None:')


def test_diagnostic_plane_cache_is_unchanged_and_served_output_can_be_deferred():
    module=ast.parse((ROOT/REL).read_text())
    planes=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='_planes')
    class Tensor:
        def __getitem__(self,index):return self
        def zero_(self):return self
    class FakeTorch:
        float32=object()
        def __init__(self):self.allocations=[]
        def empty(self,*shape,**kwargs):self.allocations.append(shape);return Tensor()
    torch=FakeTorch();ns=dict(torch=torch,_BUF={})
    exec(compile(ast.Module(body=[planes],type_ignores=[]),'<planes-contract>','exec'),ns)
    fn=ns['_planes']
    values=fn(4,8,7,'dtype','device',None,False,True,defer_output_ln=True)
    assert len(torch.allocations)==3 and values[-1] is None
    torch.allocations.clear()
    values=fn(4,8,7,'dtype','device','diagnostic',False,True)
    assert len(torch.allocations)==4 and values[-1] is not None
    torch.allocations.clear()
    assert fn(4,8,7,'dtype','device','diagnostic',False,True)==values
    assert not torch.allocations
    torch.allocations.clear()
    values=fn(4,8,7,'dtype','device',None,False,True,defer_output_ln=True,reuse_input_ln=True)
    assert len(torch.allocations)==2 and values[1] is None and values[-1] is None


def test_input_ln_reuse_is_opt_in_and_has_identical_recomputation():
    fn=function((ROOT/REL).read_text())
    source=ast.unparse(fn)
    assert 'LIFERNEL_FPF_RECOMPUTE_INPUT_LN' in source
    assert 'key is None and (not torch.is_grad_enabled())' in source
    assert 'not fp8' in source and 'not native_math' in source
    assert source.index('x = xin.reshape(C, Np, Np)') < source.index('torch.matmul(a, b.transpose')
    assert source.index('del a, b, ab') < source.index('xin = torch.empty(Np * Np, C')
    calls=[ast.dump(n) for n in ast.walk(fn) if isinstance(n,ast.Call)
           and isinstance(n.func,ast.Subscript) and isinstance(n.func.value,ast.Name)
           and n.func.value.id=='_k_ln_rows']
    assert len(calls)==2 and calls[0]==calls[1]
