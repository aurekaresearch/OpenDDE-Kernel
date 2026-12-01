"""Dead-input release must not change projection/core arithmetic or readers."""
import ast
from pathlib import Path


def functions():
    path=Path(__file__).parents[2]/'src/opendde_kernel/distributed/bioir_ring.py'
    return {n.name:n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}


def test_streamed_ending_qkv_die_before_gate_and_are_never_read_again():
    node=functions()['_streaming_two_pass_ending_update']
    loop=next(n for n in node.body if isinstance(n,ast.For) and getattr(n.target,'id',None)=='begin')
    dead=next(n for n in loop.body if isinstance(n,ast.Delete) and
              [getattr(x,'id',None) for x in n.targets]==['query','key','value','lengths'])
    index=loop.body.index(dead)
    assert 'two_pass_attention_split' in ast.unparse(loop.body[index-1])
    assert 'gate = _linear' in ast.unparse(loop.body[index+1])
    assert not any(isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load) and
        x.id in {'query','key','value','lengths'} for n in loop.body[index+1:] for x in ast.walk(n))


def test_ending_layout_copy_dies_after_normalization_without_later_reader():
    node=functions()['bioir_distributed_triangle_attention_ending_update']
    dead=next(n for n in node.body if isinstance(n,ast.Delete) and
              [getattr(x,'id',None) for x in n.targets]==['x_transposed'])
    index=node.body.index(dead)
    assert 'normalized = _layer_norm' in ast.unparse(node.body[index-1])
    assert not any(isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load) and x.id=='x_transposed'
                   for n in node.body[index+1:] for x in ast.walk(n))
