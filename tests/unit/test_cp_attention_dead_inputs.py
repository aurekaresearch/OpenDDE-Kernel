"""No-grad attention input lifetime contract; arithmetic stays unchanged."""
import ast
from pathlib import Path


def function():
    path=Path(__file__).parents[2]/'src/opendde_kernel/distributed/bioir_ring.py'
    return next(n for n in ast.parse(path.read_text()).body
                if isinstance(n,ast.FunctionDef) and n.name=='_training_local_rows_bioir_update')


def test_dead_attention_inputs_are_only_released_for_explicit_inference_core():
    node=function()
    guards=[n for n in node.body if isinstance(n,ast.If) and any(isinstance(x,ast.Delete) for x in n.body)]
    assert len(guards)==1
    guard=guards[0]
    assert ast.unparse(guard.test)=='inference_core is not None'
    assert all(isinstance(x,ast.Delete) for x in guard.body)
    names={target.id for delete in guard.body for target in delete.targets}
    assert names=={'query','key','value','padded_mask','triangle_bias','local_bias_projection','full_bias_projection'}
    later=node.body[node.body.index(guard)+1:]
    assert not any(isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load) and x.id in names
                   for statement in later for x in ast.walk(statement))


def test_explicit_core_rejects_grad_and_backward_before_attention_input_release():
    node=function()
    text=ast.unparse(node)
    assert 'if consistent_backward or torch.is_grad_enabled():' in text
    assert text.index('an inference core cannot replace a differentiable attention path') < text.index('del query')
