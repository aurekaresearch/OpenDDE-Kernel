"""Source contracts for the opt-in inference projection materialization."""
import ast
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]/'src/opendde_kernel'


def test_dispatch_is_only_in_the_starting_inference_boundary():
    tree=ast.parse((ROOT/'distributed/bioir_ring.py').read_text())
    owners=[n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))
            and 'choose_projection_rows(x_local,' in ast.unparse(n)]
    assert owners==['bioir_ring_triangle_attention_update']
    source=ast.unparse(next(n for n in tree.body if isinstance(n,ast.FunctionDef)
        and n.name==owners[0]))
    assert source.index('return _training_ring_attention_update') < source.index('projection_rows =')
    assert 'not torch.is_grad_enabled()' in source
    assert 'not torch.cuda.is_current_stream_capturing()' in source


def test_streamed_helper_does_not_change_dtype_or_key_axis():
    tree=ast.parse((ROOT/'distributed/streamed_ring_update.py').read_text())
    source=ast.unparse(tree)
    assert 'mask_is_left_aligned=mask_is_left_aligned' in source
    assert 'inputs_are_bioir_canonical=True' in source
    assert 'preserve_pair_bias=True' in source
    assert 'part.new_empty((1, heads, x.shape[0], x.shape[1]))' in source
    assert not any(isinstance(n,ast.Attribute) and n.attr in ('to','half','bfloat16') for n in ast.walk(tree))
    assert 'torch.is_grad_enabled()' in source
