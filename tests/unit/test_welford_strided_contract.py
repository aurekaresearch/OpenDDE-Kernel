"""CPU admission/arithmetic contracts, independent of actual GPU evidence."""
import ast
from pathlib import Path
import pytest
import torch
from opendde_kernel.ops import row_layer_norm as row


class FakeCuda(torch.Tensor):
    @property
    def is_cuda(self):
        return True


@pytest.mark.parametrize('layout', ['contiguous', 'transpose', 'slice', 'padded_rows'])
def test_strided_bf16_effective_affine_guard(layout, monkeypatch):
    monkeypatch.setattr(row, 'triton', object())
    base = torch.zeros(4, 6, 512, dtype=torch.bfloat16)
    value = {'contiguous': base, 'transpose': base.transpose(0, 1),
             'slice': base[:, ::2], 'padded_rows': torch.zeros(5, 1024, dtype=torch.bfloat16)[:, :512]}[layout]
    value = value.as_subclass(FakeCuda)
    weight = torch.ones(512, dtype=torch.bfloat16)
    bias = torch.zeros(512, dtype=torch.bfloat16)
    with torch.no_grad():
        assert row.welford_admits(value, weight, bias, 1e-5)
        assert not row.welford_admits(value, weight.float(), bias.float(), 1e-5)
        assert not row.welford_admits(value, weight, bias, 0)
        assert not row.welford_admits(value, weight, bias, float('nan'))
        assert not row.welford_admits(value, weight, bias, 1e-5, torch.float32)
    assert not row.welford_admits(value, weight, bias, 1e-5)


@pytest.mark.parametrize('layout', ['strided_channels', 'unaligned_offset', 'broadcast', 'rank4_strided'])
def test_unqualified_layouts_decline(layout, monkeypatch):
    monkeypatch.setattr(row, 'triton', object())
    value = {
        'strided_channels': torch.zeros(3, 1024, dtype=torch.bfloat16)[:, ::2],
        'unaligned_offset': torch.zeros(3, 514, dtype=torch.bfloat16)[:, 1:513],
        'broadcast': torch.zeros(1, 512, dtype=torch.bfloat16).expand(3, 512),
        'rank4_strided': torch.zeros(2, 3, 4, 512, dtype=torch.bfloat16).transpose(0, 1),
    }[layout].as_subclass(FakeCuda)
    weight = torch.ones(512, dtype=torch.bfloat16)
    with torch.no_grad():
        assert not row.welford_admits(value, weight, weight, 1e-5)


def test_single_row_native_order_math_and_launch_are_unchanged():
    source = Path(row.__file__).read_text()
    functions = {node.name: node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.FunctionDef)}
    def math_body(name):
        return [ast.dump(n, include_attributes=False) for n in functions[name].body
                if not (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'x' for t in n.targets))]
    assert math_body('_welford512') == math_body('_welford512_strided')
    launch = ast.unparse(functions['_run_welford_strided'])
    assert 'num_warps=4' in launch and 'enable_fp_fusion=True' in launch
    assert 'triton.cdiv' not in launch and 'contiguous()' not in launch
    assert 'tl.program_id(0).to(tl.int64)' in ast.unparse(functions['_welford512_strided'])


def test_defaults_remain_off(monkeypatch):
    monkeypatch.delenv('LIFERNEL_WELFORD512', raising=False)
    monkeypatch.delenv('LIFERNEL_SOURCE_NORM', raising=False)
    assert not row.welford_enabled() and not row.source_norm_enabled()
