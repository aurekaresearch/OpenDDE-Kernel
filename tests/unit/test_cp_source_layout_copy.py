"""CPU guard/fallback contracts; real CUDA equality is a separate gate."""
import ast
import platform
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def copy():
    # requirements/test.txt requires Triton only on Linux x86_64.
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        pytest.importorskip("triton")
    from opendde_kernel.ops import cp_layout_copy

    return cp_layout_copy


class Planes:
    is_cuda=True
    dtype=torch.bfloat16
    device=torch.device('cuda:0')
    def __init__(self):
        self.data=torch.arange(3*16*32).reshape(3,16,32).to(torch.bfloat16)
        self.shape=self.data.shape; self.ndim=3
    def stride(self):return self.data.stride()
    def __getitem__(self,index):return self.data[index]


class Kernel:
    def __init__(self,error):self.error=error;self.calls=0
    def __getitem__(self,grid):
        def invoke(*args,**kwargs):
            self.calls+=1
            raise self.error
        return invoke


def stats():return dict(triton_calls=0,torch_fallback_calls=0,reasons={})


def test_compiler_resource_failure_retains_source_view_and_caches_admission(monkeypatch, copy):
    copy._DECLINED.clear()
    value=Planes(); report=stats(); kernel=Kernel(copy.OutOfResources(100,1,'shared memory'))
    monkeypatch.setattr(copy,'_channel_to_rows',kernel)
    monkeypatch.setattr(copy.torch,'empty',lambda *args,**kwargs:object())
    expected=value.data[:,:5,:13].permute(1,2,0)
    for _ in range(2):
        assert torch.equal(copy.source_pair_rows(value,5,13,stats=report),expected)
    assert kernel.calls==1 and report==dict(triton_calls=0,torch_fallback_calls=2,reasons={'OutOfResources':2})
    copy._DECLINED.clear()


def test_runtime_memory_fault_is_not_converted_to_a_correctness_fallback(monkeypatch, copy):
    copy._DECLINED.clear()
    kernel=Kernel(RuntimeError('illegal memory access')); report=stats()
    monkeypatch.setattr(copy,'_channel_to_rows',kernel)
    monkeypatch.setattr(copy.torch,'empty',lambda *args,**kwargs:object())
    with pytest.raises(RuntimeError,match='illegal memory access'):
        copy.source_pair_rows(Planes(),5,13,stats=report)
    assert not copy._DECLINED and report==stats()


def test_CPU_tensor_is_not_claimed_as_accelerated(copy):
    with pytest.raises(ValueError,match='CUDA BF16'):
        copy.source_pair_rows(torch.empty(3,16,32,dtype=torch.bfloat16),5,13)


def test_new_keyword_defaults_preserve_the_old_member_contract():
    path=Path(__file__).parents[2]/'src/opendde_kernel/ops/cp_channel_trimul.py'
    functions={node.name:node for node in ast.parse(path.read_text()).body if isinstance(node,ast.FunctionDef)}
    for name in ('finish_compact','owned_channel_cp'):
        args=functions[name].args
        defaults=dict(zip((arg.arg for arg in args.kwonlyargs),args.kw_defaults))
        assert isinstance(defaults['source_layout_copy'],ast.Constant) and defaults['source_layout_copy'].value is False


def test_layout_choice_is_explicit_and_cannot_silently_change_fast_math(monkeypatch):
    from opendde_kernel.integrations.cp_owned_trimul import CPOwnedTriMulControl
    monkeypatch.setenv('LIFERNEL_CP_TRIMUL_NUMERICS','fast')
    monkeypatch.setenv('LIFERNEL_CP_TRIMUL_LAYOUT_COPY','triton')
    with pytest.raises(ValueError,match='source numerical policy'):
        CPOwnedTriMulControl(torch,owner=SimpleNamespace(),channel=True)
    monkeypatch.setenv('LIFERNEL_CP_TRIMUL_NUMERICS','source_canonical')
    control=CPOwnedTriMulControl(torch,owner=SimpleNamespace(),channel=True)
    assert control.report()['output_layout_copy']==dict(requested='triton',triton_calls=0,torch_fallback_calls=0,reasons={})
