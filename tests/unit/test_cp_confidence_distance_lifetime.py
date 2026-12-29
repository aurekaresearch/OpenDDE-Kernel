from types import SimpleNamespace

import pytest
import torch

from opendde_kernel.integrations._capacity import v040_confidence_distance_lifetime as patch


def source(self, z_pair):
    z_pair = z_pair + self.linear_no_bias_d(z_pair)
    z_pair = z_pair + self.linear_no_bias_d_wo_onehot(z_pair)
    return z_pair


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_only_private_second_result_is_mutated_and_all_samples_match(dtype):
    module = SimpleNamespace(training=False, linear_no_bias_d=lambda x: x*0.125,
                             linear_no_bias_d_wo_onehot=lambda x: x*0.25)
    method = patch.compile_method(source, lambda owner, pair, update:
        patch.add_private_distance(owner, pair, update, torch))
    original = torch.arange(3*7*5).reshape(3,7,5).to(dtype)/19
    saved = original.clone()
    with torch.no_grad():
        for _ in range(5):
            assert torch.equal(method(module, original), source(module, original))
            assert torch.equal(original, saved)


def test_autograd_views_and_training_keep_functional_addition():
    owner = SimpleNamespace(training=False)
    original = torch.arange(20.).reshape(4,5)
    with torch.no_grad():
        output = patch.add_private_distance(owner, original, torch.ones_like(original), torch)
        assert output.data_ptr() != original.data_ptr()
    value = original.clone().requires_grad_()
    result = patch.add_private_distance(owner, value, torch.ones_like(value), torch)
    result.sum().backward()
    assert torch.equal(value.grad, torch.ones_like(value))
    owner.training = True
    with torch.no_grad():
        result = patch.add_private_distance(owner, value.detach().clone(), torch.ones_like(value), torch)
        assert torch.equal(result, original + 1)


def test_missing_distance_add_is_not_rewritten():
    def no_add(self, z_pair):
        return z_pair

    with pytest.raises(ValueError, match="confidence addition"):
        patch.compile_method(no_add, lambda *a: None)


def test_fixed_consumer_head_streaming_installs_and_restores(monkeypatch):
    import importlib.util
    if importlib.util.find_spec('opendde') is None:
        pytest.skip('requires the optional fixed OpenDDE consumer')
    from opendde.model.modules.confidence import ConfidenceHead
    original=ConfidenceHead.memory_efficient_forward
    monkeypatch.setenv('LIFERNEL_CP_CONFIDENCE_HEAD_ROWS','3')
    monkeypatch.setenv('LIFERNEL_CP_CONFIDENCE_DISTANCE_INPLACE','0')
    restore=patch.install(ConfidenceHead,torch)
    try:
        assert ConfidenceHead.memory_efficient_forward is not original
    finally:
        restore()
    assert ConfidenceHead.memory_efficient_forward is original


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('symmetric',[False,True])
def test_rowwise_heads_keep_fp32_sum_and_original_input(dtype,symmetric):
    torch.manual_seed(101)
    module=SimpleNamespace(pae_ln=torch.nn.LayerNorm(8),pde_ln=torch.nn.LayerNorm(8),
        linear_no_bias_pae=torch.nn.Linear(8,5,bias=False),
        linear_no_bias_pde=torch.nn.Linear(8,5,bias=False))
    value=torch.randn(13,13,8).to(dtype)
    saved=value.clone()
    with torch.no_grad():
        actual=patch.project_head_rows(module,value,torch,rows=3,symmetric=symmetric)
        x=value.float()
        expected=(module.linear_no_bias_pde(module.pde_ln(x+x.transpose(0,1)))
            if symmetric else module.linear_no_bias_pae(module.pae_ln(x)))
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)
    assert actual.dtype==torch.float32 and torch.equal(value,saved)


def source_with_upcast(self,z_pair,compute=True):
    z_pair=z_pair+self.linear_no_bias_d_wo_onehot(z_pair)
    if compute:
        z_pair=z_pair.to(torch.float32)
    pae=self.linear_no_bias_pae(self.pae_ln(z_pair))
    pde=self.linear_no_bias_pde(self.pde_ln(z_pair+z_pair.transpose(-2,-3)))
    return pae,pde


def test_streaming_moves_pair_cast_into_each_head_without_lowering_precision():
    torch.manual_seed(101)
    module=SimpleNamespace(linear_no_bias_d_wo_onehot=lambda x:x*.25,
        pae_ln=torch.nn.LayerNorm(8),pde_ln=torch.nn.LayerNorm(8),
        linear_no_bias_pae=torch.nn.Linear(8,5,bias=False),linear_no_bias_pde=torch.nn.Linear(8,5,bias=False))
    observed=[]
    def head(owner,value,symmetric):
        observed.append(value.dtype)
        return patch.project_head_rows(owner,value,torch,rows=3,symmetric=symmetric)
    changed=patch.compile_method(source_with_upcast,lambda owner,x,y:x+y,
        head_projection=head,stream_pair_cast=True)
    value=torch.randn(13,13,8).bfloat16()
    with torch.no_grad():
        actual=changed(module,value)
        ref=source_with_upcast(module,value)
    assert observed==[torch.bfloat16,torch.bfloat16]
    for x,y in zip(actual,ref):
        assert x.dtype==torch.float32
        torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-6)


def test_distance_add_preserves_caller_input_and_saved_pair():
    def input_pair(self, z_pair, distance):
        z_pair = z_pair + self.linear_no_bias_d_wo_onehot(distance)
        return z_pair

    def saved_pair(self, z_pair, distance):
        z_pair = z_pair + self.linear_no_bias_d(distance)
        saved = z_pair
        z_pair = z_pair + self.linear_no_bias_d_wo_onehot(distance)
        return saved, z_pair

    module = SimpleNamespace(training=False, linear_no_bias_d=lambda x: x,
                             linear_no_bias_d_wo_onehot=lambda x: x * 2)
    with torch.no_grad():
        for method in (input_pair, saved_pair):
            changed = patch.compile_method(method, lambda owner, pair, update:
                                           patch.add_private_distance(owner, pair, update, torch))
            z = torch.ones(2)
            distance = torch.full_like(z, 3)
            expected = method(module, z.clone(), distance)
            torch.testing.assert_close(changed(module, z, distance), expected)
            torch.testing.assert_close(z, torch.ones_like(z))
