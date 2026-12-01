import gc
import weakref

import pytest
import torch

from opendde_kernel.ops.template_trimul_source import SourceTemplateTriMulMember


def make_module():
    TriangleMultiplicationOutgoing = pytest.importorskip(
        "opendde.model.triangular.triangular").TriangleMultiplicationOutgoing
    return TriangleMultiplicationOutgoing(64, 64).eval()


def test_source_cache_retains_original_fp32_parameters_and_reuses_derived_weights():
    m = make_module()
    original = tuple(m.parameters())
    member = SourceTemplateTriMulMember(m)
    packed = member._packed_weights()
    assert packed is member._packed_weights()
    assert member.builds == 1
    assert all(x.dtype == torch.bfloat16 and x.is_contiguous() for x in packed.values())
    assert all(p.dtype == torch.float32 for p in m.parameters())
    assert all(a is b for a, b in zip(original, m.parameters()))


def test_source_cache_rebuilds_for_same_version_parameter_replacement():
    m = make_module()
    member = SourceTemplateTriMulMember(m)
    packed = member._packed_weights()
    old = weakref.ref(m.linear_a_g.weight)
    m.linear_a_g.weight = torch.nn.Parameter(m.linear_a_g.weight.detach().clone() + 1)
    gc.collect()
    assert old() is not None
    new = member._packed_weights()
    assert new is not packed and member.builds == 2
    assert torch.equal(new['gi'][:64], m.linear_a_g.weight.to(torch.bfloat16))


def test_source_cache_rebuilds_for_in_place_updates_and_same_object_storage_rebinding():
    m = make_module()
    member = SourceTemplateTriMulMember(m)
    packed = member._packed_weights()
    with torch.no_grad():
        m.linear_z.weight.add_(1)
    updated = member._packed_weights()
    assert updated is not packed and member.builds == 2
    m.linear_z.weight.data = m.linear_z.weight.data.clone() + 2
    rebound = member._packed_weights()
    assert rebound is not updated and member.builds == 3
    assert torch.equal(rebound['po'], m.linear_z.weight.to(torch.bfloat16))


def test_source_member_cpu_input_declines_without_silently_running_torch():
    member = SourceTemplateTriMulMember(make_module())
    with torch.no_grad(), pytest.raises(ValueError, match='input_layout_dtype'):
        member(torch.zeros(4, 4, 64, dtype=torch.bfloat16))
