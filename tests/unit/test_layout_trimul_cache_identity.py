"""Packed-weight cache must follow parameter object/storage replacement."""

from types import SimpleNamespace
import gc
import weakref

import torch
from opendde_kernel.ops import layout_resident_trimul as target


class Packed:
    def __init__(self):
        self.calls = 0

    def pack_weights(self, *values):
        self.calls += 1
        return {"ln_in": values[0], "p_in": values[2], "values": values}


def module():
    m = SimpleNamespace(
        layer_norm_in=torch.nn.LayerNorm(4), layer_norm_out=torch.nn.LayerNorm(4)
    )
    for name in (
        "linear_a_p",
        "linear_b_p",
        "linear_a_g",
        "linear_b_g",
        "linear_z",
        "linear_g",
    ):
        setattr(m, name, torch.nn.Linear(4, 4, bias=False))
    return m


def pack(m, k):
    return target._packed_weights(m, k, torch.bfloat16)


def expected(m):
    return torch.cat([m.linear_a_p.weight, m.linear_b_p.weight]).bfloat16()


def test_unchanged_cache_hits_without_repacking():
    m = module()
    k = Packed()
    first = pack(m, k)
    assert pack(m, k) is first and k.calls == 1
    assert torch.equal(first["p_in"], expected(m))


def test_new_parameter_with_same_version_invalidates():
    m = module()
    k = Packed()
    first = pack(m, k)
    old = m.linear_a_p.weight
    replacement = torch.nn.Parameter(torch.full_like(old, 3.0))
    with torch.no_grad():
        while replacement._version < old._version:
            replacement.add_(0)
    assert replacement._version == old._version
    m.linear_a_p.weight = replacement
    second = pack(m, k)
    assert second is not first and k.calls == 2
    assert torch.equal(second["p_in"], expected(m))
    assert not torch.equal(first["p_in"], second["p_in"])


def test_same_parameter_rebound_storage_invalidates():
    m = module()
    k = Packed()
    first = pack(m, k)
    p = m.linear_a_p.weight
    version = p._version
    address = p.data_ptr()
    p.data = torch.full_like(p, 4.0)
    assert p._version == version and p.data_ptr() != address
    second = pack(m, k)
    assert second is not first and k.calls == 2
    assert torch.equal(second["p_in"], expected(m))


def test_supported_inplace_version_update_invalidates():
    m = module()
    k = Packed()
    first = pack(m, k)
    p = m.linear_a_p.weight
    version = p._version
    with torch.no_grad():
        p.fill_(5.0)
    assert p._version > version
    second = pack(m, k)
    assert (
        second is not first
        and k.calls == 2
        and torch.equal(second["p_in"], expected(m))
    )


def test_norm_dtype_and_projection_stride_changes_invalidate():
    m = module()
    k = Packed()
    first = pack(m, k)
    m.layer_norm_in.weight.data = m.layer_norm_in.weight.data.double()
    second = pack(m, k)
    assert second is not first and second["ln_in"].dtype == torch.float64
    p = m.linear_a_p.weight
    with torch.no_grad():
        p.copy_(torch.arange(16).reshape(4, 4))
    third = pack(m, k)
    p.data = p.data.t()
    fourth = pack(m, k)
    assert fourth is not third and torch.equal(fourth["p_in"], expected(m))


def test_source_math_affine_policy_has_distinct_cache_and_does_not_change_parameters():
    m, k = module(), Packed()
    before = {id(p): (p.dtype, p.data_ptr(), p.detach().clone())
              for owner in (m.layer_norm_in, m.layer_norm_out, m.linear_a_p, m.linear_b_p,
                            m.linear_a_g, m.linear_b_g, m.linear_z, m.linear_g) for p in owner.parameters()}
    default = target._packed_weights(m, k, torch.bfloat16)
    assert default["values"][0].dtype == torch.float32
    source = target._packed_weights(m, k, torch.bfloat16, native_math=True)
    assert source is not default and k.calls == 2
    assert all(source["values"][i].dtype == torch.bfloat16 for i in (0, 1, 4, 5))
    for _ in range(200):
        assert target._packed_weights(m, k, torch.bfloat16, native_math=True) is source
    assert k.calls == 2
    again = target._packed_weights(m, k, torch.bfloat16)
    assert again is not source and again["values"][0].dtype == torch.float32
    for owner in (m.layer_norm_in, m.layer_norm_out, m.linear_a_p, m.linear_b_p,
                  m.linear_a_g, m.linear_b_g, m.linear_z, m.linear_g):
        for parameter in owner.parameters():
            dtype, ptr, value = before[id(parameter)]
            assert parameter.dtype == dtype and parameter.data_ptr() == ptr and torch.equal(parameter, value)


def test_source_cache_refs_hold_replaced_parameter_until_rebuild():
    m, k = module(), Packed()
    old = m.linear_a_p.weight
    watch = weakref.ref(old)
    target._packed_weights(m, k, torch.bfloat16, native_math=True)
    m.linear_a_p.weight = torch.nn.Parameter(old.detach().clone())
    del old
    gc.collect()
    assert watch() is not None
    target._packed_weights(m, k, torch.bfloat16, native_math=True)
    gc.collect()
    assert watch() is None


def test_source_cache_offset_without_version_change_invalidates():
    m, k = module(), Packed()
    first = target._packed_weights(m, k, torch.bfloat16, native_math=True)
    parameter = m.linear_a_p.weight
    version = parameter._version
    parameter.data = torch.empty(17)[1:].view(4, 4)
    assert parameter.storage_offset() == 1 and parameter._version == version
    second = target._packed_weights(m, k, torch.bfloat16, native_math=True)
    assert second is not first and k.calls == 2


def test_legacy_two_element_cache_never_skips_new_source_parameter_ownership():
    m, k = module(), Packed()
    first = target._packed_weights(m, k, torch.bfloat16, native_math=True)
    signature = target._parameter_signature(m, torch.bfloat16, native_math=True)
    # Even a reconstructed matching key cannot qualify an old owner that has
    # no source Parameter references. Preserve it as a negative control.
    m._opendde_kernel_layout_trimul_cache = (signature, first)
    second = target._packed_weights(m, k, torch.bfloat16, native_math=True)
    assert second is not first and k.calls == 2
    cache = m._opendde_kernel_layout_trimul_cache
    assert len(cache) == 3 and any(value is m.linear_a_p.weight for value in cache[2])
