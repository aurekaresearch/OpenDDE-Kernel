import pytest
from opendde_kernel.integrations.consumer_contract import call_source_compatible


def test_retired_storage_hints_do_not_require_a_version_number():
    def current(x, *, mask=None):
        return x, mask
    mask = object()
    assert call_source_compatible(current, 'x', mask=mask,
        inplace_safe=True, _inplace_chunk_size=256, _add_with_inplace=False) == ('x', mask)


@pytest.mark.parametrize('name,value', [
    ('mask', object()), ('triangle_attention', 'torch'),
    ('_add_with_inplace', True), ('use_conditioning', False),
    ('pair_z_spec', object()), ('extra_attn_bias', object()),
    ('unknown_tensor', object()), ('chunk_size', 128)])
def test_active_contract_changes_are_not_silently_discarded(name, value):
    calls = []
    def changed(x):
        calls.append(x)
    with pytest.raises(TypeError):
        call_source_compatible(changed, 'x', **{name: value})
    assert not calls


def test_kwargs_contract_keeps_every_argument():
    def extensible(x, **kwargs):
        return kwargs
    value = object()
    assert call_source_compatible(extensible, 'x', unknown=value) == {'unknown': value}


def test_internal_typeerror_is_not_retried_or_swallowed():
    calls = []
    def broken(x):
        calls.append(x)
        raise TypeError('inside consumer')
    with pytest.raises(TypeError, match='inside consumer'):
        call_source_compatible(broken, 'x')
    assert calls == ['x']


def test_explicitly_retired_derived_hint_is_scoped_to_caller():
    def current(x):
        return x
    assert call_source_compatible(current, 'x', removed_hints=('z_token_dim',), z_token_dim=500) == 'x'
    with pytest.raises(TypeError):
        call_source_compatible(current, 'x', z_token_dim=500)


@pytest.mark.parametrize('native', [False, True])
def test_generic_adapter_resolves_capability_without_a_version_label(monkeypatch, native):
    import importlib
    from types import SimpleNamespace
    import sys
    from opendde_kernel.integrations.consumer_contract import create_compatible_opendde_adapter
    class Block:
        def forward(self): pass
    if native:
        Block.forward_foldcp_local = lambda self: None
    module = SimpleNamespace(PairformerBlock=Block, PairformerStack=object)
    original = importlib.import_module
    monkeypatch.setattr(importlib, 'import_module', lambda name:
        module if name == 'opendde.model.modules.pairformer' else original(name))
    calls = []
    def build(**kwargs):
        calls.append(kwargs)
        return 'native' if native else 'nocp'
    monkeypatch.setitem(sys.modules, 'opendde_kernel.integrations.opendde_v1_1_1',
        SimpleNamespace(OpenDDEUnifiedAdapter=build))
    monkeypatch.setitem(sys.modules, 'opendde_kernel.integrations.opendde_stage2_pairformer',
        SimpleNamespace(OpenDDENoCPLocalAdapter=SimpleNamespace(create=build)))
    assert create_compatible_opendde_adapter('policy', trimul_policy='trimul') == ('native' if native else 'nocp')
    assert calls == [dict(policy='policy', trimul_policy='trimul')]


def test_generic_adapter_rejects_missing_capability_before_construction(monkeypatch):
    import importlib
    from types import SimpleNamespace
    from opendde_kernel.integrations.consumer_contract import create_compatible_opendde_adapter
    monkeypatch.setattr(importlib, 'import_module', lambda name: SimpleNamespace())
    with pytest.raises(RuntimeError, match='capability contract unavailable'):
        create_compatible_opendde_adapter('policy')
