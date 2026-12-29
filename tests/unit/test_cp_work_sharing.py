import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def test_disabled_context_has_no_torch_or_consumer_import(monkeypatch):
    monkeypatch.delenv('LIFERNEL_CP_LOCAL_ACCELERATION', raising=False)
    monkeypatch.setenv('LIFERNEL_CP_SOURCE_MAIN_PAIR', '1')
    monkeypatch.setenv('LIFERNEL_CP_SOURCE_TRUNK_PAIR', '1')
    before=set(sys.modules)
    member=importlib.import_module('opendde_kernel.integrations.cp_work_sharing')
    with member.work_sharing_context(None):
        pass
    assert 'torch' not in set(sys.modules)-before
    assert 'opendde.model.opendde' not in set(sys.modules)-before


@pytest.mark.parametrize('backend,cp,wanted',[
    ('torch',4,False),('bioir',4,False),('cueq',4,False),
    ('opendde_kernel',1,False),('opendde_kernel',2,True),
    ('opendde_kernel',3,True),('opendde_kernel',4,True),('opendde_kernel',8,True)])
def test_dispatch_never_changes_explicit_references_or_cp1(backend,cp,wanted):
    from opendde_kernel.integrations.cp_work_sharing import enabled
    assert enabled(dict(LIFERNEL_CP_LOCAL_ACCELERATION='1',
        LIFERNEL_INFERENCE_BACKEND=backend,LIFERNEL_CP_SIZE=str(cp))) == wanted


def test_invalid_selection_fails_closed():
    from opendde_kernel.integrations.cp_work_sharing import enabled
    with pytest.raises(ValueError):
        enabled(dict(LIFERNEL_CP_LOCAL_ACCELERATION='auto'))


def test_explicit_source_trunk_cannot_silently_skip_disabled_work_sharing():
    from opendde_kernel.integrations.cp_work_sharing import enabled

    env = dict(LIFERNEL_INFERENCE_BACKEND='opendde_kernel', LIFERNEL_CP_SIZE='4',
               LIFERNEL_CP_SOURCE_TRUNK_PAIR='1', LIFERNEL_CP_LOCAL_ACCELERATION='0',
               LIFERNEL_CP_OWNED_TRUNK_ROWS='1', LIFERNEL_CP_OWNED_DIFFUSION_PAIR='1')
    with pytest.raises(ValueError, match='LIFERNEL_CP_LOCAL_ACCELERATION=1'):
        enabled(env)


def test_numerically_rejected_large_channel_extension_remains_disabled():
    from opendde_kernel.integrations.cp_owned_trimul import guard
    values=dict(outgoing=True,training=False,grad=False,cp=4,ndim=3,bf16=True,
        channels=512,hidden=512,n=2212,cuda=True,autocast=True)
    assert guard(**values)=='size_guard'
    # The structural refiner can exceed the nominal model-token dimension.
    for structural_n in (2128, 4260):
        values['n']=structural_n
        assert guard(**values)=='size_guard'


def test_runtime_does_not_import_test_or_benchmark_modules():
    root=Path(__file__).parents[2]/'src/opendde_kernel'
    paths=[root/'integrations'/name for name in (
        'cp_owned_transition.py','cp_owned_trimul.py','cp_msa_local.py','cp_work_sharing.py')]
    paths.append(root/'ops/cp_channel_trimul.py')
    for path in paths:
        text=path.read_text()
        assert 'from bench_' not in text
        assert 'from cp_' not in text
        assert 'calls != 10' not in text


def test_source_math_and_large_shape_extension_require_explicit_options(monkeypatch):
    from opendde_kernel.integrations.cp_owned_trimul import CPOwnedTriMulControl
    monkeypatch.delenv('LIFERNEL_CP_TRIMUL_NUMERICS', raising=False)
    monkeypatch.delenv('LIFERNEL_CP_TRIMUL_MAX_N', raising=False)
    default = CPOwnedTriMulControl(None, object(), channel=True)
    assert default.numerical_policy == 'fast' and default.maximum_n == 2048
    monkeypatch.setenv('LIFERNEL_CP_TRIMUL_NUMERICS', 'source')
    monkeypatch.setenv('LIFERNEL_CP_TRIMUL_MAX_N', '3072')
    experiment = CPOwnedTriMulControl(None, object(), channel=True)
    assert experiment.numerical_policy == 'source' and experiment.maximum_n == 3072


@pytest.mark.parametrize('name,value', [
    ('LIFERNEL_CP_TRIMUL_NUMERICS', 'unknown'),
    ('LIFERNEL_CP_TRIMUL_MAX_N', '0'),
    ('LIFERNEL_CP_TRIMUL_MAX_N', 'nan')])
def test_invalid_arithmetic_policy_is_rejected(monkeypatch, name, value):
    from opendde_kernel.integrations.cp_owned_trimul import CPOwnedTriMulControl
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        CPOwnedTriMulControl(None, object(), channel=True)


def test_canonical_contraction_is_explicit_and_does_not_promote_large_default(monkeypatch):
    from opendde_kernel.integrations.cp_owned_trimul import CPOwnedTriMulControl
    monkeypatch.setenv('LIFERNEL_CP_TRIMUL_NUMERICS','source_canonical')
    monkeypatch.delenv('LIFERNEL_CP_TRIMUL_MAX_N',raising=False)
    member = CPOwnedTriMulControl(None,object(),channel=True)
    assert member.numerical_policy == 'source_canonical' and member.maximum_n == 2048


def test_actual_n_view_contraction_is_an_independent_opt_in(monkeypatch):
    from opendde_kernel.integrations.cp_owned_trimul import CPOwnedTriMulControl
    monkeypatch.setenv('LIFERNEL_CP_TRIMUL_NUMERICS','source_actual')
    monkeypatch.delenv('LIFERNEL_CP_TRIMUL_MAX_N',raising=False)
    member=CPOwnedTriMulControl(None,object(),channel=True)
    assert member.numerical_policy=='source_actual' and member.maximum_n==2048


def test_source_layout_copy_does_not_change_the_default_policy(monkeypatch):
    from opendde_kernel.integrations.cp_owned_trimul import CPOwnedTriMulControl
    monkeypatch.delenv('LIFERNEL_CP_TRIMUL_LAYOUT_COPY',raising=False)
    monkeypatch.delenv('LIFERNEL_CP_TRIMUL_NUMERICS',raising=False)
    member=CPOwnedTriMulControl(None,object(),channel=True)
    assert member.layout_copy_policy=='torch' and member.numerical_policy=='fast'
    assert member.report()['output_layout_copy']['triton_calls']==0


def test_source_main_pair_is_opt_in(monkeypatch):
    from opendde_kernel.integrations import cp_source_main_pair as member

    monkeypatch.delenv("LIFERNEL_CP_SOURCE_MAIN_PAIR", raising=False)
    assert not member.requested()
    monkeypatch.setenv("LIFERNEL_CP_SOURCE_MAIN_PAIR", "1")
    assert member.requested()
    monkeypatch.setenv("LIFERNEL_CP_SOURCE_MAIN_PAIR", "auto")
    with pytest.raises(ValueError, match="LIFERNEL_CP_SOURCE_MAIN_PAIR"):
        member.requested()


def test_source_main_pair_scope_only_replaces_targeted_attention_and_restores(monkeypatch):
    from opendde_kernel.integrations import cp_source_main_pair as member
    from opendde_kernel.integrations import opendde_bioir_pairformer as adapter

    def original(*args, **kwargs):
        return "outside Main"

    def source(module, z, mask, spec, group, *, ending):
        return "ending" if ending else "starting"

    monkeypatch.setattr(adapter, "_bioir_training_triangle_attention_residual", original)
    monkeypatch.setattr(member, "_owned_attention_residual", source)
    torch = SimpleNamespace(
        bfloat16=object(), is_grad_enabled=lambda: False,
        distributed=SimpleNamespace(get_world_size=lambda group: 4),
    )
    block = SimpleNamespace(
        tri_mul_out=object(), tri_mul_in=object(),
        tri_att_start=SimpleNamespace(training=False), tri_att_end=SimpleNamespace(training=False),
    )
    model = SimpleNamespace(pairformer_stack=SimpleNamespace(blocks=(block,)))
    z = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, ndim=3)
    reports = []
    options = dict(fallback=None, policy=None, triangle_attention="torch",
                   training=False, group=object(), dispatch_observer=reports.append)
    with member.context(model, torch) as (trimul_ids, counts):
        selected = adapter._bioir_training_triangle_attention_residual
        assert trimul_ids == {id(block.tri_mul_out), id(block.tri_mul_in)}
        assert selected(object(), z, None, None, ending=False, **options) == "outside Main"
        assert selected(block.tri_att_start, z, None, None, ending=False, **options) == "starting"
        assert selected(block.tri_att_end, z, None, None, ending=True, **options) == "ending"
        assert counts == {"starting": 1, "ending": 1}
        assert reports == ["fallback", "fallback"]
    assert adapter._bioir_training_triangle_attention_residual is original
    with pytest.raises(RuntimeError, match="injected failure"):
        with member.context(model, torch):
            raise RuntimeError("injected failure")
    assert adapter._bioir_training_triangle_attention_residual is original


def test_source_trunk_selects_msa_and_restores_template_settings(monkeypatch):
    from opendde_kernel.integrations import cp_source_main_pair as member
    from opendde_kernel.integrations import opendde_bioir_pairformer as adapter

    monkeypatch.delenv("LIFERNEL_CP_SOURCE_TRUNK_PAIR", raising=False)
    assert not member.requested(trunk=True)
    monkeypatch.setenv("LIFERNEL_CP_SOURCE_TRUNK_PAIR", "1")
    assert member.requested(trunk=True)
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER", "1")
    monkeypatch.delenv("LIFERNEL_PAIRFORMER_TRIMUL_ROUTE", raising=False)
    monkeypatch.setattr(member, "_owned_attention_residual",
                        lambda module, *args, **kwargs: module)

    def pair_block(c_s):
        return SimpleNamespace(c_s=c_s, tri_mul_out=object(), tri_mul_in=object(),
                               tri_att_start=SimpleNamespace(training=False),
                               tri_att_end=SimpleNamespace(training=False))

    main_block = pair_block(512)
    msa_block = pair_block(0)
    msa = type("MSABlock", (), {"pair_stack": msa_block})()
    model = SimpleNamespace(pairformer_stack=SimpleNamespace(blocks=(main_block,)),
                            msa_module=SimpleNamespace(modules=lambda: (msa,)))
    torch = SimpleNamespace(bfloat16=object(), is_grad_enabled=lambda: False,
                            distributed=SimpleNamespace(get_world_size=lambda group: 4))
    z = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, ndim=3)
    original = adapter._bioir_training_triangle_attention_residual
    with member.context(model, torch, include_msa=True) as (trimul_ids, calls):
        assert trimul_ids == {id(m) for block in (main_block, msa_block)
                             for m in (block.tri_mul_out, block.tri_mul_in)}
        selected = adapter._bioir_training_triangle_attention_residual
        assert selected(msa_block.tri_att_start, z, None, None, ending=False,
                        fallback=None, policy=None, triangle_attention="torch",
                        training=False, group=object()) is msa_block.tri_att_start
        with member.template_context("cueq", "bioir") as options:
            assert options == ("torch", "torch")
            assert os.environ["LIFERNEL_FLASHPAIRFORMER"] == "0"
            assert os.environ["LIFERNEL_PAIRFORMER_TRIMUL_ROUTE"] == "source"
        with pytest.raises(RuntimeError, match="template fault"):
            with member.template_context("cueq", "bioir"):
                raise RuntimeError("template fault")
        assert calls == {"starting": 1, "ending": 0, "template": 1}
        assert os.environ["LIFERNEL_FLASHPAIRFORMER"] == "1"
        assert "LIFERNEL_PAIRFORMER_TRIMUL_ROUTE" not in os.environ
    assert adapter._bioir_training_triangle_attention_residual is original
    with member.template_context("cueq", "bioir") as options:
        assert options == ("cueq", "bioir")


def test_small_source_pair_uses_row_arithmetic_instead_of_fast_size_guard(monkeypatch):
    from opendde_kernel.integrations.cp_owned_trimul import CPOwnedTriMulControl
    from opendde_kernel.ops import cp_source_trimul_rows
    import torch

    module = SimpleNamespace(training=False, c_hidden=512)
    observed = []
    def source(module_arg, value, mask, spec_arg, group):
        observed.append((module_arg, value, mask, spec_arg, group))
        return "source result"
    monkeypatch.setattr(cp_source_trimul_rows, 'source_triangle_rows', source)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda group: 4)
    monkeypatch.setenv('LIFERNEL_CP_OWNED_DIFFUSION_PAIR', '1')
    monkeypatch.setenv('LIFERNEL_CP_DIFFUSION_QUERY_SHARD', '1')
    spec = SimpleNamespace(original_size=100, row_start=0, local_size=25)
    member = CPOwnedTriMulControl(torch, object(), channel=True,
                                 source_actual_modules=(id(module),))
    with torch.no_grad():
        z = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(25, 100, 512))
        result = member.invoke(None, module, z, None, spec, group=object(), training=False)
    assert result == "source result"
    assert len(observed) == member.source_main_calls == member.calls == 1


@pytest.mark.parametrize("n,cp,c,h", [(3,2,32,64), (385,4,384,1536), (383,4,512,2048),
                                      (384,4,512,1024), (725,2,640,2560)])
def test_transition_dispatch_uses_tile_geometry(n, cp, c, h):
    from opendde_kernel.integrations.cp_owned_transition import guard
    kw = dict(n=n, cp=cp, training=False, grad=False, cuda=True, bf16=True,
              autocast=True, ndim=3, channels=c, hidden=h, fp8=False)
    assert guard(**kw) is None
    for field in ("channels", "hidden"):
        assert guard(**{**kw, field:kw[field]-1}) == "geometry"
    assert guard(**{**kw, "training":True}) == "training_or_grad"


@pytest.mark.parametrize("valid", [0, 2, 3])
def test_transition_direct_destination_and_padding(valid):
    torch = pytest.importorskip("torch")
    from opendde_kernel.integrations.cp_owned_transition import CPOwnedTransitionControl
    from opendde_kernel.ops import pair_transition as ops
    ctrl = CPOwnedTransitionControl(torch, owner=object())
    layer = torch.nn.Module()
    layer.layernorm1 = torch.nn.LayerNorm(32).bfloat16()
    layer.linear_no_bias_a = torch.nn.Linear(32,64,bias=False)
    layer.linear_no_bias_b = torch.nn.Linear(32,64,bias=False)
    layer.linear_no_bias = torch.nn.Linear(64,32,bias=False)
    z = torch.randn(7,3,32,dtype=torch.bfloat16).transpose(0,1)
    old = z.clone()
    ref = torch.zeros_like(z)
    with torch.no_grad():
        if valid:
            packed = ops.module_interleaved_weight(layer,torch.bfloat16)
            ref[:valid].copy_(ops.pair_transition_forward(
                z[:valid],lambda x: layer.layernorm1(x),packed,layer.linear_no_bias.weight))
        out = ctrl._write_rows(ops,layer,z,valid)
        assert out.is_contiguous() and torch.equal(out,ref)
        assert torch.equal(old,z) and out.data_ptr()!=z.data_ptr()
        assert ctrl.int8_calls == 0


def test_cp_quantized_pack_scope_and_order():
    torch = pytest.importorskip("torch")
    from opendde_kernel.integrations.cp_owned_transition import CPOwnedTransitionControl
    layer = torch.nn.Module()
    layer.linear_no_bias_a = torch.nn.Linear(32,64,bias=False)
    layer.linear_no_bias_b = torch.nn.Linear(32,64,bias=False)
    owner = SimpleNamespace(distributed_pair_transition=None)
    ctrl = CPOwnedTransitionControl(torch,owner=owner,int8_modules=[layer])
    ops = SimpleNamespace(pack=lambda x:x.clone())
    with ctrl.context(), torch.no_grad():
        pack = ctrl._packed(layer, ops)
        assert torch.equal(pack[:64], layer.linear_no_bias_a.weight)
        assert torch.equal(pack[64:], layer.linear_no_bias_b.weight)
        assert ctrl._packed(layer, ops) is pack
        layer.linear_no_bias_b.weight.add_(1)
        assert ctrl._packed(layer, ops) is not pack
    assert not ctrl.quantized
