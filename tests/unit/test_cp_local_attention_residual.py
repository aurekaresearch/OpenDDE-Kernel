"""Exercise the actual starting-attention forward tail with fixed updates."""
from types import SimpleNamespace
import importlib.util

import pytest
import torch

if importlib.util.find_spec('opendde') is None:
    pytest.skip('requires the optional fixed OpenDDE consumer',allow_module_level=True)


def test_actual_work_sharing_source_pins_accept_current_vendor():
    from opendde_kernel.integrations.cp_owned_transition import CPOwnedTransitionControl
    from opendde_kernel.integrations.cp_owned_trimul import CPOwnedTriMulControl
    assert CPOwnedTransitionControl(torch).owner is CPOwnedTriMulControl(torch).owner


@pytest.mark.parametrize('cp',[1,2,3,4,8])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('cache',[False,True])
@pytest.mark.parametrize('ending',[False,True])
def test_owned_residual_matches_full_arithmetic_and_keeps_padding(cp,dtype,cache,ending,monkeypatch):
    from opendde_kernel._vendor.opendde_foldcp import pairformer as p
    monkeypatch.setattr(torch.cuda,'get_rng_state',lambda *a: torch.get_rng_state())
    monkeypatch.setattr(p,'_save_pair_inputs',lambda *a: None)
    monkeypatch.setattr(p,'_take_cached_pair_update',lambda *a: None)
    monkeypatch.setattr(p,'_cache_dropped_pair_updates_enabled',lambda:cache)
    monkeypatch.setattr(p,'_local_triangle_attention_start_forward_enabled',lambda *a:False)
    monkeypatch.setattr(p,'_resolve_full_mask',lambda *a:torch.ones(17,17))
    monkeypatch.setattr(p.dist,'get_world_size',lambda *a:cp)
    monkeypatch.setattr(p,'_bound_triangle_attention_chunk_to_actual_shape',lambda x,chunk,**k:chunk)
    monkeypatch.setattr(p,'_mask_is_all_ones',lambda *a:True)
    monkeypatch.setenv('FOLDCP_P8_ATTENTION_CAPACITY','0')
    monkeypatch.setattr(p,'_attention_core_auto_safe',lambda *a,**k:False)
    monkeypatch.setattr(p,'_shard_attention_core_enabled',lambda *a,**k:False)
    monkeypatch.setattr(p,'_lifernel_residual_fusion',lambda *a:False)
    monkeypatch.setattr(p,'_record_pair_update',lambda kind,out:out)
    monkeypatch.setattr(p,'_record_pair_update_payload',lambda kind,update,out:out)
    monkeypatch.setattr(p,'dropout_add_rowwise',lambda x,u,*a:x+u)
    monkeypatch.setattr(p,'dropout_add_rowwise_with_update',lambda x,u,*a:(x+u,u))
    torch.manual_seed(101)
    full=torch.randn(17,17,8).to(dtype)
    update=torch.randn_like(full)
    monkeypatch.setattr(p,'_gather_pair_rows_no_autograd',lambda *a:full)
    monkeypatch.setattr(p,'_call_triangle_attention_compat',lambda *a,**k:
        update.transpose(0,1).contiguous() if ending else update)
    local_size=(17+cp-1)//cp
    with torch.no_grad():
        for rank in range(cp):
            start=rank*local_size;valid=max(0,min(local_size,17-start))
            spec=SimpleNamespace(local_size=local_size,valid_rows=valid,row_start=start)
            local=p._local_pair_rows(full,full,spec)
            saved=local.clone()
            outputs=[]
            for enabled in ('0','1'):
                monkeypatch.setenv('LIFERNEL_CP_LOCAL_ATTENTION_RESIDUAL',enabled)
                owner=(p._ExactTriangleAttentionEndResidual if ending else p._ExactTriangleAttentionResidual)
                outputs.append(owner.forward(SimpleNamespace(),local,None,None,
                    SimpleNamespace(mha=SimpleNamespace(no_heads=2)),spec,None,'bioir',None,0.25,False))
            assert torch.equal(*outputs)
            assert torch.equal(local,saved)
            if valid<local_size:
                assert torch.count_nonzero(outputs[1][valid:])==0
