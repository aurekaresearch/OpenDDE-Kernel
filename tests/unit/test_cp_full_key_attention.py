import gc
import os
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from opendde_kernel.integrations import cp_full_key_attention as member


class Group:
    pass


@pytest.mark.parametrize('alias',[False,True])
def test_chunked_core_only_reuses_disjoint_dead_query(alias):
    from opendde_kernel.ops import flashpairformer_attention as flash
    q=torch.arange(1*7*4*2*2).reshape(1,7,4,2,2).float()
    k=q if alias else q.clone()+1
    v=q.clone()+2
    original=q.clone();calls=[]
    def core(a,b,c,*args,**kwargs):
        calls.append(a.shape[1])
        return a+b+c
    state=dict(core_calls=0,shapes={})
    with torch.no_grad(),patch.dict(os.environ,{'LIFERNEL_CP_FULL_KEY_CORE_ROWS':'3'}), \
         patch.object(flash,'_validate'),patch.object(flash,'_forward',side_effect=core):
        actual=member._core(state,q,k,v,torch.ones(1,7,4),torch.zeros(1,2,4,4))
    torch.testing.assert_close(actual,original+k+v,rtol=0,atol=0)
    assert calls==([7] if alias else [3,3,1])
    assert (actual is q)==(not alias)
    if alias:torch.testing.assert_close(q,original,rtol=0,atol=0)


def test_default_off_and_invalid_flag_do_not_touch_model_or_group():
    with patch.dict(os.environ,{"LIFERNEL_CP_FULL_KEY_ATTENTION":"0"}):
        assert member.try_update(None,None,None,None,group=None,ending=False,policy=None,training=False) is None
    with patch.dict(os.environ,{"LIFERNEL_CP_FULL_KEY_ATTENTION":"bad"}),pytest.raises(ValueError):
        member.try_update(None,None,None,None,group=None,ending=False,policy=None,training=False)


def test_group_state_is_weak_and_never_retains_tensors():
    group=Group()
    row=member._state(group,2,0)
    assert not any(torch.is_tensor(x) for x in row.values())
    assert group in member._STATES
    reference=weakref.ref(group)
    del group
    gc.collect()
    assert reference() is None
    assert member._state(object(),2,0) is None


def test_capability_consensus_is_cached_and_peer_refusal_is_collective():
    from opendde_kernel.ops import flashpairformer_attention as flash
    group=Group();state=member._state(group,2,0);calls=[]
    def reduce(flag,**kwargs):
        calls.append(kwargs["group"]);flag.zero_()
    fake=SimpleNamespace(all_reduce=reduce,ReduceOp=SimpleNamespace(MIN=object()))
    with patch.object(flash,"flashpairformer_available",return_value=True):
        assert not member._agree_member(state,torch.zeros(1),group,torch,fake)
        assert not member._agree_member(state,torch.zeros(1),group,torch,fake)
    assert calls==[group] and state["support_checked"]


def test_fp32_keeps_parent_contract_before_cuda_or_data_collectives():
    group=Group();module=SimpleNamespace(training=False)
    with patch.dict(os.environ,{"LIFERNEL_CP_FULL_KEY_ATTENTION":"1"}), \
         patch.object(dist,"get_world_size",return_value=2),patch.object(dist,"get_rank",return_value=0), \
         torch.no_grad():
        assert member.try_update(module,torch.zeros(2,3,4),None,None,
            group=group,ending=False,policy=None,training=False) is None
    assert member._STATES[group]["retained"]=={"input_dtype:torch.float32":1}


def test_inference_core_cannot_override_backward_policy():
    from opendde_kernel.distributed import bioir_ring as ring
    weights={"triangle_bias_weight":torch.empty(2,4),"q_weight":torch.empty(64,4)}
    params=tuple(weights.get(name,torch.empty(4)) for name in ring._TRIANGLE_WEIGHT_NAMES)
    with torch.enable_grad(),pytest.raises(ValueError,match="differentiable"):
        ring._training_local_rows_bioir_update(torch.empty(2,3,4),None,params,None,
            eps=1e-5,inference_core=lambda *a,**k:None)


def worker(rank,size,path,n):
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=f"file://{path}",rank=rank,world_size=size)
    try:
        from opendde_kernel.distributed import bioir_ring as ring
        from opendde_kernel.integrations import opendde_bioir_pairformer as bridge
        from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import make_pair_row_shard_spec
        row=make_pair_row_shard_spec(n,group=dist.group.WORLD)
        execution=bridge._execution_from_opendde_training(dist.group.WORLD,row)
        shard=execution.shard_spec
        assert member._state(dist.group.WORLD,size,rank) is not None
        full=torch.arange(n*n*2).reshape(n,n,2).float();mask=(torch.arange(n*n).reshape(n,n)%3!=0).float()
        local=full[shard.start:shard.stop].contiguous();local_mask=mask[shard.start:shard.stop].contiguous()
        core=lambda *a,**k:None
        def shell(x,m,params,execution,**kwargs):
            assert kwargs["inference_core"] is core
            assert os.environ["LIFERNEL_TRAINING_FORWARD_ENGINE"]=="two-pass"
            return x+3*m[...,None]+torch.arange(n)[None,:,None]
        with patch.object(ring,"_training_local_rows_bioir_update",side_effect=shell), \
             patch.dict(os.environ,{"LIFERNEL_TRAINING_FORWARD_ENGINE":"two-pass"}):
            for ending in (False,True):
                out=member._row_update(local,local_mask,(),execution,ending=ending,eps=1e-5,ring=ring,core=core)
                axis=torch.arange(n)[:,None,None] if ending else torch.arange(n)[None,:,None]
                torch.testing.assert_close(out,(full+3*mask[...,None]+axis)[shard.start:shard.stop],rtol=0,atol=0)
    finally:dist.destroy_process_group()


@pytest.mark.parametrize("size,n",[(2,5),(3,7),(4,7)])
def test_actual_ragged_exchange_and_no_global_engine_mutation(tmp_path,size,n):
    mp.start_processes(worker,args=(size,str(tmp_path/"init"),n),nprocs=size,join=True,start_method="fork")
