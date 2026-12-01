import os
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from opendde_kernel.integrations import cp_full_key_attention as member

def test_row_projection_budget_is_used_by_full_key_member():
    x=torch.zeros(7,11,4);mask=torch.ones(7,11)
    ring=SimpleNamespace()
    with patch.dict(os.environ,{'LIFERNEL_CP_RING_PROJECTION_ROWS':'3'}),patch.object(member,'_bounded_row_update',return_value=x+1) as call:
        result=member._row_update(x,mask,(),None,ending=False,eps=1e-5,ring=ring,core=None)
    assert torch.equal(result,x+1) and call.call_args.kwargs['chunk']==3

def test_invalid_projection_budget_is_rejected():
    with patch.dict(os.environ,{'LIFERNEL_CP_RING_PROJECTION_ROWS':'-1'}),pytest.raises(ValueError):
        member._row_update(torch.zeros(3,4,2),None,(),None,ending=False,eps=1e-5,ring=None,core=None)

def test_only_private_disjoint_exact_storage_output_is_reused():
    rows=torch.zeros(7,11,4);block=torch.ones(3,11,4)
    with torch.no_grad():
        assert member._private_output(rows,block,owned=True) is rows
        assert member._private_output(rows,block,owned=False) is not rows
        assert member._private_output(rows,rows[:3],owned=True) is not rows
        view=torch.zeros(8,11,4)[:7]
        assert member._private_output(view,block,owned=True) is not view
        assert member._private_output(rows,block.double(),owned=True) is not rows
    assert member._private_output(rows,block,owned=True) is not rows

def transpose_worker(rank,size,path):
    from opendde_kernel.distributed.bounded_pair_transpose import exchange
    from opendde_kernel.integrations import opendde_bioir_pairformer as bridge
    from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import make_pair_row_shard_spec
    torch.set_num_threads(1);dist.init_process_group('gloo',init_method=f'file://{path}',rank=rank,world_size=size)
    try:
        spec=make_pair_row_shard_spec(7,group=dist.group.WORLD)
        context=bridge._execution_from_opendde_training(dist.group.WORLD,spec);shard=context.shard_spec
        with torch.no_grad():
            for shape in ((7,7),(7,7,3)):
                full=torch.arange(torch.tensor(shape).prod().item()).reshape(shape).float()
                local=full[shard.start:shard.stop].contiguous();saved=local.clone()
                for budget in (1,512):
                    actual=exchange(local,context,budget=budget)
                    expected=full.transpose(0,1)[shard.start:shard.stop].contiguous()
                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                    padded=exchange(local,context,budget=budget,output_rows=shard.padded_local_size)
                    torch.testing.assert_close(padded[:shard.local_size],expected,rtol=0,atol=0)
                    assert not bool(padded[shard.local_size:].any())
                    torch.testing.assert_close(exchange(actual,context,budget=budget),local,rtol=0,atol=0)
                    torch.testing.assert_close(local,saved,rtol=0,atol=0)
    finally:dist.destroy_process_group()

@pytest.mark.parametrize('size',[2,3,4])
def test_ragged_bounded_transpose_is_bitwise_and_reversible(tmp_path,size):
    mp.start_processes(transpose_worker,args=(size,str(tmp_path/'rendezvous')),nprocs=size,join=True,start_method='fork')
