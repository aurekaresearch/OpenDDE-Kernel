"""Explicit replica consistency is not permission to suppress invalid values."""
from types import SimpleNamespace
import pytest
torch=pytest.importorskip('torch')
from opendde_kernel.integrations._capacity.v040_sample_sharding_candidate import (
    broadcast_replica_output,denoise_query_replicas)


def test_query_input_and_output_agree_without_mutating_sampler_state():
    x=torch.zeros(5,7,3);t=torch.zeros(5);receipt={};calls=[]
    root_x=torch.ones_like(x)*4;root_t=torch.ones_like(t)*2;root_output=torch.ones_like(x)*8
    queue=[root_x,root_t,root_output]
    group=object()
    def broadcast(value,src,group):
        assert src==17;value.copy_(queue.pop(0));calls.append(tuple(value.shape))
    dist=SimpleNamespace(get_global_rank=lambda group,rank:17,broadcast=broadcast,
        all_reduce=lambda *a,**k:None,ReduceOp=SimpleNamespace(MIN='min'))
    def denoise(**values):
        assert torch.equal(values['x_noisy'],root_x) and torch.equal(values['t_hat_noise_level'],root_t)
        return torch.zeros_like(x)
    with torch.no_grad():result=denoise_query_replicas(denoise,dict(x_noisy=x,t_hat_noise_level=t),torch,dist,group,receipt,agree=True)
    assert torch.equal(result,root_output) and not x.count_nonzero() and not t.count_nonzero()
    assert len(calls)==3 and receipt['replica_output_broadcasts']==1 and receipt['replica_input_broadcasts']==2


def test_nonfinite_replica_is_rejected_before_source_broadcast():
    receipt={}
    def broadcast(*args,**kwargs):raise AssertionError('must not mask a bad replica')
    dist=SimpleNamespace(all_reduce=lambda *a,**k:None,broadcast=broadcast,
        ReduceOp=SimpleNamespace(MIN='min'))
    with torch.no_grad(),pytest.raises(RuntimeError,match='nonfinite denoiser replica'):
        broadcast_replica_output(torch.full((5,7,3),float('nan')),torch,dist,None,receipt)


def test_nonfinite_peer_rejects_even_a_finite_local_output():
    def all_reduce(value,**kwargs):value.zero_()
    dist=SimpleNamespace(all_reduce=all_reduce,ReduceOp=SimpleNamespace(MIN='min'))
    with torch.no_grad(),pytest.raises(RuntimeError,match='nonfinite denoiser replica'):
        broadcast_replica_output(torch.zeros(5,7,3),torch,dist,None,{})


def test_disabled_policy_has_no_new_collectives():
    x=torch.ones(5,7,3);values=dict(x_noisy=x,t_hat_noise_level=torch.ones(5))
    result=denoise_query_replicas(lambda **kw:kw['x_noisy'],values,torch,None,None,{},agree=False)
    assert result is x
