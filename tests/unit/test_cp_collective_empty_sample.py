"""Zero-output ranks participate in shared bias collectives without publishing extras."""
from types import SimpleNamespace
import pytest
from opendde_kernel.integrations._capacity.v040_sample_sharding_candidate import denoise_sharded


@pytest.mark.parametrize('force',[False,True])
def test_empty_rank_discards_dummy_prediction(force):
    torch=pytest.importorskip('torch')
    x=torch.arange(12,dtype=torch.float32).reshape(1,4,3);t=torch.ones(1)
    calls=[]
    def denoiser(**kwargs):calls.append(kwargs);return kwargs['x_noisy']*2
    def gather(parts,padded,group):
        assert torch.equal(padded,torch.zeros_like(padded))
        parts[0].copy_(x*2);parts[1].zero_()
    receipt=dict(calls=0,local_samples=0,global_samples=0)
    output=denoise_sharded(denoiser,dict(x_noisy=x,t_hat_noise_level=t),torch,
        SimpleNamespace(all_gather=gather),None,1,2,receipt,force_collective=force)
    assert torch.equal(output,x*2)
    assert len(calls)==int(force)
    assert receipt['local_samples']==0 and receipt['global_samples']==1
    assert receipt.get('discarded_collective_calls',0)==int(force)
