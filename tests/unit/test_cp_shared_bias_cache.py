"""A CP bias cache must not eagerly build and discard a full token bias."""
from contextvars import ContextVar
from types import SimpleNamespace

import pytest

from opendde_kernel.integrations.opendde_bioir_modules import _prepare_bioir_diffusion_shared_cache


@pytest.mark.parametrize('owned', [False, True])
def test_prepared_bias_bypasses_full_pair_preparation(owned):
    calls=[]
    def full(pair):
        calls.append(pair)
        return 'full-bias'
    atom=SimpleNamespace(
        prepare_pair_biases=lambda *args:'atom-bias',
        prepare_reduction=lambda *args:'reduction',
        prepare_conditioning=lambda *args:'conditioning')
    delegate=SimpleNamespace(atom_attention_encoder=atom,atom_attention_decoder=atom,
        diffusion_conditioning=SimpleNamespace(prepare_single=lambda *args:'single'),
        diffusion_transformer=SimpleNamespace(prepare_pair_biases=full,conditioning_weights=lambda:None))
    marker=object()
    cache=dict(pair_z=marker,atom_c_l=SimpleNamespace(shape=(7,8)),
        atom_p_lm=SimpleNamespace(shape=(1,2,3)),attn_metadata=None,n_token=7)
    owner=object() if owned else None
    result=_prepare_bioir_diffusion_shared_cache(delegate,cache,
        {'atom_to_token_idx':None},None,None,ContextVar('test-bias',default=None),
        token_pair_biases=owner)
    if owned:
        assert calls == []
        assert result['token_pair_biases'] is owner
    else:
        assert calls == [marker]
        assert result['token_pair_biases'] == 'full-bias'
