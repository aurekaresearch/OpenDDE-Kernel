"""The observer must not change the consumed expansion input's lifetime."""
import gc,sys,types,weakref
from unittest.mock import patch
import pytest
from opendde_kernel.integrations._capacity import v040_memory_ledger as ledger


class Value:pass


class Model:
    def generic(self,*args,**kwargs):return 'unchanged'
    get_pairformer_output=prepare_diffusion_cache=run_sample_diffusion_stage=generic
    run_distogram_contact_stage=run_confidence_head_stage=finish_predictions=sample_diffusion=generic

    def expand_to_structural_tokens(self,input_feature_dict,s_inputs,s,z,chunk_size=None):
        ref=self.ref
        assert ref() is z
        z=None;gc.collect()
        assert ref() is None,'observation retained a dead residue pair'
        return input_feature_dict,s_inputs,s,'structural-output'


@pytest.mark.parametrize('positional',[False,True])
def test_observer_releases_consumed_pair(positional,capsys):
    torch=types.ModuleType('torch');dist=types.ModuleType('torch.distributed')
    dist.is_initialized=lambda:False;torch.distributed=dist
    torch.cuda=types.SimpleNamespace(synchronize=lambda:None,mem_get_info=lambda:(9,10),
        memory_allocated=lambda:1,memory_reserved=lambda:2)
    old=Model.expand_to_structural_tokens
    with patch.dict(sys.modules,{'torch':torch,'torch.distributed':dist}):
        undo=ledger.install(Model,torch)
    try:
        model=Model();values=[Value()];model.ref=weakref.ref(values[0])
        if positional:result=model.expand_to_structural_tokens({},None,None,values.pop())
        else:result=model.expand_to_structural_tokens(input_feature_dict={},s_inputs=None,s=None,z=values.pop())
        assert result[-1]=='structural-output'
        assert model.get_pairformer_output()=='unchanged'
        assert '"phase": "end"' in capsys.readouterr().out
    finally:undo()
    assert Model.expand_to_structural_tokens is old
