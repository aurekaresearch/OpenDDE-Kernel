import hashlib,inspect
import pytest
torch=pytest.importorskip('torch')
from opendde_kernel.integrations import cp_bioir_ordered_mean as member
from opendde_kernel.ops import source_ordered_mean

def _aggregate_atom_to_token(x,index,n,reduction=None):
    return x+1

class Encoder(torch.nn.Module):
    def _run_coords(self,x,index,n,reduction=None):
        return _aggregate_atom_to_token(x,index,n,reduction)

@pytest.fixture
def bound(monkeypatch):
    class Mean:
        def __call__(self,x,ids,n):return x.clone()
    monkeypatch.setattr(source_ordered_mean,'SourceOrderedMean',Mean)
    monkeypatch.setattr(member,'EXPECTED',hashlib.sha256(inspect.getsource(Encoder._run_coords).encode()).hexdigest())
    encoder=Encoder().eval();other=Encoder().eval();stats=member.install(encoder)
    return encoder,other,stats

def test_instance_scope_and_dtype_preserved(bound):
    encoder,other,stats=bound
    x=torch.ones(2,3,4,dtype=torch.bfloat16);ids=torch.tensor([[0,0,1],[0,0,1]])
    with torch.no_grad():
        assert torch.equal(encoder._run_coords(x,ids,2),x)
        assert torch.equal(other._run_coords(x,ids,2),x+1)
        assert torch.equal(encoder._run_coords(x.float(),ids,2),x.float()+1)
    assert stats['calls']==1

def test_mismatched_sample_map_and_mutation_rejected(bound):
    encoder,_,_=bound;x=torch.ones(2,3,4,dtype=torch.bfloat16)
    ids=torch.tensor([[0,0,1],[0,0,1]])
    with torch.no_grad():
        encoder._run_coords(x,ids,2)
        ids[1,0]=1
        with pytest.raises(ValueError,match='same atom map'):encoder._run_coords(x,ids,2)

def test_grad_or_training_rejected(bound):
    encoder,_,_=bound;x=torch.ones(2,3,4,dtype=torch.bfloat16);ids=torch.zeros(2,3,dtype=torch.long)
    with pytest.raises(ValueError,match='inference'):encoder._run_coords(x,ids,1)
    encoder.train()
    with torch.no_grad(),pytest.raises(ValueError,match='inference'):encoder._run_coords(x,ids,1)

def test_unknown_source_refused():
    with pytest.raises(ValueError,match='unreviewed'):member.install(Encoder().eval())

def test_duplicate_binding_rejected(bound):
    with pytest.raises(ValueError,match='unbound'):member.install(bound[0])
