"""CPU communication-contract controls; actual NCCL is qualified separately."""
import pytest
torch=pytest.importorskip('torch')
from opendde_kernel.integrations.cp_owned_pair_cache import PairRows,mark,ownership
from opendde_kernel.integrations.cp_owned_pair_transport import parent_rows,transpose_rows


@pytest.mark.parametrize('size',[1,2,3,4,8])
@pytest.mark.parametrize('n,expanded',[(3,17),(19,37)])
def test_different_rank_parent_queries_and_transpose_use_common_stripes(monkeypatch,size,n,expanded):
    torch.manual_seed(101)
    full=torch.randn(n,n,7)
    parent=torch.randint(n,(expanded,))
    tile=(n+size-1)//size;tile2=(expanded+size-1)//size
    schedule=[]
    for owner in range(size):
        length=max(0,min(tile,n-owner*tile))
        for offset in range(0,length,2):schedule.append((owner,owner*tile+offset,min(2,length-offset)))
    for rank in range(size):
        start=rank*tile;length=max(0,min(tile,n-start))
        source=PairRows(n,start,length,rank,size,None)
        local=mark(full[start:start+length].clone(),source)
        first=rank*tile2;count=max(0,min(tile2,expanded-first))
        target=PairRows(expanded,first,count,rank,size,None)
        cursor=[0]
        def broadcast(stripe,src,group):
            owner,begin,rows=schedule[cursor[0]];cursor[0]+=1
            assert src==owner and group is None
            assert tuple(stripe.shape)==(rows,n,7)
            stripe.copy_(full[begin:begin+rows])
        monkeypatch.setattr(torch.distributed,'broadcast',broadcast)
        with torch.no_grad():
            result=parent_rows(local,parent,target,rows=2)
            assert cursor[0]==len(schedule)
            torch.testing.assert_close(result,full[parent[first:first+count]][:,parent],rtol=0,atol=0)
            assert ownership(result)==target
            cursor[0]=0
            result=transpose_rows(local,rows=2)
            assert cursor[0]==len(schedule)
            torch.testing.assert_close(result,full.transpose(0,1)[start:start+length],rtol=0,atol=0)


def test_transport_rejects_unowned_features():
    with torch.no_grad(),pytest.raises(ValueError):
        parent_rows(torch.zeros(2,3,4),torch.arange(3),PairRows(3,0,2,0,2,None))


def test_transport_rejects_cross_group_requests():
    local=mark(torch.zeros(2,3,4),PairRows(3,0,2,0,2,None))
    with torch.no_grad(),pytest.raises(ValueError):
        parent_rows(local,torch.arange(3),PairRows(3,0,2,1,2,None))
