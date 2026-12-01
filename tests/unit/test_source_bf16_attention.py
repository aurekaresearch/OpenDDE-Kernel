import math
import torch
from opendde_kernel.ops.source_bf16_attention import projected_attention


def test_source_rounding_and_chunk_identity_cpu():
    torch.manual_seed(719)
    q,k,v=[torch.randn(5,2,11,32).bfloat16() for _ in range(3)]
    mask=torch.ones(5,11,dtype=torch.bool);mask[0]=False;mask[2,-3:]=False
    bias=torch.randn(1,2,11,11).bfloat16().float()
    saved=[x.clone() for x in (q,k,v,bias)]
    with torch.no_grad():
        logits=(q/math.sqrt(32))@k.transpose(-1,-2)
        logits+=(1e9*(mask.to(q.dtype)-1))[:,None,None,:]
        logits+=bias
        expected=torch.softmax(logits,-1)@v
        actual=projected_attention(q,k,v,mask,bias,outer_chunk=2)
    assert torch.equal(actual,expected)
    assert all(torch.equal(a,b) for a,b in zip(saved,(q,k,v,bias)))
