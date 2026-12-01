import torch
import pytest
from opendde_kernel.integrations.source_ordered_bf16_aggregation import (
    ordered_input_mean,install_source_ordered_bf16_aggregation,SourceAggregationDeclined,
)

def test_each_add_rounds_to_bf16_and_empty_token_is_zero():
    x=torch.tensor([[[256.],[1.],[-256.]],[[256.],[1.],[-256.]]],dtype=torch.bfloat16)
    index=torch.zeros(3,dtype=torch.int64)
    actual=ordered_input_mean(x,index,2)
    assert actual.shape==(2,2,1)
    assert torch.equal(actual,torch.zeros_like(actual))
    assert x.float().sum(1)[0,0].item()==1

def test_missing_encoders_decline_without_mutating_model():
    model=torch.nn.Linear(2,2).eval()
    before=dict(model.__dict__)
    with pytest.raises(SourceAggregationDeclined):install_source_ordered_bf16_aggregation(model)
    assert model.__dict__==before
