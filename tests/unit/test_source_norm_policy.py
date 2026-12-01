"""The source policy preserves native affine semantics and is explicitly opt-in."""
import os
from unittest.mock import patch
import torch
from opendde_kernel.ops import row_layer_norm as row


def test_source_norm_default_off():
    with patch.dict(os.environ, {}, clear=True):
        assert not row.source_norm_enabled()


def test_source_norm_preserves_fp32_affine_cpu():
    x=torch.linspace(-3,3,128*7,dtype=torch.bfloat16).reshape(7,128)
    w=torch.linspace(.83,1.27,128,dtype=torch.float32)
    b=torch.linspace(-.11,.17,128,dtype=torch.float32)
    with patch.dict(os.environ, {'LIFERNEL_SOURCE_NORM':'1'}), torch.no_grad():
        actual=row.layer_norm_rows(x,w,b,1e-5)
        expected=torch.nn.functional.layer_norm(x,(128,),w,b,1e-5)
    assert torch.equal(actual,expected)


def test_source_norm_noncontiguous_bf16_affine_cpu():
    x=torch.linspace(-2,2,3*5*64,dtype=torch.bfloat16).reshape(3,5,64).transpose(0,1)
    w=torch.linspace(.8,1.2,64,dtype=torch.bfloat16)
    b=torch.linspace(-.2,.2,64,dtype=torch.bfloat16)
    with patch.dict(os.environ, {'LIFERNEL_SOURCE_NORM':'1'}), torch.no_grad():
        actual=row.layer_norm_rows(x,w,b,1e-5)
        expected=torch.nn.functional.layer_norm(x,(64,),w,b,1e-5)
    assert torch.equal(actual,expected)
