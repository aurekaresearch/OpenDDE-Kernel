"""CPU contracts of the residual-epilogue output projection: admission rules and the stock arithmetic it reproduces."""

from __future__ import annotations

import pytest
import torch

from opendde_kernel.ops import residual_projection as rp


def test_reference_is_the_stock_two_roundings():
    torch.manual_seed(0)
    h = torch.randn(5, 7, 64).to(torch.bfloat16)
    w = (torch.randn(32, 64) * 0.05).to(torch.bfloat16)
    z = torch.randn(5, 7, 32).to(torch.bfloat16)
    ref = rp.reference(h, w, z)
    stock = torch.nn.functional.linear(h, w) + z
    assert ref.dtype is torch.bfloat16 and torch.equal(ref, stock)


def test_cpu_inputs_are_not_admitted_and_fail_closed():
    h = torch.randn(5, 7, 64).to(torch.bfloat16)
    w = (torch.randn(32, 64) * 0.05).to(torch.bfloat16)
    z = torch.randn(5, 7, 32).to(torch.bfloat16)
    assert not rp.admits(h, w, z)
    with pytest.raises(NotImplementedError):
        rp.projection_with_residual(h, w, z)


def test_tiles_table_fits_the_shared_memory_class_of_its_architecture():
    budget = {"sm_80": 163 * 1024, "sm_90": 227 * 1024, "sm_120": 99 * 1024}        # opt-in dynamic shared memory per block
    for arch, sub in rp.TILES.items():
        for cfg in sub.values():
            assert (cfg["BM"] * cfg["BK"] + cfg["BK"] * cfg["BN"]) * 2 * cfg["num_stages"] <= budget[arch], (arch, cfg)
