"""Capacity guard for the frozen-inference full-row FlashPairformer Triangle Attention launch."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from opendde_kernel.integrations.opendde_v1_1_1 import _flashpairformer_row_chunk

GiB = 1024**3


def _x(n, c=512, batch=()):
    return SimpleNamespace(is_cuda=True, device="cuda:0", shape=(*batch, n, n, c))


def _choose(x, chunk_size, free_gib, reserved_gib=0.0, allocated_gib=0.0):
    with patch("torch.cuda.mem_get_info", return_value=(int(free_gib * GiB), 140 * GiB)), patch(
        "torch.cuda.memory_reserved", return_value=int(reserved_gib * GiB)
    ), patch("torch.cuda.memory_allocated", return_value=int(allocated_gib * GiB)):
        return _flashpairformer_row_chunk(x, chunk_size)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("LIFERNEL_FLASHPAIRFORMER_FULL_ROW", raising=False)
    monkeypatch.delenv("LIFERNEL_FLASHPAIRFORMER_MEMORY_FRACTION", raising=False)


def test_full_row_kept_when_it_fits():
    # trunk pairformer of a 1897-token job: ~24 GiB working set with ~110 GiB free
    assert _choose(_x(1897), 256, free_gib=110) is None


def test_refiner_size_is_row_chunked():
    # structural-token refiner of the same job (N=3631, 12.6 GiB per pair copy), ~93 GiB free:
    # full row needs ~88 GiB > 0.75 * 93, chunked fits
    rows = _choose(_x(3631), 32, free_gib=93)
    assert rows is not None and 32 <= rows < 3631 and rows % 64 == 0
    pair = 3631 * 3631 * 512 * 2
    assert 2 * pair + 6 * rows * pair / 3631 <= 0.75 * 93 * GiB


def test_never_below_opendde_chunk():
    assert _choose(_x(3631), 32, free_gib=26) == 32
    assert _choose(_x(3631), None, free_gib=26) == 64


def test_cached_free_blocks_count_as_available():
    # the same capacity held as reserved-but-unallocated allocator cache keeps the full-row launch
    assert _choose(_x(1897), 256, free_gib=1, reserved_gib=120, allocated_gib=10) is None


def test_overrides(monkeypatch):
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER_FULL_ROW", "1")
    assert _choose(_x(3631), 32, free_gib=26) is None
    monkeypatch.delenv("LIFERNEL_FLASHPAIRFORMER_FULL_ROW")
    monkeypatch.setenv("LIFERNEL_FLASHPAIRFORMER_MEMORY_FRACTION", "1.0")
    assert _choose(_x(3631), 32, free_gib=100) is None


def test_cpu_tensor_keeps_full_row():
    assert _flashpairformer_row_chunk(SimpleNamespace(is_cuda=False, shape=(8, 8, 4)), 4) is None
