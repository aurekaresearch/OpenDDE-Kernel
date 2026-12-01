"""CPU-only tests for exact CP segmentation and ragged communication."""

import torch

from opendde_kernel.distributed.bioir_ring import (
    _all_gather_ragged_dim,
    _all_to_all_compact_local_bias_rows,
    _public_linear_local_offsets,
    _ring_exchange_inplace_chunked,
)
from opendde_kernel.parallel import PairShardSpec


def test_chunked_ring_exchange_reuses_payload_storage(monkeypatch):
    class Work:
        def wait(self):
            return None

    def p2p_op(operation, tensor, peer, group, tag):
        return operation, tensor, peer, group, tag

    observed_chunk_sizes = []

    def batch(operations):
        sending = operations[0][1]
        receiving = operations[1][1]
        observed_chunk_sizes.append(receiving.numel())
        receiving.copy_(sending + 100)
        return [Work(), Work()]

    monkeypatch.setenv("LIFERNEL_RING_EXCHANGE_CHUNK_BYTES", "8")
    monkeypatch.setattr(torch.distributed, "P2POp", p2p_op)
    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", batch)
    payload = torch.arange(5, dtype=torch.int64)
    storage = payload.untyped_storage().data_ptr()

    _ring_exchange_inplace_chunked(
        payload,
        send_peer=0,
        recv_peer=1,
        group="group",
    )

    assert payload.untyped_storage().data_ptr() == storage
    assert torch.equal(payload, torch.arange(5, dtype=torch.int64) + 100)
    assert observed_chunk_sizes == [1, 1, 1, 1, 1]


def test_segment_offsets_are_absent_below_public_cuda_boundary():
    shard = PairShardSpec.for_rank(1000, 1, 2)
    assert _public_linear_local_offsets(1000, shard, starting=False) == (
        0,
        500_000,
    )
    assert _public_linear_local_offsets(1000, shard, starting=True) == (
        0,
        500_000,
    )


def test_ending_segment_offsets_map_contiguous_global_rows():
    rank0 = PairShardSpec.for_rank(1024, 0, 2)
    rank1 = PairShardSpec.for_rank(1024, 1, 2)
    assert _public_linear_local_offsets(1024, rank0, starting=False) == (
        0,
        524_288,
    )
    assert _public_linear_local_offsets(1024, rank1, starting=False) == (
        0,
        524_256,
        524_288,
    )


def test_starting_segment_offsets_map_column_shards():
    rank0 = PairShardSpec.for_rank(1200, 0, 2)
    rank1 = PairShardSpec.for_rank(1200, 1, 2)
    assert _public_linear_local_offsets(1200, rank0, starting=True) == (
        0,
        524_400,
        720_000,
    )
    assert _public_linear_local_offsets(1200, rank1, starting=True) == (
        0,
        524_144,
        720_000,
    )


def test_multiple_public_boundaries_remain_monotonic_for_arbitrary_p():
    for starting in (False, True):
        for rank in range(3):
            shard = PairShardSpec.for_rank(2048, rank, 3)
            offsets = _public_linear_local_offsets(
                2048,
                shard,
                starting=starting,
            )
            assert offsets == tuple(sorted(set(offsets)))
            assert offsets[0] == 0
            assert offsets[-1] == 2048 * shard.local_size


def test_ragged_gather_removes_each_peer_padding(monkeypatch):
    shard = PairShardSpec.for_rank(10, 1, 3)
    sources = (
        torch.tensor([[0, 1, 2, 3]]),
        torch.tensor([[10, 11, 12, -1]]),
        torch.tensor([[20, 21, 22, -1]]),
    )

    def all_gather(parts, _source, *, group):
        assert group == "group"
        for output, source in zip(parts, sources, strict=True):
            output.copy_(source)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    actual = _all_gather_ragged_dim(
        torch.tensor([[10, 11, 12]]),
        1,
        shard,
        "group",
    )
    assert torch.equal(
        actual,
        torch.tensor([[0, 1, 2, 3, 10, 11, 12, 20, 21, 22]]),
    )


def test_single_rank_ragged_gather_is_an_alias_without_collective(monkeypatch):
    shard = PairShardSpec.for_rank(10, 0, 1)

    def unexpected_all_gather(*_args, **_kwargs):
        raise AssertionError("single-rank gather must not enter the collective")

    monkeypatch.setattr(torch.distributed, "all_gather", unexpected_all_gather)
    source = torch.arange(20).view(2, 10)
    actual = _all_gather_ragged_dim(source, 1, shard, "group")
    assert actual is source


def test_ragged_bias_exchange_compacts_source_key_slabs(monkeypatch):
    shard = PairShardSpec.for_rank(10, 1, 3)

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 3)

    def all_to_all_single(received, _send, *, group):
        assert group == "group"
        for origin in range(3):
            for query in range(4):
                for key in range(4):
                    received[origin, 0, 0, query, key] = (
                        origin * 100 + query * 10 + key
                    )

    monkeypatch.setattr(
        torch.distributed,
        "all_to_all_single",
        all_to_all_single,
    )
    monkeypatch.setattr(
        torch.distributed,
        "get_world_size",
        lambda *, group: 3 if group == "group" else None,
    )
    actual = _all_to_all_compact_local_bias_rows(
        torch.zeros(1, 1, 10, 3),
        shard,
        "group",
    )
    assert actual.shape == (1, 1, 3, 10)
    assert torch.equal(
        actual[0, 0, 1],
        torch.tensor([10, 11, 12, 13, 110, 111, 112, 210, 211, 212]),
    )


def test_single_rank_bias_exchange_is_an_alias_without_collective(monkeypatch):
    shard = PairShardSpec.for_rank(10, 0, 1)
    monkeypatch.setattr(
        torch.distributed,
        "get_world_size",
        lambda *, group: 1 if group == "group" else None,
    )

    def unexpected_all_to_all(*_args, **_kwargs):
        raise AssertionError("single-rank bias routing must not enter the collective")

    monkeypatch.setattr(
        torch.distributed,
        "all_to_all_single",
        unexpected_all_to_all,
    )
    source = torch.zeros(1, 16, 10, 10)
    actual = _all_to_all_compact_local_bias_rows(source, shard, "group")
    assert actual is source
