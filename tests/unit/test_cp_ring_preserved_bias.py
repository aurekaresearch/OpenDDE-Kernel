"""Exercise reusable bias ownership through the bounded Ring exchange."""
from datetime import timedelta
import os

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, rendezvous):
    from opendde_kernel.backends import bioir
    from opendde_kernel.distributed.bioir_ring import bioir_ring_triangle_attention
    from opendde_kernel.parallel import ExecutionContext, PairShardSpec

    torch.set_num_threads(1)
    os.environ.update(LIFERNEL_INFERENCE_FORWARD_ENGINE="bioir",
                      LIFERNEL_RING_LOW_MEMORY="1",
                      LIFERNEL_BIOIR_DISTRIBUTION="ring",
                      LIFERNEL_RING_MERGE="eager",
                      LIFERNEL_AUTO_ROW_PIPELINE_THRESHOLD_BYTES="0")
    # Keep the real partition, Ring exchange and merge. Only substitute the
    # device-specific local score kernel so this regression runs on CPU CI.
    bioir._bioir_triangle_attention_block_canonical = bioir._torch_attention_block_canonical
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=2, timeout=timedelta(seconds=25))
    try:
        with torch.inference_mode():
            for n in (6, 5):
                shard = PairShardSpec.padded_for_rank(n, rank, 2)
                context = ExecutionContext.ring(dist.group.WORLD, shard)
                rng = torch.Generator().manual_seed(182 + rank)
                shape = (1, 3, shard.local_size, 2, 4)
                q, k, v = [torch.randn(shape, generator=rng) for _ in range(3)]
                mask = torch.ones(q.shape[:3])
                bias = torch.randn((1, 2, n, shard.local_size), generator=rng)
                baseline = bias.clone()

                def run(pair_bias, **kwargs):
                    return bioir_ring_triangle_attention(
                        q, k.clone(), v.clone(), mask, pair_bias, context,
                        mask_is_left_aligned=True, inputs_are_bioir_canonical=True,
                        **kwargs,
                    )

                expected = run(baseline.clone())
                first = run(bias, preserve_pair_bias=True)
                assert torch.equal(bias, baseline)
                second = run(bias, preserve_pair_bias=True)
                assert torch.equal(bias, baseline)
                for field in ("output", "lse"):
                    want, once, twice = (getattr(result, field) for result in (expected, first, second))
                    assert torch.isfinite(want).all()
                    assert torch.equal(want, once) and torch.equal(once, twice)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(),
                    reason="requires the CPU Gloo process group")
def test_reused_ring_bias_keeps_its_original_rank_after_each_call(tmp_path):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.start_processes(_worker, args=(rendezvous,), nprocs=2, start_method="spawn", join=True)
