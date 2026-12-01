# Large-input inference with context parallelism

Use row-owned storage when a large pair representation does not fit comfortably
on one GPU. Each rank keeps its assigned rows during the trunk, refiner and
diffusion stages. Published predictions still contain the complete structure.

## Configure a CP group

The following settings reproduce the eight-GPU capacity measurements. For
two or four GPUs, set `LIFERNEL_CP_SIZE` to match the number of launched
ranks. This recipe is opt-in; it does not change single-GPU defaults.

```sh
export LIFERNEL_INFERENCE_BACKEND=opendde_kernel
export LIFERNEL_CP_SIZE=8
export LIFERNEL_CP_INFERENCE_PROFILE=portable-v3
export LIFERNEL_CP_DIFFUSION_QUERY_SHARD=1
export LIFERNEL_CP_SHARDED_DIFFUSION_BIAS_MIN_BYTES=0
export LIFERNEL_CP_OWNED_DIFFUSION_PAIR=1
export LIFERNEL_CP_REUSE_REFINER_STACK_INPUT=1
export LIFERNEL_CP_RELEASE_REFINER_INPUT_AFTER_SHARD=1
export LIFERNEL_CP_STRUCTURAL_SINGLE_ROWS=1
export LIFERNEL_CP_OWNED_TRUNK_ROWS=1
export LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY=1
export LIFERNEL_CP_TRIMUL_CHANNEL_WAVE=32
export LIFERNEL_CP_RELEASE_DEAD_TRUNK_FEATURES=1
export LIFERNEL_CP_OFFLOAD_RESIDUE_AROUND_REFINER=1
export LIFERNEL_CP_CONFIDENCE_HEAD_ROWS=32
export LIFERNEL_CP_CONFIDENCE_OUTPUT_OFFLOAD=1
```

Use the [distributed prediction command](CP_INFERENCE.md) with the same
process count, input and checkpoint.

## Demonstrated capacity

| Usable memory per GPU | CP2 | CP4 | CP8 |
| --- | ---: | ---: | ---: |
| A800 · 79.25 GiB | 1,834 | 2,275 | 3,001 |
| H200 · 139.79 GiB | 2,275 | 3,001 | 4,180 |

Values are input tokens in completed expanded assemblies, **not** maximum
protein lengths or measured OOM boundaries. Each run used the original MSA,
25 diffusion steps, 10 recycles and five samples for each of seeds 101 and
102. The 4,180-token H200 run peaked at 138.90 GiB in whole-device memory;
allocator peaks were 79.48 GiB allocated and 133.78 GiB reserved. These are
different measurements. See [timings, memory and measured revisions](performance/cp-capacity.json)
and [GPU-count selection](CP_SELECTION.md).

## Source-compatible trunk arithmetic

For source-rounded arithmetic in Template, MSA and Main Pairformer, use the
row-owned settings above and add `LIFERNEL_CP_LOCAL_ACCELERATION=1` and
`LIFERNEL_CP_SOURCE_TRUNK_PAIR=1`. This mode is off by default; it trades
latency for a different numerical policy. The input partition and output
contract are unchanged.

## Numerical agreement

Capacity completion is not a numerical accuracy certificate. At CP4 and
N=1,834 the fixed-chain comparison with Torch reached 28.60 Å global RMSD
and 20.56% relative discrepancy in the pair representation. Torch self-repeat
was below 0.018 Å RMSD. No matched Torch reference was obtained for the
largest input. See [numerical validation](NUMERICS.md) for the comparison
method, and [operator comparisons](H200_VALIDATION.md) for the measured
cost of the optional arithmetic mode.
