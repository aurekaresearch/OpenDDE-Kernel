# Selecting a context-parallel group

The goal may be **lower latency** for one request, **lower GPU-time** for
shared infrastructure, or fitting a larger input. Compare the same input
under each GPU configuration; sequence length alone does not determine
the best choice. GPU-seconds = allocated GPU count × resident seconds.

## One or two H200s?

Each row compares the packaged Kernel on the same input and checkpoint,
with original MSA, BF16 mixed precision, 25 diffusion steps, 10 recycles and
five samples per seed. First result measures process launch to publication of
all five seed-101 structures. Resident time measures the interval until all
five seed-102 structures are published. CP1 and CP2 ran on separate H200
nodes, with one run per configuration and input. Small differences are not
repeatability estimates.

| Tokens | CP1 first (s) | CP2 first (s) | CP1 resident (s) | CP2 resident (s) | Resident speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 55.94 | 77.76 | 7.57 | 9.99 | 0.76× |
| 201 | 50.97 | 82.00 | 6.73 | 9.60 | 0.70× |
| 300 | 56.62 | 79.45 | 8.96 | 8.64 | 1.04× |
| 400 | 58.36 | 79.17 | 10.37 | 13.04 | 0.80× |
| 498 | 62.49 | 77.92 | 15.57 | 14.92 | 1.04× |
| 600 | 63.32 | 89.41 | 21.52 | 19.29 | 1.12× |
| 702 | 79.93 | 92.20 | 29.90 | 26.89 | 1.11× |
| 800 | 84.90 | 100.84 | 39.99 | 35.46 | 1.13× |
| 1,006 | 127.51 | 119.50 | 65.76 | 55.60 | 1.18× |
| 1,204 | 142.02 | 147.03 | 96.15 | 88.43 | 1.09× |

Resident speedup is CP1 time divided by CP2 time. CP2 reduced resident
latency on seven of ten inputs, but no speedup reached the 2× needed to
break even on GPU-seconds. For cold starts, only the 1,006-token input
finished sooner on CP2.

## H200 resident inference: seconds / GPU-seconds / peak GiB per GPU

Each measurement uses the original input MSA, BF16 mixed precision, 25
denoising steps and 10 recycles. Seeds 101 and 102 each generate five samples.
Resident latency starts at publication of the first five predictions and ends
at publication of the next five. Memory is the maximum sampled NVML used
memory on any participating GPU, **not** the PyTorch allocated tensor peak.
The 140 GiB-class H200 measurements use single-node groups. A dash means
that combination was not measured; OOM has no latency or speedup.

| Tokens | Storage | CP1 | CP2 | CP4 | CP8 |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 532 | Default | 19.8 / 19.8 / 26.3 | 16.3 / 32.6 / 26.5 | 13.7 / 54.9 / 25.3 | — |
| 1,094 | Default | 87.5 / 87.5 / 73.6 | 72.2 / 144.5 / 49.8 | 51.3 / 205.3 / 52.4 | 48.2 / 385.5 / 51.9 |
| 1,536 | Default | 177.2 / 177.2 / 132.7 | 154.5 / 309.1 / 72.5 | — | — |
| 1,977 | Row-owned | — | 245.4 / 490.9 / 115.8 | 149.7 / 598.6 / 85.2 | 110.0 / 879.7 / 58.9 |
| 2,275 | Row-owned | — | 563.7 / 1,127.4 / 129.5 | 256.7 / 1,026.7 / 97.3 | — |
| 2,631, node A | Row-owned | — | 791.9 / 1,583.7 / 134.9 | 349.3 / 1,397.0 / 113.8 | — |
| 2,631, node B | Row-owned | — | — | 342.9 / 1,371.8 / 113.8 | 234.8 / 1,878.1 / 77.6 |
| 3,001 | Row-owned | — | — | 699.5 / 2,798.0 / 137.6 | 316.4 / 2,530.9 / 98.1 |
| 3,584 | Row-owned | — | OOM | 835.2 / 3,340.7 / 133.2 | 410.6 / 3,284.5 / 126.6 |

N1,094 uses medians where repeated. N2,631 has two *separate* same-node
comparisons; the table does not infer an end-to-end strong-scaling factor
from different hosts. N3,584 is a demonstrated capacity, not an upper limit.
Row-owned results use the [large-input memory recipe](LARGE_INPUT_INFERENCE.md);
they do not follow from setting the GPU count alone.

For N532 an [earlier eight-GPU run](H200_VALIDATION.md#default-path-performance)
also took about 13.6 s. It was outside this selection sweep. The data do not
establish a useful latency advantage over four GPUs at that length.

At N1,536 the [packaged release was remeasured](CLI_VALIDATION.md#checking-the-n1536-selection-boundary)
on a single node: CP1/CP2 resident latency was 162.38/154.48 s and
resource cost was 162.38/308.96 GPU-seconds. The measured latency
advantage of two GPUs narrowed to about 5%; the most economical
configuration remained one GPU. This fixture is an expanded assembly.

## Data and scope

The selection sweep used Kernel `8b5222f`, runtime source `543c383`,
and OpenDDE `65b0ac5`. It contains 47 terminal runs across backends and
configurations; it is distinct from the release-wheel CLI checks and the
historical 200-step single-GPU suite. Cold process times are included in the
ledger; compiler caches were backend-specific, so use the resident timings
above for comparison. Torch structural agreement is a numerical comparison
between implementations, not accuracy against an experimental structure.

- [Run-by-run data, including the OOM](performance/h200-cp25/results.csv)
- [Input fingerprints, executed providers, per-rank memory and numerical comparisons](performance/h200-cp25/metrics.json)
- [Integration and launch options](CP_INFERENCE.md)
