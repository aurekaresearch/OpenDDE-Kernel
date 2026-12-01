# Inference performance on H200

This supplementary suite evaluates the runtime from `543c383` with consumer
`65b0ac5`, BioIR 0.2.1, cuEquivariance 0.13.0, Torch 2.15/CUDA 13.2 and
Triton 3.9. It does not replace the historical 200-step single-GPU suite.
The protocol is original fixture MSA, 25 diffusion steps, 10 recycles,
seeds 101 then 102, and five samples per seed. Parameters remain FP32 under
the existing BF16 mixed-precision policy.

## Default-path performance

Each own/BioIR pair uses the same selected physical GPUs, input, checkpoint,
consumer and sampling protocol. Hosts are shared: concurrent work on other
GPUs can affect CPU preparation. These are single observations, not repeated
trial confidence intervals. Cold timings are retained in the data but are not
used for strict speedup claims because compilation/preparation cache parity
has not been established.

![H200 context-parallel latency and memory](assets/h200-backend-comparison.svg)

| CP | Actual input tokens | Resident ours / BioIR (s) | BioIR / ours | Peak allocated ours / BioIR (GiB per rank) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 201 | 7.064 / 4.420 | 0.63x | 7.874 / 7.663 |
| 1 | 532 | 20.683 / 23.443 | 1.13x | 19.711 / 18.063 |
| 1 | 1094 | 86.306 / 85.687 | 0.99x | 58.428 / 58.296 |
| 2 | 1094 | 77.575 / 102.660 | 1.32x | 28.978 / 58.979 |
| 4 | 1094 | 44.808 / 88.524 | 1.98x | 18.009 / 57.274 |
| 8 | 532 | 13.573 / 27.502 | 2.03x | 10.706 / 17.672 |
| 8 | 1094 | 39.087 / 87.653 | 2.24x | 12.872 / 53.530 |

Resident latency is the interval from publication of the first seed's five
results to publication of the next seed's five results, including intervening
prediction and output work. Memory is the maximum prediction peak across
ranks and seeds, not total memory summed across GPUs. Reserved and sampled
NVML peaks are separate fields in the [data](performance/h200-backends.json).

CP2 to CP4 at N1094 reduced own resident latency by 1.73x and per-rank
allocated memory by 37.9%. This comparison uses disjoint device subsets on
one node, not a guarantee of ideal scaling. Different N rows are not a
strong-scaling curve. Small single-card work can lose to BioIR; the N201
result is retained rather than hidden. CP1 N1094 is effectively near parity
in this single observation and was measured on a different H200 node from
the CP2/CP4 cases; do not interpret that cross-node comparison as a controlled
strong-scaling measurement.
CP8 N1094 is also measured on that second node. Its own latency is below the
CP4 observation, but doubling from four to eight GPUs does not approach a
2x speedup at this size; communication and replicated work remain relevant.

## Actual implementation composition

The default single-card cases executed the SM90 attention member and bundled
TriMul, with custom diffusion fusion. No BioIR whole-module delegate or cuEq
triangle dispatch was observed in those cases. This is a bounded observation,
not a promise that every supported device avoids external providers.

The default CP path combines distributed ownership/communication with local
accelerated members and a **BioIR whole-diffusion delegate**. Its observed
two-seed execution makes 50 denoiser calls per rank, with two rollout releases
and zero delegate fallback. cuEq remains a configured compatibility fallback.
The BioIR comparison is the integrated backend, including its CP adapter and
fallback behavior, not a claim about upstream-native distributed execution.

## Experimental-structure quality

Each backend is scored separately against the experimental assembly, rather
than treating Torch output as biological ground truth. C-alpha atoms are
matched by exact `label_seq_id` and residue identity. Equivalent homodimer
assignments are tested, followed by one global rigid fit; chains are not
independently aligned. Missing experimental residues and non-polymer geometry
are not included in this metric.

| Fixture | CP | Matched C-alpha atoms | Median RMSD ours / BioIR (angstrom) |
| --- | ---: | ---: | ---: |
| 9PJA, N1094 | 1 | 970 | 0.806 / 0.811 |
| 9PJA, N1094 | 2 | 970 | 0.813 / 0.805 |
| 9PJA, N1094 | 4 | 970 | 0.812 / 0.804 |
| 9PJA, N1094 | 8 | 970 | 0.812 / 0.805 |
| 9CYN, N532 | 1 | 433 | 7.752 / 6.848 |
| 9CYN, N532 | 8 | 433 | 7.612 / 7.216 |

The N1094 quality is close for the tested configurations. N532 remains a
more difficult structure in this evaluation; neither backend is certified
accurate on it, and the own path does not have a quality advantage here.
All ten values, ranking scores and self-ranked top predictions are retained
in the data. Ten generated samples share two seeded trunks and are not ten
independent protein cases. Alternate-location selection and reference hashes
are recorded. This small suite does not establish universal accuracy.

## Opt-in source arithmetic

The source-trunk option is separate from the default performance path. It
retains CP ownership but uses source-compatible Template/MSA/Main pair
arithmetic. A same-card CP8 N532 pair completed both seeds with ten finite
outputs. Generation-matched global all-atom RMSD against shared-CP Torch was
0.121-0.513 angstrom, with absolute ranking-score differences below 0.00074.
No s/z tensors were captured in these clean timing arms.

This agreement is not a biological-quality certificate: experimental
polymer C-alpha RMSD medians for the source option and Torch were 7.248 and
7.421 angstrom on this fixture. At N1094, the source option had a substantial
runtime cost with only a small experimental-quality change. It therefore
remains **off by default**. Expanded N1834 tests are numerical/capacity
diagnostics, not experimental-structure quality evaluations.

At expanded N1834/CP4, the default and source-option resident costs were
128.70 and 392.73 seconds on the same selected devices. The default's ten
generation-matched all-atom discrepancies against shared-CP Torch ranged
from 0.90 to 19.18 angstrom; source arithmetic reduced them to 0.108-0.294
angstrom. An independent H200 node reproduced source-option discrepancies
of 0.099-0.211 angstrom, with a resident cost of 395.22 seconds. These results
support the source option as a useful diagnostic/compatibility route, not
a default performance improvement. The fast default's large-error tail on
this expanded pressure fixture is still unresolved. No experimental truth
or same-case BioIR speed baseline is claimed for it.

## Coverage limits

Completed cells prove only their recorded runtime, topology, shapes and
protocol. They do not qualify every N, GPU architecture, 200-step prediction,
or maximum-capacity boundary. Historical capacity evidence remains separately
scoped in [the capacity recipe](LARGE_INPUT_INFERENCE.md). Missing comparisons are
not zero, estimates, or inferred wins.

The vector [PDF](assets/h200-backend-comparison.pdf), source
[plotter](performance/plot_h200_backends.py), and
[machine-readable records](performance/h200-backends.json) are available for
reproduction. Private machine paths, credentials and raw model assets are not
included in the public source distribution.
