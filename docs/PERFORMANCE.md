# Benchmarks & Numerical Validation

## Single-GPU performance (200 diffusion steps)

30 inputs per GPU (~100–1,200 tokens), original fixture MSAs, 200 diffusion steps, 10 recycles, seeds `101` and `102` (5 samples each), BF16 mixed precision (FP32 parameters), compared against the matched BioIR 0.2.1 integration:

![Single-GPU speedup](assets/speed.png)

![Single-GPU allocated memory](assets/memory.png)

| Device | Inputs | First-result speedup | Resident speedup |
| --- | ---: | ---: | ---: |
| RTX PRO 5000 | 30 | 2.51–4.11× | 1.37–2.66× |
| H20 | 30 | 1.73–4.46× | 1.22–1.48× |
| H200 | 30 | 1.91–3.58× | 1.26–1.68× |

Note: RTX PRO 5000 used an EMA checkpoint cohort while H20/H200 used v2RC; compare within each row. Full records: [`performance/normal.csv`](performance/normal.csv).

## Multi-GPU H200 performance vs. BioIR (25 diffusion steps)

Matched H200 pairs (original MSA, 25 diffusion steps, 10 recycles, seeds `101` and `102` × 5 samples, BF16 mixed precision):

![H200 context-parallel latency and memory](assets/h200-backend-comparison.svg)

| CP | Tokens | Resident Ours / BioIR (s) | Speedup | Peak allocated Ours / BioIR (GiB / rank) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 201 | 7.064 / 4.420 | 0.63× | 7.874 / 7.663 |
| 1 | 532 | 20.683 / 23.443 | 1.13× | 19.711 / 18.063 |
| 1 | 1,094 | 86.306 / 85.687 | 0.99× | 58.428 / 58.296 |
| 2 | 1,094 | 77.575 / 102.660 | 1.32× | 28.978 / 58.979 |
| 4 | 1,094 | 44.808 / 88.524 | 1.98× | 18.009 / 57.274 |
| 8 | 532 | 13.573 / 27.502 | 2.03× | 10.706 / 17.672 |
| 8 | 1,094 | 39.087 / 87.653 | 2.24× | 12.872 / 53.530 |

On multi-GPU CP (CP2–CP8), OpenDDE-Kernel delivers **1.32×–2.24×** lower resident latency and **50%–76%** lower per-rank allocated memory than BioIR.

## Numerical validation

### Experimental-structure quality (H200)

Polymer Cα RMSD against experimental crystal structures (global rigid fit over exact residue matches):

| Target | CP | Matched Cα atoms | Median RMSD Ours / BioIR (Å) |
| --- | ---: | ---: | ---: |
| 9PJA (N1094) | 1 | 970 | 0.806 / 0.811 |
| 9PJA (N1094) | 2 | 970 | 0.813 / 0.805 |
| 9PJA (N1094) | 4 | 970 | 0.812 / 0.804 |
| 9PJA (N1094) | 8 | 970 | 0.812 / 0.805 |
| 9CYN (N532) | 1 | 433 | 7.752 / 6.848 |
| 9CYN (N532) | 8 | 433 | 7.612 / 7.216 |

### Parity against reference PyTorch

![Trunk and coordinate discrepancy](assets/native-entry-numerics.svg)

| Case (H200, 25 steps) | `s` rel-L2 | `z` rel-L2 | Global all-atom RMSD over 10 samples (Å) |
| --- | ---: | ---: | ---: |
| CP1 N196 | 0.525–0.540% | 2.024–2.027% | 0.008–0.017 |
| CP2 N196 | 0.495–0.505% | 2.004–2.106% | 0.033–0.086 |
| CP2 N532 | 0.535–0.548% | 3.479–3.523% | 0.137–1.349 |
| CP3 N532 | 0.535–0.548% | 3.479–3.523% | 0.219–1.556 |
| CP2 N1094 | 0.515–0.522% | 2.300–2.315% | 0.086–0.505 |
| CP4 N1094 | 0.515–0.520% | 2.300–2.315% | 0.081–0.507 |

- On the 30-input single-GPU benchmark (300 generation pairs per device), OpenDDE-Kernel achieved lower coordinate RMSD against PyTorch than BioIR in **220/300** pairs on H20 (median error ratio **0.58**) and **246/300** pairs on H200 (median error ratio **0.48**).
- For workloads requiring tighter floating-point parity in CP mode, enable `OPENDDE_KERNEL_NUMERIC_MODE=compat` (see [Context-parallel inference](CP_INFERENCE.md#source-compatible-trunk-arithmetic)).

## Reproducibility

Machine-readable timing, memory, and numerical datasets along with recomputation and plotting scripts are stored in [`docs/performance/`](performance/README.md).
