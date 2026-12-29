# Benchmarks & Numerical Validation

## OpenBench accuracy for 1.1.0 vs. 1.0.0

The [single-GPU benchmarks](../README.md#single-gpu-inference-vs-opendde-kernel-100) compared OpenDDE-Kernel 1.1.0 release candidates with 1.0.0 on an A800 (80 GB). Both used OpenDDE v2, BF16, 10 cycles, 25 diffusion steps and five samples per seed (101–105). MSA was enabled. Templates, attention head compression and early stopping were disabled.

**Rank** scores the top-ranked prediction. **Oracle** scores the best of 25 predictions against the reference structure. One target can contribute multiple interfaces or ligands, so the number of scoring units can exceed the target count.

### 3.1 Overall accuracy

Out-of-memory (OOM) failures score zero here. For antibody–antigen complexes, the fraction of top-ranked interfaces reaching DockQ ≥ 0.23 rose from 57.85% to 62.33% as OOMs fell from 24 to zero. Section 3.2 compares quality on the subset both versions completed.

| OpenBench task | Units | Metric | 1.0.0 Rank / Oracle | 1.1.0 Rank / Oracle |
| --- | ---: | --- | ---: | ---: |
| Protein monomer | 504 | Mean chain lDDT | 0.8783 / 0.8885 | 0.8806 / 0.8907 |
| Protein–protein | 310 | DockQ ≥ 0.23 | 61.61% / 70.00% | 62.58% / 70.00% |
| Antibody–antigen | 223 | DockQ ≥ 0.23 | 57.85% / 68.61% | 62.33% / 75.34% |
| Protein–RNA | 115 | DockQ ≥ 0.23 | 73.04% / 80.87% | 72.17% / 82.61% |
| Protein–DNA | 208 | DockQ ≥ 0.23 | 76.92% / 81.73% | 76.44% / 83.17% |
| Protein–ligand | 181 | Runs N’ Poses (RNP) | 48.62% / 61.33% | 49.17% / 61.88% |

The 1.1.0 native ligand evaluation covered 181 ligands from 160 targets sampled across eight SuCOS similarity bins. The broader evaluation used the 1.1.0 Python path. Compare versions within each set. The first three metrics score the pose with the highest ipTM.

| Ligand set | Version | RNP | RMSD < 2 Å | RNP + PoseBusters | Best-of-25 RNP |
| --- | --- | ---: | ---: | ---: | ---: |
| All eligible (1,129) | 1.0.0 | 60.32% | 67.49% | 38.18% | 70.42% |
| All eligible (1,129) | 1.1.0 Python | 59.61% | 67.05% | 37.38% | 70.42% |
| Cluster representatives (514) | 1.0.0 | 50.19% | 58.17% | 31.13% | 60.70% |
| Cluster representatives (514) | 1.1.0 Python | 49.42% | 57.78% | 30.16% | 60.31% |
| Stratified sample (181) | 1.0.0 | 48.62% | 55.80% | 32.60% | 61.33% |
| Stratified sample (181) | 1.1.0 native | 49.17% | 56.35% | 32.04% | 61.88% |

### 3.2 Paired accuracy on completed predictions

Both versions produced all 25 structures for each scoring unit below. Interface scores are **mean DockQ**, whereas Section 3.1 reports the fraction passing a threshold. Δ is 1.1.0 minus 1.0.0. The 95% confidence intervals use 2,000 bootstrap resamples.

| OpenBench task | Paired units | Metric | Rank (1.0.0 → 1.1.0) | Rank Δ [95% CI] | Oracle (1.0.0 → 1.1.0) |
| --- | ---: | --- | ---: | ---: | ---: |
| Protein monomer | 496 | lDDT | 0.8821 → 0.8825 | +0.0004 [−0.0005, +0.0013] | 0.8923 → 0.8925 |
| Protein–protein | 295 | DockQ | 0.4505 → 0.4548 | +0.0043 [−0.0046, +0.0132] | 0.5187 → 0.5203 |
| Antibody–antigen | 173 | DockQ | 0.4871 → 0.4752 | −0.0119 [−0.0265, +0.0011] | 0.6206 → 0.6246 |
| Protein–RNA | 96 | DockQ | 0.5071 → 0.5011 | −0.0061 [−0.0229, +0.0071] | 0.5768 → 0.5790 |
| Protein–DNA | 191 | DockQ | 0.5686 → 0.5665 | −0.0021 [−0.0115, +0.0045] | 0.6347 → 0.6324 |

All five intervals include zero. The two ligand comparisons use different subsets.

- **1,046 paired ligands, 1.0.0 → 1.1.0 Python.** Top-ranked RNP changed from 64.24% to 63.48% (−0.76 percentage points, 95% CI [−1.63, +0.10]). Best-of-25 RNP changed from 75.14% to 75.05%.
- **176 paired ligands, 1.0.0 → 1.1.0 native.** Top-ranked RNP fell from 50.00% to 48.86% (−1.14 percentage points). Both 1.1.0 paths achieved 48.86% top-ranked RNP and 61.93% best-of-25 RNP on this subset.

### 3.3 Protein–ligand accuracy by SuCOS similarity

Each column reports top-ranked RNP success. The full sample includes five ligands for which only 1.1.0 completed inference. The paired columns exclude those five and show both 1.1.0 execution paths.

| SuCOS (%) | All / paired ligands | All (1.0.0 → 1.1.0 native) | Paired 1.0.0 | Paired 1.1.0 Python | Paired 1.1.0 native |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–20 | 21 / 21 | 33.3% → 33.3% | 33.3% | 28.6% | 33.3% |
| 20–30 | 23 / 23 | 21.7% → 21.7% | 21.7% | 21.7% | 21.7% |
| 30–40 | 21 / 20 | 33.3% → 33.3% | 35.0% | 35.0% | 35.0% |
| 40–50 | 21 / 21 | 47.6% → 42.9% | 47.6% | 47.6% | 42.9% |
| 50–60 | 21 / 20 | 52.4% → 47.6% | 55.0% | 50.0% | 50.0% |
| 60–70 | 22 / 22 | 68.2% → 68.2% | 68.2% | 68.2% | 68.2% |
| 70–80 | 23 / 23 | 60.9% → 60.9% | 60.9% | 60.9% | 60.9% |
| 80–100 | 29 / 26 | 65.5% → 75.9% | 73.1% | 73.1% | 73.1% |
| **Total** | **181 / 176** | **48.62% → 49.17%** | **50.00%** | **48.86%** | **48.86%** |

## Single-GPU inference vs. ColabFold-CUDA

The [README table](../README.md#single-gpu-inference-speed-vs-colabfold-cuda) and figure compare the OpenDDE v2 model on one GPU. OpenDDE-Kernel used `--attn-compression --early-stop`. ColabFold-CUDA used `cf-af3 --model=opendde_v2 --samples=5 --steps=25 --recycles=9` (10 passes including the first). Both ran seeds 101 and 102. Actual recycle counts, MSA draws and arithmetic may differ. These measurements describe the optional settings and do not establish accuracy equivalence.

![Sampled peak GPU memory by input length](assets/cf-memory.png)

### How to reproduce the summary

1. In the [timing and memory CSV](performance/cf-single-gpu.csv), select `in_readme = 1`. Each row pairs the same target on the same GPU model. The reference measurements were collected separately.
2. For each time column, calculate `100 × (1 − kernel / cf)` per row. Take the median within each GPU and round to one decimal place. A negative value means OpenDDE-Kernel took longer.
3. Plot the two peak memory columns against `tokens` after dividing MiB by 1,024 to get GiB. The peaks are NVML device-memory samples across both seeds. They include memory outside the PyTorch allocator.

The first interval runs from process launch until the first seed's five outputs are written. The second interval ends when the next five outputs are written. Total time runs from launch to exit, including shutdown. Installation and advance input preparation are outside the timed process.

The comparison uses all available RTX PRO 5000 pairs. We matched them by length to distinct targets common to A800 and H200, minimizing the sum of absolute token-count differences. The largest difference was 35 tokens. A800 and H200 used the same targets. Timing and memory played no part in selection. The CSV retains the other paired measurements so readers can check how the input mix affects the summary.

The A800 and H200 runs used the RC10 candidate before packaging. RTX PRO 5000 ran the packaged RC10 x86_64 wheel. These results predate the extension of single-GPU capacity in 1.1.0. They do not measure maximum input length or the performance of the final wheels on every platform.

## Historical results for 1.0.0

The remaining sections cover the original integration and different benchmark protocols.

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
