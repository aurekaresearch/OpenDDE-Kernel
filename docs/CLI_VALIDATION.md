# Native CLI validation on H200

These measurements use the packaged OpenDDE and Kernel wheels, through the original OpenDDE single-GPU and distributed prediction commands. All six configurations produced ten finite structures and confidence summaries. The Pairformer ran on every participating rank. In CP, BioIR handled diffusion on the ranks that owned samples; with five samples and eight GPUs, five ranks denoised and all eight participated in the trunk.

## 25 denoising steps, 10 recycles, original MSA, two seeds × five samples

| Tokens | GPUs | First five (s) | Next five (s) | Peak GPU memory (GiB) | vs Torch: median / worst RMSD (Å) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 201 | 1 | 45.17 | 6.24 | 8.59 | 0.123 / 1.912 |
| 532 | 4 | 87.46 | 13.64 | 25.28 | 0.369 / 1.323 |
| 1,094 | 1 | 126.81 | 77.76 | 73.56 | 0.333 / 0.602 |
| 1,094 | 2 | 163.84 | 73.97 | 49.80 | 0.151 / 0.505 |
| 1,094 | 4 | 122.06 | 52.85 | 52.39 | 0.159 / 0.502 |
| 1,094 | 8 | 127.33 | 43.76 | 51.86 | 0.200 / 0.538 |

First five is elapsed time from process launch to publication of all five first-seed structures. Next five is the interval to publication of all five second-seed structures. Peak memory is the largest sampled NVML device reading. The eight-GPU run used a second H200 node; first-result times include startup and should not be read as pure model timings.

Agreement is the globally aligned all-atom RMSD against the same input, checkpoint, seed and generation ordinal. CP references use the same distributed schedule with Torch arithmetic. This measures implementation agreement, not agreement with experimental structures.

## Does the single-GPU release preserve the stable path?

Each paired run used the same physical H200 and a fresh process. The legacy comparison used Kernel `711c5b0` and consumer `fdbd5a71` with two Triton API compatibility edits; its unmodified build did not run in this environment. The packaged runtime used the packaged native command. Both selected native SM90 triangle attention.

| Tokens | Cache at launch | First five: stable → packaged (s) | Second seed, runner: stable → packaged (s) |
| ---: | --- | ---: | ---: |
| 201 | Empty backend caches | 40.31 → 47.38 | 4.64 → 4.76 |
| 201 | Retained backend caches | 27.08 → 29.03 | 4.91 → 4.87 |
| 1,094 | Empty backend caches | 119.27 → 120.34 | 76.90 → 76.83 |

N201 used a stable–packaged–packaged–stable sequence. Its second-seed medians differed by less than 1%; the packaged runtime took 7.1 s longer to first output with empty backend caches. N1094 used one stable–packaged pair. The runner timer excludes time outside the prediction call and is not the publication interval used above.

For the ten generation-matched structures in each comparison, stable-versus-packaged median RMSD was 0.070 and 0.097 Å in the two N201 pairs, and 0.119 Å in the N1094 pair. At N201, the largest observed difference between repeats of the stable implementation was 0.522 Å, versus 0.831 Å between packaged-runtime repeats. Similar runtime does not imply identical coordinates.

## Checking the N1,536 selection boundary

Both configurations used the packaged release on the same H200 node, the same input and checkpoint, and the same 25-step protocol. CP1 used the first GPU in the CP2 group. Each run produced ten finite predictions.

| GPUs | First five (s) | Next five (s) | GPU-seconds, next five | Peak GPU memory (GiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 203.78 | 162.38 | 162.38 | 122.30 |
| 2 | 210.90 | 154.48 | 308.96 | 72.53 |

Among this pair, CP2 had the lower resident latency and CP1 used fewer GPU-seconds. Across the ten matched generations, CP2 versus CP1 all-atom RMSD was 1.927 Å at the median and 14.493 Å at the maximum. This is a cross-CP comparison, not a Torch accuracy measurement.

The expanded assembly also had a cross-CP tail on the earlier selection-sweep runtime (median 2.356 Å, maximum 9.155 Å). Comparing earlier to packaged output at fixed CP gives 7.892 / 14.549 Å for CP1 and 0.112 / 0.627 Å for CP2 (median / maximum). This localizes the larger between-version change to the single-GPU execution at this input, not to a particular kernel. Without a matched Torch or experimental reference at this length, neither version is established as more accurate.

## Installation smoke test

On H200, a fresh prefix created by the public installer passed dependency checks, the consumer compatibility check and a native CUDA LayerNorm check. The [quick-start command](QUICKSTART.md#3-run-the-original-command) then produced ten finite predictions on the 20-token, no-MSA example using the same prefix and pre-existing model data. In a container, mount the targets of external CCD symlinks as well as the data root. The smoke test is separate from the original-MSA performance measurements.

[Per-generation measurements and runtime fingerprints](performance/h200-cp25/native-release.json) · [Selecting a GPU count](CP_SELECTION.md)
