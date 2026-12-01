# Benchmarks

## Definitions

Speedup is baseline latency divided by OpenDDE-Kernel latency. The baseline is
the recorded BioIR 0.2.1 model integration, including adapter and compatibility
behavior, not isolated BioIR kernels.

- Fresh-process/first-result latency includes startup through the first seed's
  five written predictions.
- Resident latency covers the next seed's five written predictions in the same
  process and model instance.
- Allocated and reserved peaks are maximum per-rank PyTorch prediction peaks.
  NVML measurements are sampled whole-device peaks and are reported separately.

Comparisons match inputs, checkpoint, protocol and physical GPU within a pair.
Shared-node observations are not confidence intervals or controlled hardware
rankings. Different MSA depths, atoms and CP counts are not pure N-scaling.

## Single-GPU suite

The single-GPU dataset contains 30 inputs per device, original MSA, 200 diffusion
steps, 10 recycles, seeds 101 then 102 and five samples per seed. FP32 parameter
storage and sensitive FP32 compute are retained under BF16 AMP.
Original MSA refers to the input fixture files; selection and truncation
inside the model follow the paired consumer's configuration.

![Single-GPU speedup](assets/speed.png)

![Single-GPU allocated memory](assets/memory.png)

| Device | Inputs | First-result speedup range | Resident speedup range |
| --- | ---: | ---: | ---: |
| RTX PRO5000 |30|2.51-4.11x|1.37-2.66x|
| H20 |30|1.73-4.46x|1.22-1.48x|
| H200 |30|1.91-3.58x|1.26-1.68x|

These measurements belong to the source, consumer and execution-policy
revisions recorded in `normal.csv`. PRO 5000 uses an EMA checkpoint cohort and
H20/H200 use v2RC; cross-device rows are not identical-weight hardware rankings.
Historical conformer controls can affect selected inputs. Consequently the
figures are not transferred to every later default or experimental policy.
Compilation caches were backend-specific; OS caches were not purged.

## Context-parallel suite

For the packaged release, see [native CLI validation](CLI_VALIDATION.md).
For the choice between wall-clock latency and GPU-seconds at different input
lengths, see [selecting a CP group](CP_SELECTION.md).

The [H200 backend comparison](H200_VALIDATION.md) reports matched N1094
comparisons for CP1, CP2, CP4 and CP8, with the exact runtime revision,
latency, memory and experimental-structure quality. It uses 25 diffusion
steps, 10 recycles, original MSA and two seeds with five samples each.

### Earlier CP reference dataset

The CP suite uses H200, 25 steps, 10 recycles, original fixture MSA and seeds 101
then 102, five samples each. Both backends complete the same case before the
fresh-process timing run. Persistent caches are retained, so these are not
empty-cache compilation measurements. The single-card settings are unchanged.

![CP timing and memory](assets/native-entry-performance.svg)

| CP | N | Ours first/resident (s) | BioIR first/resident (s) |
| ---: | ---: | ---: | ---: |
|1|532|145.92 /20.52|146.91 /19.82|
|2|532|55.89 /16.46|221.07 /25.30|
|4|1094|95.26 /50.38|289.97 /89.03|

These earlier measurements remain available for reproducibility alongside
the updated evaluation; their different runtime revisions are recorded in
the data. These 25-step results do not replace the
200-step suite, imply linear CP scaling or establish maximum capacity. The
single-card N532 case is slightly slower resident and has a higher allocated
peak, although its reserved/NVML peaks are lower. All metrics are available
in the [public records](performance/README.md).

## Reproducibility

The [records and recomputation scripts](performance/README.md) preserve actual
N, protocol and provenance fields. Model weights and inputs are not included.
Private raw logs, coordinates, device UUIDs and intermediate tensors are not
part of the source distribution. See [numerical validation](NUMERICS.md) for
agreement metrics; speed alone does not establish correctness.
