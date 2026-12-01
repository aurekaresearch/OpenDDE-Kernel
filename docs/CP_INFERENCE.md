# Context-parallel inference

Context parallelism partitions supported model computation across a group of
GPUs. The same input is processed by all ranks in the group; only the output
owner publishes predictions. CP can increase capacity, but communication and
replicated stages mean latency does not scale linearly with GPU count.

See [choosing a GPU count](CP_SELECTION.md) for same-input H200 latency,
GPU-seconds and peak device memory at eight measured input lengths.

For the optional row-owned large-input configuration, see the
[capacity guide](LARGE_INPUT_INFERENCE.md).

## Run

Install the [compatible consumer and runtime](COMPATIBILITY.md), then use its
normal distributed entry point. The example matches the 25-step CP protocol:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc-per-node=2 -m runner.batch_inference pred \
  -i input.json -o outputs --model_name opendde_v2 \
  --load_checkpoint_path /path/to/weights.pt \
  --step 25 \
  --cycle 10 \
  --sample 5 \
  --seeds 101,102 \
  --dtype bf16
```

Use matching device/process counts for CP3, CP4 or CP8. CP size defaults to
world size. `OPENDDE_KERNEL_CP_SIZE`, when set, must equal world size. This
entry supports one CP group, not mixed DP x CP. Insufficient devices or
conflicting group settings are errors, not silently modified configurations.

`--step 25` means 25 diffusion denoising steps, not 25 recycles. `--cycle 10`
sets ten trunk recycles. `--sample 5` applies to each seed, for ten generated
samples across seeds 101 and 102. Use `--step 200` when a 200-step prediction
is desired; it is not the workload measured in the CP figures. These explicit
options do not alter the consumer's CLI defaults.

`OPENDDE_KERNEL=0` disables integration. `OPENDDE_KERNEL=1` requires a compatible
consumer; automatic mode warns and retains the original consumer behavior
when its source contract is unsupported.

## Validation coverage

See [native CLI validation](CLI_VALIDATION.md) for the packaged release,
including generation-matched results. The following additional cases are
from the earlier versioned [CP benchmark suite](PERFORMANCE.md#context-parallel-suite).

| CP | Completed finite-output checks | Matched Torch numerical comparisons |
| ---: | --- | --- |
| 1 | N196, N201, N532, N1094 | N196 |
| 2 | N196, N532, N1094 | N196, N532, N1094 |
| 3 | N196 smoke; N532 | N532 |
| 4 | N196 smoke; N532, N1094 | N1094 |
| 8 | N196 smoke; N532, N1094 and repeated-seed checks | N532 with source-compatible mode |

Regressions use 25 steps, 10 recycles and two seeds with five samples each;
smoke checks use two steps and one recycle. These are representative checks,
not a maximum-length or full 200-step qualification. User settings are not
restricted to the values used by the tests.

## Capacity

Maximum input size depends on tokens, atoms, MSA, precision, sample count,
selected operators and temporary-buffer lifetimes. A completed input is a
lower bound on demonstrated capacity, not a measured OOM boundary.

Exact OOM boundaries have not been measured for every default configuration.
The results below use the documented row-owned memory configuration; they
should not be interpreted as limits for every input or option combination.

The separately tested row-owned recipe has now completed CP2/CP4/CP8 at
N1834/2275/3001 on physical 79.25-GiB devices and N2275/3001/4180 on physical
139.79-GiB devices. See [experimental capacity results](LARGE_INPUT_INFERENCE.md)
for the required switches and numerical limitations.

See [performance](PERFORMANCE.md) and [numerical validation](NUMERICS.md) for
measured comparisons and their scope.
