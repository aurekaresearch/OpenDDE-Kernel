# Context-parallel inference

For the packaged workers, use `opendde-kernel --devices 0,1 --cp 2 -- pred -i job.json -o results --seeds 101,102`. The launcher manages local ranks. See [native multi-GPU prediction](../src/runtime/portable/README.md#local-multi-gpu-prediction) for requirements, limitations and the separate low-memory option. The `torchrun` examples below apply to the existing OpenDDE integration.

Context parallelism (CP) partitions pair representations and trunk computation across a group of GPUs to fit longer complexes and lower wall-clock latency. All ranks process the same input jointly, and rank 0 writes the predicted structures.

## Launch a multi-GPU prediction

Use `torchrun` with the standard OpenDDE prediction command:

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

Adjust `CUDA_VISIBLE_DEVICES` and `--nproc-per-node` for CP2, CP3, CP4, or CP8. By default, `OPENDDE_KERNEL_CP_SIZE` equals `WORLD_SIZE` (hybrid DP × CP is not yet supported).

- **Steps**: `--step 25` is the recommended default; use `--step 200` for higher robustness on challenging targets.
- **Diffusion stage**: Standard PyPI installs include official `bionemo-ir==0.2.1` for the default CP diffusion delegate (`portable-v3`) and `low_memory` CP mode. In minimal `--no-deps` environments without BioIR, standard CP automatically falls back to OpenDDE-Kernel's native diffusion path.

## Local pair transitions

Each CP rank writes its valid rows into a fresh output and clears only the
padding. The projection uses tile alignment and supported tensor layouts
for dispatch. It has no sequence-length cutoff. The standard path keeps
BF16 outputs and the original LayerNorm.

For an experimental INT8 A/B projection on the main pair stack, set
`OPENDDE_KERNEL_CP_INT8_TRANSITION=1` on **all ranks** before launching
the wheel with torchrun. Leave this unset for the default BF16 path.
It needs fast mode and the local CP transition backend. The setting leaves
the final projection, communication, channel count and recycle schedule
unchanged. This alters numerical results. Inspect the per-rank
`transition.int8_calls` count in the CP work-sharing report before comparing
performance and validate final structures on the intended workload.

## Large-input low-memory mode

For large complexes whose pair representations exceed default CP memory, enable row-owned storage with a single switch:

```bash
export OPENDDE_KERNEL_MEMORY_MODE=low_memory
```

Each rank keeps only its assigned pair rows across trunk, refiner, and diffusion while rank 0 still publishes the complete predicted structure.

Demonstrated capacity (original MSA, 25 steps, 10 recycles, 2 seeds × 5 samples):

| GPU memory | CP2 | CP4 | CP8 |
| --- | ---: | ---: | ---: |
| A800 (80 GiB) | 1,834 tokens | 2,275 tokens | 3,001 tokens |
| H200 (140 GiB) | 2,275 tokens | 3,001 tokens | 4,180 tokens |

At 4,180 tokens on H200 (CP8), peak PyTorch allocated memory was 79.48 GiB and peak NVML device memory was 138.90 GiB.

## Source-compatible trunk arithmetic

For tighter floating-point parity with reference PyTorch in CP mode (at higher latency):

```bash
export OPENDDE_KERNEL_NUMERIC_MODE=compat
```

This enables row-owned CP storage with source-rounded arithmetic in Template, MSA, and Main Pairformer layers. On expanded N1834 CP4 stress tests, `compat` mode brings all-atom RMSD vs. shared-CP PyTorch from 0.90–19.18 Å down to **0.10–0.29 Å**.

## Choosing a GPU count (H200)

Each cell shows `resident seconds / GPU-seconds / peak NVML GiB per GPU` (single-node H200, 25 steps, 10 recycles, 5 samples per seed; `GPU-seconds = GPUs × resident seconds`):

| Tokens | Memory mode | CP1 | CP2 | CP4 | CP8 |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 532 | Default | 19.8 / 19.8 / 26.3 | 16.3 / 32.6 / 26.5 | 13.7 / 54.9 / 25.3 | — |
| 1,094 | Default | 87.5 / 87.5 / 73.6 | 72.2 / 144.5 / 49.8 | 51.3 / 205.3 / 52.4 | 48.2 / 385.5 / 51.9 |
| 1,536 | Default | 177.2 / 177.2 / 132.7 | 154.5 / 309.1 / 72.5 | — | — |
| 1,977 | `low_memory` | — | 245.4 / 490.9 / 115.8 | 149.7 / 598.6 / 85.2 | 110.0 / 879.7 / 58.9 |
| 2,275 | `low_memory` | — | 563.7 / 1,127.4 / 129.5 | 256.7 / 1,026.7 / 97.3 | — |
| 2,631 | `low_memory` | — | 791.9 / 1,583.7 / 134.9 | 342.9 / 1,371.8 / 113.8 | 234.8 / 1,878.1 / 77.6 |
| 3,001 | `low_memory` | — | — | 699.5 / 2,798.0 / 137.6 | 316.4 / 2,530.9 / 98.1 |
| 3,584 | `low_memory` | — | OOM | 835.2 / 3,340.7 / 133.2 | 410.6 / 3,284.5 / 126.6 |

- **≤ 1,500 tokens (H200)**: Use **1 GPU** for lowest GPU-hour cost, or **2–4 GPUs** for lower latency.
- **1,500–2,200 tokens**: Use **2 GPUs** (`low_memory`) for economy, or **4 GPUs** for ~1.6–2.2× faster turnaround.
- **2,200–3,000 tokens**: **4 GPUs** beats 2 GPUs in both wall time and GPU-seconds.
- **3,000+ tokens**: **8 GPUs** (`low_memory`) beats 4 GPUs in both wall time and GPU-seconds and scales up to 4,180+ tokens.

Raw selection sweep data: [`performance/h200-cp25/results.csv`](performance/h200-cp25/results.csv), [`performance/cp-capacity.json`](performance/cp-capacity.json).
