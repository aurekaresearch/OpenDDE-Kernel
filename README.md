# OpenDDE-Kernel

GPU kernels and model-level inference acceleration for [OpenDDE](https://github.com/aurekaresearch/OpenDDE). OpenDDE-Kernel combines custom CUDA, Triton/Gluon, and cuBLAS kernels with cuEquivariance and BioIR, automatically selecting implementations based on GPU architecture and input shapes.

- Triangle attention and triangle multiplicative updates
- Pairformer transition and diffusion-stage fusion
- Single-GPU and multi-GPU context-parallel (CP) inference
- Standalone PyTorch operator APIs and drop-in OpenDDE CLI acceleration

[Changes in 1.1.1](CHANGELOG.md#111) · [Quick start](docs/QUICKSTART.md) · [Installation](docs/INSTALLATION.md) · [Operator API](docs/USAGE.md) · [Context parallelism](docs/CP_INFERENCE.md) · [Benchmarks](docs/PERFORMANCE.md) · [Contributing](CONTRIBUTING.md)

## Supported GPUs

Both Linux wheels include native prediction workers compiled for these [CUDA architectures](https://developer.nvidia.com/cuda/gpus).

| Architecture | CUDA target | Example GPUs |
| --- | --- | --- |
| Ampere | `sm_80` | A100, A800 |
| Hopper | `sm_90` | H100, H200, H20 |
| Blackwell | `sm_100` | B200 |
| Blackwell workstation and desktop | `sm_120` | RTX PRO 5000 Blackwell, GeForce RTX 5090 |

We tested inference on A800, H200 and RTX PRO 5000 Blackwell with x86_64 hosts.

## Installation

Install OpenDDE-Kernel from [PyPI](https://pypi.org/project/opendde-kernel/). On supported Linux hosts, pip selects the x86_64 or aarch64 wheel automatically. Each wheel includes the CUDA operator library and native workers for all four GPU targets.

```bash
# Standalone operators
python -m pip install --only-binary=opendde-kernel "opendde-kernel==1.1.1"

# Prediction with OpenDDE
python -m pip install --only-binary=opendde-kernel "opendde-kernel==1.1.1" "opendde[gpu]>=2.0.0,<3"
# Or use uv
uv pip install --only-binary opendde-kernel "opendde-kernel==1.1.1" "opendde[gpu]>=2.0.0,<3"
```

Use Python 3.12–3.14 and a CUDA 13 compatible NVIDIA driver. The native wheels require glibc 2.34 or newer on x86_64 and 2.38 or newer on aarch64. See [installation and wheel downloads](docs/INSTALLATION.md) and [ARM64 requirements](docs/ARM64.md).

```bash
python -m pip check
opendde-kernel-doctor
```

## Quick start

### Single-GPU inference with OpenDDE-Kernel

Place the OpenDDE v2 checkpoint at `$OPENDDE_ROOT_DIR/checkpoint/opendde_v2.pt`. For each protein chain in `input.json`, provide paired and unpaired A3M paths.

```bash
export OPENDDE_ROOT_DIR=/path/to/opendde_data

# Default: 10 cycles, all attention heads
opendde-kernel --devices 0 -- pred -i input.json -o outputs --seeds 101,102

# Optional: attention head compression and early stopping
opendde-kernel --devices 0 --attn-compression --early-stop -- pred -i input.json -o outputs-fast --seeds 101,102
```

Attention head compression and early stopping are off by default. Use either or both **before** `-- pred`. Check `effective_cycles` and `attention_heads_executed` in `outputs-fast/run.json`. See [single-device options](src/runtime/portable/README.md#single-device-options).

### OpenDDE CLI inference

Once installed alongside OpenDDE, standard `opendde pred` commands automatically use OpenDDE-Kernel:

```bash
opendde pred -i input.json -o outputs --model_name opendde_v2 \
  --load_checkpoint_path /path/to/weights.pt \
  --step 25 \
  --cycle 10 \
  --sample 5 \
  --seeds 101,102 \
  --dtype bf16
```

- **Denoising steps**: 25 steps (`--step 25`) is the recommended default and already achieves strong accuracy and speed. For more robust predictions on challenging targets, increase `--step` to `200`.
- **Samples**: `--seeds 101,102 --sample 5` generates 10 structures total.
- **Toggle**: Set `OPENDDE_KERNEL=0` to disable kernel acceleration and run standard OpenDDE.

Next, see [Changes in 1.1.1](CHANGELOG.md#111) · [Quick start](docs/QUICKSTART.md) for downloading common chemical data (CCD) and running the bundled sample input. An OpenDDE v2 checkpoint is required (v1 checkpoints are incompatible).

### Multi-GPU (context-parallel) inference

For [native context parallelism](src/runtime/portable/README.md#local-multi-gpu-prediction), leave both single-GPU options off:

```bash
opendde-kernel --devices 0,1,2,3 --cp 4 -- pred -i input.json -o outputs-cp4 --seeds 101,102
```

Launch across multiple GPUs with `torchrun`:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --standalone --nproc-per-node=4 -m runner.batch_inference pred \
  -i input.json -o outputs-cp4 --model_name opendde_v2 \
  --load_checkpoint_path /path/to/weights.pt \
  --step 25 \
  --cycle 10 \
  --sample 5 \
  --seeds 101,102 \
  --dtype bf16
```

All launched ranks form a single context-parallel group (hybrid DP × CP is not yet supported). With `torchrun`, the diffusion stage uses BioIR if installed and native diffusion otherwise. BioIR 0.2.1 is optional and requires glibc 2.34 or newer on x86_64.

For very long sequences, enable row-owned low-memory mode with a single switch:

```bash
export OPENDDE_KERNEL_MEMORY_MODE=low_memory
```

See [Context parallelism](docs/CP_INFERENCE.md) for large-input capacity and GPU-count selection.

### Standalone PyTorch operators

Standalone operators can be called directly in PyTorch without OpenDDE installed:

```bash
python examples/triangle_attention.py --device cpu --backend torch
python examples/triangle_attention.py --device cuda --backend cuda --tokens 128
```

```python
from opendde_kernel import triangle_attention_update

# x: [..., N, N, C], mask: [..., N, N] or None
# weights: TriangleAttentionWeights, policy: ExecutionPolicy
y = triangle_attention_update(
    x, mask, weights, starting=True,
    save_backward_state=False, policy=policy,
)
```

See [Operator API](docs/USAGE.md) for weight initialization, backend selection, and device capability queries.

## Performance

### Single-GPU inference vs. OpenDDE-Kernel 1.0.0

We compared 1.1.0 release candidates with 1.0.0 on an A800 (80 GB). Both ran OpenDDE v2 with 10 cycles, 25 diffusion steps, five seeds and five samples per seed. Attention head compression and early stopping were off.

| OpenBench task | Targets | OOMs (1.0.0 → 1.1.0) | Peak memory saved | Engine speedup |
| --- | ---: | ---: | ---: | ---: |
| Protein monomer | 504 | 8 → 0 | 66% | **1.41×** |
| Protein–protein | 297 | 11 → 3 | 66% | **1.79×** |
| Antibody–antigen | 117 | 24 → 0 | 64% | **1.95×** |
| Protein–RNA | 93 | 12 → 0 | 68% | **1.90×** |
| Protein–DNA | 148 | 13 → 0 | 67% | **1.77×** |
| Protein–ligand | 160 | 6 → 0 | 68% | **1.71×** |

The table reports median steady-state engine speedup and peak GPU memory savings on paired runs. Out-of-memory failures fell from 74 to 3 across 1,319 targets, including a stratified sample of 160 protein–ligand complexes.

See [OpenBench accuracy results for 1.1.0 vs. 1.0.0](docs/PERFORMANCE.md#openbench-accuracy-for-110-vs-100) for all six tasks, paired comparisons and ligand results by similarity.

### Single-GPU inference speed vs. ColabFold-CUDA

The table shows **median time saved per input** using the [two optional accelerations](#single-gpu-inference-with-opendde-kernel), attention head compression and early stopping. Both engines ran OpenDDE v2 with 25 diffusion steps and five samples per seed.

| GPU | Input tokens (N) | Cold start savings | Resident savings | Overall savings |
| --- | ---: | ---: | ---: | ---: |
| RTX PRO 5000 | 196–1089 | 14.0% | 14.1% | **13.8%** |
| A800 | 218–1092 | 11.1% | 21.5% | **14.0%** |
| H200 | 218–1092 | 5.1% | 14.9% | **8.0%** |

Cold start covers launch through the first seed’s outputs. Resident time covers the second seed in the same process. Overall time includes both seeds and process exit.

### Peak GPU memory

![Peak GPU memory for OpenDDE-Kernel and ColabFold-CUDA on RTX PRO 5000, A800 and H200](docs/assets/cf-memory.png)

The ColabFold-CUDA table and figure use the same length-matched inputs from the 1.1.0 release candidate (RC10), before the long-input update. Both options are off by default and can affect prediction quality. See [benchmark methodology](docs/PERFORMANCE.md#single-gpu-inference-vs-colabfold-cuda) and [per-input measurements](docs/performance/cf-single-gpu.csv).

### Choosing a CP group size

Start with one GPU. If you run out of memory, try **CP2**, then **CP4** or **CP8**. Use the smallest group that fits.

Version 1.1.0 processes large structural refiner inputs in smaller tiles. We measured single-GPU capacity using synthetic single chains with 125 MSA rows.

| GPU | Largest input tested successfully (tokens) |
| --- | ---: |
| RTX PRO 5000 Blackwell (72 GB) | 2,280 |
| A800 (80 GB) | 2,400 |
| H200 (141 GB) | 2,897 |

Capacity varies with atom count, MSA depth and available memory. The 1.0.0 guide suggested switching to CP around 1,200 tokens on A800 and 1,500 on H200. See the [original multi-GPU measurements](docs/CP_INFERENCE.md#large-input-low-memory-mode).

For [native multi-GPU inference](src/runtime/portable/README.md#local-multi-gpu-prediction), select GPUs with the same compute capability on one host. The launcher infers the group size from `--devices`. If you specify `--cp`, it must match the number of selected GPUs.

## Numerical validation

On OpenBench targets where both versions produced all 25 structures, mean lDDT for top-ranked monomers rose from 0.8821 to 0.8825. Across four interface tasks, changes in mean top-ranked DockQ ranged from −0.0119 to +0.0043.

Attention head compression and early stopping can change structure rankings and interface accuracy. Compare with the default settings on representative inputs.

For workloads requiring closer arithmetic parity with reference PyTorch in CP mode, set `OPENDDE_KERNEL_NUMERIC_MODE=compat` (see [Source-compatible trunk arithmetic](docs/CP_INFERENCE.md#source-compatible-trunk-arithmetic)). See the [1.0.0 validation results](docs/PERFORMANCE.md#numerical-validation) for the original integration.

## Development

```bash
python -m pip install -r requirements/test.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps -e .
python -m pytest -q -p no:cacheprovider tests/unit
```

Unit tests run on CPU and cover Python APIs, dispatch logic, and packaging. See [Contributing](CONTRIBUTING.md) and [Support](SUPPORT.md).

## License

Licensed under [Apache-2.0](LICENSE). Third-party and vendored components remain under their respective upstream licenses; see [NOTICE](NOTICE) and [Third-party notices](docs/THIRD_PARTY.md).
