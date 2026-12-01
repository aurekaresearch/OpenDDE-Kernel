# OpenDDE-Kernel

GPU kernels and model-level inference acceleration for [OpenDDE](https://github.com/aurekaresearch/OpenDDE). OpenDDE-Kernel combines custom CUDA, Triton/Gluon, and cuBLAS kernels with cuEquivariance and BioIR, automatically selecting implementations based on GPU architecture and input shapes.

- Triangle attention and triangle multiplicative updates
- Pairformer transition and diffusion-stage fusion
- Single-GPU and multi-GPU context-parallel (CP) inference
- Standalone PyTorch operator APIs and drop-in OpenDDE CLI acceleration

[Quick start](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/QUICKSTART.md) · [Installation](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/INSTALLATION.md) · [Operator API](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/USAGE.md) · [Context parallelism](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/CP_INFERENCE.md) · [Benchmarks](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/PERFORMANCE.md) · [Contributing](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/CONTRIBUTING.md)

## Supported GPUs

OpenDDE-Kernel requires **Linux `x86_64` (`glibc >= 2.34`)** and an NVIDIA GPU with **BF16 Tensor Cores (Compute Capability ≥ 8.0)**. Windows and macOS are supported for CPU reference testing only.

| GPU tier | Compute Capability | Example GPUs | Acceleration path | Notes |
| --- | --- | --- | --- | --- |
| **Hopper** | `sm_90` | **H200, H100, H20** | Native CUDA core + SM90 Gluon TMA/wgmma | Primary tested tier; full single-GPU & CP2/4/8 |
| **Ampere datacenter** | `sm_80` | **A100, A800** | Native CUDA core + SM80 MMA CUDA kernel | Full single-GPU & CP2/4/8 |
| **Blackwell workstation** | `sm_120` | **RTX PRO 5000** (and RTX 50-series) | Native CUDA core + SM120 MMA CUDA kernel | Tested on RTX PRO 5000 |
| **Other Ampere / Ada / Blackwell** | `sm_86`, `sm_89`, `sm_100` | L40S, A10, RTX 3090 / 4090, B200 | Native CUDA core + portable Triton kernels | **Gaming GPUs (≤ 24 GiB VRAM)** can only fit short inputs (~400–600 tokens); ≥ 48–80 GiB VRAM is recommended for typical complexes |
| **Pre-Ampere (unsupported)** | `< 8.0` | V100, T4, RTX 20-series, GTX 10-series | Not supported | Lacks BF16 Tensor Cores |

## Installation

OpenDDE-Kernel supports Python 3.12–3.14 on Linux `x86_64` (`glibc >= 2.34`). On Linux `x86_64`, a single command installs the complete CUDA 13.0 runtime (PyTorch 2.12, prebuilt native CUDA core, BioIR 0.2.1, and cuEquivariance) directly from PyPI — no extra index URL required:

```bash
# Standalone
uv pip install opendde-kernel
# or: pip install opendde-kernel

# Together with OpenDDE
uv pip install "opendde[gpu]"
# or: pip install "opendde[gpu]"
```

Verify your environment after installation:

```bash
opendde-kernel-doctor
```

See [Installation & Compatibility](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/INSTALLATION.md) for custom PyTorch/CUDA platforms, source compilation, and runtime environment variables.

## Quick start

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

Next, see [Quick start](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/QUICKSTART.md) for downloading common chemical data (CCD) and running the bundled sample input. An OpenDDE v2 checkpoint is required (v1 checkpoints are incompatible).

### Multi-GPU (context-parallel) inference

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

All launched ranks form a single context-parallel group (hybrid DP × CP is not yet supported). By default, CP pairs OpenDDE-Kernel's distributed trunk kernels with BioIR for the diffusion stage (and automatically falls back to native diffusion if BioIR is not installed).

For very long sequences, enable row-owned low-memory mode with a single switch:

```bash
export OPENDDE_KERNEL_MEMORY_MODE=low_memory
```

See [Context parallelism](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/CP_INFERENCE.md) for large-input capacity and GPU-count selection.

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

See [Operator API](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/USAGE.md) for weight initialization, backend selection, and device capability queries.

## Performance

See [Benchmarks & Numerical Validation](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/PERFORMANCE.md) for single-GPU and CP2/4/8 latency, memory, and accuracy results, and [Choosing a GPU count](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/CP_INFERENCE.md#choosing-a-gpu-count-h200) for latency vs. GPU-hour trade-offs.

| Benchmark suite | Diffusion steps | Recycles | Seeds | Samples / seed | Precision |
| --- | ---: | ---: | --- | ---: | --- |
| Single-GPU | 200 | 10 | 101, 102 | 5 | BF16 AMP (FP32 weights) |
| Context-parallel (CP) | 25 | 10 | 101, 102 | 5 | BF16 AMP (FP32 weights) |

### Single-GPU benchmarks

Comparison across 30 inputs per device (~100–1,200 tokens) against the matched BioIR 0.2.1 integration with 200 diffusion steps:

![Single-GPU inference speedup](https://raw.githubusercontent.com/aurekaresearch/OpenDDE-Kernel/main/docs/assets/speed.png)

![Single-GPU peak allocated memory](https://raw.githubusercontent.com/aurekaresearch/OpenDDE-Kernel/main/docs/assets/memory.png)

### Choosing a CP group size

Start with the smallest GPU group that fits your target length (approximate guidelines for 25 diffusion steps, 5 samples per seed; combine with `OPENDDE_KERNEL_MEMORY_MODE=low_memory` for very long sequences):

| GPUs per prediction | A800 (80 GiB) | H200 (140 GiB) |
| --- | --- | --- |
| 1 (Single GPU) | Up to ~1,200 tokens | Up to ~1,500 tokens |
| 2 (CP2) | ~1,200–1,800 | ~1,500–2,000 |
| 4 (CP4) | ~1,800–2,250 | ~2,000–3,000 |
| 8 (CP8) | ~2,250–3,000 | ~3,000–4,180 |

Near a range boundary, prefer fewer GPUs to minimize total GPU-hours, or more GPUs to reduce wall-clock latency and memory pressure. See [Context-parallel inference](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/CP_INFERENCE.md#choosing-a-gpu-count-h200) for detailed timings and capacity limits.

## Numerical validation

Validation covers standalone operator outputs, intermediate trunk and diffusion activations, predicted coordinates, and confidence metrics. On the H200 N1094 benchmark, both OpenDDE-Kernel and BioIR reach a median experimental Cα RMSD of ~0.81 Å across tested CP group sizes.

For workloads requiring closer arithmetic parity with reference PyTorch in CP mode, set `OPENDDE_KERNEL_NUMERIC_MODE=compat` (see [Source-compatible trunk arithmetic](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/CP_INFERENCE.md#source-compatible-trunk-arithmetic)). Full per-target distributions are documented in [Benchmarks & Numerical Validation](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/PERFORMANCE.md#numerical-validation).

## Development

```bash
python -m pip install -r requirements/test.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps -e .
python -m pytest -q -p no:cacheprovider tests/unit
```

Unit tests run on CPU and cover Python APIs, dispatch logic, and packaging. See [Contributing](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/CONTRIBUTING.md) and [Support](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/SUPPORT.md).

## License

Licensed under [Apache-2.0](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/LICENSE). Third-party and vendored components remain under their respective upstream licenses; see [NOTICE](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/NOTICE) and [Third-party notices](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/THIRD_PARTY.md).
