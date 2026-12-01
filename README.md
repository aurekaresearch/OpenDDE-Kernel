# OpenDDE-Kernel

GPU kernels and model-level inference acceleration for OpenDDE. OpenDDE-Kernel combines custom CUDA, Triton/Gluon, and cuBLAS kernels with cuEquivariance and BioIR, automatically selecting implementations based on GPU architecture and input shapes.

- Triangle attention and triangle multiplicative updates
- Pairformer transition and diffusion-stage fusion
- Single-GPU and multi-GPU context-parallel (CP) inference
- Standalone PyTorch operator APIs and drop-in OpenDDE CLI acceleration

[Quick start](docs/QUICKSTART.md) · [Installation](docs/INSTALLATION.md) · [Operator API](docs/USAGE.md) · [Context parallelism](docs/CP_INFERENCE.md) · [Compatibility](docs/COMPATIBILITY.md) · [Benchmarks](docs/PERFORMANCE.md) · [Contributing](CONTRIBUTING.md)

## Installation

### Prebuilt inference bundle

For Linux x86_64 systems with NVIDIA GPUs, extract the repository archive and run:

```bash
python3 scripts/setup_inference.py
source .venv/bin/activate
```

This sets up an isolated `.venv` with matched OpenDDE and OpenDDE-Kernel wheels and runs a quick CUDA smoke test. Prebuilt binaries target Linux `x86_64` (`glibc >= 2.34`), Python 3.14, PyTorch 2.15, and CUDA 13.2; see [Compatibility](docs/COMPATIBILITY.md) for tested environments and GPU coverage.

Next, see [Quick start](docs/QUICKSTART.md) to download common chemical data (CCD) and run the bundled sample input. You will need an OpenDDE v2 checkpoint (obtained separately; v1 checkpoints are incompatible).

For development installs, custom builds, or other Python/CUDA versions, see [Installation](docs/INSTALLATION.md), [Building from source](docs/BUILD.md), and [Artifact-index installation](docs/AUTOMATIC_INSTALLATION.md).

## Quick start

### Standalone PyTorch operators

Standalone operators can be used directly in PyTorch without OpenDDE installed:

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

### OpenDDE CLI inference

When installed alongside a [compatible OpenDDE build](docs/COMPATIBILITY.md#opendde-integration), standard `opendde pred` commands automatically use accelerated kernels:

```bash
opendde pred -i input.json -o outputs --model_name opendde_v2 \
  --load_checkpoint_path /path/to/weights.pt \
  --step 25 \
  --cycle 10 \
  --sample 5 \
  --seeds 101,102 \
  --dtype bf16
```

Here `--seeds 101,102 --sample 5` generates 10 structures total. Set `OPENDDE_KERNEL=0` to disable kernel acceleration and fall back to default OpenDDE execution.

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

All launched ranks form a single context-parallel group (hybrid DP × CP is not yet supported). By default, the CP pipeline pairs OpenDDE-Kernel's distributed trunk kernels with BioIR for the diffusion stage. Adjust `CUDA_VISIBLE_DEVICES` and `--nproc-per-node` to scale the group size; see [Context parallelism](docs/CP_INFERENCE.md) for details.

## Performance

See [H200 CLI benchmarks](docs/CLI_VALIDATION.md) for end-to-end single-GPU and CP2/4/8 latency and memory results, and [GPU selection guide](docs/CP_SELECTION.md) for latency vs. GPU-hour trade-offs.

| Benchmark suite | Diffusion steps (`--step`) | Recycles (`--cycle`) | Seeds | Samples / seed | Precision |
| --- | ---: | ---: | --- | ---: | --- |
| Single-GPU | 200 | 10 | 101, 102 | 5 | BF16 AMP (FP32 weights) |
| Context-parallel (CP) | 25 | 10 | 101, 102 | 5 | BF16 AMP (FP32 weights) |

Both suites run with fixture MSAs under BF16 mixed precision; see [precision scope](docs/COMPATIBILITY.md#precision-and-inference-scope) and [benchmark methodology](docs/PERFORMANCE.md).

### Single-GPU benchmarks

These figures compare 30 inputs per device (~100–1,200 tokens) against the matched BioIR 0.2.1 integration, using 200 diffusion steps. The quick-start commands above use 25 steps.

![Single-GPU inference speedup](docs/assets/speed.png)

![Single-GPU peak allocated memory](docs/assets/memory.png)

### Choosing a CP group size

Start with the smallest GPU group that fits the input. These ranges are approximate starting points for 25 diffusion steps and five samples per seed, not hard token limits. For very long sequences, combine the GPU counts below with the [large-input memory configuration](docs/LARGE_INPUT_INFERENCE.md).

| GPUs per prediction | A800 (80 GiB) | H200 (140 GiB) |
| --- | --- | --- |
| 1 (Single GPU) | Up to ~1,200 tokens | Up to ~1,500 tokens |
| 2 (CP2) | ~1,200–1,800 | ~1,500–2,000 |
| 4 (CP4) | ~1,800–2,250 | ~2,000–3,000 |
| 8 (CP8) | ~2,250–3,000 | ~3,000–4,180 |

Near a range boundary, prefer fewer GPUs to minimize total GPU-hours, or more GPUs to reduce wall-clock latency and memory pressure. See [CP timings and cost](docs/CP_SELECTION.md) and [capacity benchmarks](docs/LARGE_INPUT_INFERENCE.md).

## Numerical validation

Validation covers standalone operator outputs, intermediate trunk/diffusion activations, predicted coordinates, and confidence metrics. On the H200 N1094 benchmark, both OpenDDE-Kernel and BioIR reach a median experimental Cα RMSD of ~0.81 Å across tested CP group sizes.

Workloads requiring closer arithmetic parity with reference PyTorch can enable [source-compatible CP mode](docs/LARGE_INPUT_INFERENCE.md#source-compatible-trunk-arithmetic) at the cost of throughput. Full per-target distributions and edge cases are documented in [Numerical validation](docs/NUMERICS.md) and [H200 validation](docs/H200_VALIDATION.md).

## Development

```bash
python -m pip install -r requirements/test.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m pytest -q -p no:cacheprovider tests/unit
```

Unit tests run on CPU and cover Python APIs, dispatch logic, and packaging. Kernel changes should also be verified for numerical accuracy and performance on target GPUs. See [Contributing](CONTRIBUTING.md) and [Support](SUPPORT.md).

## License

Licensed under [Apache-2.0](LICENSE). Third-party and vendored components remain under their respective upstream licenses; see [NOTICE](NOTICE) and [Third-party notices](docs/THIRD_PARTY.md).
