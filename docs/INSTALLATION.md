# Installation & Compatibility

On Linux `x86_64`, installing `opendde-kernel` from PyPI downloads the prebuilt multi-architecture `py3-none-manylinux_2_34_x86_64` wheel and automatically installs the complete CUDA 13.0 runtime stack (PyTorch 2.12, Triton 3.7, official PyPI BioIR 0.2.1, and cuEquivariance 0.13) — no extra index URL required.

## Supported environments

| Component | Support |
| --- | --- |
| OS | Linux `x86_64`, `glibc >= 2.34` (Ubuntu 22.04+, Debian 12+, RHEL 9+); macOS/Windows are CPU reference only |
| Python | 3.12, 3.13, 3.14 (single `py3-none-manylinux_2_34_x86_64` wheel) |
| PyTorch & CUDA | PyTorch 2.12 (`torch>=2.12.0,<2.13.0`), CUDA 13.0, Triton 3.7, CUDA 13-capable NVIDIA driver |
| Prebuilt GPU cubins & PTX | `sm_80` (A100/A800, plus minor-compatible `sm_86` A10/RTX 3090 and `sm_89` L40S/RTX 4090), `sm_90` (H200/H100/H20), `sm_100` (B200), `sm_120` (RTX PRO 5000/RTX 5090), plus `compute_80`/`compute_120` PTX forward compatibility for other/future `cc >= 8.0` GPUs |
| Unsupported GPUs | Pre-Ampere GPUs (`cc < 8.0`: V100, T4, RTX 20-series, GTX 10-series) lack BF16 Tensor Cores |

## Install from PyPI (recommended)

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
python -m opendde_kernel.arch --json
```

> **Note for A100/A800 (`sm_80`) and RTX PRO 5000 (`sm_120`)**: The dedicated FlashPairformer SM80/SM120 triangle attention kernel is compiled via JIT on first use if `nvcc` and `ninja` are available; otherwise OpenDDE-Kernel automatically runs the portable Triton triangle attention kernel without errors. Hopper (`sm_90`: H200/H100/H20) uses Gluon JIT and requires no `nvcc`.

## Runtime environment variables

| Variable | Values | Behavior |
| --- | --- | --- |
| `OPENDDE_KERNEL` | `auto` (default), `1`, `0` | `auto` accelerates compatible OpenDDE runners; `1` fails fast on mismatch; `0` disables integration. |
| `OPENDDE_KERNEL_CP_SIZE` | integer (`== WORLD_SIZE`) | Explicit context-parallel group size (defaults to `WORLD_SIZE`). |
| `OPENDDE_KERNEL_BACKEND` | `opendde_kernel` (default), `torch`, `cueq`, `bioir` | Selects the inference backend. |
| `OPENDDE_KERNEL_MEMORY_MODE` | `default`, `low_memory` | Enables row-owned low-memory CP storage for large complexes (2,000–4,180 tokens). |
| `OPENDDE_KERNEL_NUMERIC_MODE` | `fast` (default), `compat` | Enables source-compatible trunk arithmetic in CP mode for tighter PyTorch parity. |

## CPU-only / reference installation

On macOS or Windows, `pip install opendde-kernel` installs only the lightweight pure-Python package. On Linux CPU-only machines:

```bash
pip install lru-dict
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-deps opendde-kernel
python -m opendde_kernel.demo
```

## Building from source (custom PyTorch / CUDA platforms)

If you need to compile the CUDA core for a different PyTorch/CUDA version (e.g., CUDA 12.8 or PyTorch 2.15 + CUDA 13.2), ensure you have GCC/G++, Ninja, and a matching `nvcc` (either host CUDA Toolkit or `pip install nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-cuda-cccl`), then install from the source distribution:

```bash
pip install --no-binary opendde-kernel --no-build-isolation --no-deps opendde-kernel
```

`setup.py` automatically detects your local GPU compute capability and compiles `lifernel_cuda.so` (plus `triattn_sm80_ext_32.so` / `triattn_sm120_ext_32.so` on SM80/SM120 GPUs) directly into `opendde_kernel/lib/`.

You can also trigger a local build at any time after installation:

```bash
opendde-kernel-build --inplace
```

Useful build overrides:

- `OPENDDE_KERNEL_BUILD_CUDA=1|0|auto`: force or disable install-time CUDA compilation
- `OPENDDE_KERNEL_CUDA_ARCH="8.0+PTX;9.0;10.0;12.0+PTX"`: override auto-detected GPU architectures
- `OPENDDE_KERNEL_AUTO_BUILD=0`: disable automatic first-use cached compilation

See [Quick start](QUICKSTART.md) for data preparation and running your first prediction.
