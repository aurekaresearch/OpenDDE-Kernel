# Installation & Compatibility

## Install from PyPI

For prediction, pair Kernel 1.1.1 with a compatible stable OpenDDE 2.x
release (`>=2.0.0,<3`). OpenDDE 2.0.0 and 2.0.1 both meet this requirement.
Installing the standalone operators does not require OpenDDE. The launcher
still verifies the model interface, checkpoint and CUDA runtime for the
selected path.

OpenDDE-Kernel 1.1.1 uses a single PyPI project with a source distribution and two prebuilt Linux wheels. Install in a Python 3.12–3.14 virtual environment. For native prediction, use the binary wheel and an NVIDIA driver compatible with CUDA 13.0.

```bash
# Install the native runtime and OpenDDE together
python -m pip install --only-binary=opendde-kernel "opendde-kernel==1.1.1" "opendde[gpu]>=2.0.0,<3"

# To install just OpenDDE-Kernel with uv
uv pip install --only-binary opendde-kernel "opendde-kernel==1.1.1"
```

| Linux host | PyPI wheel tag | Native worker requirements |
| --- | --- | --- |
| x86_64 | `py3-none-manylinux_2_34_x86_64` | glibc ≥ 2.34, GLIBCXX ≥ 3.4.29, OpenSSL 3 |
| [aarch64](ARM64.md) | `py3-none-manylinux_2_38_aarch64` | glibc ≥ 2.38, GLIBCXX ≥ 3.4.32, OpenSSL 3 |

Each wheel includes the CUDA operator library and prediction workers for SM80, SM90, SM100 and SM120. The launcher selects the worker for the GPU at runtime. The native path uses PyTorch 2.12.1 with CUDA 13.0. BioIR is optional on x86_64 and available through `opendde-kernel[bioir]==1.1.0`.

To download the matching wheel or the source distribution from PyPI without installing it, run the corresponding command on the target host.

```bash
python -m pip download --only-binary=:all: --no-deps "opendde-kernel==1.1.1"
python -m pip download --no-binary=:all: --no-deps "opendde-kernel==1.1.1"
```

Building the Python package from source can compile the operator library locally. The prebuilt prediction workers are assembled separately during release. Use the platform wheel for `opendde-kernel --devices 0 -- pred`.

If `pip check` flags the cuSPARSELt 0.8.1 platform tag on ARM, see the [ARM64 troubleshooting steps](ARM64.md#if-pip-reports-an-unsupported-cusparselt-platform).

Verify your environment after installation.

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
pip install lru-dict "numpy>=1.26"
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
