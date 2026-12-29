# Changelog

## [1.1.1]

### Changed

- Kernel selects OpenDDE integrations by the interfaces they use. Editing a
  comment or an unrelated method no longer disables an optimization.
- Removed the public `SemanticFingerprint`, `callable_semantic_fingerprint`
  and `require_semantic_fingerprint` APIs. Callers should check the specific
  methods and arguments they use. `SemanticContractError` remains available.

### Fixed

- Pairformer and triangle multiplication now preserve positional and keyword
  arguments across OpenDDE versions, including the chunk size, attention bias
  and backend selection. Restoring a stack allows it to be prepared again.
- Confidence calculations keep the original input and any retained intermediate
  tensors intact. Fused blocks now release temporary residuals even on errors.
- The `opendde-kernel --devices 0 -- pred` command now accepts compatible
  stable OpenDDE 2.x releases, including 2.0.1. Mixed inputs, `--portable`,
  `--cp-low-memory` and the reference path previously required exactly 2.0.0.
- The ARM64 installer now selects a compatible OpenDDE 2.x release.
- Mixed-input jobs can reuse alignment features across seeds with both
  OpenDDE 2.0.0 and 2.0.1. If the MSA interface is incompatible, Kernel
  delegates to the original OpenDDE featurizer.
- In automatic mode, OpenDDE can validate inputs before a device is selected.
  Kernel no longer raises an `AttributeError` that masks input errors.

### Compatibility

Use `uv pip install opendde-kernel==1.1.1 "opendde>=2.0.0,<3"` for prediction
on Linux x86_64 or aarch64. The OpenDDE and Kernel patch versions can advance
independently. Checkpoint, interface and GPU runtime checks still apply.

## [1.1.0]

### Added

- Run a standard protein prediction with `opendde-kernel --devices 0 -- pred`. The new launcher selects a bundled worker by host architecture, GPU and input size. The original `opendde pred` integration and standalone PyTorch operators remain available.
- On one GPU, pass `--attn-compression`, `--early-stop` or both before `-- pred`. Both options default to off. Check `run.json` for the actual cycles and attention heads used.
- Run local context parallelism with `--devices 0,1 --cp 2`. The launcher manages the ranks. Leave both single-GPU options off.
- Compare cold, resident and overall latency and sampled peak GPU memory against ColabFold-CUDA in the [benchmark report](docs/PERFORMANCE.md).

### Changed

- Compared with 1.0.0, the 1.1.0 release candidates delivered **1.41×–1.95× speedups in steady-state inference** and **64%–68% lower peak GPU memory usage**. These ranges reflect per-task medians across [six OpenBench tasks](README.md#single-gpu-inference-vs-opendde-kernel-100) on a single NVIDIA A800 (80 GB).
- The native single-GPU worker processes the structural refiner in bounded tiles for expanded lengths above 4,096. It preserves explicit allocator settings. Actual capacity depends on the input and available memory.
- PyPI now provides separate Linux wheels for x86_64 and aarch64. Both include the CUDA operator library and native prediction workers for SM80, SM90, SM100 and SM120.
- The [native runtime sources](src/runtime/README.md) are grouped under `src/runtime/` and included in the source distribution.
- BioIR 0.2.1 is an optional dependency on x86_64.

### Compatibility

Install from PyPI with `uv pip install opendde-kernel==1.1.0` or `python -m pip install --only-binary=opendde-kernel opendde-kernel==1.1.0`. Native workers require glibc 2.34 or newer on x86_64 and 2.38 or newer on aarch64. See the [installation requirements](docs/INSTALLATION.md) and [ARM64 guide](docs/ARM64.md).

GPU measurements cover x86_64 hosts with A800, H200 and RTX PRO 5000. SM100 and aarch64 GPU execution have not been verified on physical hardware.

## [1.0.0] - 2026-12-01

### Added

- **Drop-in OpenDDE CLI acceleration**: Automatic interface-based runner detection accelerates standard `opendde pred` commands on single GPU and multi-GPU `torchrun` runs without code changes.
- **Single-package PyPI distribution**: `opendde-kernel` publishes a single Python-version-agnostic `py3-none-manylinux_2_34_x86_64` wheel (covering Python 3.12–3.14 with `sm_80`, `sm_90`, `sm_100`, `sm_120` cubins — binary-compatible with `sm_86`/`sm_89` — plus `compute_80`/`compute_120` PTX for other/future `cc >= 8.0` GPUs) and source distribution (`sdist`). On Linux `x86_64`, `uv pip install opendde-kernel` installs PyTorch 2.12 (CUDA 13.0, Triton 3.7), official PyPI `bionemo-ir==0.2.1`, and `cuequivariance` directly from PyPI with no extra index URL required.
- **Automatic platform CUDA compilation**: Supports install-time compilation (`pip install --no-binary opendde-kernel --no-build-isolation --no-deps opendde-kernel`), explicit local builds (`opendde-kernel-build --inplace`), and file-locked on-demand cached builds, including automatic detection of host CUDA toolkits and pip-installed `nvidia/cu13` packages as well as SM80/SM120 FlashPairformer triangle attention.
- **Single-GPU & multi-GPU context parallelism (CP)**: Supports single-GPU acceleration and single-group CP inference (CP2/3/4/8), scaling up to 3,001 tokens on A800 (80 GiB) and 4,180 tokens on H200 (140 GiB). Includes automatic fallback to native diffusion in minimal `--no-deps` environments without BioIR.
- **Simplified runtime controls & diagnostics**:
  - `OPENDDE_KERNEL_MEMORY_MODE=low_memory` enables row-owned low-memory CP storage for large complexes.
  - `OPENDDE_KERNEL_NUMERIC_MODE=compat` enables source-compatible trunk pair arithmetic in CP mode.
  - `opendde-kernel-doctor` verifies Python, PyTorch/CUDA ABI, GPU compute capability, and native library loading.
- **Standalone PyTorch operators**: Functional `triangle_attention_update` and `triangle_multiplicative_update` APIs usable independently of OpenDDE.
- **Public benchmarks & validation records**: Reproducible timing, memory, and numerical validation datasets in `docs/performance/`.

### Compatibility

- **Platform**: Linux `x86_64` (`glibc >= 2.34`), Python 3.12–3.14, NVIDIA GPUs with BF16 Tensor Cores (`cc >= 8.0`: H200/H100/H20, A100/A800, RTX PRO 5000, L40S, B200, RTX 3090/4090/5090). Pre-Ampere GPUs (`cc < 8.0` such as V100, T4, RTX 20-series) are not supported; macOS and Windows are supported for CPU reference testing only.
- **Inference steps**: 25 denoising steps (`--step 25`) is the recommended default for speed and accuracy; increase `--step` to `200` for higher sampling robustness on challenging targets.
- **OpenDDE checkpoints**: Requires an OpenDDE v2 checkpoint (v1 checkpoints are incompatible).

Start with the [Quick start guide](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/QUICKSTART.md) or [Installation guide](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/INSTALLATION.md).

[Unreleased]: https://github.com/aurekaresearch/OpenDDE-Kernel/compare/v1.1.1...HEAD
[1.1.1]: https://github.com/aurekaresearch/OpenDDE-Kernel/releases/tag/v1.1.1
[1.1.0]: https://github.com/aurekaresearch/OpenDDE-Kernel/releases/tag/v1.1.0
[1.0.0]: https://github.com/aurekaresearch/OpenDDE-Kernel/releases/tag/v1.0.0
