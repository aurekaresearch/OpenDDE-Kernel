# Quick start

For the native prediction command, see the [PyPI installation guide](INSTALLATION.md) and [native inference guide](../src/runtime/portable/README.md).

This guide walks through installing OpenDDE with OpenDDE-Kernel on Linux `x86_64` with an NVIDIA GPU (`cc >= 8.0`) and running your first prediction.

## 1. Install

Create a Python 3.12–3.14 virtual environment and install OpenDDE with GPU acceleration directly from PyPI:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --only-binary opendde-kernel "opendde-kernel==1.1.1" "opendde[gpu]>=2.0.0,<3"
```

Or with `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=opendde-kernel "opendde-kernel==1.1.1" "opendde[gpu]>=2.0.0,<3"
```

Verify the installation:

```bash
opendde-kernel-doctor
```

See [Installation & Compatibility](INSTALLATION.md) for supported GPUs, CPU-only setups, and custom-platform source builds.

## 2. Prepare common data and checkpoint

If you already have OpenDDE common chemical data (CCD), set `OPENDDE_ROOT_DIR` to that directory (in containers, make sure both `common/` and any symlink targets are mounted). Otherwise, download the common assets:

```bash
export OPENDDE_ROOT_DIR="$HOME/.cache/opendde"
python scripts/prepare_data.py --root "$OPENDDE_ROOT_DIR"
```

You also need an **OpenDDE v2** checkpoint (v1 checkpoints are incompatible). Contact the [OpenDDE maintainers](mailto:ai@aureka.com) if you need access to `opendde_v2` weights.

## 3. Run single-GPU inference

```bash
opendde pred \
  -i examples/tiny.json \
  -o ./outputs \
  --model_name opendde_v2 \
  --load_checkpoint_path /path/to/opendde-v2-checkpoint.pt \
  --use_msa false \
  --use_template false \
  --use_rna_msa false \
  --dtype bf16 \
  --step 25 \
  --cycle 10 \
  --sample 5 \
  --seeds 101,102
```

- **Denoising steps**: `--step 25` is the recommended default for fast, accurate inference. Increase `--step` to `200` for higher robustness on challenging targets.
- **Outputs**: Each seed generates 5 samples (10 total) under `outputs/tiny/seed_<seed>/predictions/`.
- **Verification**: Logs print `OPENDDE_KERNEL_INTEGRATION` with `"status": "selected"` and `OpenDDE-Kernel native preflight passed`. Set `OPENDDE_KERNEL=1` to fail fast if acceleration cannot activate, or `OPENDDE_KERNEL=0` to disable acceleration.

## 4. Run multi-GPU (context-parallel) inference

Launch across multiple GPUs with `torchrun`:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --standalone --nproc-per-node=4 -m runner.batch_inference pred \
  -i examples/tiny.json -o ./outputs-cp4 \
  --model_name opendde_v2 \
  --load_checkpoint_path /path/to/opendde-v2-checkpoint.pt \
  --use_msa false --use_template false --use_rna_msa false \
  --dtype bf16 --step 25 --cycle 10 --sample 5 --seeds 101,102
```

For very long sequences (2,000–4,180 tokens), set `export OPENDDE_KERNEL_MEMORY_MODE=low_memory` before launching. See [Context parallelism](CP_INFERENCE.md) for GPU-count selection.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| CUDA unavailable / driver missing | Ensure a CUDA 13-capable NVIDIA driver is installed and GPU access is enabled in containers. |
| `opendde: command not found` | Activate the virtual environment with `source .venv/bin/activate`. |
| Missing CCD/common data | Set `OPENDDE_ROOT_DIR` and run `scripts/prepare_data.py --root "$OPENDDE_ROOT_DIR"`. |
| Checkpoint shape mismatch | Use an OpenDDE v2 checkpoint rather than v1 weights. |
| Native CUDA library ABI mismatch | Run `opendde-kernel-doctor` and verify PyTorch 2.12 + CUDA 13.0, or run `opendde-kernel-build --inplace` for a custom PyTorch/CUDA build. |
| Out of memory (OOM) | Enable `OPENDDE_KERNEL_MEMORY_MODE=low_memory`, reduce `--sample`, or add more CP GPUs. |
