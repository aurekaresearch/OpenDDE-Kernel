# First inference

This guide describes the separate Python3.14/Torch2.15/cu132 standalone bundle.
For automatic selection among the six dependency-integrated profiles, use
[automatic installation through OpenDDE](AUTOMATIC_INSTALLATION.md) instead.

## 1. Download and install

Download the complete repository ZIP using **Code > Download ZIP**, extract it,
and open a terminal in the extracted directory. Alternatively, clone this
branch. Do not download an older GitHub Release as a substitute for this bundle.

Requirements: Linux x86_64 with glibc >= 2.34 (for example Ubuntu 22.04+),
a working NVIDIA driver, an NVIDIA GPU, internet
access for Python/dependency downloads, and approximately 15 GiB free disk
space. The installer does not change your driver or system Python. Model
weights and common data require additional space. H200 is the verified binary
environment; other GPUs must pass the execution check and do not inherit its
full-model performance or numerical qualification.

```bash
python3 scripts/setup_inference.py
source .venv/bin/activate
```

This creates a private Python 3.14 environment, installs the matched Torch,
cuEquivariance, consumer and native Kernel wheels, and executes a real CUDA
operator. Python 3.14 does not need to be installed on the host. Your system
Python is not modified. Downloads can take several minutes. If a network
download fails, rerun the same command to resume installation.

An existing unrelated `.venv` is never overwritten. Choose another directory
with `--prefix /path/to/new/environment` and activate its `bin/activate`.

Some compatibility branches use BioIR operators. The installer downloads
BioIR 0.2.1 from PyPI, verifies the pinned checksum and retains every upstream
source/resource byte and license. It applies the tested OpenDDE dependency
profile as the visibly named `0.2.1+opendde1` distribution; this is not the
upstream model/service application. No manual dependency overrides are needed.
See [compatibility](COMPATIBILITY.md).

## 2. Prepare data and weights

If you already have OpenDDE runtime data, set `OPENDDE_ROOT_DIR` to that root.
In a container, make sure the files under `common/` **and the targets of
any symbolic links** are readable inside the container. A read-only data
mount works when the required files are already present.
Otherwise download the common assets (not the large search databases):

```bash
export OPENDDE_ROOT_DIR="$HOME/.cache/opendde"
python scripts/prepare_data.py --root "$OPENDDE_ROOT_DIR"
```

You also need an authorized **OpenDDE v2** checkpoint matching this consumer.
The public v1 checkpoint is not a v2 substitute. Checkpoints are not included
and are not silently downloaded or replaced. Obtain one from your model
provider and substitute its path below. To request compatible v2 weights,
contact the [OpenDDE maintainers](mailto:ai@aureka.com) and specify model
`opendde_v2` and consumer revision `65b0ac5`. Access is subject to the model
provider's terms. For raw versus EMA loading, consult the paired OpenDDE
checkpoint documentation. Record the supplied file's SHA256 with your results.

The common-data downloader verifies fixed SHA256 values before accepting
existing or downloaded files. If an existing data root contains a different
CCD version, use a new `--root`; the downloader will not overwrite it.

## 3. Run the original command

```bash
opendde pred \
  -i examples/tiny.json \
  -o ./outputs \
  --model_name opendde_v2 \
  --load_checkpoint_path /path/to/compatible-v2-checkpoint.pt \
  --use_msa false \
  --use_template false \
  --use_rna_msa false \
  --dtype bf16 \
  --step 25 \
  --cycle 10 \
  --sample 5 \
  --seeds 101,102
```

The tiny input disables feature searches so no local MSA/search database is
needed. It is an installation example, not the original-MSA benchmark.
Each seed produces five samples, ten in total. Inspect the reported output
directory under `outputs/tiny/seed_<seed>/predictions/`.

The log must show `OPENDDE_KERNEL_INTEGRATION` with status `selected`, followed
by `OpenDDE-Kernel native preflight passed`. `consumer_mismatch`,
`original_cpu`, `disabled` or a Torch-only plan is **not** evidence that the
accelerated path ran. To reject a mismatched consumer rather than warn, set
`OPENDDE_KERNEL=1` before launching.

For a first short compatibility check you may explicitly use `--step 2
--cycle 1 --sample 1 --seeds 101`. That short check does not establish the
25-step or 200-step numerical behavior. For a normal 200-step prediction,
change `--step 25` to `--step 200`; no other code adaptation is needed.

## Multiple GPUs

Keep the same arguments and replace `opendde pred` with:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --standalone --nproc-per-node=4 -m runner.batch_inference pred \
  -i examples/tiny.json -o ./outputs-cp4 \
  --model_name opendde_v2 \
  --load_checkpoint_path /path/to/compatible-v2-checkpoint.pt \
  --use_msa false --use_template false --use_rna_msa false \
  --dtype bf16 --step 25 --cycle 10 --sample 5 --seeds 101,102
```

Change both the visible-device list and process count for another CP size.
Only one CP group is supported; do not add public OpenDDE's unrelated native
Fold-CP flags. See [CP scope and results](CP_INFERENCE.md).

## Troubleshooting

| Message or symptom | Action |
| --- | --- |
| Driver missing / CUDA unavailable | Install a compatible NVIDIA driver; for containers, enable GPU access. The installer never changes the driver. |
| Download failed | Check internet/proxy access and rerun the installer. Do not change pinned versions to bypass the error. |
| Existing environment refused | Use `--prefix` with a new directory. |
| `opendde: command not found` | Run `source .venv/bin/activate` in this terminal. |
| Missing CCD/common file | Set `OPENDDE_ROOT_DIR` and run `scripts/prepare_data.py`. |
| Checkpoint shape mismatch | Use the matching v2 checkpoint, not the released v1 weights. |
| Consumer mismatch | Re-run the bundle installer; do not replace its paired OpenDDE with an arbitrary package version. |
| OOM | Use fewer simultaneous samples or more CP ranks; this changes the workload and does not inherit another setting's capacity result. |

Run `python scripts/check_installation.py` again after changing the runtime.
