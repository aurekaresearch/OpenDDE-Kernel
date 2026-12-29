# Linux ARM64 installation for OpenDDE-Kernel 1.1.1

## Install from PyPI

Use 64-bit Linux on aarch64 with glibc 2.38 or newer, GLIBCXX 3.4.32 or newer, OpenSSL 3 and a CUDA 13 compatible driver. Use a fresh Python 3.12–3.14 environment. Inference also requires the OpenDDE data and checkpoint.

```bash
python -m pip install --only-binary=opendde-kernel "opendde-kernel==1.1.1" "opendde>=2.0.0,<3"
python -m pip check
opendde-kernel-doctor
opendde-kernel --help
```

pip selects the `py3-none-manylinux_2_38_aarch64` wheel. It includes the ARM64 host adapter and native workers for SM80, SM90, SM100 and SM120. See the [native prediction guide](../src/runtime/portable/README.md) for worker selection. GPU execution on physical ARM64 hosts still needs validation.

### If pip reports an unsupported cuSPARSELt platform

Some Linux ARM64 installations report `nvidia-cusparselt-cu13 0.8.1 is not supported on this platform` during `pip check`. The upstream wheel can carry an SBSA tag inside an aarch64 archive. If this is the only error, use the optional helper from the PyPI source distribution with Python 3.13.

```bash
python3.13 -m pip download --no-deps --no-binary=:all: opendde-kernel==1.1.1
tar -xzf opendde_kernel-1.1.1.tar.gz
python3.13 opendde_kernel-1.1.1/scripts/install_arm.py --from-pypi .venv-arm
source .venv-arm/bin/activate
```

The helper creates a fresh environment, installs OpenDDE-Kernel from PyPI, and checks the exact NVIDIA archive and installed payload hashes before correcting that tag locally. It leaves the original environment untouched. Other errors stop the installation.

## Automatic memory protection for the existing OpenDDE integration

The ARM build checks for single-device OpenDDE v2 BF16 inference with the OpenDDE-Kernel backend and structural expansion. For eligible inputs it estimates workspace demand using the expanded pair shape and available memory. Under pressure it tiles the structural refinement operations. It also bounds large diffusion temporaries and releases unused buffers when the reviewed model and cache conditions hold. Smaller inputs can keep the original computation. The option does not change recycle count, sampling or model width.

The message `OPENDDE_KERNEL_P1_REFINER_TILES=True` confirms setup. A separate `OPENDDE_REFINER_TILES=` line reports actual tile selection. Set `OPENDDE_KERNEL_P1_REFINER_TILES=0` before launching to disable the extra ARM protection. It cannot guarantee that every sample fits. The single-device route does not extend to context parallelism. ARM CPU tests can check the loader, CUDA registrations and reference arithmetic. They cannot demonstrate GPU execution or measure peak GPU memory.

The release process applies the ARM memory guards from `packaging/arm64` when assembling the aarch64 wheel. Ordinary source installs do not apply that overlay.
