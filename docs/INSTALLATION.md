# Installation

## Matched inference bundle

Use the complete repository ZIP or checkout, which includes the matched wheels
under `runtime/`. From its root, run:

```bash
python3 scripts/setup_inference.py
source .venv/bin/activate
```

The installer obtains Python 3.14 automatically, installs Torch 2.15.0+cu132
from the official CUDA wheel index, installs the default own/cuEq runtime,
then verifies dependency consistency, the current consumer contract and native CUDA
execution. It never installs into the system Python. BioIR operator calls are
provided by the unchanged 0.2.1 payload with the explicitly documented
`0.2.1+opendde1` dependency profile, not its full model/service application.

See [First inference](QUICKSTART.md) for prerequisites, common data, compatible
v2 weights and the original OpenDDE command. For CPU-only installation testing,
`--skip-gpu-check` explicitly records GPU readiness as untested.

## Additional Python/CUDA profiles

The paired OpenDDE checkout also provides a dependency-integrated installer;
see [automatic installation](AUTOMATIC_INSTALLATION.md). Its artifact index must
be configured by the distributor, or supplied through a local wheelhouse.
These profiles are distinct from the bundled Python3.14/Torch2.15 runtime.

## Source

Use Linux x86_64 and Python 3.12-3.14 for GPU execution. Install a compatible
PyTorch/CUDA environment, then:

```bash
python -m pip install .
python -m opendde_kernel.demo
```

The demo runs a model-free Torch reference check. A successful source install
does not provide the native CUDA core automatically. See [source builds](BUILD.md)
and the [environment matrix](COMPATIBILITY.md) before GPU use.

Optional **comparison** backend requirements are listed separately:

```bash
python -m pip install -r requirements/inference.txt
```

This file is not a complete Torch/CUDA/compiler environment lock. It does not
install model weights, CCD data, MSAs or an OpenDDE checkout.
This is not the recommended setup command: BioIR's declared Triton and
application constraints differ from the own-path runtime. Do not merge these
profiles into the isolated inference environment without separate validation.

## Existing prepared environments (advanced)

Binary wheels must match Python, PyTorch and CUDA ABI. The verified H200
combination uses Python 3.14, Torch 2.15.0+cu132, cuEq 0.13.0 and BioIR 0.2.1.
Given paired consumer/kernel wheels for that environment:

```bash
python scripts/install_wheels.py /path/to/wheels --check-only
python scripts/install_wheels.py /path/to/wheels
opendde pred --help
```

The installer preserves the prepared environment with `--no-deps`. This is
important because the compatible consumer's dependency metadata predates the
tested Torch runtime. It rejects mismatched environments rather than silently
changing dependencies. This helper is not a CUDA or model-data installer.

The native core is loaded from the installed wheel; no user-specific library
path is required. Other Python/Torch/CUDA combinations need compatible builds
and independent verification.

## OpenDDE

The optional integration is entered before job scheduling and model creation.
Install the compatible OpenDDE consumer and Kernel in the same environment,
then retain the original prediction command. See [compatibility](COMPATIBILITY.md#opendde-integration)
and [CP execution](CP_INFERENCE.md).
