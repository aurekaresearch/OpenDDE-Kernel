# Automatic installation through OpenDDE

Use the paired OpenDDE source checkout. Its installer selects dependencies;
the original prediction command remains unchanged:

```sh
python3 scripts/install_inference.py
source .venv-kernel/bin/activate
opendde pred --help
```

The distribution channel is not published yet. For locally supplied wheels,
append `--wheelhouse /path/to/wheels` to the installer command. At release,
maintainers populate the single `find-links` list in OpenDDE's `uv.toml` with
the public index URL. No private Git credentials are used as a download path.

Selection preserves a supported launching Python3.12/3.13/3.14 and matches an
existing supported Torch build (2.11+cu128 or2.12+cu130). Otherwise it selects a
new private Python3.12 / default CUDA13 environment. It does not replace the
launching environment, system Python, CUDA Toolkit or driver. Optional explicit
overrides are documented in the consumer's `docs/kernel_installation.md`.

Prebuilt profiles require Linux x86_64, glibc>=2.38 and a CUDA13-capable driver,
including the CUDA12 Torch profile. The installer checks platform/driver
eligibility before installation and executes a real native CUDA operator after
installation. Unsupported hosts and failed checks are errors, not silent
accelerated-success reports. `--plan-only` performs no installation.

See the [six-profile matrix](DEPENDENCY_MATRIX.md) for qualification limits.
Automatic selection does not establish all-device performance or model quality.
It does not change inference precision, sampling defaults or arithmetic.

The bundled `scripts/setup_inference.py` installer uses the current Kernel
Python payload and paired OpenDDE consumer with a Python3.14/Torch2.15/cu132
profile. It is the ready-to-run option in this source distribution. Its
[standalone guide](QUICKSTART.md) describes that profile; measurements must
not be reassigned to the separate six-profile matrix.
