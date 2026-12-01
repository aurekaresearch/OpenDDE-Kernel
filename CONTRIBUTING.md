# Contributing

Thank you for contributing to OpenDDE-Kernel. Keep changes focused, preserve public tensor/dtype/layout contracts, and document device requirements or fallback behavior when adding kernels.

## Development setup

Create a Python 3.12–3.14 virtual environment at the repository root and run the CPU unit test suite:

```sh
python -m pip install -r requirements/test.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps -e .
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider tests/unit
```

OpenDDE integration tests run automatically when a compatible `opendde` package is installed in the same environment and are skipped otherwise.

## Kernel changes

Before submitting CUDA or Triton kernel changes, verify numerical accuracy and performance on target GPUs. Measure first-use compilation latency separately from resident latency, and report PyTorch allocated/reserved memory alongside NVML device memory when benchmarking.

Do not commit credentials, private datasets, or model weights.
