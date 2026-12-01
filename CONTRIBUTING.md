# Contributing

Keep changes focused and preserve public tensor, dtype, layout and numerical
contracts. Document device requirements and fallback behavior. Include
reproducible correctness and performance observations for accelerated paths.

To reproduce the Linux CPU CI environment, start in a clean Python 3.12
virtual environment at the repository root. The test suite requires PyTorch;
the base package import does not.

```sh
python -m pip install -r requirements/test.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider tests/unit
```

These CPU contracts do not qualify GPU execution or model accuracy. Before
running consumer-dependent CP integration tests, also install the exact
OpenDDE consumer identified in the CP guide and make it importable. When
that optional consumer is absent, those integration tests are explicitly
skipped; standalone operator and packaging tests still run. A present but
broken consumer installation is not treated as an absent optional dependency.
Report the test environment and skipped count, rather than interpreting a
standalone-only run as full integration coverage. Before
submitting native changes, test the actual compiled member and model workload
on a device allocated for the task. Keep first-use compilation separate from
resident timing, and distinguish allocated, reserved and whole-device memory.
Do not publish credentials, private data or model weights.
