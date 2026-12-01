# Support

Before opening an issue, check [Installation & Compatibility](docs/INSTALLATION.md) and [Context parallelism](docs/CP_INFERENCE.md), and run:

```bash
opendde-kernel-doctor
```

When reporting a problem, please include:

- Output of `opendde-kernel-doctor` (Python, PyTorch, CUDA, GPU model, and installed packages)
- Command used, input shapes/dtypes, and CP group size
- Full error traceback and whether the issue happens on cold start or resident runs
- A minimal reproduction script if possible

Please omit credentials, licensed model weights, private datasets, and internal server paths.
