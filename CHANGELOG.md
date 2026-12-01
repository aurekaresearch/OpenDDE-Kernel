# Changelog

## 1.0.0 — Introducing OpenDDE-Kernel

OpenDDE-Kernel brings accelerated single-GPU inference and multi-GPU
context parallelism to OpenDDE. Run a prediction with the familiar
`opendde pred` command, or distribute a longer input across GPUs when it
no longer fits comfortably on one device. Both use the same Python package;
you do not need a separate Kernel installation for each GPU count.

Start with the [installation and first inference guide](docs/QUICKSTART.md).
The [context-parallel guide](docs/CP_INFERENCE.md) shows how to launch a
multi-GPU prediction, and the [performance report](docs/PERFORMANCE.md)
explains what was measured, from first-result latency to resident inference.
The 1.0.0 prebuilt wheel targets Linux x86-64, CPython 3.14, and
PyTorch 2.15 with CUDA 13.2. See [compatibility](docs/COMPATIBILITY.md)
before choosing an installation profile.

Feedback is welcome. When [reporting an issue](https://github.com/aurekaresearch/OpenDDE-Kernel/issues),
please include your GPU model, Python and PyTorch versions, GPU count,
and the smallest command that reproduces the issue.

**Full changelog:** [commit history](https://github.com/aurekaresearch/OpenDDE-Kernel/commits/v1.0.0/).

OpenDDE-Kernel now checks the interfaces used by the native prediction
adapter instead of requiring an exact hash of the OpenDDE runner file.
Changes unrelated to those interfaces no longer disable acceleration.

### Upgrading

- Use the Kernel version declared by your OpenDDE release, or install the
  [standalone H200 bundle](docs/QUICKSTART.md). These are separate installation
  profiles. Dependency-index URLs must be configured before using the former.
- Prediction commands, weights, precision settings and CP group sizes are
  unchanged. No checkpoint migration is required.

### Changed

- The native adapter checks method signatures and the wrapped prediction
  policy hook. An incompatible interface falls back in automatic mode;
  explicitly requiring acceleration fails with a diagnostic instead.
- The standalone wheel contains updated Python integration code and the
  same qualified CUDA core. Historical performance figures remain attached
  to their original measured builds; this change introduces no speedup claim.

See [compatibility](docs/COMPATIBILITY.md#opendde-integration) and
[multi-GPU usage](docs/CP_INFERENCE.md) for configuration and scope.

## Unreleased

- Optional integration with the original OpenDDE prediction command.
- Single-group context parallelism, with representative CP1/2/3/4/8 checks.
- Device-capability dispatch with specialized and portable members.
- Standalone operator APIs, source-build support and dependency-lazy import.
- Public benchmark summaries for timing, memory and numerical agreement.
- Bounded normalization for strided CP rows and selected row-owned confidence
  attention, without changing single-GPU defaults.
- Installed CP2/4/8 capacity and same-input scaling records, with separate
  numerical limitations and reproducible vector figures.

See [compatibility](docs/COMPATIBILITY.md) for tested environments and
[benchmark methodology](docs/PERFORMANCE.md) for the scope of reported results.
