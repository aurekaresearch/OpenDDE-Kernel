# Third-party attribution

Original OpenDDE-Kernel code is licensed under Apache-2.0. Third-party sources
retain their own licenses. See [LICENSE](../LICENSE), [NOTICE](../NOTICE) and
the [source provenance inventory](SOURCE_MANIFEST.md).

- OpenDDE reference arithmetic and Fold-CP primitives retain Apache-2.0
  attribution and their recorded upstream identities.
- The vendored SM80 Triangle Attention member retains its Apache-2.0 license,
  upstream notices and per-file provenance beside its source.
- The FlashAttention v2.7.4 source subset retains its BSD-3-Clause license and
  AUTHORS file under `research/third_party/flash-attn-source-v1`.
- The layout-resident FPF TriMul member retains its own attribution, notices
  and license text under `src/opendde_kernel/_vendor/fpf_trimul`.
- Applicable PyTorch, CUTLASS and GNU toolchain license/copyright materials
  remain in `licenses/`. The included inference binaries are separately
  identified by `runtime/manifest.json`; their scope is not training-backward.

The isolated installer downloads the checksum-pinned
[BioIR 0.2.1 wheel](https://pypi.org/project/bionemo-ir/0.2.1/#files)
and prepares a local operator-only distribution named `0.2.1+opendde1`.
Its 702 source/resource files, compiled payloads, binary tags, upstream Apache
license and bundled third-party notices are preserved byte for byte. Only
dependency metadata and service entry points change. The packaging recipe
and embedded `OPENDDE_RUNTIME.json` document those changes. Upstream source:
[BioNeMo Inference Runtime](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime).
This is not the upstream BioIR model/service application.

cuEquivariance, BioIR, PyTorch and other runtime dependencies are installed
separately and remain subject to their own terms. Model weights and datasets
are not included. Binary redistribution requires review of the actual build,
linked libraries and applicable notices rather than just this source inventory.
