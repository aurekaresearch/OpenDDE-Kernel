# Third-party attribution & source provenance

Original OpenDDE-Kernel code is licensed under Apache-2.0. Vendored and third-party components retain their respective upstream licenses. See [LICENSE](../LICENSE) and [NOTICE](../NOTICE).

## Included third-party and derived source

| Component | Upstream identity | License & location |
| --- | --- | --- |
| OpenDDE reference operation order | v1.1.1 (`ddfa1df8aff1babf1fddac4247b7d2351bd0ce9f`) | Apache-2.0 · `src/opendde_kernel/reference/` |
| OpenDDE Fold-CP primitives | `0c009bb` | Apache-2.0 · `src/opendde_kernel/_vendor/opendde_foldcp/` (adapted imports & API) |
| Anthropic SM80 Triangle Attention forward | `f4f62fa6592ae4938d49b1757bea0cfeff9f468e` | Apache-2.0 · `src/opendde_kernel/_vendor/flashpairformer_sm80/` (modified loader) |
| FlashAttention backward subset | v2.7.4 | BSD-3-Clause · `research/third_party/flash-attn-source-v1/` (`LICENSE`, `AUTHORS`) & `research/native_bioir_backward/` |
| Layout-resident FPF TriMul | Protenix pair-stack arithmetic (no Protenix source included) | Apache-2.0 · `src/opendde_kernel/_vendor/fpf_trimul/` |
| Build toolchain notices | PyTorch, CUTLASS, GCC runtime | `licenses/` |

The `research/` paths are source build inputs for the optional training backward companion and are retained together with their `LICENSE` and `AUTHORS` files.

## External runtime dependencies

Standard PyPI installations of `opendde-kernel` on Linux `x86_64` install PyTorch, cuEquivariance, and the official upstream [BioIR 0.2.1 wheel](https://pypi.org/project/bionemo-ir/0.2.1/) ([NVIDIA-BioNeMo/BioNeMo-Inference-Runtime](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime)) directly from PyPI without repackaging or redistributing third-party binaries. Separately installed dependencies, model weights, and datasets remain governed by their own licenses.
