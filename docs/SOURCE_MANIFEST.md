# Source provenance

| Included source | Upstream identity | License / location |
|---|---|---|
| OpenDDE reference operation order | v1.1.1, `ddfa1df8aff1babf1fddac4247b7d2351bd0ce9f` | Apache-2.0; `src/opendde_kernel/reference/` |
| OpenDDE Fold-CP primitives | Stage3 `0c009bb` | Apache-2.0; `src/opendde_kernel/_vendor/opendde_foldcp/`; imports and Stage2 API adapted |
| Anthropic SM80 forward | `f4f62fa6592ae4938d49b1757bea0cfeff9f468e` | Apache-2.0; `src/opendde_kernel/_vendor/flashpairformer_sm80/`; loader modified |
| FlashAttention backward subset | v2.7.4 | BSD-3-Clause; `research/third_party/flash-attn-source-v1/`; pair-bias glue in `research/native_bioir_backward/` |

The `research/` paths above are required build inputs, not private experimental results. Do not remove them from a source distribution. Original LICENSE, AUTHORS and vendor notices accompany these inputs. Per-file upstream provenance is retained beside vendored implementations.

Integration, routing, layout conversion and backward contributions are distinguished from upstream forward code in [NOTICE](../NOTICE). See [third-party inventory](THIRD_PARTY.md) for retained attribution and compiler/header materials. The source bundle includes the paired OpenDDE and OpenDDE-Kernel wheels listed in the [runtime manifest](../runtime/manifest.json). Third-party Python dependencies are installed separately. Model weights and evaluation datasets are not included.
