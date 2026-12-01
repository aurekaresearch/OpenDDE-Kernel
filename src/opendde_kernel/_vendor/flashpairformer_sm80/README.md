# Vendored FlashPairformer SM80 forward

- **Upstream**: `anthropics/uplifting-biomolecular-modeling`
- **Pinned commit**: `f4f62fa6592ae4938d49b1757bea0cfeff9f468e`
- **License**: Apache License 2.0 (see `licenses/LICENSE`)

This directory contains the SM80 Triangle Attention forward CUDA sources (`csrc/`, preserved verbatim from the pinned commit) and an adapted Python loader (`triattn_sm80.py`) modified for packaged shared-object discovery, toolchain resolution, and optional query-major output storage. Exact file hashes and upstream paths are recorded in `UPSTREAM_PROVENANCE.json`.

OpenDDE-Kernel implements its OpenDDE layout adapter, autograd boundary, backward kernel, architecture dispatch, and multi-GPU execution separately. Original upstream notices are preserved under `licenses/`.
