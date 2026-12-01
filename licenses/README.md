# Third-party provenance and licenses

OpenDDE-Kernel's original code is licensed under Apache-2.0. The full text is
in the root [LICENSE](../LICENSE), with attribution in [NOTICE](../NOTICE).
Third-party components retain their own licenses; this directory is not a
blanket relicensing of those components or of separately installed packages.

The compatibility arithmetic and operation ordering in
`src/opendde_kernel/reference/triangle_multiplication.py` derive from the
Apache-2.0 OpenDDE v1.1.1 source and retain file-level SPDX attribution.
Exact origins, revisions and use sites are recorded in the
[source manifest](../docs/SOURCE_MANIFEST.md).

The Fast Triangle Attention backward companion derives from FlashAttention
v2.7.4 under BSD-3-Clause. Its source license is retained at
`research/third_party/flash-attn-source-v1/LICENSE`; affected files and changes
are recorded in the source manifest. The companion is built separately so its
compiler flags do not silently change the Exact library.

Vendored native members also retain their own provenance, license and notice
files under `src/opendde_kernel/_vendor`. Record source URL, exact revision,
local use sites, modifications and license text whenever code is added.
Distinguish redistributed source from algorithm references and benchmarking
dependencies. cuEquivariance, BioIR, model weights and datasets are obtained
separately and remain governed by their respective terms.
