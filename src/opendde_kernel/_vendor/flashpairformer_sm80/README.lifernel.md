# Vendored FlashPairformer SM80 forward

Source: `anthropics/uplifting-biomolecular-modeling`

Frozen commit: `f4f62fa6592ae4938d49b1757bea0cfeff9f468e`

License: Apache License 2.0 (see `licenses/LICENSE`)

Imported files are the public SM80 Triangle Attention forward implementation
and its Python loader. The seven files under `csrc/` are byte-identical to
the pinned upstream Git objects. The Python loader is modified for packaged
shared-object discovery and optional query-major output storage; it is not
described as unmodified. See `UPSTREAM_PROVENANCE.json` for raw hashes and
upstream source paths.

OpenDDE-Kernel separately implements its OpenDDE layout adapter, autograd
boundary, backward kernel, capability policy and multi-device execution.
The complete original root NOTICE and opt_core third-party notices are retained
under `licenses/` for provenance. They describe the wider upstream repository;
their inclusion does not mean this package incorporates all those models.
