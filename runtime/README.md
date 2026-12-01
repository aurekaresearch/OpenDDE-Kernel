# Matched inference binaries

These two wheels are distributed with the source ZIP so the installation does
not depend on an unpublished release URL or on a maintainer's machine.
`manifest.json` identifies their checksums, runtime profile and qualification.
Use `python3 scripts/setup_inference.py` from the repository root.

For package-index distribution, serve `simple/` and the matching Kernel
wheel under the same HTTPS parent directory, preserving their relative paths.
The project index links to the wheel with its SHA-256. Point pip at the
hosted index to install `opendde-kernel==1.0.0` by name in the supported
environment. This index hosts the Kernel only, not PyTorch or its dependencies.

The Kernel Python payload matches the current source tree. The native core
retains the qualified ABI, and the paired consumer preserves the tested
inference contract. Exact source revisions and binary hashes are recorded in
the manifest.

The installer separately downloads the checksum-pinned BioIR 0.2.1 wheel from
PyPI. It preserves its 702 source/resource files and all upstream notices,
and creates `0.2.1+opendde1` with the tested operator-only dependency metadata.
Only metadata and service entry points change; see scripts/package_bioir_operators.py
and docs/COMPATIBILITY.md. The resulting dependency profile is for OpenDDE
operators, not BioIR's model-serving application.

Original project code is Apache-2.0. The Kernel wheel contains the applicable
native/third-party license files; see the repository's LICENSE, NOTICE and
docs/THIRD_PARTY.md. Model weights, CCD assets and search databases are not
bundled and remain under their own terms. This binary set is an inference
profile, not a training-backward binary distribution or a universal CUDA wheel.
