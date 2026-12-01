# Dependency-integrated installation profiles

The package installs through OpenDDE's normal optional dependencies:
`opendde[gpu-cu12]` or `opendde[gpu]` (CUDA13). The `kernel-cu12` and
`kernel-cu13` aliases select the same profiles. No installation is performed
inside a model import or prediction callback. The channel is not published;
validation uses `--find-links` with a complete wheelhouse.
OpenDDE's `uv.toml` contains the empty public-channel `find-links` setting.
At release, a maintainer fills that single list with the public wheel index URL.

| Python | CUDA12 route | CUDA13 route |
| --- | --- | --- |
|3.12|Torch2.11.0+cu128; smoke passed|Torch2.12.0+cu130; smoke passed|
|3.13|Torch2.11.0+cu128; smoke passed|Torch2.12.0+cu130; smoke passed|
|3.14|Torch2.11.0+cu128; smoke passed|Torch2.12.0+cu130; smoke passed|

The machine-readable contract is `packaging/inference-six.json`. These are
versioned builds identified by `packaging/inference-six-artifacts.json`,
not the historical v0.4.1 wheels or a claim about every later source revision.
The separately tested Python3.14/Torch2.15/cu132 ready bundle remains intact;
its results do not qualify these six cells.

All six profiles passed fresh dependency installation, dependency checking,
native GPU LayerNorm forward/backward, and an original `opendde pred` smoke
on H200. The smoke uses N20, BF16, two diffusion steps, one recycle, seed101,
one sample, and no MSA/template/RNA-MSA. It checks basic execution, not model
quality: two diffusion steps do not produce a quality-qualified structure.
The observed custom SM90 attention path executed in every cell. These checks
do not establish numerical equivalence, full inference performance, CP
compatibility, or execution on other GPU architectures for these new builds.

The paired OpenDDE automatic installer was also exercised across all six
profiles: auto selection, isolated dependency installation/resume, dependency
checking and a real native CUDA forward all passed on H200. The final consumer
and Kernel wheel payloads match the model-smoke packages byte for byte for all
147 consumer Python files and218 non-metadata Kernel files; dependency contracts
are unchanged. Updated descriptions and packaging do not constitute a new
model-precision or performance measurement.

The Python package and CUDA-native companions have distinct package names.
Pip's Python/platform tags choose the correct native companion wheel; the
CUDA extra chooses the Torch ABI. The loader verifies the Python, Torch and
CUDA contract and refuses a mismatched library before execution.

The shared BioIR operators preserve upstream0.2.1 source/resources, with
CUDA-family-specific dependency metadata. They still require a CUDA13-capable
driver, even when Torch and the native core use CUDA12.8. This is not a claim
that the full profile works on a CUDA12-only driver stack. It is also not
an independently qualified all-device performance or numerical matrix.

These new native companions require Linux x86_64 and glibc >= 2.38
(for example Ubuntu 24.04). They are not manylinux_2_34 artifacts; do not
infer their operating-system compatibility from BioIR's separate wheel tag.
CUDA12 uses cuda-python12.9.4 to match Torch's cuda-bindings<13 contract;
the selected CuTe libraries still require the CUDA13-capable driver above.
The native companions contain SM80/SM90 cubins and compute80 PTX for
forward-compatible driver compilation. Other target GPUs remain unqualified
by these H200-only smoke results. Wheel checksums and build identities are
listed in `packaging/inference-six-artifacts.json`.

The profile checks cover dependency resolution, clean installation, native
loading, GPU operators and a bounded original-command model smoke per cell.
See the manifest for the exact artifact versions used by those checks.
