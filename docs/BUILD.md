# Source builds

Install a compatible licensed PyTorch distribution before building. Native
developer builds need NVCC, a compatible C++ compiler, Ninja, and CUTLASS
headers appropriate for the selected runtime. Python source installation
does not automatically provide all native libraries.

The AOT driver selects C++20 for PyTorch2.15 and newer, matching ATen's header
requirement; older supported PyTorch releases use C++17. This compiler-language
selection does not change the numerical policy or qualify a new architecture.

The public Python package is `opendde_kernel`; use `opendde-kernel-*` for
new support commands. Some binary filenames and registered PyTorch operators
still use `lifernel` (for example, `lifernel_cuda.so` and `torch.ops.lifernel`).
They are identifiers expected by existing loaders and wheels. Do not rename
them when packaging. Existing `LIFERNEL_*` configuration keys and the
`lifernel` import alias are retained for compatibility; a different prefix
does not automatically select the same setting.

The included AOT build driver is for the SM80 native family:

```sh
MAX_JOBS=2 python scripts/build_cuda_extension.py \
  --build-dir /tmp/opendde-native-build \
  --output src/opendde_kernel/lib/lifernel_cuda.so \
  --cutlass-include /path/to/cutlass/include \
  --cuda-arch 8.0 --projection-arch 8.0
python scripts/write_native_abi_manifest.py \
  --output src/opendde_kernel/native_abi.json --gpu-arch 8.0
python -m pip install 'setuptools>=77' wheel build
python -m build --wheel --no-isolation --outdir dist
```

Replace the header path with the actual installed header tree. Do not change
an architecture flag and assume that an architecture-specific implementation
has been ported. Other inference members use their capability-based build/load
paths, including Triton/Gluon compilation as applicable. Check the actually
selected and loaded member, not just the existence of a shared library.

Run these commands in a clean checkout on Linux, with the target Python and
PyTorch already installed. The distributable is the platform-tagged
`.whl` in `dist/`, not the intermediate `.so`. Inspect and install it
in a matching environment (run from the repository root):

```sh
python -m zipfile -l dist/opendde_kernel-*.whl
python -m pip install --no-deps dist/opendde_kernel-*.whl
python -c 'from importlib.metadata import version; print(version("opendde-kernel"))'
```

The native wheel should contain `opendde_kernel/lib/lifernel_cuda.so`
and `opendde_kernel/native_abi.json`. Run an inference smoke test before
distributing a newly compiled binary; an import alone does not exercise it.

**Using the prebuilt package.** Users of the matched inference profile do not
need NVCC or CUTLASS: run `python3 scripts/setup_inference.py` as described
in the [quick start](QUICKSTART.md). The installable Kernel wheel is already
in `runtime/`; its compatibility profile and SHA-256 are in
[`runtime/manifest.json`](../runtime/manifest.json).
For a Python-only release change, maintainers can instead build a pure wheel
from a clean source tree and run `scripts/assemble_standalone_wheel.py`
with that wheel, the qualified native wheel, and the destination wheel path.
This repackages the existing core; it does **not** compile a new CUDA binary.

The files under `research/third_party/flash-attn-source-v1` and
`research/native_bioir_backward` are required third-party/native build inputs,
not experiment outputs. They are retained so this source can be built and its
attribution obligations can be satisfied. No benchmark inputs or result data
are distributed there.

Newly built binaries have their own ABI and numerical verification needs and
do not inherit results from a different build or machine. Preserve all
applicable source and binary notices when distributing derivative binaries.
