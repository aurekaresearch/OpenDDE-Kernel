# Compatibility

## Environment matrix

The dependency-integrated six-cell rebuild is tracked separately in
[dependency matrix](DEPENDENCY_MATRIX.md). Pending cells are not qualified by
the existing ready bundle below.

| Component | Supported or measured scope |
| --- | --- |
| Python source | Python 3.12-3.14; dependency-free package import |
| CPU reference | Compatible PyTorch; model-free API and packaging tests |
| Verified inference binary | Linux x86_64, glibc >= 2.34, H200, Python 3.14, Torch 2.15.0+cu132, Triton 3.9 |
| Comparison dependencies | cuEquivariance 0.13.0 and BioIR 0.2.1 |
| Single-GPU benchmark records | RTX PRO 5000, H20, H200; environments and revisions recorded per dataset |
| CP entry | One group with CP equal to world size; sizes 1, 2, 3, 4, 8 exercised on H200 |
| Experimental row-owned CP checks | A800 (SM80, Torch 2.12/CUDA 13.2) and H200 (SM90, Torch 2.15/CUDA 13.2); see the separately identified [large-input guide](LARGE_INPUT_INFERENCE.md) |
| Mixed DP x CP | Not supported by the automatic entry |
| Other GPU/runtime combinations | — |

The [isolated installer](QUICKSTART.md) provides the matched own-path runtime,
cuEq and BioIR compatibility operators. Its core and Kernel Python inference
code are the same as the tested runtime. BioIR's full model/service metadata
conflicts with the tested Torch/Triton environment, so the installer obtains
the pinned upstream 0.2.1 wheel and creates the explicitly named
`0.2.1+opendde1` operator distribution. All 702 upstream source/resource files,
binary ABI tags and license files are preserved; dependency metadata and
service entry points change. This is not an upstream BioIR release, and
does not offer BioIR's model/service CLI. The reproducible packaging script
is `scripts/package_bioir_operators.py`; its wheel contains the payload-hash
receipt `OPENDDE_RUNTIME.json`. Historical benchmarks keep their original
dependencies and are not relabeled as measurements of this installer.

“—” means not independently verified here. Dispatch uses compute capability,
resource limits, supported geometry and backend availability, not GPU model
names. The source includes specialized CUDA/Gluon and portable Triton members;
fallback availability is not a guarantee of identical performance. Inspect the
selected family with `python -m opendde_kernel.arch --json`.

## OpenDDE integration

When installing through OpenDDE, use the Kernel dependency declared by your
OpenDDE release. You do not need to check out a benchmark commit to use the
standalone PyTorch operators. The bundled inference profile is a separately
tested combination; its exact versions are recorded in the
[runtime manifest](../runtime/manifest.json).

Dependency selection and runtime compatibility are separate. The CLI adapter
checks the runner's construction, prediction and checkpoint interfaces and
the wrapped prediction method's precision-policy hook. Editing an unrelated
part of the runner file does not disable acceleration. An OpenDDE runner may
declare `OPENDDE_KERNEL_RUNNER_API = 1`; an unknown API level is rejected.
Passing the interface check alone does not certify model accuracy or GPU ABI.

For consumers incorporating the hook:

- Package absent: retain original behavior.
- Package installed: configure the integration before scheduling/model creation.
- `OPENDDE_KERNEL=0`: disable integration.
- `OPENDDE_KERNEL=1`: require the supported consumer contract.
- Automatic mode: warn and retain original behavior for unsupported consumer
  source. Missing installed dependencies and inference failures propagate.

Other revisions require compatibility verification; package version alone is
not sufficient. Standalone operator APIs do not require OpenDDE.

The [public OpenDDE documentation](https://github.com/aurekaresearch/OpenDDE/blob/main/README.md)
describes a separate release and its own defaults, model names and Fold-CP
flags. Those instructions are not interchangeable with the paired integration
above. In particular, the paired consumer defaults to 200 diffusion steps,
10 recycles, five samples per seed and FP32 inference; examples explicitly
select BF16. Kernel does not override these user-facing settings. The 25-step
CP measurements are an explicitly selected test protocol, not a new CLI default.

## Precision and inference scope

BF16 benchmark labels refer to the model's activation/autocast policy, not
replacement of every parameter, reduction and sensitive operation with BF16.
The paired consumer also retains stage-specific AMP exclusions for diffusion
and confidence, selected by input size; `--dtype bf16` does not remove them.
Do not call `model.bfloat16()` or remove FP32 accumulation merely to reproduce
these benchmarks: that changes the numerical policy and requires new validation.
Single-card defaults preserve the existing inference settings. FP8 and
fixture-specific experimental profiles are not enabled by default.

The bounded CP checks use 25 steps, 10 recycles and two seeds. They do not
qualify all lengths, arbitrary model changes, training convergence or maximum
capacity. See [numerical results](NUMERICS.md).
