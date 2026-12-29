# Native inference with OpenDDE Kernel

Install the matching [Linux wheel from PyPI](../../../README.md#installation) and use `opendde-kernel --devices 0 -- pred`. Standard multi-chain protein inputs with two seeds run on the standalone C++/CUDA native worker; RNA, DNA, ligand, modified-residue, multi-job JSON, and arbitrary seed-count single-GPU inputs automatically route to the bundled Python-ABI-independent multimodal native hybrid extensions (`mm_small.so`, `mm_medium.so`, `mm_large.so`) inside an isolated single-GPU child process backed by OpenDDE 2.x featurization and postprocessing (`ODE_JOINT117=all5`, 15 output files per seed). Multimodal family bounds require `N > 4`, `N <= M <= min(2N, A)`, `1 <= C <= N`, `1 <= D <= 16384`, with `small` (`N <= 128`, `A <= 2048`), `medium` (`129 <= N <= 724`, `M <= 1448`, `A <= 23170`), and `large` (`N >= 725`, `A <= 23170`). Set `--root` after `pred` if relative MSA paths share a different parent directory. The public v2 checkpoint is `$OPENDDE_ROOT_DIR/checkpoint/opendde_v2.pt` with SHA256 `7befb64c6007abc3c76bad105e9bb9ab44130eab937e82b85d4f65d4662fe492`. Use `opendde pred` for templates, RNA MSA, distance/TFG constraints, or training.

## Worker selection

* Each Linux host wheel contains four separately linked worker sets. The command selects the visible CUDA ordinal and verifies the matching CPU and SM before launch. The host dependencies are PyTorch 2.12.1+cu130, OpenSSL 3 and a compatible CUDA driver. The x86-64 workers require glibc 2.34 and GLIBCXX 3.4.29 or newer. The aarch64 workers require glibc 2.38 and GLIBCXX 3.4.32 or newer.
* The native worker uses a compact implementation for up to 128 tokens. Larger inputs use INT8 for selected projections with BF16 and FP32 elsewhere. Capacity depends on the actual job, including MSA depth and structural expansion. Moving to a larger worker does not impose a fixed VRAM floor. A job that exceeds available memory can fail with CUDA OOM.
* For a single device the packaged launcher can select the stock-based Triton path before launch if native host or device requirements are unmet. Use `--portable` to request it. The native worker can decline unsupported inputs before inference. There is no retry after an execution failure. Inspect `run.json` or `portable.json` for the actual provider and effective schedule.
* Native indexing permits up to 2896 tokens, 4096 expanded positions and 23170 atoms. Each bound must hold independently. A job can exhaust memory below these limits, including on multiple GPUs. The token limit uses the padded pair stride. The atom limit includes the dense bond mask.
* On one GPU, attention head compression and early stopping are available for standard proteins and complexes containing RNA, DNA or ligands. Both options are off by default. Combining them uses global motion only. The worker preserves the MSA draw schedule. Both options can affect predictions and add overhead. Use the default full run for interface-sensitive work. See the scheduling rules below.
* `--plan` checks the input and lists installed targets offline. It does not execute CUDA. For a target machine, run `opendde-kernel-doctor` and check the [installed runtime](../../../docs/INSTALLATION.md) with one visible GPU. Finally run the actual model and check device selection, final structure quality, peak memory, cold and resident timings.

The native source builder is `src/runtime/portable/native/materialize.py`. Run it with `--bank src/runtime/portable/native/images --sm 90 --out /new/tree` for a target SM, then run the generated `build_runtime.py` on the intended CPU with a matching CUDA SDK. The four SMs have independent executable images. The standalone `src/runtime/portable/install.py --portable-only` developer installer only stages the Triton alternative.

On SM90 the three mixed-precision projection kernels use Hopper warpgroup MMA. The mixed worker keeps four shared-memory slots, prefetches two panels and drains outstanding work before the output stage. Compact inputs retain the BF16 worker. Installations use the bundled images. Developers regenerating the SM90 images with `rebuild.py` need CUDA 13 `nvcc` with the `sm_90a` target available on PATH or via `NVCC`. Rebuilding the host worker from the included images does not require regenerating them.

## Sequential jobs on one native GPU

Use `--series` to keep one verified weight bank for 1–64 jobs. Each JSON is still
one job. Pass inputs in order; repeated inputs and duplicate job names are safe.
Use a fresh output directory and immutable input and checkpoint files.

```bash
opendde-kernel --devices 0 --series -- pred -i a.json -i b.json -i a.json -o new-batch --seeds 101,102
```

Without `--seeds`, each job supplies its own pair or defaults to 101,102. Each
uses 10 cycles and 25 steps with five samples per seed. All jobs must pass native
admission in the same family (up to 128, 129–724, or 725+ tokens; length alone
does not establish eligibility). Different lengths within a family are allowed.
There is no CP, early stopping, compression, Python fallback or retry. To check
inputs without prediction on a compatible Linux installation, add `--target-sm 80`
before `--` (choose the installed target) and `--plan` after `pred`. This loads
the linked worker without launching GPU work. Use a different output directory.

See `series.json` for overall status and job order, `0/run.json`, `1/run.json`, …
for closed jobs and `0/predictions/`, … for predictions. Failure exits nonzero;
retain both worker logs and do not treat a partial directory as a completed batch.
Compare whole invocations through process exit, not per-job worker times versus
fresh-process times. The single-job command is unchanged.

## Local multi-GPU prediction

Use a comma-separated list of visible GPU ordinals on one host. All devices must have the same CUDA compute capability and an installed native worker. No external process launcher is needed. Context groups use the NCCL library shipped with the CUDA PyTorch installation.

```bash
opendde-kernel --devices 0,1 -- pred -i inputs/job.json -o out-pair --seeds 101,102
opendde-kernel --devices 0,1,2,3 -- pred -i inputs/job.json -o out-four --seeds 101,102
opendde-kernel --devices 0,1 --cp 2 -- pred -i inputs/job.json -o out-cp --seeds 101,102
```

All selected devices form one context-parallel group. The group processes both seeds sequentially. The optional `--cp` value must match the device count (1, 2, 4 or 8). The trunk partitions attention rows, triangle multiplication channels and transition rows. The compact worker partitions attention rows only.

Run with `--plan` to inspect the group size without a GPU. Each rank must finish both seeds and match all prediction files before the launcher publishes five ranked predictions per seed. Check `run.json` and the rank logs for coverage. Each device needs space for model weights and some full intermediate tensors. Communication can offset the benefit of additional GPUs, especially over PCIe.

For SM120 context groups the launcher permits NCCL peer access up to a host bridge (`NCCL_P2P_LEVEL=PHB`) when no explicit P2P policy is set. NCCL still checks whether the actual devices support that path. Existing `NCCL_P2P_LEVEL` or `NCCL_P2P_DISABLE` settings take precedence. `run.json` records the requested communication policy; use NCCL diagnostic logs to confirm the transport actually selected. This policy does not split seeds or change model arithmetic.

### Experimental low-memory context parallelism (separate component)

The regular multi-GPU workers do not retry a failed prediction. To choose the independent row-owned BF16/FP32 backend **before** inference, supply the original, unmodified x86-64 worker archive as a local file. It is **not** included in the new wheels; do not install it over them. Without this archive use the standard command instead. This optional route uses its own model integration, not the native INT8 C++ workers. It makes no claim to match their speed, capacity or predictions.

Required archive: `opendde_kernel-1.1.0rc2-1sba1b9f28f6-py3-none-manylinux_2_34_x86_64.whl`, SHA256 `e8766929a1874d46160d5e92812d55fad4e48557973862a6e4848e669a31c4ac`. Retain its LICENSE, NOTICE and third-party notices. It is checked and extracted into a private temporary directory on each call. No downloads or in-place install.

```bash
opendde-kernel --devices 0,1,2,3 --cp 4 --cp-low-memory "$ROW_ARCHIVE" -- pred \
    -i inputs/job.json -o new-directory --seeds 101,102
```

Linux x86-64 CPython 3.13 only, a compatible OpenDDE 2.x release, PyTorch 2.12.1+cu130, Triton 3.7.1 and two or four local 80 GB SM80 devices matching the A800 profile. Standard proteins and paired/unpaired query-first MSA, no templates. No external distributed launcher, no seed splitting, no sample splitting. As with regular CP, do not combine with --portable, --attn-compression or --early-stop. The --plan option checks inputs and archive identity only; it does not allocate memory or guarantee that a job fits. Use a writable TMPDIR that permits native library loading. Preserve run.json and each rank log for debugging.

## Single-device options

- Both switches default to off. The default schedule requests ten cycles, 25 diffusion steps and five samples per seed.
- `--attn-compression` selects 8, 12 or 16 active heads per layer and direction using the original checkpoint table. Input and output projection widths stay unchanged. Compression can apply only in cycles 3 through 7. The first two cycles and the final cycle always use every head.
- On multi-chain inputs the native worker can defer compression for an individual cycle. It uses the change in a normalized sample of the pair representation, the fraction of MSA rows drawn and the number of chain pairs. Large changes can keep all heads active. This heuristic can change predictions, ranking and runtime. It does not use the target structure.
- With only `--early-stop` enabled, native workers look for two stable observations (≤0.02) and check the final full-width pass (≤0.015). The test includes motion within each chain and between ordered chain pairs. If that check fails the worker continues for up to ten cycles.
- With both options, two consecutive stable global observations from cycle three onward schedule a full-width check. Each observation and the check must have single and pair drift ≤0.02, or single drift ≤0.001 and pair drift ≤0.04. At least one of these three observations must also meet the 0.02 limit for both values. A failed check clears the streak and restores the ten-cycle limit. The worker can stop again after a new stable streak. This mode can miss changes at small interfaces because it uses global averages.
- The stock-based portable path uses global observations without native chain checks.
- On a complex, inspect interface confidence as well as per-chain confidence. A stable cycle or a well-folded chain does not establish that the chains are positioned correctly. Check the actual provider and cycle counts when comparing runs.
- `--target-sm 100` is available only with `--plan`. Real execution queries the selected visible GPU. A plan validates the input files and options. It does not load a model or measure memory.

```bash
opendde-kernel --devices 0 --attn-compression --early-stop -- pred \
  -i inputs/job.json -o out/combined --seeds 101,102
```

## Execution and evidence

The portable path computes rowwise W8A8 for the input projection groups of the two triangle multiplications, two triangle attention modules and pair transition in each main-stack block. It accumulates in INT32 and rescales to BF16. Triangle attention uses BF16 operands, FP32 online normalization and a fused gate. Other stages retain stock operations. The accelerated path depends on this model's layout and uses a pinned stock recycle loop. The numerical operations and order may differ from the A800 package. Assess the final predictions against targets on the intended hardware.

On SM80, the medium and large single-GPU routes use the original output projections and attention core for the first two cycles of each seed. Starting at cycle three, the default route also quantizes the triangle multiplication output and gate projections. Full-width attention uses a mixed-precision core with a range check and a stable retry from the original BF16 bias. Rounding can still affect predictions and ranking.

Both compression modes keep heads in their original tensor positions and write zeros for inactive heads. On SM80, enabling early stopping preserves the projection and full-width attention precision schedule. The compact route and context parallelism retain their own schedules. On SM80, `MIXED_FULL` records execution counts and `MIXED_HASHES` identifies the mixed images when loaded.

Offline compilation covers SM80, SM90, SM100 and SM120. The build matrix checks executable code generation. GPU execution, full-model accuracy, capacity and performance need separate measurements for each host and GPU combination. The operator smoke test below requires one visible GPU. It checks the installed kernel source against its inventory. Set the expected SM to match that device.

```bash
python -B src/runtime/portable/install.py --portable-only --dest ./portable-run
python -B src/runtime/portable/check_device.py --installed ./portable-run --expect-sm 100
```

To repeat the offline checks with no devices, use the same environment plus pytest. The stock-loop tests use synthetic parameters and CPU math. The interpreter exercises INT8 projection arithmetic and FP32 triangle tile indexing. Its BF16 store may truncate where CUDA uses round-to-nearest. The checks report both differences. No GPU comparison or performance result follows from these checks.

```bash
python -B src/runtime/portable/check_compile.py --emit ./offline-images
TRITON_INTERPRET=1 python -B src/runtime/portable/check_interpreter.py
(cd src/runtime && PYTHONPATH="$PWD:$PWD/portable" python -B -m pytest -q portable/tests)
```
