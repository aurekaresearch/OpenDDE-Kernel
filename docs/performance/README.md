# Benchmark records

- `normal.csv`: 270 single-GPU timing records, three backends and 30 inputs per
  device. Input sizes, MSA/atom counts, revision and checkpoint fingerprints
  are retained; physical-card identifiers are pseudonymous.
- `error-vs-bioir.csv`: paired Torch-reference numerical observations used by
  the single-GPU summary.
- `native-entry.json`: 25-step CP suite, including timings, all three memory
  definitions and per-seed s/z, coordinate and ranking differences.
- `recompute.py`: standard-library recomputation and matched-pair metadata checks
  for the single-GPU data.
- `plot_native_entry.py`: reproduce CP SVG, vector PDF and PNG figures from JSON.
- `cp-capacity.json`: repaired-runtime experimental CP2/4/8 capacity and
  same-input scaling, plus explicitly scoped numerical observations. Full
  protocol, source/consumer commits and audit-content fingerprints are retained;
  host addresses, credentials and private filesystem paths are not distributed.
- `plot_cp_capacity.py`: reproduce its capacity/scaling/memory SVG, PDF and PNG.
- `h200-backends.json`: additional runtime-543c383 H200 default-path paired
  timings/memory, experimental-structure quality and source-option numerical
  checks. Cold measurements are descriptive, with cache parity unproven.
- `plot_h200_backends.py`: reproduce its N1094 latency and memory figure.

```bash
python docs/performance/recompute.py
# Requires NumPy and Matplotlib (figures rendered with Matplotlib 3.9.4):
python docs/performance/plot_native_entry.py
python docs/performance/plot_cp_capacity.py
python docs/performance/plot_h200_backends.py
```

Missing results are represented as missing, not zero, estimated samples or
interpolated measurements. Records permit calculation checks; rerunning the
full model additionally requires the identified consumer, checkpoint and
input/MSA assets, which are not distributed. See [methodology](../PERFORMANCE.md)
and [numerical definitions](../NUMERICS.md).
