# Benchmark records

Machine-readable benchmark datasets and plotting scripts:

- `normal.csv`: 270 single-GPU timing records (3 backends × 30 inputs per device).
- `error-vs-bioir.csv`: Paired PyTorch-reference numerical observations for the single-GPU suite.
- `native-entry.json`: 25-step CP timing, memory (allocated/reserved/NVML), and per-seed numerical comparisons.
- `cp-capacity.json`: CP2/4/8 large-input capacity and scaling records on A800 and H200.
- `h200-backends.json`: H200 paired OpenDDE-Kernel vs. BioIR timings, memory, and experimental-structure RMSD.
- `h200-cp25/`: Packaged CLI latency, memory, and GPU-selection sweep datasets (`results.csv`, `metrics.json`, `native-release.json`).
- `recompute.py` & `plot_*.py`: Scripts to verify summary statistics and regenerate SVG/PDF/PNG figures.

```bash
python docs/performance/recompute.py
# Requires NumPy and Matplotlib:
python docs/performance/plot_native_entry.py
python docs/performance/plot_cp_capacity.py
python docs/performance/plot_h200_backends.py
```

See [Benchmarks & Numerical Validation](../PERFORMANCE.md) for summaries and methodology.
