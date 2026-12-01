# Numerical validation

Numerical agreement with Torch is distinct from prediction quality against an
experimental structure. Small floating-point differences can be amplified by
recycles and diffusion. Report both intermediate and final-output comparisons
rather than inferring one from the other.

## Context-parallel observations

Protocol: H200, original MSA, 25 steps, 10 recycles, seeds 101 and 102, five samples
each. The shared-CP Torch reference uses the same group topology, rather than
replicating independent whole-model predictions on every GPU. Rank context,
RNG and generation order are checked before comparison.

![Trunk and coordinate discrepancy](assets/native-entry-numerics.svg)

| Case | s relative L2 | z relative L2 | Global RMSD over 10 predictions (A) |
| --- | ---: | ---: | ---: |
| CP1 N196 |0.525-0.540%|2.024-2.027%|0.008-0.017|
| CP2 N196 |0.495-0.505%|2.004-2.106%|0.033-0.086|
| CP2 N532 |0.535-0.548%|3.479-3.523%|0.137-1.349|
| CP3 N532 |0.535-0.548%|3.479-3.523%|0.219-1.556|
| CP2 N1094 |0.515-0.522%|2.300-2.315%|0.086-0.505|
| CP4 N1094 |0.515-0.520%|2.300-2.315%|0.081-0.507|
| CP8 |—|—|—|

Relative L2 is the norm of the full difference vector divided by the reference
norm, not the percentage error of every element. Coordinates use one global
all-atom fit; chains are not independently aligned. Samples are matched by
generation identity, not by their final ranking position. All individual
samples and ranking-score differences are available in the [records](performance/native-entry.json).

The tested default runs produced finite coordinates and scores. CP8 also
completed repeated-seed execution without a second-seed OOM, but has no paired
Torch discrepancy measurement here. These representative 25-step checks do not
establish bitwise identity or universal 200-step numerical behavior.

### Updated experimental capacity recipe

The repaired CP runtime completed an additional A800 CP8 N1094 same-card
Torch comparison: s relative L2 0.518-0.523%, z 2.297-2.306%, and global
RMSD 0.069-0.468 A across ten matched outputs. The largest capacity points
have finite-output checks, not equivalent large-input numerical certificates.
An N1834 expanded-assembly pressure case still has substantial trunk and
fixed-chain global-coordinate discrepancies despite a stable Torch repeat.
See the [full scope and remaining issue](LARGE_INPUT_INFERENCE.md#numerical-agreement)
and [per-seed observations](performance/cp-capacity.json). Neither this
pressure case nor the smaller representative checks are a universal verdict.

## Single-GPU dataset

Against the same Torch reference, the recorded H20 and H200 suites have lower
coordinate RMSD than BioIR in 220/300 and 246/300 generation pairs, respectively.
The median paired error ratios are 0.58 and 0.48. Each group contains 30 inputs,
two seeds and five samples, not 300 independent proteins. See the
[single-GPU protocol](PERFORMANCE.md#single-gpu-suite) and
[paired records](performance/error-vs-bioir.csv). No corresponding PRO5000
precision statistic is inferred from missing data.
