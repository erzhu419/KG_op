**102 tests passed in 20.84 seconds.** All four experiments completed on one CPU thread in **23.629010662 seconds**, below both runtime thresholds.

### Audit resolution

| Finding | Resolution |
|---|---|
| P0-1 | Added both ridge-0.5 signed controls, preserving legacy controls. |
| P0-2 | Added equal-range clipping, dual MSE reporting and FixedZeroBaseline. |
| P0-3 | Added exclusive shard ownership, unique atomic writes, SHA-256 fingerprints and strict validation. |
| P1-1 | Added `raw_oak_depnorm` using deployment variance 0.89102001285. |
| P1-2 | Added source-only MAD calibration, bounded pair residuals, recall and ranks. |
| P1-3 | Empty archive states now match TargetOnlyOAK exactly. |
| P1-4 | Corrected allocation labeling, expanded the grid and added supplemental information bounds. |
| P1-5 | Added full-dimensional ridge, known-support and oracle mean comparisons. |
| P1-6 | Added complete paired comparator reporting for both MSE panels and VaR regret. |
| P2 | Multi-start solver attained **2.201971897276** on the counterexample. |

### Block-0 timing

| Experiment | Rows | Seconds |
|---|---:|---:|
| Sign reversal | 24 | 7.771921024 |
| Partial transfer | 16 | 4.145894677 |
| Allocation | 85 | 5.811381708 |
| Spectral and contamination | 18 | 5.899813253 |
| **Total** | **143** | **23.629010662** |

### Partial-transfer screening recall

| Regime | Mains | Pairs |
|---|---:|---:|
| Main signed, pair flipped | 1/3 | 0/2 |
| Main flipped, pair signed | 1/3 | 2/2 |
| Random-sign pairs | 2/3 | **2/3** |
| Support shift | 1/3 | 0/3 |

Random-sign pair recall improved from **1/3 to 2/3**. Flipped-pair recall declined from 1/2 to 0/2.

**P1-4 mathematical limitation:** The original Theorem 1 bounds cannot both be strictly interior. They require mutually exclusive conditions on J. I preserved the theorem and added separately labeled affinity bounds. At B=128 and b=0.25, the weak optimum is 15.508, exact J peaks at r=8, and the supplemental interval at r=16 is `[1.493e-19, 0.80096]`.

[Verification receipt](tests/phase0_verification.txt) · [Updated README](README.md)

Both protected workflow files were left untouched. No dependencies were added. NFS collision behavior was tested through simulated overlapping publication locally.