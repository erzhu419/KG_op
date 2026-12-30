# FIX_REQUIRED — 1 P0, 2 P1

**Audited HEAD:** `0e2a6ec0c38028fd857c273f32724c602191c7f0`

Hold qualifying cluster rehearsal and live acquisition until these findings are resolved.

## Remaining defects

### P0 — Undefined MSE denominators can produce a false S2-5 PASS

`study2/src/study2_is/scoring_v3.py:190–201,281–284`

The variance-based MSE reconstruction introduces floating-point residuals when the mathematical MSE is exactly zero.

I reproduced this with 80 zero-valued MC replays and a 20,000-row reference bank containing one loss of 120. Across 409 sampled bootstrap replicates, exact zero denominators became positive residuals of approximately `2.47e-32` and `9.18e-41`.

The safety gate returned **PASS**, with upper bounds `0.923826` and `1.000000`. This violates the undefined-denominator rule in `ArchiveSubspaceIS_R6_prebuild.md:169`.

### P1 — Finite reference-bank variance remains double-counted

`study2/src/study2_is/scoring_v3.py:181–201,244–278,407–408`

The revised bootstrap correctly preserves intact replays. However, between-task variation already contains reference-bank noise, which is resampled again under task multiplicities.

Independent experiments using 96 synthetic panels and 2,000 bootstrap replicates each produced:

| Estimand | Bootstrap / analytical variance |
|---|---:|
| S2-4 paired regret | **2.628×** |
| Performance MSE ratio | **2.553×** |

The original `[-1,+2]` fixture correctly fails, but the variance-validity requirement remains unresolved.

### P1 — Preparation failures discard completed calibration ledgers

`study2/scripts/run_study2_prospective.py:224–255,624–633,656–663`  
`study2/src/study2_is/domains.py:744–749,810–836`

An injected second-regime calibration failure discarded evidence of **2,176 completed first-regime policy evaluations**. The failure receipt lacked the failing regime, task ID and bisection point. This compromises single-shot incident custody.

## Verified fixes

| Original finding | Result |
|---|---|
| P0-01, P1-05 | PASS |
| P0-02 | Fixture passes, variance defect remains |
| P1-01 | Replay correction passes, finite-bank defect remains |
| P1-02, P1-03, P1-04 | PASS |
| P1-06, P1-07, P1-08 | PASS |
| P1-09 | Shard recovery passes, preparation defect remains |
| HPC threading, N-2 caching, replay sharding | PASS |

### Rehearsal calibration — seed `20309901`

| Regime | Event rate | Resolved winners |
|---|---:|---|
| 2A-Rare | 1.501465% | 1, 3 |
| 2A-Common | 25.000000% | 1, 2, 3 |
| 2B-Supply | 2.502441% | 2, 3 |

All three qualify honestly.

**Custody passed.** Protected source diff was 0 bytes. The MetaPrior tree matched exactly. All seven executable files and the manifest are tracked. Both historical digests and Study 2 provenance matched committed HEAD.

**Testing:** 42 tests passed directly and five filesystem-dependent tests passed with in-memory storage substitutes. One-shard and four-shard mini summaries were byte-identical. Uneven replay-block reconstruction also passed. Physical filesystem durability was inspected statically.

No files were modified, and no live assets were accessed.

**Final verdict: `FIX_REQUIRED`.**