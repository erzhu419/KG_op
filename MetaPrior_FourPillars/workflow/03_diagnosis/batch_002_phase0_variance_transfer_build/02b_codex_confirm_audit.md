# Independent Confirmation Audit

**Verdict: `FAIL_FIX_REQUIRED`**

| Audit detail | Result |
|---|---|
| Commit range | `8e3c3323..ae9c39ea` |
| Findings resolved | 9/10 |
| Remaining P0 | **1 — P0-2** |
| Pytest | 102 passed, with read-only simulation for filesystem tests |
| Cluster launch | **Hold pending correction** |

## Remaining P0-2 — Unequal clipping in Exp 0.3

The current requirement specifies **every comparator**. The allocation experiment still violates this requirement across all 85 cells.

| Exact location | Evidence |
|---|---|
| `benchmarks.py:294–303` | Only `DecodedLog` explicitly receives clipping at ±b. Rows contain only `mse`. |
| `shards.py:71–78,115–116,206` | The allocation schema rejects even correctly recomputed `mse_clipped` fields. |
| `summary.py:156–160,254–256` | Missing clipped comparisons are silently omitted. |
| `tests/test_benchmark_panels.py:94–119` | Allocation regression tests check only the original MSE comparisons. |

**Independent numerical reproduction**, block 0, \(B=32,n_s=16,r_s=2,b=0.25\), signed archive:

| Comparator | Recorded MSE | Equally clipped MSE |
|---|---:|---:|
| GammaEB | 0.176567 | 0.118051 |
| TargetOnlyOAK | 0.239877 | 0.122648 |
| DecodedGamma | 0.001750 | 0.000000 |
| DecodedLog | 0.132836 | 0.132836 |

Equal clipping changes GammaEB and TargetOnlyOAK losses in **84/85 cells**, and DecodedGamma in **54/85 cells**.

Additionally, `transfer.py:110–113` clips protected fresh forecasts before aggregation. Consequently, `benchmarks.py:149–151,168–172` records their internally clipped predictions in both panels. The original protected algorithm is preserved, but a literal unclipped diagnostic remains unavailable.

The earlier fix harness limited dual scoring to `_evaluate()` experiments. This confirmation applies your broader every-comparator requirement.

## All 10 findings

| Finding | Verdict | Independent confirmation |
|---|---|---|
| P0-1 | PASS | Both ridge-0.5 controls and legacy `1e-6` controls present in applicable benchmarks and paired tables. |
| P0-2 | **FAIL** | All 58 non-allocation rows have both panels. FixedZeroBaseline correctly achieves \(b^2\). Allocation remains incomplete. |
| P0-3 | PASS | Exclusive claims, hostname/PID/UUID temporary names, flush, fsync, atomic replacement, SHA-256 fingerprints and strict shared validation verified. |
| P1-1 | PASS | Deployment variance reproduced as `0.8910200128505632`. |
| P1-2 | PASS | Source-only MAD screening verified. Random-sign pair recall improves from 1/3 to 2/3, with ranks `[1,66,8]`. |
| P1-3 | PASS | Empty structure and signed states collapse exactly to cold. |
| P1-4 | PASS | 85 allocation cells, B=128 grid, random-sign-only optimum `15.50781`, separate affinity bounds. |
| P1-5 | PASS | All three mean models verified, including full-dimensional ridge. |
| P1-6 | PASS | All available comparator references reported in JSON and Markdown. Missing allocation panel accounted for under P0-2. |
| P2 | PASS | Counterexample negative log posterior **2.201971897276**, satisfying ≤2.202. |

## Regression and hygiene

- **Pytest:** 78 tests passed directly. All 102 passed with RAM-only substitutes for the 24 filesystem-dependent tests.
- **Paper isolation:** All 22 Python files inspected. Zero prohibited Paper 1/2/3 imports or references.
- **Target leakage:** None detected. All 12 reversal pairs and sequential suffix-perturbation checks passed.
- **Execution:** All 143 block-0 rows completed in approximately 15.66 seconds on one verified native thread.
- **Filesystem safety:** Publication and contention behavior verified through simulation. Live NFS and remote cluster execution remain untested.
- **Read-only integrity:** No files written or modified.

**Required correction before launch:** Extend equal-range scoring to `_allocation()` with \(L=2b\), preserve genuinely unclipped diagnostic forecasts, update the shard schema, and add allocation dual-panel regression coverage.

**Final verdict — `FAIL_FIX_REQUIRED` (P0 = 1).**