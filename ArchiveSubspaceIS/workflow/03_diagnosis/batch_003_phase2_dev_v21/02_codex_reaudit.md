# Independent Forensic Re-Audit — ArchiveSubspaceIS Phase 2 v2.1

**Verdict — NEEDS TARGETED FIX.**

The original P0 blocker is resolved. P1-01, P1-02 and the G4 clarification pass independent verification. P1-03 remains partially unresolved because I reproduced a positive IEEE blackout loss outside every OMC trigger halfspace at the floating-point ramp boundary.

The remaining discrepancy is extremely small in physical units, but it violates the requested absolute zero-miss guarantee.

## 1. Audit integrity

| Item | Verified result |
|---|---|
| Branch | `paper8/archive-subspace-is` |
| Audited HEAD | `d791b78a7ed0bd2659785d85cf20ce357699b9c2` |
| Previous audited HEAD | `60eee69d3c220e39d5f1b7b6ae32d82fcfe48e6d` |
| Manifest SHA-256 | `b9caeadcaf3da82b0aeda47fee8f160cd94d6e2cdcee2117ceebaccf38c1c90c` |
| Python | 3.10.12 |
| NumPy / SciPy | 2.2.6 / 1.15.3 |
| Files modified by this audit | **0** |
| Sealed confirmation data accessed | **0** |
| Cluster jobs submitted | **0** |

All numerical experiments ran locally in memory with bytecode generation disabled. I used authenticated IEEE development cases, Supply80 and synthetic KF49 fixtures. I did not open the empirical KF49 ZIP.

## 2. Findings summary

| Finding | Status | Remaining severity |
|---|---|---|
| P0-01 — Manifest-compliant promotion | **RESOLVED** | None |
| P1-01 — Published SSIS transformation | **RESOLVED** | None |
| P1-02 — Predictor independence | **RESOLVED** | None |
| P1-03 — IEEE severe-loss coverage | **PARTIAL** | P1 |
| G4 — Near-tie clarification | **RESOLVED** | None |
| Repository isolation | **PASS** | None |
| Python 3.10 compatibility | **PASS** | None |

## 3. P0-01 — Manifest-compliant promotion eligibility

**PASS — resolved.**

Source evidence in `scripts/run_phase2_dev_study.py`:

- Lines 126–155 load the frozen manifest and derive the full replay configuration.
- Lines 628–640 propagate the configured stratified count into the verification routine.
- Lines 1233–1239 compare the actual stratified replay count against `manifest_stratified_replays_per_k`.
- Lines 1241–1265 select one globally eligible winner.

The corrected eligibility condition is:

```python
cfg["stratified_replays_per_k"] == cfg["manifest_stratified_replays_per_k"]
```

The frozen manifest specifies 250.

### Independent positive and negative controls

I exercised the unmodified reducer using 91 synthetic task records, including all 36 aligned tasks, nine exact-null tasks, 30 shifts and 16 response-curve tasks. The experiment exercised the actual promotion gates, paired bootstrap and analytical certificate checks, with synthetic passing performance and stratified evidence.

| Configuration | `full_dev_design` | `promotion` | Selected rule |
|---|---|---|---|
| **80 / 200 / 250** | **True** | **True** | `focused_G_C_adapt_alpha` |
| 80 / 200 / 200 | False | False | None |
| 80 / 200 / 249 | False | False | None |
| 80 / 200 / 251 | False | False | None |
| 80 / 250 / 250 | False | False | None |
| 79 / 200 / 250 | False | False | None |
| Missing domain | False | False | None |
| Smoke configuration | False | False | None |

Counts represent development, unconditional-null and stratified-null replays respectively.

All four candidates were eligible in the positive control. Exactly one winner was selected. An additional equal-score experiment selected `focused_G_C_h344`, consistent with manifest-order tie breaking.

**The deterministic promotion blocker is eliminated.** Actual empirical promotion remains dependent on the eventual development sweep.

## 4. P1-01 — Published Deo–Murthy SSIS

**PASS — resolved.**

I independently compared the implementation against [Deo and Murthy, arXiv:2106.10236, Algorithm 1 and equations (4), (7) and (8)](https://arxiv.org/pdf/2106.10236).

### 4.1 Transformation and Jacobian

`src/archive_subspace_is/baselines.py:284–304` implements the prescribed transformation with \(\rho=1\):

\[
M(x)=\max_i\log(1+|x_i|),
\qquad
\kappa_i(x)=\frac{\log(1+|x_i|)}{M(x)},
\]

\[
T_i(x)=x_i r_\beta^{\kappa_i(x)}.
\]

Writing

\[
\widetilde J_i(x)=
1+\frac{\log r_\beta}{M(x)}
\frac{|x_i|}{1+|x_i|},
\]

the implemented forward determinant is

\[
J(x)=
r_\beta^{\sum_i\kappa_i(x)}
\frac{\prod_i\widetilde J_i(x)}
{\max_i\widetilde J_i(x)}.
\]

The logarithmic implementation agrees with the published closed form almost everywhere, including the contribution of the maximizing coordinate.

### 4.2 Inverse and independent numerical accuracy

At `baselines.py:307–331`, the inverse uses

\[
\|x\|_\infty=\frac{\|z\|_\infty}{r_\beta}
\]

to recover the shared denominator. A safeguarded Newton iteration then solves the monotone scalar equation for each coordinate.

I exercised all five stretch values, including nominal fallback, across dimensions 1, 2, 5, 10, 49, 80 and 99.

| Independent numerical check | Result | Requirement |
|---|---:|---:|
| Round trips tested per direction | 143,360 | — |
| Maximum forward transformation error | \(1.78\times10^{-15}\) | — |
| Maximum inverse round-trip error | **\(8.88\times10^{-16}\)** | \(<10^{-12}\) |
| Finite-difference Jacobian checks | 1,389 | — |
| Maximum absolute log-Jacobian error | **\(3.66\times10^{-11}\)** | \(<10^{-8}\) |

The inverse tests included zero vectors, tied maximum magnitudes and near-zero inputs. Finite differences were evaluated at differentiable points.

### 4.3 Pilot calibration and budget accounting

`baselines.py:334–378` implements four disjoint calibration groups with

\[
r_\beta\in\{1.10,1.25,1.45,1.75\}.
\]

The pilot minimizes the empirical second moment of weighted positive losses among groups with observed hits. The implementation records

\[
\beta=0.01,\qquad
h=\frac{r_\beta}{\log\log(100)}.
\]

This is consistent with the paper's risk-specific scaling at the registered 1% tail probability. The finite pilot grid and defensive mixture are study-specific implementation choices.

Independent reconstruction confirmed every selected stretch in 72 calibration experiments.

| Budget | Charged pilot | Fresh integration | Result |
|---:|---:|---:|---|
| 128 | 16 | 112 | PASS |
| 256 | 24 | 232 | PASS |
| 512 | 24 | 488 | PASS |

Zero-hit pilots correctly revert to nominal integration after spending the pilot budget.

### 4.4 Defensive mixture density

For every integration draw, including nominal defensive draws, the implementation evaluates

\[
q(z)=\alpha\phi(z)
+(1-\alpha)\frac{\phi(T^{-1}(z))}
{J(T^{-1}(z))}.
\]

I independently recovered preimages by bisection and evaluated Gaussian densities directly.

| Check | Result |
|---|---:|
| Active-mixture integration rows checked | 15,320 |
| Nominal defensive rows included | 1,568 |
| Maximum absolute weight discrepancy | \(2.93\times10^{-14}\) |
| Maximum nominal-row weight discrepancy | \(2.93\times10^{-14}\) |
| Maximum sampling-coordinate discrepancy | \(8.88\times10^{-16}\) |

All checks passed.

### 4.5 Probability unbiasedness

Conditional on the pilot history, the selected proposal is fixed. The defensive mixture has full support, giving

\[
\mathbb E_Q[W\mathbf1_E\mid\mathcal F_{\rm pilot}]
=\int_E\frac{\phi(z)}{q(z)}q(z)\,dz
=P(E).
\]

The cross-fitted probability correction also has zero conditional expectation because its coefficient is trained on the opposite fold and \(\mathbb E_Q[W-1]=0\).

I additionally ran 3,000 independent replays per synthetic Gaussian experiment at \(B=256\).

| Event | Dimension | Exact probability | Raw estimate | Raw z-score | CV z-score |
|---|---:|---:|---:|---:|---:|
| Halfspace | 5 | 0.010000 | 0.00989173 | −1.162 | −1.162 |
| Three-halfspace union | 5 | 0.029701 | 0.02961549 | −0.657 | −0.657 |
| Halfspace | 99 | 0.010000 | 0.01008351 | 0.313 | 0.350 |

The numerical experiments corroborate the likelihood-ratio identity.

### 4.6 Historical compatibility

`baselines.py:251–281` preserves the historical quadratic implementation and alias:

```python
deo_murthy_ssis = quadratic_ssis_variant
```

Independent Python object-identity checks passed through both the package exports and baseline module.

**P1-01 is resolved.**

## 5. P1-02 — Predictor feature and label independence

**PASS — resolved.**

The repaired predictor uses the required separation.

| Source | Verified behavior |
|---|---|
| `run_phase2_dev_study.py:574–582` | Online features depend exclusively on pilot counts and exposures |
| Lines 659–664 | Replay-specific random streams with paired CRN across arms |
| Lines 991–994 | Replay-zero pilot features exclusively |
| Lines 1001–1013 | Both arms' CVaR and probability labels exclude replay zero |
| Lines 795–837 | Primary scorecards retain every replay |
| Lines 1351–1377 | Sharded records merge in absolute replay order |

### Independent exact-null reproduction

I used the actual fitted Supply80 development archive, with fitted rank five, across all three exact-null probabilities, all three budgets and all four candidates.

The original within-replay CRN overlap remains reproducible at \(B=256\).

| Exact-null probability | Shared positive row in replay zero | Included in predictor label |
|---:|---:|---|
| 0.005 | 7 | No |
| 0.010 | 18 | No |
| 0.020 | 12 | No |

This preserves paired estimator comparisons while removing the previous predictor leakage.

Further independent checks produced:

| Check | Result |
|---|---:|
| Distinct replay seed groups | 2,280 |
| Subsequent exact-null simulation rows checked | 2,674,560 |
| Detected repeated feature rows | **0** |
| Independently reconstructed predictor label ratios | 120 |
| Maximum label discrepancy | \(8.88\times10^{-16}\) |
| Primary full-replay MSE discrepancy | **0** |

Replacing replay-zero estimator outcomes and all subsequent pilot features with extreme sentinel values left all 12 tested predictor outputs unchanged.

The effective replay partitions are correct.

| Regime | Predictor features | Predictor labels | Primary scorecard |
|---|---|---|---|
| Aligned | 0 | 1–79 | 0–79 |
| Empirical shift | 0 | 1–79 | 0–79 |
| Exact null | 0 | 1–199 | 0–199 |

**P1-02 is resolved, including the original exact-null CRN failure mechanism.**

## 6. P1-03 — IEEE severe-blackout semantics and OMC support

**PARTIAL PASS — one residual P1 finding.**

### 6.1 Severity definition — PASS

`src/archive_subspace_is/benchmarks/ieee_corrective_opf.py:253–268,335–352,397–443` now clearly distinguishes:

- Aggregate ramp-box violations, which incur positive blackout loss.
- Balanced dispatches with \(t>0.05\), which incur positive thermal blackout loss.
- Balanced dispatches with \(0<t\le0.05\), which pay only their fixed policy premiums.

The previous mild-overload counterexample remains consistent with the clarified loss definition.

The implementation also explicitly declares:

```python
omc_trigger_covers_severe_blackouts = True
omc_trigger_covers_all_thermal_infeasibilities = False
omc_defensive_alpha = 0.10
```

The first declaration requires the numerical qualification below.

### 6.2 Ordinary and stressed coverage — PASS

Independent tests covered 12 aligned operating days, 12 N−2 shifts and two near-tie tasks.

| Check | Result |
|---|---:|
| Nominal and increased-dispersion simulation rows | 13,312 |
| Positive policy-level blackout outcomes | 8,895 |
| Missed positive outcomes in these simulations | **0** |
| Constructed off-AGC stress rows | 80 |
| Independent unpruned policy LP comparisons | 480 |
| Aggregate ramp violations | 240 |
| Severe thermal violations | 212 |
| Mild thermal violations | 14 |
| Feasible dispatches | 14 |
| Missed positive stress outcomes | **0** |
| Maximum policy-cost discrepancy | \(9.09\times10^{-11}\) |

The underlying corrective-dispatch mechanism performs correctly in these experiments.

### 6.3 Residual P1 — Positive blackout outside all trigger halfspaces

**A reproducible counterexample remains at the aggregate ramp boundary.**

The trigger construction at `ieee_corrective_opf.py:353–388` and physical loss evaluation at lines 401–426 use different floating-point summation paths.

The OMC implementation subsequently normalizes trigger coefficients at `baselines.py:67–72` and evaluates membership at line 85.

I constructed observations near the lower aggregate ramp boundary of `ieee118-target-7`, using development seed 2027.

The following read-only reproduction uses NumPy 2.2.6 with single-threaded BLAS.

```python
import numpy as np
from archive_subspace_is.benchmarks import make_ieee118_suite

task = make_ieee118_suite(seed=2027).target_tasks[7]
U, b = task.omc_halfspaces()

norms = np.linalg.norm(U, axis=1)
A, c = U / norms[:, None], b / norms

Z = b[-1] * U[-1] + np.random.default_rng(0).normal(
    0, 0.1, (128, 99)
)
Z += (b[-1] - Z @ U[-1])[:, None] * U[-1]

X = np.random.default_rng(20261230).standard_normal((256, 99))
X[99] = Z[99]

print(task.evaluate(X)[99])
print((X @ A.T > c)[99].sum())
print((X @ A.T - c)[99].max())
```

Independently reproduced results:

| Quantity | Result |
|---|---:|
| Positive blackout loss | **100.0000000000091** |
| OMC halfspaces | 470 |
| Triggered halfspaces | **0** |
| Maximum computed trigger excess | \(-1.77636\times10^{-15}\) |
| Computed aggregate shortfall | \(4.54747\times10^{-13}\) MW |
| Minimum active-bus demand | 1.797617 MW |
| Reproduced at \(B=128,256,512\) | Yes |

I additionally evaluated the stored floating-point coefficients as exact rational numbers.

| Exact arithmetic check | Result |
|---|---:|
| Aggregate shortfall | \(8.7084453\times10^{-13}\) MW |
| Maximum original halfspace excess | \(-4.3499640\times10^{-16}\) |
| Maximum normalized halfspace excess | \(-2.5269897\times10^{-16}\) |
| Triggered normalized halfspaces | **0/470** |

The constructed 128-row boundary batch contained 12 positive-loss misses.

The shortfall is physically negligible. The implemented loss nevertheless jumps by 100 whenever the computed aggregate shortfall becomes strictly positive. Exact arithmetic confirms that the stored trigger coefficients leave a rounding-scale coverage gap.

This finding does not establish a practically measurable bias in ordinary development sampling. It does disprove the requested literal zero-miss guarantee for the undefended structural OMC comparator.

The arithmetic predates the repair commit. The current repair clarified the semantics and added coverage declarations without changing this numerical boundary behavior.

### 6.4 Defensive OMC full support — PASS

`run_phase2_dev_study.py:485–487` retains the defensive comparator with \(\alpha=0.10\).

Its proposal satisfies

\[
\frac{q(z)}{\phi(z)}
=0.10+0.90\frac{N(z)}{S}
\ge0.10.
\]

| Independent check | Result |
|---|---:|
| Defensive integration weights checked | 6,656 |
| Off-trigger observations | 174 |
| Maximum weight discrepancy | \(1.78\times10^{-15}\) |
| Off-trigger weight | 10 |
| Counterexample covered by defensive proposal | Yes |

The defensive arm retains full support, including the newly identified counterexample.

### Required targeted repair

Conservatively expand the aggregate trigger boundaries to cover floating-point discrepancies between the physical evaluation and halfspace construction. Apply the same expanded thresholds consistently to sampling probabilities and likelihood-ratio evaluation.

Add a regression test for the reproduced boundary case, covering both aggregate directions and all registered budgets.

The existing severe-blackout definition and defensive comparator can remain unchanged.

## 7. G4 near-tie clarification

**PASS — resolved.**

`run_phase2_dev_study.py:1106–1136` now evaluates promotion using the 12-task aligned regime exclusively.

The two-task near-tie analysis remains available through `near_tie_diagnostic`, including paired confidence intervals, tie-aware regret, PCS and KF49 equivalence results.

I constructed a complete synthetic scorecard with passing aligned results and failing near-tie diagnostics in every domain.

| Experiment | Outcome |
|---|---|
| Aligned IEEE/Supply paired CI | \([-0.10163,-0.09837]\) |
| Near-tie IEEE/Supply paired CI | \([-2.18005,2.14005]\) |
| Aligned KF49 TOST | PASS |
| Near-tie KF49 TOST | FAIL |
| Near-tie degrees of freedom | 1 |
| Aligned G4 | **PASS** |
| Overall synthetic promotion | **True** |

Additional negative controls confirmed that each of the following independently blocks aligned G4:

- An aligned task count of 11.
- An aligned regret-difference confidence interval with upper endpoint zero.
- Failed aligned KF49 equivalence.

All 14 primary G4 checks refer exclusively to aligned results.

**The near-tie diagnostic no longer vetoes promotion.**

## 8. Isolation, compatibility and regression testing

### 8.1 Repository isolation — PASS

| Check | Result |
|---|---|
| `MetaPrior_FourPillars/` tree | `4c433236fa766b60d63370aa56afa02a8ca8219b` |
| Repair-commit files changed | 8 |
| Repair-commit changes outside `ArchiveSubspaceIS/` | 0 |
| Staged external changes | 0 |
| Unstaged external changes | 0 |
| Untracked or ignored external files | 0 |
| External tracked files with matching index timestamps and sizes | 6,142/6,142 |
| `.pytest_cache` directories anywhere in the worktree | 0 |
| Phase 1 runner unchanged | PASS |

The historical, previous, current and working-tree Phase 1 runner blob hashes all match:

`a1519b825ce8bed468e1679b431cddf5d6546942`

Pre-existing workflow modifications and untracked artifacts within `ArchiveSubspaceIS/` were preserved.

### 8.2 Python 3.10 — PASS

The read-only regression suite produced:

```text
137 passed, 15 deselected, 18 warnings
```

The deselected tests required empirical data, filesystem operations, or separate smoke execution. Temporary-path-dependent configuration checks used an in-memory substitute.

All 18 warnings were SciPy forwarding the explicit `threads=1` option to HiGHS. No Python 3.10 compatibility errors occurred.

I separately executed the three-domain, one-shard versus two-shard smoke regression using in-memory storage, actual estimator implementations and the synthetic KF49 fixture.

| Smoke verification | Result |
|---|---|
| Preparation and archive fitting | PASS |
| All common estimator arms | PASS |
| Manifest and prepared-bank provenance | PASS |
| Replay-block validation and merging | PASS |
| Primary and predictor replay separation | PASS |
| Scientific output equality across sharding | PASS |
| Smoke promotion correctly disabled | PASS |
| On-disk publication and locking | Not executed |

The audit did not exercise empirical KF49 performance or physical distributed-filesystem behavior.

## 9. Final disposition

The repaired implementation eliminates the deterministic promotion failure, implements the published SSIS transformation, removes the demonstrated predictor leakage and correctly separates near-tie diagnostics from promotion.

**P0 is confirmed at zero.**

One targeted P1 repair remains necessary to satisfy the strict IEEE zero-miss requirement. The residual issue concerns rounding-scale aggregate trigger coverage in the undefended comparator. No additional research direction is required.

I recommend retaining the sealed-confirmation lock and resolving this boundary discrepancy before declaring the milestone fully passed.

```text
P0_COUNT: 0
P1_COUNT: 1
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: needs_targeted_fix
```