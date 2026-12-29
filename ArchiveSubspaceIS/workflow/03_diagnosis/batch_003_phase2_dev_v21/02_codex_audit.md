# Independent Forensic Audit — ArchiveSubspaceIS Phase 2 (`v2.1`)

**Verdict — HOLD THE CLUSTER SWEEP.**

I identified **one P0 blocker and three P1 findings**. The core estimators and analytical safety certificates passed independent verification. The promotion scorecard contains a deterministic eligibility error that would invalidate the planned sweep regardless of estimator performance.

## 1. Audit scope and integrity

| Item | Verified value |
|---|---|
| Branch | `paper8/archive-subspace-is` |
| Audited HEAD | `60eee69d3c220e39d5f1b7b6ae32d82fcfe48e6d` |
| Manifest | `workflow/02_plan/protocol_manifest_v2_1.json` |
| Manifest SHA-256 | `b9caeadcaf3da82b0aeda47fee8f160cd94d6e2cdcee2117ceebaccf38c1c90c` |
| Python | 3.10.12 |
| NumPy / SciPy | 2.2.6 / 1.15.3 |
| Files modified by audit | **0** |
| Sealed confirmation data accessed | **0** |
| Cluster jobs submitted | **0** |

All numerical experiments ran locally in memory with bytecode generation disabled. IEEE tests used the authenticated development case118. KF49 tests used synthetic fixtures exclusively.

I deliberately avoided opening the empirical KF49 ZIP because its compressed container includes confirmation-period records. Consequently, empirical KF49 archive performance remains unverified.

## 2. Blocking findings

### P0-01 — Manifest-compliant runs cannot pass promotion

**Severity — P0, deterministic sweep blocker**

Evidence in `scripts/run_phase2_dev_study.py`:

- Lines 140–141 correctly obtain the stratified replay count from the manifest.
- Lines 1205–1207 require `stratified_replays_per_k == 200`.
- Lines 1218–1226 condition every candidate's eligibility on that requirement.

The frozen manifest requires **250 stratified replays per stratum**, alongside 200 unconditional replays.

I isolated the promotion logic using synthetic inputs with every substantive gate passing.

| Stratified replays | `full_dev_design` | Promotion | Selected rule |
|---:|---|---|---|
| 250 — frozen manifest | False | False | `None` |
| 200 — stale condition | True | True | `focused_G_C_h344` |

This failure is unconditional.

**Required repair:** Derive the eligibility condition from the frozen manifest's stratified replay count. Add a regression test demonstrating that a compliant full configuration with passing gates can select a winner.

### P1-01 — Published SSIS remains a substituted transformation

**Severity — P1, literature fidelity**

`src/archive_subspace_is/baselines.py:284–354` implements

\[
T_j(x)=x_j(1+c_j|x_j|^{1/2}),
\]

with coordinate-specific coefficients fitted by loss-weighted pilot moments.

The published self-structuring transformation uses multiplicative extrapolation,

\[
T_j(x)=x_j r^{\kappa_j(x)},
\]

with prescribed logarithmic exponents. Its tail-risk adaptation specifies an extrapolation parameter calibrated to the target tail probability. See [Deo and Murthy, Algorithm 1 for distribution tails](https://arxiv.org/pdf/2102.07060) and [Algorithm 1 for VaR/CVaR](https://arxiv.org/pdf/2106.10236).

The implementation's own docstring at lines 329–334 acknowledges the substitution. The runner nevertheless exports it as `deo_murthy_ssis_published`.

The implemented variant's numerical mechanics are sound.

| Independent check | Result |
|---|---:|
| Maximum finite-difference inverse log-Jacobian error | \(2.80\times10^{-10}\) |
| Maximum weight discrepancy from independent inversion | \(2.45\times10^{-15}\) |
| Integration rows checked | 832 |
| Nominal defensive rows included | 89 |
| Pilot exclusion and budget accounting | PASS |
| Historical quadratic variant retained | PASS |

The full-mixture likelihood identity establishes probability unbiasedness for the implemented transformation. It does not establish fidelity to the published algorithm.

**Required repair:** Implement the published transformation and risk-specific calibration under the registered arm name, including its corresponding inverse-density calculation. Preserve the quadratic variant.

### P1-02 — Transfer predictor shares outcomes with its evaluation label

**Severity — P1, prospective validation leakage**

Relevant source:

- `run_phase2_dev_study.py:654–658` reinitializes each arm with the same replay seed.
- `gates_and_estimators.py:122–135` constructs focused pilots by modifying nominal Gaussian rows within the fitted subspace.
- `baselines.py:39–42` uses the original nominal Gaussian rows for crude MC.
- `run_phase2_dev_study.py:979–1007` extracts replay-zero pilot features and includes replay zero in both label MSEs.

On exact-null tasks, the loss depends exclusively on the orthogonal complement. Therefore, each focused pilot outcome coincides with the corresponding initial crude-MC integration outcome, up to floating-point precision.

I reproduced this on the actual fitted Supply80 development archive at \(B=256\).

| Exact-null probability | Shared positive row, zero-based | Pilot loss | MC loss |
|---:|---:|---:|---:|
| 0.005 | 7 | 8 | 8 |
| 0.010 | 18 | 8 | 8 |
| 0.020 | 12 | 8 | 8 |

For the first case, the pilot feature was \(1/24\), and the shared observation contributed directly to the MC CVaR label calculation.

The held-out logistic regression correctly excludes the test cluster's training labels. The leakage occurs earlier, through shared simulation outcomes between the feature and the evaluation label.

**Required repair:** Reserve an independent predictor pilot stream, or exclude replay zero from both arms' label calculations. Preserve common random numbers for the primary paired scorecard.

This finding does not compromise the estimators' own pilot-to-integration independence.

### P1-03 — IEEE OMC support does not cover every strict thermal infeasibility

**Severity — P1, literal P1-04 compliance**

The aggregate ramp repair works. The balanced thermal witness and corrective LP fallback also work for the implemented severe-blackout definition.

However, the requested absolute feasibility guarantee is stronger than the implemented loss definition.

`ieee_corrective_opf.py:382–420` assigns zero blackout loss whenever the optimized overload satisfies \(t\le0.05\). The additional OMC halfspaces at lines 326–373 also incorporate that severity threshold.

I constructed a positive-demand, balanced case on `ieee118-target-0`, seed 2027, satisfying every OMC halfspace without triggering.

| Quantity | Independently verified result |
|---|---:|
| Total demand | 2916.18696 MW |
| Minimum individual active-bus demand | 0.55062 MW |
| Maximum nominal AGC utilization | 0.99998494 |
| Maximum OMC threshold excess | −0.00010000 |
| Triggered halfspaces | 0 |
| Corrective LP calls by implementation | 1 |

Independent full, unpruned LPs established the following minimum overloads.

| Policy | Minimum overload | Returned cost |
|---:|---:|---:|
| 0 | 0.96861% | 0 |
| 1 | 0.92638% | 6 |
| 2 | 0.88415% | 11 |
| 3 | 0.85458% | 18 |
| 4 | 0.84934% | 44 |
| 5 | 0.07880% | 68 |

All six dispatches are strictly thermally infeasible. All six returned premiums alone. The row lies outside the complete OMC trigger union.

This is consistent with the existing 5% severe-loss definition. It disproves the stronger claim that all balanced thermal feasibility failures have trigger support. I found no corresponding positive-severe-loss probability bias.

**Required repair:** Reconcile P1-04's literal feasibility requirement with the severity threshold. If strict thermal failure coverage is required, expand the support or use full nominal defense and explicitly distinguish infeasibility from severe blackout loss.

## 3. Sealed split, sibling isolation and historical compatibility

### 3.1 Repository isolation — PASS

| Check | Result |
|---|---|
| `MetaPrior_FourPillars/` Git tree | `4c433236fa766b60d63370aa56afa02a8ca8219b` |
| Tracked changes outside `ArchiveSubspaceIS/` | 0 |
| Untracked files outside `ArchiveSubspaceIS/` | 0 |
| External `.pytest_cache` directories | 0 |
| Phase 1 runner unchanged since `343f1f58` | PASS |

The Phase 1 runner's historical, current committed and working-tree blob hashes all equal:

`a1519b825ce8bed468e1679b431cddf5d6546942`

Existing workflow changes and untracked result/diagnosis artifacts inside `ArchiveSubspaceIS/` were preserved.

### 3.2 Data access controls — PASS with qualification

- `ieee_corrective_opf.py:99–126` rejects sealed filenames and resolved filenames before opening, authenticates the bytes before decoding, and restricts accepted content to approved development hashes.
- `kf49_nonlinear.py:109–144` rejects prohibited date ranges before opening, including compact date inputs on Python 3.10.
- The legacy `allow_sealed_confirmation=True` arguments always raise.
- `run_phase2_dev_study.py:118–135,217–230` provides no enabling confirmation bypass.
- Corrupt synthetic streams failed authentication before parsing.
- No `hashlib.file_digest` dependency remains.

**Qualification:** The KF49 loader hashes the complete compressed container. Its CSV loop can also retrieve the first out-of-range line before rejecting its date if the requested final record is absent. The implementation prevents prohibited return values from entering the calculation. A physical guarantee of zero confirmation-period bytes read would require a separately authenticated development-only container.

The audit itself opened no KF49 dataset.

### 3.3 Phase 1 defaults — PASS

The historical defaults remain:

```python
h_min = 3
alpha = 0.10
alpha_rule = "fixed"
deo_murthy_ssis = quadratic_ssis_variant
```

The historical runner remains untouched. Reproducing historical numerical results still requires the frozen Phase 1 code revision because shared IEEE physics has subsequently changed.

## 4. Phase 2 core estimators — PASS

Source: `src/archive_subspace_is/gates_and_estimators.py`.

### 4.1 Proposal construction

The activation schedule reproduced exactly.

| Budget | Pilot | Integration | Minimum hits |
|---:|---:|---:|---:|
| 128 | 16 | 112 | 3 |
| 256 | 24 | 232 | 4 |
| 512 | 24 | 488 | 4 |

I performed 2,000 randomized exposure and hit-count checks, including unprobed pairs.

| Property | Maximum absolute discrepancy |
|---|---:|
| Proposal normalization | \(4.44\times10^{-16}\) |
| Required pair masses | \(1.11\times10^{-16}\) |
| Preserved G-C orientation probabilities | \(2.22\times10^{-16}\) |

`G_C_sqrt` correctly normalizes square-root masses. `G_C_adapt` correctly uses smoothed exposure-normalized rates,

\[
r_j=\frac{h_j^++h_j^-+0.5}{n_j^++n_j^-+1},
\]

preserves unprobed pair masses, and mixes the adapted distribution with the original archive distribution equally.

### 4.2 Adaptive defense and Theorem 1

I independently reconstructed sampling and likelihood weights for **268 combinations** covering all possible pilot hit counts, all four candidates and all three budgets.

| Check | Maximum discrepancy |
|---|---:|
| Gaussian integration draws | \(8.88\times10^{-16}\) |
| Independently calculated mixture weights | \(3.55\times10^{-15}\) |

The implemented defense is

\[
\alpha_{\rm eff}=
\begin{cases}
1,&\text{abstention},\\
0.25,&h_{\min}\le H\le5,\\
0.10,&H\ge6.
\end{cases}
\]

The adaptive value is frozen before integration and used consistently in both sampling and density evaluation.

Conditional on the pilot history \(\mathcal F_1\), the proposal is fixed and has full support. Consequently,

\[
\mathbb E_Q[W\mathbf 1_E\mid\mathcal F_1]
=\int_E \frac{\phi(z)}{q(z)}q(z)\,dz=p.
\]

The cross-fitted correction also has zero conditional expectation because each fitted coefficient is independent of its evaluation fold and \(\mathbb E_Q[W-1]=0\).

**Theorem 1 probability unbiasedness passes for all four candidates.**

### 4.3 RU tail diagnostics

Independent discrete top-tail allocation over 3,000 randomized samples produced:

| Diagnostic | Maximum discrepancy |
|---|---:|
| Fitted RU CVaR | \(1.78\times10^{-15}\) |
| `tail_fill_frac` | 0 |
| `tail_underfilled` | No mismatches |
| `pos_loss_max_weight` | 0 |
| `eff_tail_obs` | \(4.44\times10^{-15}\) |

The fill fraction is the available positive-loss mass divided by \(0.01n\), so it can exceed one. Effective tail observations correctly use the actual allocated mass, including the partially allocated crossing observation.

## 5. Theorem 5 safety certificates — PASS

### 5.1 Independent certificate reproduction

I regenerated both schedules, independently checked the binomial combinations and cross-checked the underlying loss-law integrations.

| Schedule | Passing cells | Maximum raw upper | Maximum CV upper | Maximum RU upper |
|---|---:|---:|---:|---:|
| `(3,4,4)` | **27/27** | 1.181581 | 1.182356 | **1.229715** |
| `(3,3,3)` | 23/27 | 1.223436 | 1.225837 | 2.071122 |

The worst scheduled RU cell is IEEE118, \(p=0.02,\ B=128\).

The old schedule fails exactly four RU cells.

| Domain | Probability | Budget | RU upper |
|---|---:|---:|---:|
| IEEE118 | 0.020 | 256 | 1.466973 |
| IEEE118 | 0.020 | 512 | 2.071122 |
| Supply80 | 0.020 | 256 | 1.312926 |
| Supply80 | 0.020 | 512 | 1.521487 |

### 5.2 Numerical enclosures

`safety_certificates.py:317–338` correctly constructs the conservative ratio

\[
R_{\rm RU}^{+}=
\frac{(1-\beta^+)(M_n+\epsilon)
+\beta^+(A+\epsilon)+\tau}
{M_B-\epsilon-\tau}.
\]

The code checks \(A\ge M_n>0\) and a positive enclosed denominator before applying the upper activation probability.

Independent numerical checks found:

- IEEE nominal MSE agreement within \(10^{-8}\).
- Supply80 nominal MSE agreement within \(10^{-9}\) against explicit joint-count enumeration.
- KF49 independent convolution discrepancy below \(4.66\times10^{-5}\), inside the implemented grid envelopes.
- Maximum KF49 quadrature allowance of approximately `0.00786697`.
- Maximum KF49 outer-tail bound of approximately `0.0000190197`.

The chi-square remainder agrees with the independently evaluated integer-shape gamma expression.

**Qualification:** The enclosures are conservative under the documented double-precision assumptions. The implementation does not provide machine-verified outward-rounded interval arithmetic. The resulting certification should retain that qualification.

### 5.3 Stratified verification

`safety_certificates.py:371–483` correctly implements:

- Uniform sampling without replacement conditional on \(H=k\).
- Actual probe exposures and the production gate.
- Independent fresh integration draws.
- Exact nominal fallback risks.
- Binomial stratum masses.
- Conservative bounds for omitted active counts, including skipped intermediate counts.

I ran all **108 candidate-by-null combinations** at the prescribed 250 replays per active stratum, using fitted archives and the synthetic KF49 fixture.

| Domain | Fitted rank | Maximum orthogonality error | Maximum raw ratio | Maximum CV ratio | Maximum RU ratio |
|---|---:|---:|---:|---:|---:|
| IEEE118 | 2 | \(6.69\times10^{-17}\) | 1.161701 | 1.161763 | 1.210190 |
| KF49 fixture | 4 | \(1.19\times10^{-16}\) | 1.153716 | 1.153589 | 1.145063 |
| Supply80 | 5 | \(5.14\times10^{-16}\) | 1.155350 | 1.155354 | 1.196535 |

All 108 verification reports passed. The maximum discrepancy against independent binomial recombination was \(6.67\times10^{-16}\).

The stratified experiment consumed 90,000 integration batches and 23,472,000 simulator rows. No conditional pilot observations entered integration.

The independently replayed unconditional primary-gate controls had a minimum one-sided Clopper–Pearson lower bound of **0.968857**, exceeding 0.95.

These results establish the tested exact-null mechanisms. Full empirical-shift performance remains a separate sweep requirement.

## 6. KF49 pair-intersection OMC — PASS with numerical qualification

Source: `baselines.py:95–184`.

The implementation correctly:

1. Computes bivariate exceedance masses for the six signed book pairs.
2. Selects pairs proportionally to their joint exceedance masses.
3. Samples the conditional two-dimensional Gaussian through rejection.
4. Preserves an independent nominal orthogonal complement.
5. Counts overlaps as \(N_{\rm pair}=K(K-1)/2\).
6. Applies the defensive mixture likelihood ratio.

With exact component masses, the proposal satisfies

\[
\frac{q(z)}{\phi(z)}
=\alpha+(1-\alpha)\frac{N_{\rm pair}(z)}{\sum_{i<j}S_{ij}},
\]

which establishes the probability-unbiasedness identity.

| Independent numerical check | Result |
|---|---:|
| Pair masses checked | 108 |
| Maximum discrepancy against Owen's T | \(1.69\times10^{-16}\) |
| Maximum overlap-weight discrepancy | \(1.78\times10^{-15}\) |
| Synthetic exact-null probability | 0.010000 |
| Mean estimate over 1,000 replays | 0.01002199 |
| Absolute z-score | 1.595 |

The conditional sampler is distributionally correct. Pair probabilities use fixed-order numerical quadrature, so exactness of the implemented masses is established to observed numerical precision.

## 7. IEEE corrective dispatch — Partial pass

Beyond P1-03, the main feasibility repair passed substantial independent testing.

Across 12 fitted-development target days, 12 N−2 shifts and two near-tie tasks:

| Check | Result |
|---|---:|
| Off-AGC stress rows | 68 |
| Policy-specific comparisons | 408 |
| Aggregate violations | 254 |
| Severe thermal violations | 154 |
| Maximum discrepancy against independent full LPs | \(9.10\times10^{-11}\) |
| Positive-loss OMC misses | 0 |
| Certified feasible rows avoiding corrective LPs | 6,656 |

The vectorized witness at `ieee_corrective_opf.py:165–204` enforces ramp bounds and balance before certifying thermal feasibility. Unresolved base-policy observations reach the corrective LP.

The reinforcement monotonicity shortcut is valid for determining whether the existing 5% severe-loss threshold can be exceeded.

The remaining issue concerns the stronger strict-feasibility claim documented in P1-03.

## 8. Phase 2 runner and scorecard

### 8.1 Design and statistical implementation

| Requirement | Audit result |
|---|---|
| Fresh suite seed `2027` | PASS |
| Fresh replay seed `20261230` | PASS |
| Twelve archive and twelve aligned target tasks per domain | PASS |
| Budget and activation schedules | PASS |
| Fitted-complement orthogonality | PASS on tested archives |
| Pairwise equal-task harmonic VRF | PASS |
| Export of all common arms | PASS — 20 arms |
| Nested paired bootstrap | PASS |
| Zero-denominator handling | PASS for bootstrap bounds |
| Extended six-policy R&S | PASS |
| Operational TOST margin | PASS |
| Static leakage and realized raw moments separated | PASS |
| Pre-outcome predictor independence | **FAIL — P1-02** |
| Full-design promotion eligibility | **FAIL — P0-01** |

The aligned development suites use fresh randomizations relative to Phase 1. The deliberately fixed structural shift controls remain fixed. Empirical KF49 freshness beyond the synthetic construction was not exercised.

### 8.2 Harmonic efficiency and bootstrap

`run_phase2_dev_study.py:724–786` correctly evaluates

\[
\mathrm{VRF}_{H}(a,r)
=
\left[
\frac1T\sum_{t=1}^T
\frac{\mathrm{MSE}_{a,t}}{\mathrm{MSE}_{r,t}}
\right]^{-1}.
\]

Independent reconstruction over 36 tasks and 80 replays yielded:

- Maximum pairwise harmonic discrepancy of \(2.22\times10^{-16}\).
- Maximum bootstrap lower-bound discrepancy of \(3.33\times10^{-16}\).

The bootstrap preserves domain task counts, independently resamples replay indices for each sampled task occurrence, and shares those indices across candidate and reference arms.

Injected zero-error denominators invalidated the corresponding bounds without deleting tasks or invalidating unrelated comparisons.

### 8.3 R&S and resource accounting

The R&S matrix contains 20 IEEE118 arms, 20 KF49 arms and 19 Supply80 arms.

The paired TOST implementation correctly uses both one-sided tests at 5%, equivalent to checking the corresponding 90% confidence interval against the operational margin

\[
\Delta=0.15\,\overline{\mathrm{Regret}}_{\rm MC}.
\]

The six-policy accounting at \(B=256,\ n_0=24,\ n_2=232\) is correct.

| Ledger quantity | Calls |
|---|---:|
| Allocated per policy | 256 |
| Allocated across six policies | 1,536 |
| Physical policy integration rows | 1,392 |
| Physical R&S rows including shared pilot | 1,416 |
| Joint scalar and policy rows | 1,648 |

**Protocol interpretation:** `decision_gate()` at lines 1086–1105 imposes the G4 significance and equivalence requirements separately on aligned and two-task near-tie regimes. The manifest does not explicitly designate the near-tie sensitivity analysis as an additional promotion veto. I verified that a near-tie failure alone can reject a candidate. This interpretation should be made explicit before interpreting the final scorecard.

### 8.4 Sharding determinism

I executed an in-memory three-domain smoke study through the actual preparation, replay, shard validation, merging and reduction functions, with one and two shards.

After excluding measured elapsed times and partition-dependent metadata, both executions were **bit-identical**.

| Canonical scientific output | SHA-256 |
|---|---|
| Merged replay records | `40605d9df4ae30d8afde4bb413c0ecbc967948f9064297c3a79cf7a74ed34c61` |
| Reduced summary | `13b661bbb5e313f76cd7e07d6c2b35c145fd45a86c9858a18eeea41aee433024` |

On-disk locking, atomic publication and actual distributed filesystem behavior were source-audited only, consistent with the zero-write requirement.

## 9. Cluster runtime and memory estimate

Both IEEE linear-programming calls explicitly pass `threads=1` to HiGHS at lines 158 and 234. SciPy 1.15.3 emits a forwarding warning and passes the option through. The measured process remained single-threaded.

The full design produces the following workload with ten-replay IEEE blocks.

| Workload | Estimated count |
|---|---:|
| Work blocks | 371 |
| Scalar estimator replays | 313,520 |
| Scalar simulator rows | 93,255,680 |
| Physical policy integration rows | 90,592,320 |
| Stratified integration rows | 23,472,000 |
| Prepared numerical bank payload | Approximately 3.73 GB |

I profiled representative full-budget aligned, shift, response-curve and exact-null work items on the local CPU. IEEE corrective LPs dominate execution time.

| Resource | Estimate |
|---|---|
| Aggregate replay computation | Approximately 5.5 CPU-hours |
| Ideal 24-worker replay time | Approximately 14 minutes |
| Modeled execution including preparation and imbalance | Approximately 17–23 minutes |
| Practical 24-worker planning allowance | **25–50 minutes** |
| Observed preparation/profile peak RSS | 285 MiB |
| Observed full-size synthetic reduction peak RSS | 483 MiB |
| Recommended memory reservation | **1 GiB per worker**, with additional reducer headroom |

These are extrapolations from local measurements. Cluster processor speed, shared-storage bandwidth, shard assignment and the eventual SSIS repair can materially change runtime.

The cluster helper's 7,200-second subprocess timeout appears adequate under the measured workload assumptions.

## 10. Final disposition

The Phase 2 estimator developments and Theorem 5 safety mechanism are technically credible. The corrected activation schedule achieves the required analytical safety bound across all 27 cells.

The planned sweep should remain on hold until the following targeted repairs are complete.

| Priority | Required action |
|---|---|
| P0-01 | Reconcile promotion eligibility with 250 stratified replays. |
| P1-01 | Implement the actual published SSIS transformation and calibration. |
| P1-02 | Eliminate shared outcomes between predictor features and evaluation labels. |
| P1-03 | Reconcile strict IEEE thermal feasibility and OMC support with the severity-based loss definition. |

No new research direction is required. Sealed confirmation should remain locked.

```text
P0_COUNT: 1
P1_COUNT: 3
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: needs_targeted_fix
```