# Independent forensic audit — ArchiveSubspaceIS Phase 1

**Verdict — `needs_targeted_fix`**

I found **6 P0 blockers and 9 P1 issues**. The core importance-sampling estimator is mathematically sound under its stated assumptions. The principal blockers concern sealed-data enforcement, exact-null certification, statistical reporting, and incomplete baseline comparisons.

**I recommend holding the full cluster sweep until the P0 issues are corrected.** No change in research direction is necessary.

## 1. Audit coverage and evidence

Audited commit `e20da02b` against `protocol_manifest_v2.json` version 2.0.

- Inspected all 13 requested files, totaling 4,278 lines.
- Executed all 48 synthetic core test cases directly in memory. All passed.
- Executed 12 applicable benchmark checks in memory. All passed.
- Reproduced the two-shard smoke workflow using in-memory storage, including repeated deterministic reduction.
- Reconstructed the official KF49 development calibration from 3,019 observations, using a bounded reader that stopped at December 31, 2010.
- Independently exercised the full-size archive fits, 200-replay safety cells, and representative cluster workloads.

**No files were modified. No sealed observations or IEEE-300 contents were accessed.** The original filesystem-writing pytest and CLI workflows were not invoked.

## 2. Sealed splits and data hygiene

| Check | Result | Evidence |
|---|---|---|
| IEEE-300 default guard | PASS | Raises `PermissionError` before reading the named file |
| KF49 default date guard | PASS | Rejects requests beginning or ending in 2011 or later |
| Unconditional development isolation | **P0** | Both loaders expose an unrestricted confirmation override |
| IEEE-118 provenance | PASS | SHA-256 matches the manifest |
| IEEE-118 covariance | PASS | Minimum eigenvalue **0.0448719918792618**, without clipping |
| KF49 Cholesky ordering | PASS | Original 49-column header and direct covariance Cholesky |
| Frozen Paper 4 integrity | PASS | Identical Git tree against `62310b4b` |
| Entire filesystem outside project untouched | Qualified | Existing ignored parent `.pytest_cache/` |

The frozen `MetaPrior_FourPillars/` Git tree is identical at the original frozen commit and audited HEAD.

```text
4c433236fa766b60d63370aa56afa02a8ca8219b
```

There are zero tracked changes outside `ArchiveSubspaceIS/` relative to the frozen commit.

### P0-01 — Sealed-data access can bypass the development guard

**Locations**

- `benchmarks/ieee_corrective_opf.py:99–112`
- `benchmarks/kf49_nonlinear.py:100–125`

Both loaders accept `allow_sealed_confirmation=True` without verifying development-gate completion or an independently authorized confirmation stage.

I verified this using mocked file readers. Both ordinary requests raised `PermissionError`, while both override requests reached the reader.

Additional weaknesses include IEEE files accessed through renamed copies being read before checksum rejection, and the KF49 loader reading the complete compressed archive before applying its date-limited parser.

The normal runner does not enable the override. I found no evidence of actual sealed-data contamination in the development results.

**Required fix.** Enforce the development restriction independently of caller-supplied Boolean flags. Use an isolated, authenticated development-only dataset when literal zero access to sealed bytes is required.

## 3. Mathematical and estimator audit

### 3.1 Core estimator

| Property | Finding |
|---|---|
| Independent pilot and integration innovations | PASS |
| Pilot discarded from integration estimates | PASS |
| Pilot charged inside budget | PASS |
| Full realized mixture likelihood ratio | PASS |
| Defensive mass included in denominator | PASS |
| Opposite-fold CV regression | PASS |
| Probability slope clipped to `[0, 0.01]` | PASS |
| Unnormalized weighted RU minimization | PASS |
| Cross-fitted RU upper expectation bracket | PASS |
| Archive-only mode fitting | PASS |
| Wishart grouping of antithetic and shared copies | PASS |
| M2 fixed threshold and within-task group splitting | PASS |

The implementation in `gates_and_estimators.py:50–94,179–233` correctly computes

\[
W(y)=
\frac{\phi_k(y)}
{\alpha\phi_k(y)+(1-\alpha)\sum_j\pi_j
\phi_k(y;\mu_j,\Sigma_j)}.
\]

Every positive-mass component contributes to the denominator, including when the sampled row originates from the nominal component.

The default integration budgets are correct.

| B | Pilot | Integration | Total |
|---:|---:|---:|---:|
| 128 | 16 | 112 | 128 |
| 256 | 24 | 232 | 256 |
| 512 | 24 | 488 | 512 |

The integration proposal depends on pilot outcomes, as intended. Its underlying random innovations are fresh. Conditional probability unbiasedness therefore holds.

`crossfit_prob_cv` at lines 256–275 trains each slope exclusively on the opposite fold.

`weighted_ru_cvar` at lines 278–300 correctly minimizes

\[
\widehat F(\eta)=
\eta+\frac{1}{0.01n}
\sum_i W_i(L_i-\eta)_+,\qquad \eta\geq0.
\]

The fitted minimum retains finite-sample downward bias. The implementation correctly distinguishes it from the unbiased fixed-threshold objective.

### 3.2 Spectral engine

`subspace.py:27–95,168–213` correctly aggregates duplicate row masses by global base-group ID before Wishart calibration. The Monte Carlo exceedance probability uses the appropriate plus-one correction.

`M2_indep_block_symmetrized_sq_excess` uses a fixed threshold of zero in the runner and splits before tail selection.

`fit_archive_modes` receives archive observations and the fitted basis only. I found no direct target-draw or oracle leakage.

There is a separate eigenvector-sign reproducibility issue described under P1.

### 3.3 Baselines

| Baseline | Mathematical assessment |
|---|---|
| `omc_structural_trigger_is` | Correct conditional mixture and overlap correction |
| OMC with `alpha=0` | Correctly disables the `W-1` CV |
| OMC with `alpha=0.10` | Correctly enables the clipped CV |
| `deo_murthy_ssis` | Exact likelihood ratio for its implemented transformation |
| `archive_projected_ce_is` | Matched archive information, gate threshold, defense and CV |
| Axis-aligned matched rank | Correctly matched |
| Axis-aligned tuned rank | Archive-only rank selection |
| Unimodal variants | Correctly matched pilot and integration settings |
| Cold CE and proxy baselines | Pilot evaluations charged, including fallback |

For OMC, `baselines.py:42–89` correctly implements

\[
W(z)=\frac{S}{\alpha S+(1-\alpha)N(z)}.
\]

For the implemented SSIS transformation,

\[
T_j(x)=x_j(1+c_j|x_j|),
\]

the inverse and derivative are correctly evaluated on **every integration row**, including nominal rows.

\[
x_j=\frac{2z_j}{1+\sqrt{1+4c_j|z_j|}},
\qquad
T'_j(x_j)=\sqrt{1+4c_j|z_j|}.
\]

The probability estimator is unbiased for this transformation. Its fidelity to the named literature comparator requires qualification.

## 4. Blocking statistical findings

### P0-02 — KF49 and Supply80 exact-null controls violate the fitted-subspace independence requirement

**Locations**

- `scripts/run_phase1_dev_study.py:146–159,250–256,285–292`
- `benchmarks/kf49_nonlinear.py:131–136`
- `benchmarks/supply_recourse.py:138–143,192–195`

The safety theorem requires

\[
P(E\mid\widehat U^\top Z)=p.
\]

KF49 and Supply80 construct controls orthogonal to the original population exposures. The finite-sample archive estimator introduces nuisance-coordinate components into \(\widehat U\).

I reproduced the following results using the full archive configuration, with 12 tasks and 4,096 observations per task.

| Domain | Fitted rank | \(\|D_{\rm null}\widehat U\|_F\) | Exact-null qualification |
|---|---:|---:|---|
| IEEE-118 | 3 | \(1.54\times10^{-16}\) | Valid |
| Official development KF49 | 4 | **0.149547** | Invalid |
| Supply80 | 5 | **0.693087** | Invalid |

The KF49 and Supply80 overlaps have sufficient rank to drive two relevant stress coordinates simultaneously through the fitted scores.

I also directly sampled 200,000 focused probes per orientation for Supply80's nominal 1% control.

| Probe | Observed hit probability |
|---|---:|
| Positive fitted mode | **2.585%** |
| Negative fitted mode | **0.329%** |
| Required exact-null probability | 1.000% |

This is a substantive violation of the binomial pilot assumption.

**Required fix.** Construct exact-null controls in the complement of the realized fitted basis, preserving or recalibrating their joint stress distribution. Enforce the orthogonality check for all three domains. Retain the existing population-disjoint controls as separately labeled empirical stresses.

### P0-03 — Equal-task harmonic VRF against non-MC references is incorrect

**Location:** `scripts/run_phase1_dev_study.py:569–595`

The harmonic VRF against crude MC is correct. The versions against OMC, archive CE and the best harmonic baseline use a ratio of separately MC-normalized averages.

For method \(A\) and comparator \(C\), the required equal-task harmonic VRF is

\[
H_{A:C}=
\left[
\frac1T\sum_t
\frac{\operatorname{MSE}_{A,t}}
{\operatorname{MSE}_{C,t}}
\right]^{-1}.
\]

The implemented expression generally differs from this quantity.

I reproduced a counterexample with two tasks.

| Method | Task 1 MSE | Task 2 MSE |
|---|---:|---:|
| MC | 1 | 1 |
| Primary | 1 | 1 |
| Archive CE | 1 | 9 |

- Reported harmonic VRF against CE — **5.0**
- Correct harmonic VRF against CE — **1.8**

The discrepancy can substantially inflate reported comparative efficiency.

**Required fix.** Calculate the harmonic statistic directly against each comparator using paired task-level MSE ratios. Preserve explicit handling of undefined ratios without removing tasks.

### P0-04 — Strict G5 uses the CVaR point estimate instead of its upper confidence limit

**Location:** `scripts/run_phase1_dev_study.py:682–687`

The runner computes CVaR upper confidence limits, then ignores them when evaluating strict G5.

I reproduced two false passes using the original study seeds, all eight safety arms and 200 replays per cell.

| Control | B | CP LCL | CVaR MSE/MC | Upper 95% | Current | Required |
|---|---:|---:|---:|---:|---|---|
| IEEE-118, p=.020 | 256 | .9765 | 1.2360 | **1.4907** | PASS | FAIL |
| Supply80, p=.010 | 512 | .9765 | 1.1639 | **1.3482** | PASS | FAIL |

The IEEE failure persists with analytically exact CVaR truth. Its corresponding upper limit becomes **1.5131**.

**Required fix.** Apply `mse_ratio_vs_mc_upper_95` consistently to all three strict safety metrics.

### P0-05 — G4 can pass without beating every required baseline

**Locations**

- `scripts/run_phase1_dev_study.py:50–55`
- `scripts/run_phase1_dev_study.py:508–516,716–723`

`RS_ARMS` contains seven comparators plus the primary method.

It omits several original preregistered competitors, including:

- `cold_projected_ce_is`
- `naive_warm_is`
- `zerosim_proxy_best_is`
- Independently tuned axis-aligned DIS
- Both unimodal variants

The original G4 requires superior regret and exact PCS against every baseline. Its current implementation evaluates only the restricted R&S matrix.

**Required fix.** Include the complete required R&S comparator family and validate its membership before issuing a passing G4 result.

### P0-06 — Statistical diagnostics report incorrect quantities

**Locations**

- `gates_and_estimators.py:331,396–398`
- `scripts/run_phase1_dev_study.py:478,643–646`

Two reporting errors require correction.

**Variance ratio.** `variance_ratio` currently duplicates the raw second moment \(M_2\). The actual equal-sample relative variance is

\[
\frac{M_2-p^2}{p(1-p)}.
\]

With \(Q=P\) and \(p=0.25\), I reproduced a reported variance ratio of **0.25**, while the correct ratio is **1.0**.

**Mass at zero.** `frac_zero_mean` averages unweighted zero-loss frequencies under the proposal distribution. These estimate \(Q(L=0)\), while the target mass is \(P(L=0)\).

The independent nominal oracle already records a correct empirical zero fraction. The scorecard should distinguish this target quantity from proposal-sampling diagnostics. For the current nonnegative, zero-threshold benchmarks, the event-probability complement is also available.

## 5. Runner, CRN and R&S accounting

### Deterministic random streams

**PASS.** The runner uses domain, experiment group, task index, budget and replay index to construct deterministic `SeedSequence` streams.

Independent enumeration produced:

- 21,080 scheduled replay seeds.
- 20,120 distinct generated states.
- Exactly 960 intentionally repeated states from the paired cost-dispersion experiments.

I found no unintended replay collisions. Methods share underlying Gaussian randomness within each replay, although differing pilot sizes and proposal transformations mean their final integration rows need not be identical.

### R&S budget accounting

The focused method uses **one shared scalar pilot**, with 24 observations. It does not execute six separate pilots.

Direct instrumentation at B=256 produced the following ledger.

| Component | Simulator rows |
|---|---:|
| Shared scalar pilot | 24 |
| Scalar integration for probability and CVaR | 232 |
| Six-policy integration | 1,392 |
| Standalone R&S information consumed | **1,416** |
| Reported R&S allowance | **1,536** |
| Joint scalar and ordinary R&S execution | **1,648** |

The runner charges the shared pilot to each policy, conservatively reserving an additional 120 calls.

**There is no hidden free pilot advantage for `focused_G_C`.** The scalar integration loss observations do not inform the policy selection. The actual integration shocks and likelihood ratios are correctly reused.

The distinction between allocated and physically executed calls should nevertheless be reported explicitly.

## 6. Scorecard compliance

| Gate | Assessment |
|---|---|
| V1 G1 | Correct implemented bias thresholds |
| V1 G2 | Correct original-family pooled comparison at B=256 |
| V1 G3 | Correct domain restriction and matched-rank comparison |
| V1 G4 | **FAIL** — incomplete comparator family |
| V1 G5 | Correct numerical thresholds, compromised null construction |
| V2 G1 | RU brackets implemented, target mass reporting needs correction |
| V2 G2 | Pooled and MC harmonic correct, other harmonic comparisons incorrect |
| V2 G4 | Missing paired PCS intervals and incomplete comparisons |
| V2 G5 | Incorrect CVaR upper-limit enforcement and invalid null labels |

### Clopper–Pearson verification

The one-sided 95% lower confidence limit at `run_phase1_dev_study.py:621–624` is correctly computed as

\[
L=\operatorname{Beta}^{-1}(0.05;x,n-x+1).
\]

| Abstentions | Exact lower limit | Meets 95% |
|---:|---:|---|
| 195/200 | 0.948157 | No |
| 196/200 | 0.954820 | Yes |
| 199/200 | 0.976502 | Yes |

Per-cell application is correct. The invalid exact-null construction remains a separate mathematical problem.

### Selective task dropping

**PASS.** All 36 aligned targets survived the full-dimension synthetic reduction. I found no filtering based on rarity, favorable results or zero-hit oracle banks.

## 7. Sharding, concurrency and serialization

The locking design is sound under a shared Linux filesystem supporting coherent `flock` and atomic same-filesystem rename.

| Mechanism | Assessment |
|---|---|
| Domain preparation locks | PASS |
| Per-shard exclusive locks | PASS |
| Reducer lock | PASS |
| Atomic temporary-file publication | PASS |
| Missing and duplicate task validation | PASS |
| Replay-count validation | PASS |
| Strict JSON serialization | PASS |
| Retry compatibility | P1 — incomplete provenance |

The in-memory smoke workflow produced 19 task items and identical serialized summaries on repeated reduction. All serialized values were finite.

I found no ordinary process-level race in the intended one-process-per-worker execution model.

Two qualifications remain:

- The temporary replacement of `summarize_stage2` is unsafe for multithreaded estimator execution within the same Python process.
- Actual distributed filesystem lock behavior was not stress-tested across cluster nodes.

## 8. Full cluster runtime and memory estimate

### Workload

Using the requested full configuration:

| Quantity | Estimated total |
|---|---:|
| Archive simulator rows | 147,456 |
| Task-level work items | 85 |
| Estimator arm-replays | 296,000 |
| Scalar online simulator rows | 88,186,880 |
| Additional policy integration rows | 37,255,680 |
| Prepared bank storage | Approximately 3.48 GB |
| IEEE corrective LP solves | Approximately 11.9 million |

I measured all 12 IEEE aligned tasks, 12 shift tasks and 16 cost-dispersion tasks using shortened replay counts with the full archive fit.

| Work category | Extrapolated single-process workload |
|---|---:|
| IEEE aligned | 8,206 seconds |
| IEEE shifts | 3,142 seconds |
| IEEE cost-dispersion curve | 412 seconds |
| Remaining domain workloads | Approximately 150 seconds |
| Total | **Approximately 3.3 process-hours** |

The longest indivisible aligned task extrapolated to approximately 834 seconds.

### Wall-clock forecast

| CPU workers | Estimated existing-design wall time |
|---:|---:|
| 40 | 16–30 minutes |
| 50 | 16–30 minutes |
| 60 | 16–30 minutes |

These are extrapolations from local AMD Ryzen 9 7945HX measurements. Cluster processor speed, filesystem throughput and contention remain unmeasured.

The small difference between worker counts follows from sharding by entire task. The twelve expensive aligned IEEE tasks determine completion time.

### Memory and bottlenecks

- Observed local peak memory was approximately 205–245 MiB for sampled archive and oracle operations.
- A full-dimension synthetic reduction peaked near 208 MiB and completed in approximately one second.
- The NPZ streaming implementation avoids loading the complete multi-gigabyte oracle bank into each worker.
- No intrinsic OOM defect was identified. A provisional allowance of 0.5–1 GiB per worker is reasonable.
- HiGHS created 16 process threads locally despite the configured BLAS thread limits. Explicit solver-level thread control is advisable.

The dominant optimization opportunity is splitting expensive IEEE tasks into deterministic replay blocks while preserving paired arm execution.

## 9. Additional findings

| Severity | Issue | Location |
|---|---|---|
| **P1-01** | R&S reports allocated calls without a separate physical execution ledger. Policy evaluation time is excluded from estimator wall time. | Runner 426–479 |
| **P1-02** | Paired confidence intervals are missing for exact and tolerance PCS. Regret intervals use a data-selected best comparator without selection adjustment. | Runner 651–675 |
| **P1-03** | Finite oracle-bank CVaR estimates are treated as ground truth in MSE comparisons. IEEE exact-null CVaR is analytically available. At p=.005, the bank returned 54.2835 against the exact 60.0. | Runner 231–255,626–646 |
| **P1-04** | IEEE off-trigger observations can violate aggregate ramp balance while returning zero loss. I reproduced 2,984.925 MW demand against 2,985.925 MW minimum generation with maximum raw utilization 0.8768. The current OMC remains exact for the implemented trigger-defined event. | IEEE 330–350 |
| **P1-05** | SSIS uses a custom pilot-calibrated quadratic transformation. The named method's published transformation differs. Document this variant explicitly or implement the published comparator. See [Deo and Murthy, Algorithm 1](https://arxiv.org/pdf/2102.07060). | Baselines 141–182 |
| **P1-06** | Mode fitting depends on arbitrary eigenvector column signs. A two-dimensional counterexample changed one physical mode into two after a single basis-column sign reversal. The unimodal fit collapsed to zero. | Subspace 288–295 |
| **P1-07** | Ten of twelve KF49 target sign configurations repeat archive probability-event definitions. Severity differs and simulations remain independent. This materially limits unseen-event transfer claims. | KF49 209–234,265–296 |
| **P1-08** | Prepared and shard identities omit source-code, manifest-content and NPZ-content hashes. Stale results can survive implementation changes. Synthetic KF49 fixtures are also permitted outside smoke mode. | Runner 75–99,316–339,881–896 |
| **P1-09** | HiGHS thread pools and indivisible IEEE workloads create avoidable cluster oversubscription and load imbalance. | IEEE 148–156,225 and runner 884–896 |
| **P2-01** | M2 independently permutes shared global IDs across tasks. Within-task splitting is valid, and the default study uses disjoint base draws. | Subspace 124–129 |
| **P2-02** | Defensive naive warm IS and rotated static DIS duplicate the same proposal under the same replay seeds. | Runner 365–370 |
| **P2-03** | The existing ignored parent `.pytest_cache/` prevents certification of literal zero filesystem changes outside the subtree. Tracked sibling integrity is clean. | Repository root |

## 10. Structured convergence output

### Blocking issue register

| ID | Severity | Required correction |
|---|---|---|
| 01 | P0 | Enforce sealed development access independently of caller flags |
| 02 | P0 | Construct exact-null controls against realized fitted subspaces |
| 03 | P0 | Correct pairwise equal-task harmonic VRF |
| 04 | P0 | Enforce CVaR upper confidence limit in strict G5 |
| 05 | P0 | Restore complete G4 baseline coverage |
| 06 | P0 | Correct variance-ratio and target zero-mass reporting |

The estimator architecture remains viable. The identified defects require targeted implementation and validation corrections before the milestone can pass.

```text
P0_COUNT: 6
P1_COUNT: 9
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: needs_targeted_fix
```