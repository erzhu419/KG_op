# Independent Forensic Audit — Study 2 (`v3`)

**Final verdict: `FIX_REQUIRED`**

**Recommendation:** Hold the qualifying cluster rehearsal and live asset acquisition pending correction of the scientific and custody defects below.

The core LOAO, importance-sampling, adaptive-CV and Gaussian rotation mathematics survived inspection. The most consequential defects concern calibration qualification, statistical inference and the completeness of the integrity checks.

## 1. Audit scope and independent verification

The audit covered all seven executable Python files, the test suite, the registered manifest, both governing documents and relevant frozen computational dependencies.

| Custody check | Independently verified result |
|---|---|
| Current Git HEAD | `9f4b1e0193a9f477be3c66d5ededc714e336b5fe` |
| Study 1 protected source diff against `14ac04dc…` | **0 bytes** |
| `MetaPrior_FourPillars` tree | `4c433236fa766b60d63370aa56afa02a8ca8219b` |
| MetaPrior working-tree diff | **0 bytes** |
| Frozen v2.2 digest | `1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360` |
| Frozen Study 1 digest | `ba6e4ccf1d2d2663f28964502cab05622fc3417438b71a7938732644e49d9480` |
| Study 2 executable digest | `4917bc77971b6b15ec6d5ddb15d7839b88e04369b58d9cae6834fd82f3550419` |
| Registered manifest digest | `b84bf37dac30588b872d960c80dcd8e5a71e72b7e2578fc711dd4c1e19e539e1` |

**Test execution:** 28 passed, 2 deselected because they require filesystem writes. I independently exercised mini reduction, shard equivalence and receipt rejection using in-memory documents.

No live asset was acquired, no protected Study 1 dataset was opened, no live simulation was performed, and no project files were modified.

For brevity, Python module citations below are relative to `study2/src/study2_is/`. The runner is `study2/scripts/run_study2_prospective.py`. R6 refers to `ArchiveSubspaceIS_R6_prebuild.md`.

---

## 2. P0 findings

### P0-01 — Calibration accepts statistically unresolved policy winners

**Evidence**

- `domains.py:697–711`
- `domains.py:752–765`
- `run_study2_prospective.py:303–316`
- `study2/tests/test_study2_v3.py:529–534`
- R6 `ArchiveSubspaceIS_R6_prebuild.md:111,169`

The implementation calculates simultaneous bootstrap uncertainty for all 15 policy contrasts and defines:

```python
resolved = gap > radius
```

It subsequently discards that result when determining qualification:

```python
valid = low <= rate <= high and len(set(winners)) >= 2
```

**Reproduced independently using the registered rehearsal calibration seed `20309901`, eight days and 1,024 draws per day.**

| Regime | Event rate | Observed winners | Resolved days | Eligible |
|---|---:|---|---:|---|
| 2A-Rare | 1.5015% | 1, 5 | **0/8** | True |
| 2A-Common | 25.0000% | 1, 2 | **0/8** | True |
| 2B-Supply | 2.5024% | 2, 3, 5 | **2/8**, both policy 2 | True |

In 2A-Rare, the sole alternate winning day has an estimated gap of **35.18** against a simultaneous confidence half-width of **557.97**.

Consequently, every rehearsal regime qualifies despite lacking evidence of two distinct, statistically resolved winning policies. The existing regression test merely requires a nonnegative gap, which follows automatically from sorting.

**Fix:** Prospectively specify a meaningful-gap criterion and require at least two distinct winners supported by the calibrated uncertainty checks. Add a regression test that rejects apparent diversity driven entirely by unresolved comparisons. Reassess the calibration precision and policy menu before freezing the executable.

### P0-02 — S2-4 can pass despite a reference-sensitive confidence interval crossing zero

**Evidence**

- `scoring_v3.py:190–219`
- `scoring_v3.py:342–355`
- `study2/tests/test_study2_v3.py:626–635`
- R6 `ArchiveSubspaceIS_R6_prebuild.md:166–168,185`

The binding regret calculation uses the original reference bank:

```python
base = np.asarray([r["policy"][0] for r in refs])
primary = tc @ task_regret
```

The replay and reference-bank resampling calculation is relegated to `policy_bank_sensitivity`. Neither the binding CI nor normalized dominance contrasts consume it.

I reproduced the existing test fixture exactly.

| Quantity | Result |
|---|---:|
| Binding paired regret CI | `[-1, -1]` |
| Shared-bank sensitivity CI | `[-1, +2]` |
| S2-4 passed | **True** |

The implementation therefore explicitly permits a positive decision claim even when its own bank-sensitive analysis admits reversed superiority.

**Fix:** Incorporate finite reference-bank uncertainty into the binding paired contrast and normalized comparator inference using a variance-valid clustered procedure. Keep the fixed-bank result as a separately labeled diagnostic. Reverse the existing regression test's expected qualification outcome under the corrected procedure.

---

## 3. P1 findings

### P1-01 — The performance bootstrap counts replay uncertainty more than once

**Evidence:** `scoring_v3.py:122–147`, R6 `ArchiveSubspaceIS_R6_prebuild.md:166–168`.

The code resamples whole tasks, independently resamples replays within each original task, then multiplies each resampled task estimate by its bootstrap multiplicity.

Consider independent tasks with identical Bernoulli(0.5) per-replay squared errors, known reference and unit MC MSE. With \(T\) tasks and \(R\) replays, the actual variance of the mean MSE ratio is

\[
\frac{0.25}{TR}.
\]

The expected variance of the implemented bootstrap relative to this quantity is

\[
\left(1-\frac1T\right)
+\left(2-\frac1T\right)\left(1-\frac1R\right).
\]

At the registered \(T=12,\ R=80\), this equals **2.809375**.

An independent `_performance` experiment across 16 synthetic panels and 8,000 bootstrap draws per panel produced mean bootstrap variance `0.000744`, against analytical variance `0.00026042`.

This affects S2-2, S2-3 and empirical S2-5 intervals.

**Fix:** Use intact paired task clusters for population inference, or implement a variance-corrected multilevel bootstrap that separates task, replay and reference uncertainty. Validate coverage against analytical fixtures.

### P1-02 — S2-1 omits deployed weighting branches and safety panels

**Evidence**

- `scoring_v3.py:100–115,249–282,319–320,345–347`
- `run_study2_prospective.py:130–139`
- `protocol_manifest_study2_v3.json:163–168`
- R6 `ArchiveSubspaceIS_R6_prebuild.md:173`

`_integrity()` applies Holm-adjusted probability checks and expectation-bracket tests to **nine of 22 scalar arms**.

The remaining 13 include both fixed basis competitors, the R/A hedge, CE variants, SSIS and symmetric/static samplers.

Additionally, `_integrity()` is invoked only for `group == "scalar"`. It never tests the joint probability outputs on the empirical shifts or the 90° endpoint used for binding S2-5 safety inference.

The replay ledger's algebraic identity cannot detect an erroneous adaptive correction or establish absence of probability bias.

**Fix:** Freeze the complete required integrity family by arm, weighting branch, panel, budget and probability output. Require exact coverage before Holm adjustment and qualification.

### P1-03 — Angle discrimination inference freezes uncertain reference labels

**Evidence**

- `scoring_v3.py:331–336`
- `angle_sweep.py:58–69,109–132`
- R6 `ArchiveSubspaceIS_R6_prebuild.md:168,191–192`

The predictor receives only `ref["cvar"][0]`. All reference-bank bootstrap draws are discarded when constructing prediction labels.

The subsequent clustered bootstrap resamples tasks with their labels permanently fixed.

I verified a 32-task, five-intermediate-angle fixture in which changing only the common reference CVaR reverses the entire discrimination result.

| Reference CVaR | Pooled AUC | Within-angle LCL |
|---:|---:|---:|
| 0.5 | 1.0 | 1.0 |
| 3.5 | 0.0 | 0.0 |

**Fix:** Propagate shared reference-bank uncertainty through the later-replay MSE comparisons and label construction. Preserve replay-zero features, common base-task clusters and all matched angles.

### P1-04 — Literal six-policy coverage is incomplete

**Evidence**

- `domains.py:456–473,659–664,762–763`
- `adaptive_cv.py:83–100,255–269`
- `run_study2_prospective.py:213,225–237`
- `04_triage_decision.md:16`
- `protocol_manifest_study2_v3.json:62`

The R&S evaluator correctly evaluates all six policies independently, including scenarios with zero policy-zero loss.

However, `OPFTask.evaluate()` explicitly executes:

```python
return self._evaluate(Z, self.policies[:1])[:, 0]
```

This path is used during calibration bisection and scalar/shift reference, pilot and integration evaluations.

For the registered case57 rare calibration, the implementation recorded **229,376 policy evaluations**. Literal six-policy coverage of all evaluated scenario rows would require **1,130,496**.

This is a registration mismatch. I found no inherited policy-zero masking bias within the actual R&S panels.

**Fix:** Implement six-policy coverage throughout and update physical-call accounting, or explicitly amend the prospective scope to identify which scenario classes require all-policy evaluation.

### P1-05 — The policy menu does not implement regional penalty redistribution

**Evidence:** `domains.py:313–319,364–384,393–396,452–453`, `protocol_manifest_study2_v3.json:75`.

Only the three zonal contracts redistribute generator ramp allowances and monitoring geographically. All three use the same scalar imbalance penalty of `18`.

The remaining contracts have zone-uniform allocations. Every policy uses the identical network-overload loss formula:

```python
100. + 1000. * peak
```

There is no zone-specific penalty in the loss calculation.

**Fix:** Implement the registered regional penalty allocation explicitly, or prospectively document the actual economic menu and revise the corresponding claim. Revalidate policy separation independently.

### P1-06 — The OPF adapter silently ignores MATPOWER angle-difference constraints

**Evidence:** `domains.py:98–116,150–167,342–345,410–453`.

The phase-shifter injection calculation is correct. However, the loader accepts branch tables with only 11 columns, and neither dispatch nor corrective feasibility enforces `ANGMIN` and `ANGMAX`.

**Deterministic counterexample verified in memory**

- Two buses, 100 MVA base.
- One line with reactance `0.5`, rating `200 MW`.
- Explicit angle limits of ±10°.
- A 70 MW required transfer.

The implemented dispatch accepts 70 MW, corresponding to an angle difference of **20.0535°**, and returns zero loss for all six policies.

This demonstrates silent incompatibility with valid MATPOWER cases containing binding angle constraints. I found no such violation in the inspected case57 calibration dispatches.

**Fix:** Incorporate the angle limits consistently into the dispatch LP, corrective LP and fast feasibility witnesses, or fail closed when an unsupported angle constraint could bind.

### P1-07 — Live source authentication is circular

**Evidence**

- `run_study2_prospective.py:344–362,435–438`
- `domains.py:135–145`
- `protocol_manifest_study2_v3.json:57–60`
- R6 `ArchiveSubspaceIS_R6_prebuild.md:196`

Live preparation computes the expected SHA-256 from the supplied local file itself. The subsequent loader verifies that same digest and later checks the bus count.

This establishes consistency after reservation. It does not independently establish that the supplied bytes originated from the registered official PGLib v23.07 release.

**Fix:** Bind preparation to an authenticated, immutable acquisition receipt containing the registered source identity, release, acquisition digest and authorization context. Verify this before scientific parsing.

### P1-08 — Forbidden asset isolation is incomplete at the import boundary

**Evidence**

- `study2/src/study2_is/__init__.py:49–54`
- `adaptive_cv.py:13–14,380`
- `src/archive_subspace_is/__init__.py:54–58`
- `src/archive_subspace_is/safety_certificates.py:29–30`
- `src/archive_subspace_is/benchmarks/kf49_nonlinear.py:23,109–144`

I confirmed in memory that importing Study 2 exposes the callable frozen KF49 development loader through `study2_is.safety_certificates.kf`.

The loader rejects sealed date windows but can open the shared historical ZIP. No Study 2 runner invocation of that loader was found.

Separately, `domains.py:138` contains a case300 filename denial check. This is not an observed case300 data access.

**Fix:** Isolate the required pure computational kernels and radial-law calculation from the legacy benchmark-loader import chain. Add an import-boundary test covering forbidden loader reachability without touching historical assets.

### P1-09 — A failed shard loses its previously completed task ledgers

**Evidence**

- `run_study2_prospective.py:439–456`
- `domains.py:308–309`
- R6 `ArchiveSubspaceIS_R6_prebuild.md:200`

The shard accumulates all results in memory before publishing:

```python
items = [run_item(k, archives[k[0]], grid, cfg) for k in keys]
```

If a later task raises an exception, previously completed task ledgers in that shard are lost. The failure receipt records the exception type and message without a complete task-progress ledger.

This matters especially because the reservation deliberately prevents ordinary result-dependent reruns.

**Fix:** Publish immutable per-task completion records or incremental call/failure ledgers. Record the failing task, replay, arm, policy and scenario index while retaining the single-shot prohibition.

---

## 4. Mathematical checks that passed

### P0-2 — LOAO, antithetic U-statistic and mixture

| Check | Result | Evidence |
|---|---|---|
| Independent pair IDs and intact antithetic groups | PASS | `loao_v3.py:32–54` |
| Strict exclusion of held-out task | PASS | `loao_v3.py:335–341` |
| Two equal 1,024-pair halves | PASS | `loao_v3.py:258–267` |
| Exact independent-pair \(D\) | PASS | `loao_v3.py:174–185` |
| Individual row squares in \(N_Q,N_P\) | PASS | `loao_v3.py:180–185` |
| Pooling before division | PASS | `loao_v3.py:241–255` |
| Opposite-half threshold and slope | PASS | `loao_v3.py:226–232,262–276` |
| Symmetric square-root pair masses, scale 1.15 | PASS | `loao_v3.py:19,74–90` |
| Twelve-task deterministic switching and fallback | PASS | `loao_v3.py:296–326,353–362` |
| Extreme-sign envelope excluded from selection | PASS | `loao_v3.py:213–223,277–289,350–360` |
| Exact full-space R/A mixture denominator | PASS | `loao_v3.py:93–118` |
| Selected-arm stream identity | PASS | `run_study2_prospective.py:225–235,276–279` |

The stabilized nominal numerator is algebraically correct:

\[
N_P=
\frac1{4G}\sum_j(h_{j,+}-h_{j,-})^2
+\operatorname{Var}_{G-1}(z_j)
=\overline{h^2}-D.
\]

The mixture samples the two defensive proposals with equal probability and weights every draw under the combined density. Its full-support construction establishes \(\mathbb E_Q[W]=1\).

### P0-3 — Adaptive CV and exact-null certification

**Passed.** `adaptive_cv.py:17–65,117–128,278–299,354–470`.

The implemented slope uses the opposite training fold, the weighted cap, the prescribed ridge stabilization and zero-slope handling. The final probability estimate remains unclipped. Raw, old-cap and adaptive estimates share integration rows.

The joint and decoupled routing rules match the locked grid and tie-breaking specification at `loao_v3.py:313–326`.

Independent recomputation at \(p=.02,\alpha=.10\) gives:

| Budget | \(n_0\) | \(h\) | \(F\) | \(R_{\mathrm{cv}}^{upper}\) |
|---:|---:|---:|---:|---:|
| 128 | 16 | 3 | 13.824344 | **1.196871** |
| 256 | 24 | 4 | 12.131246 | **1.118605** |
| 512 | 24 | 4 | 11.302275 | **1.062519** |

All satisfy the requested `<1.209` bound.

The stratified verifier correctly accounts for unsampled active mass, evaluates adaptive CV, and separately exercises forced activation and offline bypass. Its fitted-RU certificate applies specifically to the synthetic radial control law.

### P0-4 — Solver and Supply-120-NL numerical verification

The following independent checks passed.

| Check | Result |
|---|---|
| case57 nodal-angle LP cross-check, 128 shocks × six policies | Maximum discrepancy \(1.46\times10^{-11}\) |
| Supply independent epigraph LP, 23 shocks × six policies | Maximum discrepancy \(1.82\times10^{-12}\) |
| Supply shock matrix rank | 120 |
| Registered case57 calibration maximum residual | \(9.095\times10^{-13}\) MW |
| Unresolved case57 calibration classifications | 0 |

Relevant implementations are `domains.py:101–116,235–309,393–473,499–541,585–612`.

The Supply recourse formula has nondecreasing emergency and overtime slopes, complete recourse, independent threshold calibration and premium-free loss triggers.

Calibration, archive and target task seeds are separated. Bisection reuses identical shocks and checks row-level monotonicity at evaluated brackets. See `domains.py:615–686,714–765` and `run_study2_prospective.py:142–164,199–214`.

### P0-5 — Gaussian information-loss intervention

**Core construction passed.**

- SVD union basis and exact endpoint coefficients — `angle_sweep.py:9–32`.
- Separate paired auxiliary streams — `angle_sweep.py:35–55`.
- Thirty-two independent base tasks and seven matched angles — `run_study2_prospective.py:118–127,208–228`.
- Replay-zero features and later-replay labels — `angle_sweep.py:58–69`.
- One-class strata explicitly marked inconclusive — `angle_sweep.py:93–108`.
- Whole-task clustered concordance with half-credit ties — `angle_sweep.py:109–135`.

The outstanding problem is reference-label uncertainty under P1-03.

---

## 5. Sharding, HPC and reservation assessment

### Verified safeguards

| Mechanism | Assessment |
|---|---|
| Canonical serialization and digest validation | PASS — `run_study2_prospective.py:43–61` |
| Atomic no-clobber publication and fsync | Correct by inspection — `:64–81` |
| Exact task membership and shard validation | PASS — `:375–391` |
| Mini rehearsal excluded from qualification | PASS — `:303–341` |
| Reservation and repeated-stage guards | Correct by inspection — `:419–433` |

The in-memory one-shard and four-shard mini reductions produced identical summary digests:

`42844ddd9330a2aa409dcb938477b1ff3aeec3ad6cba9edf2a3e2489b724af6c`

Both rejected mini qualification, mismatched batches and altered shard digests.

### HPC workload

The registered plan contains **173 independent work items**.

Using the current implementation's accounting, excluding preparation and synthetic-null controls:

| Workload | Physical evaluations |
|---|---:|
| Full rehearsal | 28,646,848 |
| Full live run | 266,398,080 |
| Live OPF evaluations per shard with six shards | 15,980,480 |

Six-way sharding is balanced by nominal OPF evaluation count. Actual solver workloads can differ substantially by regime.

Two concrete scalability concerns remain:

- `domains.py:174–186,636–637` enumerates and sorts every branch pair for each shifted task, costing \(O(m^2\log m)\) time and \(O(m^2)\) memory. Cache the deterministic outage grid.
- `run_study2_prospective.py:20–21` limits BLAS/OpenMP threads, while `domains.py:263–265` leaves HiGHS threading unspecified. I observed the local process grow from **one to 16 native threads** after dispatch. Explicit HiGHS `threads=1` retained one thread. Pin solver threading before launching concurrent workers.

I found no evidence establishing an unavoidable six-node stall. Actual cluster throughput remains unverified.

### Executable custody before deployment

Git currently tracks only `study2/manifests/protocol_manifest_study2_v3.json` within Study 2. All seven executable files and the test file are untracked.

The digest routine covers the current executable files correctly, but the audited package is not reproducible from current Git HEAD alone. Freeze and commit the corrected executable package and its accepted digest before cluster deployment.

---

## 6. Release decision

| Audit area | Status |
|---|---|
| Historical digest preservation | PASS |
| Forbidden asset isolation | FIX REQUIRED |
| LOAO and antithetic-pair mathematics | PASS |
| Adaptive CV and exact-null formula | PASS |
| OPF and Supply calibration qualification | FIX REQUIRED |
| Gaussian rotation mathematics | PASS |
| Statistical inference and integrity coverage | FIX REQUIRED |
| Mini/smoke exclusion | PASS |
| Live asset authentication and incident custody | FIX REQUIRED |

**Final verdict: `FIX_REQUIRED`**

The two P0 findings independently justify holding qualification. Correct the inference and calibration defects first, retain the frozen Study 1 tree unchanged, and repeat the independent read-only audit before proceeding to cluster rehearsal or live acquisition.