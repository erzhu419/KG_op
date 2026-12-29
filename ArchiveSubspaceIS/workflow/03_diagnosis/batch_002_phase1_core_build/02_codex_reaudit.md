# Independent forensic re-audit — ArchiveSubspaceIS Phase 1

**Verdict — `needs_targeted_fix`**

All six original P0 blockers and all seven targeted P1 issues are resolved on Python 3.12. **The remaining P0 count is zero.** However, I reproduced one new runtime compatibility regression that prevents unconditional certification of the requested zero-regression milestone.

I found no evidence of estimator cheating, target-to-archive leakage, sealed-observation contamination, or changes to tracked files outside `ArchiveSubspaceIS/`.

## 1. Audit coverage

| Item | Verified result |
|---|---|
| Audited commit | `e994726d8da9515c162c40420a5f6dd161c76a29` |
| Previous audited commit | `e20da02b` |
| Protocol manifest | Version 2.0 |
| Direct pytest execution | 83 passed |
| Additional in-memory runner tests | 8 passed |
| Full archive fits | 3 domains, 49,152 observations each |
| Exact-null safety evaluation | 27 cells × 200 replays × 8 arms |
| Focused-probe validation | 16.8 million event-indicator comparisons |
| Files modified by this audit | **0** |

The eight filesystem-dependent tests were exercised using in-memory storage and simulated process launches. Actual distributed filesystem locking was outside this read-only verification.

## 2. P0 resolution matrix

| Issue | Status | Independent finding |
|---|---|---|
| P0-01 | **PASS** | Development guards reject confirmation overrides and unauthorized data |
| P0-02 | **PASS** | All fitted exact-null controls satisfy orthogonality and conditional independence |
| P0-03 | **PASS** | Direct pairwise harmonic VRF reproduces 1.8 |
| P0-04 | **PASS** | All three strict upper confidence limits enforced |
| P0-05 | **PASS** | Complete 15-arm R&S matrix and dominance checks |
| P0-06 | **PASS** | Correct centered variance ratio and separate zero-mass diagnostics |

### P0-01 — Unconditional sealed-data enforcement

**Locations:** `ieee_corrective_opf.py:99–121,470–472`, `kf49_nonlinear.py:67–90,101–129`.

Both loaders retain the Boolean parameter for compatibility but unconditionally reject `allow_sealed_confirmation=True`.

IEEE verification established that:

- Named and resolved `case300` paths are rejected before opening.
- Unrecognized content is rejected before decoding or parsing MATPOWER matrices.
- The development IEEE-118 SHA-256 matches the manifest exactly.
- The generic loader separately recognizes pinned IEEE-57. The IEEE-118 suite rejects it as a substitute.

KF49 verification established that:

- Both date endpoints must fall within the development window.
- Reversed date ranges are rejected.
- The official development calibration contains exactly **3,019 observations**, from January 4, 1999 through December 31, 2010.
- An instrumented reader confirmed the last requested official daily record was `20101231`.
- A synthetic missing-final-day stream stopped at the first subsequent date without parsing its return values.

**Qualification:** SHA-256 authentication reads the entire compressed ZIP container. The implementation establishes sealed-observation isolation at the CSV parsing and statistical-use level. Literal isolation from every compressed byte would require a separately authenticated development-only container.

### P0-02 — Realized fitted-subspace orthogonality

**Locations:** runner `171–184,256–289,317–325,593–600`, KF49 `330–354`, Supply80 `242–281`, IEEE `428–449`.

I independently reproduced the full archive fits using 12 archive tasks, 4,096 observations per task, and 400 Wishart calibration simulations.

| Domain | Fitted rank | Previous overlap | Current \(\lVert D_{\rm null}\widehat U\rVert_F\) | Result |
|---|---:|---:|---:|---|
| IEEE-118 | 3 | \(1.54\times10^{-16}\) | \(1.66\times10^{-16}\) | PASS |
| KF49 | 4 | 0.149547 | \(1.30\times10^{-16}\) | PASS |
| Supply80 | 5 | 0.693087 | \(3.79\times10^{-16}\) | PASS |

Every realized norm is comfortably below \(10^{-10}\). Preparation and worker reconstruction produced identical null directions.

The runner's built-in rejection guard checks maximum absolute overlap. I additionally checked the requested Frobenius norm independently.

#### Focused conditional-probability probes

Using 200,000 observations per fitted mode and orientation, with the protocol's focused radius and width, I obtained the following aggregated results for the nominal 1% control.

| Domain | Positive orientation | Negative orientation | Nominal |
|---|---:|---:|---:|
| IEEE-118 | 1.00767% | 1.00883% | 1.000% |
| KF49 | 1.00767% | 1.01650% | 1.000% |
| Supply80 | 0.99700% | 0.99090% | 1.000% |

The previous Supply80 distortion of **2.585% versus 1.000% has disappeared**.

Across all 84 mode, orientation and rarity combinations, every focused event indicator agreed with its paired nominal counterpart. The maximum absolute standardized deviation was 3.17 across the 84 comparisons.

All population-disjoint stress controls remain separately labeled empirical shifts.

| Domain | Empirical shifts | Incorrect exact-null labels |
|---|---:|---:|
| IEEE-118 | 12 | 0 |
| KF49 | 3 | 0 |
| Supply80 | 15 | 0 |

**P0-02 is resolved.**

### P0-03 — Exact pairwise equal-task harmonic VRF

**Location:** runner `637–665`.

The implementation directly evaluates

\[
H_{A:C}=
\left[
\frac1T\sum_t
\frac{\mathrm{MSE}_{A,t}}{\mathrm{MSE}_{C,t}}
\right]^{-1}.
\]

The original counterexample reproduced correctly.

| Quantity | Result |
|---|---:|
| MC task MSEs | `[1, 1]` |
| Primary task MSEs | `[1, 1]` |
| Archive CE task MSEs | `[1, 9]` |
| Pooled VRF against CE | 5.0 |
| Equal-task harmonic VRF against CE | **1.8** |

Introducing a zero CE denominator returned `None`. Introducing a zero MC denominator preserved the independently defined CE comparison at 1.8.

An additional **3,600 pairwise checks** using synthetic 36-task matrices passed. No selective task dropping was observed.

### P0-04 — Strict G5 upper-confidence-limit consistency

**Locations:** runner `627–634,690–711,785–789,863–867,917–923`.

Strict G5 now requires both:

\[
L_{\mathrm{CP},95\%}\geq0.95
\]

and

\[
U_{95\%}\bigl(\mathrm{MSE}/\mathrm{MSE}_{MC}\bigr)
\leq1.25
\]

for each of `p_raw`, `p_cv` and `cvar_99`.

I independently recomputed the exact binomial lower limits and paired bootstrap upper limits.

#### Previously reproduced false passes

| Statistic | IEEE-118 \(p=.020,\ B=256\) | Supply80 \(p=.010,\ B=512\) |
|---|---:|---:|
| Abstentions | 199/200 | 199/200 |
| CP lower 95% | 0.976502 | 0.976502 |
| Raw probability upper 95% | 1.180995 | 1.205780 |
| CV probability upper 95% | 1.180995 | 1.205780 |
| CVaR MSE ratio | 1.186989 | 1.210820 |
| **CVaR upper 95%** | **1.403173** | **1.352354** |
| Original point-estimate gate | PASS | PASS |
| **Strict v2 G5** | **FAIL** | **FAIL** |

The updated numerical limits differ from the historical audit because the archive modes, null construction and analytical truths have changed. Both historical false-pass scenarios now fail correctly.

#### Complete 27-cell safety result

The following table lists budgets that failed strict G5.

| Domain | \(p=.005\) | \(p=.010\) | \(p=.020\) |
|---|---|---|---|
| IEEE-118 | None | 128, 256 | 256, 512 |
| KF49 | None | 128 | 128, 256 |
| Supply80 | None | 128, 256, 512 | 128, 256 |

**15 cells passed and 12 failed.**

The implementation correctly exposes these failures. They are empirical safety outcomes and do not constitute additional implementation P0s. The sealed-confirmation promotion gate remains unmet.

### P0-05 — Complete R&S baseline matrix

**Locations:** runner `56–59,734–778,818–825,1006–1016`.

`RS_ARMS` contains all 14 required baseline entries plus `focused_G_C`.

All previously missing comparators are present.

- `cold_projected_ce_is`
- `naive_warm_is`
- `zerosim_proxy_best_is`
- `axis_aligned_tuned_rank`
- `unimodal_single`
- `unimodal_antipodal`

The matrix also includes `as_dis_sym0_nopilot`.

Independent negative tests established that:

- All 15 missing-member cases prevented a passing G4.
- All 42 comparator-specific failure cases prevented a passing G4, covering insufficient regret improvement, tied PCS and zero comparator regret.

The required \(1.5\times\) regret improvement and strictly higher exact PCS are enforced against the entire comparator family.

### P0-06 — Variance ratio and target zero mass

**Locations:** `gates_and_estimators.py:331–337,400–404`, runner `712–723`.

The corrected variance ratio is

\[
\frac{M_2-p^2}{p(1-p)}.
\]

Independent nominal-proposal reproduction yielded:

| Diagnostic | Value |
|---|---:|
| \(p\) | 0.25 |
| \(E_P[W\mid E]\) | 1.0 |
| Raw second moment \(M_2\) | 0.25 |
| **Variance ratio** | **1.0** |

For an independent weighted example, the reported proposal zero mass was 0.50, while both the weighted target zero mass and probability-complement estimate were 0.75.

The scorecard also appropriately flags the lack of full support for undefended IEEE OMC and retains separate oracle zero-mass reporting.

## 3. Seven high-impact P1 issues

| Issue | Status | Evidence |
|---|---|---|
| P1-01 | **PASS** | Physical R&S ledger, allocation and separate wall time |
| P1-02 | **PASS** | Paired Student-t intervals for all three decision metrics |
| P1-03 | **PASS** | Analytical or deterministic quadrature truths for all nine controls |
| P1-06 | **PASS** | Sign and orthogonal-basis invariance |
| P1-07 | **PASS** | Zero KF49 archive-target sign overlap |
| P1-08 | **PASS** | Content-based provenance and smoke-only fixture restriction |
| P1-09 | **PASS** | Single-thread HiGHS and deterministic replay reconstruction |

### P1-01/02 — R&S accounting and inference

At \(B=256\), direct instrumentation of the primary method reproduced:

| Component | Calls |
|---|---:|
| Shared scalar pilot | 24 |
| Scalar integration | 232 |
| Six-policy integration | 1,392 |
| Physical R&S including shared pilot | **1,416** |
| Allocated R&S allowance | **1,536** |
| Joint scalar and ordinary policy execution | **1,648** |

Policy evaluation time is separately accumulated in `rs_wall_sec`.

I independently reproduced **1,260 paired Student-t intervals** across the two decision regimes, 15 arms, 14 comparators and three outcomes.

The intervals correctly use task means of paired replay differences. They remain pointwise intervals. The convenience field referencing the empirically selected best comparator should be interpreted descriptively.

### P1-03 — Analytical exact-null CVaR

| Domain | \(p=.005\) | \(p=.010\) | \(p=.020\) |
|---|---:|---:|---:|
| IEEE-118 | **60.000000** | 120.000000 | 133.862944 |
| KF49 | 1.042139 | 2.333670 | 3.873089 |
| Supply80 | 4.112163 | 8.338101 | 9.026663 |

I reproduced the original IEEE finite-bank estimate of **54.283492**. The runner now stores it separately and uses the analytical truth of **60.0** with zero finite-bank standard error.

Increasing the KF49 and Supply80 quadrature orders changed the CVaR results by at most \(3.66\times10^{-13}\).

### P1-06 — Mode-fitting invariance

**Location:** `subspace.py:240–316`.

The revised antipodal clustering resolves the coordinate-pivot instability.

Independent checks across 1,040 basis changes, including sign reversals, arbitrary orthogonal rotations, the original counterexample and right-angle ties, preserved fitted masses. The maximum observed physical-center coordinate discrepancy was \(5.50\times10^{-15}\).

### P1-07 — KF49 sign disjointness

The archive uses even-parity sign configurations. Targets use odd parity.

| Property | Result |
|---|---:|
| Archive tasks | 12 |
| Target tasks | 12 |
| Unique archive configurations | 8 |
| Unique target configurations | 8 |
| **Cross-split intersection** | **0** |

Within-split repetition remains because each parity class contains eight configurations. Unseen-event claims should reflect that distinction.

### P1-08 — Provenance and fixture enforcement

The runner includes SHA-256 fingerprints for all nine relevant Python source files, the protocol manifest and each prepared NPZ bank.

Independent stale-content tests rejected changes to source, manifest, prepared NPZ, shard provenance and summary provenance.

All four CLI stages reject `--use-kf49-fixture` outside `--smoke`.

### P1-09 — Solver threads and sharding

Both IEEE LP solver calls explicitly pass `threads=1` to HiGHS.

Instrumentation under Python 3.12 observed one process thread following 120 day-ahead and 12,804 corrective solver calls.

One-shard execution and three reverse-ordered shards produced identical canonical replay data and summaries after excluding partition-dependent configuration and batch identity, using a deterministic clock. Actual elapsed-time measurements naturally vary.

## 4. Remaining findings

### P1-10 — New Python runtime compatibility regression

**Locations:** runner `159–161`, `kf49_nonlinear.py:124–129`.

The new provenance implementation uses `hashlib.file_digest`, which is unavailable in this workspace's default Python 3.10.12 interpreter.

I reproduced the failure directly:

```text
AttributeError: module 'hashlib' has no attribute 'file_digest'
```

A controlled comparison against the previous audited commit confirmed the regression.

| Execution under default Python 3.10 | `e20da02b` | `e994726d` |
|---|---|---|
| Ordinary preparation startup | Reached preparation | FAIL |
| Smoke preparation startup | Reached preparation | FAIL |
| IEEE-only preparation startup | Reached preparation | FAIL |
| Official KF49 development loading | 3,019 rows | FAIL |

Python 3.12 successfully executed the audited implementation.

**Recommended targeted correction:** provide a streaming SHA-256 compatibility helper or explicitly establish and enforce a Python 3.11+ execution environment. Preserve the new content-verification guarantees.

This is an operational P1 regression. It does not invalidate the statistical corrections verified under Python 3.12.

### Previously acknowledged non-blocking caveats

| ID | Remaining observation |
|---|---|
| P1-04 | IEEE off-trigger balance remains imperfect. I reproduced 2,984.925 MW demand against 2,985.925 MW minimum generation, with maximum raw utilization 0.876812 and zero loss. |
| P1-05 | SSIS remains a pilot-calibrated quadratic transformation variant. Manuscript and comparator descriptions should identify the implemented variant explicitly. |
| P2-01 | M2 still independently partitions shared global IDs across tasks. The default study uses disjoint archive draws. |
| P2-02 | Defensive naive warm IS and rotated static DIS retain equivalent proposals under matched seeds. |

None of these findings warrants escalation to P0 under the present implementation and study configuration.

## 5. Isolation and repository hygiene

| Check | Result |
|---|---|
| Frozen sibling tree at `62310b4b` | PASS |
| Frozen sibling tree at audited HEAD | PASS |
| Tracked changes outside `ArchiveSubspaceIS/` | **0** |
| Staged changes outside `ArchiveSubspaceIS/` | **0** |
| Untracked or ignored additions outside project | **0 detected** |
| Stray parent or sibling `.pytest_cache` | **0 detected** |
| Audit-generated files | **0** |

Both frozen-tree checks returned exactly:

```text
4c433236fa766b60d63370aa56afa02a8ca8219b
```

The previous P2-03 parent-cache finding is resolved.

The pre-existing workflow state modifications and empty re-audit output file remain confined to `ArchiveSubspaceIS/`. I did not modify them.

## 6. Final determination

**The Phase 1 statistical implementation has cleared all six original P0 blockers and all seven specifically targeted P1 issues.**

The zero-regression requirement remains unmet because of the independently reproduced Python 3.10 compatibility regression. The corrected safety scorecard also honestly reports 12 failing strict G5 cells, so sealed confirmation must remain on hold.

A narrowly scoped runtime compatibility correction is sufficient for the remaining implementation regression. No change in research direction is proposed.

```text
P0_COUNT: 0
P1_COUNT: 3
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: needs_targeted_fix
```