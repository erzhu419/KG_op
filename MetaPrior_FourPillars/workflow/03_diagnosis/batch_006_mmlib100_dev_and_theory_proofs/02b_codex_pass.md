# Round-6 independent re-audit

**HOLD deployment to `node001–node006`.** Two original P0 findings remain open. I found no additional independent P0 regression.

Audited HEAD `b8f0e188` against parent `980efed9`, including the original audit ledger, commit diff and all modified source and test files. The audit remained read-only.

## Verification ledger

Source paths are relative to `src/metaprior_mmlib/`. `summary.py` denotes `scripts/summarize_mmlib_dev.py`, and `runner.py` denotes `scripts/run_mmlib_dev_gate.py`.

| ID | Status | Independent verification and line citations |
|---|---|---|
| P0-01 | ✅ PASS | Same indexed objective retried under exclusion cuts, including the 401-variable CP model. Full `J10011_1.mm` pool reproduced 2,048 distinct assignments, **CP 28, nominal 38, menu rank 2/64**, cutoff 51. `feasible_pool.py:83–85,168–174,188–222,237–242` |
| P0-02 | ✅ PASS | Signed averaging precedes group RMS and MAD. Reproduced group order `[1,0]`, signed `[.1,0]`, activity `[.01,0]`. `categorical_transfer.py:214–229` |
| P0-03 | ✅ PASS | Independent `dev_penalty_tune` namespace covers permutations and scenario draws. Verified 10,752 separately accounted tuning calls per full template. `dev_gate.py:216–225,255–275` |
| P0-04 | ❌ OPEN | Shared locked p95, randomized order, archive fitting, calibration, ranking and both fallbacks work. Primary-specific feature and whitening/kernel construction remain outside the clock. `dev_gate.py:206–214,335–393,471` |
| P0-05 | ❌ OPEN | Fast, smoke, zero-D, ordinary one-call, one-truth, missing-template, mixed-backend and stale-digest cases rejected. **Matching dirty provenance and impossible timed fallbacks still clear both joint flags.** `summary.py:105–116,193–236,256,492` |
| P1-01 | ✅ PASS | Frozen zero-mean diagonal second-moment comparator restored. Differential prediction test passed. `categorical_transfer.py:417–425,469–473` |
| P1-02 | ✅ PASS | Cross-block uncertainty zeroed after joint EM. Frozen primary and calibrated predictions matched. `categorical_transfer.py:352–377,455–468` |
| P1-03 | ✅ PASS | Schema v2, implementation and library provenance, checksums, feasibility validation and deterministic schedule recomputation verified. `feasible_pool.py:20–57,225–266`, `categorical_transfer.py:131–167` |
| P1-04 | ⚠️ PARTIAL | Class-weight-preserving component bootstrap and both power models verified. Adequate power remains advisory in the clearance decision. `summary.py:301–337,354–363,391–407,492` |
| P1-05 | ✅ PASS | Independent `oracle_selection_panel` selects before truth panels A/B open. `dev_gate.py:430–442` |
| P1-06 | ✅ PASS* | Backend, compiler, CPU and numerical-library metadata recorded. Default development execution requires C. `scheduler.py:85–99`, `runner.py:65–78`, `summary.py:211–224` |
| P1-07 | ✅ PASS | Cross-fitted ES pseudo-response objective and quantile-misspecification limitation explicitly documented. `controls.py:215–228`, `summary.py:34–38,573–577` |
| P2-01 | ✅ PASS | Innovation independence, invariant-observation restriction and contrast-only adaptive histories specified. `docs/theory_proofs_v1.md:35,153,585` |
| P2-02 | ✅ PASS | Leftover calls require ex ante assignment independent of menu difficulty. `docs/theory_proofs_v1.md:626` |
| P2-03 | ⚠️ PARTIAL | Requested tie returns **integer 3**, independently confirmed at 200 digits. A new extreme weak-signal regression remains. `theory_ext.py:55–84,122–126` |
| P2-04 | ⚠️ PARTIAL | Scaled root reproduced **−5.00000000000003e−41**. Extreme common shifts passed on ordinary inputs. An additional finite-input overflow remains. `theory_ext.py:228–247,328–336` |
| P2-05 | ✅ PASS | Empirical crossing, nonmonotonicity and delayed-menu information constraint correctly distinguished. `summary.py:39–49,486–499,674–686` |
| P2-06 | ✅ PASS | Four requested additions present, **14 total rows**. `docs/theory_proofs_v1.md:670–683` |
| P2-07 | ✅ PASS | Requested regression categories covered, including duplicate CP, cancellation, frozen controls, malformed summaries, adaptive affinity and priced endpoints. `tests/test_mmlib_dev.py:486–721`, `tests/test_mmlib_summary.py:83–157`, `tests/test_theory_proofs.py:156–160,342–405,428–464` |

## Remaining deployment blockers

### P0-04 — Incomplete wall-time accounting

The decision memo permits separate reporting of **common preprocessing** (`Paper4_Phase05_Decision.md:298`). The direct race uses neither the regression features nor the categorical design and cold Gram matrix.

Both are constructed before primary timing begins. Even loading the validated whitening cache and reconstructing the design took **1.26–2.25 seconds** in my probes. The existing single-template full-grid calibration cap was 2.102 seconds.

Under the requested setup-inclusive accounting, these primary-specific costs must enter both calibration and timed comparison.

### P0-05 — Reproduced false joint clearance

Using the complete 150-template synthetic fixture in `tests/test_mmlib_summary.py:23–80`, I independently reproduced the following results.

| Injected defect | Eligible | Passed |
|---|---|---|
| Current checkout and every shard report `git_dirty=True` | **True** | **True** |
| Clean provenance, one-call `TimedPrimary` nominal fallback before deadline | **True** | **True** |
| All 1,350 timed comparisons choose identical actions while retaining nonzero race contrasts | **True** | **True** |

The last case reported Gate 14's conservative difference as **−0.039606**, despite identical choices requiring exactly zero under `controls.py:34–37`.

The validator needs an explicit clean-provenance requirement, reachable fallback call counts, deadline consistency and identical-choice contrast validation.

## Additional numerical findings

- **P2-03:** `fixed_signal_optimum(6e-50, [2,3])` returns 2 at HEAD. The parent and a 200-digit reference return 3. The fixed 100-digit fallback loses precision near unity.
- **P2-04:** `location_cancellation_check(0., 1419.5, [1e-308], 1e4)` returns infinity despite a finite unshifted score of approximately 1.73984.

Both are numerical edge defects, below P0 severity.

## Hard safety and execution checks

| Check | Result |
|---|---|
| Frozen producer diff `0665d06e..HEAD` | ✅ Empty |
| Frozen producer staged and unstaged changes | ✅ Empty |
| `source_digest()` | ✅ Exact match |
| Confirmation manifest guard, CLI selection and Study construction | ✅ **390/390 refused** |
| Confirmation outcomes accessed or generated | ✅ **Zero** |
| Independent C/Python makespan comparisons | ✅ 1,200/1,200 identical |
| Changed-module regression tests | ✅ 94/94 passed, including eight with in-memory filesystem emulation |
| Additional independent P0 regressions | None identified |

Verified frozen digest:

```text
320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972
```

The broader read-only pytest run passed 219 tests. Eight additional filesystem-dependent tests passed using in-memory storage and simulated locks. The remaining 51 filesystem-dependent tests and actual cluster NFS cold-start contention remain independently unverified. No repository files were modified.

**Release recommendation — retain the confirmation seal and resolve P0-04 and P0-05 before deployment.**

VERDICT: FAIL (P0=2)