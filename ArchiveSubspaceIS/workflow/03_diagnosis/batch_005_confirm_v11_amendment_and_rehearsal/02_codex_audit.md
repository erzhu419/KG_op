# Independent forensic audit — `confirm_v1.1`

**VERDICT — NEEDS_FIX**

The real v2.2 evidence verification **passed**. The amended statistical scorecards substantially implement the Round 4 ruling. However, I found release-eligibility and single-shot custody defects that should be resolved before the qualifying cluster rehearsal.

The most consequential finding is reproducible. An in-memory synthetic reduction with **all six `z_L` values equal to 27.495** and a **shift replay weight-identity residual of 0.20** still produced both `dry_run_dev_passed=True` and `rehearsal_eligible_for_live_unlock=True`.

## Audit evidence

All inspections were read-only. No files were edited, no cluster jobs were launched, and neither `case300` nor KF49 return data were accessed.

Line references below use these abbreviations.

| Reference | File |
|---|---|
| M | `protocol_manifest_confirm_v1_1.json` |
| M0 | `protocol_manifest_confirm_v1.json` |
| R4 | `ArchiveSubspaceIS_R4_delta.md` |
| D | `confirmation_domains.py` |
| R | `run_sealed_confirmation.py` |
| T | `test_confirmation_protocol.py` |
| DEV | `run_phase2_dev_study.py` |
| V22 | `run_phase2_v22_study.py` |

### Real v2.2 verification — PASS

I executed the requested read-only Python check with bytecode generation disabled and an additional audit hook rejecting filesystem writes and protected input access.

```python
receipt = verify_confirmation_unlock(
    Path("results/phase2_dev_v22/phase2_v22_summary.json"),
    Path("results/phase2_dev_v22/frozen_transfer_predictor_v22.json"),
    require_live_release=False,
)
```

| Verification | Actual result |
|---|---|
| `receipt["verified"]` | `True` |
| `receipt["live"]` | `False` |
| Entire recomputed promotion scorecard equals stored scorecard | `True` |
| Recomputed `all_passed is False` | `True` |
| G1 / G2 / G3 / G4 / G5 | FAIL / FAIL / PASS / PASS / FAIL |
| Original v1.0 manifest unchanged | PASS |
| All three registered Round 4 artifacts | PASS |
| Entire V22 script unchanged against `b7c90df1` | PASS |
| `MetaPrior_FourPillars/` diff against `b7c90df1` | Zero |
| `MetaPrior_FourPillars/` Git tree | `4c433236fa766b60d63370aa56afa02a8ca8219b` |

All registered SHA-256 values matched their complete 64-character digests.

| Artifact | Verified SHA-256 prefix |
|---|---|
| Amended manifest | `21838f9ef7257299` |
| Original manifest | `3173c7f2b582980a` |
| Round 4 dossier | `2cd60bad17319fe3` |
| Round 4 web diagnosis | `120e9bef8b173c0c` |
| Round 4 delta | `5217c8bb21156d07` |
| v2.2 summary | `a0b8b530c73d9c5e` |
| Frozen predictor | `3f00c15a4a57bf5d` |
| v2.2 source code | `1b7fd67c690b9f9c` |
| v2.2 manifest | `bb457d5aed1a7652` |

The implementation authenticates the evidence and recomputes the entire original scorecard at D:101–114, 175–266 and 343–356. V22:247–259 remains unchanged.

---

# P0 — Release-blocking findings

## P0-1 — Rehearsal ignores the eight-block RU acceptance conditions

**References:** R4:85,108 · R:581–607, 633–651, 1146–1171

The live scorecards correctly check:

- Zero replay-level RU violations.
- `z_L <= 2.0`.
- `z_U >= -2.0`.
- Defined bracket statistics.

The rehearsal gate at R:1150 checks only:

```python
replay_bracket=all(
    c["replay_violations"] == 0 for c in cells.values()
)
```

The eight-block bounds are omitted.

My synthetic reduction reproduced the following outcome.

| Diagnostic | Result |
|---|---:|
| All six `z_L` | 27.495454 |
| Replay violations | 0 |
| `rehearsal_checks.replay_bracket` | `True` |
| `dry_run_dev_passed` | `True` |
| `rehearsal_eligible_for_live_unlock` | `True` |

This directly conflicts with R4:108.

**Required fix:** Require finite, passing eight-block bracket statistics for every rehearsal cell. Preserve the distinction between rehearsal integrity and scientific superiority.

## P0-2 — Live eligibility accepts a rehearsal report without actual scientific evidence

**References:** D:269–325 · T:658–689, 794–817 · R4:107–108

`rehearsal_eligible()` validates configuration fragments, input identifiers, reported Boolean checks, and endpoint names.

It does not independently establish the presence and consistency of:

- Six actual integrity cells.
- Eighteen distinct exact-null controls.
- Complete shift and predictor observations.
- Actual IEEE leakage diagnostics.
- Prepared-bank digests, batch identity and complete shard provenance.
- Both internally consistent scientific scorecards.

The existing fixture at T:663–681 constructs each endpoint using only:

```python
{"passed": False}
```

T:689 explicitly accepts that report as eligible.

The SHA-256 of the rehearsal document is subsequently recorded, but the initial eligibility decision has already trusted its reported assertions.

**Required fix:** Recompute the mandatory rehearsal checks from authenticated evidence and validate the complete expected design before issuing release eligibility.

## P0-3 — The mandatory weight identity excludes shift and exact-null replays

**References:** M:143 · R4:101 · R:447–465, 544–555, 581–600, 1123–1142, 1153 · `ArchiveSubspaceIS_R4_probe.py`:144–160

Every arm records `mean_weight`, but `integrity()` selects only `PRIMARY`, and reduction calls it only for aligned tasks.

Consequently, the following identity is missing from the shift and exact-null panels:

\[
\widehat p_{\rm raw}+\widehat P_{\rm IS}(L=0)=\overline W.
\]

The underlying IEEE, KF49 and exact-null tasks have `gamma=0`.

I independently verified that a finite shift replay with an identity residual of **0.20** passes shard validation and leaves the rehearsal identity flag `True`.

The Round 4 probe explicitly checks this identity on the adverse N−2 shift.

**Required fix:** Validate the identity on every applicable scalar replay, including shift and exact-null tasks. Publish maximum residuals and weight drift by domain, group and budget.

## P0-4 — The amended release build is not yet independently pinned

**References:** R4:107 · D:122–129, 306–325 · R:181–198

The current working tree contains three uncommitted modifications:

- `scripts/run_sealed_confirmation.py`
- `src/archive_subspace_is/benchmarks/confirmation_domains.py`
- `tests/test_confirmation_protocol.py`

Current HEAD is `879fda3b0b931c833d4b369a6b7b05454892ab70`.

The committed version of `confirmation_domains.py` at that HEAD still selects the **v1.0** manifest.

The audited working-tree confirmation source digest is:

```text
5825a965748d8b1c155a0a992ec408f0783e76f94ccaf3712b94064c83b750db
```

The implementation compares rehearsal and live code digests, which is useful. An independent pre-rehearsal pin for this amended analysis build is absent from the inspected release artifacts.

**Required fix:** Freeze the corrected implementation in a recorded release commit and publish its confirmation source digest before the qualifying rehearsal. Verify the same build on all six nodes.

## P0-5 — The shared reservation is cooperative, without durable tamper-proof custody

**References:** M:46–49 · M0:20–23 · D:328–368 · R:1179–1222, 1235–1294 · DEV:164–182

The runner correctly implements several protections:

- A common reservation filename across both protocol versions.
- Exclusive registry locking.
- Configuration, evidence and seed binding.
- Pending and finished stages.
- Rejection of existing `completed` and `failed_terminal` records.
- Per-output locking for duplicate workers.

However, the registry is a mutable JSON file relative to the checkout. Its existence and current contents are the sole persistent authority for single-shot consumption.

There is no independent durable record protecting its state history, completed-stage digests or incident history. Atomic publication also lacks explicit file and directory durability synchronization.

Consequently, the code cannot establish tamper-proof single use across independent checkouts, registry loss or storage rollback.

**Required fix:** Establish one independently protected reservation authority shared by every worker and both protocol versions. Preserve durable stage history and verify shared-filesystem locking semantics before release.

## P0-6 — Interrupted publication can finalize an unverified scientific result

**References:** R:1247–1294, 1297–1331, 1357–1381 · T:910–913, 961–969

A stage can publish its output before the reservation records its digest.

On a reduction retry, an existing summary receives only two substantive checks at R:1373–1377:

- Matching batch identity.
- Matching shard SHA-256 mapping.

The runner does not verify the existing scientific scorecards or recompute their contents before recording the summary's current digest and marking the reservation `completed`.

The interruption test exercises this publication window using an unchanged summary. It does not establish scientific-result integrity during recovery.

Related inconsistencies exist because shards are parsed and hashed in separate passes, while prepared banks are hashed and subsequently reopened.

**Required fix:** Bind the exact published bytes to durable stage evidence. Recovery must authenticate previously published results or deterministically verify them from the frozen inputs.

## P0-7 — Infrastructure retry eligibility exceeds the registered policy

**References:** M:49 · R:63–72, 105–108, 1273–1285 · D:90–91, 187–188 · T:858–874, 896–899

The manifest limits retries to documented scheduler or node crashes.

The implementation additionally recognizes broad infrastructure descriptions and classifies `KeyboardInterrupt`, `MemoryError`, and most `OSError` exceptions as retryable.

I confirmed in memory that `_validate_incident("network timeout")` succeeds.

Conversely, some evidence-reading infrastructure errors are converted into `PermissionError`, which the stage handler treats as terminal.

**Required fix:** Align exception classification and incident validation with the registered retry policy. Preserve evidence distinguishing an infrastructure interruption from a deterministic scientific or implementation failure.

---

# P1 — Important hardening and operational findings

## P1-1 — The proposed rehearsal flags alone can waste the entire cluster run

**References:** R:128–137, 994–996, 1068–1078, 1152–1171

`--dry-run-dev --rehearsal` without a frozen predictor is accepted.

Preparation, simulation and reduction can proceed before predictor completeness makes the rehearsal ineligible.

The required additional argument is:

```text
--frozen-predictor results/phase2_dev_v22/frozen_transfer_predictor_v22.json
```

It must be consistent across stages. A qualifying rehearsal should authenticate this predictor before expensive computation begins.

## P1-2 — Registered streams are separated, but internal fitting seeds remain shared

**References:** M:111–120 · R:158–204, 259–287, 314, 399, 475–485, 791, 854, 914, 1031 · D:539, 690

I independently enumerated the scheduled seed sequences.

| Stream enumeration | Result |
|---|---:|
| Rehearsal entries | 2,640 |
| Live entries | 24,528 |
| Cross-mode generated-state matches | **0** |

Archive sampling, Wishart calibration, oracle simulation, replay, policy tie-breaking and bootstrap roots are properly separated between rehearsal and live execution.

Two qualifications remain:

- `subspace.py`:292–326 and `baselines.py`:450,472,494 retain fixed seed `0` for internal archive clustering and axis fitting.
- D:539 and 690 independently spawn both domain suites from the same suite seed. Three child-sequence states coincide between domains within each execution mode.

The fixed fitting seeds are part of the frozen algorithm. Document their scope explicitly and preserve the registered live estimator.

## P1-3 — Signed pilot history validation does not establish internal consistency

**References:** R:515–528, 737–743, 1003–1017 · `gates_and_estimators.py`:115–123, 166–216, 229–241 · T:1219–1231

The validator checks dimensions, finite masses, total hits, abstention and unit-sum weights.

It does not verify actual per-sign exposures, reconstruct the signed proposal from the counts, or cross-check predictor features against the recorded history.

An in-memory test accepted 16 positive-sign hits for a one-mode, 16-probe pilot whose deterministic exposure allocation is eight probes per sign.

**Required hardening:** Reconstruct and compare the signed mass vector and pilot features using the existing frozen formulas. This requires no additional simulator calls.

## P1-4 — Malformed evidence can still terminate scorecard serialization

**References:** R:610–651, 884–903, 1068–1098 · T:1307–1326, 1375–1421

Missing z metrics, missing cells, `None` and nonfinite z values are handled correctly in the tested cases.

However, I reproduced `KeyError` when either `replay_violations` or `weight_identity_passed` is missing.

Additional completeness weaknesses include:

- Exact-null acceptance checks the count of 18 without independently establishing every expected control identity.
- `_predictors_complete()` accepts internally matching confusion counts for only two tasks per budget, without requiring prediction records. T:1323–1325 demonstrates this.
- The full design requires **45 tasks per budget and 135 pooled observations**.

Malformed evidence should produce a clearly identified, serializable failure wherever scientific reporting remains possible.

## P1-5 — Predictor uncertainty separates paired IEEE operating days

**References:** D:541–565 · R:976–991, 1021–1054 · V22:1356–1379 · R4:110

The bootstrap correctly keeps all three budgets together for each task.

However, IEEE aligned days and their corresponding N−2 outages share demand and generator-cost draws. The confirmation bootstrap treats them as separate clusters.

V22 previously grouped corresponding operating days together for predictor validation.

This affects interpretation of the uncertainty intervals. A paired-day sensitivity analysis would quantify the dependence. The output should also identify partial-overlap prediction errors explicitly alongside the existing per-group confusion counts.

## P1-6 — Repeated bank authentication creates substantial shared-filesystem traffic

**References:** M:73–108 · R:297–362, 494–508, 1297–1317 · `subspace.py`:71–100

The prepared banks use uncompressed `np.savez`.

### Live bank sizes

| Component | IEEE-300 | KF49 |
|---|---:|---:|
| Six-policy cost arrays | 13.44 MB | 192.00 MB |
| Scalar loss arrays | 3.84 MB | 7.68 MB |
| Hit projections and losses | 0–34.56 MB | None |
| Archive tail rows, upper bound | 3.76 MB | 0.965 MB |
| Additional arrays and headers | Grid and fitted model | Covariance and fitted model |

IEEE hit storage is exactly \(8H(k+1)\) bytes for \(H\) total nominal hits across the 24 scalar banks, with \(H\le480000\) and \(k\le8\).

The approximate resulting sizes are **17.28–55.60 MB plus grid/model overhead** and **199.68–200.65 MB plus matrix/model overhead**, respectively.

Every worker hashes both banks before dispatch, including workers without tasks in one domain.

| Workers | Minimum logical bank reads | Including live v2.2 summary reads |
|---:|---:|---:|
| 48 | 9.70 GiB | 10.99 GiB |
| 64 | 12.93 GiB | 14.65 GiB |
| 96 | 19.40 GiB | 21.97 GiB |

Actual NFS traffic depends on caching and node placement.

The leakage routine's two main weight matrices require at most **25.6 MB combined** per IEEE task-budget calculation. I found no deterministic OOM from these matrices.

## P1-7 — Workload imbalance and reconstruction differences can dominate cluster execution

**References:** R:365–375, 438–508, 1328, 1351 · V22:107–108, 878–890 · `ieee_corrective_opf.py`:44–49, 207–239, 418–438

The complete plan contains **97 tasks**, comprising 29 IEEE and 68 KF49 tasks.

I validated the partitioning and shard-reading logic using synthetic in-memory shard documents.

| Shards | Both domains | IEEE only | KF49 only | Completely empty |
|---:|---:|---:|---:|---:|
| 48 | 29 | 0 | 19 | 0 |
| 64 | 29 | 0 | 35 | 0 |
| 96 | 1 | 28 | 67 | 0 |
| 98 | 0 | 29 | 68 | 1 |

All four configurations reconstructed exactly 97 distinct tasks. Empty-domain workers and completely empty shards are handled correctly.

The operational risks are elsewhere:

- Preparation is serial.
- Each of the 12 heavy IEEE aligned tasks is indivisible and contains **1,218,560 scalar simulation rows**, plus policy evaluations.
- The axis and unimodal comparator fits are repeatedly recomputed.
- Workers reconstruct the physical grid and compare an exact floating-point correlation digest. Different numerical environments can produce last-bit discrepancies and terminal errors.

The previous 96-shard v2.2 execution used replay-block partitioning. Its reported runtime is insufficient to predict this confirmation runner's wall time.

Cluster RAM, NFS throughput and actual corrective LP frequency remain unmeasured.

---

# P2 — Minor findings

## P2-1 — Holm equality convention

**References:** R:610–630 · T:1407–1421

The Holm implementation uses:

```python
rejected = adjusted < report["alpha"]
```

The conventional inclusive rejection boundary is `<=`.

I reproduced adjusted p-values of exactly `0.05` being classified as unrejected. The cumulative maximum and tied-p-value handling otherwise work correctly.

## P2-2 — Rank-zero diagnostic semantics need clarification

**References:** `gates_and_estimators.py`:229–241, 274–296 · DEV:574–582 · R:1003–1017 · T:1439–1465

At rank zero, the estimator spends the scheduled pilot budget and abstains. Its effective proposal-arm hit count is zero even if the nominal pilot contains positive simulator losses.

This preserves the frozen implementation, but the reported `pilot_hit_rate` should be described as the effective gate feature when rank is zero.

---

# Statistical and diagnostic verification

The following results summarize the portions that passed inspection, subject to the findings above.

| Component | Audit result | References |
|---|---|---|
| **C1 Holm** | Correct 18-test family, two-sided normal probabilities, step-down cumulative maximum, ties and invalid-family rejection, subject to P2-1 | R:610–651 |
| **C1 original** | Preserves unadjusted `abs(z) <= 2.58` | R:647–651, DEV:1043–1044 |
| **C1 RU** | Correct replay tolerance and opposite eight-block reference bounds on the scored aligned primary cells | R:567–607 |
| **C2 amended** | Four separate MC/CE domain bounds, equal-domain symmetric bound, IEEE CVaR OMC threshold | R:789–826 |
| **C2 original** | Additionally requires IEEE `p_cv >= 2.0×` against OMC | R:1083–1085 |
| **C3** | Six matched-axis harmonic VRF checks with inclusive `>= 2.0` thresholds | R:217–241, 819–827 |
| **C4 IEEE** | Paired task-level two-sided 95% regret intervals against MC and OMC | R:831–881 |
| **C4 KF49** | Balanced 48-task design, structural OMC margin, both one-sided TOST bounds, pair-intersection reporting | R:270–276, 870–881 |
| **C5 nulls** | CP-LCL95, orthogonality, analytical and stratified strict bounds, common-noise pilot invariance | R:393–435, 884–910 |
| **C5 shifts** | Fixed-task paired 20,000-draw bootstrap, correct safety and benefit conjunction | R:913–949 |
| **C5 dual cards** | Correct 12 binding versus 18 original shift metrics, with six secondary IEEE probability flags and task-level values | R:1087–1108 |
| **Predictors** | Frozen normalization and coefficients, replay-zero features, subsequent CVaR labels, no refitting | R:994–1018 |

**Historical C4 discrepancy:** The previous executable at `b7c90df1`, lines 686 and 692, used MC regret as the TOST margin reference. The amended implementation correctly uses structural OMC regret for both cards, consistent with R4:88 and M0:114. The parallel original card therefore preserves the written scientific rule rather than that historical implementation error.

### Replay and leakage verification

**References:** R:447–465, 697–757 · DEV:585–615 · `ArchiveSubspaceIS_R4_probe.py`:78–131

I executed **192 additional synthetic replay comparisons** across all three budgets, ranks 0, 1, 4 and 8, and both aligned and shift capture paths.

| Check | Result |
|---|---|
| Integration draw bytes | Identical |
| Integration weight bytes | Identical |
| Every field in `DEV.REPLAY_FIELDS` | Identical |
| Simulator call ledger | Identical |
| Additional simulator evaluations | Zero |
| Additional RNG consumption | Zero observed |

Wall-clock timing naturally differs.

Nine additional mixed-activation synthetic cases passed independent density-space comparisons for:

`m`, `raw_plugin`, `W_low`, `share_low`, `frac_W_gt_9`, `frac_W_gt_9_low`, `share_small`, `hinge_second_moment_ratio`, and `delta_eps`.

The leakage calculation normalizes proposal masses consistently with the actual integration sampler. Machine-roundoff differences from the standalone probe remain possible.

### Degenerate cases and JSON serialization

| Condition | Verified behavior |
|---|---|
| `n_hits == 0` | Undefined diagnostics serialized as `null` |
| `k == 0` | Nominal weights and unconditional abstention |
| `low.any() == False` | Undefined conditional low-weight statistics become `null` |
| Zero hinge denominator | `hinge_second_moment_ratio=None` |
| Undefined `beats_mc` | Excluded from accuracy and AUC calculations |
| Single-class bootstrap draw | Excluded from AUC intervals |
| All AUC draws undefined | AUC interval becomes `null` |
| NumPy scalars and arrays | Converted through DEV:185–196 |

The specified degenerate cases passed strict `allow_nan=False` serialization.

### Protected-data isolation

**References:** D:59–74, 371–390, 581–600, 656–675 · R:109–120, 1318–1328 · `kf49_nonlinear.py`:67–90, 125–144

The ordinary rehearsal loader routes correctly to the authorized development case and 1999–2010 KF49 window. It rejects sealed OPF filenames and symlinked benchmark paths.

The KF49 development loader authenticates the entire compressed ZIP, as permitted by the registered container policy, while restricting numerical return parsing to the development window.

I found no ordinary rehearsal execution path that numerically processes KF49 returns from 2011 onward or loads the sealed IEEE case. Absolute filesystem-level isolation remains dependent on trusted input and output storage.

---

**Audit execution scope:** 37 existing read-only test invocations passed, alongside the supplementary synthetic replay, leakage, seed, shard and reduction checks described above. The full filesystem-writing pytest suite, actual rehearsal, cluster concurrency and sealed inputs were deliberately excluded.

**Release recommendation:** Hold the qualifying rehearsal until the P0 defects are resolved and the corrected release build is pinned. Preserve the original v2.2 failed scorecard and frozen estimator unchanged.

```text
P0_COUNT: 7
P1_COUNT: 7
P2_COUNT: 2
REAL_V22_UNLOCK_CHECK: PASS
VERDICT: NEEDS_FIX
```