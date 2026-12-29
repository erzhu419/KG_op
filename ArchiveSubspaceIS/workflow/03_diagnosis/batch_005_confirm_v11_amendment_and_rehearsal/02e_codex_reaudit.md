# Independent forensic re-audit — `confirm_v1.1`

**VERDICT — NEEDS_FIX**

The committed release resolves the original RU-bracket and weight-identity counterexamples. The real v2.2 verification passes, and replay-block sharding is scientifically invariant across the tested partitions.

However, three release-blocking findings remain reproducible. I recommend holding the qualifying rehearsal until they are resolved.

All inspections were read-only. No files were modified, no cluster jobs were launched, and neither protected dataset was accessed.

## 1. Release and provenance verification

| Check | Result |
|---|---|
| Committed HEAD | `e89b3366fc4f855534b2460f0df50f55a054720e` |
| Uncommitted source, script or test changes | **Zero** |
| Confirmation manifest SHA-256 | `21838f9ef7257299807c5097f93df7d032ad1dee6dd76bc9a75bd6c6f8df7b72` |
| Confirmation source SHA-256 | `efbcd6b70cc446dc088a81db6fbd0e40f79c858329c78dc0b11e3b667e0e72d9` |
| Recomputed v2.2 source SHA-256 | `1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360` |
| MetaPrior Git tree | `4c433236fa766b60d63370aa56afa02a8ca8219b` |
| Original confirmation manifest | PASS |
| Registered Round 4 artifacts | PASS |
| Real v2.2 unlock verification | **PASS** |

I independently calculated the confirmation source digest from the 11 committed Git blobs and obtained the identical working-tree digest.

Two workflow-state JSON files have uncommitted modifications. Neither affects the audited code or manifest.

### Real v2.2 receipt

The actual `verify_confirmation_unlock(..., require_live_release=False)` invocation returned:

```text
verified=True
live=False
v22_original_all_passed=False
G1=False
G2=False
G3=True
G4=True
G5=False
```

The original failed promotion scorecard remains preserved.

## 2. Finding-by-finding disposition

References use **D** for `confirmation_domains.py`, **R** for `run_sealed_confirmation.py`, **T** for `test_confirmation_protocol.py`, and **M** for the amended manifest.

| Original finding | Status | Verification |
|---|---|---|
| P0-1 — Eight-block RU bracket | **CLOSED** | R:716–719, 1335–1337 |
| P0-2 — Rehearsal evidence | **OPEN** | D:333–456 |
| P0-3 — All-group weight identity | **CLOSED** | R:601–606, 643–644, 704–713, 1304–1310 |
| P0-4 — Committed release pin | **CLOSED locally** | HEAD and source digests independently verified |
| P0-5 — Cooperative reservation | Accepted scope | No independent finding raised |
| P0-6 — Interrupted publication | **OPEN** | R:1521–1524, 1571–1578 |
| P0-7 — Retry policy | **OPEN** | R:69–77, 1463–1474 |
| P1-1 — Mandatory frozen predictor | **CLOSED for qualifying rehearsals** | R:103–104, 139–151 |
| P1-2 — Seed scope | **CLOSED within accepted scope** | R:12–14, 218–220 |
| P1-3 — Signed pilot reconstruction | **CLOSED** | R:567–598 |
| P1-4 — Malformed evidence and completeness | **PARTIAL** | R:770–795, D:275–295 |
| P1-5 — Paired-day uncertainty | **CLOSED** | R:1170–1241 |
| P1-6 — Domain-scoped bank verification | **CLOSED** | R:1487–1503, 1528–1536 |
| P1-7 — Replay-block sharding | **CLOSED functionally** | R:509–560, 609–687, 1557–1602 |
| P2-1 — Inclusive Holm boundary | **CLOSED** | R:764 |
| P2-2 — Rank-zero semantics | **CLOSED** | R:574, 1132–1133 |

## 3. Remaining P0 findings

### P0-2 — Rehearsal eligibility still accepts contradictory scientific evidence

**References:** [D:333–456](src/archive_subspace_is/benchmarks/confirmation_domains.py#L333), [R:1028–1054](scripts/run_sealed_confirmation.py#L1028), T:679–747.

The revised validator correctly rejects bare endpoint flags, missing cells, incorrect task identities, incomplete panels and invalid bracket statistics.

However, several nested checks still trust reported flags or container structure.

I constructed a synthetic full-design rehearsal using the real pinned predictor and the configured 2,000 aligned and 20,000 shift bootstrap counts. I then changed individual evidence components in memory.

The following results were reproduced through both `rehearsal_eligible()` and `_live_evidence()`, retaining the real v2.2 evidence verification.

| Independent mutation | Eligibility result |
|---|---|
| Replace all endpoints with `{"passed": false}` | Rejected correctly |
| Set `z_L=27.5` | Rejected correctly |
| Delete one exact-null control | Rejected correctly |
| Duplicate a predictor task identity | Rejected correctly |
| Delete an exact-null `stratified` report | **Accepted** |
| Set `within_analytical_bounds=False` | **Accepted** |
| Set `pilot_invariance.mismatches=12` | **Accepted** |
| Set null `n_replays=0` | **Accepted** |
| Set certificate `cvar_99_upper=3.0` | **Accepted** |
| Replace IEEE leakage rows with `{"passed": false}` | **Accepted** |
| Replace shift task-ratio values with `null` | **Accepted** |
| Fabricate predictor confusion counts summing to 45 | **Accepted** |
| Remove predictor features, classifications and VRF values | **Accepted** |
| Supply an invalid C3 measurement dictionary | **Accepted** |

The leakage counterexample requires no changes to configuration, prepared metadata, batch identity or either scorecard.

Additional probes established that duplicate shard digests and an altered pilot radius are accepted when the preparation batch digest is recomputed consistently.

**Required fix:** Recompute mandatory null-control invariants, validate leakage and predictor observation schemas, reconcile confusion counts with predictions, and verify scorecard decisions against their underlying measurements. Preserve the distinction between rehearsal integrity and scientific superiority.

### P0-6 — Pending preparation and shard recovery can adopt altered results

**References:** [R:1506–1525](scripts/run_sealed_confirmation.py#L1506), [R:1569–1578](scripts/run_sealed_confirmation.py#L1569), R:1593–1602.

The specific live-summary recovery defect is fixed. Existing summaries with compatible provenance are recomputed before finalization.

The equivalent publication window remains in preparation and shard recovery.

I reproduced the following sequence using the actual `main`, `_reservation`, `_stage`, `read_shard` and `shift_result` functions with in-memory storage.

1. A shard has been published, but its reservation entry remains pending without a finished digest.
2. One primary-arm CVaR estimate changes from `1.875` to `2.999`, remaining below its recorded upper bracket of `3.0`.
3. A documented node-crash retry resumes the stage.
4. The existing shard passes structural validation.
5. The runner records the changed digest as finished without executing `run_shard`.

The scientific consequence was measurable.

| Synthetic shift result | Before | After |
|---|---:|---:|
| Primary CVaR MSE ratio | 0.250000 | 1.232376 |
| Shift decision | PASS | FAIL |

Preparation recovery similarly accepted a changed oracle truth after calculating the digest of the pre-existing `prepared.json`.

The reservation itself was unchanged throughout the counterexample.

**Required fix:** Bind the intended artifact digest to the pending stage before publication, or deterministically regenerate and verify uncommitted artifacts during recovery. This can be implemented within the accepted cooperative reservation model.

### P0-7 — Retry eligibility still exceeds the registered crash policy

**References:** [M:49](workflow/02_plan/protocol_manifest_confirm_v1_1.json#L49), [R:69–77](scripts/run_sealed_confirmation.py#L69), R:1439–1474.

The incident filter has narrowed, and both requested terminal file exceptions are handled correctly.

Nevertheless, the following incident descriptions remain accepted.

| Incident | Actual result |
|---|---|
| `network timeout` | Rejected |
| `node 42 crashed` | Accepted |
| `worker interrupted by user` | **Accepted** |
| `worker OOM from software bug` | **Accepted** |
| `slurm job killed manually` | **Accepted** |
| `scheduler preemption` | **Accepted** |

I also exercised the actual stage transition logic.

| Exception | Recorded state |
|---|---|
| `PermissionError` | `failed_terminal` |
| `FileNotFoundError` | `failed_terminal` |
| `ValueError` | `failed_terminal` |
| `KeyboardInterrupt` | `interrupted_infra` |
| `MemoryError` | `interrupted_infra` |
| `TimeoutError` | `interrupted_infra` |

After `KeyboardInterrupt`, a retry documented as `worker interrupted by user` successfully completed the synthetic stage.

This exceeds the manifest's crash-only allowance.

**Required fix:** Restrict retry authorization to documented scheduler, node or cluster crashes. Separate manual interruption, deterministic resource exhaustion and ordinary application failures from qualifying infrastructure incidents.

## 4. Remaining P1 findings

### P1-4 — Malformed evidence handling remains incomplete

**References:** [R:770–795](scripts/run_sealed_confirmation.py#L770), [D:275–295](src/archive_subspace_is/benchmarks/confirmation_domains.py#L275), R:1277–1280.

The original missing-field `KeyError` cases are fixed. Removing `replay_violations` or `weight_identity_passed` produces serializable failures on both cards.

Two residual cases remain.

- Setting an entire C1 cell to JSON `null` raises `AttributeError` inside `clean()`.
- Replacing all predictor observation lists with correctly sized lists of `null`, while retaining reported confusion totals, produces `_predictors_complete=True`, `C5.passed=True` and `all_passed=True` in the synthetic scorecard test.

The stronger rehearsal validator separately rejects null prediction rows. The second defect concerns standalone scorecard validation.

The exact 18-control identity check and the 45/135 observation-count checks themselves pass.

### P1 — Directory durability errors are silently suppressed

**References:** [R:357–378](scripts/run_sealed_confirmation.py#L357).

Publication correctly performs file flush, file `fsync`, atomic replacement and directory `fsync` in order.

However, the directory synchronization block catches every `OSError`.

I injected an `EIO` failure specifically during directory `fsync`. `_atomic_write_json` still returned a successful SHA-256 digest.

A genuine storage failure can therefore leave the reservation reporting successful publication without established directory durability.

**Required fix:** Propagate genuine directory I/O failures. Handle explicitly unsupported synchronization operations separately if required by the deployment filesystem.

## 5. Independent regression verification

### RU bracket and weight identity

The original six-cell RU counterexample is now rejected correctly.

| Diagnostic | Re-audit result |
|---|---:|
| All six `z_L` | 27.495454 |
| Replay violations | 0 |
| `replay_bracket` | `False` |
| `dry_run_dev_passed` | `False` |
| `rehearsal_eligible_for_live_unlock` | `False` |

The `0.20` shift residual was rejected by `read_shard` and reduction for MC, static, symmetric and primary arms.

Injecting the same residual into all domain/group/budget combinations produced **18 failed diagnostics out of 18**.

The OPF nondefensive structural OMC exception is consistent with the full-support qualification.

### Signed pilots, predictor uncertainty and Holm

| Check | Result |
|---|---|
| Impossible `hp=[16]` with eight positive exposures | Rejected |
| Forged signed proposal masses | Rejected |
| Incorrect `pilot_hit_rate` | Rejected |
| Incorrect `max_sign_margin` | Rejected |
| Rank-zero effective-hit semantics | PASS |
| Ordinary predictor clusters | 45 |
| Paired-day predictor clusters | 33 |
| Explicit partial-overlap errors | PASS |
| Adjusted Holm p-value exactly `0.05` | Rejected correctly |

The qualifying rehearsal CLI immediately rejects a missing frozen predictor. The explicit `--smoke --rehearsal` combination remains permitted without one and is ineligible for live release.

### Seed separation

I independently reproduced the original stream enumeration.

| Stream population | Count |
|---|---:|
| Rehearsal entries | 2,640 |
| Live entries | 24,528 |
| Cross-mode generated-state matches | **0** |

The documented shared within-mode suite seeds and frozen fitting constants remain unchanged.

## 6. Cluster-sharding forensic verification

**No replay-block splitting, ordering, concatenation or stage-key defect was reproduced.**

I exercised real synthetic estimator calls through `run_item`, `read_shard` and `merge_replay_blocks` for aligned, shift and near-tie tasks. Unsplit and partitioned runs produced identical scientific bytes after excluding wall-clock measurements.

I additionally exercised complete synthetic 97-task reductions through the actual live reduction control flow, with filesystem operations confined to memory.

| Design | Shards | Block size | Work items | Reconstructed tasks | Scientific equivalence |
|---|---:|---:|---:|---:|---|
| Rehearsal | 1 | 100 | 97 | 97 | PASS |
| Rehearsal | 5 | 1 | 375 | 97 | PASS |
| Rehearsal | 96 | 10 | 109 | 97 | PASS |
| Rehearsal | 199 | 7 | 135 | 97 | PASS |
| Full replay counts | 1 | 100 | 97 | 97 | PASS |
| Full replay counts | 96 | 10 | 279 | 97 | PASS |
| Full replay counts | 64 | 7 | 383 | 97 | PASS |
| Full replay counts | 280 | 10 | 279 | 97 | PASS |

The partition comparisons used synthetic observations and reduced bootstrap counts for computational efficiency.

### Domain-scoped bank authentication

The actual shard-stage control flow was exercised with randomized worker ordering.

| Rehearsal partition | Both banks | OPF only | KF49 only | Empty |
|---|---:|---:|---:|---:|
| 96 shards | 13 | 28 | 55 | 0 |
| 128 shards | 0 | 41 | 68 | 19 |

Every worker opened exactly its required bank set. Empty workers opened neither bank.

Additional checks passed for:

- Absolute replay seed indices and policy tie-breaking indices.
- Uneven final blocks and reversed arrival order.
- Gap, overlap, duplicate and missing-block rejection.
- Scalar, signed-pilot and policy-history concatenation.
- Single-read shard parsing and hashing.
- Consistent `shard_XXXX` reservation keys.
- Duplicate finished-stage rejection.
- Deterministic reconstruction of altered pre-existing live summaries.

Actual six-node numerical compatibility, NFS locking behavior and production runtime remain unmeasured.

## 7. Final release recommendation

I executed **58 targeted read-only regression invocations across 26 committed test functions**, alongside the independent synthetic probes described above. The full filesystem-writing pytest suite and actual cluster rehearsal were excluded.

The corrected bracket, weight identity, pilot reconstruction and replay-block implementation are supported by the evidence.

Before qualifying rehearsal, resolve the remaining evidence-validation, interrupted-publication and retry-policy defects. The two P1 findings should be corrected in the same release revision.

```text
P0_COUNT: 3
P1_COUNT: 2
P2_COUNT: 0
REAL_V22_UNLOCK_CHECK: PASS
VERDICT: NEEDS_FIX
```