# Paper 3 — Round 2 Launch Re-Clearance

**Verdict: HOLD.** Four Round 1 closures are substantively satisfactory for exploratory Phase 0. **P3-R1-04 remains open:** two independent integrity failures still permit false `GO` results. The policy/model and dispatcher repairs do not need to be reopened on the evidence reviewed.

Reviewed on 5 December 2026 (Asia/Shanghai), against frozen commit `26af1d2e4370e927b23f67713fba75b6e6f251ff`.

## Verification boundary

The exact commit was fetched into an isolated, clean checkout. Both fingerprints independently recomputed from its bytes match the handoff:

| Item | Verified SHA-256 |
|---|---|
| Production `src/` and `experiments/` | `3b52aaf2ecceb3aaf3043eb86580d50940cae25de27f99ae31aab9e70373b40c` |
| Spec and roadmap | `f9d4ce7507907ac707fc1e2bd4fe0b34a730f465ede8948af8fcbd90f0ffabdc` |

The attached specification and roadmap are byte-identical to the committed versions. The supplied regression suite passed independently: **13 passed in 199.71 seconds, zero warnings**. Additional local integrity, metamorphic, and offline dispatcher probes were run. No production source was changed and no cluster campaign was launched.

The live external `scheduleurm` implementation and current node availability were not independently inspected. Its supplied summarized receipt was reviewed; dispatcher behavior was verified through source inspection and offline mocks. This evidence limit is not itself a newly identified launch defect.

## Round 1 closure matrix

| ID | Round 2 assessment |
|---|---|
| **P3-R1-01** | **Closed at the decision-rule level.** Fixed margins, strict unrounded lower-CI non-inferiority, straddling-CI classification, endpoint refit, and last-decision gate checks are implemented. The original NI and precision regressions pass. End-to-end integrity still depends on P3-R1-04. |
| **P3-R1-02** | **Closed for Phase 0.** Ambient GP, trust-region proposal, sampling, and purpose-specific random streams are shared. Forced-null regression passes. Additional unforced natural-null probes, including a valid low surrogate whose actual LOO gate selects `(1,0,0)`, produce exactly matching SCBO/L15 trajectories in feasible and infeasible toy cases. |
| **P3-R1-03** | **Closed for the documented adapted controls.** The shortlist is gone; the soft-gated arms sample the full candidate pool. The four-tau LOO-selected MAP-SAAS adaptation and the two new ablations are present. Additional `f_hi + 100` probes produced bit-identical decision vectors for all seven arms on a fixed small wiring instance. The supplied TR adaptation and finite decoy-corruption regressions pass. |
| **P3-R1-04** | **NOT CLOSED.** Dispatcher hardening is present, but aggregation still accepts contradictory raw/summary receipts and a manifest that deletes the entire R3 test family. See the two P0 findings below. |
| **P3-R1-05** | **Closed for exploratory Phase 0 scope.** Spec and roadmap consistently narrow the representation, plug-in UK, frozen-SAA, assigned-price, and whole-policy claims. Publication-level theory and public benchmarks remain Phase 1. Minor comment/wording cleanup is P1. |

## P0: P3-R2-01 — Cached scores can override contradictory raw receipts

**Parent issue: P3-R1-04.** `_validate_shard_against_manifest` validates snapshot call counts and whether `penalized_best_obj` is finite. It never recomputes that score from `raw_receipt.f_hi` and `raw_receipt.G_hi`. `aggregate_shards` then uses the cached score directly in every contrast.

An unmodified production-aggregator integrity fixture used the exact frozen hashes/commit, the full approved 120-shard matrix, correct call counts, correctly sized decision/constraint arrays, and finite raw observations. Its two evaluations differed only in cached snapshots:

| Input state | Cohort accepted | K1 | K5 | Overall |
|---|---|---|---|---|
| Snapshot scores agree with raw observations | Yes | Fail | Fail | `DIAGNOSE_OR_PIVOT` |
| Cached snapshot scores overwritten; raw observations unchanged | Yes | Pass | Pass | **`GO`** |

All five K criteria passed in the second evaluation and `cohort_issues` was empty. In every R3 cell the unchanged raw receipts had SCBO objective `0` and proposed objective `6`, all feasible: the true paired difference was **−6**. The forged caches reported a tie and passed K5.

These are constructed software integrity fixtures, not measured benchmark results. They demonstrate that the newly saved raw receipts are not authoritative during clearance.

Related validator probes also accepted:

- Correct row counts but empty-width `X_hi` and `G_hi` arrays.
- Snapshot `hi_used=46.9`, because it is coerced with `int()`.
- Endpoint/history weight vectors implying non-null mass `1`, while the summary scalar says `0.05`.
- `NaN`/`-Inf` inside endpoint weight vectors when the checked scalar remains finite.

**Required repair:** Validate exact shapes and integer counts; finite, bounded, normalized gate vectors and history lengths; then reconstruct all scored cost-prefix snapshots from raw `f_hi/G_hi` and the approved benchmark contract. Recompute last-decision/endpoint gate summaries from validated vectors. Reject any cached-summary disagreement. Keep the full-precision predicates already fixed in P3-R1-01.

Source: [`_validate_shard_against_manifest`](https://github.com/erzhu419/KG_op/blob/26af1d2e4370e927b23f67713fba75b6e6f251ff/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L309), [`aggregate_shards` scoring](https://github.com/erzhu419/KG_op/blob/26af1d2e4370e927b23f67713fba75b6e6f251ff/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L457), and the snapshot definition in [`OracleMeter`](https://github.com/erzhu419/KG_op/blob/26af1d2e4370e927b23f67713fba75b6e6f251ff/Latent_Stalactite_BO/src/benchmarks/base.py#L178).

## P0: P3-R2-02 — Manifest scope can remove all R3 protection

**Parent issue: P3-R1-04.** Manifest validation checks hash formatting, arm names, margins, and the gate threshold, but not the complete frozen matrix. Aggregation derives the expected number of R3 checks from that unchecked matrix. Consequently, no R3 cells means `len(checks)==0` and `all([])==True`.

A separate, internally consistent fixture retained 80 R1/R2 shards, with matching raw-derived snapshots, correct dimensions, and a shared initial ten observations across arms. It kept the actual production/spec hashes and exact Git commit. Removing only the four R3 entries from the manifest yielded:

```json
{
  "n_shards_loaded": 80,
  "expected_total_shards": 80,
  "COHORT_COMPLETE": true,
  "cohort_issues": [],
  "K5_noninferiority_r3": [],
  "K5_PASS": true,
  "OVERALL_VERDICT": "GO"
}
```

This is an independent matrix-validation failure; its retained snapshot scores were not forged. The normal dispatcher builds the complete matrix, but the collector does not enforce that a supplied manifest is the approved frozen Phase 0 contract. Read-only staging does not replace this validation.

**Required repair:** Require the exact frozen matrix, unique approved seeds, budgets, schemas and release identity before scoring. Require the four named R3 cells explicitly. Reconcile current source/spec digests with the approved manifest and retain an independently recorded approval/manifest identity. Validate types before conversion and reject malformed input with an invalid-cohort result. Do not hard-code a source digest inside the same files being hashed.

Source: [`_validate_manifest_contract`](https://github.com/erzhu419/KG_op/blob/26af1d2e4370e927b23f67713fba75b6e6f251ff/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L292) and [K5 completeness predicate](https://github.com/erzhu419/KG_op/blob/26af1d2e4370e927b23f67713fba75b6e6f251ff/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L651).

## Dispatcher: requested repairs verified

Committed-tree/worktree digest comparison, atomic run-directory claim, remote source/spec rehash, `chmod -R a-w`, strict run-ID matching, checked Paper 1/2 stat calls, task-scoped dispatch, and the 180-second collection timeout are implemented. An offline mock produced exactly `dispatch --task-id t101 --task-id t202`; another confirmed `timeout=180`. Dry-run did not invoke staging or dispatch.

`chmod a-w` provides useful operational write protection; it remains owner-reversible. No additional Phase 0 security infrastructure is demanded by this review.

Source: [frozen dispatcher](https://github.com/erzhu419/KG_op/blob/26af1d2e4370e927b23f67713fba75b6e6f251ff/Latent_Stalactite_BO/experiments/dispatch_phase0_cluster.py).

## P1 / Phase 1 only

- Clarify that all-null policy equality is conditional on shared state/history. A trajectory that transferred earlier does not retroactively become an independent SCBO trajectory.
- Describe MF-Joint-Matched as sharing the constraint/corridor/proposal rule, with objective-model replacement also changing objective-derived ARD geometry after feasibility. The arm table already discloses this consequence.
- Clean stale source comments claiming “two-start,” “strictly concave,” “Bayes-factor safety,” or “provable zero negative transfer.” The narrowed spec/roadmap are materially better.
- Public MOPTA08/SimOpt confirmation, population validation, stronger statistical power, and the proposed theorem program remain Phase 1 work. They are not reasons for this HOLD.

## Re-clearance requirements

Patch the two aggregator integrity failures, add the supplied adversarial cases as permanent regressions, retain a positive internally consistent 120-shard control, and freeze a new commit plus both new digests. The corrupted-score, malformed-receipt, inconsistent-weight, and omitted-R3 cases must never produce `GO`. Re-clearance can then focus on these changes and the existing passing suite; another conceptual redesign is not required.

**No launch clearance is granted for `26af1d2e`.** The reason is demonstrable false clearance in the Phase 0 decision path, not unfinished Phase 1 research.
