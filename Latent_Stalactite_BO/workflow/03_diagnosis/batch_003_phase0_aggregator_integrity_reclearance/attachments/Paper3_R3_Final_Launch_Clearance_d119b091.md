# Paper 3 — Round 3 Final Launch Re-Clearance

**Launch verdict: GO.** Both remaining aggregator integrity blockers, **P3-R2-01** and **P3-R2-02**, are closed for the reviewed Phase 0 launch path. No new P0 was identified within this focused review.

Review date: 5 December 2026 (Asia/Shanghai).

## Frozen release verified

| Item | Independently verified value |
|---|---|
| Git commit | `d119b0918a531c7b2541ba08e9a18cc84e6c19cc` |
| Production SHA-256 | `cfd83639f5f89beded75831788dbf92398e2e37dc426e4310672bde04e049a40` |
| Specification SHA-256 | `f9d4ce7507907ac707fc1e2bd4fe0b34a730f465ede8948af8fcbd90f0ffabdc` |
| Independent permanent-suite rerun | **14 passed in 373.03 seconds, zero warnings** |

The isolated checkout remained clean. Optimizer policy, benchmark, dispatcher, specification and roadmap files are unchanged from Round 2. The two model modules have identical semantic ASTs after removing docstrings. The behavioral production change is confined to the aggregator. The complete Git diff additionally contains workflow audit archives/state; the handoff's four-file description is accurate for production/tests rather than the entire repository diff.

## P3-R2-01 — CLOSED

The aggregator now validates exact receipt shapes, finite numeric values, exact integer counts, and gate weight/history tensors. It reconstructs all scored snapshots from raw `f_hi/G_hi` and the approved cost prefixes, and reconstructs gate summaries from the validated weights. Inconsistent caches invalidate the shard. Scoring consumes the reconstructed values.

Independent differential checks against the existing `OracleMeter.snapshot_at_cost` produced **112 matches, maximum absolute difference 0.0**. Coverage included three/four constraints, pure-high/dual-fidelity budgets, all six cost/equal-high prefixes, no feasibility, late feasibility, all feasibility, boundary feasibility, and an empty prefix.

Independent malformed-receipt probes rejected forged finite snapshot scores, empty-width arrays, fractional/Boolean counts, scalar-versus-weight disagreement, `NaN` endpoint weights, `-Inf` history weights, and incorrect history length. A cached score altered within the `1e-9` tolerance was accepted for reconciliation but replaced by the exact reconstructed value before scoring, preventing a tolerance-based decision bypass.

The permanent suite includes the original raw-R3-harm versus forged-cache counterexample, a valid 120-shard positive control with live digests enabled, and a real reduced-budget Rover shard. Rover's frozen contract correctly uses **three constraints**.

Sources: [snapshot reconstruction](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L323), [receipt validation and reconstructed output](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L476).

## P3-R2-02 — CLOSED

Manifest validation now requires the exact 12-cell matrix, all four named R3 cells, the expected arms, schemas, strictly integer approved budgets, unique nonnegative integer seeds with at least ten entries, and fixed NI margins/gate threshold. Invalid manifests return an invalid-cohort result with all K criteria false before scoring. K5 independently requires the exact four R3 labels and count four, eliminating vacuous success.

The clean manifest passed live digest validation. **All 23 malformed-manifest probes were rejected**, including omitted R3 cells, duplicate cells/seeds, missing arms, incorrect types, changed budgets/margins, nonfinite thresholds, and format-valid incorrect code/specification hashes.

The actual production CLI was separately exercised. Missing R3 cells and an incorrect live production hash both yielded `INCOMPLETE_OR_INVALID_COHORT`, all K criteria false, and a correctly recorded manifest-file SHA-256. The CLI explicitly enables `verify_live_digests=True`; the callable API's testing default does not alter this production path.

Sources: [manifest validation](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L397), [explicit K5 completeness](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L982), [production CLI verification](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L1178).

## Clearance scope

**The frozen Round 3 release is cleared to launch the planned 120-shard exploratory Phase 0 campaign through the existing dispatcher and approved-manifest aggregation path.** The campaign's scientific K1–K5 outcome will be determined from its resulting data.

This review covers only the two remaining Round 2 aggregator blockers and regression risk in their repair. Earlier policy/model/benchmark/dispatcher clearances carry forward because their behavior is unchanged. No additional Phase 1 research requirements are imposed. Review work consisted of source/diff inspection, local integrity and wiring tests, and CLI checks; it did not submit cluster work or re-inspect live scheduler capacity.

The accompanying evidence archive contains the independent probes, observed JSON outputs, diff record, runtime/test receipt, and file checksums.
