Please respond strictly in **English**.

# Independent Read-Only Forensic Re-Audit — `ArchiveSubspaceIS` `confirm_v1.1` Release Build

You are an **independent read-only forensic auditor** (`sandbox=read-only`). Re-audit the committed `confirm_v1.1` release build against EVERY finding from `ArchiveSubspaceIS/workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/02_codex_audit.md`.

## Files to Inspect (Strictly Read-Only — NEVER Touch `case300` or KF49 `>= 2011`)
1. `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`
2. `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py`
3. `ArchiveSubspaceIS/tests/test_confirmation_protocol.py`
4. `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1_1.json`

## Concrete Re-Audit Verification Checklist
Verify each closed finding on the committed `HEAD`:
1. **P0-1 (Rehearsal 8-block RU bracket)**: Does `rehearsal["replay_bracket"]` require `replay_violations == 0` AND finite `z_L <= 2.0, z_U >= -2.0` on all 6 cells? Test the synthetic `z_L = 27.5` counterexample in memory if helpful.
2. **P0-2 (`rehearsal_eligible()` evidence validation)**: Does `rehearsal_eligible()` independently validate actual `C1` cells, `weight_identity_diagnostics`, 18 distinct `exact_null` entries, 6 `empirical_shift` cells, complete `transfer_predictor` (`128/256/512/pooled` + exact task counts), `ieee_leakage_diagnostics`, `batch`/`prepared_archives`/`shard_sha256`, and dual scorecards? Does a stub `{"passed": False}` fail cleanly?
3. **P0-3 (Weight identity across ALL `gamma == 0` scalar groups)**: Are `aligned`, `shift`, AND `exact_null` full-support replays all validated for `|p_raw + target_frac_zero_is - mean_weight| <= 1e-10` in both `read_shard` and `reduce_results`? Does a `0.20` shift residual fail?
4. **P0-4 (Committed release pin)**: Verify working tree has zero uncommitted code changes, `git rev-parse HEAD` matches the release commit, `v2.2` `source_code_sha == 1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360`, `MetaPrior_FourPillars/` tree `4c433236...`, and real `verify_confirmation_unlock` against `results/phase2_dev_v22/` passes (`verified=True, v22_original_all_passed=False`).
5. **P0-6 & Durability**: Does `_atomic_write_json` fsync file + dir, does `read_shard` hash and parse from identical read bytes, and does live `reduce` recovery deterministically recompute instead of blindly trusting an unverified pre-existing `confirmation_summary.json`?
6. **P0-7 (Retry policy)**: Is `_validate_incident` narrowed to scheduler/node/cluster crashes (rejecting `"network timeout"`), and are `PermissionError`/`FileNotFoundError` treated as terminal?
7. **P1-1 (`--rehearsal` requires `--frozen-predictor`)**: Does `--rehearsal` without `--frozen-predictor` fail closed immediately at argument parsing?
8. **P1-3 (Signed pilot reconstruction)**: Does `_check_pilots` reconstruct deterministic `np_, nm` and `proposal_weights`, rejecting impossible `hp=[16]` on an 8-per-sign pilot and verifying `pilot_hit_rate`/`max_sign_margin`?
9. **P1-4, P1-5, P1-6, P1-7, P2-1**:
   - Graceful malformed-evidence handling in `_integrity_cards` (no `KeyError`) & exact 18 null keys / 45-per-budget predictor completeness.
   - `paired_day_clustered_bootstrap_ci95` and `partial_overlap_errors` in `pooled_transfer_predictor`.
   - Domain-scoped `.npz` verification in `--stage shard` (`_checked_preparation(..., domains_needed=...)`) and replay-block sharding (`--opf-replay-block-size`) for `OPF` `aligned`/`shift`/`near_tie` — check for ANY bug in block splitting, shard ordering, block concatenation, `run_item`, `read_shard`, `reduce`, or live reservation stage keys!
   - Inclusive Holm rejection (`<= 0.05`).

**Note on Scope**: Do NOT re-flag cooperative local-JSON reservation (external HSM/DB is intentionally out of scope; NFS `flock` + `fsync` + committed receipt is our accepted release model) or frozen `subspace.py`/`baselines.py` seed-0 constants (part of frozen `v2.2` algorithm). Focus strictly on real code, statistical, cluster-sharding, or custody defects!

End with an explicit verdict summary block:
```
P0_COUNT: <int>
P1_COUNT: <int>
P2_COUNT: <int>
REAL_V22_UNLOCK_CHECK: <PASS|FAIL>
VERDICT: <CLEAR_FOR_REHEARSAL|NEEDS_FIX>
```
