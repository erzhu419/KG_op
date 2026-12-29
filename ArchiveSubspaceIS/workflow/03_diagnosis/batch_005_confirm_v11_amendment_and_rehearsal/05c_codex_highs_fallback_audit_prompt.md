Please respond strictly in **English**.

# Focused Independent Read-Only Audit — `confirm_v1.1b` HiGHS Status-15 Numerical LP Fallback Addendum

Inspect ONLY the diff between `b5367341` and `HEAD` (`git diff b5367341..HEAD`) in `ArchiveSubspaceIS`:
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`
- `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py`
- `ArchiveSubspaceIS/tests/test_confirmation_protocol.py`
- `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1_1b.json`
- `ArchiveSubspaceIS/workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/03b_failed_terminal_shard0088_receipt_confirm_v1_1a.json`

Verify strictly (read-only, NEVER access `case300` or KF49 `>= 2011`):
1. Exact mathematical equivalence of `_solve_peak_overload_fallback(...)` (`pg = lower + span * u`, `t = s_t * t_tilde`, thermal rows divided by `r_vec * s_t`, balance divided by `span_sum`, upper bound `t_ub` from feasible balanced midpoint, original-unit primal feasibility verification, degenerate `span == 0` / `t_ub == 0` edge cases, and `_peak_overloads_robust` leaving default `linprog` bit-for-bit untouched when `result.success`).
2. `_day_ahead_shifted` retry handling (retrying ONLY non-infeasible numerical errors while preserving `_InfeasibleDayAhead` retries in `make_opf_confirmation_suite`).
3. Cryptographic pinning of all 4 confirmation manifests (`v1.0`, `v1.1`, `v1.1a`, `v1.1b`), both preserved failed receipts (`03_failed_terminal_*` and `03b_failed_terminal_*`), `.sealed_confirmation_v1_1b_reservation.json`, unchanged `v2.2` `source_code_sha` (`1b7fd67c...`), and zero change to `MetaPrior_FourPillars/`.
4. Any P0/P1 bug that could cause wrong LP objective values, feasibility violations, or crashes on extreme `IEEE-300` importance-sampling rows!

Keep the report crisp and end with:
```
P0_COUNT: <int>
P1_COUNT: <int>
P2_COUNT: <int>
VERDICT: <CLEAR_FOR_REHEARSAL|NEEDS_FIX>
```
