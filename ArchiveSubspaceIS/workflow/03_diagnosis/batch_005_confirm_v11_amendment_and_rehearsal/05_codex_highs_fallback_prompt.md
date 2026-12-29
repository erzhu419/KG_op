Please respond strictly in **English**.

# Neon Surgical Harness Contract — `confirm_v1.1b` HiGHS Status-15 Numerical LP Fallback Addendum

## Context (Zero Scientific Data Exposed)
During the `confirm_v1.1a` live run on `IEEE-300` (line ratings `6.0 MW` to `9900.0 MW`, `1650x` spread), 117/120 shards had zero solver errors, while 3 shards (`shard_0045`, `shard_0086`, `shard_0088`) failed on extreme importance-sampling LP rows with:
`RuntimeError: Corrective dispatch failed. The HiGHS status code was not recognized. (HiGHS Status 15: model_status is Unknown; primal_status is Feasible/Infeasible)`
Reduction never ran (`confirmation_summary.json` was never created; zero scientific results were viewed). The `failed_terminal` reservation receipt has been preserved verbatim in Git at:
`ArchiveSubspaceIS/workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/03b_failed_terminal_shard0088_receipt_confirm_v1_1a.json` (SHA-256 `e7f7d7f86d02476ae0bbebcb3476c985e059557444099df554144c6d3ab29614`),
and the pure solver-fallback addendum manifest has been registered at:
`ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1_1b.json` (SHA-256 `eaf4ce1205a3e20c270406d3842c69baec76d1cf41636c9e32ef1a89bbe40732`).

## Strict File Whitelist & Zero-Touch Invariants
- **YOU MAY EDIT ONLY THESE 3 FILES**:
  1. `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`
  2. `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py`
  3. `ArchiveSubspaceIS/tests/test_confirmation_protocol.py`
- **STRICTLY FORBIDDEN TO TOUCH**:
  - ANY file hashed by `run_phase2_v22_study.source_provenance()` (including `ieee_corrective_opf.py`!) — `v2.2` `source_code_sha` MUST remain `1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360` bit-for-bit!
  - `protocol_manifest_confirm_v1.json`, `protocol_manifest_confirm_v1_1.json`, `protocol_manifest_confirm_v1_1a.json`, `protocol_manifest_confirm_v1_1b.json`, `protocol_manifest_v2_2.json`, both preserved failed receipts (`03_failed_terminal_*` and `03b_failed_terminal_*`), `MetaPrior_FourPillars/`, or any sealed data asset (`case300`, KF49 `>= 2011`).

---

## Exact Required Changes

### 1. Exact Mathematically Equivalent LP Fallback in `confirmation_domains.py`
1. Add `_solve_peak_overload_fallback(signed, rhs_row, r_vec, lower, upper, total) -> float` and `_peak_overloads_robust(G, ratings, lower, upper, load_flows, totals) -> np.ndarray` in `confirmation_domains.py`, and override `GeneralOPFTask._blackout(self, policy, load_flows, totals)` to call `_peak_overloads_robust(...)` (with identical shed formula `100.0 + 20.0 * shed` and `np.where(t > self.sev_thresh, 100.0 + 1000.0 * t, 0.0)`!).
2. In `_peak_overloads_robust(...)`:
   - Perform the EXACT same bounding-box constraint filter (`pos`, `neg`), `signed`, `rhs`, and `opf._unresolved(signed, rhs, lower, upper, totals)` check as `ieee_corrective_opf._peak_overloads`!
   - For each `i in pending`, FIRST try the EXACT unmodified `linprog(cost, A, rhs[i], balance, totals[i:i+1], bounds, method="highs", options={"threads": 1})`. If `result.success`, use `result.fun` immediately (bit-for-bit identical on all standard rows!).
   - ONLY when `not result.success`, invoke `_solve_peak_overload_fallback(signed, rhs[i], r_vec, lower, upper, float(totals[i]))`:
     - Handle degenerate `span.sum() <= 0` (`pg = lower`, exact closed-form `t = max(0.0, max((signed @ pg - rhs_row) / r_vec))`).
     - Otherwise construct the guaranteed-feasible balanced midpoint `alpha = np.clip((total - lower.sum()) / span.sum(), 0.0, 1.0)`, `pg_feas = lower + alpha * span`, and exact feasible upper bound `t_ub = max(0.0, float(np.max((signed @ pg_feas - rhs_row) / r_vec, initial=0.0)))`. If `t_ub <= 0.0`, return `0.0`!
     - Construct the **mathematically equivalent unit-box rescaled LP** (`u in [0, 1]^m`, `t_tilde = t / s_t in [0, 1.0 + 1e-6]` where `s_t = max(1.0, t_ub)`):
       - `pg = lower + span * u`
       - Balance row: `(span / span.sum()) @ u = (total - lower.sum()) / span.sum()`
       - Thermal rows (divided by `r_vec * s_t`): `((signed * span[None, :]) / (r_vec[:, None] * s_t)) @ u - t_tilde <= (rhs_row - signed @ lower) / (r_vec * s_t)`
     - Try in strict deterministic order:
       1. `method="highs"`, `options={"threads": 1}`
       2. `method="highs"`, `options={"threads": 1, "presolve": False}`
       3. `method="highs-ipm"`, `options={"threads": 1}`
       4. `method="highs-ipm"`, `options={"threads": 1, "presolve": False}`
       5. `method="highs-ds"`, `options={"threads": 1, "presolve": False, "primal_feasibility_tolerance": 1e-6, "dual_feasibility_tolerance": 1e-6}`
     - On the first solve where `res.success and np.isfinite(res.fun) and res.x is not None and np.isfinite(res.x).all()`:
       - Reconstruct `pg = lower + span * res.x[:-1]` and `t_val = max(0.0, float(s_t * res.x[-1]))`.
       - Verify primal feasibility on the ORIGINAL unscaled LP:
         - `abs(pg.sum() - total) <= 1e-5 * max(1.0, abs(total))`
         - `np.all(pg >= lower - 1e-6 * np.maximum(1.0, np.abs(lower)))`
         - `np.all(pg <= upper + 1e-6 * np.maximum(1.0, np.abs(upper)))`
         - `t_actual = max(0.0, float(np.max((signed @ pg - rhs_row) / r_vec, initial=0.0)))`
         - `t_actual <= t_val + 1e-5 * max(1.0, t_val)`
       - Return `float(max(t_val, t_actual))` if `abs(t_actual - t_val) <= 1e-5 * max(1.0, t_val)` (or `t_val` once feasibility verified)!
     - If ALL 5 fallbacks fail, raise `RuntimeError(f"Corrective dispatch failed after all scaled HiGHS fallbacks. {last_message}")`.
3. Also add a clean deterministic fallback (`presolve=False` -> `highs-ipm` -> `highs-ipm presolve=False`) inside `_day_ahead_shifted(...)` ONLY when the primary `linprog` fails with a non-infeasible numerical status (do NOT retry genuine `status == 2` infeasibility, since `make_opf_confirmation_suite` retries infeasible day-ahead draws!).

### 2. Pin `protocol_manifest_confirm_v1_1b.json` & Preserved `v1.1a` Failed Receipt (`confirmation_domains.py` + `run_sealed_confirmation.py`)
1. Point `CONFIRM_VERSION = "confirm_v1.1b"`, `CONFIRM_MANIFEST = PLAN / "protocol_manifest_confirm_v1_1b.json"`, `CONFIRM_MANIFEST_SHA256 = "eaf4ce1205a3e20c270406d3842c69baec76d1cf41636c9e32ef1a89bbe40732"`.
2. Pin & verify ALL 3 prior manifests untouched (`confirm_v1.0`: `3173c7f2...`, `confirm_v1.1`: `21838f9e...`, `confirm_v1.1a`: `3e2ea4f4...`) AND BOTH preserved failed receipts untouched:
   - `PRIOR_FAILED_RECEIPT` (`03_failed_terminal_prepare_receipt_confirm_v1_1.json`, `4acdf000...`, `state == "failed_terminal"`, `finished == {}`)
   - `PRIOR_V1_1A_FAILED_RECEIPT` (`03b_failed_terminal_shard0088_receipt_confirm_v1_1a.json`, `e7f7d7f8...`, `state == "failed_terminal"`, `"reduce" not in finished`, `"HiGHS Status 15"` in `failure["message"]`)
3. Point `RESERVATION_REGISTRY = PLAN / ".sealed_confirmation_v1_1b_reservation.json"`, matching `manifest["unlock_preconditions"]["canonical_reservation_registry"]`.
4. Bind `confirm_v1_1a_manifest_sha256` and `prior_v1_1a_failed_receipt_sha256` into `cfg`, `_live_evidence`, and `_binding` cleanly.

### 3. Unit Tests (`tests/test_confirmation_protocol.py`)
1. Add unit tests verifying `_solve_peak_overload_fallback` & `_peak_overloads_robust`:
   - Exact equivalence (`<= 1e-10`) against unmodified `linprog` across 200+ random ill-conditioned LPs spanning `1650x` line-rating ratios (`6.0` to `9900.0 MW`) and extreme shocks (`|Z| ~ 15`, `t*` from `0` to `5000`), PLUS degenerate `span == 0` (`lower == upper`) and `t_ub == 0` cases!
   - Simulated `HiGHS Status 15` monkeypatch test on `confirmation_domains.linprog`: force the first call (unscaled `method="highs"`) to return a mock failed result (`success=False, status=15, message="HiGHS Status 15: model_status is Unknown"`), verify `_peak_overloads_robust` invokes the scaled fallback chain, recovers the exact optimal `t*` to `< 1e-10`, and verifies original unscaled primal feasibility!
   - Verify `GeneralOPFTask._blackout` produces bit-for-bit identical results to `IEEE118Task._blackout` on `case57`!
2. Update manifest/receipt pins in `test_confirmation_protocol.py` for `confirm_v1.1b`, including negative tests rejecting tampered `03b_failed_terminal_shard0088_receipt_confirm_v1_1a.json` or a receipt containing `"reduce"` in `finished`.

## Verification Before Finishing
1. Run `python3 -m pytest -q ArchiveSubspaceIS/tests/` (ALL tests must pass!).
2. Verify `run_phase2_v22_study.source_provenance()["source_code_sha"] == "1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360"`.
3. Verify `verify_confirmation_unlock` passes against real `ArchiveSubspaceIS/results/phase2_dev_v22/{phase2_v22_summary.json,frozen_transfer_predictor_v22.json}` (`require_live_release=False`).
4. Verify `git diff --name-only` touches ONLY the 3 whitelisted files (besides pre-existing workflow files).
