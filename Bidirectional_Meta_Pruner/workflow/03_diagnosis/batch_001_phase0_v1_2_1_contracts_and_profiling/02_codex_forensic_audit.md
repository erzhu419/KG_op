# Codex Local Read-Only Forensic Audit Record — Batch 001 (Phase 0)

## Pass 1 (2026-11-29 01:25–01:27, `reasoning_effort=high`, `read-only`)
- **Verdict**: `BLOCKERS_FOUND` (3 `P0_BLOCKER`, 6 `P1_BUG`).
- **Concrete Findings**:
  1. `P0_BLOCKER` — `calibration.py:318` defaulted `feasibility_verified=True`; `track_a_2sp_cflp.py:1350` allowed `+1e-5` positive slack above $L_i + \varepsilon_{\mathrm{opt}}$.
  2. `P0_BLOCKER` — `bidirectional_loop.py:275,294` kept pre-repair/pre-redraw `SamplingSemantics` and labeled arbitrary custom global kernels `BOX_UNIFORM`.
  3. `P0_BLOCKER` — `budget_guard.py:358,376-381` exposed `spend_verification_risk=False` and allowed zero/negative/NaN statistical risk without spending ledger.
  4. `P1_BUG` — `bidirectional_loop.py:286` could replace global draws under `hard_inner_shrinkage` while keeping `is_global=True`.
  5. `P1_BUG` — `l1_parametric_law.py:77` & `track_a_2sp_cflp.py:314` claimed unconditional permutation equivariance without guarding tied/rounded-equal item features.
  6. `P1_BUG` — `budget_guard.py:167-201` clamped incoherent `p_R > 1` and returned `hit_count=1`, `expected_cost_ratio=0.0` at `rho=0`.
  7. `P1_BUG` — `explicit_cuts.py:1114` & `l1_parametric_law.py:149` biased rejection acceptance rates using full batch size against early stopping.
  8. `P1_BUG` — `phase0_tracka_profiling.py:560-587` fabricated timeout counter from synthetic record, omitted ref solve from ledger, and incremented warmstart failure counters unconditionally.
  9. `P1_BUG` — `track_a_2sp_cflp.py:1056,1065` substituted `0.0` for non-finite / missing-primal HiGHS residuals.

## Remediation Pass 1 + Pass 2 (Neon Direct Edits)
- Fixed all 9 findings plus 5 secondary micro-edge-cases surfaced on Codex Pass 2 (failed repair semantics retention, atomic pre-mutation budget/risk validation with zero tolerance loophole, strict `[0,1]` & `kappa*p <= rho`, full-batch acceptance + Haldane exact UMVUE for `n >= 2`, and internal LP verification calls/samples inside `find_epsilon_opt_witness` added to `cost_ledger`).
- Added regression tests covering all 9 findings in `tests/test_g0_contracts.py` and `tests/test_tracka_highspy.py` (**29/29 passed in 7.82s**).
- Refreshed `experiments/phase0_tracka_12fac_profile.json` (`oracle_calls=92`, `verification_samples=648`, real observed `time_limit=0.05s` solve, separate `synthetic_contract_audits`).

## Final Sign-Off (2026-11-29 01:37, `reasoning_effort=medium`, `read-only`)
- **Verdict**: **`PASS_WITH_MINOR_NOTES`** (All 9 items verified closed; minor note only that Codex read-only run did not re-execute Python itself — Neon executed and verified `pytest` 29/29 + `phase0_tracka_profiling.py` exit code 0).
