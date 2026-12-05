# Focused Read-Only Verification of Final 2-Line Closure (`C2-P0-2`, `C2-P0-3`)

Inspect ONLY the diff from `4fc4315282bb46192699a480c73ba26b1f7e719c` to `paper3/causal-blanket-fnbo` HEAD in `/home/erzhu419/mine_code/KG_op` (`candidate2_causal_blanket/src/models/causal_blanket_gp.py`, `candidate2_causal_blanket/experiments/run_c2_qual_probe.py`, `candidate2_causal_blanket/tests/test_c2_wiring_and_contracts.py`).

## Verify ONLY these 2 remaining items from Round 2 audit (`02_codex_audit.md`):
1. **C2-P0-2**: Confirm `_verify_arm_receipt` enforces `<= 1e-12` on BOTH `gc_obs` and replayed `gc_sim`, computes qualification metrics (`compute_trajectory_metrics`) from replayed simulator outputs `(f_sim, ge_sim, gc_sim)`, uses `Y_sim` in Student-$t_5$ replay, and checks cached metrics with `rel_tol=0.0, abs_tol=1e-9`.
2. **C2-P0-3**: Confirm `student_t_log_predictive_density` rejects non-finite (`NaN`, `+Inf`, `-Inf`), non-positive (`<= 0`), and `bool` `df` values with `ValueError`.
3. Confirm no other source files were altered and deterministic tests cover both items cleanly.

End with `TIER1_VERDICT: PASS` (if both items are closed with 0 P0 / 0 P1) or `TIER1_VERDICT: NEEDS_FIX`.
