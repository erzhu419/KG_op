# Read-Only Verification of Round 2 Scientific Code & Test Updates

Please perform a fresh, independent **READ-ONLY** code and test verification of the Bayesian optimization research codebase under `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/` (comparing committed `paper3/causal-blanket-fnbo` `4fc4315282bb46192699a480c73ba26b1f7e719c` against `099d7835467ba15db8a29c2c6d9f9e2a6cdc788b`).

## Scope
Inspect ONLY `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/`:
- `candidate2_causal_blanket/src/models/causal_blanket_gp.py`
- `candidate2_causal_blanket/experiments/run_c2_qual_probe.py`
- `candidate2_causal_blanket/experiments/dispatch_c2_cluster.py`
- `candidate2_causal_blanket/docs/01_literature_and_theory_brief.md`
- `candidate2_causal_blanket/tests/test_c2_wiring_and_contracts.py`

## Verification Checklist (8 Round-1 Items)
1. Confirm `network_benchmarks.py`, `fnbo_arms.py`, and `workflow/ROADMAP.md` were NOT modified.
2. **C2-P0-1**: Verify `aggregate_c2_qual_probe` enforces the frozen 60-shard qualification matrix (`seeds 0..9` unique, `B=50, n_init=15, t_warm=10, n_cand=384`), independently recomputes canonical `jobs_sha256`, and labels `allow_custom_cohort=True` runs strictly as `TEST_COHORT_NON_QUALIFYING`.
3. **C2-P0-2**: Verify `_verify_arm_receipt` validates strict finite numeric arrays (rejecting `null`/`bool`/`NaN`/`Inf`), re-evaluates `benchmark.evaluate_batch(X_obs)` to `< 1e-12` for all 4 simulator outputs (`Y_obs`, `f_obs`, `g_exp_obs`, `g_cheap_obs`), checks `X_obs in [0, 1]` and `g_cheap <= 1e-12`, and checks `Phi` to `< 1e-12`.
4. **C2-P0-3**: Verify `student_t_log_predictive_density` raises `ValueError` on non-positive `var_obs` or non-finite inputs, and `_verify_arm_receipt` checks `(M, 3)` finite moment shapes, positive variances, `n_train == step_idx`, density/weight replay, cached `theorem_b_slack` parity (`< 1e-10`), and `theorem_b_hold_all_nodes`.
5. **C2-P0-4**: Verify `compute_code_sha256` and `_verify_committed_branch_digests` hash all eligible `.py` files identically and `stage_and_submit_c2` exports the snapshot cleanly from `git archive <git_sha>` instead of the local working directory.
6. **C2-P1-1**: Verify CLI `aggregate` exits `2` on `INVALID_COHORT` without publishing a summary, and `collect_c2` uses `cd ...;` under `set -euo pipefail`, cleans up failed claim dirs, and supports checksum-verified download retry if remote aggregation already completed.
7. **C2-P1-2**: Verify `_write_json_exclusive` uses strictly exclusive atomic file creation (no overwrite fallback) and `--use-total-cores` is removed from `dispatch_c2_cluster.py`.
8. **C2-P1-3 & C2-P1-4**: Verify Theorem B tolerance is `-1e-10` in both code & replay, and `01_literature_and_theory_brief.md` accurately states `60/60 Safe-CB-FNSCBO runs`, the exact hybrid-advantage bound in Theorem 2(2), and clean-node insulation in Theorem 2(3)(a).
9. Run read-only deterministic verification tests (no live cluster submission or multi-seed sweeps).

## Required Output
- Per-item status (`C2-P0-1..4`, `C2-P1-1..4`: `CLOSED` / `OPEN` with file+line references)
- Any remaining `P0` / `P1` / `P2` findings
- Final line: `TIER1_VERDICT: PASS` (if `P0 == 0` and `P1 == 0`) or `TIER1_VERDICT: NEEDS_FIX`.
