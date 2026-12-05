Fast, targeted Tier-1 read-only audit of our new Option B(i) Stage D discovery modules (`src/models/prequential_bank.py`, `experiments/run_stage_d_discovery.py`, `experiments/dispatch_stage_d_cluster.py`, `tests/test_stage_d_and_prequential.py`).

Focus ONLY on genuine scientific / mathematical / leakage P0 bugs before we run the 18-shard Stage D discovery job on `node001-node006`:
1. `predict_obs_moments` & `log_predictive_density`: verify exact observation-predictive variance target `v_y(x) = v_f(x) + s_y^2 * (noise_var + 1e-7)` matches analytic LOO variance identically across `ExactMatern52GP`, `SAASMatern52GP`, `UniversalKrigingGP`, and `HybridUniversalKrigingGP` (no variance mismatch!).
2. `HybridUniversalKrigingGP`: verify MLL analytic gradients (`_nll_and_grad`) against finite differences, exact GLS + KKT `nonneg_rho`, exact per-fold constrained LOO, and PSD `predict(..., return_cov=True)`.
3. `_run_chronological_prequential` & `_run_full_refit_cv` & local TR test-set generation in `run_stage_d_discovery.py`: verify ZERO leakage of future labels `y[t:]` or held-out test points into normalization, hyperparameters, or local TR anchors, and verify Theorem B pathwise inequality.
4. `dispatch_stage_d_cluster.py`: verify Paper 1/2 isolation, single-threaded env vars, scoped `--task-id` dispatch, and `timeout=180` on remote `collect`.

Reply concisely with `PASS` or `NEEDS_FIX` (cite file:line ONLY for genuine P0 bugs; do not block on cosmetic/Phase-1 items).
