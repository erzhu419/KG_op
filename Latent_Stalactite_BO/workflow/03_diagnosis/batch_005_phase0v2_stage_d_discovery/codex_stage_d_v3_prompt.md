Read-only math & integrity audit of Paper 3 Phase 0v2 Stage D v3 updates in `/home/erzhu419/mine_code/KG_op/Latent_Stalactite_BO`.

Inspect strictly:
1. `src/models/prequential_bank.py`:
   - `CalibratedIsoUKGP`: analytical MAP gradients, exact KKT `rho >= 0` nesting (reduces bit-for-bit to `h_low=None` when `rho=0`), exact per-fold constrained LOO, PSD covariance & `sample_joint`, and `predict_obs_moments` alignment.
   - `HybridUniversalKrigingGP`: analytical MAP gradients for total signal variance `log(sf2_z + sf2_amb)` + `log(sn2)` + `log(ls_z, ls_amb)`.
   - `student_t_log_predictive_density`: exact normalization (`df > 0`), numerical stability, compatibility with exact pathwise Theorem B.
   - `PrequentialExpertWeights`: multi-null family (`null_indices=(0, 1)`) exact log-space mixture & null-family mixture tracking under extreme shifts.
2. `experiments/run_stage_d_discovery.py` and `experiments/stage_d_discovery_summary.json` (`schema_version=3`, `sha=952c391cad31cb4a`):
   - Verify ZERO future leakage in chronological prequential scoring (`burn_in=8`, `preq_df=5.0`), ZERO leakage of StochNet deterministic `c3` into `expensive_con_indices`, and consistency between `stage_d_discovery_summary.json` and `workflow/03_diagnosis/batch_005_phase0v2_stage_d_discovery/01_handoff.md`.
   - Verify archived Phase 0 v1 (`src/models/gp_core.py`, `src/models/l15_stalactite.py`, `experiments/run_phase0_kill_gate.py`) was NOT modified.

Return a concise verdict (`PASS` or `NEEDS_FIX`) with exact `file:line` citations for any concrete mathematical, leakage, or ledger issue.
