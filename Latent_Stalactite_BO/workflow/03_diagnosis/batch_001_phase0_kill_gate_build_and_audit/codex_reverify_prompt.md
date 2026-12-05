Perform a focused **read-only re-verification audit** of Paper 3 (`Latent_Stalactite_BO`) at `paper3/latent-stalactite-bo` (`4e24daab03b48d2df7ce9b45c37575dff529d503`), specifically verifying closure of ALL 6 P0 blockers and major P1 fixes raised in `02_codex_audit.md`:

1. **P0-1 (`gp_core.py`)**: `_safe_cholesky` now returns strictly lower-triangular `np.tril(c)`; verify `ExactMatern52GP.sample_joint` and `UniversalKrigingGP.sample_joint` produce exact target covariances.
2. **P0-2 (`arms.py`, `l15_stalactite.py`)**: Partially closed L15 gate (`0 < max(1-w_0) <= 0.25`) now supplies `Z_cand` & `gl_cand` whenever `any(w1 + w2 > 0)`, and `LOOGatedConstraintModel` fails closed on missing inputs.
3. **P0-3 (`gp_core.py`)**: `_exact_per_fold_constrained_loo` computes exact per-fold active-set constrained LOO via Schur downdate at fixed kernel hyperparameters, handles rank deficiency explicitly, and removed the discontinuous `rho > 5` reset.
4. **P0-4 (`arms.py`)**: `_SCBOTrustRegion.initialize_from_batch` initializes incumbents without advancing counters, and `update()` guards `math.isinf(best_min_viol)` cleanly.
5. **P0-5 (`run_phase0_kill_gate.py`)**: `aggregate_shards` enforces complete 120/120 cohort + unique seeds + single `code_sha256` & `budget_contract`, uses post-selection-free IUT (`vs_SCBO` AND `vs_SAAS_SCBO` CIs > 0), domain-family counting, explicit K2/K4 gates, unrounded K5 inputs, and surfaces Wilcoxon errors.
6. **P0-6 (`dispatch_phase0_cluster.py`, `run_phase0_kill_gate.py`)**: Strictly validated `run_id`, immutable per-run `repo_snapshot` (fails if already exists), strictly read-only `--dry-run`, provenance-checked shard skip, unique PID+UUID atomic temp writes, `torch.set_num_interop_threads(1)`, non-masked Paper 1/2 `stat`.

DO NOT modify any files. Run `pytest` locally and check any edge cases in the modified lines.
Return:
- **Verdict**: `PASS` | `NEEDS_FIX`
- **Remaining P0 count & details** (0 if all closed)
- **Remaining P1 count & concise notes**
