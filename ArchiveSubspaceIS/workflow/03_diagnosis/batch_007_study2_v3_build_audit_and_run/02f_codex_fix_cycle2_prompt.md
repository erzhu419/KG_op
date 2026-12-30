# Neon Surgical Harness Contract — Study 2 (`v3`) Fix Cycle 2 (Final 1 P0 + 2 P1 Cleanup)

Please respond strictly in **English**.

## 1. Mission & Strict Whitelist
Resolve the exact **1 P0 and 2 P1** findings reported in `ArchiveSubspaceIS/workflow/03_diagnosis/batch_007_study2_v3_build_audit_and_run/02e_codex_recheck_audit.md` so our next independent read-only audit returns **`PASS_ZERO_P0_P1`**.

### STRICT FILE WHITELIST (ZERO DRIFT)
You MAY edit ONLY these 5 files inside `ArchiveSubspaceIS/study2/`:
- `ArchiveSubspaceIS/study2/src/study2_is/scoring_v3.py`
- `ArchiveSubspaceIS/study2/src/study2_is/angle_sweep.py`
- `ArchiveSubspaceIS/study2/src/study2_is/domains.py`
- `ArchiveSubspaceIS/study2/scripts/run_study2_prospective.py`
- `ArchiveSubspaceIS/study2/tests/test_study2_v3.py`

**STRICTLY FORBIDDEN (0 BYTES DIFF)**: `ArchiveSubspaceIS/src/`, `ArchiveSubspaceIS/scripts/`, `ArchiveSubspaceIS/tests/`, `ArchiveSubspaceIS/study2/manifests/`, `MetaPrior_FourPillars/`. DO NOT download `pglib_opf_case200_activ.m`.

---

## 2. Exact Surgical Fixes (3 Items Only)

### Fix 1 (P0) — Exact Direct MSE Computation & Strict Undefined-Denominator Fail-Closed (`scoring_v3.py`, `test_study2_v3.py`)
- Replace variance-plus-squared-bias MSE reconstruction (`var(x) + (mean(x) - ref)**2`) with exact direct squared-error averaging `np.mean((x - ref)**2, axis=-1)` (so identical values produce exact `0.0`, NEVER `2.47e-32` / `9.18e-41` floating-point noise!).
- Define a strict denominator floor `DENOM_ZERO_TOL = 1e-24`: whenever any MC reference MSE denominator is `<= DENOM_ZERO_TOL` or non-finite in the point estimate OR in ANY sampled bootstrap replicate, set that ratio/bound to `np.nan` (`None` in JSON) and **fail closed** (`passed = False`) on the affected gate (`S2-2`, `S2-3`, `S2-5`)!
- Add the exact deterministic regression test from the audit: 80 zero-valued MC replays + a 20,000-row reference bank with one loss of `120` -> verify `S2-5` fails closed (`passed == False`, undefined bound `None`) instead of passing on `1e-32` noise!

### Fix 2 (P1) — Eliminate `2.6×` Finite Reference-Bank Double-Counting via Exact Dual-Component Conservative Envelope (`scoring_v3.py`, `angle_sweep.py`, `test_study2_v3.py`)
Apply the exact Law-of-Total-Variance decomposition (ZERO double-counting!):
- For every performance (`_performance`), decision (`S2-4`), and angle-discrimination (`angle_sweep.py`) estimand, compute TWO individually variance-exact (`<= 1.00×` analytical variance!) bootstrap distributions:
  1. **Population Task-Cluster Bootstrap (`cluster_draws`)**: Resample intact independent tasks `(replays_t, ref_t[0])` with replacement (NO inner replay or reference-bank resampling!). By standard cluster bootstrap theory, for independent tasks `(replays_t, ref_t)`, `Var(cluster_draws) / Var_analytical = 1.00×` (automatically capturing between-task + replay + finite-bank variance ONCE!).
  2. **Conditional Fixed-Task Within-Task Bootstrap (`conditional_draws`)**: Hold the $T$ tasks FIXED (equal weight $1/T$, NO task resampling!), and jointly resample per-task replays AND shared reference-bank blocks `ref_t[b]` ONCE per replicate! By Law of Total Variance, `Var(conditional_draws) = Var_within <= Var_total` (`<= 1.00×`, ZERO double-counting!), while catching zero-between-task-variance / shared-bank sensitivity (such as the `P0-02` `[-1, +2]` fixture and `P1-03` shared reference-bank label flips!).
- Define the binding confidence interval as the conservative union envelope:
  - `binding_lcl = min(cluster_lcl, conditional_lcl)` (or `None` if either is undefined)
  - `binding_ucl = max(cluster_ucl, conditional_ucl)` (or `None` if either is undefined)
  - Also report `cluster_ci95` and `conditional_fixed_task_ci95` explicitly in the summary output for full transparency!
- Verify BOTH requirements in `test_study2_v3.py`:
  1. On a 64-panel × 1,000-draw (or 96-panel) independent-task analytical variance fixture for BOTH `S2-4` paired regret AND `_performance` MSE ratio (with genuine independent per-task finite-bank noise AND replay noise!), verify `mean(cluster_var) / analytical_var` is close to `1.0` (e.g. inside `[0.70, 1.35]`, NEVER `2.6×`!) AND `mean(conditional_var) / analytical_var <= 1.25`!
  2. On the `P0-02` degenerate fixture (`cluster_ci = [-1, -1]`, `conditional_ci = [-1, +2]`), verify `binding_ci = [-1, +2]` and **`S2-4` FAILS (`passed == False`)**!
  3. On `P1-03` angle sweep, verify shared-bank label flip propagates into `conditional_lcl` and fails closed when reference uncertainty destroys concordance!

### Fix 3 (P1) — Preserve Incremental Calibration Progress & Exact Failure Coordinates During `prepare` (`domains.py`, `run_study2_prospective.py`, `test_study2_v3.py`)
- During `--stage prepare`, write atomic incremental checkpoint files under `<out_dir>/prepare_progress/` immediately after EACH regime's calibration and archive generation completes (recording exact `policy_evaluations`, `solver_fallbacks`, calibrated `sigma`/`c0`, and `resolved_winners`).
- Track the active `(regime, sub_stage, task_id, bisection_sigma, completed_regimes, completed_policy_evaluations)` in a structured progress state passed into calibration/preparation; if ANY exception occurs during `prepare`, write a rich atomic failure receipt preserving all already-completed regime calibration ledgers AND exact failure coordinates (`failing_regime`, `failing_sub_stage`, `failing_task_id`, `failing_bisection_point`, `completed_policy_evaluations`, `exception_type`, `exception_message`).
- Add a unit test injecting a second-regime calibration failure and verifying that (a) the first regime's completed calibration ledger and policy evaluation count are preserved on disk, and (b) the failure receipt records exact failing regime, sub-stage, task ID, and bisection point!

---

## 3. Verification Before Finishing
1. Run `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest ArchiveSubspaceIS/study2/tests/test_study2_v3.py -q`
2. Run `PYTHONDONTWRITEBYTECODE=1 python3 -m pytest ArchiveSubspaceIS/tests/ -q`
3. Verify `git diff --exit-code 14ac04dc8908cfb9348d144880ae72bc534d6a69 -- ArchiveSubspaceIS/src ArchiveSubspaceIS/scripts ArchiveSubspaceIS/tests` is empty (`0 bytes`) and `MetaPrior_FourPillars` is untouched.
4. Report exact test counts, measured variance ratios on the analytical `S2-4` and `_performance` fixtures, and updated Study 2 executable SHA-256.
