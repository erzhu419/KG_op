# Independent Post-Build Read-Only Forensic Audit — `ArchiveSubspaceIS` Phase 1 (`batch_002_phase1_core_build`)

You are an **independent `read-only` forensic code and statistical auditor** (separate clean session; DO NOT modify any file). Respond strictly in **English**.

## Audit Scope
Inspect EVERY source file in `ArchiveSubspaceIS/`:
- `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2.json`
- `ArchiveSubspaceIS/src/archive_subspace_is/{__init__.py,subspace.py,gates_and_estimators.py,baselines.py}`
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/{__init__.py,ieee_corrective_opf.py,kf49_nonlinear.py,supply_recourse.py}`
- `ArchiveSubspaceIS/scripts/run_phase1_dev_study.py`
- `ArchiveSubspaceIS/tests/{test_core_theory_and_invariance.py,test_benchmarks_physics.py,test_runner_smoke.py}`

## Mandatory Forensic Audit Checklist (Flag concrete code bugs/leaks/bias as P0; ignore stylistic nitpicks!)
1. **Sealed-Split & Data-Hygiene Integrity**:
   - Verify NO code path can access `pglib_opf_case300_ieee.m` or Kenneth French dates `>= 2011-01-01` during dev (`PermissionError` guards actually enforced).
   - Verify `0` changes outside `ArchiveSubspaceIS/` (frozen `MetaPrior_FourPillars/` untouched).
   - Verify IEEE-118 spatial covariance is strictly PD (`min_eig > 0` without clipping) and KF49 uses standard unpermuted column ordering for Cholesky.
2. **Mathematical Unbiasedness, Budget Fairness & Anti-Cheating**:
   - Check `gates_and_estimators.py`: is Stage-1 pilot strictly independent of Stage-2 integration draws? Are ALL pilot calls strictly charged inside `B` (`n0 + n2 == B`)? Is `W = phi_k / q` computed over the FULL realized mixture (including defensive mass `alpha` and all nonzero arms)? Is `crossfit_prob_cv` strictly out-of-fold with `[0.0, 0.01]` clipping? Does `weighted_ru_cvar` minimize unnormalized RU objective cleanly?
   - Check `subspace.py`: does `select_rank_wishart_interlacing` collapse exact antithetic / shared copies into independent base groups cleanly? Does `M2_indep_block_symmetrized_sq_excess` split whole base groups at a fixed threshold? Is `fit_archive_modes` free of target leakage?
   - Check `baselines.py`: is `omc_structural_trigger_is` mathematically exact (with `defensive_alpha=0.0` disabling `W-1` CV, and `defensive_alpha=0.10` enabling it)? Is `deo_murthy_ssis` exact and unbiased (exact inverse & Jacobian on every row)? Is `archive_projected_ce_is` a fair matched-information competitor (same `U_hat`, same `h_min=3`, same `alpha=0.10`, same clipped CV)? Are `axis_aligned_*` and `unimodal_*` matched fairly?
3. **Runner, Sharding, R&S Budget Accounting & Scorecard Accuracy (`run_phase1_dev_study.py`)**:
   - Verify deterministic `SeedSequence` CRN pairing across arms within each replay and independence across replays.
   - Verify R&S calls are charged honestly (both `calls_per_policy` and `total_calls`), and verify whether `focused_G_C` pilot in R&S shares one pilot across policies vs per-policy and whether that is accounted accurately without giving `focused_G_C` hidden free evaluations!
   - Verify `prepare` / `run` / `reduce` locking, no race conditions across 40+ parallel cluster workers, no NaN/Inf serialization, and verify both `v1_original_gates` and `v2_scorecard` match `protocol_manifest_v2.json` accurately (including exact one-sided 95% Clopper–Pearson LCL and pooled + equal-task harmonic VRF without selective task dropping!).
   - Estimate full cluster run time (`n_archive=12, n_targets=12, dev_replays=80, null_replays=200`) across 40–60 CPU workers and flag any performance bottleneck or OOM hazard!

## Required Structured Convergence Output (at end of reply)
- List concrete issues strictly tagged `P0` (blocking math/leak/bias/budget/race bug), `P1` (important improvement), `P2` (minor).
- `P0_COUNT: <int>`
- `P1_COUNT: <int>`
- `new_direction_proposed: yes|no`
- `disagreement_status: aligned|minor|ping_pong`
- `goal_achieved: no`
- `verdict: milestone_passed | needs_targeted_fix`
