You are performing a strict **read-only forensic code, math, and anti-cheating audit** of Paper 3 (`Latent_Stalactite_BO`), located exclusively inside `/home/erzhu419/mine_code/KG_op/Latent_Stalactite_BO` (pushed to branch `paper3/latent-stalactite-bo` @ `b629eacfb9395a8898f6b28b7e5a471abeccbf6b`).

DO NOT modify any files. DO NOT touch `SC-OLH-KG/` or `Bidirectional_Meta_Pruner/`. Focus ONLY on concrete code, math, fairness, leakage, cost-accounting, and cluster-execution facts inside `Latent_Stalactite_BO/`.

### Audit Checklist (Check Primary Code Line-by-Line!)
1. **Anti-Cheating & Basis Neutrality (`src/models/l15_stalactite.py`, `src/optimizers/arms.py`)**:
   - Confirm ZERO hand-coded polynomial basis (`[X, (X-0.5)^2]`) or benchmark-specific shortcuts exist in `L15ManifoldEncoder` or `L15-Stalactite-SCBO`.
   - Audit `_propose_l15_corridor_points` and candidate pool generation across all 6 arms: is `len(X_cand) == n_cand` strictly enforced across all 6 arms? Is there any unfair candidate-pool advantage, oracle bypass, or subtle information leakage between `X_low`, `X_init`, `shared_l15_encoder`, and `OracleMeter`?
2. **Mathematical Correctness (`src/models/gp_core.py`, `src/models/l15_stalactite.py`)**:
   - Audit analytical gradients in `ExactMatern52GP`, `SAASMatern52GP` (Half-Cauchy Jacobian & lengthscale transform), and `UniversalKrigingGP` (profiled MLL envelope-theorem gradient when `nonneg_rho=True`).
   - Audit `_dubrule_loo` and `_exact_universal_loo_with_nonneg_rho` (check edge cases: small `n`, constant `h_vec`, `rho <= 0` active boundary, numerical stability of `Q_ii`, and whether `loo_var` matches noisy observation predictive variance $v_{-i} = \mathrm{Var}(y_i \mid y_{-i})$ consistently across `M_0`, `M_1`, `M_2`!).
   - Audit `solve_loo_stacking_weights` and `LOOGatedConstraintModel` (is `lp0/lp1/lp2` on identical scale? Does the conservative null prior behave properly under `R3` smooth wrong physics and `R1/R2` aligned/shifted regimes?).
3. **Fairness of Strong Baselines & Equal-Cost Accounting (`src/benchmarks/base.py`, `src/optimizers/arms.py`, `experiments/run_phase0_kill_gate.py`)**:
   - Verify `SCBO` and `SAAS-SCBO` are faithful, uncrippled implementations (check TR update, anisotropic lengthscales, perturbation mask, joint Cholesky TS).
   - Verify `MF-Joint-L15`, `Layer0-Gated-CK`, `HardFilter-L15` are clean single-factor ablations with zero unintended bugs (e.g., check `MF-Joint-L15`'s TR lengthscales, anchor selection, and `nonneg_rho=False` behavior).
   - Verify `OracleMeter.snapshot_at_cost` and `aggregate_shards` compute exact equal-total-cost metrics at `ratio_500, ratio_100, ratio_50, ratio_30, ratio_15, equal_nhi_40` and valid paired bootstrap / Wilcoxon tests (note: check sign convention — LOWER `penalized_best_obj` is BETTER!).
4. **Benchmark Soundness (`src/benchmarks/nonpoly_50d.py`, `rover_56d_mf.py`, `stochnet_60d_mf.py`)**:
   - Check for bugs, NaNs, broken scales, ceiling inversions (`f_infeas_ceiling`), or accidental leakage between low-fi and high-fi RNGs or benchmark attributes.
5. **Cluster Execution Contract (`experiments/dispatch_phase0_cluster.py`, `experiments/run_phase0_kill_gate.py`)**:
   - Confirm `submit-cpu-batch` targeting `node001..node006`, `vram=0`, single-threaded `OMP/MKL/OpenBLAS/Torch = 1`, zero interference with Paper 1 / Paper 2, and clean shard skip/atomic-write idempotency.

### Required Output Format
Return a crisp structured report with:
- **Verdict**: `PASS` | `NEEDS_FIX`
- **P0 Blockers** (must fix before running Phase 0 cluster Kill-Gate — exact file + line numbers + concrete failure mode)
- **P1 Important Findings** (exact file + line numbers + recommended surgical fix)
- **Verified Clean Checks** (brief bullet list of verified items + pytest result)
