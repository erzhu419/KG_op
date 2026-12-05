# Paper 3 (`Latent_Stalactite_BO`) — Round 1 Post-Build Audit & Phase 0 Kill-Gate Clearance Brief

> **GitHub Repo / Branch / Commit**: `https://github.com/erzhu419/KG_op/tree/paper3/latent-stalactite-bo/Latent_Stalactite_BO`  
> **Pushed Commit SHA**: `4e24daab03b48d2df7ce9b45c37575dff529d503` (strictly isolated from frozen Paper 1 `SC-OLH-KG` and frozen Paper 2 `Bidirectional_Meta_Pruner`)  
> **Verification Status**: `pytest` **14/14 PASSED (0 warnings)** including 6 targeted P0 regression tests; cluster `submit-cpu-batch --dry-run` verified (`120` shards across `node001–node006`, `vram=0`, `global_waves=1`, immutable per-run snapshot).

---

## 1. Context & Strategic Objective
Across our `KG_op` portfolio:
- **Paper 1 (`SC-OLH-KG`)** is frozen (high-dim chance-constrained simulation optimization via 12D public quotient $\psi(x)$ + certification-aligned multi-slot KG).
- **Paper 2 (`Bidirectional_Meta_Pruner`)** is frozen (`96f1fe19`, white-box recurring MILP three-regime theory + `OptSet-Loc`). Paper 2's EC.7 diagnostic showed that **Layer-0 raw-coordinate black-box box constraints fail (`37.5%` feasibility vs `100%` SCBO on Rover56D)**.
- **Paper 3 (`Latent_Stalactite_BO`)** tests the resurrected hypothesis from our cross-project diagnosis: in **high-dimensional constrained black-box & stochastic simulation optimization ($d = 50\text{–}60$, narrow feasible volume `0.1%–1.7%`)** with an abundant low-purity constraint channel (`Stalactite`) and scarce high-purity oracle (`Stalagmite`), **lifting Stalactite–Stalagmite duality from Layer 0 to a domain-agnostic Layer-1.5 latent constraint manifold with exact LOO-LPD gated latent co-kriging** can beat equal-total-cost modern SOTA (`SCBO`, `SAAS-SCBO`) and naive MF-BO (`MF-Joint-L15`) while maintaining **decoy-objective immunity** and **empirical zero negative transfer**.

Before investing in a full confirmation campaign or manuscript, we built a **brutally fair Phase 0 Anti-Cheating Kill-Gate** eliminating all 4 flaws found in an earlier toy probe (`Probe 3D`):
1. **No hand-coded polynomial basis**: Replaced `[X, (X-0.5)^2]` with a domain-agnostic PyTorch **Group-Sparse Huber Bottleneck MLP + autograd Active Subspace** $\hat{U} \in \mathbb{R}^{d \times r_{\mathrm{eff}}}$.
2. **Strict Equal-Total-Cost Accounting**: Every pure high-fi baseline (`SCBO`, `SAAS-SCBO`) runs to $N_{\mathrm{hi}} = 80$, giving exact equal-cost comparisons against $N_{\mathrm{hi}} = 40 + N_{\mathrm{low}} = 600$ at $c_{\mathrm{hi}}/c_{\mathrm{low}} \in \{500, 100, 50, 30, 15\}$ plus `equal_nhi_40`.
3. **Strong Modern Baselines & Whole-Policy Contrasts**: 6 matched arms (`SCBO`, `SAAS-SCBO`, `MF-Joint-L15`, `Layer0-Gated-CK`, `HardFilter-L15`, `L15-Stalactite-SCBO`) sharing identical `X_init`, identical `n_cand = 800`, and fail-closed `OracleMeter`.
4. **Principled Gating (Zero Magic Thresholds)**: Replaced ad-hoc $t$-stat shrinkage with **exact per-fold active-set constrained Universal Kriging LOO** + strictly concave **LOO-LPD Bayesian Stacking** (Yao et al. 2018) across $\{\mathcal{M}_0\text{ (ambient SCBO)}, \mathcal{M}_1\text{ (latent subspace)}, \mathcal{M}_2\text{ (latent co-kriging)}\}$ with conservative null prior $\kappa_{\mathrm{cons}} = 1.5$.

---

## 2. Benchmarks & Calibrated Properties (12 Cells × 10 Paired Seeds = 120 Cluster Shards)
1. **`CoupledTrig50D`** ($d=50, m=4$, sparse non-poly trig + cross-terms): `vol = 1.66%`, decoy `f_corr = +0.13`, `g_corr = +0.66 (R1) / +0.65 (R2, 84% fake-feas) / +0.01 (R3)`.
2. **`RotatedRing50D`** ($d=50, m=4$, dense Haar-orthogonal 10D subspace, ZERO coordinate sparsity): `vol = 1.57%`, decoy `f_corr = +0.13`, `g_corr = +0.65 (R1) / +0.61 (R2, 91% fake-feas) / -0.00 (R3)`.
3. **`Rover56D_MF`** ($d=56, m=3$, real-physics clamped cubic B-spline trajectory): fine $N_t=200$ + steep terrain hills vs coarse $N_t=24$ + terrain-blind Euclidean decoy length. `vol = 0.10%`, `g_corr = +0.71 (R1) / +0.70 (R2 biased map, 95% fake-feas) / -0.02 (R3 smooth orthogonal wrong physics, internal R^2 ~ 0.99)`.
4. **`StochNet60D_MF`** ($d=60, m=4$, real-OR stochastic inventory-fulfillment network): $r_{\mathrm{hi}}=200$ vs per-point independent $r_{\mathrm{low}}=4$ Monte Carlo reps (natural $50\times$ cost ratio) + deterministic holding-cost decoy proxy (`f_corr = -0.60`). `vol = 0.24%`, `g_corr = +0.90 (R1) / +0.86 (R2 biased forecast, 97% fake-feas) / -0.01 (R3 smooth wrong physics)`.

---

## 3. Tier-1 Codex Forensic Audit & Resolution (All 6 P0s Fixed Before Launch)
Our first Codex (`gpt-6.2-sol @ ultra`) read-only forensic pass caught 6 genuine P0 bugs — ALL fixed in `4e24daab` with dedicated regression tests (`14/14` passing):
- **P0-1**: `cho_factor` upper-triangle corruption in joint TS -> fixed via `np.tril(c)` + empirical covariance regression test.
- **P0-2**: Partially closed L15 gate withholding `Z_cand/gl_cand` -> fixed so all positive-weight components always receive inputs; proposal gate controls only corridor refinement & anchor.
- **P0-3**: Full-data slope active set leaked into LOO + discontinuous `rho > 5` reset -> replaced with exact Schur-downdate per-fold active-set constrained LOO (verified to `1e-10` on sign-flip folds) and smooth `rho >= 0` KKT.
- **P0-4**: `inf - inf = nan` in `_SCBOTrustRegion` on infeasible improvements + init points advancing counters -> fixed via `initialize_from_batch` + explicit `math.isinf` guard.
- **P0-5**: Aggregator allowing incomplete cohort `GO` & post-selection K1 bootstrap -> hardened to fail-closed 120/120 cohort + provenance check + Intersection-Union Test (`vs_SCBO` AND `vs_SAAS_SCBO` CIs > 0) + 3-domain-family counting + explicit K2/K4/K5 checks.
- **P0-6**: Mutable cluster sync & dry-run side effects -> hardened to immutable per-run `repo_snapshot`, read-only `--dry-run`, validated `run_id`, provenance-checked skip, unique PID+UUID atomic writes, and Torch intra+interop=1 threads.

---

## 4. Specific Questions for ChatGPT Web `6 Pro` Max (Pre-Launch Phase 0 Audit)
Please perform a ruthless senior-referee & methodological audit of the pushed Phase 0 Kill-Gate code (`4e24daab`) and attached `ROADMAP.md` + `01_kill_gate_spec.md` BEFORE we execute the 120-shard cluster run:
1. **Launch Clearance (`GO` / `CONDITIONAL_GO` / `HOLD`)**: Are there any remaining P0 scientific, mathematical, or fairness flaws in our Phase 0 Kill-Gate code (`gp_core.py`, `l15_stalactite.py`, `arms.py`, `benchmarks/*`, `run_phase0_kill_gate.py`) that would invalidate a GO/KILL decision?
2. **Fairness & Anti-Cheating Check**:
   - Is our gradient-refined 16-point corridor proposal in `L15-Stalactite-SCBO` & `HardFilter-L15` (0 extra oracle calls, inside fixed `n_cand = 800`) completely fair relative to `SCBO` / `SAAS-SCBO`, OR should pure high-fi arms also get an analogous GP-surrogate-optimized inner candidate slice (or should we ablate `L15-NoCorridorGrad` as well)?
   - Are `Rover56D_MF` and `StochNet60D_MF` credible enough for a Phase 0 Kill-Gate, and what real public benchmark (e.g., Mopta08 124D 68-constraint, real-physics PDE/SimOpt) should we target for Phase 1 IF Phase 0 passes?
3. **Mathematical & Theoretical Sharpening**:
   - Is our fixed-hyperparameter LOO-LPD stacking gate (`M_0`, `M_1`, `M_2` with `conservative_null_prior = 1.5`) mathematically strong enough to anchor a clean *Operations Research* / *NeurIPS* finite-sample zero-negative-transfer theorem, or do you recommend a sharper provable gating formulation for Phase 1?
   - Any refinements to our pre-registered **K1–K5 Kill-Gate criteria** before we press run on `node001–node006`?
