# Paper 3 (`Latent_Stalactite_BO`) — Phase 0 Anti-Cheating Kill-Gate Specification

## 1. Motivation & Exact Gaps Closed Over `Probe 3D`
An exploratory diagnostic (`Probe 3D`) in an external concept study suggested that lifting Stalactite–Stalagmite duality from Layer 0 (raw 50D coordinates, which failed with `-79.8%` negative transfer and `37.5%` Rover feasibility in Paper 2 EC.7) to **Layer 1.5 (sparse latent constraint manifold)** with gated co-kriging can break the high-dimensional constrained BO barrier. However, direct line-by-line audit of `Probe 3D` exposed **4 fatal reviewer vulnerabilities**:
1. **Hand-coded quadratic basis cheating (`_poly2_diag = [X, (X-0.5)^2]`)**: Matched `NonConvex50D_Ring` algebraically and stalled on non-polynomial `CoupledTrig50D` (`CI [-0.41, +0.60]` vs `HardFilter`).
2. **Unbilled low-fidelity evaluations (`N_low = 1200` free)**: Pure high-fi baselines only received `N_hi = 40` with zero equal-total-cost accounting across realistic cost ratios $c_{\mathrm{hi}}/c_{\mathrm{low}}$.
3. **Weak baselines**: Used isotropic GP + fixed `0.14` Gaussian jitter instead of faithful **SCBO** (Eriksson & Poloczek 2021), **SAASBO** (Eriksson & Jankowiak 2021), and **Joint Multi-Fidelity BO**.
4. **Heuristic gating (`1 - 2.25/t^2` if `corr > 0.15`)**: Ad-hoc threshold with no finite-sample zero-negative-transfer proof; residual GP still ran in raw 50D space.

**Phase 0 of Paper 3 eliminates ALL FOUR red flags** before spending significant confirmation compute or claiming any paper thesis.

---

## 2. Proposed Method (`L15-Stalactite-SCBO`)

### 2.1 Domain-Agnostic Layer-1.5 Stalactite Manifold (`src/models/l15_stalactite.py`)
- **ZERO hand-coded polynomial features**.
- Multi-task **Group-Sparse Huber Bottleneck MLP** in PyTorch (`torch.set_num_threads(1)`):
  $$z(x) = W_1 (x - 0.5) \in \mathbb{R}^{r}, \qquad \hat{g}_{\mathrm{low}}(x) = \mathrm{MLP}_\theta(z(x)) \in \mathbb{R}^m$$
  trained on median/MAD-standardized $G_{\mathrm{low}}$ with Smooth Huber loss ($\delta = 1.35$), column $\ell_{2,1}$ group-lasso penalty on $W_1 \in \mathbb{R}^{r \times d}$, and 80/20 holdout early stopping.
- **Canonical Active Subspace Extraction**: Computes exact autograd Jacobian Gram matrix $\hat{C} = \frac{1}{N} \sum_i J_{\hat{g}}(x_i)^\top J_{\hat{g}}(x_i)$ weighted by positive validation $R^2_j$, taking top-$r_{\mathrm{eff}}$ orthonormal eigenvectors $\hat{U} \in \mathbb{R}^{d \times r_{\mathrm{eff}}}$ (96% Jacobian energy, $r_{\mathrm{eff}} \in [2, 10]$).
- Recovers coordinate-sparse manifolds (`CoupledTrig50D`), **arbitrarily orthogonally rotated dense subspaces** (`RotatedRing50D`), and **smooth physical functional manifolds** (`Rover56D_MF`, `StochNet60D_MF`).

### 2.2 Exact LOO-LPD Stacked Latent Co-Kriging (`src/models/gp_core.py`, `src/models/l15_stalactite.py`)
For each constraint $j = 1, \dots, m$, fits three GP models on high-fi data $(X_{\mathrm{hi}}, g_{\mathrm{hi}, j})$:
- $\mathcal{M}_0$ (**Null Ambient**): Matérn-5/2 ARD GP on raw $X_{\mathrm{hi}} \in [0, 1]^d$ (identical to `SCBO`).
- $\mathcal{M}_1$ (**Latent Subspace**): Matérn-5/2 ARD GP on $Z_{\mathrm{hi}} = \hat{U}^\top X_{\mathrm{hi}} \in \mathbb{R}^{r_{\mathrm{eff}}}$ ($\rho_j = 0$).
- $\mathcal{M}_2$ (**Latent Co-Kriging**): Universal Kriging $g_{\mathrm{hi}, j}(x) = \rho_j \hat{g}_{\mathrm{low}, j}(x) + b_j + \delta_j(\hat{U}^\top x)$ with smooth non-negative GLS $\rho_j \ge 0$, exact Universal Kriging predictive covariance (incorporating $(\hat{b}_j, \hat{\rho}_j)$ uncertainty), and **exact per-fold active-set constrained LOO** (via exact Schur downdate at fixed kernel hyperparameters, verified against brute-force refit even on slope sign-flip folds to $10^{-10}$).

Solves strictly concave **fixed-hyperparameter Leave-One-Out Log-Predictive-Density (LOO-LPD) Bayesian Stacking** (Yao et al. 2018) on the 3-simplex $\Delta_2$ with conservative null prior $\kappa_{\mathrm{cons}} = 1.5$ favoring $\mathcal{M}_0$. Acquisition uses exact lower-triangular Cholesky **BMA joint Constrained Thompson Sampling** inside a faithful `SCBO` anisotropic trust region, while modeling $f_{\mathrm{hi}}(x)$ **strictly from high-fi data only** (exact decoy-objective invariance).

---

## 3. Single-Factor 6-Arm Ablation Matrix & Strict Equal-Cost Protocol

All arms share identical `X_init` (`N_init = 10`), identical `n_cand = 800`, and fail-closed `OracleMeter` cost tracking:

| Arm | High-Fi Budget | Low-Fi Budget | Causal Role |
|---|---:|---:|---|
| `SCBO` | 80 | 0 | Pure high-fi SOTA baseline (faithful Eriksson & Poloczek 2021) |
| `SAAS-SCBO` | 80 | 0 | Pure high-fi sparse SOTA baseline (two-start MAP Half-Cauchy ARD, Eriksson & Jankowiak 2021) |
| `Layer0-Gated-CK` | 40 | 600 | **Whole-policy contrast without Layer 1.5** (raw Layer-0 Huber-KRR, same LOO gate & decoy-immune $f_{\mathrm{hi}}$) |
| `HardFilter-L15` | 40 | 600 | **Whole-policy contrast without Stalagmite calibration** (identical trained L15 encoder, hard filter, no co-kriging) |
| `MF-Joint-L15` | 40 | 600 | **Whole-policy standard MF-BO contrast** (ungated co-kriging on BOTH $f_{\mathrm{low}}$ and $g_{\mathrm{low}}$) |
| `L15-Stalactite-SCBO` | 40 | 600 | **Full Proposed Method** (Layer-1.5 + LOO-LPD Gated Latent Co-Kriging + Decoy-Immune $f_{\mathrm{hi}}$) |

Running pure high-fi arms to $N_{\mathrm{hi}} = 80$ yields exact equal-total-cost snapshots at $c_{\mathrm{hi}}/c_{\mathrm{low}} \in \{500, 100, 50, 30, 15\}$ (vs $40 + 600/r$ high-fi equivalents: `41.2, 46, 52, 60, 80`) plus `equal_nhi_40`.

---

## 4. Three Benchmark Domains × 3 Regimes (12 Cells × 10 Paired Seeds = 120 Cluster Shards)

1. **`CoupledTrig50D` & `RotatedRing50D`** ($d=50, m=4$, synthetic stress & dense-rotation test):
   - `R1_Aligned`, `R2_NonlinearShift`, `R3_Garbage` (all with decoy $f_{\mathrm{low}}$ + 10% proportional outliers).
2. **`Rover56D_MF`** ($d=56, m=3$, real-physics clamped cubic B-spline trajectory planning):
   - Natural physical multi-fidelity: fine $N_t=200$ + nonlinear terrain hills vs coarse $N_t=24$ + terrain-blind Euclidean decoy length.
   - `R1_CoarsePhysics`, `R2_BiasedMap` (optimistic shrunken/shifted obstacle map), `R3_WrongMap` (smooth, internally coherent $R^2 \approx 0.99$ WRONG physics!).
3. **`StochNet60D_MF`** ($d=60, m=4$, real-OR multi-echelon stochastic inventory/fulfillment network):
   - Natural Monte Carlo multi-fidelity: $r_{\mathrm{hi}}=200$ vs $r_{\mathrm{low}}=4$ replications (natural $50\times$ cost ratio) + deterministic holding-cost decoy proxy (`f_corr = -0.60`).
   - `R1_LowRep4`, `R2_BiasedDemand` (-20% optimistic forecast), `R3_MismatchedDist` (smooth internally coherent WRONG network physics!).

---

## 5. Pre-Registered Phase 0 Kill-Gate Rules (`K1–K5`, Fail-Closed Complete 120-Shard Cohort)
- **Cohort Gate**: Requires complete 120/120 unique shards (12 cells × seeds 0..9) under identical `code_sha256` and `budget_contract` before `"GO"` can be issued.
- **K1 (Equal-Cost IUT Win at $c_{\mathrm{hi}}/c_{\mathrm{low}} = 100$)**: Using a post-selection-free **Intersection-Union Test** (BOTH `vs_SCBO` AND `vs_SAAS_SCBO` paired 95% bootstrap CIs strictly $> 0$), `L15-Stalactite-SCBO` wins on $\ge 2$ of the 3 distinct **domain families** (`NonPoly50D`, `Rover56D_MF`, `StochNet60D_MF`) in `R1` AND $\ge 2$ families in `R2`, including $\ge 1$ non-synthetic domain (`Rover56D_MF` or `StochNet60D_MF`).
- **K2 (Layer-1.5 Lift)**: Beats `Layer0-Gated-CK` (95% CI $> 0$) on $\ge 1$ `NonPoly50D` cell AND $\ge 1$ non-synthetic cell.
- **K3 (Stalagmite Calibration)**: Beats `HardFilter-L15` (95% CI $> 0$) on $\ge 2$ domains under `R2`.
- **K4 (Decoy Immunity)**: Beats `MF-Joint-L15` (95% CI $> 0$) on $\ge 2$ `R1/R2` cells under decoy $f_{\mathrm{low}}$.
- **K5 (Empirical Zero Negative Transfer)**: Across ALL 4 `R3` cells (pure noise AND smooth orthogonal wrong-physics constraints), unrounded final non-null gate weight $1 - \bar{w}_0 \le 0.15$ and zero significant degradation vs `SCBO` at `equal_nhi_40` (with explicit non-inferiority margin also reported).
