# Latent-Manifold Stalactite–Stalagmite Black-Box Optimization (`Latent_Stalactite_BO`) — Research ROADMAP (Paper 3)

> **Project Root**: `/home/erzhu419/mine_code/KG_op/Latent_Stalactite_BO`  
> **Git Isolation**: Dedicated branch `paper3/latent-stalactite-bo` (staged & pushed via clean worktree; **ZERO edits** to `SC-OLH-KG/` [Paper 1] or `Bidirectional_Meta_Pruner/` [Paper 2]).  
> **Cluster Policy (`AGENTS.md`)**: Local WSL is strictly for editing, unit/wiring tests, and reading compact summaries. All multi-seed / multi-domain experiments run on `node001–node006` via `scheduleurm` (`submit-cpu-batch`, `vram=0`, `OMP/MKL/OpenBLAS/MKL_NUM_THREADS=1`), remote work root `/home/zhengliang01/scheduleurm_work/L15_Stalactite_BO_paper3_cluster`.  
> **Bound Web Review Thread**: `KG_op-paper3-code-gpt` (ChatGPT Web `6 Pro` Max, dedicated to Paper 3).

---

## 1. Lineage & Honest Boundary Across the Three-Paper Portfolio

| Paper | Problem Class | Abstraction Layer | Core Finding / Role |
|---|---|---|---|
| **Paper 1 (`SC-OLH-KG`)** | High-dim chance-constrained simulation optimization ($d \in [18, 336]$) | Layer 1.5/2 (12D public operator quotient $\psi(x)$) | Frozen & OR-ready. Multi-slot certification-aligned KG + $\psi(x)$ quotient summary (`+0.572 SD`). |
| **Paper 2 (`Bidirectional_Meta_Pruner`)** | Recurring **white-box MILP** (explicit algebraic constraints + HiGHS dual bounds) | Set-level conformal localization `OptSet-Loc` | Frozen & OR-ready (`96f1fe19`). Proved 3-regime phase diagram; showed why white-box MILP has no low-purity constraint channel and why Layer-0 black-box coordinate boxes fail (`37.5%` feasibility on Rover56D). |
| **Paper 3 (`Latent_Stalactite_BO`)** | High-dim **constrained black-box & frozen-SAA stochastic simulation optimization** ($d = 50\text{–}124$) with **asymmetric dual-fidelity channels** | **Layer 1.5 domain-agnostic learned linear active-subspace constraint encoder** + **LOO-LPD gated latent co-kriging** | Tests whether lifting Stalactite–Stalagmite duality from Layer 0 to Layer 1.5 delivers equal-cost gains over strong high-dim BO controls (`SCBO-q1`, `SAAS-MAP-SCBO`) & matched objective-transfer (`MF-Joint-Matched`) with exact decoy-objective invariance and prespecified non-inferiority protection. |

---

## 2. Central Research Thesis & Mathematical Pillars

### Setting
Minimize expensive high-fidelity black-box objective $f_{\mathrm{hi}}(x)$ over $x \in [0,1]^d$ ($d \ge 50$) subject to $m$ unknown expensive constraints $g_{\mathrm{hi}, j}(x) \le 0$ ($j=1,\dots,m$) whose feasible set $\mathcal{F} = \{x : g_{\mathrm{hi}}(x) \le 0\}$ has small volume ($\mathrm{vol}(\mathcal{F}) \ll 5\%$), given:
1. **Stalactite Channel (Abundant Low-Purity, cost $c_{\mathrm{low}} \ll c_{\mathrm{hi}}$)**: Cheap, noisy, outlier-prone, potentially spatially biased — or even completely uninformative/mismatched — constraint evaluations $g_{\mathrm{low}}(x)$, alongside a cheap objective $f_{\mathrm{low}}(x)$ that may be **unreliable or decoy-corrupted**.
2. **Stalagmite Channel (Scarce High-Purity, cost $c_{\mathrm{hi}}$)**: Exact (or high-replication) oracle $(f_{\mathrm{hi}}(x), g_{\mathrm{hi}}(x))$ operating in the sample-starved regime $N_{\mathrm{hi}} \lesssim d$.

### Proposed Mechanism (`L15-Stalactite-SCBO`) — No Hand-Coded Polynomial Basis, Preregistered Hyperparameters
1. **Domain-Agnostic Layer-1.5 Global Linear Active Subspace**:
   - Multi-task **Group-Sparse Huber Bottleneck MLP** $x \mapsto W_1(x - \tfrac12) \in \mathbb{R}^r \mapsto \hat{g}_{\mathrm{low}}(x) \in \mathbb{R}^m$ trained with MAD-scaled Huber loss (outlier-resistant) + column $\ell_{2,1}$ group-lasso on $W_1$ (handles BOTH coordinate-sparse AND dense orthogonally rotated smooth constraint manifolds without hand-coded polynomial features).
   - Canonical **Active Subspace extraction** $\hat{U} \in \mathbb{R}^{d \times r_{\mathrm{eff}}}$ from top singular vectors of the empirical Jacobian Gram matrix $\hat{C} = \frac{1}{N_{\mathrm{low}}} \sum_i J_{\hat{g}}(x_i)^\top J_{\hat{g}}(x_i)$, with preregistered holdout $R^2$ floor (`0.05`).
2. **LOO-LPD Gated Latent Co-Kriging (Fixed-Hyperparameter Active-Set Plug-In UK)**:
   - For each constraint $j$, compare three GP models on high-fi data $(X_{\mathrm{hi}}, g_{\mathrm{hi}, j})$ via exact Schur-downdate **per-fold Leave-One-Out Log-Predictive Density (LOO-LPD)** stacking:
     - $\mathcal{M}_{0}$ (**Ambient Null**): pure high-fi Matérn-5/2 ARD GP on raw $x \in [0,1]^d$ (policy-identical to `SCBO-q1` when all constraints select `(1,0,0)`).
     - $\mathcal{M}_{1}$ (**Latent Subspace Residual**): $g_{\mathrm{hi}, j}(x) = b_j + \delta_j(\hat{U}^\top x)$ (low-dim $r_{\mathrm{eff}}$-D GP on the Stalactite subspace alone, immune to monotonic/nonlinear distortion of $\hat{g}_{\mathrm{low}}$).
     - $\mathcal{M}_{2}$ (**Latent Co-Kriging**): fixed-hyperparameter active-set plug-in Universal Kriging $g_{\mathrm{hi}, j}(x) = \rho_j \hat{g}_{\mathrm{low}, j}(x) + b_j + \delta_j(\hat{U}^\top x)$ with per-fold GLS $\rho_j \ge 0$ and low-dim $r_{\mathrm{eff}}$-D latent residual GP.
   - Convex LOO-LPD stacking weights $w_j = (w_{j,0}, w_{j,1}, w_{j,2}) \in \Delta_2$ with $\mathrm{Dirichlet}(2.5, 1, 1)$ regularizer ($\kappa_{\mathrm{cons}} = 1.5$) favoring $\mathcal{M}_0$ automatically balance full co-kriging (`R1/R2`), subspace-only transfer, or exact policy-level fallback to `SCBO-q1` ($w_{j,0} = 1$).
3. **Exact Decoy-Objective Invariance & Matched Full-Pool TS Backbone**:
   - High-fi objective $f_{\mathrm{hi}}(x)$ is modeled **strictly from high-fi data only** (exact invariance to arbitrary finite corruption of $f_{\mathrm{low}}$).
   - Shared translation-invariant TR + full-pool `n_cand=600` joint Cholesky TS (`_propose_ambient_step`) and Common Random Numbers across matched causal ablations (`L15-NoCorridorGrad`, `MF-Joint-Matched`).

### Target Publishable Thesis & Positioning (Positioned Explicitly vs. AERO-BO)
> **When can cheap, unreliable constraint observations reveal reusable feasibility geometry, and how should sequential evidence and evaluation cost determine whether that geometry is trusted and purchased?**
> Unlike learned-latent single-fidelity constrained BO (e.g., AERO-BO), Paper 3 studies **asymmetric unreliable-source constraint transfer** with explicit decoy-objective immunity, sequential predictive protection, and economic source-purchase stopping.

### Target Four-Pillar Theoretical Blueprint (Phase 1 — Conditional on Phase 0 Kill-Gate)
1. **Proposition A (Exact Decoy-Objective Invariance)**: By induction over steps, conditional on unchanged low constraint outputs, high oracle, costs, and exogenous random streams, replacing finite $f_{\mathrm{low}}$ values leaves the trajectory distribution identically unchanged.
2. **Theorem B (Prequential Predictive Log-Loss Protection)**: Replacing retrospective LOO in Phase 1 with prequential expert weighting $\pi_{k,t} \propto \pi_{k,0} \prod_{s<t} p_{k,s}(Y_s)$ yields the exact adaptive pathwise cumulative log-loss bound $\sum_{t=1}^T -\log p_t(Y_t) \le \sum_{t=1}^T -\log p_{0,t}(Y_t) + \log(1/\pi_{0,0})$ against the ambient expert on the realized trajectory.
3. **Theorem C (Active-Subspace Recovery, Boundary-Margin Preservation & Economic Break-Even)**: Under $g_{\mathrm{hi}, j}(x) = h_j(U_\star^\top x) + r_j(x)$ ($\|r_j\|_\infty \le \varepsilon_{\mathrm{miss}}$), separately controls source-gradient error, Jacobian covariance concentration, eigengap, source–target subspace mismatch, feasible-boundary margin preservation, and break-even price condition $c_{\mathrm{hi}}/c_{\mathrm{low}} > N_L / (N_0 - N_1)$.
4. **Theorem D (Probe-Then-Commit Policy Safeguard)**: Explicit bounded source-screening budget + reserved baseline stream yielding transparent pathwise protection with explicit budget-slowdown accounting.

---

## 3. Phase 0 Exploratory Anti-Cheating Kill-Gate (Strict GO / INCONCLUSIVE_K5 / DIAGNOSE_OR_PIVOT)

All 4 `Probe 3D` red flags are eliminated before any Phase 1 investment (see `docs/01_kill_gate_spec.md` v2 frozen):
1. **No hand-coded polynomial basis**: Domain-agnostic Group-Sparse Huber Bottleneck + Active Subspace tested across **3 domain families (4 benchmarks × 3 regimes = 12 cells)**:
   - **Domain Family 1 (`NonPoly50D`, pooled standardized IUT)**: `CoupledTrig50D` (sparse non-poly trig + cross-terms, $d=50, m=4$) & `RotatedRing50D` (dense orthogonally rotated non-convex shell, $d=50, m=4$) across `R1_Aligned`, `R2_NonlinearShift`, `R3_Garbage`.
   - **Domain Family 2 (`Rover56D_MF`)**: 56D clamped cubic B-spline trajectory stress test with coarse collocation ($N_t=24$) + terrain-blind decoy length vs fine collocation ($N_t=200$ sampled obstacle clearance + control-polygon curvature/energy regularizers), across `R1_CoarsePhysics`, `R2_BiasedMap`, `R3_WrongMap` (smooth mismatched random-projection constraints).
   - **Domain Family 3 (`StochNet60D_MF`)**: 60D static regional inventory-pooling model on a **frozen 200-scenario SAA** ($m=4$: regional mean unmet units + 90%-CVaR backlog + working-capital cap) with 4-rep MC low-fi channel (natural replication ratio $50\times$), across `R1_LowRep4`, `R2_BiasedDemand`, `R3_MismatchedDist`.
2. **Strict Equal-Total-Cost Accounting**: Pure high-fi controls (`SCBO-q1`, `SAAS-MAP-SCBO`) run to $N_{\mathrm{hi}} = 80$, providing exact equal-cost snapshots at $r \in \{500, 100, 50, 30, 15\}$ (vs $N_{\mathrm{hi}} = 40 + N_{\mathrm{low}} = 600$), explicitly reporting StochNet's natural $r=50$ alongside $r=100$ screening and end-to-end `wall_sec_total_incl_encoder`.
3. **7 Matched Arms** (10 paired seeds per cell = 120 cluster shards on `node001–node006`):
   `SCBO-q1`, `SAAS-MAP-SCBO`, `Layer0-Gated-CK`, `HardFilter-L15`, `MF-Joint-Matched`, `L15-NoCorridorGrad`, `L15-Stalactite-SCBO`.
4. **Pre-Registered Manifest-Bound Kill-Gate Rules (`K1–K5`, Full Float64 Precision)**:
   - **K1 (Equal-Cost IUT Screening at $r = 100$)**: Post-selection-free IUT (`vs_SCBO_q1` AND `vs_SAAS_MAP_SCBO` unrounded 95% bootstrap CIs $> 0$) on $\ge 2/3$ domain families in `R1` and $\ge 2/3$ in `R2`, including $\ge 1$ non-synthetic domain (`Rover56D_MF` or `StochNet60D_MF`). `NonPoly50D` uses the fixed pooled standardized pair-diff (zero best-of-two inflation).
   - **K2 (Layer-1.5 Whole-Policy + Causal Attribution)**: Beats `Layer0-Gated-CK` (CI $> 0$) on $\ge 1$ synthetic and $\ge 1$ non-synthetic cell, alongside reporting single-factor `L15-NoCorridorGrad` IUT wins.
   - **K3 (Stalagmite Calibration)**: Beats `HardFilter-L15` (CI $> 0$) on $\ge 2$ distinct domain families under `R2`.
   - **K4 (Decoy-Objective Causal Contrast + Literal Invariance)**: Beats `MF-Joint-Matched` (CI $> 0$) on $\ge 2$ `R1/R2` cells, supplemented by exact metamorphic invariance under $10^6$-scale $f_{\mathrm{low}}$ corruption.
   - **K5 (Strict Fixed-Margin Non-Inferiority Under `R3`)**: Across ALL 4 `R3` cells, unrounded `gate_endpoint_refit_mean <= 0.15` AND `gate_at_last_decision_mean <= 0.15` AND unrounded `equal_nhi_40` `ci95_low > -Delta_dom` with frozen margins (`0.45, 0.45, 2.00, 5.00`). Intervals straddling `-Delta_dom` yield **`INCONCLUSIVE_K5`**, NEVER `"GO"`. Equal-cost R3 harm (`ratio_100`, `ratio_50`) is reported alongside.

---

## 4. Campaign Milestones & Approved Option B(i) Pivot (Phase 0v2)

- [x] **Rounds 1–3 (Phase 0 v1 Build, Hardening & Dual Launch Clearance — `GO` @ `d119b091`)**: Closed all 5 Round-1 P0s (`P3-R1-01..05`) and 2 Round-2 aggregator integrity P0s (`P3-R2-01..02`); independently verified `14/14` tests (`0` warnings) and `112/112` `OracleMeter` differential matches (`0.0` error).
- [x] **Round 4 (Phase 0 v1 Cluster Execution & Strategic Fork — `DIAGNOSE_OR_PIVOT` @ `0c1896db`)**: Executed immutable 120-shard cohort `phase0_kill_gate_v1` on `node001–node006` (`COHORT_COMPLETE=true`, `K3=true`, `K1/K2/K4/K5=false`). Matched observation-predictive variance diagnostics (`v_y = v_f + s_y^2 * sigma_noise^2`) revealed that `M_2` beat both `M_0` and `Layer0` on `11/12` constraints (`12/12` over `Layer0`, 93–98% 95%-CI coverage, `|LOO-test gap| <= 0.22`), whereas fixed-hyperparameter analytic LOO on 50–60D ARD `M_0` (`noise_var = 1e-5`) produced `+1.5..+5.0` nats/pt of phantom optimism and prematurely shut the transfer gate. User approved **Option B(i)** (joint recommendation of Neon & ChatGPT Web `6 Pro` Max).
- [ ] **Round 5 (`Phase 0v2 Stage D` — Prediction & Evaluation Identification on Discovery Seeds `0–2`)**:
  - **Core Thesis Update**: Retire mandatory single neural bottleneck as sole thesis; center on *"When does purchasing an unreliable cheap constraint channel improve feasible optimization enough to repay its cost?"*
  - Implement clean additive module `src/models/prequential_bank.py` (pre-declared expert bank: `E0_AmbientGP`, `E0_RegAmbientSAAS`, `E1_Ridge_AmbientRes`, `E2_KRR_AmbientRes`, `E3_L15_HybridRes` with trace-balanced active subspace + hybrid latent-ambient kernel, plus v1 `E3_L15_PureLatent` ablation).
  - Run `18`-shard Stage D cluster diagnostic (`seeds 0–2` × 4 `R1` + 2 `R3` benchmarks) comparing **Fixed-Hyperparameter LOO** vs **Full Fold-Refitted CV/LOO** vs **Strict Chronological Prequential One-Step-Ahead Scoring** (matched $v_y(x) = v_f(x) + s_y^2 \sigma_{\mathrm{noise}}^2$), `N_low = 100` vs `600`, uniform + local candidate-distribution 200-pt test sets, and adaptive BO trajectory replay from archived `phase0_kill_gate_v1` shards.
  - **Hard Stage-D Gate**: Require genuine local predictive improvement on an expensive StochNet stochastic constraint (`c0..c2`, excluding deterministic working capital `c3`) and calibrate a concrete HF15 Probe-Then-Commit purchasing rule strictly from discovery seeds `0–2`.
- [ ] **Round 6 (`Phase 0v2 Stage P` — Frozen 80-Shard Pilot, Conditional on Stage D PASS)**:
  - `20` fresh paired seeds (`20–39`) × `4` cells (`RotatedRing R1/R3` at `r=100`, `StochNet R1/R3` at `r=50` with cheap exact working-capital check given equally to ALL arms) × `7` arms (`SCBO-q1`, `SAAS-MAP-SCBO`, `Layer0-Gated-CK`, `PreqBank-Fixed100`, `PreqBank-Fixed600`, `PreqBank-AmbientOnly600`, `PreqBank-Adaptive100to600` at HF15), corridor gradients disabled, scored on **cost-integrated feasible utility $A$** + equal-total-cost R3 non-inferiority.
  - **Hard Kill Rule**: If adaptive/prequential bank fails to beat BOTH `SAAS-MAP-SCBO` and `Layer0-Gated-CK` at natural cost on `StochNet R1` (mean $\Delta A \ge 0.02$, paired 95% LCB $> 0$) or fails equal-cost R3 non-inferiority, **KILL before Phase 1**.
- [ ] **Phase 1 (Strictly Conditional on Stage P PASS)**: Full confirmation suite (including public MOPTA08 124D 68-constraint with honest source amortization + public stochastic OR simulator with independent post-selection population validation + formal Theorems A–D) -> **Phase 2 (`paper-writing-relay`)**.
