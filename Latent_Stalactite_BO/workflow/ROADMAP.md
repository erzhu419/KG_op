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
| **Paper 3 (`Latent_Stalactite_BO`)** | High-dim **constrained black-box & stochastic simulation optimization** ($d = 50\text{–}124$) with **asymmetric dual-fidelity channels** | **Layer 1.5 domain-agnostic learned latent constraint manifold** + **LOO-LPD gated latent co-kriging** | Tests whether lifting Stalactite–Stalagmite duality from Layer 0 to Layer 1.5 delivers equal-cost gains over strong modern high-dim BO (`SCBO`, `SAAS-SCBO`) & multi-fidelity BO (`MF-Joint-CK`) with provable decoy-objective immunity and zero negative transfer. |

---

## 2. Central Research Thesis & Mathematical Pillars

### Setting
Minimize expensive high-fidelity black-box objective $f_{\mathrm{hi}}(x)$ over $x \in [0,1]^d$ ($d \ge 50$) subject to $m$ unknown expensive constraints $g_{\mathrm{hi}, j}(x) \le 0$ ($j=1,\dots,m$) whose feasible set $\mathcal{F} = \{x : g_{\mathrm{hi}}(x) \le 0\}$ has small volume ($\mathrm{vol}(\mathcal{F}) \ll 5\%$), given:
1. **Stalactite Channel (Abundant Low-Purity, cost $c_{\mathrm{low}} \ll c_{\mathrm{hi}}$)**: Cheap, noisy, outlier-prone, potentially spatially biased — or even completely uninformative/mismatched — constraint evaluations $g_{\mathrm{low}}(x)$, alongside a cheap objective $f_{\mathrm{low}}(x)$ that may be **unreliable or decoy-corrupted**.
2. **Stalagmite Channel (Scarce High-Purity, cost $c_{\mathrm{hi}}$)**: Exact (or high-replication) oracle $(f_{\mathrm{hi}}(x), g_{\mathrm{hi}}(x))$ operating in the sample-starved regime $N_{\mathrm{hi}} \lesssim d$.

### Proposed Mechanism (`L15-Stalactite-SCBO`) — Zero Hand-Coded Basis, Zero Magic Thresholds
1. **Domain-Agnostic Layer-1.5 Stalactite Manifold**:
   - Multi-task **Group-Sparse Huber Bottleneck MLP** $x \mapsto W_1 x \in \mathbb{R}^r \mapsto \hat{g}_{\mathrm{low}}(x) \in \mathbb{R}^m$ trained with MAD-scaled Huber loss (outlier-resistant) + column $\ell_{2,1}$ group-lasso on $W_1$ (handles BOTH coordinate-sparse AND arbitrarily rotated/smooth physical manifolds without any polynomial basis assumption!).
   - Canonical **Active Subspace extraction** $\hat{U} \in \mathbb{R}^{d \times r_{\mathrm{eff}}}$ from top singular vectors of the empirical Jacobian Gram matrix $\hat{C} = \frac{1}{N_{\mathrm{low}}} \sum_i J_{\hat{g}}(x_i)^\top J_{\hat{g}}(x_i)$, with holdout $R^2$ regularization.
2. **Principled LOO-LPD Gated Latent Co-Kriging (Stalagmite Calibration & Zero Negative Transfer)**:
   - For each constraint $j$, compare three GP models on high-fi data $(X_{\mathrm{hi}}, g_{\mathrm{hi}, j})$ via **exact closed-form Leave-One-Out Log-Predictive Density (LOO-LPD)** stacking (Yao et al. 2018):
     - $\mathcal{M}_{0}$ (**Ambient Null**): pure high-fi Matérn-5/2 ARD GP on raw $x \in [0,1]^d$ (identical to `SCBO`).
     - $\mathcal{M}_{1}$ (**Latent Subspace Residual**): $g_{\mathrm{hi}, j}(x) = b_j + \delta_j(\hat{U}^\top x)$ (low-dim $r_{\mathrm{eff}}$-D GP on Stalactite subspace alone, immune to monotonic/nonlinear distortion of $\hat{g}_{\mathrm{low}}$).
     - $\mathcal{M}_{2}$ (**Latent Co-Kriging**): Universal Kriging $g_{\mathrm{hi}, j}(x) = \rho_j \hat{g}_{\mathrm{low}, j}(x) + b_j + \delta_j(\hat{U}^\top x)$ with exact GLS $\rho_j \ge 0$ and low-dim $r_{\mathrm{eff}}$-D latent residual GP.
   - Convex LOO-LPD stacking weights $w_j = (w_{j,0}, w_{j,1}, w_{j,2}) \in \Delta_2$ with conservative finite-sample prior favoring $\mathcal{M}_0$ automatically select full co-kriging (`R1/R2`), subspace-only transfer (severe distortion), or pure ambient `SCBO` ($w_{j,0} \to 1$ under `R3` garbage/wrong map).
3. **Decoy-Objective Immunity & Matched SCBO Acquisition**:
   - High-fi objective $f_{\mathrm{hi}}(x)$ is modeled **strictly from high-fi data only** (exact invariance to arbitrary corruption of $f_{\mathrm{low}}$).
   - Identical lengthscale-anisotropic trust-region Thompson Sampling (`SCBO`) backbone across ablations so Phase 0 cleanly isolates the causal value of Layer 1.5 + LOO-Gated Co-Kriging.

### Target Publishable Thesis & Positioning (Positioned Explicitly vs. AERO-BO)
> **When can cheap, unreliable constraint observations reveal reusable feasibility geometry, and how should sequential evidence and evaluation cost determine whether that geometry is trusted and purchased?**
> Unlike learned-latent single-fidelity constrained BO (e.g., AERO-BO), Paper 3 studies **asymmetric unreliable-source constraint transfer** with explicit decoy-objective immunity, sequential predictive protection, and economic source-purchase stopping.

### Target Four-Pillar Theoretical Blueprint (Phase 1 — Conditional on Phase 0 Kill-Gate)
1. **Proposition A (Exact Decoy-Objective Invariance)**: By induction over steps, conditional on unchanged low constraint outputs, high oracle, costs, and exogenous random streams, replacing finite $f_{\mathrm{low}}$ values leaves the trajectory distribution identically unchanged.
2. **Theorem B (Prequential Predictive Log-Loss Protection)**: Replacing retrospective LOO in Phase 1 with prequential expert weighting $\pi_{k,t} \propto \pi_{k,0} \prod_{s<t} p_{k,s}(Y_s)$ yields the exact adaptive pathwise cumulative log-loss bound $\sum_{t=1}^T -\log p_t(Y_t) \le \sum_{t=1}^T -\log p_{0,t}(Y_t) + \log(1/\pi_{0,0})$ against the ambient expert on the realized trajectory.
3. **Theorem C (Active-Subspace Recovery, Boundary-Margin Preservation & Economic Break-Even)**: Under $g_{\mathrm{hi}, j}(x) = h_j(U_\star^\top x) + r_j(x)$ ($\|r_j\|_\infty \le \varepsilon_{\mathrm{miss}}$), separately controls source-gradient error, Jacobian covariance concentration, eigengap, source–target subspace mismatch, feasible-boundary margin preservation, and break-even price condition $c_{\mathrm{hi}}/c_{\mathrm{low}} > N_L / (N_0 - N_1)$.
4. **Theorem D (Probe-Then-Commit Policy Safeguard)**: Explicit bounded source-screening budget + reserved baseline stream yielding transparent pathwise protection with explicit budget-slowdown accounting.

---

## 3. Phase 0 Anti-Cheating Kill-Gate (Strict GO / PIVOT / KILL)

All 4 `Probe 3D` red flags are eliminated before any Phase 1 investment:
1. **No hand-coded polynomial basis**: Domain-agnostic Group-Sparse Huber Bottleneck + Active Subspace tested across **3 genuinely diverse domains**:
   - **Domain 1 (`NonPoly50D`)**: `CoupledTrig50D` (sparse non-poly trig + cross-terms, $d=50, m=4$) & `RotatedRing50D` (dense orthogonally rotated non-convex shell, $d=50, m=4$) across `R1_Aligned`, `R2_NonlinearShift`, `R3_Garbage`.
   - **Domain 2 (`Rover56D_MF`)**: 56D clamped cubic B-spline trajectory planning with natural physical multi-fidelity: coarse collocation ($N_t=24$) + terrain-blind decoy length proxy vs fine physics ($N_t=200$, exact obstacles + curvature + energy + terrain hills), across `R1_CoarsePhysics`, `R2_BiasedMap`, `R3_WrongMap`.
   - **Domain 3 (`StochNet60D_MF`)**: 60D multi-echelon stochastic inventory/network chance-constrained simulation ($m=4$ service/backlog constraints) with natural Monte Carlo multi-fidelity ($r_{\mathrm{low}}=4$ cheap reps + deterministic cost proxy vs $r_{\mathrm{hi}}=200$ accurate reps; natural $c_{\mathrm{hi}}/c_{\mathrm{low}}=50$), across `R1_LowRep4`, `R2_BiasedDemand`, `R3_MismatchedDist`.
2. **Strict Equal-Total-Cost Accounting**: Every pure high-fi baseline (`SCBO`, `SAAS-SCBO`) is run to $N_{\mathrm{hi}} = 80$, providing exact equal-cost comparisons at $c_{\mathrm{hi}}/c_{\mathrm{low}} \in \{500, 100, 30, 15\}$ (vs $N_{\mathrm{hi}} = 40 + N_{\mathrm{low}} = 600$) and empirical break-even cost ratio $c^*$!
3. **6 Matched Arms** (10 paired seeds per cell on `node001–node006`):
   `SCBO`, `SAAS-SCBO`, `MF-Joint-CK`, `Layer0-Gated-CK`, `HardFilter-L15`, `L15-Stalactite-SCBO`.
4. **Pre-Registered Kill-Gate Rules**:
   - **K1 (Equal-Cost Real-Domain Win)**: At $c_{\mathrm{hi}}/c_{\mathrm{low}} = 100$, `L15-Stalactite-SCBO` beats `max(SCBO, SAAS-SCBO)` (paired 95% bootstrap CI $> 0$) on $\ge 2/3$ domains in `R1` and `R2`, including $\ge 1$ non-synthetic domain (`Rover56D_MF` or `StochNet60D_MF`).
   - **K2 (Layer-1.5 Lift)**: Beats `Layer0-Gated-CK` on `NonPoly50D` + $\ge 1$ real domain in `R1/R2`.
   - **K3 (Stalagmite Calibration)**: Decisively beats `HardFilter-L15` under `R2_Biased` across domains.
   - **K4 (Decoy-Objective Immunity)**: Decisively beats `MF-Joint-CK` under decoy $f_{\mathrm{low}}$.
   - **K5 (Zero Negative Transfer)**: Under `R3`, mean non-null weight $1 - \bar{w}_0 \le 0.15$ and zero significant degradation vs equal-$N_{\mathrm{hi}}$ `SCBO`.
   - **Hard Stop**: If K1 fails on BOTH `Rover56D_MF` and `StochNet60D_MF` at $c_{\mathrm{hi}}/c_{\mathrm{low}} = 100$, STOP immediately and diagnose before any expansion.

---

## 4. Campaign Milestones

- [x] **Round 1 (Phase 0 Build & Dual Audit — `HOLD` with 5 Concrete P0s)**: Built initial 6-arm Phase 0 harness; Codex caught 6 initial P0s (fixed in `4e24daab`), and ChatGPT Web `6 Pro` Max (`KG_op-paper3-code-gpt`) identified 5 launch blockers (`P3-R1-01..05`).
- [ ] **Round 2 (P0 Closure & Pre-Launch Re-Clearance)**: Close `P3-R1-01..05` (strict NI K5 + full-precision endpoint gate, exact forced-null policy equivalence, full-pool translation-invariant TS + 4-grid LOO MAP-SAAS + `L15-NoCorridorGrad` + `MF-Joint-Matched`, manifest-bound aggregation + raw receipts + atomic remote snapshot, and honest Phase 0 spec closure) -> verify expanded regression suite + dry-run receipt -> pass dual re-clearance & `loop_controller.py check-pre-experiment`.
- [ ] **Round 3 (Phase 0 Cluster Execution on `node001–node006`)**: Execute 120-shard Phase 0 Kill-Gate via `scheduleurm` (`submit-cpu-batch`, `vram=0`), audit manifest-verified ledger & Kill-Gate verdict (`GO` / `INCONCLUSIVE_K5` / `DIAGNOSE_OR_PIVOT`) with `ChatGPT 6 Pro Max`.
- [ ] **Phase 1 (Conditional on Kill-Gate PASS)**: Upgrade to prequential predictive gate (Theorem B) + probe-then-commit source acquisition (Theorem D) + public external suite (official Edinburgh DataShare MOPTA08 124D 68-constraint with honest source amortization + public SimOpt stochastic OR with independent post-selection validation + genuine physics hierarchy) + Constrained KG bridge + formal verification.
- [ ] **Phase 2 (Conditional on `code_stage_complete`)**: Hand off to `paper-writing-relay` for *Operations Research* / *NeurIPS* submission.
