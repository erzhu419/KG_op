# Paper 3 (`Latent_Stalactite_BO`) — Phase 0 Exploratory Anti-Cheating Kill-Gate Specification (v2 / Round 2 Frozen)

## 1. Exploratory Screening Scope & Honest Attribution Contracts (P3-R1-05 Closure)
Phase 0 is an **exploratory, pre-registered investment Kill-Gate** (10 paired seeds × 12 benchmark cells × 7 arms = 120 cluster shards) designed to test whether lifting Stalactite–Stalagmite duality from Layer 0 to a learned linear active-subspace Layer-1.5 representation justifies a full Phase 1 confirmation campaign (official MOPTA08 124D 68-constraint, public SimOpt stochastic OR with independent post-selection validation, and formal theorem proofs).

**Explicit Scope Guardrails (No Overclaiming)**:
- **Representation**: `L15ManifoldEncoder` learns a **global linear ridge/active subspace** $\hat{U} \in \mathbb{R}^{d \times r_{\mathrm{eff}}}$ via a column group-sparse Huber bottleneck MLP (`preregistered hyperparameters`: validation $R^2$ floor `0.05`, proposal mass `0.25`, co-kriging mass `0.10`, slope `0.05`, corridor margin `0.02`, dust snap `0.001`). It is NOT an unrestricted nonlinear manifold learner.
- **Gating Model**: `LOOGatedConstraintModel` performs **fixed-hyperparameter, active-set plug-in universal kriging** with exact Schur-downdate per-fold slope selection and empirical **LOO-LPD stacking** ($\kappa_{\mathrm{cons}} = 1.5$, equivalent to a $\mathrm{Dirichlet}(2.5, 1, 1)$ regularizer favoring $\mathcal{M}_0$). It is NOT an exact constrained Bayesian posterior or a standalone optimization-regret theorem.
- **Whole-Policy vs Single-Factor Causal Attribution**:
  - **Single-factor causal contrasts**: `L15-NoCorridorGrad` vs `L15-Stalactite-SCBO` isolates gradient corridor refinement; `L15-NoCorridorGrad` vs `SCBO-q1`/`SAAS-MAP-SCBO` isolates representation+gate without corridor gradients; `MF-Joint-Matched` vs `L15-Stalactite-SCBO` isolates decoy-objective transfer using identical constraint models, proposals, and an **ambient** high-fi objective residual.
  - **Whole-policy contrasts**: `Layer0-Gated-CK` and `HardFilter-L15` represent complete alternative policies (changing low-fi surrogate class / eligibility / proposals jointly).
- **Benchmark Semantics**:
  - `CoupledTrig50D` & `RotatedRing50D`: synthetic 50D stress tests with assigned exogenous prices (note: objective-active directions are nested inside the constraint subspace in Phase 0; Phase 1 adds orthogonal objective directions).
  - `Rover56D_MF`: custom smoothed clamped cubic B-spline trajectory stress test (`N_t=200` vs `N_t=24` sampled obstacle clearance + control-polygon curvature/energy regularizers + terrain-blind Euclidean decoy length).
  - `StochNet60D_MF`: static regional inventory-pooling model evaluated against a **frozen 200-scenario SAA** (regional mean unmet units + 90%-CVaR backlog + deterministic working capital cap; Phase 0 explicitly targets frozen-SAA optimization; raw decision vectors `X_hi` are saved for independent population validation in Phase 1).
  - `R3` regimes on `Rover56D_MF` and `StochNet60D_MF`: smooth mismatched nonlinear random-projection surrogate constraints (with `StochNet60D_MF` retaining its per-point 4-rep MC noise, yielding population conditional-mean $R^2 \approx 0.73$ on its second constraint under uniform box inputs) having near-zero cross-channel correlation with true constraints.
- **Cost Accounting Separation**: Assigned oracle price tariffs ($r = c_{\mathrm{hi}}/c_{\mathrm{low}} \in \{500, 100, 50, 30, 15\}$, explicitly reporting StochNet's replication ratio $r=50$ alongside $r=100$ screening), discrete call counts, and end-to-end wall-clock runtime (`wall_sec_total_incl_encoder`, including shared encoder fit time) are reported separately.

---

## 2. Seven Matched Optimizer Arms (`n_cand = 600`, ZERO Shortlist Screening)
All 7 arms share identical `X_init` (`N_init = 10`), shared purpose-keyed Common Random Numbers per seed (`tr_rng`, `ts_rng`, `mix_rng`), translation-invariant trust-region updates (`f_scale = max(1, std(f_init))`), and fail-closed `OracleMeter` cost enforcement. All 6 unconstrained/soft-gated arms perform exact full-pool lower-triangular Cholesky joint Constrained Thompson Sampling on ALL `n_cand = 600` candidates (**100% invariant to additive objective offsets $f \mapsto f + C$**); `HardFilter-L15` intentionally filters to its low-fi-eligible subset (sampling jointly within that subset, or falling back to minimum predicted low-fi violation when empty):

| Arm | High-Fi Budget | Low-Fi Budget | Role & Documented Configuration |
|---|---:|---:|---|
| `SCBO-q1` | 80 | 0 | Ambient pure high-fi control (100% TR full-pool joint TS, adapted `fail_tol = max(4, ceil(d/8))` for `N_hi <= 80` scarcity) |
| `SAAS-MAP-SCBO` | 80 | 0 | Matérn-5/2 log-coordinate adaptation of Eriksson & Jankowiak (2021) Supplement §A.2 4-grid fixed-$\tau \in \{10^{-3}, 10^{-2}, 10^{-1}, 1.0\}$ LOO-LPD-selected MAP-SAAS GP + identical `_propose_ambient_step` |
| `Layer0-Gated-CK` | 40 | 600 | Whole-policy contrast without Layer 1.5 (raw Layer-0 Huber-KRR + LOO gate + shared ambient fallback) |
| `HardFilter-L15` | 40 | 600 | Whole-policy contrast without Stalagmite calibration (shared L15 encoder + corridor refinement + hard feasibility filter) |
| `MF-Joint-Matched` | 40 | 600 | **Single-factor objective-model contrast**: identical L15 constraints & corridor refinement; replaces only the objective GP with signed-slope ambient-residual UK on $f_{\mathrm{low}}$ (including its ARD TR lengthscales once feasible) |
| `L15-NoCorridorGrad` | 40 | 600 | **Single-factor causal contrast**: identical L15 representation + LOO gate + shared ambient fallback, **zero** gradient corridor refinement |
| `L15-Stalactite-SCBO` | 40 | 600 | **Full proposed system**: L15 encoder + LOO-LPD gated latent co-kriging + calibrated 16-pt corridor slice + exact policy-level ambient fallback under all-null `(1,0,0)` |

---

## 3. Pre-Registered Phase 0 Kill-Gate Rules (`K1–K5`, Manifest-Bound Full Precision)
Aggregation validates every shard against an immutable `approved_manifest.json` (`git_commit`, 64-hex `code_sha256`, `spec_sha256`, `budget_contract`, embedded `(domain, regime, seed)`, `len(X_hi) == n_highfi_calls`, finite receipts, `>= 10` seeds):
- **K1 (Equal-Cost IUT Screening at $r = 100$, plus StochNet $r = 50$ reported)**: Post-selection-free **Intersection-Union Test** requiring BOTH `vs_SCBO_q1` AND `vs_SAAS_MAP_SCBO` unrounded 95% bootstrap CIs $> 0$ on $\ge 2$ of 3 domain families in `R1` AND $\ge 2$ families in `R2` (including $\ge 1$ non-synthetic domain). The `NonPoly50D` family is evaluated via a **fixed pooled standardized pair-diff** across BOTH `CoupledTrig50D` + `RotatedRing50D` (zero best-of-two inflation).
- **K2 (Layer-1.5 Whole-Policy + Causal Attribution)**: Whole-policy win over `Layer0-Gated-CK` (CI $> 0$) on $\ge 1$ synthetic and $\ge 1$ non-synthetic cell, alongside transparent reporting of `L15-NoCorridorGrad` IUT wins.
- **K3 (Calibration Over Hard Filtering)**: Beats `HardFilter-L15` (CI $> 0$) on $\ge 2$ distinct domain families under `R2`.
- **K4 (Decoy-Objective Causal Contrast + Literal Invariance)**: Beats `MF-Joint-Matched` (CI $> 0$) on $\ge 2$ `R1/R2` cells, supplemented by permanent metamorphic invariance regression under $10^6$-scale $f_{\mathrm{low}}$ corruption.
- **K5 (Prespecified Non-Inferiority Under `R3`)**: Across ALL 4 `R3` cells, unrounded `gate_endpoint_refit_mean <= 0.15` AND `gate_at_last_decision_mean <= 0.15` AND unrounded `equal_nhi_40` lower 95% CI strictly above `-Delta_dom` with fixed outcome-independent tolerances (`CoupledTrig50D=0.45`, `RotatedRing50D=0.45`, `Rover56D_MF=2.00`, `StochNet60D_MF=5.00`). Intervals straddling `-Delta_dom` (`ci95_low <= -Delta_dom < ci95_high`) yield **`INCONCLUSIVE`** (never `"GO"`), while intervals strictly below `-Delta_dom` (`ci95_high <= -Delta_dom`) yield **`FAIL_HARMFUL`**. Equal-total-cost R3 harm (`ratio_100`, `ratio_50`) is reported alongside.
