# Paper 3 (`Latent_Stalactite_BO`) — Round 4 Empirical Phase 0 Kill-Gate Results & Mechanistic Root-Cause Diagnosis

- **Run ID**: `phase0_kill_gate_v1` (executed on `node001–node006` via `scheduleurm`, 6 floating live-core batch shards `t229650`–`t229655`, `global_waves=1`, `6 done, 0 failed, 0 cancelled`, wall ~4 min)
- **Cleared Frozen Commit**: `d119b0918a531c7b2541ba08e9a18cc84e6c19cc`
- **Production Code SHA-256**: `cfd83639f5f89beded75831788dbf92398e2e37dc426e4310672bde04e049a40`
- **Spec SHA-256**: `f9d4ce7507907ac707fc1e2bd4fe0b34a730f465ede8948af8fcbd90f0ffabdc`
- **Manifest SHA-256**: `fca46678702443be1eb9997f85fd5a20d2ad241c4bffc4fb4c35e38abeb6c2d1`
- **Summary SHA-256**: `aa9ba14a69e25080` (`120/120` shards validated against live digests + raw-receipt snapshot/gate reconstruction; `COHORT_COMPLETE = true`, `cohort_issues = []`)
- **Pre-Registered Kill-Gate Verdict**: **`DIAGNOSE_OR_PIVOT`** (`K1=false`, `K2=false`, `K3=true`, `K4=false`, `K5=false [3/4 PASS_NONINFERIOR, 1/4 INCONCLUSIVE]`)

---

## 1. Complete 12-Cell × 7-Arm Empirical Ledger (`penalized_best_obj mean ± SE`, `found_any`, `gate_end`)

### A. Equal Total Cost `ratio_100` (`SCBO-q1`/`SAAS-MAP-SCBO`: `N_hi=46`; Dual arms: `N_hi=40 + N_low=600`)
| Cell (Domain / Regime) | `vol` | `r_eff` | `val_r2` | `gate_end` | `SCBO-q1` (`46`) | `SAAS-MAP` (`46`) | `Layer0-GCK` (`40+600`) | `HardFilt-L15` | `MF-Matched` | `L15-NoCor` | `L15-Stalactite` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CoupledTrig50D / R1** | 1.35% | 4.0 | 0.825 | **0.004** | 2.04±0.32 (1.0) | **1.73±0.20 (1.0)** | 2.64±0.49 (0.9) | 2.50±0.53 (0.9) | 2.77±0.39 (1.0) | 1.92±0.23 (1.0) | 2.56±0.35 (1.0) |
| **CoupledTrig50D / R2** | 1.35% | 4.0 | 0.833 | **0.004** | 2.04±0.32 (1.0) | **1.73±0.20 (1.0)** | 2.88±0.47 (0.9) | 2.90±0.50 (0.9) | 2.11±0.29 (1.0) | 2.46±0.44 (1.0) | 2.36±0.32 (1.0) |
| **CoupledTrig50D / R3** | 1.35% | 3.0 | -0.010 | **0.000** | 2.04±0.32 (1.0) | **1.73±0.20 (1.0)** | 2.54±0.38 (1.0) | 5.77±0.44 (0.2) | 2.32±0.38 (1.0) | 2.36±0.33 (1.0) | 2.36±0.33 (1.0) |
| **RotatedRing50D / R1** | 1.26% | 2.5 | 0.302 | **0.047** | **0.47±0.09 (1.0)** | 0.57±0.16 (1.0) | 1.02±0.19 (1.0) | 4.61±0.78 (0.3) | 2.22±0.74 (0.8) | 1.40±0.53 (0.9) | 2.10±0.73 (0.8) |
| **RotatedRing50D / R2** | 1.26% | 2.5 | 0.399 | **0.042** | **0.47±0.09 (1.0)** | 0.57±0.16 (1.0) | 2.06±0.68 (0.8) | 2.00±0.57 (0.9) | 1.49±0.26 (1.0) | 1.16±0.24 (1.0) | 1.17±0.21 (1.0) |
| **RotatedRing50D / R3** | 1.26% | 3.0 | -0.010 | **0.000** | **0.47±0.09 (1.0)** | 0.57±0.16 (1.0) | 1.33±0.37 (1.0) | 5.13±0.72 (0.2) | 0.98±0.25 (1.0) | 0.76±0.14 (1.0) | 0.76±0.14 (1.0) |
| **Rover56D_MF / R1** | 0.05% | 2.8 | **0.035** | **0.000** | 34.63±3.40 (0.1) | **31.80±4.15 (0.2)** | 35.00±3.04 (0.1) | 38.10±0.02 (0.0) | 34.94±3.10 (0.1) | 34.72±3.32 (0.1) | 34.72±3.32 (0.1) |
| **Rover56D_MF / R2** | 0.05% | 2.8 | **0.048** | **0.000** | 34.63±3.40 (0.1) | 31.80±4.15 (0.2) | 38.05±0.01 (0.0) | 34.71±3.39 (0.1) | **28.83±4.74 (0.3)** | 31.32±4.48 (0.2) | 28.92±4.69 (0.3) |
| **Rover56D_MF / R3** | 0.05% | 2.6 | 0.891 | **0.023** | 34.63±3.40 (0.1) | **31.80±4.15 (0.2)** | 32.52±3.71 (0.2) | 38.10±0.01 (0.0) | 34.67±3.37 (0.1) | 34.63±3.40 (0.1) | 34.63±3.40 (0.1) |
| **StochNet60D_MF / R1** | 0.40% | 2.1 | 0.332 | **0.135** | 50.82±7.74 (0.9) | 48.69±7.96 (0.9) | **40.66±0.93 (1.0)** | 80.34±13.2 (0.5) | 74.11±12.5 (0.6) | 81.17±13.0 (0.5) | 66.00±11.8 (0.7) |
| **StochNet60D_MF / R2** | 0.40% | 2.2 | 0.354 | **0.124** | 50.82±7.74 (0.9) | **48.69±7.96 (0.9)** | 65.32±12.0 (0.7) | 112.3±7.83 (0.1) | 81.16±13.0 (0.5) | 65.16±12.0 (0.7) | 66.02±11.8 (0.7) |
| **StochNet60D_MF / R3** | 0.40% | 2.2 | 0.576 | **0.000** | 50.82±7.74 (0.9) | **48.69±7.96 (0.9)** | 73.07±12.8 (0.6) | 120.2±0.08 (0.0) | 67.79±11.4 (0.7) | 65.86±11.9 (0.7) | 65.53±11.9 (0.7) |

### B. Additional Key Contrasts & K5 Non-Inferiority Breakdown
- **StochNet60D_MF / R1 at natural `ratio_50` (`SCBO`/`SAAS`: `N_hi=52`)**: `Layer0-Gated-CK` (`40.66±0.93`, `fnd=1.00`, `ff=20.3`, `fr=0.33`) STILL matched `SAAS-MAP-SCBO` (`40.68±0.90`, `fnd=1.00`, `ff=26.4`, `fr=0.26`) and beat `SCBO-q1` (`42.55±0.93`, `ff=29.6`, `fr=0.20`), and beat `L15-Stalactite-SCBO` (`66.00`, `0-0-10`, `p=0.0020`)!
- **K3 (Calibration over HardFilter under R2 — PASSED)**: `L15-Stalactite-SCBO` beat `HardFilter-L15` decisively on `RotatedRing R2` (`+0.83 [+0.02, +1.82]`) and `StochNet R2` (`+46.25 [+22.93, +69.47]`, `9-0-1`, `p=0.0137`), and crushed `HardFilter-L15` `10-0-0` (`p=0.0020`) on EVERY `R3` cell.
- **K5 (`R3` Non-Inferiority at `equal_nhi_40` vs `equal_cost`)**:
  - `CoupledTrig50D:R3`: `gate_end=0.000`, `equal_nhi_40 CI = [0.000, 0.000]` (**PASS_NONINFERIOR**, 10/10 exact ties); `ratio_100 CI = [-0.469, -0.185]`.
  - `RotatedRing50D:R3`: `gate_end=0.000`, `equal_nhi_40 CI = [0.000, 0.000]` (**PASS_NONINFERIOR**, 10/10 exact ties); `ratio_100 CI = [-0.500, -0.102]`.
  - `Rover56D_MF:R3`: `gate_end=0.023`, `equal_nhi_40 CI = [+0.002, +0.019]` (**PASS_NONINFERIOR**); `ratio_100 CI = [-0.002, +0.007]`.
  - `StochNet60D_MF:R3`: `gate_end=0.000`, `gate_last=0.000`, `gate_mean=0.003`, `equal_nhi_40 CI = [-22.592, +1.240]` (`W-T-L=2-7-1`, 1 seed diverged during an early 0.3% transient gate opening and missed feasibility -> **INCONCLUSIVE**); `ratio_50 CI = [-45.474, -1.322]`.
- **Wall-Clock Reality**: `L15-Stalactite-SCBO` ran in `8.8–18.4s` (including shared encoder fit) vs `SCBO-q1` (`17.4–34.4s`) and `SAAS-MAP-SCBO` (`25.5–47.0s`).

---

## 2. Mechanistic Root-Cause Diagnosis (`diagnose_phase0_mechanisms.py` on Seed 0, `N_hi=40`, `N_test=200` Fresh Held-Out Points)

We evaluated the exact fitted `M_0` (50–60D ARD GP), `M_1` (latent GP), `M_2` (latent co-kriging GP), and `L0M2` (60D ambient co-kriging GP) on BOTH **fixed-hyperparameter analytic LOO-LPD** (used by the Phase 0 gate) AND **TRUE held-out test LPD / test $R^2$ on 200 fresh points**:

| Benchmark / Constraint | `corr(raw, hi)` | `corr(L15, hi)` | `corr(L0, hi)` | **LOO-LPD (`M0` vs `M2` vs `L0M2`)** | `w_L15` | **TRUE TEST LPD (`M0` vs `M2` vs `L0M2`)** | **TRUE TEST $R^2$ (`M0` vs `M2` vs `L0M2`)** |
|---|---:|---:|---:|---|---|---|---:|
| **CoupledTrig R1 `c0`** | +0.696 | **+0.942** | +0.904 | **+0.88** vs +0.27 vs +0.76 | `[1.0, 0, 0]` | -0.02 vs **-12.20** vs -2.04 | +0.89 vs **+0.87** vs +0.72 |
| **CoupledTrig R1 `c2`** | +0.638 | **+0.916** | +0.879 | **+0.65** vs +0.13 vs +0.68 | `[1.0, 0, 0]` | -0.31 vs **-5.10** vs -0.87 | +0.80 vs **+0.84** vs +0.77 |
| **RotatedRing R1 `c0`** | +0.657 | +0.558 | +0.541 | **+0.06** vs -0.40 vs +0.64 | `[1.0, 0, 0]` | -1.47 vs **-1.24** vs -4.19 | -0.38 vs **+0.27** vs -0.30 |
| **RotatedRing R1 `c2`** | +0.647 | **+0.940** | +0.899 | **+1.46** vs +0.87 vs +1.67 | `[1.0, 0, 0]` | -3.54 vs **-2.20** vs -0.89 | +0.25 vs **+0.88** vs +0.82 |
| **RotatedRing R1 `c3`** | +0.750 | +0.317 | +0.483 | **+1.12** vs +0.06 vs +1.31 | `[1.0, 0, 0]` | -2.04 vs **+0.17** vs -0.80 | -0.82 vs **-0.01** vs +0.00 |
| **Rover56D R1 `c1`** | **+0.839** | **+0.013** | +0.268 | **+1.08** vs +0.26 vs +1.08 | `[1.0, 0, 0]` | -0.80 vs **+0.47** vs -0.62 | -1.31 vs -0.18 vs -1.01 |
| **Rover56D R1 `c2`** | **+0.976** | **+0.073** | +0.436 | **+0.87** vs +0.11 vs +1.05 | `[1.0, 0, 0]` | -1.59 vs **-0.04** vs -1.13 | -0.58 vs -0.09 vs -0.20 |
| **StochNet R1 `c0`** | +0.509 | +0.714 | +0.731 | **+1.82** vs +0.85 vs +1.86 | `[1.0, 0, 0]` | -0.23 vs -3.85 vs -3.19 | +0.42 vs **+0.51** vs +0.14 |
| **StochNet R1 `c2` (CVaR)** | +0.234 | **+0.806** | +0.676 | **-0.50** vs -0.91 vs -0.37 | `[1.0, 0, 0]` | -3.36 vs **-2.84** vs -3.47 | +0.18 vs **+0.76** vs +0.44 |
| **StochNet R1 `c3` (WC)** | +1.000 | +0.976 | +0.998 | +0.54 vs **+0.84** vs +2.59 | `[0.25, 0, 0.75]` | -2.51 vs -1.31 vs **-1.12** | +0.27 vs +0.95 vs **+0.99** |

### Four Crystal-Clear Structural Findings Exposed by This Table

1. **Finding 1 — The High-D Empirical-Bayes LOO Trap (Asymmetric Degrees-of-Freedom Bias)**:
   - `M_0` optimizes **50–60 free ARD lengthscales** by marginal likelihood on `N = 10..40` observations ($d > n$). Fixed-hyperparameter analytic LOO on `M_0` suffers massive in-sample hyperparameter overfitting (**`+1.5` to `+4.7` nats/pt of phantom LOO optimism** — e.g., on `RotatedRing c3`, `M_0` reports `LOO = +1.12` while its true out-of-sample `TEST_LPD = -2.04` and `TEST_R2 = -0.82`!).
   - Meanwhile, low-dimensional `M_1`/`M_2` (2–4 lengthscales) cannot overfit 40 points, so its LOO is honest — and **gets crushed by `M_0`'s hallucinated LOO score**, slamming the transfer gate to `w_0 = 1.00` even when `M_2` has **3–4× higher true out-of-sample $R^2$** (`RotatedRing c2`: `0.88 vs 0.25`; `StochNet c2`: `0.76 vs 0.18`)!
   - **Smoking gun**: On `StochNet R1`, `Layer0-Gated-CK` pitted `60D M_0` against `60D L0M2` (symmetric hyperparameter overfitting -> bias canceled -> gate opened!), immediately beating BOTH `SCBO-q1` (`40.66 vs 50.82`) AND `SAAS-MAP-SCBO` (`40.66 vs 48.69`) at equal total cost `r=100` with `10/10` feasibility!
2. **Finding 2 — Latent-Only Variance Collapse on Unmodeled Orthogonal Residuals**:
   - Even with `TEST_R2 = +0.87` (`CoupledTrig c0`) and `+0.51` (`StochNet c0`), `M_2` suffered extreme test log-likelihood spikes (`-12.20`, `-3.85`) because `M_2` projects strictly onto truncated $\hat{U}^\top x$ (`r_eff = 2..4`) with zero orthogonal ambient residual kernel and tiny noise floor, causing severe predictive overconfidence whenever residual energy exists outside $\mathrm{span}(\hat{U})$.
3. **Finding 3 — Encoder Subspace Starvation & Dense-Operator Failure**:
   - On `StochNet60D_MF`, linear deterministic `con[3]` (`val_r2 = 0.935`) dominated the unnormalized multi-task Jacobian Gram matrix $\hat{C} = \sum_j c_j J_j^\top J_j$, absorbing 96% of SVD energy and collapsing `r_eff` to `2.1` (starving `con[0..2]`).
   - On `Rover56D_MF`, curvature (`con[1]`) and energy (`con[2]`) are dense full-rank 56D quadratic operators (`corr(raw, hi) = 0.84, 0.98`), which a rank-12 group-lasso (`lambda=1.5e-2`) bottleneck collapsed to `val_r2 ~ 0` (`corr(L15, hi) = 0.01, 0.07`). Moreover, at `vol = 0.05%`, `600` uniform Sobol points contain ~`0.3` feasible trajectories and `con[0]` (obstacle clearance) has only `+0.17` raw correlation on random zig-zag trajectories.
4. **Finding 4 — Economic Reality of Fixed Upfront `N_low = 600` Purchase Under `R3`**:
   - Even with exact `0.000` gate shutdown and `10/10` bit-identical trajectories to `SCBO-q1` at `equal_nhi_40`, pre-purchasing all `600` cheap calls upfront guarantees strictly negative equal-total-cost harm under `R3` (`-6` to `-12` high-fi calls lost).

---

## 3. Strategic Fork Presented for Your Deep Analytical Review

We explicitly honor our Phase 0 Kill-Gate: we will **NOT** move to Phase 1 on the current Phase 0 v1 design. Instead, we see a crisp scientific choice between two paths and want your candid, ruthless *Operations Research* / *NeurIPS* judgment:

- **Option A — Targeted Scientific Redesign (`Phase 0 v2` Mechanism Fix, Directly Validating Your Round-1 Theoretical Blueprint)**:
  1. **Replace fixed-hyperparameter LOO with true Prequential One-Step-Ahead Predictive Weighting (`Theorem B`)**: scores every expert $p_{k,t}(Y_t \mid \mathcal{D}_{t-1})$ strictly before observing $Y_t$, eliminating the $d > n$ ARD LOO hallucination trap AND proving exact pathwise adaptive log-loss protection!
  2. **Hybrid Latent + Isotropic Orthogonal Residual Kernel (`M_2`)**: $k(x, x') = \sigma_z^2 k_{\mathrm{ARD}}(\hat{U}^\top x, \hat{U}^\top x') + \sigma_\perp^2 k_{\mathrm{iso}}(x, x')$ (`r_eff + 2` hyperparameters total -> zero 50D overfitting AND zero variance collapse outside $\hat{U}$!), plus **trace-normalized per-constraint Jacobian Gram weighting** and **validation-selected ridge/MLP low-fi surrogate** (so dense operators like `Rover56D` don't collapse under group-lasso!).
  3. **Probe-Then-Commit Adaptive Source Acquisition (`Theorem D`)**: start with small `N_probe = 100` cheap calls (cost = `1` high-fi call at `r=100`, `2` at `r=50`); commit the remaining `500` cheap calls ONLY if early prequential evidence beats the null `M_0`, slashing `R3` equal-total-cost harm by `6x`!
  4. **Tighten the Thesis Around the Honest Discovery**: *"Why Naive Empirical-Bayes LOO Fails in High-Dimensional Asymmetric Multi-Fidelity Constrained BO — and How Prequential Hybrid-Kernel Gating with Probe-Then-Commit Acquisition Fixes It."*
- **Option B — Fundamental Scope Pivot / Kill**:
  - If `Layer0-Gated-CK` already beats `SCBO`/`SAAS` on `StochNet R1` (`40.66` vs `50.82`/`48.69`) and `SCBO`/`SAAS` already solve 50D synthetic tasks (`vol=1.3%`) easily in `46` calls, is Layer-1.5 representation learning even the true bottleneck — OR should the paper pivot either to (i) **Prequential Multi-Fidelity Constraint Gating + Probe-Then-Commit Economic Stopping** (treating representation as an adaptive bank of low-fi experts including KRR/Ridge/Active-Subspace rather than forcing one bottleneck MLP!), OR (ii) **genuinely low-feasibility / higher-dim (`d = 100–124`, MOPTA08 / SimOpt) regimes** where pure ambient `SCBO`/`SAAS` actually struggle to find feasibility in `40–50` calls?

Please diagnose our empirical ledger ruthlessly and tell us whether **Option A**, **Option B(i)** (adaptive expert bank + prequential gating + probe-then-commit), or **KILL** is the highest-impact, genuinely publishable path!
