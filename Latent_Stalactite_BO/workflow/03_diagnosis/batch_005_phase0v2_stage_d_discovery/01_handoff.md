# Paper 3 (`Latent_Stalactite_BO`) — Round 5 Stage D Discovery Report & Stage P Protocol Freeze Request (Option B(i))

> **Active Branch**: `paper3/latent-stalactite-bo` (strict isolation; Paper 1 `SC-OLH-KG/`, Paper 2 `Bidirectional_Meta_Pruner/`, and archived Phase 0 v1 files `gp_core.py`, `l15_stalactite.py`, `run_phase0_kill_gate.py` untouched — verified byte-identical to `0c1896db`)  
> **Stage D v4 Cluster Cohort**: `stage_d_discovery_v4` on `node001–node006` (`18/18` shards, discovery seeds `0–2` × 6 cells, `schema_version = 4`, `burn_in = 8`, `preq_df = 5.0`, `lowfi_sliced_to_expensive_only = True`, `all_theorem_b_inequalities_hold = True`, **`sha256[:16] = 6615e07cc42a6a95`**, attached as `stage_d_discovery_summary.json`)  
> **Regression Suite**: `tests/test_stage_d_and_prequential.py` — **`8/8` passed under `-W error` in `5.30s`**

---

## 1. Executive Verdict on the Hard Stage-D Gate

**Stage D PASSED decisively on strictly `c3`-isolated expensive `StochNet60D_MF` stochastic constraints (`c0, c1, c2`, with `G_low` sliced to `[0, 1, 2]` BEFORE fitting ANY low-fi surrogate or shared `L15` encoder), AND on `RotatedRing50D` and `CoupledTrig50D`, while cleanly rejecting BOTH `R3` cells AND uninformative `Rover56D_MF`.**

### Four Critical Findings & Fixes Made Strictly on Discovery Seeds `0–2`

1. **Finding #1 — Unregularized 50–60D ARD Null Confounded Calibration with Transfer (`v1` $\to$ `v2`)**:
   - In `v1`, unregularized ARD `E0_AmbientGP` (`noise_var -> 1e-5`) had severe under-coverage (`cov95 = 0.47–0.70`, `preq_lpd = -2.4..-6.2`), allowing `E3_L15_HybridRes` (`cov95 = 0.90–0.97`) to win `0.67–1.00` prequential weight even on `R3` with `rho = 0`, while unregularized ARD residual GPs crippled `E1_Ridge` and `E2_KRR` despite their strong true correlation (`r = 0.71–0.95`).
   - **Fix**: Constructed a **Calibrated Null Family** $\mathcal{M}_0 = \{\text{E0\_IsoAmbient}\;(0.40),\; \text{E0\_RegAmbientSAAS}\;(0.40)\}$ ($\Pi_0 = 0.80$) vs a **Matched Source Transfer Family** $\mathcal{M}_S = \{\text{E1\_Ridge\_IsoRes},\; \text{E2\_KRR\_IsoRes},\; \text{E3\_L15\_HybridRes}\}$ ($0.20/3$ each).
   - `E0_IsoAmbient`, `E1_Ridge_IsoRes`, and `E2_KRR_IsoRes` share the exact same class (`CalibratedIsoUKGP`), kernel, bounds (`noise_bounds = (1e-3, 1.5)`), intercept arithmetic, and weakly-informative MAP prior (`log_sn2 ~ N(log 0.03, 1.5^2)`, `log_sf2 ~ N(0, 1.2^2)`, `log_ls ~ N(log(0.5 sqrt(d)), 1.5^2)`). Whenever `rho = 0` holds along the optimization path (or at fixed kernel hyperparameters), `E1/E2` reduce identically to `E0_IsoAmbient`. `HybridUniversalKrigingGP` shares the matched total-signal-variance MAP prior `log(sf2_z + sf2_amb) ~ N(0, 1.2^2)` (exact analytical gradients verified against finite differences by both pytest and Tier-1 Codex).

2. **Finding #2 — Gaussian Prequential Tails Allow Single-Outlier Variance-Inflation Gaming at Small $n$ (`v2` $\to$ `v3`)**:
   - Under light-tailed Gaussian prequential scoring, a single 5.5-$\sigma$ spike on skewed constraints (`RotatedRing R3 s1 c1` at `t=6`, `StochNet R3 s1 c1` at `t=11`) penalized `E0_Iso` by `-16.1` nats while a spurious `rho > 0` regressor's extra UK trend variance `u^T A^{-1} u` widened `sd` from `0.09` to `0.18`, gifting `+8..+12` nats on one garbage observation.
   - **Fix**: Adopted the proper normalized **Student-$t_5$** predictive density $p_{k,t}(y_t) = \mathrm{StudentT}_5(y_t;\; \mu_{k,t}, \sqrt{v_{k,t}})$ (`burn_in = 8`, overflow-safe up to `|z| = 1e155`, $\int p_{k,t}(y)\,dy = 1$ verified to `1e-8`). Because Student-$t_5$ is a valid normalized density, **exact pathwise Theorem B holds verbatim** against BOTH the Null Family mixture ($\le \log(1/0.80) = 0.2231$ nats) AND each individual null expert ($\le \log(1/0.40) = 0.9163$ nats) — verified `True` on `18/18` cluster shards. Log-weight updates are shift-invariant (preserving exact prior odds even under equal `-1e16` scores), and `sample_joint` uses exact zero-jitter PSD factorization (duplicate test rows receive identical draws).

3. **Finding #3 — Tier-1 Codex Caught Indirect `StochNet c3` Leakage Into Shared `L15` Encoder (`v3` $\to$ `v4`)**:
   - In `v3`, although `c3` was excluded from `expensive_con_indices` and the HF15 probe, `_fit_lowfi_bundle` trained the shared `TraceBalancedL15Encoder` on all 4 columns `G_low[:, 0:4]`, allowing deterministic `c3` to share hub-location signal (`region_a`, `region_b`) with `c0..c2` (`c2` `Hyb` Local $R^2$ was `+0.67` with `c3` vs **`+0.51`** strictly without `c3`).
   - **Fix (`v4`)**: Sliced `G_low` to `expensive_con_indices = [0, 1, 2]` **before** fitting `Ridge`, `KRR`, `TraceBalancedL15Encoder`, and `L15ManifoldEncoder` (`lowfi_sliced_to_expensive_only = True` verified across all 18 shards and enforced by `aggregate_stage_d`). Even with **zero `c3` access**, `E3_L15_HybridRes` still beats BOTH calibrated nulls AND `AmbientOnly` (`Ridge/KRR`) on `StochNet R1 c1` and `c2`!

4. **Finding #4 — Why High-Fi Prequential Evidence Separates `R1` from `R3` Where Low-Fi `val_R^2` Fails**:
   - On `StochNet R1` (`N_low = 100`), noisy 4-rep `G_low` attenuates low-fi `val_R^2` to `[0.02, 0.08, 0.00]`, yet denoised `Ridge/KRR` already achieves true correlation `r = [0.57, 0.58, 0.45]` with 200-scenario `G_hi` (rising to `[0.78, 0.76, 0.77]` at `N_low = 600`). Conversely, smooth wrong-physics `StochNet R3` has huge low-fi `val_R^2 = [0.73, -0.01, 0.91]` yet zero/negative correlation with `G_hi`. Only high-fi prequential scoring separates them!

---

## 2. Stage D v4 Quantitative Results (`stage_d_discovery_summary.json`, `sha=6615e07cc42a6a95`)

### A. Held-Out 200-Pt Local TR Predictive Quality (`n = 40`, `N_low = 600`, Strictly Expensive Constraints Only)

*(Held-out 200-pt Uniform/Local test metrics use standard matched-variance Gaussian LPD, $R^2$, 95%-CI coverage, and feasibility Brier score; JSON separately logs both `preq_lpd_student_t` and `preq_lpd_gauss`.)*

| Cell & Constraint | `E0_IsoAmbient` (`LPD / R² / Brier`) | `E0_SAAS` (`LPD / R² / Brier`) | `E2_KRR_IsoRes` (`LPD / R² / Brier`) | **`E3_L15_HybridRes` (`LPD / R² / Brier`)** | Bank `non_null` (mean w: `Iso/SAAS/Rdg/KRR/Hyb`) |
|---|---|---|---|---|---|
| **`StochNet R1` `c0`** (Reg-A mean) | `+1.54 / +0.05 / 0.206` | `+1.37 / -0.37 / 0.240` | `+1.54 / -0.07 / 0.207` | **`+1.55 / -0.12 / 0.207`** | **`1.00`** (`0.00 / 0.00 / 0.43 / 0.27 / 0.30`) |
| **`StochNet R1` `c1`** (Reg-B mean) | `+1.37 / -0.27 / 0.198` | `+1.59 / -0.05 / 0.179` | `+1.42 / -0.31 / 0.161` | **`+1.61 / -0.02 / 0.157`** | **`1.00`** (`0.00 / 0.00 / 0.24 / 0.29 / 0.47`) |
| **`StochNet R1` `c2`** (90%-CVaR) | `-0.50 / +0.08 / 0.182` | `-0.71 / +0.07 / 0.201` | `-0.26 / +0.46 / 0.146` | **`-0.21 / +0.51 / 0.139`** | **`1.00`** (`0.00 / 0.00 / 0.28 / 0.13 / 0.59`) |
| **`RotatedRing R1` `c2`** (shell) | `+0.78 / +0.45 / 0.065` | `-3.84 / +0.31 / 0.083` | **`+2.13 / +0.96 / 0.014`** | `+1.93 / +0.94 / 0.019` | **`1.00`** (`0.00 / 0.00 / 0.70 / 0.28 / 0.02`) |
| **`CoupledTrig R1` `c0`** | `+0.20 / -0.11 / 0.124` | `+0.19 / +0.64 / 0.079` | `+0.66 / +0.58 / 0.066` | **`+0.82 / +0.68 / 0.057`** | **`1.00`** (`0.00 / 0.00 / 0.34 / 0.32 / 0.34`) |
| **`StochNet R3` `c0 / c1 / c2`** (`nlow=600`) | `+1.54 / +1.37 / -0.50` | `+1.37 / +1.59 / -0.71` | `+1.54 / +1.27 / -0.49` | `+1.53 / +1.35 / -0.49` | Exog `0.20 / 0.39 / 0.20`; Adap **`0.19 / 0.08 / 0.29`** |
| **`StochNet R3` `c0 / c1 / c2`** (`nlow=100`, where Adaptive stops) | `+1.54 / +1.37 / -0.50` | `+1.37 / +1.59 / -0.71` | `+1.54 / +1.37 / -0.50` | `+1.54 / +1.36 / -0.50` | Exog `0.20 / 0.27 / 0.28`; Adap **`0.20 / 0.11 / 0.29`** |
| **`RotatedRing R3` `c0..c3`** (`nlow=600`) | `-0.22 / -0.22 / +0.78 / +0.57` | `+0.08 / +0.08 / -3.84 / +0.90` | `-0.22 / -0.22 / +0.79 / +0.56` | `-0.22 / -0.22 / +0.81 / +0.56` | Exog `0.16–0.22`; Adap `nlow=100`: **`0.08–0.28`** |
| **`Rover56D R1` `c0..c2`** | all `local_r2 < 0` | all `local_r2 < 0` | all `local_r2 < 0` | all `local_r2 < 0` | Confirmed dropped from Stage P |

*(Note on full honesty for `StochNet R3 c1`: at `nlow=600`, `E2_KRR` has Local LPD `+1.27` vs `E0_Iso +1.37` — a `0.10` gap — while `E3_Hyb` is `+1.35`, and on Adaptive BO replay `n=40` the bank assigns only `0.08` total non-null mass to `c1`; at `nlow=100`, where `Adaptive` stops, `E2_KRR` matches `E0_Iso` to `0.00`.)*

### B. Frozen HF15 Probe-Then-Commit Purchasing Rule (Discovery Seeds `0–2`, Strictly Expensive Constraints)

At checkpoint **HF15** (after `N_low = 100` cheap probe and `15` high-fi evaluations, scoring chronologically `t = 8..14` via proper Student-$t_5$ predictive density):
$$S_{15} \;=\; \sum_{j \in \mathcal{J}_{\mathrm{exp}}} \max\!\Big(0,\;\; \max_{k \in \{E_{1,\mathrm{Ridge}},\, E_{2,\mathrm{KRR}}\}} \mathrm{LL}^{(t_5)}_{8:15}(k, j) \;-\; \max_{k \in \{E_{0,\mathrm{Iso}},\, E_{0,\mathrm{SAAS}}\}} \mathrm{LL}^{(t_5)}_{8:15}(k, j)\Big)$$
**Decision Rule (Domain-Agnostic Canonical 1-Nat Threshold)**:
- **Commit** (`+500` additional nested Sobol low-fi evals $\to N_{\mathrm{low}} = 600$) iff **$S_{15} \ge 1.0$** nat; otherwise **Stop** at $N_{\mathrm{low}} = 100$ (saving `5` HF-eq on `RotatedRing` and `10` HF-eq on `StochNet`).

| Cell (`N_low = 100` Probe at `HF15`, `StudT5[8:15]`, Expensive Cons Only) | Exogenous `S_15` (`s0, s1, s2`) | **Adaptive BO Replay `S_15` (`s0, s1, s2`)** | Commit Rate (`S_15 >= 1.0`: EXOG / ADAP) |
|---|---|---|---|
| **`StochNet60D_MF / R1_LowRep4`** (`c0, c1, c2` ONLY) | **`+8.07, +12.11, +1.39`** | **`+6.21, +4.36, +8.13`** | **3/3 / 3/3 (100%)** |
| **`RotatedRing50D / R1_Aligned`** (`c0..c3`) | `+0.52, +1.11, +2.58` | **`+2.44, +1.16, +2.53`** | **2/3 / 3/3 (100% ADAP)** |
| **`CoupledTrig50D / R1_Aligned`** (`c0..c3`) | **`+9.69, +15.18, +8.32`** | **`+6.02, +8.56, +10.72`** | **3/3 / 3/3 (100%)** |
| **`StochNet60D_MF / R3_MismatchedDist`** (`c0, c1, c2` ONLY) | **`+0.00, +0.00, +0.00`** | **`+0.00, +0.00, +0.00`** | **0/3 / 0/3 (0% false pos)** |
| **`RotatedRing50D / R3_Garbage`** (`c0..c3`) | **`+0.00, +0.00, +0.00`** | **`+0.42, +0.00, +0.00`** | **0/3 / 0/3 (0% false pos)** |
| **`Rover56D_MF / R1_CoarsePhysics`** (uninformative) | `+0.17, +0.11, +0.42` | `+0.00, +0.59, +0.28` | **0/3 / 0/3 (auto-declined!)** |

**Exact Piecewise Theorem B on Commit (`t = 15`)**: When `PreqBank-Adaptive100to600` commits at `HF15`, it purchases `X_low[100:600]`, fits `(Ridge_600, KRR_600, L15_600)` strictly on `(X_low[:600], G_low[:600, J_exp])`, and **resets** the prequential weights at `t = 15` to the fresh prior `[0.40, 0.40, 0.20/3, 0.20/3, 0.20/3]` for all post-commit steps `t = 15..T-1` — guaranteeing **zero retroactive post-selection leakage** and an exact two-phase Theorem B regret bound of $\le 2 \log(1/0.80) = 0.446$ nats (or $\le 0.223$ nats if non-committed).

---

## 3. Proposed Stage P Frozen 80-Shard Cluster Pilot Protocol (Requesting Sign-Off to Build & Run)

1. **Matrix (`80` Shards = `20` Fresh Paired Seeds `20–39` × `4` Cells)**:
   - `RotatedRing50D / R1_Aligned` & `R3_Garbage`: `r = 100`, total budget `B = 46.0` HF-eq (`100` low-fi = `1.0` HF-eq, `600` low-fi = `6.0` HF-eq).
   - `StochNet60D_MF / R1_LowRep4` & `R3_MismatchedDist`: `r = 50`, total budget `B = 52.0` HF-eq (`100` low-fi = `2.0` HF-eq, `600` low-fi = `12.0` HF-eq).
2. **StochNet Cheap Exact Working-Capital `c3` Contract (Strictly Shared by All 7 Arms)**:
   - On `StochNet60D_MF`, ALL 7 arms receive identical zero-cost exact access to the algebraic working-capital constraint `g_3(x)` (`bench.eval_cheap_g3(X_cand)`) during candidate selection (exact `g_3` replaces GP draws on `c3` for every arm, AND `c3` is sliced out before fitting any low-fi surrogate, active-subspace encoder, prequential bank, or `HF15` probe statistic `J_exp = [0, 1, 2]`). True high-fi feasibility still requires all 4 constraints `G_hi[:, 0:4] <= 0`.
3. **Exact 7 Paired Arms (Corridor Gradients Disabled Globally; Shared TR & Full-Pool `n_cand=600` TS Backbone)**:
   - `SCBO-q1`: pure high-fi `ExactMatern52GP(ard=True)` baseline (runs to full `B` HF evals).
   - `SAAS-MAP-SCBO`: pure high-fi `SAASMatern52GP` strong baseline (runs to full `B` HF evals).
   - `Layer0-Gated-CK`: v1 coordinate-level gated co-kriging baseline (`N_low = 600`, sliced to `J_exp`, runs to `B - 600/r` HF evals).
   - `PreqBank-Fixed100`: calibrated 5-expert Student-$t_5$ prequential bank with fixed `N_low = 100` (`B - 100/r` HF evals).
   - `PreqBank-Fixed600`: calibrated 5-expert Student-$t_5$ prequential bank with fixed `N_low = 600` (`B - 600/r` HF evals).
   - `PreqBank-AmbientOnly600`: matched 4-expert bank (`E0_Iso + E0_SAAS + E1_Ridge + E2_KRR`, `0.40/0.40/0.10/0.10`, dropping ONLY `E3_L15_HybridRes`) at `N_low = 600` (`B - 600/r` HF evals).
   - `PreqBank-Adaptive100to600`: starts at `N_low = 100`, applies the frozen `HF15` `S_15 >= 1.0` commit rule (strictly on `J_exp`), buys `+500` low-fi evals iff committed (`B - 600/r` HF evals) else stays at `N_low = 100` (`B - 100/r` HF evals).
   - **Exact Hierarchical Mixture Thompson Sampling**: For each expensive constraint $j$ at step $t$, draw expert $k_j \sim \mathrm{Categorical}(w_{j,t})$ (exact posterior sample from $q_{j,t} = \sum_k w_{j,t,k} \mathcal{GP}_k$) and draw one exact zero-jitter PSD joint sample from expert $k_j$; for $t < 8$ (`burn_in`), use prior weights.
4. **Primary Endpoint & Hard Kill Rule (Cost-Integrated Feasible Utility $A$)**:
   - From raw step-level `(f_hi, G_hi, cost_after_step)` receipts (initial low-fi batch paid at $c = N_{\mathrm{low},0}/r$, each HF eval adds $+1.0$, and if `Adaptive` commits at HF15, $+500/r$ is paid immediately before HF16), define:
     $$U(c) = \mathbb{I}\{\text{feasible point observed by cost } c\} \cdot \mathrm{clip}\!\left(\frac{f_{\mathrm{ref}} - f^*_{\mathrm{feas}}(c)}{f_{\mathrm{ref}} - f_{\mathrm{good}}},\; 0,\; 1\right), \qquad A = \frac{1}{B} \int_0^B U(c)\,dc.$$
   - Fixed pre-declared constants (frozen before touching seeds `20–39`): `RotatedRing50D` `(f_ref=3.5, f_good=-1.5)`; `StochNet60D_MF` `(f_ref=120.0, f_good=55.0)`.
   - **Hard Stage-P Kill Rule**: PASS requires (1) on `StochNet R1` (`r = 50`), `PreqBank-Adaptive100to600` (and/or `PreqBank-Fixed600`) beats **BOTH** `SAAS-MAP-SCBO` and `Layer0-Gated-CK` with paired mean $\Delta A \ge 0.02$ and paired 95% bootstrap LCB $> 0$; AND (2) equal-total-cost `R3` non-inferiority on BOTH `StochNet R3` and `RotatedRing R3` vs `SAAS-MAP-SCBO` (paired 95% LCB of $\Delta A > -\Delta_{\mathrm{NI}}$ with $\Delta_{\mathrm{NI}} = 0.03$). Otherwise **KILL before Phase 1**.

---

## 4. Four Focused Sign-Off Questions for `6 Pro` Max

1. **Stage D Sign-Off**: Do the strictly `c3`-isolated Stage D v4 results (`stage_d_discovery_summary.json`, `sha=6615e07cc42a6a95`) pass the Hard Stage-D Gate and authorize building & launching Stage P?
2. **Objective GP Parity (`f_hi`)**: Should ALL `PreqBank-*` arms use `SAASMatern52GP` (matching the strongest high-fi baseline `SAAS-MAP-SCBO`) OR `ExactMatern52GP(ard=True)` (matching `SCBO-q1` & `Layer0-Gated-CK`) for the pure-high-fi objective model $f_{\mathrm{hi}}$, so the contrast is 100% unconfounded?
3. **HF15 Commit Rule & Post-Commit Reset**: Do you approve freezing $S_{15} \ge 1.0$ nat (`StudT5[8:15]`, strictly on `J_exp`) + exact post-commit weight reset at `t = 15`, or suggest any adjustment before Stage P code freeze?
4. **Stage P Scale & Non-Inferiority Margin**: Do you approve $(f_{\mathrm{ref}}, f_{\mathrm{good}}) = (3.5, -1.5)$ (`RotatedRing`), $(120.0, 55.0)$ (`StochNet`), and $\Delta_{\mathrm{NI}} = 0.03$ on $A \in [0, 1]$?
