# Round 3 Triage Decision — Phase-0 Adjudication, Record Amendments, & Phase-0.5 Contract

- **Round**: `batch_003_phase0_32block_empirical_results`
- **Web Reviewer**: ChatGPT Web `6.3 Astra Pro` (`max`, 1105.6s, `model_downgrade_suspected=false`, full attachments saved in `attachments/Paper4_Phase0_Ruling.{md,pdf}`)
- **Verdict**: **`REPAIR -> CONDITIONAL GO FOR PHASE 0.5; HOLD PHASE-1 CONFIRMATION`**
- **Target Venue**: ***Operations Research***
- **Updated Working Title**: ***Replication Allocation and Sign-Uncertain Transfer for Heteroscedastic Stochastic Simulation***

---

## 1. Immediate Record Amendments (`P0-01` — Accepted 100%)

Neon audited `6.3 Astra Pro`'s independent 512-row contamination replay and accepts all three mandatory record corrections without reservation:

1. **Contamination VaR-regret count vs. `Signed2SlopeGammaReg`**:
   - **Retracted claim**: "15/16 oracle-mean wins".
   - **Verified ground truth**: **`14/16` oracle-mean wins** (`dVaR = -0.09024 [-0.13133, -0.04914]`; two losses: `coherent_adversarial rho=1.0` `0.54549 > 0.35858` and `wrong_support rho=0.25` `0.41814 > 0.40926`), and on the **operationally primary fitted full-dimensional mean** (`fitted_full_d`), **`8/16` wins** (`dVaR = -0.02796 [-0.07249, +0.01658]`, not statistically significant).
   - **Harder decisive finding from Astra's skew replay**: Applying the leading skew correction symmetrically across all methods cuts `GammaEB` contamination RMSE from `0.6261 -> 0.5247` AND cuts `GlobalWarmCold` to `0.5289` (`dMSE = -0.00447 [-0.01075, +0.00181]`, fitted VaR `0.7652` vs `0.7442`, `dVaR = +0.02097 [-0.00901, +0.05095]`). Thus **skew correction alone does NOT establish blockwise superiority over a corrected global model**.
2. **Retraction of "$2.47\times$ Fisher information" phrasing**:
   - $Z = \log S^2 - \psi(a) + \log a$ is invertible, so the exact log-Gamma and Gamma experiments have identical Fisher information $I_Z(g) = I_{S^2}(g) = a$.
   - The quantity $a\psi_1(a)$ (`2.4674` at $r=2$, `1.4022` at $r=4$) is the **asymptotic variance inflation of a naive unweighted corrected-log average relative to the efficient Gamma estimator**, NOT a Fisher-information ratio.
3. **Theorem 3 & `harm_fraction` interpretation + Spectral demotion**:
   - `harm_fraction = 0.0` in `phase0_summary.json` is the user-supplied **noninferiority margin parameter**, not a measured harm rate.
   - At $L=0.1$, every clipped predictor incurs cumulative KL $\le 0.2172$ while $\log(2)/\eta \ge 1.532$, so **24/112** Theorem-3 checks pass automatically; future summaries will report nonvacuous fraction, `ucb95`, and exact (non-zero-clamped) `max_curvature`.
   - The **spectral 4-way experiment** is demoted strictly to a misspecification/negative control (since $\hat g \equiv 0$ achieves `0.6/sqrt(3) = 0.3464` RMSE, beating both `dct_decay` `0.3787` and `FPCA8` `0.4228`, and isotropic scores give `FPCA8` no privileged population subspace).

---

## 2. Independent Verification of New Theoretical Results (Neon Symbolic + Quadrature Check)

Before adopting any new formula from `6.3 Astra Pro`, Neon independently verified every single expression in SymPy + deterministic SciPy quadrature (`scratch/p4_verify_astra_r3_math.py`, exit 0):

1. **Scale-Invariant Unknown-Baseline Allocation Law (`Corollary 1C`) — VERIFIED EXACT (`diff = 0`)**:
   - Under unknown per-source multiplicative variance scale, maximal invariant $p_i = S_i^2/\sum_j S_j^2 \sim \mathrm{Dirichlet}(a,\dots,a)$, $T=na$, exact scale-free likelihood ratio $L_v(\sigma) = \exp(-a\sigma b \sum v_i)(\sum p_i e^{-\sigma b v_i})^{-T}$:
     $$\mathbb{E}[c_{12}^2] = a^2 \frac{T^3 + (2-2a)T^2 + (2a^2+2a+1)T - 6a^2}{(T+1)(T+2)(T+3)}, \qquad F_B^{\mathrm{inv}}(r) = n(n-1)\mathbb{E}[c_{12}^2].$$
   - Asymptotic expansion at $r = c\sqrt{B}$: $F_B^{\mathrm{inv}}/(B^2/4) = 1 + (-3c - 2/c)B^{-1/2} + (4c^2 - 2 + c^{-2})B^{-1} + O(B^{-3/2})$, uniquely maximized at $c^\star = \sqrt{2/3} \approx 0.8165$, giving **$r^\star_{\mathrm{inv}} \sim \sqrt{2B/3}$** vs. known-scale **$r^\star_{\mathrm{known}} \sim \sqrt{2B}$**!
   - Concrete reversal at $B=128$: `F_known(r=16) = 3150 > F_known(r=8) = 2940`, whereas `F_inv(r=8) = 2437.00 > F_inv(r=16) = 2334.38`.
2. **Persistent Joint-Mode Bias & Double-Order Cancellation (`Proposition 1`) — VERIFIED EXACT**:
   - Under $g_i = \alpha_0 + u_i$, $u_i \stackrel{iid}{\sim} \mathcal{N}(0,t)$, $N \to \infty$ at fixed $a=(r-1)/2$:
     $$c_t - \alpha_0 = -\frac{t}{2} + \frac{a+1}{2}t^2 - \frac{(a+1)(3a+11)}{6}t^3 + O(t^4), \qquad c_{t,\mathrm{skew}} - \alpha_0 = +\frac{a+1}{6}t^3 + O(t^4).$$
   - Deterministic quadrature at $a=0.5, t=0.5$: uncorrected `= -0.171831`, skew-corrected `= +0.002134` (exact 6-digit match). Note: prior art check against Breslow & Lin (1995 *Biometrika*) / GLMM PQL bias correction is mandatory before claiming novelty beyond the Gamma-contrast simulation-metamodeling specialization.
3. **Phase-1 Operational Candidate (`MMLIB100` Risk-Sensitive Stochastic Project Crashing) — VERIFIED EXACT (`diff = 0`)**:
   - Two-parallel-path model $T = \max(\mu_1 - x_1 + U, \mu_2 - x_2 + V)$ gives exact $V_T(d) = \frac{1}{18} + \frac{d^2}{12} + \frac{d^3}{18} - \frac{d^4}{4} + \frac{d^5}{6} - \frac{d^6}{36}$, $V_T'(d) = \frac{d(1-d)^2(1+3d-d^2)}{6} > 0$, and mixed interaction derivative $-(\log V_T)''(d)$ flipping from **`-2.975389`** ($d=0.1$) to **`+1.136792`** ($d=0.5$) without changing which path is critical!
   - Strictly **0% overlap** with Paper 1 (not inventory, queueing, power grid, or traffic). **HELD pending Phase-0.5 confirmation**, per Astra's ruling.
4. **BayesRaw Theorem-2 Flag Calibration**: Exact 2D integral gives population joint root-risk `0.192` vs bound `0.090`; Astra's $10^6$-trial MC confirms `8.60%` single-cell flag rate (`28.99%` zero-error rate). Preserved as a calibrated rare-event diagnostic.

---

## 3. Frozen Phase-0.5 Engineering & Falsification Contract (`P0-01` .. `P0-09`)

Proceeding directly to Round 4 (`batch_004_phase05_repair_and_build`) under Scheme A (`Neon` Harness -> `Codex gpt-6.3-astra @ ultra` coder -> Independent `Codex read-only` audit `PASS P0=0` -> `check-pre-experiment` -> `node001–node006` cluster run on **fresh confirmation blocks `32–63`**):

1. **Provenance & Preservation (`P0-02`, `P0-08`)**:
   - Freeze `phase0_32blocks_v1` (`blocks 0–31`) untouched as development data.
   - Bump `shards.VERSION = 3` for Phase 0.5; embed `git_commit`, `git_dirty`, `source_digest` (SHA-256 over all `src/metaprior_var/*.py`), `solver_version`, and Python/NumPy/SciPy versions into every shard and `config_fingerprint`. Add solver-agreement regression test (`Signed2SlopeGamma` Newton vs L-BFGS-B `<1e-8`).
2. **Symmetric Leading Skewness Correction (`P0-03`)**:
   - Add dual-safe `LaplaceFit.predict_skew(m_test, K_cross, K_diag)` (`delta = 0.5 * K_cross @ (v - w * (Sigma @ v))`, `v = w * diag(Sigma)`), verified `<1e-9` vs dense form and validated against 2D quadrature & Proposition-1 quadrature.
   - Apply symmetrically to **every** latent-Gaussian Gamma predictor AND inside every `Protected` sequential prefix + fresh-site average before clipping. Never alter mode-based `log_Z` or source EM.
3. **Energy Scale & 3-State / 4-State Conserved-Prior-Mass Lattice (`P0-04`, `P0-05`)**:
   - Remove `0.5 / tr(Q)` normalization; implement clean `structure_mode` (`"legacy_norm"`, `"full_Q"`, `"diag_Q"` where `diag(Q) = E_D[D Q D]`).
   - Implement conserved-prior-mass **4-state lattice** (`{cold, structure, signed, calibrated}`, 16 masks: `P(cold,cold)=1/2`, splitting each legacy `signed` coordinate 50/50 between `signed` and `calibrated`, sum = `1.0`) alongside the nested **repaired 3-state challenger** (`{cold, structure, calibrated}`, 9 masks) and **legacy 3-state** control.
4. **Mandatory Killer Controls (`P0-06`)**:
   - `GlobalWarmCold_Skew`, `GlobalCalibrated_Skew` (3-mask global `{cold=1/2, signed=1/4, calibrated=1/4}` & 2-mask `{cold=1/2, calibrated=1/2}`), `Bayesian2SlopeGamma_Skew` (prior-matched zero-residual $\alpha\sim\mathcal{N}(0,4), \beta\sim\mathcal{N}(0,I_2)$), `Signed2SlopeGammaReg`, `ScreenedPerPairGammaRidge_Skew` (**killer non-hierarchical baseline**), `DiagRE_Gamma_Skew`, `TargetOnlyOAK_Skew`, `UnconditionalPool_Skew`, `PooledConstBaseline`, `FixedZeroBaseline`, `LogVarGaussian_OAK`, and `DecodedLogRidge`.
5. **Two New Decisive Phase-0.5 Experiments + Fresh-Block Ladder Confirmation (`P0-07`, `P0-09`)**:
   - **Exp 0.5A (Known-Scale vs Unknown-Scale Invariant Allocation)**: Exact `scale_invariant_info` + `decode_pair_invariant` across $B \in \{64, 128\}$, $r \in \{2,4,8,16,32\}$, $b \in \{0.25, 0.40\}$ under zero-intercept vs random-intercept $\alpha_s \sim \mathcal{N}(0,1)$ archives, testing the exact `r=16 -> r=8` reversal!
   - **Exp 0.5B (Hard Multi-Pair Random-Sign Rank-1 Impossibility Benchmark)**: $d=100, M=24$, 3 randomly located disjoint pairs + 3 shared mains, $b \in \{0.25, 0.40\}$, archive `16×4` + $B \in \{64, 128\}$ ($r \in \{2,4,8,16,32\}$) with coupled supports/menus, testing the exact `>= (q-1)b^2` lower bound + full ablation ladder + `ScreenedPerPairGammaRidge_Skew` + fitted-mean 95%-VaR regret!
   - **Exp 0.5C (Fresh-Block Confirmation Ladder on `blocks 32–63`)**: Re-evaluate `partial_transfer` and `contamination` across the full prespecified ablation ladder (`LegacyRaw`, `SkewOnly`, `FullQ`, `DiagQ_3State`, `DiagQ_4State`, `Protected_4State_Skew` vs `GlobalCalibrated_Skew`, `Bayesian2SlopeGamma_Skew`, `ScreenedPerPairGammaRidge_Skew`, `TargetOnlyOAK_Skew`) on **32 brand-new independent blocks (`32–63`)**!
   - **Predeclared Materiality Rule (`P0-09`)**: Primary operational endpoint = paired `fitted_full_d` 95%-VaR decision regret; minimum material gain $\delta_{\mathrm{op}} = 0.025$ (one-sided $\mathrm{UCB}_{95\%} < -0.025$ vs BOTH corrected global borrowing AND matched slope / per-pair ridge, with adverse-regime $\mathrm{UCB}_{95\%}$ vs cold $\le +0.025$). If blockwise fails while replication allocation improves operational outcomes at equal cost -> pivot cleanly to the Simulation-Design paper on `MMLIB100` project crashing!
