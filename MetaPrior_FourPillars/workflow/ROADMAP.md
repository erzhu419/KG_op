# Paper 4: *When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty* — Research ROADMAP

> **Target Venue**: ***Operations Research*** (approved by PI on 2026-12-13; pivoted after Round-5 Phase-0.5 confirmation falsification & hostile editorial adjudication).  
> **Workspace**: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars`  
> **Git Isolation**: Dedicated branch `paper4/four-meta-priors` (branched cleanly from `main`, **0% overlap / ZERO imports** from Paper 1 `SC-OLH-KG/`, Paper 2 `Bidirectional_Meta_Pruner/`, or Paper 3 `Paper3_Research_Program/`).  
> **Cluster Policy (`AGENTS.md`)**: Local WSL strictly for editing, deterministic unit/quadrature tests, and compact summaries; ALL multi-block sweeps run on remote `scheduleurm` (`node001–node006`, `vram=0`, `OMP/MKL/OpenBLAS_NUM_THREADS=1`).  
> **Orchestration**: Adaptive Neon-Hub (`Neon` Harness + `Codex gpt-6.3-astra @ ultra` coder/auditor + ChatGPT Web `6.3 Astra Pro` max analyst; **ZERO `/swarm` workers**).  
> **Web Alias**: `MetaPrior-FourPillars-code-gpt` (ChatGPT Web `6.3 Astra Pro` max).

---

## 1. Core Research Question & Paper Spine (Post-Phase-0.5 Pivot)

**Core Question**: *When historical stochastic-simulation tasks share a sparse heteroscedastic variance structure under uncertain effect directions and unknown baseline variance scales, (1) how should a fixed simulation budget be split between design sites and replications across weak-signal vs. fixed-signal and Gaussian vs. non-Gaussian regimes, and (2) under what replication, reuse-horizon ($H$), menu-access, and regime-shift conditions is acquiring a transferable simulation archive economically justified over direct target-only simulation?*

**Strict Editorial & Code Isolation**:
- **Paper 1 (`SC-OLH-KG`)**: **0% overlap.** Paper 4 excludes Paper 1's 12D $\psi(x)$, simulator families (`Inventory`, `Queueing`, `OPSD`, `Traffic`), 3-slot certification cascade, EC-KG, and code.

**Permanently Retired Approaches (NEVER Re-Introduce)**:
- **16-mask and 9-mask blockwise borrowing lattices** (`DiagQ_4State_Skew`, `DiagQ_3State_Cal_Skew`, `FullQ_3State_Skew`): cleanly falsified on fresh Phase-0.5 confirmation blocks `32–63` (`P0-09 FAIL`; lost to `GlobalWarmCold_Skew` by `+0.0491 [+0.0132, +0.0849]` on C and `+0.0471` on B).
- **Spectral DCT/FPCA transfer** (`exp05d`): retired as negative control (`FixedZeroBaseline 0.3442` wins both frequencies).
- **Universal optimality of $\sqrt{2B}$ or $\sqrt{2B/3}$**: disproved theoretically (limits do not commute) and empirically (`r_s=4` beats `8` overall on `exp05b`; `r_s=2` wins at `B=128, b=0.40, 14x4`).
- **Unqualified negative-transfer protection claim for `GlobalWarmCold_Skew`**: passes only `3/9` adverse checks exploratorily (`+0.1274` at 100% coherent reversal, `+0.1196` at 100% wrong support).
- **Unqualified paid-archive operational superiority under advance menu access**: overturned by equal-cost direct two-stage target-only baseline (`0.1017` vs `0.8321` on `exp05b`; sunk `H=\infty` `0.8055` vs `0.8321` unresolved).

---

## 2. Verified Theoretical Spine (Targeted for *Operations Research*)

1. **Theorem 1 & Theorem 1B (Weak-Signal Known- vs. Unknown-Scale Allocation Laws)**:
   - Under known variance scale and fair random polarity, weak-signal Hellinger affinity deficit yields $F_B^{\mathrm{known}}(r) = n(n-1)a^2$ maximized at $r^\star_{\mathrm{known}}(B) \sim \sqrt{2B}$.
   - Under unknown task-specific multiplicative variance scales, maximal invariant $p_i = S_i^2/\sum_j S_j^2$ (scaled Dirichlet, citing Chow 2022) yields exact $4 F_B^{\mathrm{inv}}(r) / B^2 = (1-h)^2(1-q)\frac{1-2q+2q^2+u(2+2q-6q^2)+u^2}{(1+u)(1+2u)(1+3u)} = 1 - \frac{2/c + 3c}{\sqrt{B}} + O(B^{-1})$ ($c = r/\sqrt{B}$), shifting the continuous global weak-signal optimum by $1/\sqrt{3}$ to $r^\star_{\mathrm{inv}}(B) \sim \sqrt{2B/3}$. (Confirmed on `exp05a`: invariant MAP `499/640` matches correctly integrated $N(0,1)$-intercept MAP `498/640`, agreeing on `637/640` cases vs misspecified zero-level `148/640`.)
2. **Theorem 1C (NEW — Competing Fixed-Signal Allocation Regime; Non-Commuting Limits)**:
   - Under fixed positive signal $b > 0$, fixed integer depth $r$, and $n \to \infty$, both known-scale and scale-invariant MAP support-recovery error satisfy the exact asymptotic exponent:
     $$-\frac{\log P_e}{MB} \longrightarrow g_b(r) = \frac{1}{r}\log\frac{2}{1 + \cosh(b)^{-(r-1)/2}}.$$
   - Because $g_b(2) > 0$ and $g_b(r) \le \log(2)/r$, the optimal replication depth stays **strictly bounded** as $B \to \infty$ (continuous optima `16.17` at $b=0.25$, `10.26` at $b=0.40$ — independently verified along with the unitary Cauchy-Schwarz upper bound and universal $8(A_0^{-1}-1)$ lower bound). Thus the $b \downarrow 0$ and $B \to \infty$ limits **do not commute**.
3. **Candidate Lemma (Non-Gaussian Centered Moment-Score Allocation Bridge)**:
   - Without invoking a Gamma likelihood, for iid replicate distributions with kurtosis $\kappa > 1$ and finite eighth moment, the centered off-diagonal U-statistic $U_s = \sum_{i<j} v_i v_j (PY)_i (PY)_j$ has exact finite-$n$ signal-to-noise with $A_n = 1 - 2/n + 2/n^2$ and $D_n = 1 - 2/n + 3/n^2 + \gamma(2/n^2 - 3/n^3)$, yielding asymptotic optimum $r^\star_{\mathrm{moment}} \sim \sqrt{4B/[3(\kappa-1)]}$ (recovering $\sqrt{2B/3}$ at Gaussian $\kappa=3$; independently verified symbolically & via MC).
4. **Theorem 2 (Unavoidable Price of Sign-Reversal Protection & Rank-1 Lower Bound)**:
   - $R_+ + R_- \ge 2b(\cosh b)^{-Nq/2}$ even with known support and adaptive target design, plus multi-pair rank-1 projection lower bound $\mathbb{E}_e\min_\beta \|\theta - \beta v\|^2 \ge (q-1)b^2$.
5. **Proposition 1 (Persistent Joint-Mode Bias, Double-Order Skew Cancellation, Non-Gaussian Kurtosis Restoration & Location-Cancellation Boundary)**:
   - For the noncanonical Gamma log link with fixed shape $a=(r-1)/2$ and latent flexibility $t > 0$ (explicitly distinguished from Breslow & Lin 1995 canonical-link GLMMs and Katsevich 2023 general skew correction), joint MAP suffers strict persistent level bias $c_t < 0$ for all $t>0$ with $c_t = -\frac{t}{2} + \frac{a+1}{2}t^2 - \frac{(a+1)(3a+11)}{6}t^3 + O(t^4)$; the leading Laplace skewness correction cancels $O(t)$ and $O(t^2)$ leaving $+\frac{a+1}{6}t^3 + O(t^4)$.
   - **Non-Gaussian qualification**: Under kurtosis $\kappa \ne 3$, the Gaussian-derived skew correction leaves first-order bias $c_{\mathrm{corrected}} = -\frac{r-1}{2r}(\kappa-3)t + O(t^2)$ (verified symbolically & via MC).
   - **Decision-level qualification (Location Cancellation & Tail Reversal)**: Under method-specific standardized-residual CVaR calibration, any constant log-variance shift $c$ cancels identically ($\hat q' e^{(\hat g+c)/2} = \hat q e^{\hat g/2}$); moreover, even oracle means and variances fail under tail-shape reversal ($T_A$ vs $T_B$: same $\sigma=1$, lower $\mu_B=99.9$, yet $\mathrm{CVaR}_{0.95}(B)=104.26 > 101$).
6. **Theorem 3 (Protected Sequential Gamma-KL Oracle Inequality — Subsidiary Only)**: Retained strictly as a subsidiary sequential calibration guarantee, not a headline claim.

---

## 3. Frozen Primary Transfer Estimator (`GlobalWarmCold_Skew`)

- **Model**: $\mathcal{M}_0: g \sim GP(0, K_0)$ vs $\mathcal{M}_1: g \sim GP(\Phi\mu, \Phi(C+U)\Phi^\top + 0.05 K_0)$, $\pi_0 = \pi_1 = 1/2$, intercept variance $4$, leading skew correction applied after Laplace evidence mixing.
- **Mandatory Secondary Controls**: `UnconditionalPool_Skew`, `GlobalCalibrated_Skew`, `DiagRE_Gamma_Skew`, raw-vs-skew ablation, and equal-cost direct target-only challengers (two-stage Gaussian plug-in / adaptive direct CVaR race, direct SAA, quantile regression, direct expected-shortfall regression, nominal schedule, time-matched adaptive race).

---

## 4. Completed Stages & Strategic Fork

- **Round 1 (`batch_001_idea_seed_four_metapriors_stress_test`) — DONE**: SOTA scan + `6.3 Astra Pro` hostile ruling + PI sign-off (`1 批准`, `2 OR`).
- **Round 2 (`batch_002_phase0_variance_transfer_build`) — DONE**: Pure-NumPy/SciPy Phase-0 library (`114/114` tests PASS, `Codex read-only` `PASS P0=0`).
- **Round 3 (`batch_003_phase0_32block_empirical_results`) — DONE**: 32-block (`0–31`, 128 shards, 143 cells, 4,576 rows) Phase-0 run + `6.3 Astra Pro` ruling (`REPAIR -> Phase 0.5`). `blocks 0–31` permanently frozen as development data.
- **Round 4 (`batch_004_phase05_repair_and_build`) — DONE**: All `P0-01..P0-09` repairs implemented (`0665d06e`, `184/184` tests PASS, independent `Codex read-only` `PASS P0=0`, 32-block historical solver reconciliation `0/3,072` changed VaR decisions).
- **Round 5 (`batch_005_phase05_confirmation_results`) — DONE (`PIVOT_TO_DESIGN_STRATEGIC_FORK`)**:
  - 32 fresh confirmation blocks (`32–63`, 128 cluster shards, 3,392 rows) run cleanly (`4/4` tasks done in 50s).
  - `P0-09` FAIL reproduced independently by `6.3 Astra Pro`; lattices retired; `GlobalWarmCold_Skew` frozen; direct target-only baseline (`0.1017` vs `0.8321`) discovered and independently reproduced (`0.1034`); all 4 new mathematical derivations independently verified.

### Active Gate: Strategic Fork (Awaiting PI Selection)
- **Option 1 (Recommended — Dual-Track: Complete Two-Regime Proofs + `MMLIB100` Dev-Only Direct-Race Gate)**:
  - Complete rigorous proofs of Theorems 1/1B/1C, Proposition 1 + kurtosis theorem, and moment-score bridge.
  - Build `MMLIB100` **development classes ONLY** (`24` dev classes = `120` templates: `{1,2,23,24,26,29,33,37,46,47,49,50,52,54,65,75,77,81,86,88,89,98,102,105}`; **`84` confirmation classes strictly untouched!**) with pinned official release hashes, `2,048`-feasible-assignment MILP/MCKP builder, `64`-action nominal menu, Helmert/whitened categorical screen, nonpreemptive event-driven stochastic simulator, and the **decisive equal-cost & time-matched direct CVaR race** + reuse-horizon ($H$) & delayed-menu evaluation.
  - Exit rule: unlock 84 confirmation classes (17-condition IUT gate, $\delta_{\mathrm{CVaR}}=0.010$ of $D_i$) ONLY if dev gate + dispersion-based power pass; otherwise close paid-archive operational superiority and publish the Two-Regime Information-Design & Archive-Economics paper.
- **Option 2 (Pure OR Theory & Simulation-Design Paper — Skip `MMLIB100`)**:
  - Skip MMLIB100 engineering; focus 100% on rigorous proofs of the Two-Regime Allocation Theory + Non-Gaussian Extensions + exact economic phase diagram (reuse horizon $H$, delayed/unseen menu access, archive depth $r_s$, signal strength $b$, kurtosis $\kappa$, regime shift $\rho$) of when acquiring a simulation archive is worth its cost.
