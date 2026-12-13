# Competing Candidate Routes & Minimal Falsification Pilot (`IDEA_SEED`)

## 0. First Strategic Decision: Clean-Slate Restart vs. Continuing on Nov 22 `v2_or`

| Criterion | Option 1: Continue on Nov 22 `v2_or` | Option 2: Clean-Slate Restart (`MetaPrior_FourPillars/`) |
|---|---|---|
| **Overlap Risk with Paper 1 (`SC-OLH-KG`)** | **HIGH.** Shares Paper 1's 12D $\psi(x)$, simulators, 3-slot verification cascade, and code lineage; OR referees will question split-publication / incremental delta. | **ZERO.** Brand-new standalone codebase, theorems, benchmarks, and problem regime (NO 12D $\psi(x)$, NO 3-slot certification cascade). |
| **Root-Cause Battlefield Fix** | **POOR.** On 12D $\psi(x)$ with $N=68$, cold 12D GP already works (`+0.012` SD); fixing 6 bugs on 12D still fights for tiny effect sizes. | **STRONG.** Moves directly to true high-D ($d \in [48, 256]$, $N \in [12, 32]$, $M_{\mathrm{src}} \ge 20$) where flat GPs & `hetGP` genuinely break down. |
| **Engineering Cleanliness** | Carries 100k+ lines of Paper 1 legacy scripts, rev1–rev13 patches, and frozen artifacts. | Pure, clean Python package (~1–2k lines for Phase-0) with crystal-clear mathematical equivalence between equations and code. |

**Preliminary Neon Recommendation**: **Clean-Slate Restart** (Option 2) for codebase & manuscript framing — while optionally using **uncompressed high-D multi-period operational control curves** (e.g., $H=48\text{–}192$ period schedules, WITHOUT any 12D $\psi$!) alongside standard external high-D stochastic benchmarks (MOPTA08-Stoch, Rover-Het, Multi-Echelon Network Sizing, Synthetic Functional-ANOVA-Het).

---

## 1. Three Competing Candidate Routes (Hostile Stress-Test Targets)

### Route A — Unified 4-Pillar **LF-OAK-HVD** (Full Reconstruction of the Four Meta-Priors)
- **Target Problem**: High-dimensional heteroscedastic stochastic simulation surrogate modeling & risk-aware optimization ($d \in [48, 256]$, $N_{\mathrm{target}} \in [12, 32]$, $r \in \{2, 4\}$ reps/point, $M_{\mathrm{src}} \in [20, 40]$ historical source tasks with 0%–50% shifted/adversarial sources).
- **Mathematical Unification (Single Coherent Model, ZERO 4-stage hack pipeline)**:
  1. **Low-Frequency Spectral Basis (Pillar 4)** + **Low-Order Functional ANOVA (Pillar 1)** + **$L^2(\nu)$ OAK Orthogonality (Pillar 2)**:
     - Represent functional/structured inputs $x \in \mathbb{R}^d$ via an explicit domain-aligned spectral/coordinate transform $z = \Phi_{\mathrm{spec}} x$ with Sobolev/DCT/graph-Laplacian decay weights $\lambda_m \propto m^{-2s}$ (or standard coordinate OAK when inputs are unordered tabular, letting the ablation test exactly when spectral decay helps vs. hurts!).
     - Define exact zero-mean $L^2(\nu)$-orthogonalized main-effect kernels $k_j^\perp$ and pairwise interaction kernels $k_{jl}^\perp = k_j^\perp \cdot k_l^\perp$ (Lu et al. ICML 2022), guaranteeing exact orthogonality $\langle f_u, f_v \rangle_{L^2(\nu)} = 0$ ($u \neq v$) WITHOUT ever inverting $10^{-5}$ Gram eigenvalues!
  2. **Cross-Task Hierarchical Horseshoe / Empirical-Bayes Sparsity (Pillar 3)** + **Calibrated Component-Wise Negative-Transfer Protection**:
     - Across $M_{\mathrm{src}} \ge 20$ source tasks, learn component-level active variance weights $w_u$ and cross-task mean/covariance $(\mu_{0,u}, \Sigma_{0,u})$ via hierarchical regularized Horseshoe / Marginal-Likelihood Empirical Bayes (continuous shrinkage, NO rank-deficient $M=6$ hard pruning!).
     - On a new target task, perform **component-wise Empirical-Bayes shrinkage** using the **FULL predictive covariance** $\Sigma_{\mathrm{pred}} = \Sigma_0 + K_{\mathrm{nl}} + \widehat{V}_{\mathrm{obs}}$ (plus classic James–Stein $(m-2)_+$ / exact log-marginal-likelihood posterior probability of transfer per component!), allowing **partial transfer** (e.g., main effects transfer while shifted interactions fall back smoothly to cold OAK — NEVER a binary $n=0$ suicide switch!).
  3. **Coupled Mean + Heteroscedastic Variance (HVD) Channel**:
     - Fit the **exact same LF-OAK + Hierarchical EB architecture** to BOTH the mean $f(x)$ AND the centered, mean-shift-invariant log-within-policy variance $z_i = \log(S_i^2 / (r_i - 1)) - \psi((r_i-1)/2) + \log((r_i-1)/2)$ (whose known observation noise variance is exact trigamma $\psi_1((r_i-1)/2)$!).
     - Propagate pruned/high-frequency residual energy $R_\perp(x)$ explicitly into a calibrated risk upper bound for chance-constrained / VaR / CVaR decision quality.
- **Proposed Theory Skeleton (Needs `6.3 Astra Pro` Hostile Attack!)**:
  - *Theorem 1 (Identifiability & Variance-Channel Sample Complexity)*: Under LF-OAK with active set size $s \ll d$ and Sobolev smoothness $s_{\mathrm{freq}}$, the minimax / posterior contraction rate for BOTH the mean AND the log-variance surface depends on effective active spectral dimension $s_{\mathrm{eff}}$ rather than raw $d$, whereas unstructured `hetGP` suffers $\Omega(d)$-dependent variance collapse at $N \ll d$.
  - *Theorem 2 (Component-Wise Negative-Transfer Minimax Safety)*: Under full-covariance Empirical-Bayes / $(m-2)_+$ James–Stein shrinkage across orthogonal components, target risk strictly dominates unshrunk transfer under component shift and degrades by at most $O(s_{\mathrm{eff}}/N)$ under 100% adversarial sources (strictly eliminating the Nov 22 $n=0$ bias-variance collapse).
  - *Theorem 3 (Risk-Certified Optimization / Safe Regret)*: Coupling pruned orthogonal residual energy $R_\perp(x)$ into chance-constraint / quantile acquisition preserves finite-sample calibration and yields simple regret governed by active functional information gain $\gamma_N(k_{\mathrm{LF\text{-}OAK}})$.

### Route B — Uncompressed Trajectory-Field LF-OAK (Physical Multi-Period Operations Focus)
- **Target Problem**: Same unified LF-OAK-HVD model, but **specifically applied to uncompressed high-dimensional nominal state-action trajectory fields** $\mathcal{T}_{\mathrm{nom}}(x) \in \mathbb{R}^{C \times H}$ ($H \in [48, 256]$, $d_{\mathrm{traj}} \in [96, 512]$) produced by deterministic nominal simulation rollouts — **ZERO hand-crafted 12D $\psi(x)$!**
- **Strength**: Directly fulfills `GPT_meta_assumption.md` ("learn in trajectory functional space $L^2(\nu)$"!) and gives **Pillar 4 (temporal/network low-frequency)** an undeniable physical home (multi-period queues, inventories, batteries, networks always have smooth temporal/spatial trajectories!).
- **Weakness / Question for `6.3 Astra Pro`**:
  - Does working on multi-period operations simulators look too close to Paper 1's domain family? (We can use **brand-new** multi-echelon / epidemic / microgrid / rover trajectory simulators disjoint from Paper 1!)
  - And if a deterministic nominal rollout already maps $x \mapsto \mathcal{T}_{\mathrm{nom}}(x)$, will a referee ask: *"Could a simple 10-dim PCA/FPCA of $\mathcal{T}_{\mathrm{nom}}(x)$ beat LF-OAK?"* (We MUST include **FPCA + Hvarfner VanillaBO** as a ruthless baseline if we take Route B!)

### Route C — Ablation-Minimalist Rival: **Variance-First Spectral-Orthogonal Transfer (`VO-EB`)**
- **Target Problem**: What if 4 simultaneous pillars is STILL over-parameterized or vulnerable to *"kitchen-sink"* referee attacks (especially after Hvarfner ICML 2024 showed VanillaBO is shockingly strong on the *mean* function)?
- **Core Thesis**: Focus laser-sharp on the **exact statistical regime where Hvarfner VanillaBO and `hetGP`/`bhetGP` demonstrably fail** — **high-dimensional heteroscedastic noise/risk estimation ($v(x)$) and risk-sensitive optimization (VaR / CVaR / chance constraints) under tiny replication budgets ($N \in [12, 32], r \in \{2, 4\}$)**!
  - Key statistical insight: With $r=2$ replications per policy, $\log S_i^2$ has **massive irreducible observation noise variance $\psi_1(1/2) = \pi^2/2 \approx 4.935$** (vs. mean noise variance $v(x)/2$!). Thus, while VanillaBO can survive on the *mean* channel, **the variance channel is signal-starved by an order of magnitude** — making low-frequency orthogonal ANOVA + multi-task EB transfer **mathematically indispensable** on the variance/risk channel!
- **Strength**: Unassailable OR / JMLR / Technometrics novelty; directly answers *"Why doesn't Hvarfner VanillaBO solve this?"*; minimal, clean theorem set with zero unnecessary components.
- **Weakness**: Gives up claiming a universal 4-pillar advantage on noiseless/mean-only BO (which may actually be a *virtue* — honesty over overclaiming!).

---

## 2. Proposed Minimal Falsification Pilot (Phase-0 Kill-Gate — Fast, Cheap, Decisive)

Before writing any full paper or heavy framework, run a clean, reproducible **Phase-0 Falsification Pilot** on remote CPU cluster (`node001–node006`, ~30–60 min wall-clock) comparing Routes A, B, and C head-to-head under identical seeds/budgets:

### Testbed (3 Disjoint High-D Heteroscedastic Families, NO Paper 1 12D $\psi$, NO Paper 1 3-slot cascade)
1. **Family 1 — Controlled Functional-ANOVA Heteroscedastic Curve Benchmark (`d ∈ {60, 150}`)**:
   - Known ground-truth sparse low-frequency main effects + pairwise interactions in BOTH mean $f(x)$ AND log-variance $\log v(x)$ + controlled high-frequency misspecification residual $\epsilon_{\mathrm{hf}}$; $M_{\mathrm{src}} = 24$ source tasks with controllable negative-transfer contamination $\rho_{\mathrm{adv}} \in \{0\%, 25\%, 50\%, 100\%\}$.
   - Tests exact identifiability, oracle recovery, single-factor ablations of ALL 4 pillars, and exact negative-transfer curves.
2. **Family 2 — High-D Multi-Period Stochastic Capacity / Supply-Curve Simulator (`d = 96` & `d = 192`, raw schedule $x \in [0,1]^d$ + optional uncompressed nominal trajectory field for Route B)**:
   - Genuine multi-period stochastic simulator with heavy-traffic nonlinear variance explosion (state-dependent heteroscedasticity!), NO 12D $\psi(x)$, $N_{\mathrm{target}} \in \{16, 28\}$, $r \in \{2, 4\}$, $M_{\mathrm{src}} = 24$ shifted operating seasons/regimes.
3. **Family 3 — High-D Unordered Tabular / Engineering Stress Test (`MOPTA08-Het`, `d = 124`, or `LassoBench/Rover-Het`, `d = 60–100`) with state-dependent heteroscedastic noise**:
   - Deliberately tests where **Pillar 4 (spectral low-frequency)** should turn OFF gracefully (unordered coordinates) vs. where **Pillars 1+2+3 (OAK + Horseshoe + EB)** still deliver gains!

### Same-Budget Baselines (Every Single One Mandatory)
1. `Hvarfner-VanillaBO` ($\sqrt{d}$-scaled Matérn-5/2 GP, homoscedastic + paired `hetGP`-style variance plug-in)
2. `hetGP` / `MAP-HetGP-DSP` (dimension-scaled heteroscedastic GP)
3. `SAASBO-Het` (Horseshoe ARD sparse GP)
4. `Cold-OAK-Het` (single-task Lu et al. ICML 2022 OAK on mean + variance)
5. `RGPE` & `SHGP-Resid` (multi-task transfer baselines on identical $M_{\mathrm{src}}=24$ archive)
6. `FPCA-DSP` (unsupervised PCA/FPCA reduction + Hvarfner DSP, specifically stress-testing Route B!)

### Single-Factor Ablation Matrix (For the Winning Route)
- Full `LF-OAK-HVD-EB`
- `-Pillar 1 (Main-only, drop 2nd-order interactions)`
- `-Pillar 2 (Unorthogonalized additive kernel, drop L2(nu) projection)`
- `-Pillar 3 (No cross-task Horseshoe / EB pooling -> Cold LF-OAK)`
- `-Pillar 4 (No spectral low-frequency weighting -> Raw coordinate OAK-EB)`
- `-HVD Coupling (Mean-only transfer, homoscedastic or cold variance)`
- `-Full-Cov EB (Replace with Nov 22 naive obs_var release switch -> directly verify we eliminated the 145/172 bug!)`

### Hard Go / No-Go Kill Criteria
- **Mean + Variance Surrogate Accuracy**: Beat ALL 6 baselines on **log-variance RMSE** by $\ge 25\%$ AND on **risk-adjusted quantile / VaR / chance-feasible decision regret** with paired $p < 0.01$ at $N_{\mathrm{target}} \in \{16, 28\}$.
- **Non-Redundancy of Pillars**: Every retained pillar must show a statistically significant positive contribution on its intended domain (any pillar with null effect across all 3 families gets **pruned** before Phase 1!).
- **Negative-Transfer Safety**: At $\rho_{\mathrm{adv}} = 0\%$, retain $>60\%$ effective prior weight (zero $n=0$ collapse); at $\rho_{\mathrm{adv}} = 100\%$, never underperform Cold `OAK` / `Hvarfner-DSP` by $> 0.05$ SD.

---

## 3. Specific Questions for ChatGPT Web `6.3 Astra Pro` (Hostile Pre-Coding Stress-Test)

Please act as a **hostile *Operations Research* / *JMLR* / *Technometrics* Senior Area Editor** and attack this proposal mercilessly BEFORE we write a single line of production code:
1. **Route Selection & Venue Positioning**: Between **Route A** (Full 4-pillar LF-OAK-HVD in high-D functional/raw space), **Route B** (Uncompressed trajectory-field LF-OAK on multi-period OR systems), and **Route C** (Variance-First Spectral-Orthogonal EB focusing sharply on the $\psi_1((r-1)/2)$ variance-starvation bottleneck where Hvarfner VanillaBO & `hetGP` provably fail) — which route has the **highest probability of Tier-S publication** with **zero "kitchen-sink" vulnerability** and **zero overlap with Paper 1**? Or should Route A + Route C be fused cleanly?
2. **Killer Flaw Hunt on the 4 Pillars**:
   - Is **Pillar 4 (Low-Frequency Spectral Smoothness)** mathematically non-redundant with Matérn/RBF smoothness inside OAK, or is it secretly redundant unless defined on an explicit ordered curve/graph domain $x \in L^2([0,T])$?
   - For **Pillar 2 (OAK Orthogonality)** + **Pillar 3 (Hierarchical Horseshoe / EB Transfer)** in high $d \in [60, 200]$: how should we handle the $O(d^2)$ pairwise interactions ($d=150 \implies 11{,}175$ pairs!) cleanly without either exploding compute or reverting to noisy hard pruning? (e.g., **exact OAK Newton–Girard trick** $O(d)$ kernel evaluation for all pairs + **strong effect heredity / source-pooled group Horseshoe** for component-wise transfer?)
   - On the **Variance Channel**: is modeling $\log S_i^2$ with known bias $\psi((r-1)/2) - \log((r-1)/2)$ and exact noise variance $\psi_1((r-1)/2)$ mathematically sound when $r=2$ (highly skewed $\log \chi_1^2$ distribution!)? Or should we use **Gamma / Wishart GLM / Laplace-approximated log-variance GP likelihood** directly on $S_i^2 \sim \frac{v(x_i)}{r_i-1}\chi^2_{r_i-1}$ instead of a Gaussian approximation on $\log S_i^2$?!
3. **Theory Provability Check**: Which 2–3 theorems are **genuinely deep, non-trivial, and provable without circular assumptions** (avoiding Claude R14's critique of Paper 1's earlier theorems as "textbook corollaries")? Specifically, can we prove a clean **minimax/contraction separation** between structured heteroscedastic variance estimation and unstructured `hetGP` at small $r, N$, PLUS a **strict component-wise Empirical-Bayes dominance / negative-transfer oracle inequality**?
4. **Falsification Pilot Audit**: Are there ANY hidden loopholes, easy baselines, or cheating risks in our Phase-0 Kill-Gate? What single sharpest synthetic or real counterexample could kill this whole direction on Day 1 so we test it FIRST?
