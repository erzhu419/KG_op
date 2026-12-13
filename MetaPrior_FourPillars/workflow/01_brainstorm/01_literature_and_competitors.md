# 2024–2026 Literature & Closest Competitors Scan

Fresh literature sweep across four sub-categories conducted 2026-12-13.

## 1. High-Dimensional BO Shockwave: Hvarfner's VanillaBO (2024–2026)
- **Hvarfner, Hellsten, Nardi (ICML 2024)**: *"Vanilla Bayesian Optimization Performs Great in High Dimensions"* (DSP: scaling GP log-normal lengthscale prior median by $\sqrt{d}$, now BoTorch default).
- **Papenmeier et al. (ICML 2025)**: *"Understanding High-Dimensional Bayesian Optimization"* — confirms dimension-scaled GP priors rival or beat `SAASBO` (Eriksson & Jankowiak 2021), `TuRBO` (Eriksson et al. 2019), and `BAxUS` (Papenmeier et al. 2022) on standard homoscedastic/noiseless benchmarks (`lasso_dna`, `svm`, `mopta08`, `rover`).
- **Implication for Paper 4 (CRITICAL)**:
  - Any 2026 high-D BO paper that ONLY tests noiseless or homoscedastic functions WITHOUT beating **Hvarfner VanillaBO ($\sqrt{d}$-scaled prior)** and **SAASBO** will be desk-rejected or killed in R1!
  - **Where Hvarfner VanillaBO genuinely fails**:
    1. **Severe heteroscedastic simulation noise + tail/chance-constraint risk** at $N \in [12, 32]$ noisy evaluations ($r=2\text{–}4$ reps/point): scaling a single GP lengthscale prior does NOT estimate a high-dimensional heteroscedastic variance field $v(x) \in \mathbb{R}_+$ from 15 noisy 2-rep points!
    2. **Multi-task operational transfer** ($M_{\mathrm{src}} \ge 20$): VanillaBO starts from scratch on every target task.
    3. **Functional / ordered spatio-temporal policy curves** ($x \in \mathbb{R}^d$ indexed over time or network nodes): VanillaBO treats coordinates as unordered exchangeable scalars, ignoring spectral/Sobolev smoothness along the horizon/graph.

## 2. Orthogonal Additive Gaussian Processes (OAK) & Functional ANOVA (2022–2026)
- **Lu, Boukouvalas, Hensman (ICML 2022)**: *"Additive Gaussian Processes Revisited"* (OAK) + 2024 attribution follow-ups — enforces $L^2(\nu)$ orthogonality ($\int k_j^\perp(x_j, x_j')\,d\nu_j(x_j)=0$) to identify main effects & low-order interactions and enable closed-form Sobol indices.
- **2024–2025 Additive/fANOVA GP Extensions**: Linear-in-$D$ regret bounds for additive GP bandits; Deterministic Fourier Features for additive GP acceleration; effect-heredity & Fedorov-Wynn optimal kernel selection for active variables.
- **Exact Gap vs. Paper 4**: OAK is **single-task, homoscedastic, operates on raw unordered coordinates (no spectral/functional low-frequency basis), and has neither cross-task hierarchical Horseshoe/EB transfer nor coupled heteroscedastic variance modeling**.

## 3. Heteroscedastic GP & Stochastic Kriging in Simulation Optimization (2024–2026)
- **Binois, Gramacy, Ludkovski (2018)** `hetGP` + Python **`hetGPy`**; **Patil, Gramacy et al. (2024–2025, *Statistical Science*)** **`bhetGP`** (fully Bayesian Vecchia-approximated heteroscedastic GP via Elliptical Slice Sampling); **Ankenman–Nelson–Staum (2010)** Stochastic Kriging & adaptive replication BO (2024–2025).
- **Exact Gap vs. Paper 4**: Both `hetGP` and `bhetGP` fit an unstructured full-dimensional latent log-variance GP. For $d \in [48, 256]$ and tiny target budgets $N \in [12, 32]$ with $r \in [2, 4]$ replications (chi-square log-variance noise variance $\approx \psi_1((r-1)/2) \in [1.64, 4.93]$!), an unstructured high-D variance GP either collapses to a flat homoscedastic constant or overfits catastrophically.

## 4. Meta-BO, Hierarchical / Empirical Bayes, Horseshoe & Negative-Transfer Protection (2024–2026)
- **Feurer et al. (2018)** `RGPE`; **Tighineanu et al. (2022)** `SHGP`; **2024–2026 Robust Meta-BO** (CVaR/game-theoretic source filtering, PAC-Bayes meta-BO, hierarchical GPs for heterogeneous spaces, regularized Horseshoe shrinkage).
- **Exact Gap vs. Paper 4**: Existing meta-BO transfers **whole-function black-box GPs or rank ensembles** (no component-wise orthogonal ANOVA sharing, no separate transfer of variance structure vs. mean structure, and brittle when only a subset of orthogonal functional components transfer while others shift!).

## 5. Closest 5 Runnable Baselines Required in Phase-0 Falsification Pilot
1. **Hvarfner VanillaBO (DSP)** ($\sqrt{d}$-scaled Matérn-5/2 GP, plus heteroscedastic paired-variance plug-in `DSP-Het`).
2. **Cold `OAK-GP`** (single-task orthogonal additive GP, main + 2nd-order).
3. **`hetGP` / `hetGPy` (or Laplace/MAP Heteroscedastic GP with $\sqrt{d}$ prior)** — standard heteroscedastic surrogate baseline.
4. **`SAASBO`-style Sparse ARD GP** (Horseshoe / Half-Cauchy lengthscale shrinkage, single-task).
5. **Multi-Task Transfer Controls**: **`RGPE`** (rank-weighted GP ensemble) and **`SHGP` / Pooled Residual GP** (non-orthogonal multi-task transfer using identical $M_{\mathrm{src}}$ source data!).
