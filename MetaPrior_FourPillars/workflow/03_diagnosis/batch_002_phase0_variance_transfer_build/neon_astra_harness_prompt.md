# Neon Surgical Harness Contract — Paper 4 Phase-0 Implementation (`MetaPrior_FourPillars`)

You are executing a strictly scoped `workspace-write` implementation task inside:
- Worktree root: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors` (branch `paper4/four-meta-priors`)
- Project root: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars`

Read these 3 files FIRST before writing any code so every equation matches our approved specification:
1. `MetaPrior_FourPillars/workflow/ROADMAP.md`
2. `MetaPrior_FourPillars/workflow/03_diagnosis/batch_001_idea_seed_four_metapriors_stress_test/attachments/Paper4_Ruling.md`
3. `MetaPrior_FourPillars/workflow/03_diagnosis/batch_001_idea_seed_four_metapriors_stress_test/04_triage_decision.md`

---

## HARD CONSTRAINTS & ANTI-DRIFT GUARDRAILS
1. **Allowed File Scope (STRICT WHITELIST)**: Create/edit ONLY inside `MetaPrior_FourPillars/` (`src/`, `scripts/`, `tests/`, `README.md`). NEVER edit `workflow/ROADMAP.md`, `workflow/loop_state_code.json`, or any directory outside `MetaPrior_FourPillars/`.
2. **ZERO Paper 1/2/3 Overlap**: NEVER import from or reference `SC-OLH-KG`, `Bidirectional_Meta_Pruner`, `Paper3_Research_Program`, or any 12D $\psi(x)$ / 3-slot cascade code.
3. **Pure NumPy + SciPy (`Python 3.10`)**: Keep dependencies strictly to Python stdlib + `numpy` + `scipy` (and `pytest` for tests) so the exact code runs unmodified on both local `/usr/bin/python3.10` and remote cluster `/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017/bin/python` with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.
4. **No Local Multi-Process Sweeps (`AGENTS.md`)**: Run ONLY deterministic unit tests, quadrature verification tests, and a tiny 1-block end-to-end smoke test (`< 15s` local wall-clock) locally. Multi-block Phase-0 sweeps will be dispatched later via `scheduleurm` on `node001–node006`.
5. **Mathematical Exactness (Close ALL 9 P0s `P0-01`..`P0-09`)**: Every equation below MUST match `Paper4_Ruling.md` to machine precision (verified by explicit unit tests!).

---

## ARCHITECTURAL & MATHEMATICAL SPECIFICATION

Build package `MetaPrior_FourPillars/src/metaprior_var/` with clean, modular, well-typed code:

### Module 1: `likelihood.py` — Exact Gamma Contrast Likelihood, Laplace & Log-Variance Controls (`P0-02`)
- Given replications $Y_{ij}$ at site $x_i$ ($j=1,\dots,r_i$, $r_i \ge 2$):
  - $\nu_i = r_i - 1$, $a_i = \nu_i / 2$, $Q_i = \sum_{j=1}^{r_i} (Y_{ij} - \bar Y_i)^2$, unbiased sample variance $S_i^2 = Q_i / \nu_i$.
  - **Guard against exact zero $S_i^2$**: clamp only at tiny numerical floor `1e-12` when computing $\log S_i^2$, and log any clamp event; never double-divide $S_i^2$ by $\nu_i$!
- **Exact Gamma negative log-likelihood** (up to data constants):
  $$\ell_i(h_i) = a_i(h_i + S_i^2 e^{-h_i}), \qquad \ell_i'(h_i) = a_i(1 - S_i^2 e^{-h_i}), \qquad \ell_i''(h_i) = a_i S_i^2 e^{-h_i} > 0.$$
  Also expose exact conditional Gamma KL divergence $D_i(h_i; g_i) = a_i [e^{g_i - h_i} - 1 - (g_i - h_i)]$ and exact Gamma log-likelihood including normalizing constants if needed.
- **Exact Laplace GP solver** `fit_gamma_laplace(S2, r, m_prior, K_prior, jitter=1e-6)`:
  - Strictly positive-definite `K_prior` (NO extra observation nugget for observation noise — Gamma likelihood already models observation noise!).
  - Damped Newton–Raphson with backtracking line search minimizing exact negative log-posterior $\Phi(g) = \sum_i \ell_i(g_i) + \frac{1}{2}(g - m_b)^\top K_b^{-1}(g - m_b)$ to gradient norm $< 10^{-10}$, using Rasmussen & Williams Cholesky-stabilized form $B = I + W^{1/2} K_b W^{1/2}$ (`W = diag(a_i S_i^2 e^{-g_i})`)!
  - Returns: mode $\tilde g$, posterior covariance $\Sigma_{\mathrm{post}} = (K_b^{-1} + W)^{-1}$, Laplace log marginal likelihood
    $$\log Z_b = -\sum_i \ell_i(\tilde g_i) - \tfrac{1}{2}(\tilde g - m_b)^\top K_b^{-1}(\tilde g - m_b) - \tfrac{1}{2}\log\det(I + W^{1/2} K_b W^{1/2}),$$
    plus clean predictive mean & variance at test points $X_*$:
    $$\mu_*(x_*) = m_b(x_*) + k_*(x_*)^\top K_b^{-1}(\tilde g - m_b), \qquad v_*(x_*) = k_{**}(x_*) - k_*(x_*)^\top (K_b + W^{-1})^{-1} k_*(x_*)$$
    (implemented via stable Cholesky solve on $B$, NEVER forming $K_b^{-1}$ explicitly!).
  - **Empty-data edge case ($N = 0$)**: MUST return `log_Z = 0.0` ($Z_b = 1$), `mu_* = m_b(x_*)`, `v_* = k_{**}(x_*)` cleanly!
- **Exact 1D/2D Gauss–Hermite Quadrature Reference** `quadrature_gamma_evidence_1d(...)`:
  - Computes exact numerical integral $Z_b$ and posterior mean $\bar g_b$ for scalar/1D-factor models ($g_i = c + \beta \phi_i$) to validate Laplace accuracy at $r=2$ and $r=4$ in tests!
- **Corrected Log-Variance Control (Wang & Chen WSC 2016)** `corrected_log_variance(S2, r)`:
  - $Z_i = \log S_i^2 - \psi(a_i) + \log a_i$, with exact observation variance $\psi_1(a_i)$ (`scipy.special.digamma`, `scipy.special.polygamma(1, a)` -> `4.934802` at $r=2$, `0.934802` at $r=4$).
- **Full-Data Joint Normal+Gamma Challenger** (`fit_joint_normal_gamma_1d` / `fit_joint_normal_gamma_laplace`):
  - Uses raw $Y_{ij}$ when mean is known ($f=0$) or jointly estimated, counting raw observations once!

### Module 2: `kernels.py` — Final-Coordinate OAK Projection, $O(Rd)$ Pairwise Kernel & Identifiable Pillar-4 Controls (`P0-04`)
- **Final-coordinate product reference measure $\nu = \bigotimes_{j=1}^d \nu_j$**:
  - Support two explicit exact product measures (declared on the **final** coordinates, never assuming DCT preserves independence on uniform cubes!):
    1. `sign_cube`: $z_j \sim \mathrm{Unif}(\{-1, +1\})$ independently — exact analytic OAK projected kernel on $\{-1, +1\}$ is simply $q_j(s, t) = s \cdot t$ (already $\mathbb{E}[q_j(s, Z_j)] = 0$, $\mathbb{E}[q_j(Z_j, Z_j)] = 1$!).
    2. `uniform_cube`: $z_j \sim \mathrm{Unif}([-1, +1])$ independently — exact OAK projection of scalar Matérn-5/2 (or RBF) kernel $k_j(s, t)$ via high-order Gauss–Legendre quadrature (e.g. 32 nodes, accurate to $< 10^{-14}$!):
       $$q_j(s, t) = \frac{k_j(s, t) - m_j(s) m_j(t) / c_j}{\tau_j},$$
       where $m_j(s) = \int k_j(s, z)\,d\nu_j(z)$, $c_j = \int m_j(s)\,d\nu_j(s)$, and $\tau_j = \int (k_j(s,s) - m_j(s)^2/c_j)\,d\nu_j(s)$ normalizes each nondegenerate $q_j$ to exact unit integrated diagonal!
- **Exact $O(Rd)$ Factorized Pairwise Interaction Kernel (`SKIM-FA` / Newton–Girard)**:
  - Main-effect kernel: $K_M(X, X') = \sum_{j=1}^d p_j\, q_j(X_j, X'_j)$ with $p_j \ge 0$, normalized integrated diagonal $\sum_j p_j = \sigma_M^2$.
  - Pairwise interaction kernel (rank $R \ge 1$, default $R=1$, separate interaction loadings $b_{\ell j} \ge 0$, NO forced strong heredity!):
    $$K_I(X, X') = \frac{1}{2} \sum_{\ell=1}^R \gamma_\ell \left[ \left(\sum_{j=1}^d t_{\ell j}\right)^2 - \sum_{j=1}^d t_{\ell j}^2 \right], \qquad t_{\ell j} = b_{\ell j}\, q_j(X_j, X'_j),$$
    with cancellation-safe running $e_2$ update (`e2 += e1 * t; e1 += t`)!
  - Explicitly expose exact integrated diagonal normalization for $K_I$: $\mathbb{E}_{Z \sim \nu}[K_I(Z, Z)] = \frac{1}{2}\sum_\ell \gamma_\ell [(\sum_j b_{\ell j})^2 - \sum_j b_{\ell j}^2]$ (when each $q_j$ has unit integrated diagonal!).
- **Identifiable Pillar-4 4-Way Spectral Controls (Equal Total Integrated Prior Variance!)**:
  - `raw_oak`: OAK directly on raw coordinates $x$
  - `dct_flat`: orthonormal DCT-II coordinates $z = \mathrm{DCT}(x)$ with flat weights $\lambda_j = 1/d$
  - `dct_decay`: DCT-II coordinates with **fixed** spectral ratios $\lambda_j \propto (1 + \omega_j^2)^{-s}$ (normalized $\sum_j \lambda_j = 1$, NOT absorbed by free unconstrained $a_j$!)
  - `dct_permuted`: DCT-II coordinates with deterministic random permutation of the exact same $\lambda_j$ weights!

### Module 3: `transfer.py` — Source Archive Random-Effects Fitter, 3×3 Blockwise Borrowing Lattice & Theorem 3 Protected Aggregation (`P0-05`, `P0-07`)
- **Frozen Source-Archive Fitting (`fit_source_archive`)** — ZERO target data ever touches this function!
  - Input: archive list of $M$ source tasks `[(X_s, S2_s, r_s), ...]` (all independent of target!).
  - Fits an additive random-effects model for Mains ($M$) and Pairs ($I$) on sources alone using the exact Gamma contrast likelihood:
    - Per-task intercepts $\alpha_s$ (absorbing per-task scale shifts).
    - Estimate component/coordinate structural activity weights $(p_j^{\mathrm{src}}, b_{1j}^{\mathrm{src}})$ AND regularized source mean functions $m_M(\cdot), m_I(\cdot)$ PLUS cross-task variance + estimation-uncertainty kernels $V_M(\cdot,\cdot) = C_M + U_M$, $V_I(\cdot,\cdot) = C_I + U_I$!
    - **CRITICAL STATISTICAL DESIGN FOR SUPPORT-ONLY TRANSFER (Theorem 1!)**:
      Make sure `fit_source_archive` extracts BOTH:
      1. **Signed mean signal** $m_j(\cdot)$ (from pooled cross-task signed effects), AND
      2. **Sign-invariant structural support activity** (from within-task pairwise contrast / per-task quadratic energy $\frac{1}{M}\sum_{s=1}^M \hat\theta_{s,u}^2$ minus unbiased within-task noise variance, or per-task Gamma log-evidence / score-test $U$-statistic $\sum_{i < i'} W_{si} W_{si'}$!) — so even when source tasks share support with **random signs** ($\tau_s = 0$, $m_j \approx 0$!), the `Structure-Only` kernel $\mathcal{N}[V_j + m_j m_j^\top]$ **actually discovers and concentrates mass on the shared active components**!
      - Let's think carefully: for Mains ($d \le 200$), per-coordinate score/U-statistic costs $O(M n^2 d)$ (tiny!). For Interactions, **how do we discover active pair support in $O(d)$ / fast compute when signs are random without hard-scanning $P = 11,175$ pairs on every target step?**
        - During **OFFLINE source archive fitting** (`fit_source_archive`, run ONCE per archive!), $n_s \le 32, d \le 150$:
          - Computing the per-task main effects & top-K / rank-$R$ interaction loadings via:
            - **Option 1 (Fast Exact Pairwise U-Statistic Screening / Low-Rank SVD on Source Residual Gram)**: On each source task $s$, let $w_{si} = \ell_{si}'(\hat\alpha_s) = a_{si}(1 - S_{si}^2 e^{-\hat\alpha_s})$ (exact Gamma score at null intercept!) or centered corrected log-var $\tilde z_{si}$. Notice for pairs $j < k$, the sign-invariant within-task U-statistic $T_s(j,k) = \frac{1}{n_s(n_s-1)} [(\sum_i w_{si} q_{si,j} q_{si,k})^2 - \sum_i w_{si}^2 q_{si,j}^2 q_{si,k}^2]$ can be computed cleanly in **~5 milliseconds** in vectorized NumPy for $d=150, n_s=16$ (`n_s x P` only has `16 x 11,175 = 178k` floats = 1.4 MB!), OR via rank-$R$ factorized coordinate loadings $b_{\ell j}$ fitted by regularized source Gamma marginal likelihood / non-negative factorization of the positive part of $\bar T(j, k) = \frac{1}{M}\sum_s T_s(j, k)$!
            - **AND** once `fit_source_archive` finishes, we freeze a **compact positive-definite rank-$R$ (or top-$K_{\mathrm{src}}$ active basis) interaction kernel** $V_I(x, x')$ + signed mean $m_I(x)$ (strictly evaluated on source data ONLY, ZERO target leakage!), so target-time Laplace fitting costs ONLY **$O(R d N^2 + N^3)$**!!
            - Verify this preserves BOTH: (a) fast target-time scaling, (b) exact detection of pure interactions with **zero marginal main effects** (like $\phi = z_1 z_2$ in Exp 0.1 and multi-pair random-sign support in Exp 0.2!), AND (c) exact alignment with Theorem 1's U-statistic $T = \binom{n}{2}^{-1}\sum_{i<j} W_i W_j$!!
- **3×3 Blockwise Borrowing Lattice (`BlockwiseGammaTransfer`)**:
  - Two blocks $j \in \{M, I\}$, 3 states each (`cold`, `structure`, `signed`) $\implies$ 9 joint masks $b \in \{0,1,2\}^2$:
    - `cold`: $(0, K_j^0)$
    - `structure`: $(0, \mathcal{N}[V_j + m_j m_j^\top])$ (normalized to match cold integrated diagonal, mixed with small fixed cold fraction `eps_cold=0.05` for strict PD & full-space coverage!)
    - `signed`: $(m_j, V_j)$ (with small fixed cold discrepancy floor `eps_cold=0.05 * K_j^0` so target discrepancy can still be learned!)
  - Common target intercept $\alpha \sim \mathcal{N}(0, \sigma_\alpha^2)$ ($\sigma_\alpha = 2.0$, identical across all 9 masks!).
  - Predeclared prior $\pi_b$: `1/2` on `('cold', 'cold')`, `1/16` on each of the 8 remaining masks.
  - **Two Separate Outer Rules (NEVER multiply!)**:
    1. `predict_eb(...)`: Exact Laplace marginal-likelihood evidence weights $w_b \propto \pi_b Z_b$, computing the exact conditional posterior mean $\widehat g(x) = \sum_b w_b [m_b(x) + K_b(x, X) K_b^{-1}(\tilde g_b - m_b)]$ (using stable Cholesky solves) AND marginal block probabilities $q_{js} = \sum_{b: b_j=s} w_b$. At $N=0$: $Z_b = 1 \implies w_b = \pi_b$ exact!
    2. `predict_protected_sequential(...)`: **Theorem 3 Protected Gamma-Risk Exponential Aggregation** over sequential target observations $i = 1, \dots, N$:
       - At step $i$, each of the 9 experts produces a strictly predictable forecast $h_{bi}$ using ONLY observations $1,\dots,i-1$ (clipped to declared known range $[-L/2, L/2]$ of width $L$).
       - Learning rate $\eta = [2 e^L \max(1, a_{\max})]^{-1}$ (exact Theorem 3 ceiling!).
       - $w_{bi} \propto \pi_b \exp(-\eta \sum_{j < i} \ell_j(h_{bj}))$, $m_i = \sum_b w_{bi} h_{bi}$.
       - Also returns the exact prefix-averaged prediction and verifies empirical cumulative Gamma KL vs $\min_b \{\sum_i D_i(h_{bi}) + \log(1/\pi_b)/\eta\}$!

### Module 4: `baselines.py` — Lethal Cheap Controls & Modern Comparators (`P0-03`)
Implement EVERY required control cleanly under the exact same observation contract:
1. `PooledConstBaseline`: $\hat g = \log(\sum a_i S_i^2 / \sum a_i)$
2. `ArchiveOnlyBaseline`: frozen archive mean $m_M + m_I$ + target-fitted scalar intercept $\hat\alpha$
3. `TargetOnlyOAK`: `('cold', 'cold')` mask alone
4. `UnconditionalPool`: `('signed', 'signed')` mask alone
5. `GlobalWarmCold`: 2-expert mixture over `('cold','cold')` and `('signed','signed')` (both EB and Theorem-3 aggregated)
6. `Signed1SlopeGamma`: **KILLER CHEAP BASELINE #1** — takes frozen archive score $u(x) = m_M(x) + m_I(x)$, fits $g(x) = \alpha + \beta u(x)$ allowing **negative** $\beta \in \mathbb{R}$ with small L2 ridge penalty $\lambda_\beta \beta^2$ via 1D convex optimization over $\beta$ with exact inner closed-form $\hat\alpha(\beta) = \log[\sum a_i S_i^2 e^{-\beta u_i} / \sum a_i]$!
7. `Signed2SlopeGamma`: **KILLER CHEAP BASELINE #2** — fits $g(x) = \alpha + \beta_M u_M(x) + \beta_I u_I(x)$ with signed $(\beta_M, \beta_I) \in \mathbb{R}^2$ + ridge penalty via 2D convex L-BFGS-B with exact closed-form $\hat\alpha(\beta_M, \beta_I)$!
8. `SKIMFA_Gamma`: Likelihood-matched Agrawal & Broderick (JMLR 2023) sparse orthogonal functional ANOVA (target-only MAP/Laplace with Gamma likelihood & regularized Horseshoe/ARD coordinate weights + rank-1 pairwise kernel).
9. `LogVarGaussian_OAK`: Exact 9-mask EB transfer using the bias-corrected Gaussian log-variance likelihood $Z_i \sim \mathcal{N}(g_i, \psi_1(a_i))$ (Wang & Chen WSC 2016) to cleanly isolate Gamma-Laplace vs log-Gaussian at $r=2, 4$!
10. `DSP_Het_Gamma` & `Isotropic_Gamma`: Hvarfner (ICML 2024) $\sqrt{d}$-scaled lengthscale prior GP with Gamma-Laplace likelihood + isotropic radial Gamma-Laplace baseline!
11. `BlockOracle`: Oracle knowing the true mask $b^\star \in \{0,1,2\}^2$ (for clean upper-bound calibration).

### Module 5: `benchmarks.py` & `scripts/run_phase0_pilot.py` — Complete Sharded Phase-0 Suite (`P0-06`, `P0-09`)
Implement all 4 Phase-0 experiments with **strict independence between archive–target blocks**, **strict zero metadata/seed/filename leakage of target sign**, and **independent high-precision evaluation panels** ($N_{\mathrm{eval}} = 256$ fresh sites with analytic true $g(x)$!):
- **Exp 0.1 (`sign_reversal`)**: $d=150$, $\phi = z_1 z_2$, $f=0$, $M=24$ positive source tasks ($n_s=16, r_s=4$, $g_s = b\phi$), balanced target designs over $\phi=\pm 1$, $b \in \{0.05, 0.40\}$, $(N,r) \in \{(16,2),(8,4),(28,2),(14,4),(16,4),(28,4)\}$, both Target A ($+b\phi$) and Target B ($-b\phi$) receiving the **byte-identical archive** with hidden target sign! Also logs exact analytic Theorem 2 lower bound, exact $F_{k,k}(e^{-2b})$ oracle error, Laplace-vs-quadrature max discrepancy, AND full-data raw-$Y$ joint challenger!
- **Exp 0.2 (`partial_transfer`)**: $d=100$ (or $150$), $M=24$ source tasks ($n_s=16, r_s=4$), target $(N, r) \in \{(16, 2), (8, 4), (28, 2), (14, 4)\}$ across 4 decisive regimes:
  1. `main_signed_pair_flipped`: 3 active mains (consistent sign), 2 active pairs (target signs flipped!)
  2. `main_flipped_pair_signed`: reverse!
  3. `main_signed_pair_support_random_sign`: 3 active mains (consistent sign) + 3 active pairs whose signs are **independent Rademacher $\pm 1$ across source tasks AND target** (so frozen archive mean $u_I(x) \approx 0$, testing whether `Structure-Only` covariance beats `Signed2SlopeGamma` and `GlobalWarmCold`!)
  4. `support_shift_matched_var`: target replaces half of active support with new coordinates at matched marginal variance!
- **Exp 0.3 (`allocation_sqrt2b`)**: Empirical verification of Theorem 1 & Neon's $\sqrt{2B}$ replication-allocation law!
  - $d=60$, $P=\binom{60}{2}=1770$, $M=24$ source tasks, per-task budget $B=32$ sweeping $(n_s, r_s) \in \{(16,2), (8,4), (4,8), (2,16), (1,32)\}$ and $B=64$ sweeping $\{(32,2),(16,4),(8,8),(4,16),(2,32)\}$ under BOTH `signed` ($\tau=1$) and `random_sign` ($\tau=0$) archives at $b \in \{0.25, 0.45\}$! Measures exact archive support-recovery accuracy & downstream target log-var RMSE against Theorem 1's $J$ curve!
- **Exp 0.4 (`spectral_and_contamination`)**:
  - Part A (Pillar 4 identifiability): Ordered $d=64$ schedules generated from independent bounded spectral scores (`z_j ~ Unif[-1,1]`, avoiding DCT dependence!) comparing equal-trace `Raw OAK`, `DCT-flat`, `DCT-decay`, `DCT-permuted` on low-frequency vs high-frequency truth!
  - Part B (Contamination + Fixed-Candidate 95%-VaR Decision): Contamination levels $\rho_{\mathrm{adv}} \in \{0.0, 0.25, 0.50, 1.0\}$ separated by contamination type (`indep_sign_flip`, `coherent_adversarial`, `wrong_support`), plus fixed-candidate 95% VaR decision regret (`f(x) + 1.64485 * exp(g(x)/2)` on a 200-candidate fixed menu under identical mean model + oracle-mean diagnostic)!

### CLI & Sharding Design (`scripts/run_phase0_pilot.py` + `scripts/summarize_phase0.py`)
- `run_phase0_pilot.py` supports:
  - `--experiment {sign_reversal,partial_transfer,allocation_sqrt2b,spectral_and_contamination,all}`
  - `--block-start <int> --block-count <int>` (each independent archive-target block is an independent unit!)
  - `--out-dir <path>` (writes compact JSON per block/shard; skips already-completed valid shards for idempotent resume!)
  - `--smoke` (tiny 1-block fast local check `< 15s`!)
  - Enforces `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
- `summarize_phase0.py` aggregates all block JSONs, computes paired block-level mean diffs, 95% t-intervals, one-sided noninferiority UCBs, Theorem 1/2/3 compliance checks, and writes a compact `phase0_summary.json` + `phase0_report.md`.

---

## REQUIRED TESTS & VERIFICATION (MUST PASS 100% BEFORE RETURNING)
Write comprehensive deterministic tests in `MetaPrior_FourPillars/tests/`:
1. `test_likelihood_and_laplace.py`:
   - Finite-difference check on $\ell_i', \ell_i''$ ($< 10^{-7}$)
   - Exact trigamma check: `psi1(0.5) == pi^2/2` and `psi1(1.5) == pi^2/2 - 4` (within $10^{-12}$), NO double-division bug!
   - Laplace vs exact 1D Gauss-Hermite quadrature on scalar Gamma model at $r=2$ and $r=4$ (report exact discrepancy!)
   - Exact empty-data check: $N=0 \implies Z_b = 1, w_b = \pi_b$!
2. `test_oak_kernels_and_spectral.py`:
   - Exact $L^2(\nu)$ zero-mean ($\max |\int q_j(s,t) d\nu_j(t)| < 10^{-12}$) and unit integrated diagonal ($\int q_j(s,s) d\nu_j(s) = 1$ to $< 10^{-12}$) on both `sign_cube` and `uniform_cube`
   - Exact equality of $O(Rd)$ Newton-Girard pairwise kernel vs brute-force $O(d^2)$ sum to $< 10^{-12}$ (both $R=1$ and $R=3$)
   - PSD check on all kernels & equal total trace across `Raw`, `DCT-flat`, `DCT-decay`, `DCT-permuted`!
3. `test_transfer_and_theorem3.py`:
   - Zero target-sign / target-label leakage check on Exp 0.1 (identical archive bytes & archive hash fed to Target A and Target B!)
   - Exact Theorem 3 per-step Gamma MGF concavity check & empirical verification of the cumulative Gamma KL oracle inequality across 50 random adversarial sequences!
   - Exact check that `Signed1SlopeGamma` and `Signed2SlopeGamma` recover $\beta = -1$ cleanly when target flips sign!
   - Exact check that `Structure-Only` discovers active random-sign pair support in `fit_source_archive` even when source mean $m_I \approx 0$!
4. `test_phase0_smoke.py`:
   - Runs `run_phase0_pilot.py --smoke` end-to-end + `summarize_phase0.py`, verifies valid JSON output, zero NaNs/Infs, and wall-clock `< 15s`!

Run before returning:
```bash
cd /home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /usr/bin/python3.10 -m pytest -v tests/
```
Return a concise structured build receipt with: created files & line counts, exact `pytest` output + elapsed seconds, exact Laplace-vs-quadrature error at $r=2$ and $r=4$, and smoke-test summary.
