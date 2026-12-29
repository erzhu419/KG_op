# Pre-Registered Research Plan & Theoretical Blueprint (`ArchiveSubspaceIS`)

- **Target Venue**: *Operations Research* (INFORMS) — Simulation / Stochastic Models & Risk Area
- **Working Title**: *Zero-Bias Rotation-, Sign-, and Scale-Invariant Archive-Subspace Defensive Importance Sampling for High-Dimensional Non-Differentiable Rare-Event and Tail-Risk Decisions*
- **GitHub Repository**: `https://github.com/erzhu419/KG_op`
- **Active Branch**: `paper8/archive-subspace-is` (isolated subtree `ArchiveSubspaceIS/`; **0 bytes diff** to frozen Paper 4 v1 `MetaPrior_FourPillars/` @ `62310b4ba4e88292cceeeedd88841d703304b42c` and zero overlap with sibling `"paper 2 续"` / `paper7/dual-track-screens` SUMO/OPSD/Sioux Falls tracks)
- **Date**: 2026-12-29

---

## 1. Provenance, Genesis & Structural Motivation (Why This Paradigm Works Where Policy Screening Failed)

### 1.1 Origin Conception & Empirical Evolution (`ArchiveSubspaceIS/workflow/ORIGIN_GENESIS.md`)
This project grew directly from a 6-month empirical investigation into high-dimensional stochastic simulation under tight per-task budgets ($d \in [49, 200]$, $B \in \{128, 256, 512\}$) with historical archives of related tasks:
- **What we systematically falsified (and retired)**: Across NYC EMS dispatch, Kenneth French dynamic hedging (`B1`), SNDlib Abilene routing, and 48D/60D discrete-event simulation (`work/breakthrough-b-des-screening`, 20 replays, `21.48M` replications on semiconductor fab `B1` and 12-DC fulfillment `B2`), we proved that **using archive-learned low-dimensional subspaces to restrict/screen policy optimization introduces irreducible truncation bias**. Most starkly, on 60D omnichannel fulfillment (`B2`), even when the archive achieved **`98.33%` exact bottleneck support recall** (vs `36.11%` static proxy), hard-freezing non-selected controls lost **`-14.20%`** to cold full-dimensional BO and degraded **`+16.29%` to `+26.95%`** under structural bottleneck shift.
- **The Structural Inversion**: Moving archive-discovered low-dimensional structure from *policy truncation* to **Importance Sampling (IS) measure tilting** flips the bias-variance physics completely:
  - Because $Z \sim \mathcal{N}(0, I_d)$ splits orthogonally and **independently** into $Y = \hat{U}^\top Z \sim \mathcal{N}(0, I_k)$ and $Z_\perp = (I_d - \hat{U}\hat{U}^\top)Z$, tilting ONLY $Y$ via a defensive multi-mode proposal $q_{\hat{U}}$ while leaving $Z_\perp$ untouched preserves **exact finite-sample unbiasedness** ($\mathbb{E}_q[W(Z)\,h(Z)] \equiv \mathbb{E}_p[h(Z)]$) with **zero complement-dimension penalty** ($W(Z) = \phi_k(\hat{U}^\top Z) / q_{\hat{U}}(\hat{U}^\top Z)$), regardless of archive accuracy, nonlinearity, discontinuities, or secondary effects in $Z_\perp$.
- **Day-1 Axis-Aligned Micro-Probe Proof-of-Concept** (`work/breakthrough-a-subspace-is`, `t243314`, 40 replays, code in `MetaPrior_FourPillars/src/metaprior_subspace_is/{benchmarks.py,estimators.py}`):
  - `A1` (KF49 path-dependent knock-in, `d=49`, `max_abs_local_gradient = 0`): **`29.27×` rare-event VRF** (`15.63×` vs best baseline), **`29.86×` $\mathrm{CVaR}_{0.99}$ VRF** (`14.69×` vs best baseline, `BiasZ = -0.03`).
  - `A2` (80D 15-mode supply disruption cascade): **`5.95×` rare-event VRF**, **`5.12×`–`6.49×` $\mathrm{CVaR}_{0.99}$ VRF**, and **`2.3×–2.5×` lower 6-policy R&S CVaR regret** (`0.00932` vs `0.02163` best baseline).
  - `A3` (100% disjoint adversarial support shift): **`96.9%–99.0%` automatic abstention**, `MSE/MC = 1.11–1.28` rare-event safety vs `cold_full_ce_is 6.30–6.77×`.

### 1.2 Why Day-1 Micro-Probe Alone Is NOT Yet an *Operations Research* Paper — And How This Plan Closes Every Gap
Our internal cold-referee self-audit identified **4 structural limitations** in the Day-1 micro-probe that this full-paper program eliminates completely:
1. **Axis-Aligned Coordinate Assumption**: The micro-probe assumed failure directions align with standard basis axes (`top_k(score)`) and permuted KF49 Cholesky so active industries came first. On **standard unpermuted KF49 long-short sector spreads**, axis-aligned top-6 screening collapsed to **`1.09×` VRF** (`41.1%` subspace energy), whereas our new **rotation-invariant pooled tail second-moment operator $\bar{\Delta}$** automatically recovered exact $\hat{k}=3$ (`90.9%` subspace energy) and jumped to **`5.04×–6.13×` VRF** (`4.6×` over axis-aligned) BEFORE even adding control variates!
2. **Constructed vs. Unconstructed Third-Party Systems**: We add **official IEEE PES `PGLib-OPF` IEEE 118-bus** iterative DC-OPF cascading blackouts (`186/186` official physical thermal limits `rateA`, `d = 99` active demand buses, `max_abs_local_gradient == 0`, organic dense eigenvectors with $L_1/L_2 \approx 7.5\text{–}8.1$, zero planted indices!) as Domain 1, keeping official **PGLib-OPF IEEE 300-bus** (`411/411` `rateA`) and **Kenneth French `2018–2025`** strictly sealed for final confirmation.
3. **Partial Sign Flips & Mode-Priority Shifts Across Tasks**: Real operating regimes (e.g., power grid dispatch shifts or long-short portfolio flips) do not always flip ALL modes by one global sign $\pm 1$; one corridor may unload while another congests or reverses. We upgrade the Stage-1 gate from a global 1-bit sign switch to **Soft-Dirichlet Binomial Per-Mode Reweighting & Abstention (`AS-DIS-ModeGate`)**, explicitly informed by our newly derived **Defensive Leakage Floor Theorem** ($\mathrm{VRF}_{\max} \le \alpha / (p_{\text{leak}}/p)$).
4. **Missing 2021–2026 OR SOTA Baselines**: We add explicit, faithful implementations of **Deo & Murthy (*Operations Research* 2025, `arXiv:2102.07060`) Self-Structuring IS (`deo_murthy_ssis`)** and **Uribe et al. (*SIAM/ASA JUQ* 2021, `arXiv:2006.05496`) Cold Subspace CE-IS (`cold_subspace_ce_is`)**, alongside `crude_mc`, `cold_full_ce_is`, `naive_warm_is`, `zerosim_proxy_best_is`, `axis_aligned_archive_dis`, and `unimodal_archive_dis`.

---

## 2. Positioning Against 2021–2026 Literature (Exact Anchors & Mechanisms)

1. **Deo & Murthy (*Operations Research* 73(1):325–343, 2025; `https://arxiv.org/abs/2102.07060`) & (`https://arxiv.org/abs/2106.10236`) — Self-Structuring Importance Sampling (SSIS)**:
   - *Mechanism*: Exploits asymptotic tail self-similarity via a black-box push-forward scaling transformation $T(Z)$ calibrated from moderately rare target evaluations, achieving logarithmic efficiency for tail probabilities and CVaR without manual exponential tilting.
   - *Limitation & Contrast*: Single-task cold-start requiring moderately rare target draws to carry directional cone geometry. On high-dimensional dead-zone relay/barrier simulators ($L(Z)=0$ on 98% of draws) under tight $B=128\text{–}512$ budgets, moderately rare target draws reveal no directional information and isotropic radial inflation suffers exponential likelihood-ratio variance. **Included as explicit baseline `deo_murthy_ssis`.**
2. **Uribe, Papaioannou, Marzouk & Straub (*SIAM/ASA JUQ* 9(2):818–847, 2021; `https://arxiv.org/abs/2006.05496`, DOI `10.1137/20M1344585`) — Failure-Informed Subspace CE-IS (FIS-CE)**:
   - *Mechanism*: Computes a low-dimensional failure-informed subspace from target gradient outer products $\mathbb{E}[\nabla L \nabla L^\top]$ or sequential target CE levels, then fits Gaussian-mixture CE inside that subspace.
   - *Limitation & Contrast*: Requires non-vanishing target gradients (identically zero on relay-tripping cascades and barrier knock-ins) OR thousands of sequential target CE calls. Our archive operator $\bar{\Delta}$ requires zero gradients and zero target pre-iterations. **Included via `cold_subspace_ce_is`.**
3. **Arief, Bai, Ding, He, Huang, Lam & Zhao (*Operations Research*, `https://arxiv.org/abs/2111.02204`) — Deep-PrAE**:
   - *Mechanism*: Trains deep neural classifiers on target simulator samples to learn the rare-event boundary and couples them with dominating-point theory to issue relaxed efficiency certificates.
   - *Limitation & Contrast*: Single-task offline neural training consumes thousands of target evaluations per task and does not provide invariant zero-shot/few-shot cross-task transfer with automatic abstention under structural shifts.
4. **Papaioannou, Geyer & Straub (*Reliability Engineering & System Safety* 191:106564, 2019; DOI `10.1016/j.ress.2019.106564`) — Improved Cross-Entropy with Mixture Models (`iCE-GM` / `iCE-vMFNM`)**:
   - *Mechanism*: Smooths intermediate CE rarity levels and fits Gaussian or von Mises–Fisher–Nakagami mixtures online to capture multimodal high-dimensional failure sets.
   - *Limitation & Contrast*: Pure cold-start requiring $10^3+$ evaluations per intermediate level; fails catastrophically at $B = 128\text{–}512$ total target calls (`~1–5` nominal rare hits).
5. **Owen & Zhou (*JASA* 95(449):135–143, 2000), Glasserman, Heidelberger & Shahabuddin (*Management Science* 45(11):1519–1537, 1999), Sadowsky & Bucklew (*IEEE TIT* 36(3):579–588, 1990)**:
   - *Foundational Synthesis*: Provide defensive mixture variance bounds ($\le 1/\alpha$), bounded-relative-error covariance floor ($\sigma_c \ge 1$), and multi-mode union-event optimality. We unify all three with cross-task rotation-/sign-/scale-invariant archive subspace discovery and minimax-safe abstention.
6. **Direct Transfer IS (`naive_warm_is`) & Axis-Aligned Screening (`axis_aligned_archive_dis`)**:
   - *Contrast*: Naive transfer copies source tilts directly (collapses under polarity flips/shifts); axis-aligned screening fails whenever the failure manifold is dense/non-axis-aligned. Both are included as mandatory baselines/ablations.

---

## 3. Exact Mathematical Formulation & Algorithm (`AS-DIS`)

### 3.1 Setup
Consider a family of high-dimensional black-box stochastic simulators $L_\tau: \mathbb{R}^d \to \mathbb{R}_+$ driven by $Z \sim \mathcal{N}(0, I_d)$ (any correlated Gaussian input $X = \mu_\tau + \Sigma_\tau^{1/2} Z$ reduces isometrically via ANY standard unpermuted Cholesky or square root $\Sigma_\tau^{1/2}$). We observe a historical archive of $M$ completed tasks $\mathcal{A} = \{(Z^{(m)}_i, L_{\tau_m}(Z^{(m)}_i))\}_{i=1}^{N_m}$ ($m=1,\dots,M$; e.g., $M=16$, $N_m=1024$ antithetic draws). A new target task $\tau$ arrives with online budget $B \in \{128, 256, 512\}$ to estimate:
1. Rare-event probability $p_\tau(\gamma) = \mathbb{P}(L_\tau(Z) > \gamma)$ (with $p_\tau \in [0.003, 0.02]$),
2. Tail expected shortfall $\mathrm{CVaR}_{0.99}(L_\tau) = \min_{\eta \ge 0}\big\{\eta + \frac{1}{0.01}\mathbb{E}[(L_\tau(Z) - \eta)_+]\big\}$,
3. Downstream $K$-policy Ranking & Selection (R&S): $\hat{a}^* = \arg\min_{a \in \{1,\dots,K\}} \widehat{\mathrm{CVaR}}_{0.99}(L_{\tau,a})$ using common random numbers (CRNs) under matched total evaluations.

### 3.2 Three-Stage `AS-DIS` Pipeline (With Competing Candidates M1, M2, M3)

#### Stage 1 — Offline Rotation-, Sign-, & Scale-Invariant Tail Subspace Discovery (Zero Target Calls)
For each historical task $m \in \{1,\dots,M\}$, extract its upper-tail sample set $\mathcal{T}_m = \{Z^{(m)}_i : L_{\tau_m}(Z^{(m)}_i) > \hat{q}_{1-q_0}(\tau_m)\}$ (or $\{Z^{(m)}_i : L_{\tau_m}(Z^{(m)}_i) > 0\}$ when $\mathbb{P}(L_{\tau_m} > 0) < q_0$, with $q_0 = 0.05$). Define the task tail second-moment excess matrix:
$$\Delta_m \;=\; \frac{1}{|\mathcal{T}_m|}\sum_{z \in \mathcal{T}_m} z z^\top \;-\; I_d \;\in\; \mathbb{R}^{d \times d}.$$
We evaluate two competing pooling operators on the dev split:
- **Candidate M1 (`AS-DIS-Spectral`)**: **Sample-weighted** pooled tail second-moment operator $\bar{\Delta}_{\mathrm{SW}} = \frac{1}{N_{\mathrm{tail}}}\sum_{m=1}^M \sum_{z \in \mathcal{T}_m} z z^\top - I_d$ (preventing `1/n_m` variance inflation from low-hit tasks — empirically validated on IEEE-118 where unweighted averaging produced 5 spurious noise spikes while sample-weighted pooling recovered exact $\hat{k}=3$!), taking top-$\hat{k}$ eigenvectors $\hat{U} \in \mathbb{R}^{d \times \hat{k}}$ above the Marchenko–Pastur bulk edge $\lambda_{\mathrm{MP}} = (1 + \sqrt{d / N_{\mathrm{tail}}})^2 - 1$ (clamped to $[k_{\min}, k_{\max}] = [1, 8]$).
- **Candidate M2 (`AS-DIS-SqSpectral`)**: PSD squared-excess pooling $\bar{M} = \frac{1}{M}\sum_{m=1}^M \Delta_m^2$ (also captures variance-contraction failure modes where $\lambda(\Delta_m) < 0$, with isotropic bulk shift subtracted via top eigengap / MP threshold).

#### Stage 2 — Offline Multi-Mode Antipodal Mixture Extraction inside $\mathrm{span}(\hat{U})$
Project pooled archive tail draws onto $\hat{U}$: $Y_i = \hat{U}^\top Z_i \in \mathbb{R}^{\hat{k}}$.
- Run deterministic k-means++ + Lloyd clustering to extract $J$ candidate modes $\{c_1, \dots, c_J\} \subset \mathbb{R}^{\hat{k}}$ (selecting $J = 1$ when residual dispersion $\le 1.15\,\hat{k}$, else $J \in \{4, \dots, 15\}$ via dispersion/BIC), apply **Empirical-Bayes James–Stein centroid shrinkage** $c_j \leftarrow \max\!\big(0,\, 1 - \frac{\hat{k}}{n_j \|c_j\|^2}\big) c_j$ and norm cap $\|c_j\| \le 3.0$, and form the deduplicated antipodal candidate set $\mathcal{C} = \{c_1, \dots, c_J\} \cup \{-c_1, \dots, -c_J\}$ ($|\mathcal{C}| = M_2$).
- Component scale $\sigma_c \ge 1.0$ (specifically $\sigma_c = 1.05$ for unimodal / $\sigma_c = 1.15$ for multimodal) satisfies the Glasserman–Heidelberger–Shahabuddin bounded-relative-error floor.

#### Stage 3 — Online Zero-Bias Soft-Dirichlet Binomial ModeGate + Cross-Fitted Control Variate
Given target budget $B$ and pilot size $n_0$ ($n_0 = 16$ at $B=128$, $n_0 = 24$ at $B \in \{256, 512\}$):
- **Stage 3A (Independent Selection Pilot, $n_0$ target calls)**: Draw stratified balanced pilot points across $\mathcal{C}$ inside $\mathrm{span}(\hat{U})$ (leaving $Z_\perp \sim \mathcal{N}(0, I_d - \hat{U}\hat{U}^\top)$ nominal) and record per-mode tail hits $h_j = \sum_{i: \ell_i = j} \mathbf{1}\{L_\tau(Z_i) > \gamma\}$ and total hits $H = \sum_{j=1}^{M_2} h_j$.
  - **Binomial Abstention Gate**: If $H < h_{\min}$ (exact Neyman–Pearson threshold: $h_{\min} = 2$ for $n_0 \in \{16, 24\}$, guaranteeing $\mathbb{P}(\mathrm{Bin}(24, 0.01) \ge 2) = 0.024 \implies \ge 97\%$ abstention under orthogonal adversarial shift!), **abstain cleanly** by setting Stage-2 proposal $q_2 = p$ (pure MC on $B - n_0$ calls).
  - **Soft-Dirichlet Mode Reweighting (Prevents Leakage Floor!)**: If $H \ge h_{\min}$, compute smooth posterior weights $\hat{\pi}_j = \frac{h_j + \tau}{\sum_{r=1}^{M_2} (h_r + \tau)}$ ($\tau = 0.50$, NEVER zeroing any mode in $\mathcal{C}$!) and form the defensive mixture on $\mathbb{R}^{\hat{k}}$:
    $$q_{\hat{U}}(y) \;=\; \alpha\,\phi_{\hat{k}}(y) \;+\; (1-\alpha)\sum_{j=1}^{M_2} \hat{\pi}_j\,\mathcal{N}(y;\, c_j, \sigma_c^2 I_{\hat{k}}), \qquad \alpha \in [0.10, 0.15].$$
- **Stage 3B (Strictly Independent Unbiased Estimation, $n_2 = B - n_0$ target calls)**:
  Draw $Z_i = Z_{\mathrm{base},i} + \hat{U}(Y_i - \hat{U}^\top Z_{\mathrm{base},i})$ with $Y_i \stackrel{\text{i.i.d.}}{\sim} q_{\hat{U}}$, exact likelihood ratio $W_i = \phi_{\hat{k}}(Y_i) / q_{\hat{U}}(Y_i)$, and compute:
  1. Pure unbiased rare-event estimator $\hat{p} = \frac{1}{n_2}\sum_{i=1}^{n_2} W_i \mathbf{1}\{L_\tau(Z_i) > \gamma\}$,
  2. Zero-bias 2-fold cross-fitted control-variate estimator $\hat{p}_{\mathrm{CV}} = \hat{p} - \frac{1}{n_2}\sum_{f \in \{1,2\}} \hat{\beta}_{-f}\sum_{i \in I_f} (W_i - 1)$ (ridge-regularized slope on the single exact zero-mean feature $W_i - 1$),
  3. Weighted Rockafellar–Uryasev $\widehat{\mathrm{CVaR}}_{0.99}$ + eta-independent cross-fitted $(W-1)$ CV refinement.
- **Candidate M3 (`AS-DIS-Sym0`)**: Zero-pilot ablation ($n_0 = 0$, uniform weights over $\mathcal{C}$), directly measuring the exact gain/safety trade-off of the Stage-3A Binomial ModeGate.

---

## 4. Formal Theoretical Blueprint (4 *Operations Research* Theorems)

1. **Theorem 1 (Exact Finite-Sample Unbiasedness, Complement Cancellation & Defensive Variance Bound)**:
   For ANY orthonormal basis $\hat{U} \in \mathbb{R}^{d \times k}$, ANY candidate set $\mathcal{C}$, $\sigma_c \ge 1$, $\alpha \in (0, 1)$, and ANY $\mathcal{F}_1$-measurable Stage-1 gate decision (including abstention and Soft-Dirichlet weights $\hat{\pi}$):
   - (a) The Radon–Nikodym ratio depends solely on $\hat{U}^\top Z$ ($W(Z) = \phi_k(\hat{U}^\top Z)/q_{\hat{U}}(\hat{U}^\top Z)$) and satisfies $0 < W(Z) \le 1/\alpha$ almost surely.
   - (b) Conditional on Stage 1, $\mathbb{E}[\hat{p}_{\mathrm{AS\text{-}DIS}} \mid \mathcal{F}_1] \equiv p_\tau(\gamma)$ AND $\mathbb{E}[\hat{p}_{\mathrm{AS\text{-}DIS\text{-}CV}} \mid \mathcal{F}_1] \equiv p_\tau(\gamma)$ identically for all finite $B, d$ (exact zero bias under arbitrary misspecification or shift).
   - (c) Globally, $\mathrm{Var}(\hat{p}_{\mathrm{AS\text{-}DIS}} \mid \mathcal{F}_1) \le \frac{1}{\alpha}\mathrm{Var}_{\mathrm{MC}}(\hat{p}_{n_2})$, and the cross-fitted control variate achieves asymptotically non-positive variance delta relative to $\hat{p}_{\mathrm{AS\text{-}DIS}}$ with zero finite-sample bias.
2. **Theorem 2 (Group Invariance & Non-Asymptotic Multi-Task Tail Subspace Recovery)**:
   - (a) Both $\bar{\Delta}$ and $\bar{M}$ are strictly invariant to arbitrary per-task polarity flips ($L_m(z) \mapsto L_m(-z)$) and strictly monotone loss rescalings ($L_m \mapsto \psi_m \circ L_m$), and strictly $O(d)$-equivariant under arbitrary orthogonal basis rotations / Cholesky permutations ($Z \mapsto Q Z \implies \hat{U} \mapsto Q\hat{U}$).
   - (b) Under a spiked multi-task tail second-moment model $\mathbb{E}[\bar{\Delta}] = U^* \Lambda^* (U^*)^\top$ with eigengap $\delta_k = \lambda_k(\mathbb{E}[\bar{\Delta}]) > 0$ and sub-exponential tail draws, matrix Bernstein + Davis–Kahan yields:
     $$\|\sin\Theta(\hat{U}, U^*)\|_2 \;=\; O_{\mathbb{P}}\!\left(\frac{\sqrt{d / N_{\mathrm{tail}}} + d / N_{\mathrm{tail}}}{\delta_k}\right), \qquad N_{\mathrm{tail}} = \sum_{m=1}^M |\mathcal{T}_m|,$$
     establishing $1/\sqrt{M}$ cross-task variance pooling and consistency of the Marchenko–Pastur rank selector $\hat{k}$ when $\delta_k > (1+\sqrt{d/N_{\mathrm{tail}}})^2 - 1$.
3. **Theorem 3 (Defensive Leakage Variance Floor & Multi-Mode Sadowsky–Bucklew Efficiency)**:
   - (a) **Defensive Leakage Floor (Novel Structural Law)**: For ANY defensive mixture $q = \alpha p + (1-\alpha) q_{\hat{U}}$ on a rare event $E = E_{\mathrm{cov}} \sqcup E_{\mathrm{leak}}$ where $q_{\hat{U}}$ places negligible density on $E_{\mathrm{leak}}$, the second moment obeys $\mathbb{E}_q[W^2 \mathbf{1}_E] \ge \frac{p_{\mathrm{leak}}}{\alpha}$, imposing the universal ceiling:
     $$\mathrm{VRF} \;\le\; \frac{\alpha}{p_{\mathrm{leak}} / p}.$$
     This explains mathematically why (i) missing even 5% of union failure modes caps oracle VRF at $\le 2\times$ when $\alpha = 0.10$, and (ii) hard-dropping 0-hit pilot modes causes catastrophic variance regression whereas Soft-Dirichlet smoothing ($\tau > 0$) preserves multi-mode coverage!
   - (b) **Multi-Mode Asymptotic Efficiency**: For a union of $J$ failure half-spaces/cones inside $\mathrm{span}(U^*)$ with dominating points $\{c_j^*\}$, unimodal tilting incurs exponential efficiency loss whenever modes are non-collinear, whereas the $J$-mode antipodal defensive mixture recovers Sadowsky–Bucklew logarithmic efficiency up to $\log(M_2 / (1-\alpha))$.
4. **Theorem 4 (Minimax Negative-Transfer Safety of the Binomial ModeGate & Downstream R&S Regret)**:
   - (a) Under an orthogonal/adversarial structural shift ($\hat{U}^\top U_{\mathrm{target}} = 0$), Stage-1 hits follow $\mathrm{Bin}(n_0, p_\tau)$, so abstention occurs with probability $1 - \beta$ where $\beta = \mathbb{P}(\mathrm{Bin}(n_0, p_\tau) \ge h_{\min}) \le \binom{n_0}{h_{\min}} p_\tau^{h_{\min}}$ ($\le 0.025$ at $n_0=24, h_{\min}=2, p_\tau=0.01$). Consequently, total MSE ratio vs crude MC is bounded uniformly by:
     $$\frac{\mathrm{MSE}(\hat{p}_{\mathrm{ModeGate}})}{\mathrm{MSE}(\hat{p}_{\mathrm{MC}, B})} \;\le\; \frac{B}{B - n_0}\!\left(1 - \beta + \frac{\beta}{\alpha}\right)$$
     ($\approx 1.10 \times 1.22 = 1.34$ worst-case, empirically $\approx 0.94\text{–}1.15$!).
   - (b) Under CRN evaluation across $K$ candidate policies with common failure subspace, reducing rare-event and $\mathrm{CVaR}_{0.99}$ variance by factor $V > 1$ directly tightens the expected policy-selection CVaR regret bound by factor $O(1/\sqrt{V})$.

---

## 5. Three Unconstructed / Non-Axis-Aligned Benchmark Domains & Pre-Registered Diagnostic Evidence

### Domain 1 — Real `PGLib-OPF` IEEE 118-Bus Cascading Blackout Reliability & Reserve-Allocation R&S
- **Public Dataset**: Official IEEE PES `pglib_opf_case118_ieee.m` (`https://github.com/power-grid-lib/pglib-opf`, CC-BY-4.0, SHA-256 `b1af0833...`, `118` buses, `99` active demand buses $\implies d = 99$, `186/186` official physical `rateA` limits, `54` generators). **Sealed confirmation grid**: `pglib_opf_case300_ieee.m` (`d = 191` demand buses, `411/411` `rateA`, zero dev access!).
- **Physics (Zero Planted Support)**: Solve exact DC-OPF (`scipy.optimize.linprog` HiGHS) for each operating regime's demand/fuel-cost profile (`margin = 0.78`), apply graph-distance spatially correlated Gaussian demand/wind shocks ($\Sigma_{ij} = \rho^{d_{\mathrm{graph}}(i,j)}$, standard unpermuted Cholesky), and simulate exact iterative DC cascading relay trips + island power-balance load shedding (`max_abs_local_gradient == 0.000000` everywhere!).
- **Natural Multi-Task Regimes & R&S**: Historical archive = 16 daily/seasonal regional dispatch & demand regimes; target tasks = unseen regimes (including flipped North/South fuel-cost transfer patterns); downstream R&S = 6 candidate **dynamic line rating / grid reinforcement / fast-reserve allocation policies** minimizing $\mathrm{CVaR}_{0.99}$ blackout MW; adversarial shift = **N-2 planned corridor maintenance outage** relocating critical overload pathways.
- **Preliminary Pre-Registration Physics Diagnostics (Already Verified Locally)**:
  - Uncorrelated `case118` diagnostic: revealed 4 organic corridors (`L162 43.5%`, `L65/66 35.6%`, `L154 14.1%`, `L105 4.3%`) with `[0.997, 0.904, 0.816]` archive-to-target subspace alignment AND uncovered the **Defensive Leakage Floor** ($\mathrm{VRF} \le \alpha/(p_{\mathrm{leak}}/p)$) when minor lines leak `6%` mass.
  - Spatially-correlated `case118` diagnostic (`OPENBLAS_NUM_THREADS=1`, 16 archive regimes × 4096 antithetic draws = `65,536` draws in `1.48s`, `n_hits = 633` blackouts `> 250 MW`, **sample-weighted** pooled $\bar{\Delta}$):
    - **Key Pooling Discovery**: Unweighted task-averaging $\frac{1}{M}\sum_m \Delta_m$ suffered `1/n_m` variance inflation from low-hit archive tasks (`k_hat = 7` noisy eigenvectors, pooled VRF `1.26×`); switching to **sample-weighted pooling** $\bar{\Delta}_{\mathrm{SW}} = \frac{1}{N_{\mathrm{tail}}}\sum_{m,i} z_{m,i}z_{m,i}^\top - I_d$ restored exact $N_{\mathrm{eff}} = 633$ (`MP_edge = 0.947`), yielding razor-sharp spectrum `[4.003, 2.650, 0.956 | 0.913, 0.873, ...]` $\implies$ **exact `auto k_hat = 3`**, with **totally dense non-axis-aligned eigenvectors** (`L1/L2 = [6.97, 7.07, 7.83, 7.98]`)!
    - **6 Unseen Target Dispatch Regimes (`B = 256`, 40 replays/target, BEFORE adding `(W-1)` CV)**:
      - Target 3 (`p = 0.0023`): `axis_aligned = 2.82×` vs **`rot_static = 17.79×`** / `rot_modegate = 9.62×`
      - Target 2 (`p = 0.0048`): `axis_aligned = 0.93×` vs **`rot_static = 9.63×`** / `rot_modegate = 6.99×`
      - Target 4 (`p = 0.0091`): `axis_aligned = 0.79×` vs **`rot_static = 4.34×`** / `rot_modegate = 2.05×`
      - Target 5 (`p = 0.0302`): `axis_aligned = 0.83×` vs **`rot_static = 2.97×`** / `rot_modegate = 1.23×`
      - Target 1 (`p = 0.0221`): `axis_aligned = 1.15×` vs **`rot_static = 2.23×`** / `rot_modegate = 1.56×`
      - Target 0 (`p = 0.0042`): `axis_aligned = 0.54×` vs **`rot_static = 1.41×`** / `rot_modegate = 1.05×`
      - **Pooled 6-target VRF**: `axis_aligned = 0.92×` (worse than MC!) vs **`rot_static = 2.91×`** (and **`4.3×–17.8×`** on true rare events $p \le 0.01$!) vs `rot_modegate = 1.54×`.
    - **Diagnostic Insight for `6.3 Astra Pro`**: `rot_modegate` lagged `rot_static` by `~1.9×` because doubling `6` archive modes to `12` (`+modes ∪ -modes`) with uniform Dirichlet floor `tau = 0.50` gave `~35%` of Stage-2 mass to dead opposite-sign modes! Designing a **2-level hierarchical gate** (first test sign-group `+` vs `-` vs `both` vs `abstain`, and ONLY allocate Dirichlet smoothing within active sign groups!) should recover nearly the full `9.6×–17.8×` VRF while preserving `>= 97%` adversarial abstention!

### Domain 2 — Real Unpermuted Kenneth French 49-Industry Multi-Sector Barrier / CVA Books (`d = 49`)
- **Public Dataset**: `49_Industry_Portfolios_daily_CSV.zip` (`https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip`, SHA-256 `40f34cf5...`). Dev strictly `1999-01-01` to `2010-12-31` (`PermissionError` guard for `>= 2011-01-01`); `2018–2025` strictly sealed confirmation.
- **Zero Axis-Alignment Advantage**: Standard unpermuted industry ordering for Cholesky $\Sigma^{1/2}$; 3 diversified institutional long-short sector spreads (`L1/L2 = [4.17, 4.76, 5.05]` in $Z$-space) with **partial per-spread sign flips** (`[+1, -1, +1]`), knock-in liquidation discontinuities (`max_abs_local_gradient == 0`), 6-policy collateral/hedging R&S, and strictly orthogonal adversarial sector-rotation shift.
- **Preliminary Local Diagnostic (Already Verified, 300 Replays, `B=256`, Pre-CV)**:
  - Marchenko–Pastur automatically selected exact `k_hat = 3` (`evals = [2.591, 1.554, 1.192 | 0.570]`, `90.9%` true subspace energy vs `41.1%` for axis-aligned top-6).
  - Partial-Flip `[+1,-1,+1]` Target: `axis_aligned_modegate = 1.09×` (FAIL) vs **`rot_as_dis_modegate = 5.04×`** (`rot_sym0_dis = 5.63×`, BEFORE adding `(W-1)` CV!).
  - Orthogonal Adversarial Shift: `rot_sym0_dis` exploded (`MSE/MC = 2.674`), while **`rot_as_dis_modegate` abstained `97.3%` (`292/300`) with `MSE/MC = 0.936`**!

### Domain 3 — Rotated Multi-Echelon Supply-Network Cascading Disruption & Emergency-Reserve R&S (`d = 80`)
- Dense orthogonally rotated regional disruption shocks (no axis-aligned coordinate cheat!), 15-mode pairwise corridor bypass saturation cascades (`max_abs_local_gradient == 0`), well-separated 6-policy emergency-reserve R&S (fixing the `3.5e-5` near-tie artifact from Day-1 `A2` so both **CVaR regret** and **exact PCS** are cleanly well-posed), and 100% disjoint corridor adversarial shift.

---

## 6. Complete Baseline Matrix & Pre-Registered Falsification Criteria

All **8 baselines/ablations** + **3 candidates (`M1`, `M2`, `M3`)** run on identical CRNs, matched total online budgets $B \in \{128, 256, 512\}$ (pilot calls strictly counted inside $B$!), 40 replays × 12 target tasks per domain on the CPU cluster (`node001–node006`, `vram=0`):
1. `crude_mc`
2. `cold_full_ce_is` (full-$d$ defensive CE-IS, `scale >= 1.0`)
3. `cold_subspace_ce_is` (Uribe-style cold-start spectral/sparse subspace CE-IS)
4. `deo_murthy_ssis` (Deo & Murthy OR 2025 radial self-structuring IS)
5. `naive_warm_is` (+ `naive_warm_is_nondefensive` diagnostic)
6. `zerosim_proxy_best_is` (domain structural/analytical proxies: PTDF thermal margin / volatility / PCA / centrality / finite-difference)
7. `axis_aligned_archive_dis` (ablation: v2 axis-aligned coordinate screening + ModeGate)
8. `unimodal_archive_dis` (ablation: rotated $\hat{U}$ with $J=1$ unimodal Gaussian vs multi-mode)

**Pre-Registered Promotion Gates (ALL 5 MUST PASS on Dev Split at $B=256$ before touching Sealed Confirmation)**:
- **G1 (Strict Unbiasedness)**: Rare-event $|\mathrm{BiasZ}| < 3.0$ across all domains/budgets; $\mathrm{CVaR}_{0.99}$ $|\mathrm{bias}| \le \max(3\,\mathrm{SE}, |\mathrm{Bias}_{\mathrm{MC}}|)$.
- **G2 (Headline VRF Dominance)**: At $B = 256$, VRF $\ge 5\times$ vs `crude_mc` AND $\ge 3\times$ vs **best baseline** across all 8 baselines on both rare-event $P(L>\gamma)$ and $\mathrm{CVaR}_{0.99}$.
- **G3 (Rotation-Invariance Ablation)**: `AS-DIS-Spectral` beats `axis_aligned_archive_dis` by $\ge 2\times$ VRF on non-axis-aligned domains (`IEEE-118` and `Unpermuted KF49`).
- **G4 (Downstream OR Decision Win)**: $\ge 1.5\times$ lower mean $\mathrm{CVaR}_{0.99}$ regret AND strictly higher exact PCS than every baseline on R&S domains.
- **G5 (Adversarial Shift Safety)**: On 100% disjoint/orthogonal shifts, abstention $\ge 90\%$ and `MSE / MSE_MC <= 1.25` on BOTH rare-event and $\mathrm{CVaR}_{0.99}$ at $B \in \{256, 512\}$.

---

## 7. Specific Questions for ChatGPT Web `6.3 Astra Pro` (Max) Stress-Test

1. **Mathematical & Theorem Rigor (Theorems 1–4)**: Are there any hidden technical gaps in Theorems 1–4 — specifically: (a) finite-sample $\mathrm{CVaR}_{0.99}$ concavity bias under weighted RU minimization + cross-fitted $(W-1)$ CV, (b) BBP phase-transition / Marchenko–Pastur truncation bias when $d/N_{\mathrm{tail}}$ is moderate and minor modes carry small mixture weight $\pi_j$ ($\lambda_j \approx \pi_j(r_j^2-1)$), and (c) exact finite-sample conditions for the Defensive Leakage Floor ($\mathrm{VRF} \le \alpha/(p_{\mathrm{leak}}/p)$)?
2. **Algorithmic Design Stress-Test**: How can we best resolve the trade-off between **multi-mode coverage** (needing $\hat{k}$ large enough to avoid leakage floor) and **eigenvector estimation noise** when $N_{\mathrm{tail}}$ is limited (e.g., $\sim 300\text{–}1000$)? Should we compare $\bar{\Delta}$ vs $\bar{M}$ vs **iterative deflated / weighted tail covariance** or **adaptive $\alpha$ / shrinkage toward $I_d$**?
3. **OR Referee Kill-Argument Audit on Domain 1 (`PGLib-OPF IEEE 118-Bus`)**: Will an *Operations Research* referee accept our PGLib IEEE 118-bus iterative DC cascading simulator + graph-distance spatial shock correlation + N-2 maintenance adversarial shift + sealed IEEE 300-bus confirmation as genuinely unconstructed, or is there any subtle vulnerability (e.g., comparing against a white-box linear PTDF proxy baseline `zerosim_proxy_ptdf_is` on IEEE 118-bus!!)?
4. **Constructive Recommendations**: Propose **$\ge 2$ concrete algorithmic or experimental improvements** (with exact math and falsification metrics) to maximize both scientific depth and OR publishability before we build Phase 1!
