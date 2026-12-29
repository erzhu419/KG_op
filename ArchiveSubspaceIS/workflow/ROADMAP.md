# Research Roadmap — `ArchiveSubspaceIS` (Target: *Operations Research*)

> **Working Title**: *Zero-Bias Rotation-, Sign-, and Scale-Invariant Archive-Subspace Defensive Importance Sampling for High-Dimensional Non-Differentiable Rare-Event and Tail-Risk Decisions*

---

## 1. Self-Contained Verbatim Provenance Anchors (Anti-Compaction North Star)

### 1.1 Repository, Branch & Isolation Boundaries
- **GitHub Repository**: `https://github.com/erzhu419/KG_op` (`git@github.com:erzhu419/KG_op.git`)
- **Active Branch**: `paper8/archive-subspace-is` (branched from frozen tag `paper4-v1-or-ready-20261214` @ `62310b4ba4e88292cceeeedd88841d703304b42c`)
- **Project Subtree**: `ArchiveSubspaceIS/` (100% isolated top-level directory; **0 bytes diff** to frozen sibling `MetaPrior_FourPillars/`, `SC-OLH-KG/`, or any other paper directory)
- **Prior Day-1 Micro-Probe Code Reference** (separate worktree `work/breakthrough-a-subspace-is` — axis-aligned prototype only):
  - `MetaPrior_FourPillars/src/metaprior_subspace_is/{benchmarks.py,estimators.py}`
  - `MetaPrior_FourPillars/scripts/run_microprobe_a_subspace_is.py`
  - `MetaPrior_FourPillars/tests/test_subspace_is_microprobe.py`
- **Strictly Frozen / Zero-Overlap Siblings**:
  - **Frozen Paper 4 v1** (`paper4/four-meta-priors` @ `62310b4b`, OR submission bundle `OR_Submission_Paper4_Archive_Design_20261228/`): combinatorial surrogate/archive design on RCPSP/MMLIB. **0 bytes diff; never touch.**
  - **Sibling `"paper 2 续"` / Paper 7** (`paper7/dual-track-screens`): SUMO/OPSD continual safe constraint manifolds & Sioux Falls DNDP-UE / 2SP pure fathoming. **Zero overlap (no SUMO, OPSD, Sioux Falls, or MILP/HiGHS branching).**
  - **Sealed Confirmation Splits** (strictly zero access during dev): Kenneth French `>= 2011-01-01` (dev strictly restricted to `1999-01-01` through `2010-12-31`; `2011-01-01` to `2017-12-31` validation & `2018-01-01` to `2025-12-31` sealed confirmation); PGLib-OPF IEEE 300-bus held out as unseen scale-up confirmation grid (dev strictly on IEEE 118-bus / IEEE 57-bus).

### 1.2 Original User Conception & Evolution Arc
- Full genesis document: `ArchiveSubspaceIS/workflow/ORIGIN_GENESIS.md`.
- Summary: Originated in July 2026 (`MetaPrior_FourPillars/workflow/01_brainstorm/ORIGIN_GENESIS.md`) to solve the high-dimensional low-budget simulation degrees-of-freedom collapse via invariant structural priors. Systematic Nov–Dec 2026 falsifications across EMS, Hedging `B1`, SNDlib Abilene, and 48D/60D DES screening (`21.48M` replications: even at `98.33%` support recall, hard policy truncation lost `-14.20%` to full-dim BO and degraded `+16.29%–26.95%` under shift) uncovered the core law: **hard subspace truncation in policy space creates irreducible bias, whereas subspace importance sampling is mathematically exact zero-bias**. Day-1 Breakthrough A v2 (`t243314`, 40 replays) validated this inversion (`29.27×` VRF on KF49 `A1`, `5.95×` VRF + `2.5×` lower R&S CVaR regret on 80D 15-mode `A2`, `96.9%–99.0%` abstention on disjoint `A3`). This project upgrades the mechanism to **rotation-invariant spectral tail subspaces** and **100% unconstructed third-party high-dimensional systems**.

### 1.3 Verbatim External Public Datasets & Benchmarks
1. **IEEE PES Power Grid Library — Optimal Power Flow (`PGLib-OPF` v23.07, CC-BY-4.0)**
   - Official repository: `https://github.com/power-grid-lib/pglib-opf` (Babaeinejadsarookolaee et al., `arXiv:1908.02788`)
   - Dev primary grid: `https://raw.githubusercontent.com/power-grid-lib/pglib-opf/master/pglib_opf_case118_ieee.m` (`118` buses, `99` demand buses, `186` branches ALL with official physical `rateA > 0`, `54` generators; SHA-256 `b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78`, staged at `ArchiveSubspaceIS/data/pglib_opf_case118_ieee.m`).
   - Secondary/ablation grid: `https://raw.githubusercontent.com/power-grid-lib/pglib-opf/master/pglib_opf_case57_ieee.m` (`57` buses, `80/80` `rateA > 0`, SHA-256 `aa3b48f7cbaade2afd69cb3790ef72be981db8494dcef9277bee460f754bdb22`).
   - Sealed scale-up confirmation grid (UNTOUCHED during dev): `https://raw.githubusercontent.com/power-grid-lib/pglib-opf/master/pglib_opf_case300_ieee.m` (`300` buses, `411/411` `rateA > 0`, SHA-256 `7ecf056d5942135765200ad7ae8791c28f0d35fb1dc888ba2c32dfc950f3c2f5`).
2. **Kenneth French 49-Industry Daily Portfolios (`mba.tuck.dartmouth.edu`)**
   - Exact URL: `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip` (SHA-256 `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`, `4,180,758` bytes, vintage `2026-12-08`).
   - Dev split strictly `1999-01-01` to `2010-12-31` (`PermissionError` guard on `>= 2011-01-01`); standard unpermuted column ordering for Cholesky $\Sigma^{1/2}$ (NO active-industries-first permutation!).
3. **High-Dimensional Rotated Multi-Echelon Supply-Network Cascading Disruption + R&S (`d = 80–100`)**
   - Multi-mode union-of-corridors non-differentiable cascade under **dense orthogonal shock mixing** (correlated regional disruptions, NOT axis-aligned) + well-separated 6-policy emergency-reserve R&S + 100% disjoint adversarial topology-shift stress test.

### 1.4 Concrete Prior-Work & Competitor Baselines (Zero Name-Drops)
1. **Deo & Murthy (*Operations Research* 73(1):325–343, 2025; `https://arxiv.org/abs/2102.07060`) & (`https://arxiv.org/abs/2106.10236`) — Self-Structuring Importance Sampling (SSIS)**:
   - *Mechanism*: Exploits asymptotic self-similarity of rare-event tails via a push-forward radial/scaling transformation $T(Z)$ calibrated from moderately rare target draws, achieving logarithmic efficiency for black-box tail probabilities and CVaR.
   - *Limitation / Contrast*: Cold-start per target and depends on moderately rare target samples carrying directional information. Under tight budgets ($B \in \{128, 256, 512\}$) in $d = 49\text{–}200$ with dead-zone discrete relays/barriers ($L(Z)=0$ on 98% of nominal draws), moderately rare draws reveal no failure geometry and radial inflation suffers high-dimensional likelihood-ratio collapse. **Included as an explicit baseline (`deo_murthy_ssis`).**
2. **Uribe, Papaioannou, Marzouk & Straub (*SIAM/ASA JUQ* 9(2):818–847, 2021; `https://arxiv.org/abs/2006.05496`, DOI `10.1137/20M1344585`) — Failure-Informed Subspace Cross-Entropy IS (FIS-CE)**:
   - *Mechanism*: Projects high-dimensional Gaussian reliability problems onto a failure-informed low-dimensional subspace built from target gradient outer products $\mathbb{E}[\nabla L \nabla L^\top]$ or sequential target CE iterations, then runs CE-IS inside that subspace.
   - *Limitation / Contrast*: Requires target gradients (which vanish identically on relay-tripping cascades and barrier knock-ins, `max_abs_local_gradient == 0`) OR thousands of sequential target CE calls across multiple rarity levels. Our archive second-moment operator $\bar{\Delta}$ requires ZERO gradients and ZERO target pre-iterations. **Included via cold-start subspace CE baseline (`cold_subspace_ce_is`).**
3. **Arief, Bai, Ding, He, Huang, Lam & Zhao (*Operations Research*, `https://arxiv.org/abs/2111.02204`) — Deep-PrAE (Certifiable Deep Importance Sampling)**:
   - *Mechanism*: Trains deep neural classifiers on target evaluations to approximate the rare-event boundary and couples them with dominating-point theory for relaxed efficiency certificates.
   - *Limitation / Contrast*: Single-task offline neural training requires thousands of target simulator evaluations per task and does not provide zero-shot/1-bit cross-task transfer with polarity-flip invariance and automatic abstention under structural shifts.
4. **Papaioannou, Geyer & Straub (*Reliability Engineering & System Safety* 191:106564, 2019; DOI `10.1016/j.ress.2019.106564`) — Improved Cross-Entropy with Mixture Models (`iCE-GM` / `iCE-vMFNM`)**:
   - *Mechanism*: Uses smooth intermediate rarity levels and flexible Gaussian / von Mises–Fisher–Nakagami mixtures online on the target task to sample multimodal high-dimensional failure regions.
   - *Limitation / Contrast*: Purely single-task cold-start needing `>= 10^3` evaluations per intermediate level; unusable at $B = 128\text{–}512$ total target calls (`~1–5` nominal tail hits). **Included via adaptive multimodal cold-start CE baseline (`cold_full_ce_is` / `cold_subspace_ce_is`).**
5. **Owen & Zhou (*JASA* 95(449):135–143, 2000), Glasserman, Heidelberger & Shahabuddin (*Management Science* 45(11):1519–1537, 1999), Sadowsky & Bucklew (*IEEE TIT* 36(3):579–588, 1990)**:
   - *Mechanism & Synthesis*: Foundational theory for defensive mixtures + control variates (`Var <= Var_MC / alpha`), Gaussian tilting covariance floor (`sigma >= 1` for bounded relative error), and multi-mode mixture optimality on union failure sets. None solve cross-task archive discovery under arbitrary orthogonal rotations, polarity flips, scale shifts, or adversarial structural shift.
6. **Direct/Naive Transfer IS (`naive_warm_is` + non-defensive diagnostic) & Axis-Aligned Coordinate Screening (`axis_aligned_archive_dis`)**:
   - *Mechanism & Contrast*: Direct transfer copies source tilting parameters to the target (collapses under polarity flips and support shifts); axis-aligned screening (`v2` micro-probe) fails whenever the physical failure subspace is dense/non-axis-aligned (e.g., standard-Cholesky KF49 long-short spreads: `1.23×` vs our rotation-invariant `5.56×+`; IEEE 118-bus cascade eigenvectors have `L1/L2 ~ 6.5–7.7`). **Both included as mandatory ablations/baselines.**

---

## 2. Competing Methodological Candidates (Head-to-Head on Same Dev Split)

We pre-register **3 distinct candidate subspace/proposal designs** (plus ablations) evaluated on identical CRN streams and budgets $B \in \{128, 256, 512\}$:
- **Candidate M1 (Primary — `AS-DIS-Spectral`)**: Pooled rotation-, sign-, & scale-invariant tail second-moment operator $\bar{\Delta} = \frac{1}{M}\sum_{m=1}^M (\mathbb{E}_m[Z Z^\top \mid L_m > q_{1-q_0}] - I_d)$, automatic Marchenko–Pastur rank $\hat{k}$ (`evals > MP_edge`), multi-mode antipodal Gaussian mixture inside $\mathrm{span}(\hat{U})$ (`comp_scale >= 1.0`, defensive $\alpha = 0.10$), paired-antithetic 1-bit sign & abstention gate ($n_0 = 16$ calls = 8 antithetic pairs), and 1-feature cross-fitted control variate $(W - 1)$.
- **Candidate M2 (Squared-Excess / Two-Sided Spectral — `AS-DIS-SqSpectral`)**: Replace $\bar{\Delta}$ with PSD squared-excess pooling $\bar{M} = \frac{1}{M}\sum_{m=1}^M \Delta_m^2$ (also captures variance-contraction failure modes where $\lambda(\Delta_m) < 0$), keeping Stages 2–3 identical.
- **Candidate M3 (Zero-Pilot Symmetric Antipodal — `AS-DIS-Sym0`)**: Same $\hat{U}$ and multi-mode mixture, but skip the $n_0 = 16$ pilot and sample symmetrically from $\frac{1}{2}q_+ + \frac{1}{2}q_-$ (expected to win at ultra-tiny $B = 128$ on aligned tasks, but suffer on adversarial shift — cleanly quantifying the exact value of the 1-bit abstention gate!).
- **Mandatory Ablations**: (a) `axis_aligned_archive_dis` (coordinate screening vs rotated $\hat{U}$), (b) `unimodal_archive_dis` (single Gaussian vs multi-mode mixture), (c) `as_dis_no_cv` (without cross-fitted $W-1$).

---

## 3. Theoretical Blueprint (3 Core *Operations Research* Theorems)

1. **Theorem 1 (Exact Finite-Sample Unbiasedness, Bounded Relative Error & Defensive Variance Guarantee)**:
   For ANY archive-learned orthonormal basis $\hat{U} \in \mathbb{R}^{d \times k}$, ANY finite mode set $\{c_j\}_{j=1}^J \subset \mathbb{R}^k$, component scale $\sigma_c \ge 1$, defensive weight $\alpha \in (0,1)$, and independent Stage-1 gate decision $s \in \{-1, 0, +1\}$, the Stage-2 estimator $\hat{p}_{\mathrm{AS\text{-}DIS}}$ and its cross-fitted control-variate refinement $\hat{p}_{\mathrm{AS\text{-}DIS\text{-}CV}}$ are **strictly unbiased** ($\mathbb{E}[\hat{p}] \equiv p$ for all $d, B$, regardless of archive error or structural shift), satisfy the uniform bounded-likelihood-ratio bound $W(Z) \le 1/\alpha$, and achieve $\mathrm{Var}(\hat{p}) \le \frac{1}{\alpha}\mathrm{Var}(\hat{p}_{\mathrm{MC}})$ globally while preserving exact zero complement-dimension overhead ($W(Z)$ depends only on $\hat{U}^\top Z$).
2. **Theorem 2 (Exact Group Invariance & Non-Asymptotic Multi-Task Tail Subspace Recovery)**:
   Prove that $\bar{\Delta}$ and $\bar{M}$ are **strictly invariant** to arbitrary per-task sign flips ($L_m(z) \mapsto L_m(-z)$) and strictly monotone loss rescalings ($L_m \mapsto \psi_m \circ L_m$), and **strictly $O(d)$-equivariant** under arbitrary orthogonal rotations / Cholesky reorderings ($Z \mapsto Q Z \implies \hat{U} \mapsto Q\hat{U}$). Under a spiked multi-task tail covariance model with signal eigengap $\delta_k > 0$, establish a finite-sample Davis–Kahan / matrix-Bernstein subspace error bound $\|\sin\Theta(\hat{U}, U^*)\|_2 = \tilde{O}\!\big(\frac{\sqrt{d/(M N_{\text{tail}})} + d/(M N_{\text{tail}})}{\delta_k}\big)$ showing $1/\sqrt{M}$ cross-task pooling gain and proving Marchenko–Pastur threshold consistency for $\hat{k}$.
3. **Theorem 3 (Multi-Mode Exponential Efficiency & Minimax Negative-Transfer Safety of the 1-Bit Abstention Gate)**:
   For a union of $J$ disjoint or overlapping rare-event cones inside $\mathrm{span}(U^*)$ with dominating points $\{c_j^*\}$, prove that unimodal tilting suffers exponential variance inflation relative to the Sadowsky–Bucklew rate whereas the $J$-mode antipodal mixture achieves asymptotic logarithmic efficiency up to $\log(2J/(1-\alpha))$. Furthermore, prove finite-sample Type-I / Type-II error bounds for the $n_0$-sample 1-bit abstention gate: under an orthogonal/adversarial shift ($\hat{U}^\top U_{\text{target}} = 0$), the gate abstains with probability $\ge 1 - \beta(n_0, p)$, bounding total MSE ratio vs crude MC by $\frac{B}{B - n_0} + O(\beta / \alpha)$.

---

## 4. Concrete Falsification & Promotion Criteria (Pre-Registered)

A method advances from Dev to Sealed Confirmation ONLY if ALL 5 criteria pass on the SAME frozen `HEAD` dev split across all 3 domains (`IEEE-118`, `Unpermuted KF49`, `Rotated Supply-80`) at $B = 256$ (with full curves reported for $B \in \{128, 256, 512\}$):
1. **Strict Unbiasedness**: Rare-event $|\mathrm{BiasZ}| < 3.0$ across all domains and budgets; $\mathrm{CVaR}_{0.99}$ absolute bias $\le \max(3\,\mathrm{SE},\, |\mathrm{Bias}_{\mathrm{MC}}|)$.
2. **Substantial Variance Reduction Over EVERY Baseline**: At $B = 256$, VRF $\ge 5\times$ vs `crude_mc` AND $\ge 3\times$ vs **best baseline** (across `crude_mc`, `cold_full_ce_is`, `cold_subspace_ce_is`, `deo_murthy_ssis`, `naive_warm_is`, `zerosim_proxy_is`, AND `axis_aligned_archive_dis` on rotated/unconstructed domains!) on BOTH rare-event probability and $\mathrm{CVaR}_{0.99}$.
3. **Rotation-Invariance Ablation Win**: `AS-DIS-Spectral` beats `axis_aligned_archive_dis` by $\ge 2\times$ VRF on non-axis-aligned unconstructed domains (`IEEE-118` and `Unpermuted KF49`).
4. **Downstream OR Decision Win (R&S)**: Lower mean $\mathrm{CVaR}_{0.99}$ regret (by $\ge 1.5\times$) AND higher exact PCS than EVERY baseline on both `IEEE-118` reserve-allocation R&S and `Rotated Supply-80` mitigation R&S.
5. **Adversarial Structural-Shift Safety**: Under 100% disjoint topology/sector shifts (e.g., IEEE-118 N-2 corridor outage / orthogonal KF49 book / disjoint supply corridors), abstention rate $\ge 90\%$ and `MSE / MSE_MC <= 1.25` (tightened from `1.35` via $n_0 = 16$!) on BOTH rare-event and $\mathrm{CVaR}_{0.99}$ at $B \in \{256, 512\}$.

---

## 5. Milestones & Compute Execution Plan
- **Phase 0 (Current)**: Validate organic IEEE-118 & Unpermuted KF49 physics -> draft Pre-Registered Plan -> commit & push `paper8/archive-subspace-is` -> stress-test plan on **ChatGPT Web `6.3 Astra Pro` (max)** (`ArchiveSubspaceIS-code-gpt`).
- **Phase 1 (Build + Fast Verification)**: Neon Harness -> parallel Codex `gpt-6.3-astra @ ultra` build of `ArchiveSubspaceIS/src/archive_subspace_is/` (fast vectorized IEEE-118 cascade + Unpermuted KF49 + Rotated Supply-80 + M1/M2/M3 + all 6 baselines including `deo_murthy_ssis` & `cold_subspace_ce_is`) + unit/invariance tests + `read-only` Codex forensic audit.
- **Phase 2 (Dev Cluster Sweep on `node001–node006`)**: Full 40-replay paired dev sweep via `scheduleurm` (`vram=0`, `OMP/MKL/OPENBLAS=1`) -> Plan-Fidelity Gate -> `6.3 Astra Pro` milestone analysis.
- **Phase 3 (Sealed Confirmation)**: Single frozen-`HEAD` evaluation on sealed `2018–2025` KF49 & sealed `PGLib IEEE-300` -> Dual-Model Convergence -> handoff to `paper-writing-relay` for *Operations Research* manuscript drafting.
