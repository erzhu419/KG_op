# Paper 4 v2 Research Upgrade Plan: `SIVAR-Race` — Scale-Invariant Variance-Archive Guided Adaptive CVaR Elimination on Real High-Dimensional Operational Simulators

> **Status**: Pre-Build Architectural & Experimental Stress-Test Plan (awaiting ChatGPT Web `6.3 Astra Pro` max-effort adversarial review before writing Track 1 / Track 2 code).  
> **Target Venue**: *Operations Research* (Simulation Area, Regular Manuscript, 30-page main-text limit + Electronic Companion).  
> **Downstream Language**: English only.

---

## 1. Provenance, Frozen Baseline Custody & Reusable Code Inventory (Anchor 1)

- **GitHub Repository**: `https://github.com/erzhu419/KG_op`
- **Frozen Paper 4 v1 Baseline (100% Untouched, Permanently Preserved)**:
  - Branch: `paper4/four-meta-priors`
  - Annotated Tag (pushed to `origin`): `paper4-v1-or-ready-20261214` -> commit `62310b4ba4e88292cceeeedd88841d703304b42c`
  - Blind R3 Review Status: `Ready to submit` to *Operations Research* (`MetaPrior_FourPillars/workflow/04_revise/batch_003_r3_final_convergence/attachments/Paper4_R3_Review.md`, 30 main pages + 22 EC pages, 0 warnings, 37/37 deterministic verification checks PASS).
  - **Hard Preservation Rule**: `paper4/four-meta-priors` (`62310b4b`) and its sealed `MMLIB100` confirmation split (78 classes, 390 templates, 25 DAG components, `confirmation_release_ready = false`) remain **permanently untouched**. We will NEVER retune, resplit, or re-open `MMLIB100`.
- **Active Paper 4 v2 Development Branch**:
  - Branch: `paper4/v2-sivar-race` (branched from `paper4-v1-or-ready-20261214` in isolated worktree `/home/erzhu419/.local/state/kg-op/paper4-v2-sivar-race`).
  - **Strict Zero-Overlap Boundary with Sibling Papers in `KG_op`**:
    - **Paper 1 (`SC-OLH-KG`, branch `auto/paper1-or-integration`, `794ddcb4`)**: Certification-aligned search (`CA-TS` + 3-slot `Cascade KG`) on Inventory, Queueing, OPSD Power Grid, and SUMO Traffic. **ZERO code imports and ZERO domain overlap** with Paper 4 v2.
    - **Paper 2 (`Bidirectional_Meta_Pruner`, branch `paper2/or-flagship-upgrade`, `f1773789`)**: Cost of certifying search restrictions in repeated white-box MILP (`HiGHS` / `PySCIPOpt`). **ZERO overlap**.
    - **Paper 3 (`Paper3_Research_Program`, branch `codex/p3-support-recheck-01a2692a`, `14828553`)**: Discrete relaxation / binary line inequality separation on RCPSP/max and CKP. **ZERO overlap**.
- **Existing Reusable & Frozen Code Assets Inside `MetaPrior_FourPillars/`**:
  - `MetaPrior_FourPillars/src/metaprior_var/` (`320e4ad9...c972`, Study 1 synthetic replication & scale-invariant decoder, OAK/Walsh benchmarks, `likelihood.py`, `theory.py`, `archive.py`) — **keep intact and reusable for core math/theory checks**.
  - `MetaPrior_FourPillars/src/metaprior_mmlib/` (`92847d38...43ce`, Study 2 `MMLIB100` dev gate, permanently sealed as our honest $B_t \gg K$ negative operational boundary).
  - `MetaPrior_FourPillars/src/metaprior_study3/` (`cb8a5f34...adbb`, Study 3 acquisition interior & Proposition 4 full-class separation, keep byte-identical).
  - `MetaPrior_FourPillars/docs/theory_proofs_v1.md` and `MetaPrior_FourPillars/paper/main.tex` (Theorems 1–5, Propositions 1–4, Lemma 1, Corollary 1, Remark 1 — all independently verified).
  - **New Additive Packages Planned for v2** (zero modification to frozen v1 producers):
    - `MetaPrior_FourPillars/src/metaprior_sivar/` — core `SIVAR-Race` algorithm (offline scale-invariant variance-support decoder + online menu-confined D-optimal sign/scale calibration + safeguarded shortlist + Stage-2 CRN nonparametric Rockafellar–Uryasev CVaR adaptive elimination) + fair Tier-1 & Tier-2 baselines.
    - `MetaPrior_FourPillars/src/metaprior_ems/` — Benchmark Track 1 (NYC Open Data EMS driven discrete-event ambulance spatial-temporal surge CVaR simulator).
    - `MetaPrior_FourPillars/src/metaprior_hedging/` — Benchmark Track 2 (Kenneth French 49 Industry Portfolios + Fama-French 5 Factors + EIA Energy driven multi-period path-dependent dynamic hedging & margin-liquidation CVaR simulator).

---

## 2. Original Conception, Evolution Arc & Forensic Motivation for v2 (Anchor 2)

1. **Original First-Principles Conception (`markdown/GPT_meta_assumption.md`, July 2026; summarized in `workflow/01_brainstorm/ORIGIN_GENESIS.md`)**:
   - Core thesis: *"Too many degrees of freedom, too few samples"* in high-dimensional stochastic simulation optimization ($d \sim 10^2$, small online budget $B_t$, severe heteroscedastic noise and tail risk). Impose general, identifiable structural inductive biases in $L^2(\nu)$ (orthogonality, cross-environment invariant sparsity, low-order interaction coupling, spectral smoothness) across BOTH mean and heteroscedastic variance to reduce effective dimension.
2. **Paper 4 v1 Achievement & Remaining Limitation (`62310b4b`, Dec 14, 2026)**:
   - Paper 4 v1 rescued the two mathematically survivable structural pillars (**orthogonality + cross-task scale-invariant variance-support sparsity**) into a rigorous *Operations Research* manuscript (*When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty*).
   - **What v1 already proved strongly**:
     - Weak-signal scale-invariant replication depth shrinks by ~42% ($\sqrt{2B/3}$ vs $\sqrt{2B}$), while fixed-signal optimal depth stays bounded (`16.17` at $b=0.25$, `10.26` at $b=0.40$, noncommuting limits); Study 1 achieved `32/32` (`100%`) recovery vs `6/32` (`18.8%`) for unit-scale decoding.
     - Constructive two-sided economic crossover (Theorem 3) and deterministic full-class separation at $(M, L, H, C, \rho) = (48, 128, 64, 224, 0.9)$ (Proposition 4: fixed archive `0.1089` strictly beats EVERY menu-confined direct rule $\ge 0.3309$, while off-menu Paley-224 hypercube probing `0.0386` / `< 0.0546` beats even optimal archive use `> 0.0754`; conversely, the cheaper $M=12$ archive beats even unrestricted probing at $H=64, \rho=0.9$ since $d^\star_{\mathrm{cube}}(80) > 0.135$).
   - **What v1 lacked (PI's Dec 27, 2026 Strategic Requirement)**:
     - Paper 4 v1's ONLY realistic operational study (`MMLIB100`, Study 2) was a decisive **negative result (`0/17` dev checks passed)**: `Primary Archive Transfer` (`2.20140`) trailed `Direct Adaptive Race` (`2.12432`), `Direct SAA` (`2.12940`), `QuantileRegression` (`2.13556`), `DirectESRegression` (`2.14684`), and even the zero-call `NominalSchedule` (`2.16517`).
     - Therefore, the PI explicitly requested: **Keep v1 frozen on its tag as a safe fallback, preserve `MMLIB100` untouched as an honest negative boundary, and evaluate whether Paper 4 can be upgraded into a flagship paper whose MAIN CONCLUSION is a clear, statistically significant, economically sound POSITIVE-RESULT METHOD on real operational benchmarks (testing BOTH Track 1 EMS and Track 2 Multi-Asset/Energy Regime-Switching CVaR).**
3. **Forensic Diagnosis of Why v1's Study 2 (`MMLIB100`) Was Structurally Rigged Against Transfer (5 Root Causes Verified from `mmlib_dev_report.md` & `Paper4_R7_Ruling.md`)**:
   - **Cause 1 — Inverted Budget-to-Menu Ratio ($B_t \gg K$)**: Menu size was only $K = 64$, while total budget was $4{,}096$ calls and even leftover online budget at $H = \infty$ was $B_t \in \{1{,}024, 2{,}560, 3{,}328\}$ (**16–64 direct calls per menu action**!). Whenever $B_t \gg K$, direct online racing can thoroughly evaluate every menu candidate without needing any prior.
   - **Cause 2 — 85.71% Off-Menu Call Waste**: At $r_t = 4$, `Primary Archive Transfer` spent `4,608 / 5,376` (`85.71%`) of summed fitting calls on random schedules from the 2,048-pool rather than on the 64-item decision menu.
   - **Cause 3 — Combinatorial Feature Explosion & Wall-Clock Inversion**: Expanding 100 raw activity modes into `5,049.65` active groups / `19,699.5` pair columns caused **`5.383 s`** of online matrix whitening per decision while the C99 scheduler ran **`50,505` simulations/second** (allowing `TimedRace` to execute `750,909` C99 calls inside the locked `14.879 s` cap!).
   - **Cause 4 — Parametric Gaussian-Multiplier CVaR Misranking (Proposition 3 Trap)**: `MMLIB100` applied heavy-tailed Bernoulli duration spikes $(1 + 1.5 w J)$, where ranking by $\hat\mu(x) + q\exp(\hat g(x)/2)$ violates tail-order monotonicity (literally Paper 4 v1's own Proposition 3 / Tail Reversal).
   - **Cause 5 — Static One-Shot Surrogate vs. Adaptive Elimination**: v1's `Primary` performed a rigid static regression fit rather than using the recovered low-dimensional variance-interaction support to **screen a massive menu ($K \gg B_t$) down to a safeguarded shortlist and finish with nonparametric CRN-CVaR elimination**.

---

## 3. Proposed Upgrade Method: `SIVAR-Race` (Scale-Invariant Variance-Archive Guided Adaptive CVaR Elimination)

We directly operationalize Paper 4's theoretical engine (Theorems 1–5 + Lemma 4) into a clean, fast, shift-safeguarded three-stage algorithm designed specifically for the **$B_t \ll K$ high-dimensional heteroscedastic CVaR** regime:

### Stage 0 — Offline Archive Construction & Scale-Invariant Support Recovery ($A_{\mathrm{off}} = M B_s$)
- Given $M$ historical source tasks/regimes with unknown baseline risk scales $\lambda_s > 0$ and potentially reversing factor/interaction signs $\sigma_s \in \{\pm 1\}$:
  1. Construct a **compact, domain-grounded, $L^2(\nu)$-orthogonalized policy-coupling representation** $\Psi(x) \in \mathbb{R}^p$ ($p \le 80\text{–}120$, combining main structural exposure descriptors + low-order physically meaningful pairwise/factor interaction terms; **strictly avoiding 19,699-column raw-ID blowups**).
  2. Allocate each source task's budget $B_s$ at the **scale-invariant optimal replication depth $r_s^\star$** prescribed by Theorems 1B/1C and Lemma 4's non-Gaussian kurtosis correction ($n_s = B_s / r_s^\star$ sites $\times$ $r_s^\star$ independent replications per site).
  3. Compute per-site unbiased within-site sample variances $S_{si}^2$ and convert to within-task **scale-invariant variance proportions** $p_{si} = S_{si}^2 / \sum_{j=1}^{n_s} S_{sj}^2$ (eliminating arbitrary $\lambda_s$ nuisance scales).
  4. Decode a sparse **cross-task invariant risk-interaction support $\hat S \subset \{1, \dots, p\}$** ($|\hat S| = k_S \ll p$, e.g., $k_S \in [6, 16]$ via scale-invariant log-likelihood / energy aggregation across the $M$ source tasks, invariant to per-task sign flips $\sigma_s \in \{\pm 1\}$) alongside an optional compact low-dimensional mean-coupling subspace $\hat S_\mu$.
  - **Key Computational Property**: All orthogonalization and support screening occurs **100% offline**. The online artifact passed to deployment is tiny ($O(k_S)$ feature indices and basis weights).

### Stage 1 — Online Menu-Confined D-Optimal Calibration & Safeguarded Screening (Budget $B_1 = \alpha_1 B_t$, e.g., $\alpha_1 \in [0.25, 0.35]$)
- A new target task arrives with a large feasible decision menu $\mathcal{M} = \{x_1, \dots, x_K\}$ ($K = 2{,}048$) and tight online budget $B_t \in \{64, 128, 256\} \ll K$.
  1. **Zero Off-Menu Waste**: Evaluate **strictly on $\mathcal{M}$**. Select $n_1$ high-leverage calibration policies $\{x_{(1)}, \dots, x_{(n_1)}\} \subset \mathcal{M}$ maximizing log-determinant (D-optimal / leverage design) on the compressed active support $\Psi_{\hat S}(x)$ (anchored with top zero-call nominal policies), and run $r_1$ paired CRN replications per site ($n_1 r_1 = B_1$, e.g., $n_1 = 16, r_1 = 4$ for $B_t = 256$; $n_1 = 16, r_1 = 2$ for $B_t = 128$).
  2. **Instant Online Sign, Scale & Tail Calibration ($O(K k_S)$ time, $< 20\text{ ms}$ wall clock)**: Fit target-specific regularized mean coefficients $\hat\beta_{\mu}$ and **signed variance/tail-risk coefficients $\hat\beta_{\sigma}$ strictly on the $k_S$-dimensional recovered support $\hat S$** (immediately learning the target task's current scale $\hat\lambda_{\mathrm{tar}}$ and current factor signs $\hat\sigma_{\mathrm{tar}}$ from only $n_1 \approx 16$ menu points!), plus a lightweight cross-fitted asymmetric tail/quantile offset $\hat q_{\mathrm{tar}}$.
  3. **Safeguarded Shortlist Construction**: Rank all $K = 2{,}048$ menu items by predicted target 95%-CVaR in $< 20\text{ ms}$ and form a finalist set $\mathcal{F}$ of size $m = m_{\mathrm{arch}} + m_{\mathrm{safe}}$ (e.g., $m = 16 = 12$ archive-screened top candidates $+ 4$ safeguarded candidates drawn from the zero-call nominal/analytical proxy + diverse exploration anchors).
     - *Why the safeguard matters*: If a target task undergoes total support shift ($\rho = 0$), Stage 2 still receives strong nominal/diverse anchors and cannot suffer catastrophic collapse below nominal.

### Stage 2 — Nonparametric Direct CRN-CVaR Adaptive Elimination (Budget $B_2 = B_t - B_1$)
- Completely abandon parametric Gaussian CVaR multipliers for final selection!
- Run a **2-round nonparametric Rockafellar–Uryasev empirical 95%-CVaR adaptive race** with Common Random Numbers (CRN) exclusively over the $m$ finalists $\mathcal{F}$:
  - Round 2a: Allocate $r_{2a}$ fresh paired CRN scenarios to all $m$ finalists; eliminate down to top $m' = 4$ finalists by empirical 95%-CVaR.
  - Round 2b: Allocate remaining $r_{2b}$ fresh paired CRN scenarios to the $m' = 4$ survivors; return the finalist minimizing empirical 95%-CVaR on the fresh Round-2b (or pooled Stage-2) CRN panel (exact fresh-vs-pooled choice to be pre-registered before Phase-0!).
- **Theoretical Bridge Question (Target New Theorem for v2)**:
  - Under the Paper 4 v1 model (or a sparse heteroscedastic tail extension), can we prove a crisp **End-to-End `SIVAR-Race` Finite-Budget Regret / Top-$m$ Retention Bound** decomposed into three transparent terms:
    $$\mathbb{E}[\mathrm{Regret}(\text{SIVAR-Race})] \le \underbrace{\Delta_{\max} P_e(M, B_s, r_s)}_{\text{Thm 1C offline support miss}} + \underbrace{\Delta_{\max} P_{\mathrm{screen}}(n_1, r_1, k_S)}_{\text{Stage-1 sign/scale calibration miss}} + \underbrace{R_{\mathrm{race}}(m, B_2)}_{\text{Stage-2 CRN-CVaR elimination error}},$$
    contrasted cleanly against the $B_t \ll K$ direct-racing floor $\Omega\big(\Delta (1 - B_t / K)_+\big)$?

---

## 3B. Integrating "Recursive Meta-Prior Synthesis" (Hegel Dialectical Loop) Into Paper 4 v2

A core strategic question raised by the PI (2026-12-14 & 2026-12-27) is whether Paper 4 v2 should **also integrate Recursive Meta-Prior Synthesis** (inspired by our sibling repository **Hegel Machine**, `https://github.com/erzhu419/Assumption-Agent`, branch `codex/hegel-cognitive-mainline`, commit `de4a7f672`, where a dialectical thesis–antithesis–synthesis agent iteratively proposes structural hypotheses, falsifies them against immutable sandbox probe receipts, withdraws falsified decompositions via counterexample-driven pruning, and synthesizes repaired structures).

**Why this directly addresses the root limitation of static meta-priors**:
- Paper 4 v1 assumed a **single static hand-fixed structural dictionary** (Walsh pairs in Study 1/3; raw categorical pairs in `MMLIB100`). Real operational simulators exhibit heterogeneous risk mechanisms: pairwise mutual-aid spillover in EMS, congestion/margin-call threshold hinges in queues and dynamic hedging, graph/node symmetries in networks, and skewed tail jumps. No single fixed dictionary fits every operational domain (No Free Lunch).
- Integrating **Economically Gated Recursive Meta-Prior Synthesis** turns Paper 4 v2 from "testing one fixed prior family" into a **general, self-falsifying structural prior discovery & acquisition framework**:
  1. **Thesis ($\mathcal{H}_t$)**: Given current orthogonalized structural basis $\Psi^{(t)}(x)$ (starting from $\mathcal{H}_0$ = domain nominal / main effects), fit the scale-invariant variance-proportion decoder on the **Archive-Build split** ($M_{\mathrm{build}}$ historical tasks, e.g., $2/3$ of archive tasks) at optimal depth $r_s^\star$.
  2. **Antithesis (Counterexample Attribution & Economic Falsification Gate on Disjoint Archive-Gate Split)**: Evaluate $\mathcal{H}_t$ strictly out-of-task on the held-out **Archive-Gate split** ($M_{\mathrm{gate}} = M - M_{\mathrm{build}}$ historical tasks, ZERO leakage into Dev or Confirmation target tasks!). Identify the **worst residual-misranking counterexample strata** (tasks/policies with the largest unexplained heteroscedastic variance or CVaR rank error) and test whether $\mathcal{H}_t$ clears a finite-sample sequential economic improvement threshold $\eta_t$ (with explicit alpha-spending / multiple-testing penalty over bounded recursion depth $t \le T_{\max} = 3$) against both $\mathcal{H}_{t-1}$ and the direct-simulation benchmark!
  3. **Synthesis ($\mathcal{H}_{t+1}$ — Guided Expansion + Counterexample-Driven Pruning)**:
     - **Withdraw/Prune** inactive or harmful components from $\mathcal{H}_t$ whose out-of-task variance-proportion signal fails stability checks (mirroring Hegel's counterexample-driven withdrawal);
     - **Expand** $\Psi^{(t)}$ by adding the candidate structural family from a bounded operator library that maximizes residual counterexample explanation, orthogonalized against $\Psi^{(t)}$ via Gram–Schmidt in $L^2(\nu)$:
       - *Operator 1 (Orthogonal Pairwise Coupling)*: $L^2(\nu)$-orthogonal products $\phi_i \otimes \phi_j$ (captures mutual-aid spillover / cross-sector correlation);
       - *Operator 2 (Bottleneck / Threshold Hinge)*: Piecewise hinges $\max(0, \phi_i - \tau_q)$ and congestion/drawdown-trigger interactions (captures queueing saturation, margin-call cliffs, and `max-plus` bottlenecks);
       - *Operator 3 (Symmetry / Graph-Cluster Pooling)*: Permutation- or graph-Laplacian-invariant cluster aggregates (collapses symmetric zone/sector redundancy);
       - *Operator 4 (Asymmetric Downside / Tail-Split Basis)*: Signed split $\phi_i^+, \phi_i^-$ capturing skewed/heavy-tailed variance asymmetries (directly addressing Proposition 3 tail reversals).
  4. **Economic Abstention / Stop Rule**: Halt at $t \le T_{\max} = 3$ or when $\mathcal{H}_{t+1}$ fails the out-of-task Archive-Gate improvement threshold; if even the best synthesized meta-prior $\hat\Psi^\star$ fails to beat `Direct Adaptive Race` on Archive-Gate, **abstain and route the buyer to Direct Racing** (automatically unifying `MMLIB100` as a verified gate-abstention case!).

### Two Competing Realizations of Recursive Meta-Prior (Requested for `6.3 Astra Pro` Adjudication)

| Realization | Proposal Mechanism | Scientific & *Operations Research* Tradeoff |
|---|---|---|
| **Variant R1 — Pure Deterministic Typed-Grammar Recursive Meta-Prior (`Recursive-SIVAR-Race`)** | Deterministic residual-guided search over the 4-operator typed OR grammar above (strictly on Archive-Build/Archive-Gate split, $T_{\max}=3$, 0 LLM calls, milliseconds offline). | **100% reproducible, zero LLM leakage/cost controversy, mathematically clean for selective-inference/alpha-spending regret bounds**, natively fits *Operations Research* (Simulation Area) standards. |
| **Variant R2 — Hybrid Hegel-Machine LLM Symbolic Proposer + `SIVAR-Race` Economic Verifier** | Invokes `erzhu419/Assumption-Agent`'s sandboxed dialectical LLM proposer offline to synthesize open-ended Python feature expressions $\psi_k(x)$ from domain descriptions + Archive-Build residual counterexamples, strictly gated by the immutable Archive-Gate economic verifier (billing both LLM tokens and offline simulation calls). | Higher expressive generality beyond the 4 hand-defined operators, **BUT** introduces LLM reproducibility/leakage scrutiny, billed token accounting, and potential scope bloat vs OR's 30-page limit (may belong in a dedicated Paper 5 rather than inside Paper 4 v2). |

**Additional Ablation Added to Tier-2 Matrix**: `Static-Basis SIVAR-Race` ($T=0$, fixed initial dictionary without recursive synthesis/pruning) vs. `Recursive-SIVAR-Race` ($T \le 3$) — ensuring the recursive loop ITSELF must earn a statistically measurable net gain over a single static basis (ablation-pruning rule: if recursion does not strictly outperform static `SIVAR-Race` on Dev CVaR, prune recursion cleanly!).

---

## 4. Dual Real-World Public Operational Benchmarks — Track 1 + Track 2 (Anchor 3)

Both tracks are designed from first principles to be **100% authentic, non-convex, path-dependent simulation optimization problems driven by verified public real-world data**, with **0% overlap** with Papers 1–3, **strict chronological out-of-time splits**, and **$K = 2{,}048 \gg B_t \in \{64, 128, 256\}$**.

### Track 1 — Urban EMS / Ambulance Spatial-Temporal Surge CVaR Deployment (`src/metaprior_ems/`)
- **Verified Public Data & Benchmark Anchors**:
  1. **NYC Open Data — EMS Incident Dispatch Data**: `https://data.cityofnewyork.us/Public-Safety/EMS-Incident-Dispatch-Data/76xm-jjuj` (official public multi-million-row NYC emergency dispatch log containing incident creation timestamps, dispatch areas/boroughs/zip codes, initial severity/call-type codes, dispatch/travel/scene response durations). We will pull filtered multi-year chronological slices via the official Socrata CSV API directly onto the compute cluster (`node001-node006`) and pin exact query parameters + SHA-256 checksums.
  2. **SimOpt Ambulance (`AMB`) Reference Architecture**: `https://github.com/simopt-admin/simopt` (docs: `https://simopt.readthedocs.io/`), extended from a 2D toy square to a realistic multi-zone urban dispatch network calibrated to NYC EMS call-arrival, travel-time, and hospital-turnaround empirical distributions.
- **Discrete-Event Simulator Physics (Genuinely Non-Convex, Zero Closed-Form CVaR)**:
  - $Z = 20\text{–}30$ urban dispatch zones connected by an empirical zone-to-zone travel-time matrix + mutual-aid spillover graph; fleet of $U$ ambulances stationed across base zones + dynamic cross-zone dispatch/preemption thresholds for high-priority vs standard calls + stochastic hospital drop-off/turnaround queues.
  - **Decision Menu $\mathcal{M}$ ($K = 2{,}048$)**: Feasible fleet-allocation + surge-redeployment / priority-reserve policies subject to total fleet budget $U$ and minimum zone coverage constraints, generated outcome-free prior to any simulation.
  - **Objective**: **95%-CVaR of high-priority patient response time** over an 8-hour or 24-hour operational shift (extreme tail risk where mutual-aid queueing saturation creates nonlinear heteroscedastic bursts).
  - **Why Scale Uncertainty ($\lambda_s$) & Polarity/Directional Shifts Occur Natively**: Across historical shifts/days (weekdays vs weekends, summer heatwaves vs winter storms, holiday surges), overall call-arrival intensity scales by $2\times\text{–}4\times$ ($\lambda_s$), while cross-corridor spatial demand balance (e.g., Manhattan business-day peak vs outer-borough evening/weekend surge) shifts and reverses direction — yet the **mutual-aid bottleneck corridors** (pairwise zone-coupling support $S$) persist across shifts!
  - **Compact Policy-Coupling Representation $\Psi(x)$ ($p \approx 60\text{–}100$, outcome-free)**: Per-zone coverage ratios, spatial-graph Laplacian / corridor slack interactions (adjacent zone coverage products $x_i x_j$ along mutual-aid edges), priority-reserve shares, and nominal deterministic travel-time metrics — orthogonalized offline on the menu.
  - **Strict Chronological Split (Zero Leakage)**:
    - Archive Source Regimes: e.g., 2021–2022 shift blocks ($M \in \{24, 48\}$ distinct historical shift regimes).
    - Dev Target Shifts (Phase-0 & architecture lock): 2023 disjoint surge shifts ($40\text{–}60$ target shifts).
    - Strictly Sealed Confirmation Target Shifts: 2024 disjoint surge shifts ($80\text{–}120$ target shifts, untouched until Phase-0 Go/No-Go sign-off).

### Track 2 — Multi-Period Path-Dependent Dynamic Hedging & Execution CVaR under Regime-Switching Volatility (`src/metaprior_hedging/`)
- **Verified Public Data Anchors**:
  1. **Kenneth R. French Data Library — 49 Industry Portfolios [Daily]**: `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html` — direct static archive `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip` (1926–2026 daily returns, ~26,000+ trading days, ~1 MB ZIP, zero API keys, universally reproducible).
  2. **Fama-French 5 Factors [Daily]**: `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip` (market, size, value, profitability, investment daily factors).
  3. **EIA Public Daily Energy Spot Prices** (optional energy commodity cross-hedging supplement): `https://www.eia.gov/petroleum/data.php#prices` (`https://www.eia.gov/opendata/`).
- **Why This Is a Genuine Non-Convex Simulation Optimization Problem (NO Convex QP/LP Shortcut)**:
  - **CRITICAL DESIGN GUARD**: A static single-period portfolio CVaR problem over 49 assets would be solvable by Rockafellar–Uryasev LP, making simulation optimization pointless. Therefore, Track 2 simulates a **multi-period ($T = 60$ trading days) path-dependent dynamic hedging & rebalancing policy** with:
    1. **No-trade rebalancing bands** (fixed + proportional market-impact / quadratic slippage costs);
    2. **Path-dependent margin-call / drawdown de-leveraging triggers** (forced fire-sale liquidation penalties when rolling drawdown breaches a policy-specified trigger);
    3. **Non-linear option/collar or dynamic stop-loss hedging legs** over sector clusters (e.g., 12–16 major industry/energy clusters aggregated from the 49 Kenneth French industries).
  - Stochastic paths for each target regime are generated via **stationary block bootstrap (Politis–Romano)** / empirical regime-conditioned return resampling from that chronological regime's real daily returns (preserving real fat tails, volatility clustering, and cross-sector tail co-movement!).
  - **Decision Menu $\mathcal{M}$ ($K = 2{,}048$)**: Feasible discrete parameterized dynamic hedging / rebalancing-band / margin-buffer / sector-hedge policies.
  - **Objective**: **95%-CVaR of 60-day cumulative terminal loss / max-drawdown-adjusted shortfall** under black-box paid-call evaluation ($B_t \in \{64, 128, 256\} \ll K$).
  - **Why Scale Uncertainty ($\lambda_s$) & Sign Reversals ($\sigma_s \in \{\pm 1\}$) Are 100% Native to Real Markets**:
    - Across chronological market regimes (1990–2025), aggregate market volatility scales by **$3\times\text{–}6\times$** (calm regimes vs 2008 GFC vs 2020 COVID vs 2022 inflation shock), AND cross-factor/cross-sector interaction signs genuinely **reverse** (e.g., Energy vs Tech/Growth, Utilities/Defensive vs Rate-Sensitive sectors flip correlation sign between 2015 oil collapse, 2020 COVID crash, and 2022 inflation/rate-hike shock!).
    - Yet the **sparse interacting risk channels** (which policy-exposure pairs drive extreme liquidation-cascade variance) persist across regimes!
  - **Strict Chronological Walk-Forward Split (Zero Lookahead)**:
    - Archive Source Regimes: 1990–2010 rolling/non-overlapping historical market regimes ($M \in \{24, 48\}$).
    - Dev Target Regimes (Phase-0): 2011–2017 non-overlapping target regimes ($24\text{–}32$ regimes).
    - Strictly Sealed Confirmation Target Regimes: 2018–2025 non-overlapping target regimes ($24\text{–}32$ regimes, including 2020 COVID and 2022 rate-hike correlation reversal — never touched until Phase-0 passes).

---

## 5. Prior-Work & Competitor Matrix — Concrete Contrasts (Anchor 4, Zero Bare Name-Drops)

Every named baseline below has a verified publication reference and a concrete mechanistic contrast against `SIVAR-Race`:

1. **Hvarfner, Hellsten & Nardi (ICML 2024) — VanillaBO with Dimension-Scaled Priors (DSP)** (`https://arxiv.org/abs/2402.02229`): Scales GP log-normal lengthscale prior medians by $\sqrt{d}$, achieving SOTA on single-task homoscedastic/noiseless high-D BO. *Limitation vs `SIVAR-Race`*: Starts cold on every target task (no cross-task archive variance-support transfer), does not optimize offline replication depth under unknown scales/sign flips, and degrades under extreme noisy 95%-CVaR with tiny online budgets $B_t \in [64, 256]$.
2. **Lu, Boukouvalas & Hensman (ICML 2022) — Orthogonal Additive Kernels (OAK)** (`https://proceedings.mlr.press/v162/lu22b.html`) & **Agrawal & Broderick (JMLR 2023) — SKIM-FA** (`https://jmlr.org/papers/v24/22-0373.html`): Impose $L^2(\nu)$ orthogonality and linear-time sparse nonlinear interaction discovery inside single-task GP kernels. *Limitation vs `SIVAR-Race`*: Address single-task regression/BO without multi-task scale-invariant variance-proportion decoding, replication-depth design, sign-reversal calibration, or nonparametric Stage-2 CVaR elimination. We include **Cold OAK / SKIM-FA-CVaR** on the exact same feature space $\Psi(x)$ as a direct online baseline.
3. **Hong & Jiang (APJOR 2019)** (`https://doi.org/10.1142/S0217595919400153`), **Liu et al. (IISE Trans. 2022)** (`https://doi.org/10.1080/24725854.2021.2018739`), & **Keslin et al. (Operations Research 2025)** (`https://doi.org/10.1287/opre.2023.0378`): Establish the Offline-Simulation-Online-Application (OSOA) and Contextual Ranking & Selection paradigms combining offline metamodels with online selection. *Limitation vs `SIVAR-Race`*: Assume consistent contextual response surfaces without per-task nuisance scale shifts or sign-reversing variance interactions, do not derive weak- vs fixed-signal replication-depth optima, and do not price advance vs delayed archive break-even horizons against direct online racing.
4. **Makarova et al. (NeurIPS 2021) — RAHBO** & **Che et al. (RLC 2026) — ERAHBO** (`https://arxiv.org/abs/2607.26680`): Risk-averse heteroscedastic BO with adaptive re-sampling (`ERAHBO`) to allocate replications efficiently within a single stochastic task. *Limitation vs `SIVAR-Race`*: Purely cold-start single-task methods optimizing mean-variance trade-offs rather than cross-task archive-assisted nonparametric 95%-CVaR on large discrete menus $K \gg B_t$. We include an `ERAHBO`-style adaptive re-sampling control on $\Psi(x)$.
5. **Wang et al. (JMLR 2024) — HyperBO** (`https://www.jmlr.org/papers/v25/23-0269.html`) & **Feurer et al. (AutoML 2018) — RGPE**: Meta-learn GP priors or ranking-weighted GP ensembles from historical tasks. *Limitation vs `SIVAR-Race`*: Transfer signed mean/covariance similarity directly across tasks, causing severe negative transfer when target scales drift or cross-factor interaction signs flip. We include a **Signed/Mean-Pooling Transfer Archive** control to test this directly.
6. **Binois et al. (JCGS 2018; Technometrics 2019)** (`https://doi.org/10.1080/10618600.2018.1458625`, `https://doi.org/10.1080/00401706.2018.1469433`) & **Sun, Apley & Staum (Operations Research 2011)** (`https://doi.org/10.1287/opre.1110.0932`): Optimal replication vs exploration for single-task heteroscedastic GP / nested variance estimation. *Limitation vs `SIVAR-Race`*: Do not treat multi-task scale-invariant variance-support discovery or archive-to-online economic tradeoffs.
7. **He, Tan & Zhou (JRSS-B 2023)** (`https://doi.org/10.1093/jrsssb/qkad063`) & **Rockafellar & Uryasev (2000)** (`https://doi.org/10.21314/JOR.2000.038`): High-dimensional expected-shortfall regression and empirical CVaR minimization. *Role in v2*: Form the backbone of our strongest online direct challengers (`Direct Quantile / ES Regression + Finalist CVaR Race` and `Direct Adaptive CVaR Race`) AND Stage 2 of `SIVAR-Race`.
8. **Agrawal et al. (2023)** (`https://arxiv.org/abs/2306.09048`) & **Yang, Tan & Cheung (UAI 2025)** (`https://proceedings.mlr.press/v286/yang25b.html`): Best-arm identification with (possibly biased) offline data. *Limitation vs `SIVAR-Race`*: Require direct historical observations of the same arm IDs rather than structural feature-coupling variance transfer across large $K=2{,}048$ menus with changing context/regimes.

---

## 6. Three-Tier Evaluation Matrix, Budget Accounting & Pre-Registered Phase-0 Falsification Gates (Anchor 5)

### A. Complete Baseline Matrix (Zero Strawmen — All Controls Receive Identical Menu $\mathcal{M}$ and Outcome-Free Features $\Psi(x)$)

| Tier | Policy Name | Budget & Information Contract | What Winning Against It Proves |
|---|---|---|---|
| **Primary** | **`SIVAR-Race`** | Offline $A_{\mathrm{off}} = M B_s$ at theoretical $r_s^\star$ + Online $B_t$ (Stage-1 menu calibration + Stage-2 CRN-CVaR race + safeguard pool) | Full upgraded Paper 4 v2 method |
| **Tier 1 (Online Direct)** | `Zero-Call Nominal / Analytical Proxy` | $0$ simulation calls (static/deterministic domain proxy on $\Psi(x)$) | Simulation optimization beats zero-call heuristics |
| **Tier 1 (Online Direct)** | `Direct Adaptive CVaR Race` | $C_H$ calls directly on $\mathcal{M}$ (stratified/nominal-seeded subset + CRN 2-stage CVaR elimination) | Beats direct racing under $B_t \ll K$ and finite $H$ |
| **Tier 1 (Online Direct)** | `Direct SAA` | $C_H$ calls uniformly over sampled menu subset | Beats uniform direct Monte Carlo |
| **Tier 1 (Online Direct)** | `Direct Quantile / ES Regression + Race` | $C_H$ calls strictly on $\mathcal{M}$ fitting quantile/ES ridge on the **exact same $\Psi(x)$** + Stage-2 CRN race | Beats cold feature-regression surrogates |
| **Tier 1 (Online Direct)** | `Cold DSP-BO / OAK-CVaR (ERAHBO-style)` | $C_H$ calls on $\mathcal{M}$ using Hvarfner $\sqrt{p}$-scaled / OAK GP with adaptive re-sampling | Beats 2024–2026 SOTA single-task high-D BO |
| **Tier 2 (Naive Archive Ablations)** | `Unit-Scale Archive SIVAR-Race` | Same $A_{\mathrm{off}}, B_t$, but offline decoder assumes $\lambda_s = 1$ | Proves Paper 4's **scale-invariant proportion likelihood** is essential |
| **Tier 2 (Naive Archive Ablations)** | `Signed / Mean-Pooling Archive` (HyperBO/RGPE-style) | Same $A_{\mathrm{off}}, B_t$, transfers raw signed mean/variance directly without sign-invariant support + online sign calibration | Proves **sign-reversal invariance + online sign calibration** beats standard transfer |
| **Tier 2 (Naive Archive Ablations)** | `Misspecified-Depth Archives` ($r_s = 2$ and $r_s = 32$) | Same $A_{\mathrm{off}}, B_t$, wrong replication depth | Proves Paper 4's **Theorems 1–5 replication-depth theory** improves real downstream CVaR |
| **Tier 2 (Naive Archive Ablations)** | `Static v1 Surrogate (No Stage-2 Race)` | Same $A_{\mathrm{off}}, B_t$, picks argmin of Stage-1 parametric surrogate without Stage-2 CRN-CVaR race | Proves **Stage-2 nonparametric CVaR elimination** closes the Proposition 3 tail gap |
| **Tier 2 (Naive Archive Ablations)** | `Unsafeguarded SIVAR-Race` ($m_{\mathrm{safe}}=0$) | Same $A_{\mathrm{off}}, B_t$, zero nominal/diverse safeguard slots | Proves safeguard prevents shift collapse |

### B. Dual Budget Accounting (Matching Paper 4 v1's Exact Economic Rigor!)
1. **Delayed / OSOA Expiring-Capacity Regime**: Offline archive built prior to target shift/regime arrival; all policies receive identical online budget $B_t \in \{64, 128, 256\}$ on $K = 2{,}048$. Report CVaR gain $G = D_K(B_t) - R_{\mathrm{SIVAR}}$ and exact **Payback Horizon** $H_{\mathrm{payback}} = \lceil p_{\mathrm{off}} A_{\mathrm{off}} / G \rceil$.
2. **Advance-Access Amortized Regime**: Direct policies receive $C_H = B_t + \lfloor A_{\mathrm{off}} / H \rfloor$ across $H \in \{1, 4, 16, 64, 256, \infty\}$. Identify empirical **Break-Even Horizon $H^\star$** where `SIVAR-Race` overtakes every Tier-1 direct baseline (expecting direct to win at $H=1$ when $C_1 \gg K$, matching Theorem 3!).
3. **Wall-Clock Parity Check**: Lock a hardware wall-clock cap (95th percentile of `SIVAR-Race` online decision time, targeting $< 50\text{ ms}$ algorithm overhead so simulation time dominates) and compare wall-clock-matched `TimedRace` vs `TimedSIVAR-Race` (directly preventing the `MMLIB100` `5.383 s` whitening failure!).
4. **Paired Unbiased Out-of-Sample Evaluation**: Use Paper 4 v1's dual-panel conservative paired CVaR difference $\delta_{\mathrm{cons}}, \delta_{\mathrm{ord}}$ on independent fresh truth panels ($4{,}096 \times 2$ paths per target shift/regime), clustered by independent chronological blocks/regimes.

### C. Pre-Registered Phase-0 Go/No-Go Falsification Gates (Run on Dev Split ONLY Before Touching Sealed Confirmation Splits!)
On each track's Dev split (independently for Track 1 EMS and Track 2 Hedging):
- **Gate G1 (Tier-1 Direct Dominance)**: Under Delayed OSOA ($B_t = 128, 256$; $K = 2{,}048$) AND Advance Access at $H = 64$, `SIVAR-Race` achieves a statistically significant, practically material CVaR reduction over **EVERY Tier-1 online baseline** (one-sided 95% cluster-robust CI strictly positive, Holm-adjusted $p \le 0.05$, and wins under wall-clock parity!).
- **Gate G2 (Tier-2 Mechanism Attribution)**: `SIVAR-Race` beats `Unit-Scale Archive`, `Signed/Mean-Pooling Archive`, at least both extreme `Misspecified-Depth` controls ($r_s = 2$ and $r_s = 32$), AND `Static v1 Surrogate` on Dev CVaR — verifying that Paper 4's specific scientific machinery drives the win rather than generic warm-starting.
- **Gate G3 (Zero Catastrophic Harm & Honest Boundary)**: Under worst-case shift regimes (and $H=1$), `SIVAR-Race` never collapses catastrophically below nominal, and the empirical $H$-amortization curve exhibits a clean, monotonic crossover consistent with Proposition 2 / Theorem 3.
- **Hard Stop-Loss Policy**:
  - If **BOTH Track 1 and Track 2 pass G1–G3**: Promote to sealed Confirmation splits (potentially retaining the stronger track as Main Study 2A and placing the second track either alongside it or in EC to stay strictly within OR's 30-page limit).
  - If **ONE track passes G1–G3 and the other fails**: Archive the failed track honestly and promote the passing track to sealed Confirmation as Study 2A.
  - If **BOTH tracks fail G1 or G2**: Execute Stop-Loss immediately and submit the already-certified frozen Paper 4 v1 (`paper4-v1-or-ready-20261214`, `62310b4b`) unchanged to *Operations Research*!

---

## 7. Specific Adjudication Questions for ChatGPT Web `6.3 Astra Pro` (Max Effort)

We request a ruthless, constructive, *Operations Research* Area-Editor-level pre-build review addressing six concrete questions before we write a single line of Track 1 / Track 2 code:

1. **Overall Editorial & Paper Architecture**: Assuming `SIVAR-Race` passes G1–G3 on at least one real benchmark (and ideally both), should Paper 4 v2 keep **Theorems 1–5 + Study 1 + Study 3 + preserved `MMLIB100` (Study 2B)** and elevate **`SIVAR-Race` + new real Study 2A** into the flagship positive-result main conclusion — and how do we fit this cleanly within *Operations Research*'s strict **30-page** main-body limit without diluting the already-certified `62310b4b` theoretical core?
2. **New Theoretical Guarantee for `SIVAR-Race`**: What is the sharpest, most publishable finite-budget theorem linking Theorem 1C's offline support recovery error $P_e$, Stage-1 D-optimal on-menu calibration error ($n_1, r_1, k_S$), and Stage-2 CRN-CVaR elimination error ($m, B_2$) — avoiding loose union bounds or unverified Gaussianity assumptions?
3. **Track 1 (NYC EMS Discrete-Event Dispatch CVaR) Stress-Test**: What subtle pitfalls could invalidate Track 1 (e.g., naive nominal proxy beating simulation, weak cross-zone variance interaction, or a feature-seeded `Direct Adaptive Race` beating `SIVAR-Race`)? Recommend exact menu size $K$, shift length, zone count $Z$, compact feature dictionary $\Psi(x)$, and realistic mutual-aid / hospital-queue physics.
4. **Track 2 (Kenneth French 49 Industry + EIA Energy Multi-Period Dynamic Hedging CVaR) Stress-Test**: Verify that multi-period no-trade bands + margin-call liquidation penalties genuinely eliminate analytical/LP shortcuts (making simulation necessary), and critique our chronological split (1990–2010 archive / 2011–2017 dev / 2018–2025 confirmation) and stationary block-bootstrap design for potential temporal leakage or non-stationarity pitfalls.
5. **Toughest Fair Competitor Audit**: Look closely at our Tier-1 & Tier-2 baseline matrix. Is there ANY stronger, smarter online baseline (for instance, a **feature-seeded Direct Adaptive Race** that starts racing from the top-64 Zero-Call Nominal candidates instead of uniform random menu candidates, or **Cross-Fitted ES Regression on $\Psi(x)$ + CRN Race**) that could crush `SIVAR-Race`? If so, explicitly mandate including it in Phase-0 so we cannot fool ourselves!
6. **Phase-0 Budget Grid & Pre-Registration Contract**: Recommend exact concrete values for $(K, M, B_s, r_s\text{-grid}, B_t, \alpha_1, m, m_{\mathrm{safe}}, H\text{-grid})$ and the exact statistical decision rule for G1–G3 on both tracks so we can freeze the Phase-0 protocol before running any cluster experiments on `node001-node006`.
7. **Recursive Meta-Prior Adjudication (Variant R1 vs. Variant R2 vs. Defer to Paper 5)**:
   - Should Paper 4 v2 integrate **Variant R1 (Pure Deterministic Typed-Grammar Recursive Meta-Prior inside `Recursive-SIVAR-Race`, $T_{\max} \le 3$, Archive-Build vs. Archive-Gate split)** right now alongside Track 1 (EMS) + Track 2 (Hedging)?
   - Should **Variant R2 (Hegel-Machine LLM Symbolic Proposer from `erzhu419/Assumption-Agent`)** be included as a secondary exploratory arm inside Paper 4 v2, OR strictly deferred to a separate Paper 5 so Paper 4 v2 remains a pure, airtight *Operations Research* Simulation manuscript?
   - What exact selective-inference / sample-splitting guard is required so `Recursive-SIVAR-Race` ($T_{\max} \le 3$) cannot overfit the offline archive, AND what clean ablation proves recursion adds real value over `Static-Basis SIVAR-Race`?
