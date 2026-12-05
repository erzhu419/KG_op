# Paper 3 (`KG_op`) — Sequential High-Advantage Research Program (`Candidate 2 -> 1 -> 3`)

- **Workspace**: `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program`
- **Hard Isolation Boundaries (ZERO TOUCH)**:
  - Paper 1 (`../SC-OLH-KG/`, `../OR_Submission_GP_FTA_Final_20261120/`): **FROZEN**
  - Paper 2 (`../Bidirectional_Meta_Pruner/`): **FROZEN**
  - Archived Paper 3 v1/v2 (`../Latent_Stalactite_BO/`): **FROZEN** (`STAGE_P_KILL_DO_NOT_PROMOTE_PHASE1`)
  - Archived Paper 3 Candidate 2 (`candidate2_causal_blanket/`): **FROZEN / ARCHIVED** (`KILL_C2_ADVANCE_C1`, branch `paper3/causal-blanket-fnbo`)
- **Compute Policy (`AGENTS.md`)**: All multi-seed experiments run strictly on `node001–node006` via `scheduleurm` `submit-cpu-batch` (`vram=0`, single-threaded `OMP/OPENBLAS/MKL/NUMEXPR=1`, live free physical cores only).
- **Mandatory Anti-Artifact Guardrails (Learned from `Latent_Stalactite_BO` & `Candidate 2` Kill)**:
  1. **Zero upfront sunk-cost tax** (`c_upfront = 0`).
  2. **Method-independent stochastic operational simulators** + **explicit Midpoint/Nominal Sanity Gate** (verify $x = 0.5\mathbf{1}$, corners, and domain nominal policies BEFORE building optimizers — never allow a trivial reference policy to beat BO!).
  3. **Raw objective & constraint reporting** (no clipped/misleading reference ceilings that hide true headroom).
  4. **Brutal fairness controls** at identical total simulation compute budget $C_{\mathrm{tot}}$.
  5. **Assumption-matched, airtight theory** (genuine stochastic observation law; exact martingale/CS theorems without unproved regret leaps).

---

## Completed / Archived Stage: Candidate 2 (`Safe-CB-FNSCBO`) — **KILLED (`KILL_C2_ADVANCE_C1`)**
- Completed 60-shard cluster probe (`c2_qual_v1`, `t229893–t229898`, `01772f31f603` -> `1f7c9dc6a352`).
- Dual-verified kill (`C2_QUAL_FAIL_ADVANCE_CANDIDATE_1` + ChatGPT Web `6 Pro` Max `KILL_C2_ADVANCE_C1`): center-point artifact ($x=0.5\mathbf{1}$ beat all arms on R1/R2), zero shield value over `Naive-FN-SCBO`, `Traffic/R3` non-inferiority failure, and unsupported Theorem 1/3 claims. Archived cleanly on `paper3/causal-blanket-fnbo`.

---

## Active Stage: Candidate 1 — Anytime-Valid CRN-Envelope Progressive-Fidelity Stochastic Constrained BO (`ECPF-SCBO`)

- **Directory**: `Paper3_Research_Program/candidate1_progressive_fidelity/`
- **Dedicated Branch**: `paper3/ecpf-progressive-bo`
- **Strict Portfolio Non-Overlap vs Paper 1 (`SC-OLH-KG`)**:
  - Paper 1 (`SC-OLH-KG`): 12D single-fidelity Bernoulli **chance-constrained** simulation optimization (`CA-TS`, multi-slot `Cascade KG`, fixed post-search binomial audit).
  - **Paper 3 Candidate 1 (`ECPF-SCBO`)**: High-dimensional ($d = 20\text{–}50$) **continuous heavy-tailed / risk-constrained (expectation + CVaR / multi-constraint) SAA simulation optimization** with **within-evaluation sequential optional stopping** using **anytime-valid Empirical-Bernstein / Betting Confidence Sequences** over **Common Random Numbers (CRN) paired differences** + **heteroscedastic GP fusion**, under a strict **equal total scenario-replication budget $C_{\mathrm{tot}}$**!
- **Core Hypothesis**:
  > When a full-fidelity SAA simulation requires $R = 512$ stochastic scenarios per evaluation (total budget $C_{\mathrm{tot}} = 50 \times R = 25{,}600$ scenario evaluations), evaluating candidates **progressively** across nested scenario ladders $r \in \{16, 32, 64, 128, 256, 512\}$ with **anytime-valid distribution-free confidence sequences** (Empirical-Bernstein / Betting CS):
  > 1. **Certified Infeasibility Elimination**: Immediately prunes candidates when $\mathrm{LCB}_{r,\delta}(g_j(x)) > 0$ (saving up to $97\%$ of $R$ with rigorous $\le \delta$ false-elimination probability).
  > 2. **Certified CRN Paired-Difference Suboptimality Elimination**: Immediately prunes candidates when the CRN-paired difference against the certified incumbent satisfies $\mathrm{UCB}_{r,\delta}(F(x,\xi) - F(x^{\mathrm{inc}},\xi)) < 0$ (exploiting massive CRN variance reduction!).
  > 3. **Certified Incumbent Promotion & Zero-Waste Heteroscedastic GP Fusion**: Only surviving contenders receive deeper replications $r \to R$ to earn certified feasibility ($\mathrm{UCB}_{r,\delta}(g_j) \le 0$) and promotion, while ALL partial evaluations $(x_t, \hat{\mu}_{r_t}, \hat{s}^2_{r_t}/r_t)$ train a heteroscedastic `SAAS-SCBO` surrogate!
  > This delivers **simultaneous superiority** over:
  > - **`Full-R SAAS-SCBO`** (fixed $R=512$, only 50 evaluations — wastes 90%+ of budget on bad/infeasible candidates),
  > - **`Fixed-Low-r + Top-k Verify`** (critical fairness control! Runs cheap $r_0=32$ `SAAS-SCBO` then verifies top contenders at $R=512$ within identical $C_{\mathrm{tot}}$ — suffers Winner's Curse, false feasibility, and fixed-r misallocation under heterogeneous/heavy-tailed noise!),
  > - **`Uncertified-Progressive-SCBO`** (naive point-estimate / unadjusted fixed-$t$ early stopping — suffers severe false-feasibility / false-elimination collapse!).

- **Qualification Pass Bar (`C1` Dev Probe on `node001–node006`, BEFORE Full Paper Commit)**:
  - **2 Genuine Stochastic Operational Benchmarks** (NOT toy formulas! Real multi-scenario SAA inventory/capacity/network/queueing simulators with **asymmetric/skewed heavy-tailed scenario shocks**, **non-convex risk/service constraints**, **high-D $d = 24\text{–}40$**, and **verified Midpoint & Nominal Sanity Gate**: $x = 0.5\mathbf{1}$ and nominal heuristic MUST NOT dominate or saturate!), each tested across **2 noise/difficulty regimes** (`Regime A: Heavy-Tailed/Heteroscedastic Risk-Tight` & `Regime B: High-Noise/Rare-Disruption Feasibility-Tight`) × **`15` paired dev seeds (`0..14`)** = **`60` shards** (`240` arm runs) on `node001–node006`.
  - **Primary Metric (Unclipped True Out-of-Sample Ground-Truth Performance!)**: Evaluate each arm's **declared recommended incumbent $\hat{x}_T$** on a **fresh held-out $R_{\mathrm{test}} = 10{,}000$ ground-truth scenario set** (measuring exact true feasible utility $f_{\mathrm{true}}(\hat{x}_T)$ if truly feasible else penalty/0, **true feasibility rate**, **false-certification rate $\le \alpha$**, and **anytime true-feasible utility AUC over compute budget $C \in [0, C_{\mathrm{tot}}]$**!).
  - **Hard Qualification Gates (All 4 Must Hold Across Both Domains)**:
    1. **Beat `Full-R SAAS-SCBO`**: Statistically significant gain in **true held-out feasible objective & anytime compute-AUC** (95% paired bootstrap LCB $> 0$, meaningful effect size $\ge +15\%$ gap closure over baseline).
    2. **Beat `Fixed-Low-r + Top-k Verify`** (critical fairness control): Statistically significant win in **true held-out feasible objective / anytime AUC** (95% LCB $> 0$) AND lower false-feasibility / Winner's-Curse waste!
    3. **Beat `Uncertified-Progressive-SCBO`**: Strictly valid empirical **false-certification / false-feasibility rate $\le \alpha$** (where uncertified progressive violates safety cleanly) while matching or beating true feasible objective!
    4. **Pass Midpoint & Nominal Sanity Gate**: Certified `ECPF-SCBO` strictly beats `x=0.5*1` AND domain nominal policy on BOTH domains (95% LCB $> 0$)!
  - If Candidate 1 fails this bar -> cleanly archive and advance to **Candidate 3 (`Streaming Recertification & Switching-Aware Selective Re-Optimization`)**.
