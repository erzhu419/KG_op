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
  3. **Direct expected objective & constraint reporting** (no secondary post-hoc reference ceilings that hide true headroom).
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
  > When a full-fidelity SAA simulation requires $R = 1{,}024$ stochastic scenarios per evaluation (total budget $C_{\mathrm{tot}} = 40 \times R = 40{,}960$ scenario evaluations), evaluating candidates **progressively** across nested scenario ladders $r \in \{32, 64, 128, 256, 512, 1024\}$ with **anytime-valid distribution-free confidence sequences** (Hedged-Betting CS):
  > 1. **Certified Infeasibility Elimination**: Immediately prunes candidates when $\mathrm{LCB}_{r,\delta}(g_j(x)) > 0$ (saving up to $96.9\%$ of $R$ with rigorous $\le \delta$ false-elimination probability).
  > 2. **Certified CRN Paired-Difference Suboptimality Elimination**: Immediately prunes candidates when the CRN-paired difference against the certified incumbent (up to bounded screening cap $r_{\mathrm{pair}} = \min(r, 128)$) satisfies $\mathrm{UCB}_{r_{\mathrm{pair}},\delta}(F(x,\xi) - F(x^{\mathrm{inc}},\xi)) < 0$ (exploiting massive CRN variance reduction!).
  > 3. **Certified Incumbent Promotion & Heteroscedastic GP Fusion**: Only surviving contenders (not pruned by Cert A or Cert B, with Cert B taking precedence over promotion) receive deeper replications $r \to R$ to earn certified feasibility ($\mathrm{UCB}_{r,\delta}(g_j) \le 0$) and same-stream CRN-paired promotion, while partial and full evaluations $(x_t, \hat{\mu}_{r_t}, \max(\hat{s}^2_{r_t}/r_t, 10^{-10}))$ train a heteroscedastic `SAAS-SCBO` surrogate (with standardized observation variance capped at `25.0` and a deterministic `256`-point precision-plus-locality training window when $N > 256$)!
  > This delivers **simultaneous certified superiority** (sharing identical `_shared_batch_size(n_obs)` across all 5 arms, identical Berger IUT Betting-CS Certificate C and analytical certification margin $\delta_1(\alpha_{\mathrm{feas}})$ across all 3 certified arms, `0.0` acquisition margin for the 2 uncertified controls, and arm-appropriate empirical vs certified-promotion TR updates) over:
  > - **`Full-R-SAAS-SCBO`** (fixed $R=1024$, empirical feasibility — 40 designs),
  > - **`Certified-Full-R-SAAS-SCBO`** (fixed $R=1024$ with the **exact same Berger IUT Betting-CS Certificate C** — benchmarks progressive early-stopping + CRN pruning against fixed full-$R$ under shared certified acquisition margins and batch schedule!),
  > - **`Certified-Fixed-Low-r-Verify`** (critical fairness control! Runs cheap $r_0=128$ `Het-SAAS-SCBO` for 75% of budget then verifies top-10 contenders at $R=1024$ with the **exact same Berger IUT Betting-CS Certificate C** at Phase-2 audit ranks `1..10` — benchmarks adaptive progressive stopping against two-stage fixed-$r$!),
  > - **`Uncertified-Progressive-SCBO`** (naive unadjusted $z=1.645$ early stopping — exposes severe false-certification collapse!).

- **Qualification Pass Bar (`C1` Dev Probe on `node001–node006`, BEFORE Full Paper Commit)**:
  - **2 Genuine Stochastic Operational Benchmarks** (NOT toy formulas! Real multi-scenario SAA inventory/capacity/network/queueing simulators with **asymmetric/skewed heavy-tailed scenario shocks**, **contract-capped per-scenario payoff $F(x,\omega) = \mathrm{clip}(F_{\mathrm{raw}}(x,\omega), L_F, U_F) \in [-65, 145]$**, **exact Rockafellar-Uryasev CVaR & mean-CVaR expectation constraints**, **high-D $d = 28\text{–}30$**, **`f_infeas_floor = L_F - 1.0 = -66.0`** strictly below every attainable scenario payoff and expected objective, and **verified Midpoint & Nominal Sanity Gate**: $x = 0.5\mathbf{1}$ and nominal heuristic MUST NOT dominate or saturate!), each tested across **2 noise/difficulty regimes** (`RegimeA_HeteroscedasticRiskTight` & `RegimeB_RareDisruptionTight`) × **`15` paired dev seeds (`0..14`)** = **`60` shards** (`300` arm runs across 5 paired arms) on `node001–node006`.
  - **Primary Metric (Held-Out Expected Contract-Capped Payoff — No Secondary Reference Ceiling!)**: Evaluate each arm's **declared recommended incumbent $\hat{x}_T$** on a **fresh held-out $R_{\mathrm{test}} = 10{,}000$ ground-truth scenario set** (measuring exact expected contract-capped payoff $f_{\mathrm{true}}(\hat{x}_T) = \mathbb{E}_{R_{\mathrm{test}}}[F(\hat{x}_T, \omega)]$ without any secondary reference ceiling if truly feasible else `f_infeas_floor = -66.0`, **true feasibility rate**, **trajectory false-certification rate $\le \alpha$**, and **anytime true-feasible compute-AUC over $C \in [0, C_{\mathrm{tot}}]$**!).
  - **Hard Qualification Gates (All 4 Must Hold Across Both Domains — and All 4 Cells for Gate 4)**:
    1. **Beat `Certified-Full-R-SAAS-SCBO` & `Full-R-SAAS-SCBO`**: Statistically significant gain in **anytime true-feasible compute-AUC** (95% paired seed-block bootstrap LCB $> 0$) AND non-inferior/superior final true feasible objective (`mean >= 0.0`)!
    2. **Beat `Certified-Fixed-Low-r-Verify`** (critical certified fairness control): Statistically significant win in **anytime true-feasible compute-AUC** (95% paired seed-block bootstrap LCB $> 0$) AND non-inferior/superior final true feasible objective (`mean >= 0.0`) AND safer-or-equal trajectory false-certification & feasibility!
    3. **Strict Safety vs `Uncertified-Progressive-SCBO`**: Empirical **trajectory false-certification rate $\le \alpha = 0.05$** (per domain and overall) where `Uncertified-Progressive-SCBO` strictly violates safety (`> 0.05`)!
    4. **Pass Midpoint & Nominal Sanity Gate**: Certified `ECPF-SCBO` strictly beats `x=0.5*1` AND domain nominal policy with 95% LCB $> 0$ on **all 4 cells individually** AND both pooled domains!
  - If Candidate 1 fails this bar -> cleanly archive and advance to **Candidate 3 (`Streaming Recertification & Switching-Aware Selective Re-Optimization`)**.
