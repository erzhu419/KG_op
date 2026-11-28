# Bidirectional Meta-Pruner — Research ROADMAP (v1.2.2 North Star)

> **Target Venue**: *Operations Research* (OR) Regular Paper  
> **Project Root**: `/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner`  
> **Strict Isolation**: Never modify `SC-OLH-KG/` or `OR_Submission_GP_FTA_Final_20261120/` (Paper 1 is frozen & submission-ready).  
> **Cluster Policy (`AGENTS.md`)**: Local work is strictly for editing, small inspections, deterministic wiring tests, and reading compact summaries. All multi-instance / multi-process experiments run on `node001–node006` via `scheduleurm` (`submit-cpu-batch`, `vram=0`, `OMP/MKL/OpenBLAS=1`).  
> **Bound Web Review Thread**: `KG_op-bmp-review-gpt` (ChatGPT 6 Pro Max, already digested Paper 1 PDF 57p + GitHub `codex/sc-olh-kg-performance-validation` + v1.2 docs).

---

## 1. Central OR Thesis & Honest Paper 1 Inheritance Boundary

### Central Research Question
For recurring parameterized hard-to-solve, tractable-to-verify optimization families $C \sim P$:
> Under the same solution-quality ($\varepsilon_{\mathrm{opt}}$) and risk standards, **when do set-level conformal localization $R(C)$ (protecting at least one $\varepsilon_{\mathrm{opt}}$-near-optimal solution $X_{\varepsilon_{\mathrm{opt}}}(C)$) and conditional multimodal solution generation $Q(\cdot \mid C)$ provide quantifiable, cost-accounting complementarity** that beats strong single-leg baselines, static combinations, full-domain warm-starts, and fixed-split portfolios — and what verifiable recovery/budget protection holds under mismatch or shift?

### Honest Paper 1 Demarcation (7 Mandatory Red Lines)
- **NEVER claim** Paper 1 is "just static templates", that "+0.012 SD is the static archive net effect", that Paper 1 & Paper 2 are "strictly orthogonal", or that archive break-even $N_{\mathrm{BE}}$ is new (Paper 1 EC Table EC.27 already studies $N_{\mathrm{BE}}$; Paper 1 already has $\psi_C(x)$, DCT-II templates, Mallows $\eta$ shrinkage with template release, and online target elite pools).
- **Frame Paper 2 honestly as**: *transparent technical inheritance solving a distinct core problem* $C \mapsto (R(C), Q(\cdot\mid C))$.
- **Track A (two-stage stochastic capacitated facility location with binary opening + continuous expansion + continuous LP recourse)** is the primary anchor for independent OR weight (structurally distinct from Paper 1's continuous joint-stockout simulation).
- **Track B** retains full Paper 1 (`CA-TS` + full `warm Cascade KG` + matched binary Model B likelihood) as strong baselines, runs frozen-Paper-1-backend residual attribution, compares equal total source budget & equal training subset, and excludes ALL Paper 1 touched instances (86 tasks + 24 facility networks + Tandem + 72 diagnostic + SimOpt streams) from confirmation sets.

---

## 2. Frozen Mathematical & Engineering Contracts (v1.2.1 — Must Hold in G0)

1. **Four Separated Guarantee Events & Risk Accounts** (NEVER conflate):
   - Retention ($\delta_{\mathrm{cut}}$ marginal; plus $\beta_{\mathrm{cal}}$ for PAC/RCPS where 95%–95% max rule needs $M_{\mathrm{cal}} \ge 59$);
   - Discovery (actual finite-budget finding);
   - Certification ($\delta_{\mathrm{verify}}$ controlling false-certification event $E_{\mathrm{FC}}$; 4 deployment outcomes: `DEPLOY_CERTIFIED`, `DEPLOY_KNOWN_SAFE`, `ABSTAIN`, `DEPLOY_UNCERTIFIED_OVERRIDE`; learning + $B_0$ baseline branches share $\sum_{b,j} \delta_{b,j} \le \delta_{\mathrm{verify}}$);
   - Recovery (true global exploration kernel $Q_k(A \mid \mathcal{F}_{k-1}) \ge e_k \nu(A)$, $\sum e_k = \infty$; finite-budget independent baseline branch $B_0 = \lfloor \eta_B B \rfloor$ with pathwise protection scoped strictly to deterministic accurate objectives).
2. **Non-Colliding Parameter Names** (P0-2): `epsilon_opt` ($\varepsilon_{\mathrm{opt}}$), `good_mass_retention` ($\kappa$), `baseline_budget_share` ($\eta_B$). Joint mixed score $S = \max\{s_{\mathrm{bin}}/a_b, s_{\mathrm{cont}}/a_c\}$ maps explicitly to $q_b = a_b \hat{q}$, $q_c = a_c \hat{q}$. Binary set $B_j(C) = \{b \in \{0,1\} : |b - \hat{q}_j(C)| \le q_b\}$ explicitly handles empty sets when $q_b < 1/2$.
3. **Set-Level Conformal Witness Upper Bound** (P0-1): Calibrate using verified feasible witness $x_i \in K_i(\varepsilon_{\mathrm{opt}}) = \{x \in F_i : J_i(x) \le L_i + \varepsilon_{\mathrm{opt}}\}$ via upper bound $\overline{S}_i = S(C_i, x_i)$ (NEVER score-MIP dual lower bound; if no verified witness exists, mark `unknown` / $+\infty$).
4. **Exact Expected Cost Ratio & Rejection Condition** (P0-3):
   $$\frac{\mathbb{E} T_{\mathrm{cond}}}{\mathbb{E} T_{\mathrm{gen}}} = \frac{\rho (c_R + \overline{c}_{V\mid R})}{\kappa (c_G + \overline{c}_V)}; \quad \text{under } c_R = c_G/\rho,\; \text{gain requires } \kappa > \rho \;\land\; \frac{c_V}{c_G} > \frac{1-\kappa}{\kappa-\rho}.$$
5. **Honest Sampling Semantics & 4-State Verification** (P0-4, P0-5):
   - `SamplingSemantics`: `base_generator`, `exact_conditional_rejection`, `projected_pushforward`, `repaired_pushforward`, `approximate_conditional_mcmc`, `box_uniform`, `approximate_hit_and_run` (Conditional GMM samples $Q(x\mid C)$, NOT $Q(x\mid C, x\in R)$!).
   - `VerificationResult.decision`: `VERIFIED_FEASIBLE`, `PROVEN_INFEASIBLE`, `NOT_CERTIFIED`, `NUMERICAL_FAILURE` + `scope ∈ {full_point, binary_configuration, region}`. `NOT_CERTIFIED` NEVER authorizes hard cuts; certification back-off defaults to **soft ranking** (never hard-cutting boundary optimum $x^\star=\alpha$).
   - Monotone meta-cut expansion $R_{\mathrm{meta}}^{(k)} \supseteq R_{\mathrm{meta}}^{(0)}$ preserves initial marginal coverage at zero extra $\delta_{\mathrm{cut}}$.

---

## 3. Active Campaign Phases & Gates

- **Phase 0 / Round 2–3 — G0 OFFICIALLY CLOSED & Option-B 18-Instance Expansion Sweep (ACTIVE)**:
  1. [x] Round 1 (`commit 20720493`): Built core v1.2.1 modules, 6 counterexamples, 3 stalagmites, isolated `.venv_bmp/` (`highspy 1.16.0`), and 12-facility 7-item profiling; audited by ChatGPT `6 Pro` Max (`reviews/20261129_0214_phase0_g0_and_profiling_gpt6pro_review.md`).
  2. [x] Round 2 (`commit 7d12f6ce`): Closed all Round-1 defects A1–G, §1.3–§1.4, §2.1, §3.2–§3.5 (38/38 tests + Codex `PASS_WITH_MINOR_NOTES`) + executed 48-instance Track A native hardness pilot on `node001–node006` (`0.208` core-hrs, `48/48` solved, `peak RSS <= 413.8 MB`); audited by ChatGPT `6 Pro` Max (`reviews/20261129_0243_round2_g0_signoff_and_pilot_gpt6pro_review.md`).
  3. [x] **Round 3 G0 Final Closure**: Fixed GPT-6 Pro Round-2 exact unrounded float64 witness cache (`track_a_2sp_cflp.py`), exact `FULL_POINT` hard-cut equality & cross-context `is_superset_domain` binding (`monotone_relaxation.py`), and `BidirectionalLoop` + Stalagmite metadata/cost plumbing (`40/40` pytest PASSED + Codex `PASS` -> **G0 CLOSED**, per GPT-6 Pro Round-2 clearance).
  4. [x] **Round 3 Option-B Paired 18-Instance Expansion Sweep + 48-Raw Backfill (`commit 56d7b456`, COMPLETED)**: Zero-resolve backfill of all 48 raw JSONs proved $H_{2\%}(U_{\mathrm{ref}}) = T_{K_{0.02}} = T_{\mathrm{cert},0.02} = T_{\mathrm{gap},0.02}$ (`10.32s` median for `xi=0.03`, `7.88s` for `xi=0.12`) — genuine 8–10s primal discovery window; paired 18-instance sweep (`0.0786` core-hrs, `18/18` `<30s`) measured Fixed-$y$ LP Completion (`0.107–0.130s`) vs LP Verification (`0.024s`) and froze `F_primary` (`g1p35_lF2p5_xi0p03`, discrete-dominant) + `F_mixed` (`eb0p40_lE2p5`, `f_int=0.133`, `4/6` interior) as co-primary Phase 1A Track A families.
- **Phase 1A (Development Diagnostic Funnel — Cluster `node001–node006`, Track A cap 180 core-hrs — ACTIVE)**:
  - **Track A (`phase1a_tracka_v1`, IN PROGRESS on `node001–node006`)**: `218` Stage-1 cold references (`F_primary`: 60 train / 60 cal / 16 ID / 16 OOD `1.25x`; `F_mixed`: 25 train / 25 cal / 16 ID) $\to$ Stage-2 training-only model fitting (`L1`/`L2A`/`L2N`, OOF `(a_b, a_c)`) & Pool-only / Quantile-Adaptive Hybrid / Uniform Hybrid witness calibration $\to$ Stage-3 `144`-unit full arm matrix (`Target-Only`, `Static-Prior`, `Gen-Only`, `Gen-Only-LPComp` §5.2, `Cut-Only-{Pool,AdaptiveHybrid,UniformHybrid,EB}`, `FullDom-WarmStart-{L1,L2A,L2N,LPComp-L1}` §5.1, `Bi-Pruner-{L1,L2A,L2N}` + witness break-even $N_{\mathrm{BE}}^W$ §4.5 + fixed-$N$ unbiased $\hat{\rho}$ at $N=256/1024$).
  - Followed by Track B / Track C development diagnostics across $M_{\mathrm{src}} \in \{8, 20, 50, 120\}$ (`4/4, 10/10, 25/25, 60/60`).
- **Phase 1B (Frozen Independent Confirmation — Cluster `node001–node006`)**:
  - Untouched confirmation set ($n_{\mathrm{test}} \ge 60$) + archive resampling + 7 strong attribution controls + Track B frozen-Paper-1-backend residual table $\to$ evaluate **G1–G5**.
- **Phase 2–4 (OR Convergence, Complete Proofs, Full Benchmarks & Manuscript)**:
  - Converge primary OR narrative from Phase 1B data, finalize Theorem 1′–4′ proofs, full external baselines, and submission package.
