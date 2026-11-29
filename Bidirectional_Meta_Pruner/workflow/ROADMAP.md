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

- **Phase 0 / Round 1–3 — G0 OFFICIALLY SIGNED OFF (`PASS`) & Phase 1A Track A Initial Diagnostic Completed**:
  1. [x] Round 1 (`commit 20720493`): Built core v1.2.1 modules, 6 counterexamples, 3 stalagmites, isolated `.venv_bmp/` (`highspy 1.16.0`), and 12-facility 7-item profiling; audited by ChatGPT `6 Pro` Max (`reviews/20261129_0214_phase0_g0_and_profiling_gpt6pro_review.md`).
  2. [x] Round 2 (`commit 7d12f6ce`): Closed Round-1 defects A1–G, §1.3–§1.4, §2.1, §3.2–§3.5 (38/38 tests + Codex `PASS_WITH_MINOR_NOTES`) + executed 48-instance Track A native hardness pilot on `node001–node006` (`0.208` core-hrs, `48/48` solved, `peak RSS <= 413.8 MB`); audited by ChatGPT `6 Pro` Max (`reviews/20261129_0243_round2_g0_signoff_and_pilot_gpt6pro_review.md`).
  3. [x] Round 3 (`commits 56d7b456 -> 8a71e4eb -> 7014959d -> 361dbbdb`): **G0 OFFICIALLY PASS** per ChatGPT `6 Pro` Max (`reviews/20261129_0441_round3_phase1a_tracka_gpt6pro_review.md`, `0 P0`, `6 targeted P1s`). Completed zero-resolve Pilot-48 backfill, Option-B 18-instance expansion sweep, and initial `phase1a_tracka_v1` diagnostic (`218` Stage-1 / `5` Stage-2 / `144` Stage-3 units on `node001–node006`, accepted as static localization & conditional-generation dev diagnostic).
- **Round 4 (COMPLETED — Targeted P1 Closure, Track A `J/Y/YA` Trial, Track B Residual Arena & Track C Micro-Gate; `2.745 / 15.0 core-hours` on `node001–node006`, `66/66` pytest, Codex Tier-1 audited & hardened)**:
  1. [x] **Track A Targeted P1-1..P1-6 Closure & Derived `v1p1` Summary (`0` re-solves, `phase1a_tracka_summary_derived_v1p1.json`)**:
     - Closed `P1-1` (`SharedCRNProposalStream` 16/16 exact prefix match across `batch=16/64`), `P1-2` (`domain_signature` guard eliminating all false finite `N_BE^W` across all 8 `F_primary` cells), `P1-3` (service-separated `N_BE^K, N_BE^R, N_BE^global, N_BE^stat_quality`), `P1-4` (removed unbilled no-op `update_online`+`reset_online` from static arms), `P1-5` (`LPComp` pre-clip finiteness/strict `e_lb > 0.0` + LP `time_limit` enforcement + unified deadline + `returned_subject_hash`), and `P1-6` (wording & soft-budget honesty); exported per-target `243 = 198 + 45` table, `6.5057` core-hr execution unit ledger, and `5/5` continuous-controlled calibration diagnosis (`e_i = 0.0` at `y_i = 0`, confirming GPT-6 Pro §4.1 100%).
  2. [x] **Track A Bounded `J / Y / YA` Binary-Only + Jointly-Calibrated Pair/Total Aggregate Geometry Trial (`1.1584 / 3.0 core-hours`, `phase1a_tracka_ya_trial_summary.json`)**:
     - Reused frozen `L1/L2N` on fresh disjoint cal (`60` Primary / `25` Mixed) + `8` dev targets/family, `30s` unified deadline, randomized arm order incl. `Online-Cold`.
     - `Y` unlocks `4.00/24` (`16.7%`) fixed binaries on `F_primary` (`-27.8%` nodes, `+10.9%` wall vs `J`); `YA` prunes `97.8%` Primary / `67.5%` Mixed combinations with `100%` `cold_opt_in_R`, slashes cut-only `T_K_2pct` by `5.6x–6.2x` (`+82%–84%`), and gives `+13.4%` wall for `YA-Qy-LPComp` vs `FullDom-Qy-LPComp` on `F_primary`, while exposing dense total-cardinality LP overhead (`-18.4%` wall) on small-`n_cal=25` `F_mixed` and `max`-block competition turning off individual fixings in `YA`.
  3. [x] **Phase 1A Track B Honest Paper 1 Residual Arena (`1.3972 / 10.0 core-hours`, `phase1a_trackb_residual_summary.json`)**:
     - Read-only `SC-OLH-KG/v2_or`, 16-manifest exclusion audit (`101` task hashes, `0` collisions), zero `_law` leakage, intact `Full-CA-TS` & `Full-Warm-Cascade-KG` (`delta_verify=0.05` locked).
     - **Honest Verdict**: **INCONCLUSIVE / NO CONFIRMED RESIDUAL SUPERIORITY OVER FULL PAPER 1** (`M120 ID`: `+0.0611` vs `+0.0301`, `t_p=0.561`, 95% CI crosses zero, `WTL 3-0-5`; `M120 OOD`: `-0.0002`, `2-0-6`; `M20` 50/50 split penalty; CPU `N_BE = "Not dom."`). Retain honestly as boundary-of-validity residual diagnostic without weakening Paper 1 or expanding Track B.
  4. [x] **Phase 1A Track C 56D Constrained Rover Feasibility Micro-Gate (`0.1894 / 2.0 core-hours`, `phase1a_trackc_gate_summary.json`)**:
     - **Honest Verdict**: **MICRO-GATE `FAIL`** (`Unconditional-Gen` `100%` feas `1.351` > `Shuffled-Context` `62.5%` `3.126` > `Contextual-Static/Dyn` `37.5%` `4.253`, while `Nearest-Context-Repair` hits `87.5%`). **STOP 8 core-hour Track C expansion** per §6.1/§6.3; retain as honest negative boundary-of-validity diagnostic.
- **Phase 1B Preparation & Strategic Convergence (Round 5 — 6-Item Pre-Phase-1B Clearance, `<= 1.0 core-hour` screen, then Frozen Confirmation `<= 130 core-hours`)**:
  - **GPT-6 Pro Round-4 Strategic Convergence Endorsed (`reviews/20261129_0618_round4_p1_ya_trackbc_gpt6pro_review.md`)**:
    - **Primary OR Confirmation Arena**: Track A (two-stage stochastic CFLP across Primary & Mixed economic regimes — `M_src = 120 = 60 trn + 60 cal` unified across both regimes, `72` fresh targets/regime × `4` independent outer archives × `2` ID/OOD × `<= 10` arms, `r_cut=0.01 / r_target=0.02`, fixed 3-hypothesis Holm family `H1/H2/H3` on `Y = min(T_{stat,2%}, 30)`, active spatial-redistribution OOD slice, `130 core-hours` cap).
    - **Track B & Track C Compute Stopped (`0` additional core-hours)**: Relabel Track B honestly as a warm single-slot gate-power KG / archive-TS prototype (NOT full Cascade KG / archive-free CA-TS; zero-resolve derived `INCONCLUSIVE` summary with exact $t_{7,0.975}=2.3646$ CIs and scheduler wall-clock receipts); relabel Track C honestly as a failed micro-gate development diagnostic (`SCBO+unconditional Q`, careful non-overclaimed root cause).
  - **6 Mandatory Pre-Phase-1B Clearance Items (ALL COMPLETED in Round 5 — `0.520 core-hours` total cluster spend, `98/98` pytest, Codex Tier-1 audited & hardened; awaiting GPT-6 Pro final Phase 1B sign-off)**:
    1. [x] **P1-A Geometry Patch**: `A_bar(q) = A_raw(q) U N` monotone union closure (passing BOTH `(0.4, 0.6)` and `p = 0.5 + 4e-13` counterexamples, zero `"relax_coord_to_full"` in production runners) + `BinaryAggregateCutDomain` dispatch in `monotone_relaxation.py`.
    2. [x] **P1-B Certificate-Service Patch**: Per-run actual delivery (`U_R, L_R, actual_gap <= stat_gap_threshold`, domain/subject, `t_certificate <= tau`) + same-domain & delivery-rate gate for `N_BE_R` + strict explicit-bounds global certificate gate for `N_BE_global`.
    3. [x] **P1-C Absolute Deadline Patch**: Single wall-clock deadline `D = t_0 + tau` deducted after build/warmstart/callback registration right before `h.run()`, late post-deadline incumbent censoring out of `TruthRecord`/`incumbent_pool`/dynamic feedback, `observed_wall_sec` vs `accounted_standalone_sec` separation, and legacy LPComp line 2753 patched.
    4. [x] **P1-D Zero-Resolve Report Cleanup**: Exported 96-row `phase1a_tracka_ya_per_arm_cert_table_v1p1.json`, `phase1a_trackb_residual_derived_v1p1.json` (`INCONCLUSIVE_STOPPED_DEV_PROTOTYPE`, exact $t_{7,0.975}=2.3646$ CIs, honest single-slot KG / archive-TS labels, scheduler wall receipts + `missing_not_zero`), and `phase1a_trackc_gate_derived_v1p1.json` (`SCBO + unconditional Q`, §5.3 scoped conclusion), stamped `execution_snapshot_commit=c40398b8`.
    5. [x] **Final `<= 1.0 core-hour` `Y / YP / YA` Screening (`0.327 core-hours`, `round5_tracka_y_yp_ya_screen_summary.json`)**: Common verified 1% witness pool (`0` extra witness MIPs), `q_YP <= q_YA` verified, **`R_star = YA` formally locked** (`T_{stat,2%}` pooled = `3.0818s` vs `Y = 6.3642s` [`+51.58%`], `YP = 6.5479s` [`+52.93%`], `Online-Cold = 6.6660s` [`+53.77%`]; `100%` delivery & `100%` `cold_opt_in_R` / `any_K1pct_in_R` on both regimes).
    6. [x] **Dynamic Bidirectional Protocol & Phase 1B Manifest (`0.193 core-hours`, `round5_dynamic_and_ood_microcheck_summary.json` + `phase1b_tracka_frozen_manifest.json`)**: Frozen scorer, `0–4 / 4–12 / 12–24s` learning + independent protected `B_0 = 6.0s` (`b0_deadline = t_b0_start + 6.0` + `0.35s` teardown guard), `2` unfiltered cross-boundary probes/epoch, decoupled `innovation_id` vs `generator_state_hash`, `RegionBoundLedger` bound invalidation, `8/8` Spatial OOD non-full-domain precheck for `YA` on BOTH regimes, and `1,104` pairwise-distinct fresh seeds (`0` overlap, `R_star = "YA"`, `10` arms incl. `Y-Cut-Only` Arm 10, `130.0 core-hours` cap).
- **Phase 2–4 (OR Convergence, Complete Proofs, Full Benchmarks & Manuscript)**:
  - Center OR manuscript on set-level near-optimal retention, upper-bound-dominated adaptive witness budget governance, discrete combinatorial geometry vs solver physics, and bound-scoped executable statistical-quality services (cleanly demarcated from ConPaS 2024 and Clarke–Stellato 2026); follow whatever mechanism wins Phase 1B honestly (even if static beats dynamic!).
