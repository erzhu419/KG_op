# Paper 2 *Operations Research* Flagship Upgrade Roadmap (v2 — Post-R1 6.3 Astra Pro Audit)

**Worktree**: `/home/erzhu419/.local/state/kg-op/paper2-or-flagship-upgrade`  
**Branch**: `paper2/or-flagship-upgrade` (branched from R13 sealed baseline `1bb46046` on `codex/p2-postseal-01a26a7a`; Paper 1 `SC-OLH-KG` and R13 worktree `p2-01a26a7a` remain 100% untouched)  
**Target Venue**: *Operations Research* Regular Manuscript (**internal budget `<= 29` main pages incl. references + `<= 24` EC pages**, strictly inside OR's 30-page excl.-references limit).

---

## 1. Core *Operations Research* Thesis & Preserved Negative-Result Memory

**Unified Flagship Proposition**:
> *Given a delivery proof contract (deterministic global vs. binary 2%/95% marginal vs. expected clipped delivery loss), a deployment horizon $N$, archive ownership (`none` / `train_only` / `train_and_cal`), and finite solver budgets on a recurring MILP family: **when should a planner purchase calibration information, how many calibration instances should be bought, which sequential acquisition rule should be executed, and when can the planner prove ex ante that purchasing calibration cannot pay back?***

All sealed Study 1 (11,520 runs), Study 2 (2,880 runs, 44.926 ch), R3 Sioux Falls, R8 Pilot, and R12 8-block results (85.786 / 117.41 ch, `1bb46046`) remain untouched as the motivating empirical foundation. **Negative-Result Memory**: never re-run `Partial` vs `Whole` probe tweaks on `MMCN_P1` alone; never re-run unadjusted Sioux Falls expecting positive transfer; never claim priority over `cvf2026`, `cauchois2024weak`, `yu2026partial`, `clarke2026`, or `charikar2002priced` on static binary set retention or deterministic known-price selection; never conflate expected-loss UB-CRC with 2%/95% binary marginal certification; never post-select across `n_cal = 59` vs `99` on formal calibration data.

---

## 2. Four Corrected & Strengthened Theoretical Pillars (Post-R1 `6.3 Astra Pro` Audit)

### Pillar 1 — Inner-Set Emptiness, Exact Finite-Sample Collapse-Cliff Dichotomy & Sawtooth Sizing (`Lemma A` + `Theorem A`)
- **Lemma A (Inner-Set Emptiness & Conservative Policy Pinning)**: Assuming optimal attainment on $X_0(C_i)$ for $r_{\mathrm{cut}} \ge 0$ and $0 < L_i \le z_i^\star < \infty$, $K_{r_{\mathrm{cut}}}(C_i) = \varnothing \iff (1+r_{\mathrm{cut}}) L_i < z_i^\star$. Under emptiness, any probe testing the same fixed threshold $(1+r_{\mathrm{cut}})L_i$ fails at every $m$ and budget $B_{\mathrm{cal}} \le \infty$. An unverified reference ($u_{\mathrm{ref}} > (1+r_{\mathrm{cut}})L_i$) is necessary but NOT sufficient for emptiness (since $L_i$ and $u_{\mathrm{ref}}$ cannot distinguish $z^\star = L_i$ from $z^\star = 1.02 L_i$). Conservatively pinning unverified brackets (`pinned_by_policy`, $\bar{m}_i = M-1$) preserves Theorem 1 / Corollary 2 validity and short-circuits probing whenever $n_{\mathrm{pinned}} \ge h = \lfloor (n_{\mathrm{cal}}+1)\delta \rfloor$. Always log four distinct counts: `invalid_ref`, `valid_wide_bracket`, `verified_mapped_full`, `final_full`.
- **Theorem A (Exact Collapse-Cliff Phase Transition & Sawtooth Calibration Sizing)**: Under i.i.d. latent full-index failure indicators $\mathbb{I}\{\bar{m}_i = M-1\} \sim \mathrm{Bernoulli}(p)$ given $\cH_{\mathrm{trn}}$ and $h = \lfloor (n_{\mathrm{cal}}+1)\delta \rfloor$ ($k = n_{\mathrm{cal}}+1-h$), the exact fallback probability is $P_n = \Prob(\mathrm{Bin}(n, p) \ge h)$, obeying the **exact finite-sample Chernoff-KL bound**:
  $$P_n \le \begin{cases} \exp\!\bigl(-n\, D_{\mathrm{KL}}(h/n \,\|\, p)\bigr), & h/n > p, \\ 1, & h/n \le p, \end{cases}$$
  with asymptotic limits $0$ ($p < \delta$, exponential rate $D_{\mathrm{KL}}(\delta \| p)$), $1/2$ ($p = \delta$), and $1$ ($p > \delta$, permitting local sawtooth drops when $h$ increments). For non-negative reference cost $c_{\mathrm{ref}}$, non-negative gain $\Delta_{\mathrm{gain}}$, and bounded integer horizon $[n_{\min}, n_{\max}]$, there exists an optimal minimizer of $n c_{\mathrm{ref}}/N + P_n \Delta_{\mathrm{gain}}$ among $0$ (skip), $n_{\min}$ and the feasible jump edges $n_h^* = \lceil h/\delta \rceil - 1$. Between jumps the objective is nondecreasing, so interior points can tie, for example when both cost and gain vanish. The argument extends to multilevel nondecreasing service costs $s_j$ via $P(\hat{m} \le j) = \Prob(\mathrm{Bin}(n, F_j) \ge k)$. R12's $31/480 = 6.46\%$ has a 95% Clopper–Pearson interval of $[4.43\%, 9.04\%]$. The one-sided test against $5\%$ gives $p = 0.0903$, so the point estimate alone does not establish supercriticality.

### Pillar 2 — Failure-Asymmetric Call-vs-Clock Reversal & Dominant `DeferDF` Acquisition (`Theorem B`)
- Under Theorem B's i.i.d. first-hit depth model conditioned on $f \ge r$ full failures and outcome-specific probe durations $(\mu_{\mathrm{hit}}, \mu_{\mathrm{miss}})$ (explicitly assuming post-hit Whole calls retain hit pricing), breadth-first `Partial` can use strictly fewer expected calls than depth-first `Whole` while strictly increasing expected wall-clock time whenever $a = \E[H_W - H_P] > b = \E[M_P - M_W] > 0$ and $\mu_{\mathrm{miss}} / \mu_{\mathrm{hit}} > a/b$. Empirically on R12, reversal occurs in aggregate across 5 fallback vs 3 non-fallback blocks (`0/8` within-block, pooled-price delta `32.22 s` vs observed `189.56 s`), so Theorem B is stated strictly as an analytical construction and aggregate mechanism.
- **New Dominant Baseline (`Deferred-Hit Depth-First`, `DeferDF`)**: Probe records in descending-$u_i$ order, **pause each record immediately upon its first hit** (sufficient to push $r_i < F$), terminate immediately at fallback $F$ once $r$ records exhaust depth $D$, or once $m-r+1$ records drop below $F$, resume cached prefixes in descending-$u_i$ order to complete rank resolution. Under fixed replies, non-negative step costs, and free cache resumption, **`DeferDF` pathwise weakly dominates BOTH `Whole` and `Partial` simultaneously on collapse paths**!

### Pillar 3 — Dominance-Preserving `UB-CRC`, Online Delivery Contract & Sharp Finite-Sample Tail Bound (`Theorem C`)
- Exact rational decimal contracts stored as `fractions.Fraction` (`r_cut = 1/100`, `m_sev = 1/10`, `alpha = 1/20`, `eps = 2/100`, `tol = 0`) — zero binary64 parameter drift.
- For monotone clipped excess loss $\ell(C, m) = \min\{1, [z_m^\star(C) - (1+r_{\mathrm{cut}})z^\star(C)]_+ / (M_{\mathrm{sev}} z^\star(C))\}$ (assuming optimal attainment on finite bounded MILPs) and pathwise upper-bound envelope $\tilde{\ell}_i(m) \ge \ell(C_i, m)$ ($\tilde{\ell}_i(M-1)=0$):
  1. **Online Expected Delivery-Loss Contract (STRICTLY SEPARATED from 2%/95% Binary Retention!)**: Issuing an audited feasible incumbent $U \le d L_R$ with $d = 102/101$ (indicator $I \in \{0, 1\}$, zero loss when unissued) satisfies
     $$\E\!\left[I \cdot \min\!\left\{1,\; \frac{[U/z^\star - 102/100]_+}{d\, M_{\mathrm{sev}}}\right\} \;\middle|\; \cH_{\mathrm{trn}}\right] \le \alpha.$$
     UB-CRC NEVER claims 2%/95% binary marginal false-issuance control (`P0-2` counterexample: `z*=L=100, z_R*=101.3, U=102.2` passes UB-CRC with 100% binary 2%-error!). Binary and expected-loss contracts are evaluated on separate scoreboards!
  2. **Sharp Finite-Sample Exchangeable Tail Bound**: With $T = n_{\mathrm{cal}}+1$, $a = T\alpha$, $b = \tau / M_{\mathrm{sev}}$, and $e_m = [z_m^\star/z^\star - 1 - r_{\mathrm{cut}}]_+$,
     $$\Prob(e_{\hat{m}} > \tau \mid \cH_{\mathrm{trn}}) \le \frac{1}{T}\begin{cases} 0, & a < 1, \\ \min\{T, \max(1, \lceil(a-1)/b\rceil)\}, & a \ge 1,\; 0 < b < 1, \\ \lfloor a \rfloor, & a \ge 1,\; b \ge 1, \end{cases}$$
     with equality attainable under exchangeability. This bound weakly dominates Markov. For $n=59$, $\alpha=0.05$, $M_{\mathrm{sev}}=0.10$ and $r_{\mathrm{cut}}=1\%$, it is strictly tighter below saturation at $\tau=1\%$ excess ($2\%$ total gap), giving $33.33\%$ versus $50\%$, and at $\tau=5\%$ excess ($6\%$ total), giving $6.67\%$ versus $10\%$. At saturation, $\tau=10\%$ excess ($11\%$ total), both give $5\%$.

### Pillar 4 — Zero-Penalty Post-Selection Safety (Fixed Sample Size & Contract) & Full-Expense `ExAntePolicySelectorV2` (`Theorem D`)
- Fixed sample size $n_{\mathrm{cal}}$, fixed frozen predictor/grid, and fixed risk contract: any $\cA$-measurable selection among candidates dominating the common ideal benchmark ($m_{(k)}^\star$ for binary; $m^\circ$ for expected-loss) incurs zero post-selection risk penalty. **HARD BAN**: never post-select between `n_cal=59` and `n_cal=99` on formal calibration data (`P0-4` counterexample yields miss rate `0.05168 > 0.05`!).
- **Zero-Leakage 6-Fold In-Training VOI Estimation (`P=30, A=20, V=10` inside `H_trn = 60`)**: Computes exact paired out-of-fold service scores (`est_cold_sec`, `est_retrieval_sec`, `est_loc_service_sec`, signed `stage2_est_probe_service_gain`, `stage2_est_probe_cost_per_job`, `oof_expected_fix_frac`, `mean_lp_gap`), binds outside action strictly to `argmin_{a in {cold, retrieval}} (S_a + B_a/N)`, and records full 3-checkpoint incurred-expense accounting (never zeroing sunk training/simulation/reference costs upon Stage-2 abstention!).

---

## 3. Pre-Registered Out-of-Design Public OR Multi-Topology & PySCIPOpt Protocol (`<= 28.0` Core-Hours Hard Cap)

- **10 Distinct Directed Public OR Graphs** (derived from SHA256-pinned **Canad** `Crainic et al. 2001`, **SNDlib 1.0** `Orlowski et al. 2010`, and **SiouxFalls**; excluding seeds `0` and `1000`):
  - *Easy / Tight-LP (3)*: `canad_r02.1`, `sndlib_abilene`, `sndlib_polska`
  - *Medium-Consolidatable (5)*: `canad_r05.5`, `canad_r07.5`, `sndlib_pdh`, `sndlib_geant`, `sndlib_france`
  - *Hard (2)*: `canad_r08.9`, `siouxfalls_hop_scaled`
- **Primary Frozen Inference Design**: Primary binary contract (`100U <= 102L` global, `101U <= 102L_R` restricted, exact `Fraction`, `tol=0`), primary `n_cal = 59` (`k = 57`), primary `N = 200`, primary ownership `train_only` (separate non-mixed expected-loss scoreboard for `UB-CRC`; `none`/`train_and_cal` and `N in {48, 200, 500, 1000}` reported as amortized economic scenarios; offline Grid prefix diagnostics on `n = 58/59/60/78/79/80/98/99` on 4 key graphs without double online service!).
- **7 Competing Mechanisms (Paired Interleaved Order on `n_target = 48`, `30s` Online Cap, `60s` Ref Cap)**:
  1. `Cold` (full-domain HiGHS)
  2. `Retrieval` (zero-training equivariant nearest-neighbor warm start)
  3. `WarmFullDomain` (EXACT same EB predictor + LP completion + warm start, NO fixing, NO CS — isolates mask fixing from warm starting!)
  4. `CS-Warm-Fixed` (same warm start + LSTM conformal early stopping wired to exact `compute_safe_cs_warm_score` & `cs_warm_should_stop` with `0 <= g_hat < kappa`, `0 < L <= U`, strict `tol=0`!)
  5. `Grid` (zero-probe binary witness localization)
  6. `Screened-Whole` (binary Zero-VOI-screened depth-first localization; paired offline/online calibration trace comparison vs `Whole`, `Partial`, and **`DeferDF`**!)
  7. `UB-CRC` (dominance-preserving expected-loss localization, `m_sev = 1/10, alpha = 1/20`, witness-only & explicitly defined probed variant, evaluated on its own expected delivery-loss scoreboard!)
- **Verifiable First-Delivery Receipts**: Every online run captures and verifies the exact primal vector `(y, x, v)` at the FIRST in-budget claim (`issue_time_sec <= 30.0`, exact rational feasibility & gap check BEFORE timestamping) and hard-interrupts the solver!
- **Cross-Solver Validation Slice (`HiGHS` vs `PySCIPOpt 6.2.1`, `require_pyscipopt=True`, seeded)**: 4 distinct graphs including 1 genuine Hard (`canad_r05.5`, `sndlib_geant`, `sndlib_france`, **`canad_r08.9`**) across `{Cold, Retrieval, Screened-Whole, UB-CRC}` on `48` targets (`30s` cap, matched `scip_gap = g/(1-g)`, `absgap=0`, full-LP warm starts, live preterminal callbacks).
- **Hard Compute Ceiling & Pre-Registered Graceful Degradation**: Hard cap **`<= 28.0` core-hours** (within remaining `31.624` h under `117.41` h). Before launching Stage 3 targets, project total core-hours from Stage 1–2 telemetry; if projected `> 28.0` h, uniformly scale `n_target` across all 10 graphs (`48 -> 32`) BEFORE opening targets, preserving 10-graph pairing and zero cherry-picking.

---

## 4. Execution Phases & Gates
- **Round 2 (Current — Zero cluster compute)**: Close ALL 4 P0s + 5 P1s via Scheme A parallel Codex `gpt-6.3-astra @ ultra` Workers A & B -> run local end-to-end micro-smoke receipt (`canad_r02.1`, `n_trn=12, n_cal=6, n_target=4`, HiGHS + PySCIPOpt 6.2.1!) -> independent Tier-1 `read-only` Codex forensic audit -> commit & push -> targeted Tier-2 **ChatGPT Web `6.3 Astra Pro`** recheck to earn `APPROVE_CLUSTER_RUN` (`check-pre-experiment` exit `0`).
- **Round 3 (Bounded cluster compute, `<= 28.0` ch)**: Run 10-graph + 4-graph PySCIPOpt batch on `node001–node006`, collect compact SHA256-sealed summaries, pass Tier-1 Codex `read-only` + Tier-2 `6.3 Astra Pro` results audit (`code_stage_complete`).
- **Phase 3 (Paper Loop via `paper-writing-relay`)**: Restructure 66pp -> `<= 29` main pages (incl. refs) + `<= 24` EC pages, close all R13 P2 items, rebuild anonymous `manuscript_source.zip` & `replication_package.zip`, pass final dual-model OR flagship review.
