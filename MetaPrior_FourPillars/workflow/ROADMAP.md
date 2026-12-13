# Paper 4: *Replication Allocation and Sign-Uncertain Transfer for Heteroscedastic Stochastic Simulation* — Research ROADMAP

> **Target Venue**: ***Operations Research*** (approved by PI on 2026-12-13; refined after Round-3 Phase-0 hostile editorial adjudication).  
> **Workspace**: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars`  
> **Git Isolation**: Dedicated branch `paper4/four-meta-priors` (branched cleanly from `main`, **0% overlap / ZERO imports** from Paper 1 `SC-OLH-KG/`, Paper 2 `Bidirectional_Meta_Pruner/`, or Paper 3 `Paper3_Research_Program/`).  
> **Cluster Policy (`AGENTS.md`)**: Local WSL strictly for editing, deterministic unit/quadrature tests, and compact summaries; ALL multi-block sweeps run on remote `scheduleurm` (`node001–node006`, `vram=0`, `OMP/MKL/OpenBLAS_NUM_THREADS=1`).  
> **Orchestration**: Adaptive Neon-Hub (`Neon` Harness + `Codex gpt-6.3-astra @ ultra` coder/auditor + ChatGPT Web `6.3 Astra Pro` max analyst; **ZERO `/swarm` workers**).  
> **Web Alias**: `MetaPrior-FourPillars-code-gpt` (ChatGPT Web `6.3 Astra Pro` max).

---

## 1. Core Research Question & Paper Spine (Post-Phase-0 Adjudication)

**Core Question**: *When historical stochastic-simulation tasks share a sparse heteroscedastic variance structure—potentially with reversed effect directions and unknown baseline variance scales—how should simulation budgets be split between design sites and replications, when can variance structure be transferred without directional trust, and does hierarchical blockwise transfer yield material risk-decision gains beyond a properly skew-corrected global or calibrated-slope baseline?*

**Strict Editorial & Code Isolation**:
- **Paper 1 (`SC-OLH-KG`)**: **0% overlap.** Paper 4 excludes Paper 1's 12D $\psi(x)$, simulator families (`Inventory`, `Queueing`, `OPSD`, `Traffic`), 3-slot certification cascade, EC-KG, and code.
- **Queued Phase-1 Operational Domain (HELD pending Phase-0.5 confirmation)**: **Risk-Sensitive Stochastic Project Crashing (`MMLIB100`, Goh & Hall 2013 *MS* precedent)** — minimizing 95%-CVaR completion time under shared weather/work-package/activity shocks, which exhibits **native partial sign reversal** from parallel-path max physics (verified: $V_T'(d) > 0$ and $-(\log V_T)''(d)$ flips from `-2.9754` at $d=0.1$ to `+1.1368` at $d=0.5$ without switching the critical path).

---

## 2. Verified Theoretical Spine (Targeted for *Operations Research*)

1. **Theorem 1 (Known-Scale Information Threshold & $\sqrt{2B}$ Allocation Law)**: Exact minimax support-recovery bounds with $J_s = \min\{n_s t_s, \tau_s^2 n_s t_s + n_s(n_s-1)t_s^2\}$; under known variance scale and fair random polarity, weak-signal information $F_B(r) = n(n-1)a^2$ is maximized at $r^\star_{\mathrm{known}}(B) = (\sqrt{1+8B}-1)/2 \approx \sqrt{2B}$ (explicitly distinguished from finite-$J$, MAP recovery, and screen recall).
2. **Theorem 1B / Corollary 1C (Unknown-Scale Invariant Allocation Law — $r^\star_{\mathrm{inv}} \sim \sqrt{2B/3}$)**: Under unknown task-specific multiplicative variance scales, maximal invariant $p_i = S_i^2/\sum_j S_j^2 \sim \mathrm{Dirichlet}(a,\dots,a)$ yields exact $F_B^{\mathrm{inv}}(r) = n(n-1)a^2\frac{T^3+(2-2a)T^2+(2a^2+2a+1)T-6a^2}{(T+1)(T+2)(T+3)}$ ($T=na$), shifting the weak-signal economic optimum by $1/\sqrt{3}$ to $r^\star_{\mathrm{inv}} \sim \sqrt{2B/3}$ (reversing $B=128$ preference from $r=16$ to $r=8$).
3. **Theorem 2 (Unavoidable Price of Sign-Reversal Protection)**: $R_+ + R_- \ge 2b(\cosh b)^{-Nq/2}$ even with known support and adaptive target design, paired with exact $F_{k,k}(e^{-2b})$ balanced contrast error and rank-1 multi-pair projection lower bound $\mathbb{E}_e\min_\beta \|\theta - \beta v\|^2 \ge (q-1)b^2$.
4. **Proposition 1 (Persistent Joint-Mode Bias & Double-Order Skewness Cancellation)**: For Gamma-GP log-variance models with fixed small replication $a=(r-1)/2$ and latent flexibility $t>0$, joint MAP suffers persistent level bias $c_t - \alpha_0 = -\frac{t}{2} + \frac{a+1}{2}t^2 - \frac{(a+1)(3a+11)}{6}t^3 + O(t^4)$ as $N \to \infty$; the zero-parameter leading Laplace skewness correction $\hat g_* = \tilde g_* + \frac{1}{2}K_{*X}[v - w\odot(\Sigma v)]$ cancels both $O(t)$ and $O(t^2)$ orders, leaving $+\frac{a+1}{6}t^3 + O(t^4)$ (with explicit attribution to Breslow & Lin 1995 / Tierney & Kadane 1986 / Cseke & Heskes / Katsevich 2023).
5. **Theorem 3 (Protected Sequential Gamma-KL Oracle Inequality — Subsidiary Safety Guarantee)**: Exact expected cumulative Gamma-KL oracle bound via MGF concavity, kept strictly subsidiary unless the operational policy consumes sequential forecasts; reported alongside nonvacuous fraction and terminal operational regret.

---

## 3. Completed & Active Stages

- **Round 1 (`batch_001_idea_seed_four_metapriors_stress_test`) — DONE**: SOTA scan + `6.3 Astra Pro` hostile ruling + PI sign-off (`1 批准`, `2 OR`).
- **Round 2 (`batch_002_phase0_variance_transfer_build`) — DONE**: Full pure-NumPy/SciPy Phase-0 library (`114/114` tests PASS, independent `Codex read-only` audit `PASS P0=0`).
- **Round 3 (`batch_003_phase0_32block_empirical_results`) — DONE**: 32-block (`blocks 0–31`, 128 shards, 143 cells, 4,576 rows) Phase-0 cluster run + unbiased root-cause diagnosis + `6.3 Astra Pro` Phase-0 ruling (`REPAIR -> conditional GO for Phase 0.5; HOLD Phase 1`). `blocks 0–31` permanently frozen as development data.

### Active Stage: Round 4 (`batch_004_phase05_repair_and_build`) — Phase-0.5 Repair & Decisive Falsification (Fresh Blocks `32–63`)
All 9 `P0` requirements from `Paper4_Phase0_Ruling.md`:
- `P0-01/02/08`: Preserve Phase-0 development shards; add full code-provenance digest (`shards.VERSION=3`, commit, source SHA-256, solver version) + Newton-vs-L-BFGS-B agreement test; fix summary diagnostics (`noninferiority_margin`, Theorem-3 nonvacuous fraction & UCB95, un-clamped `max_curvature`).
- `P0-03`: Implement dual-safe leading Laplace skewness correction **symmetrically** across ALL latent-Gaussian Gamma predictors (including every `Protected` sequential prefix + fresh-site average before clipping), validated to `<1e-9` vs dense and against quadrature.
- `P0-04/05`: Remove `0.5 / tr(Q)` trace normalization; separate `full_Q` vs `diag_Q` (`E_D[DQD]`); implement conserved-prior-mass 4-state (`{cold, structure, signed, calibrated}`, 16 masks) + nested repaired 3-state (`{cold, structure, calibrated}`, 9 masks) + legacy 3-state control.
- `P0-06`: Add mandatory killer baselines: `GlobalWarmCold_Skew`, `GlobalCalibrated_Skew`, `Bayesian2SlopeGamma_Skew`, `ScreenedPerPairGammaRidge_Skew`, `DiagRE_Gamma_Skew`, `DecodedLogRidge`, `FixedZeroBaseline`.
- `P0-07`: Separate **Exp 0.5A** (Known-Scale vs Unknown-Scale Invariant Dirichlet Allocation + `decode_pair_invariant` testing `r=16 -> r=8` reversal at $B=128$) and **Exp 0.5B** (Hard Multi-Pair Random-Sign Benchmark with coupled menus & rank-1 lower bound `(q-1)b^2`), plus **Exp 0.5C** (full prespecified ablation ladder on **fresh confirmation blocks `32–63`**).
- `P0-09`: Predeclared operational materiality gate: primary endpoint = paired `fitted_full_d` 95%-VaR regret; $\delta_{\mathrm{op}} = 0.025$ (`UCB95 < -0.025` vs corrected global AND matched slope / per-pair ridge; adverse-regime `UCB95` vs cold `<= +0.025`).

### Phase-0.5 → Phase-1 Decision Gate (`MMLIB100` Project Crashing)
- **Advance Blockwise Algorithm + Design to Phase 1**: if Phase-0.5 fresh blocks (`32–63`) pass the `P0-09` materiality gate against corrected global, matched slope, AND screened per-pair ridge.
- **Pivot Cleanly to Simulation-Design OR Paper on Phase 1**: if blockwise ties calibrated global/per-pair ridge while known/unknown-scale allocation laws ($\sqrt{2B}$ vs $\sqrt{2B/3}$) + Proposition 1 + calibrated variance transfer deliver material CVaR decision gains at equal total simulation cost on unseen `MMLIB100` project templates.
- **Kill Operational Performance Claim**: if neither survives confirmation.
