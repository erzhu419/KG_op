# Paper 2 Operations Research Flagship Upgrade Roadmap

**Worktree**: `/home/erzhu419/.local/state/kg-op/paper2-or-flagship-upgrade`  
**Branch**: `paper2/or-flagship-upgrade` (branched from R13 sealed baseline `1bb46046` on `codex/p2-postseal-01a26a7a`; Paper 1 `SC-OLH-KG` and R13 worktree `p2-01a26a7a` remain 100% untouched)  
**Target Venue**: *Operations Research* (main text <= 30 pages incl. references & tables; tight EC <= 24 pages)

---

## 1. Preserved Scientific Foundation & Negative-Result Memory (DO NOT Re-Run or Erase)

All prior sealed cohorts, negative results, and compute charges are preserved verbatim:
1. **Original Stalactite-to-OptSet Genesis (Nov 28–Dec 4, `9e88414f`)**:
   - **Study 1 (2-Stage Stochastic CFLP, 11,520 runs)**: Tight native LP gap (`<= 1.30%`). Dynamic bidirectional updates did NOT beat restart-matched static localization (`6.609s vs 6.701s`, `p=0.1795`, Holm `p=1` on H1–H3). Equivariant retrieval (`5.414s`) matched aggregate localization (`5.144s`, `p=0.442`) while delivering `576/576` deterministic global proofs.
   - **Study 2 (Fixed-Charge MCNF, 2,880 runs, 44.926 ch)**: Set-level `OptSet-Coord-EB` crushed retrieval on `MMCN_P1` (`7.74s vs 19.12s`, `48/0/0`, `62.7%` arcs fixed) and beat single-witness (`12.59s`, `46/0/2`), yet **lost** on `MCNF_B` (`26.48s vs 23.08s`, `2/15/31`, only `3.9%` arcs fixed). `CS-WarmLocPred` fired `0/288` statistical stops (pre-dual-bound `prev_l=-inf` collapse to `kappa=0` on Archive 0 + conservative warm-trace LSTM scale).
   - **Off-scope non-MILP negatives**: Inventory simulation and 56-dim trajectory optimization (`3/8` feasible) failed; independent Paper 3 (`Latent_Stalactite_BO`) also lost `-26.2%` to SAAS on StochNet R1.
2. **Dec 12–13 Post-Seal Audit & 8-Block Study (R1–R13, `1bb46046`, cumulative `85.786 / 117.41` ch)**:
   - **R3**: Same-grid witness control confirmed `OptSet-EB` beats grid witness `48/0/0` on `MMCN_P1` (`7.74s vs 25.53s`). External Sioux Falls (`V=24, E=76`) reverted `59/60` calibration refs to `150s` timeouts (unadjusted single-hop capacity scaling on 4-hop planar grid) -> `0/24` certified targets.
   - **R8–R12 (8 Paired Calibration Blocks on `MMCN_P1`)**: Probe-by-probe `Partial` **FAILED** the 7/8-win criterion against BOTH `Whole` (`-0.467s`, `4/0/4`) and `Grid` (`-0.728s`, `3/0/5`). `5/8` blocks reverted to `cutoff=15` (`31/480 = 6.46%` unverified references: `26` timeouts with median `3.17%` gap + `5` float64 2–5 ULP clipping inversions on `Optimal` solves). `Partial` used fewer calls (`123 vs 127`) yet cost `+189.56s` MORE (`710.57s vs 521.01s`) due to breadth-first miss spreading (`79 vs 40` probes on fallback blocks). On the shared BAD target (Block 1 Target 37), `Grid` had `+3.84%` objective error vs `+125.75%` (`>= 2.15x`) for `Whole`/`Partial`, both masked at `30s`.
   - **DO NOT REPEAT**: Never re-run `Partial` vs `Whole` probe-ordering tweaks on `MMCN_P1` alone; never re-run unadjusted Sioux Falls expecting positive transfer; never claim priority over `cvf2026`, `cauchois2024weak`, or `yu2026partial` on static binary set retention.

---

## 2. Why R13 Passed Technically Yet Failed Flagship *Operations Research* Editorial Bar

Both independent R13 reviewers (`ChatGPT 6.3 Astra Pro` and `Gemini Neon`) returned **Technical PASS (`0 P0 / 0 P1`)** and **independently rejected direct *OR* submission** for 4 converging reasons:
1. **Prior-art crowding on static binary set retention** (`cvf2026`, `cauchois2024weak`, `yu2026partial`) and deterministic known-price TCS bounds (`feder2003median`, `charikar2002priced`).
2. **Missing constructive *OR* theory & ex-ante decision rule**: No general theory for unknown/failure-asymmetric probe costs, finite-sample calibration collapse (`p_fail` vs `delta`), tail-severity risk control (Target 37 `+3.84% vs +125.75%`), or a frozen **ex-ante policy selector** deciding whether to buy calibration at all (`Cold/Retrieval` vs `Grid` vs `Screened-Whole` vs `UB-CRC`).
3. **Narrow external validity**: Positive speedups limited to ONE synthetic 110-arc graph (`MMCN_P1`) on ONE solver (`HiGHS 1-thread`) with brittle `n_cal=60` and unexercised `CS-Warm` (`0/288` triggers).
4. **66-page patchwork bloat** (32 main pages > OR's 30-page limit; 34 EC pages with chronological patch layers) + 8 minor R13 P2 polish items.

---

## 3. Four-Pillar Flagship *Operations Research* Upgrade Blueprint

### Pillar 1 — Collapse-Cliff Dichotomy, Zero-VOI Screening & Failure-Asymmetric Acquisition Theory
- **Inner-Set Emptiness Lemma & Conservative Zero-VOI Screening**: Assuming optimal attainment on $X_0(C_i)$ (for $r_{\mathrm{cut}} \ge 0$), $K_{r_{\mathrm{cut}}}(C_i) = \varnothing \iff L_i < z_i^\star / (1 + r_{\mathrm{cut}})$, under which EVERY restricted probe at any $m$ and budget $B_{\mathrm{cal}} \le \infty$ fails deterministically. Note that an unverified reference bracket ($u_{\mathrm{ref}} > (1+r_{\mathrm{cut}})L_i$) is necessary but not alone sufficient for $K_{r_{\mathrm{cut}}}(C_i) = \varnothing$ (a feasible probe could still find $z_i^\star \le (1+r_{\mathrm{cut}})L_i$ if the gap were primal-dominated). Observable **Zero-VOI Screening** (conservatively abstaining from probing unverified references and assigning $\bar{m}_i = M-1$) is 100% conservatively valid under Theorem 1 / Corollary 2, incurs zero suboptimality whenever the unclosed gap is dual-dominated, and short-circuits entire fallback blocks (`0` wasted probes vs `119` in R12 and `180` in Sioux Falls).
- **Finite-Sample Collapse-Cliff Phase Transition (`Theorem A`)**: Under i.i.d. full-index failure indicators $\mathbb{I}\{\bar{m}_i = M-1\} \sim \mathrm{Bernoulli}(p_{\mathrm{fail}})$, exact Binomial collapse probability $P_{\mathrm{cliff}}(n_{\mathrm{cal}}, \delta, p_{\mathrm{fail}}) = \Prob(\mathrm{Bin}(n_{\mathrm{cal}}, p_{\mathrm{fail}}) \ge \lfloor(n_{\mathrm{cal}}+1)\delta\rfloor)$ exhibits a sharp asymptotic dichotomy:
  - *Sub-critical ($p_{\mathrm{fail}} < \delta$)*: exponential decay at rate $D_{\mathrm{KL}}(\delta \| p_{\mathrm{fail}})$ and amortized-loss minimizer $n_{\mathrm{cal}}^\star(N, \delta, p_{\mathrm{fail}})$ lying on sawtooth edges $\{\lceil m/\delta \rceil - 1\}$ (or $0$ to skip calibration, with ties broken toward fewer purchases).
  - *Super-critical ($p_{\mathrm{fail}} > \delta$, e.g. R12 `6.46% > 5%`)*: asymptotic collapse to certainty ($\lim_{n_{\mathrm{cal}}\to\infty} P_{\mathrm{cliff}} = 1$, allowing local sawtooth dips when crossing a new tooth $\lceil m/\delta \rceil - 1$). Thus in the super-critical regime, merely increasing $n_{\mathrm{cal}}$ cannot prevent asymptotic collapse; avoiding collapse requires either tightening reference-bound precision ($B_{\mathrm{ref}}$ so $p_{\mathrm{fail}} < \delta$) or adopting a smooth expected-loss contract (`UB-CRC`) whenever the smoothed upper-bound risk satisfies $\E[\tilde{\ell}_i(m)] < \alpha$ (note: if even the smoothed loss satisfies $\E[\tilde{\ell}_i(m)] > \alpha$ at every $m < M-1$, e.g. $10\%$ probability of unit loss at $\alpha=0.05$, UB-CRC also collapses asymptotically!).
- **Stochastic Call-vs-Clock Reversal (`Theorem B`)**: Under random, outcome-dependent probe durations ($\mu_{\mathrm{miss}} \approx B_{\mathrm{cal}} \gg \mu_{\mathrm{hit}}$), derive the exact threshold where breadth-first `Partial` reduces expected solver calls while strictly increasing expected wall-clock time relative to depth-first `Whole`.

### Pillar 2 — Dominance-Preserving Upper-Bound Conformal Risk Control (`UB-CRC`, `Theorem C`)
- Replace brittle binary `0/1` retention with monotone bounded excess-suboptimality loss:
  $$\ell(C, m) \coloneqq \min\!\left\{1,\; \frac{[z_m^\star(C) - (1+r_{\mathrm{cut}})z^\star(C)]_+}{M_{\mathrm{sev}}\, z^\star(C)}\right\},$$
  upper-bounded pathwise without exact optima or exchangeable solver effort by observable witness-dual envelope
  $$\tilde{\ell}_i(m) \coloneqq \min_{m' \le m} \min\!\left\{1,\; \frac{[u_{i,m'} - (1+r_{\mathrm{cut}})L_i]_+}{M_{\mathrm{sev}}\, L_i}\right\} \;\ge\; \ell(C_i, m), \quad \tilde{\ell}_i(M-1)=0.$$
- **Guarantee**: $\E[\ell(C_{\mathrm{new}}, \hat{m}_{\mathrm{UB\text{-}CRC}}) \mid \cH_{\mathrm{trn}}] \le \alpha$, bounding expected *clipped* excess suboptimality (by $M_{\mathrm{sev}}\alpha$) and, via Markov's inequality on the clipped loss, yielding the sharp tail-probability bound $\Prob(z_{\hat{m}}^\star/z^\star > 1+r_{\mathrm{cut}}+\tau \mid \cH_{\mathrm{trn}}) \le \min\{1,\, \alpha \max(1, M_{\mathrm{sev}}/\tau)\}$ (note: clipped loss does not bound unrestricted expected excess without additional upper-envelope assumptions, and for $\tau > M_{\mathrm{sev}}$ the tight floor is $\alpha$). This unifies binary `OptSet-Loc` as the exact $M_{\mathrm{sev}} \to 0^+$ limit, utilizes mildly wide feasible references (`1.4%–4%` gap) with fractional loss instead of triggering the 3-miss collapse cliff, and penalizes catastrophic `+125%` severing at full unit loss (`1.0`).

### Pillar 3 — Frozen Ex-Ante Policy Selector with Zero-Penalty Post-Selection Safety (`Theorem D`)
- **Zero-Penalty Post-Selection Safety (Within a Fixed Contract)**: Under the binary marginal retention contract, because $M-1 \ge \hat{m}_{\mathrm{wit}} \ge \hat{m}_{\mathrm{opt}} \ge m_{(k)}^\star$ holds pathwise on $\mathcal{A}$, any data-dependent ex-ante policy selector $\hat{\pi}(\mathcal{A})$ among `{Cold, Retrieval, Zero-Probe Grid, Screened-Whole OptSet}` preserves exact finite-sample marginal retention $\ge k/(n_{\mathrm{cal}}+1) \ge 1-\delta_{\mathrm{cut}}$ with ZERO multiple-testing risk inflation. Analogously, under the expected-loss contract, any $\mathcal{A}$-measurable selection among `{Cold, Retrieval, UB-CRC Grid, UB-CRC Probed}` preserves $\E[\ell \mid \cH_{\mathrm{trn}}] \le \alpha$ with zero risk inflation. Switching between binary marginal retention and expected-loss UB-CRC changes the risk contract explicitly (expected-loss control does not imply binary marginal retention) and requires explicit contract selection.
- **Frozen Pre-Registered Selector ($\hat{\pi}_{\mathrm{VOI}}$)** using ONLY pre-purchase & pre-probe signals: (Stage 0) proof contract & amortized setup break-even over horizon $N$; (Stage 1) training-fold LP gap & OOF fixing intensity screening; (Stage 2) collapse-regime (`p_fail` vs `delta`) & Zero-VOI pre-probe stopping.

### Pillar 4 — Out-of-Design Public OR Multi-Topology + Cross-Solver Validation & `<= 30`-Page Restructuring
- **Competing Mechanisms (identical budget, instances, seeds)**:
  1. `Cold` (unrestricted full-domain)
  2. `Retrieval` (zero-training equivariant nearest-neighbor warm start, deterministic global proof)
  3. `CS-Warm-Fixed` (conformal early stopping with pre-dual-bound `prev_l=-inf` bug fixed)
  4. `Grid` (zero-probe initial witness binary conformal localization)
  5. `Screened-Whole OptSet` (binary set-level conformal localization + Zero-VOI empty-bracket screening + depth-first stopping)
  6. `UB-CRC` (dominance-preserving upper-bound conformal risk control, zero-probe & probed variants)
  7. `Ex-Ante Selector` ($\hat{\pi}_{\mathrm{VOI}}$, frozen BEFORE seeing out-of-design public topologies!)
- **Public OR Benchmark Suite** (canonical **Canad** FC-MCNF `Crainic et al. 2001` + **SNDlib 1.0** telecom backbones `Orlowski et al. 2010` + **SiouxFalls**): 10–12 diverse topologies spanning Tight-LP/Easy, Medium-Consolidatable, and Hard/Unpredictable regimes, evaluated via `scheduleurm` CPU `node001–node006` (`vram=0`, 1-thread BLAS/OMP/MKL, staying cleanly within remaining `<= 25` core-hours under `117.41` h cap, strictly after Tier-1 Codex `read-only` + Tier-2 `6.3 Astra Pro` pre-experiment approval!).
- **Cross-Solver Validation**: Paired **HiGHS (`highspy`, 1.16.x)** vs **SCIP (`pyscipopt 6.2.1` via `p3-scip-py310`)** validation on representative public topologies to prove solver-agnostic certification-gap tax, speedup, and selector accuracy.
- **Manuscript Restructuring (via `paper-writing-relay` after `code_stage_complete`)**: Streamline 66pp -> `<= 30` main pages (incl. tables & refs) + `<= 24` EC pages, closing all 8 R13 P2 items while preserving 100% of verified evidence.

---

## 4. Execution Phases & Gates

- **Phase 1 (Zero cluster compute)**: Implement `or_upgrade.py`, `public_or_topologies.py`, `solver_backends.py`, `replay_or_upgrade_r12.py`, `smoke_public_or_topologies.py`, and `test_or_upgrade.py` via **Neon Harness -> Codex `gpt-6.3-astra @ ultra` (`workspace-write`)** -> verify all existing 122 + new tests pass -> independent **`read-only` Codex `gpt-6.3-astra @ ultra`** forensic audit -> commit & push `paper2/or-flagship-upgrade` -> **`ChatGPT Web 6.3 Astra Pro` (max)** deep review of theorems, frozen R12 replay, and pre-registered multi-topology/SCIP protocol.
- **Phase 2 (Bounded cluster compute, `check-pre-experiment` exit 0 mandatory)**: Execute pre-registered out-of-design **Canad + SNDlib + SiouxFalls** multi-topology & **SCIP** cross-solver experiments on `node001–node006`, collect compact SHA256-sealed summaries, run Tier-1 `Codex read-only` + Tier-2 `ChatGPT 6.3 Astra Pro` results audit until `code_stage_complete`.
- **Phase 3 (Paper Loop via `paper-writing-relay`)**: Restructure manuscript to `<= 30` main pages + `<= 24` EC pages, close all R13 P2 items, rebuild clean anonymous `manuscript_source.zip` & `replication_package.zip`, and pass final dual-model (`Gemini Neon` + `ChatGPT 6.3 Astra Pro` + `Codex read-only`) OR flagship evaluation.
