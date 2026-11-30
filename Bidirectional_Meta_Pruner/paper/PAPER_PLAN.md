# Paper Plan & Claims-Evidence Matrix (*Operations Research*, Tier-S)

## 1. Title, Venue & One-Sentence Contribution

- **Target Venue**: *Operations Research* (INFORMS, double-anonymous review, `informs4.cls [opre,dblanonrev]`, $\le 32$ pages main text + standalone Electronic Companion).
- **Working Title**: *Set-Level Conformal Localization, Conditional Generation, and Nonparametric Retrieval in Recurring Mixed-Integer Optimization: Theory, Service Contracts, and a Preregistered Diagnostic Study*
- **Running Title**: *Set-Level Conformal Localization and Retrieval in Recurring MIO*
- **One-Sentence Falsifiable Contribution**:
  For recurring parameterized two-stage stochastic mixed-integer programs with near-substitute discrete decisions, we establish a distribution-free set-level conformal localization and conditional-generation theory—proving upper-bound witness dominance, an exponential $4^m$-to-$2^m$ combinatorial gap between coordinate-wise and pair-aggregate localization, and exact conditional-verification cost ratios—and demonstrate through a preregistered 11,520-run factorial experiment and a 48-instance relaxation-tightness study that pair-aggregate localization slashes statistical certification time by 57.7\% over cold starts and 56.1\% over coordinate localization, whereas preregistered superiority claims for neural generation and dynamic feedback are not confirmed because equivariant nearest-context retrieval delivers deterministic global 2\% certificates at statistically indistinguishable speed (5.41\,s vs.\ 5.14\,s, $p=0.44$) due to tight native LP relaxations ($\le 1.30\%$ gap across all 48 higher-scale and high-fixed-charge instances).

---

## 2. Strict Claims-Evidence Matrix (Zero Unverified Numbers)

| ID | Headline / Body Claim | Exact Sealed Source File | Verified Raw Numbers |
|---|---|---|---|
| **C1** | Upper-bound witness dominance guarantees finite-sample split-conformal ($\ge 1-\delta_{\mathrm{cut}}$) and PAC ($\ge 1-\beta_{\mathrm{cal}}$ for $n\ge 59$ at $\delta=\beta=0.05$) set-level retention even when witness solvers are non-exchangeable or adaptive across calibration tasks. | Theorem 1 + EC.1 proof + `02_problem_formulation_and_theory.md` | $k=\lceil(n+1)(1-\delta_{\mathrm{cut}})\rceil=58$ for $n=60,\delta=0.05$; PAC $k=60$ for $n=60,\beta=0.05$. |
| **C2** | Under $m$ near-substitute binary pairs with one-per-pair near-optima ($y_{2k-1}+y_{2k}=1$), coordinate-wise boxes retain $4^m$ configurations while pair-aggregate cuts retain $2^m$ configurations and remain non-redundant whenever LP fractionality splits flow across pair members. | Theorem 2 + EC.1 proof + `experiments/phase1a_tracka_ya_trial_summary.json` | Dev pruning: `97.8%` primary / `67.5%` mixed binary combinations pruned with `100%` cold-optimum retention; `Y/YP/YA` dev screen: `YA` `3.082s` vs.\ `Y` `6.364s` (`-51.6%`), `YP` `6.548s` (`-52.9%`), `Cold` `6.666s` (`-53.8%`). |
| **C3** | Conditional sampling reduces expected online verification cost iff $\frac{\rho(c_R+\overline{c}_{V\mid R})}{\kappa(c_G+\overline{c}_V)}<1$; under ideal rejection sampling ($c_R=c_G/\rho$, equal $c_V$) iff $\kappa>\rho$ and $c_V/c_G>(1-\kappa)/(\kappa-\rho)$. | Theorem 3 + EC.1 proof | Exact algebra verified in `src/core/interfaces.py` & `02_problem_formulation_and_theory.md`. |
| **C4** | Preregistered confirmatory primary hypotheses ($H_1, H_2, H_3$) for dynamic bidirectional coupling on 24/48/32 two-stage stochastic CFLP (11,520 runs, 2 regimes, 4 outer archives, 72 ID + 72 OOD targets/regime) are **none rejected**. | `experiments/phase1b_tracka_confirmation_summary.json` | `H1` $p_{\mathrm{IUT}}=0.9963$, `H2` $p_{\mathrm{IUT}}=1.0000$, `H3` $p_{\mathrm{IUT}}=0.9944$; all Holm adj.\ $p=1.0$. `Dynamic` (`6.609s`) vs.\ `Q120` (`7.175s`, $+7.88\%$, $p=0.085$), `NearestContext` (`5.414s`, $-22.07\%$, $T=-2.72$), `YA-Cut-Only` (`5.144s`, $-28.48\%$, $T=-4.59$), `Monolithic` (`8.429s`, $+21.59\%$, $T=6.99$, $p=4.95\times 10^{-11}$), `EpochMatched` (`6.701s`, $+1.37\%$, $p=0.1795$), `Portfolio` (`5.782s`, $-14.31\%$, $T=-2.57$). |
| **C5** | Set-level pair-aggregate localization (`YA-Cut-Only`) delivers large exploratory speedups over cold starts and coordinate localization (`Y-Cut-Only`) while keeping 100% of runs within 1% of $L_{\mathrm{ref}}$. | `experiments/phase1b_tracka_v2_diagnostics.json` + `experiments/phase1b_tracka_v2_reporting_addendum.json` | Pooled ID $Y$: `5.144s` (`6.339s` primary, `3.949s` mixed) vs.\ `Online-Cold` `12.154s` (`-57.68%`, $p=7.53\times 10^{-32}$) and `Y-Cut-Only` `11.727s` (`-56.14%`, $p=9.82\times 10^{-32}$); consistent across 8/8 archives; exact gap $\le 1\%$ on `1,152/1,152` runs (max `0.575%` prim-ID, `0.896%` prim-OOD, `0.367%` mix-ID, `0.307%` mix-OOD); $N_{\mathrm{BE}}$ vs.\ Cold = `346` (primary) / `548` (mixed) vs.\ `Y` `3,758` / `31,622`. |
| **C6** | Equivariant nearest-context retrieval (`NearestContext-LPComp`, zero neural training) dominates neural conditional flow matching (`Q120`/`Q60`) and provides stronger deterministic global 2% certificates at speed not statistically distinguishable from `YA-Cut-Only`. | `experiments/phase1b_tracka_v2_diagnostics.json` + `experiments/phase1b_tracka_v2_reporting_addendum.json` | `NearestContext`: pooled ID $Y=5.414\text{s}$ (`6.050s` / `4.779s`), `576/576` (100%) ID global 2% certs, `575/576` (99.8%) OOD global 2% certs, $T_{K,2\%}=0.713\text{s}$ ID (`0.760s`/`0.666s`) and `1.036s` OOD (`1.296s`/`0.775s`), $N_{\mathrm{BE}}=334$/`639` vs.\ Cold. Beats `Q120` (`7.175s` ID $Y$, `1.955s` ID $T_K$, `2.939s` OOD $T_K$). Direct `YA` vs.\ `NearestContext` paired test: $\hat{\Delta}=+0.270\text{s}$, $\mathrm{SE}=0.350$, $T=0.772$, $\nu=118.70$, two-sided $p=0.442$ (no detected difference; NOT equivalence). |
| **C7** | Epoch-scheduling confound & budget fragmentation explain the dynamic-vs-monolithic gap and coupled-arm delivery drop. | `experiments/phase1b_tracka_confirmation_summary.json` + `experiments/phase1b_tracka_v2_diagnostics.json` + `experiments/phase1b_tracka_v2_reporting_addendum.json` | `Dynamic` vs.\ `Monolithic`: `+1.820s` ($p=4.95\times 10^{-11}$); vs.\ `EpochMatched`: `+0.092s` ($p=0.1795$). `64.2%` (primary) / `68.1%` (mixed) of ID `Dynamic` runs certify before $t=4\text{s}$; monotone expansion fires on only `3.1%–5.9%`; 3.0 restarts/run yield `0.14`/`0.86` MILP nodes vs.\ `29.43`/`44.85` for `YA-Cut-Only` and lower delivery (`91.3%`/`95.5%` vs.\ `100%`). Execution integrity: `11,520/11,520` feasible, `4,608/4,608` $B_0$-protected (`max b0_start = 23.294s < 24.0s`), `observed_wall_sec max = 31.460s` (post-30s events censored via atomic snapshot). |
| **C8** | Structural root cause (48-instance relaxation-tightness study across 4 higher-scale/high-fixed-charge CFLP grids, `2.82` core-hours): tight continuous LP relaxation ($\le 1.30\%$) makes 2% deterministic global proof trivial at root while true B&B dual hardness lives inside $<1.0\%$. | `experiments/path2a_dev_gate_summary.json` | `G1` `(36,72,32, 1.35, 2.5, 0.01)`: LP gap `0.21%` (max `0.36%`), `12/12` global 2% $\le 30\text{s}$; `G2` `(36,72,32, 2.20, 2.5, 0.01)`: LP gap `0.81%` (max `1.30%`), `13.0/18` pairs open-1, `12/12` global 2%, `999` nodes at 180s; `G3` `(24,48,32, 2.20, 5.0, 0.01)`: LP gap `0.96%` (max `1.23%`), `12/12` global 2% (`4.96s`), `2,942` nodes at 180s; `G4` `(36,72,32, 2.20, 5.0, 0.01)`: LP gap `0.60%` (max `0.87%`), `11/12` cold / `12/12` warm global 2%, `1,131` nodes at 180s, `rel_gap_180s = 0.19%–0.35%`. |
| **C9** | Cross-domain applicability boundaries: stochastic simulation residual over warm single-slot KG / archive-TS prototype is inconclusive; 56D constrained black-box rover micro-gate fails under small-$M$ contextual conditioning. | `experiments/phase1a_trackb_residual_derived_v1p1.json` + `experiments/phase1a_trackc_gate_derived_v1p1.json` | Track B (`n=8` fresh tasks, $t_{7,0.975}=2.3646$): M120 ID delta vs.\ warm single-slot KG `+0.0309` (95% CI `[-0.0889, +0.1508]`, all CIs cross 0, CPU $N_{\mathrm{BE}}$ `Not dom.`). Track C (`n=8` tasks, 56D, $M_{\mathrm{trn}}=20$, 200 queries): `SCBO+unconditional Q` `100%` feas (`1.351`), `Nearest-Context-Repair` `87.5%`, `Contextual Static/Dynamic` `37.5%` (`4.254` vs.\ `4.253`, diff `+0.0010`, 95% CI `[-0.0087, +0.0106]`, $p=0.818$, mean box width `0.971`). |

---

## 3. Section & Page Budget (Target: 29–31 Pages Main Text + ~14 Pages Electronic Companion)

- **Main Manuscript (`paper/main.tex`, INFORMS `informs4.cls [opre,dblanonrev]`)**:
  - Title + Abstract + Metadata: 1.0p
  - Section 1 (`01_introduction.tex`): 4.0p
  - Section 2 (`02_literature.tex`): 2.5p
  - Section 3 (`03_theory_and_contracts.tex`): 5.5p
  - Section 4 (`04_methodology_cflp.tex`): 3.5p
  - Section 5 (`05_experimental_design.tex`): 3.0p
  - Section 6 (`06_results_and_mechanisms.tex`): 6.0p
  - Section 7 (`07_structural_diagnosis_and_boundaries.tex`): 3.5p
  - Section 8 (`08_conclusion.tex`): 1.0p
  - References (`references.bib`, `informs2014.bst`): ~2.0p (per *OR* guidelines, main body $\le 32$p cleanly)
- **Electronic Companion (`09_electronic_companion.tex`)**:
  - EC.1 Complete Proofs of Theorems 1–4 (`\ECRepeatTheorems`)
  - EC.2 Six Contract-Necessity Counterexamples
  - EC.3 Calibration Thresholds, Model Isolation, and Exact 1% Gap Distributions Across All 8 Archives
  - EC.4 Spatial Out-of-Distribution, Epoch-Scheduling Audit, and Full Compute Ledger
  - EC.5 Cross-Domain Applicability Boundary Tables (Stochastic Simulation Residual & 56D Constrained Planning)
  - EC.6 Reproducibility & Artifact Provenance

---

## 4. Figure & Table Plan (All Data Plots 100% Script-Generated From Frozen JSONs)

- **Figure 1** (`fig1_architecture_geometry.pdf`, Channel B clean vector): Conceptual & geometric schematic comparing coordinate-wise (`Y`, $4^m$ configurations) vs.\ pair-aggregate (`YA`, $2^m$ configurations) conformal localization and the four separated guarantee accounts (Retention, Discovery, Certification, Recovery).
- **Figure 2** (`fig2_primary_10arm_performance.pdf`, Channel A Python from `phase1b_tracka_v2_diagnostics.json` + `reporting_addendum.json`): Two-panel high-density visual: (a) 10-arm capped statistical vs.\ deterministic global 2% certification time $Y$ across Primary & Mixed ID with 95% CIs and delivery rates; (b) 10-arm ex-post discovery time $T_{K,2\%}$ across ID and Spatial OOD showing retrieval's $3.2\times$ discovery edge and neural/dynamic coupling gaps.
- **Figure 3** (`fig3_mechanism_confound_and_archives.pdf`, Channel A Python from `confirmation_summary.json` + `diagnostics.json` + `reporting_addendum.json`): Two-panel mechanism decomposition: (a) Paired target-level contrast forest plot for `H1/H2/H3` + exploratory `YA` vs.\ `Y` / `Cold` / `NearestContext` + the `Monolithic -> EpochMatched -> Dynamic` scheduling collapse; (b) Archive-by-archive consistency across all 8 outer archives showing `YA` and `NearestContext` stability vs.\ `Y` and `Online-Cold`.
- **Figure 4** (`fig4_structural_lp_tightness.pdf`, Channel A Python from `path2a_dev_gate_summary.json`): Two-panel structural relaxation-tightness figure across the 48 instances (`G1–G4`): (a) Pure continuous LP relaxation gap and post-root-cut gap vs.\ the 2% certification line (every single instance strictly below 1.30%!), overlaid with substitutable-pair share ($y_a+y_b=1$); (b) Cold `T_K_2%` vs.\ `T_global_2%` 1:1 collapse alongside `180s` B&B node explosion (`503` to `2,942` nodes) inside the $<1\%$ band.
- **Tables 1–5 (Main Text)**:
  - Table 1: Literature positioning matrix (guarantee target, domain/stopping mechanism, retrieval/cost accounting, shift recovery).
  - Table 2: Preregistered confirmatory Holm family (`H1, H2, H3`) & key exploratory Welch–Satterthwaite paired contrasts (including direct `YA` vs.\ `NearestContext` and `Monolithic` vs.\ `EpochMatched`).
  - Table 3: Full 10-arm ID and Spatial OOD performance across both economic regimes (service-separated $Y$, $T_{\mathrm{global},2\%}$, delivery rates, $T_{K,2\%}$, MILP nodes, and $N_{\mathrm{BE}}$ vs.\ Cold).
  - Table 4: 48-instance structural relaxation-tightness study across four higher-scale and high-fixed-charge CFLP grids (`G1–G4`).
  - Table 5: Cross-domain applicability boundary summary (Track A CFLP, Track B stochastic simulation residual, Track C 56D constrained black-box planning).
