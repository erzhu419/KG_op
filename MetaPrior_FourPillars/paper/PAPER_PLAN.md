# Paper 4 Manuscript Blueprint (`PAPER_PLAN.md`)

**Working Title**: *When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty*  
**Target Venue**: *Operations Research* (Simulation Area, Regular Manuscript — Double-Blind Anonymous)  
**Target Length**: **27–29 pages** main text (`informs4.cls`, excluding References & EC) + **20–24 pages** Electronic Companion (strictly ≤ main text).

---

## 1. One-Sentence Contribution Test

> **We establish exact replication-design laws and two-sided economic acquisition frontiers showing when a historical simulation archive recovering shared variance structure under sign and scale uncertainty outperforms direct online simulation, when observation geometry or simulator speed reverses that advantage, and why statistical recovery alone never suffices to justify archive acquisition.**

---

## 2. Contribution Hierarchy (Strictly Enforced per Final Code-Stage Ruling)

1. **Theorem 3 (Constructive Two-Sided Acquisition Economics)** — Centerpiece: at $L=128, \rho=1$, proves both strict one-use direct dominance ($H=1$: $0.003961 < 0.021078$) and strict multi-use archive dominance over *every* menu-only ($2 \le H^\star_{\mathrm{menu}} \le 156$) and *every* unrestricted hypercube ($27 \le H^\star_{\mathrm{cube}} \le 220$) direct policy, paired with a matched $L=2$ exact zero-value falsifier.
2. **Theorems 1, 1B, and 1C (Non-Commuting Replication-Design Regimes)** — Weak-signal-first allocation laws $r^\star_{\mathrm{known}} \sim \sqrt{2B}$ vs. $r^\star_{\mathrm{inv}} \sim \sqrt{2B/3}$ under iid Walsh designs (paired in main text with the balanced fixed-column aliasing reversal), contrasting sharply with the fixed-signal-first bounded optimal depth maximizing $g_b(r)$ (non-commuting limits on a common pair-affinity objective) and Appendix A's almost-sure conditional-design rate $\frac{r-1}{4r}\log\cosh b$.
3. **Theorem 2 and Proposition 2 (Sign-Reversal Protection & Acquisition Accounting)** — Information-theoretic adaptive sign-reversal floor $R_+ + R_- \ge 2b(\cosh b)^{-Nq_{\mathrm{obs}}/2}$, rank-one projection floor, and advance- vs. delayed-access break-even frontiers ($C_H = B_t + \lfloor A_{\mathrm{off}}/H \rfloor$, $m_\le, m_<, H^\star(m)$, and priced delayed payback).
4. **Study 3 (Controlled Acquisition Interior & Observation-Geometry Reversal)** — Pre-registered single-run experiment (`16,384` outer draws, 29 stochastic risks, simultaneous 95% Hoeffding half-width `0.014674`, strict `0.02` materiality) showing that at the exact same interior point $(M=48, L=128, H=64, C=224, \rho=0.9)$, fixed archive transfer (`0.108946`) delivers strong material gain over the best named menu-only direct policy (`0.406006`, min supported gain `0.282385`) yet flips to strong material loss against the best named unrestricted hypercube policy (`0.038574`, min supported loss `0.055697`), alongside the full 240-row advance grid (`90+90+60` descriptive summary), delayed-access payback (`[3, 3]` named / `[3, 4]` analytical at $pA_{\mathrm{off}}=\Delta$), and exact rational Lemma 4 verification.
5. **Studies 1 & 2 (Design Validation & Operational Negative Boundary)** — Study 1 validates scale-invariant MAP recovery, over-deep archive harm, and retires blockwise borrowing lattices and spectral DCT transfer; Study 2 evaluates paid archive transfer on 150 multi-mode project scheduling templates (`MMLIB100 v2.1`, 30 classes, 8 DAG components; 78 confirmation classes / 390 templates permanently held out), demonstrating a concrete operational negative boundary where direct adaptive racing (`750,909` C99 calls in `14.868s`) and even zero-call nominal scheduling beat paid transfer across all 17 development checks (`0/17` passed).
6. **Proposition 1, Lemma 4, and Appendix A (Supporting Statistical Boundaries)** — Concise main-text summary of persistent Gamma joint-mode bias, double-order skew cancellation, non-Gaussian kurtosis bias restoration, pathwise location cancellation vs. two-world moment-only minimax regret ($\ge 0.097023$), and the non-Gaussian centered moment-score allocation bridge $\sqrt{4B/[3(\kappa-1)]}$ (full proofs & numerical checks in Electronic Companion).

---

## 3. Mandatory Scientific Boundaries Locked Across Every Section

- **Boundary 1 (Separate $\rho=1$ Brackets from $\rho=0.9$ Interior)**: Brackets $2 \le H^\star_{\mathrm{menu}} \le 156$ and $27 \le H^\star_{\mathrm{cube}} \le 220$ apply at $\rho=1$. At $\rho=0.9$, the Fano cube lower bound (Eq. 32) yields only `0.069959` at $H=220$ and `0.098813` at $H=256$ (both below `0.108946`), certifying neither horizon as an unrestricted transfer win at $\rho=0.9$; the named cube crossing $\rho^\star = 1.0649$ lies outside $[0, 1]$.
- **Boundary 2 (Distinguish Analytical vs. Named Frontiers)**: Use $r_A = R_A/\Delta$ and $d^\star_{\mathcal Q}(C) \le d^{\mathrm{named}}_{\mathcal Q}(C)$ throughout. Superiority over named menu controls does not prove dominance over all direct rules; one feasible unrestricted direct winner disproves dominance of the fixed archive rule. Note that direct probes change while the final menu stays fixed; avoid attributing the named-control ratio causally to geometry alone.
- **Boundary 3 (Explicit Denominators & Non-Independence)**: Explicitly state the 240-row advance grid breakdown (`90` named-policy + `90` analytical menu + `60` exact $L=2$ equivalences coded unresolved); report `48 / 77 / 115` descriptively (`16,384` outer draws per stochastic risk, not 240 independent experiments). Scope delayed payback (`[3, 3]` named, `[3, 4]` analytical) to $p A_{\mathrm{off}} = \Delta$ at $(M, L, \rho)=(48, 128, 0.9)$ with $C=32$. Label the `0/256` decoder check strictly as implementation verification only.
- **Boundary 4 (Preserve Negative Results & Transparent Disclosures)**: Retain Study 1 lattice retirement & spectral negative control, Study 2 failed dev gate (`0/17`) & permanent exclusion of 390 confirmation templates (with accurate custody phrasing: pre-outcome structural DAG preprocessing preceded outcome generation; no confirmation outcome evaluation or held-out execution occurred), the 4 operational errata (noisy sign disagreement vs. native reversal, exact `85.71%` / `66.67%` off-menu call fractions & depth/exposure coupling, sunk comparison scope, skew-vs-raw compatibility & finite-panel diagnostic), plus clean disclosure of pre-execution stream separation and fixed-grid decimal verification in the EC.
- **Boundary 5 (Keep Three Studies' Outcome Metrics Distinct)**: Study 1 = Gaussian 95% VaR regret & log-variance RMSE; Study 2 = normalized project makespan CVaR level; Study 3 = gap-normalized CVaR regret. Never pool or compare numerically across studies.

---

## 4. Section & Page Budget (Target: 28 Pages Main Text + 22 Pages EC)

### Main Manuscript (`paper/main.tex` — `informs4.cls`, `[opre,dblanonrev]`)
1. **Title & Abstract** (`≤ 200 words`, 1 paragraph, zero display math/citations) — 1 p
2. **Section 1: Introduction** (`sections/01_introduction.tex`) — 3.0 pp
   - Hook: buying vs. simulating directly in recurring stochastic operations; why sign and scale uncertainty break naive transfer; 4 crisp contribution bullets in approved hierarchy; overview of findings & paper roadmap.
   - **Figure 1** (Channel B clean vector diagram): *Economic Decision Architecture — Archive Design vs. Direct Screening under Advance and Delayed Menu Access*.
3. **Section 2: Related Literature** (`sections/02_literature.tex`) — 2.2 pp
   - 4 thematic paragraphs matching `DISTRIBUTION_PROFILE.md` (with detailed 15-row differentiation matrix in EC.6).
4. **Section 3: Problem Formulation and Acquisition Economics** (`sections/03_acquisition_economics.tex`) — 4.8 pp
   - Sign- and scale-uncertain heteroscedastic archive model; sign-reversal protection (**Theorem 2** + rank-one floor); advance vs. delayed menu access and break-even frontiers (**Proposition 2**); **Theorem 3** (constructive two-sided crossover $[2, 156]$ / $[27, 220]$ at $\rho=1$ + matched $L=2$ zero-value falsifier + proof outline).
5. **Section 4: Replication Design for Scale-Invariant Variance Support Recovery** (`sections/04_replication_design.tex`) — 4.5 pp
   - Known-scale vs. scale-invariant likelihoods; **Theorems 1 and 1B** (weak-signal-first $\sqrt{2B}$ vs. $\sqrt{2B/3}$); balanced fixed-column aliasing reversal (in main text alongside Theorems 1/1B); **Theorem 1C** (fixed-signal-first bounded optimal depth $g_b(r)$ and non-commuting limit orders on pair affinity) + **Corollary 1** (Appendix A conditional-design rate $\frac{r-1}{4r}\log\cosh b$ isolating rare poor designs).
   - **Figure 2** (Channel A Python vector plot): *Two-Regime Replication Design* — Panel A: weak-signal normalized deficit $4F/B^2$ ($\sqrt{2B}$ vs $\sqrt{2B/3}$); Panel B: fixed-signal exponent $g_b(r)$ vs. conditional-design rate $\frac{r-1}{4r}\log\cosh b$ at $b \in \{0.25, 0.40\}$.
6. **Section 5: Supporting Statistical Boundaries — Non-Gaussian Replicates, Joint-Mode Bias, and Tail-Decision Ambiguity** (`sections/05_statistical_boundaries.tex`) — 2.8 pp
   - Compact main-text presentation of **Lemma 4** ($\sqrt{4B/[3(\kappa-1)]}$ + **Table 1** exact rational Gaussian vs. Laplace winning depths), **Proposition 1** (persistent Gamma joint-mode bias, double-order skew cancellation, non-Gaussian kurtosis restoration $-\frac{r-1}{2r}(\kappa-3)t$), and **Proposition 3** (Section 5.6 pathwise location cancellation vs. two-world moment-only minimax CVaR regret $\ge 0.097023$). Full proofs in EC.3–EC.4.
7. **Section 6: Study 3 — Controlled Acquisition Interior and Observation-Geometry Reversal** (`sections/06_study3_acquisition_interior.tex`) — 4.0 pp
   - Pre-registered protocol (`16,384` outer draws, 29 stochastic risks, simultaneous Hoeffding CI `0.014674`, `0.02` materiality in 80-digit decimal arithmetic); **Table 2** (primary interior point & geometry reversal at `(48, 128, 64, 224, 0.9)` + all named controls); **Figure 3** (Channel A Python vector plot): *Observation-Geometry Reversal & Advance-Access Phase Map across $(L, H, \rho)$ for $M=48$ and $M=12$*; delayed-access payback summary & matched $L=2$ zero-value verification.
8. **Section 7: Studies 1 and 2 — Replication Design Validation and an Operational Negative Boundary** (`sections/07_studies1_and_2.tex`) — 4.2 pp
   - **Section 7.1 (Study 1: Synthetic Heteroscedastic Confirmation)**: Scale-invariant MAP vs. known-scale collapse under unknown scales, over-deep archive harm, and honest retirement of blockwise borrowing lattices (`P0-09` materiality gate failure) and spectral DCT transfer (**Table 3** + **Figure 4** Panel A).
   - **Section 7.2 (Study 2: Multi-Mode Project Scheduling Negative Boundary on `MMLIB100`)**: 150 dev templates (30 classes, 8 DAG components; 78 confirmation classes / 390 templates permanently sealed after pre-outcome DAG regrouping); matched budget (`4,096` calls) and matched wall-clock (`14.879s` cap, `750,909` C99 race calls) showing `0/17` dev checks passed and no observed advance-menu crossing (**Table 4** + **Figure 4** Panel B); operational explanation incorporating all four mechanism clarifications (off-menu `85.71%`/`66.67%` allocation, noisy sign disagreement, sunk-draw caveat, finite-panel benchmark & `235/1,350` timeout fallbacks).
9. **Section 8: Managerial Guidelines, Limitations, and Concluding Remarks** (`sections/08_discussion_conclusion.tex`) — 1.8 pp
   - Actionable 4-question buyer checklist (probing geometry, variance-group complexity $L$, reuse horizon $H$ & inheritance $\rho$, simulator speed vs. surrogate overhead); consolidated scope boundaries (`P0-W1..P0-W5` summary); concise future-research note on **automated recursive proposal, falsification, and refinement of structural meta-priors** (planting the Hegel × Meta-Prior horizon cleanly without unverified claims).
   - **Table 5**: *Cross-Study Synthesis — Probability Models, Outcome Measures, Budgets, and Acquisition Verdicts Across Studies 1–3* (strictly preserving `P0-W5` separation!).

### Electronic Companion (`sections/09_electronic_companion.tex`, compiled cleanly after References via `\ECSwitch`)
- **Section EC.1**: Complete Proofs of Theorems 1, 1B, 1C, and Corollary 1 (Conditional-Design Fixed-Signal Rate) + Design-Aliasing Remark.
- **Section EC.2**: Complete Proofs of Theorem 2, Proposition 2, and Theorem 3 (including explicit two-action frontier, delayed access, $M=12$ witness, and $L=2$ cube-coupling falsifier).
- **Section EC.3**: Complete Proof of Lemma 4 and Exact Rational Degree-8 Moment Convolution Verification.
- **Section EC.4**: Complete Proofs of Proposition 1 (including finite-sample uniform-integrability expected-bias proof and $\kappa=3$ sixth-moment counterexample) and Proposition 3 (location cancellation and two-world minimax regret).
- **Section EC.5**: Extended Empirical Tables and Protocol Details (Study 3 complete 29-risk table, 240-row advance-access summary, delayed-access payback table, implementation-only `0/256` decoder check, stream-separation disclosure; Study 1 full 32-block allocation & confirmation ladder; Study 2 full 17-check dev table, DAG-cluster sensitivity, and power screens).
- **Section EC.6**: Prior-Art Differentiation Matrix (all 15 rows + componentwise profiling-vs-invariance note).

---

## 5. Claims-Evidence Matrix (Every Headline Claim Grounded 1:1)

| Headline Claim | Exact Source Ledger / Proof |
| :--- | :--- |
| Theorem 3 crossing $[2, 156]$ (menu) and $[27, 220]$ (cube) at $L=128, \rho=1$; $H=1$ direct $\le 0.003961 < 0.021078$; $H=256$ menu LB $0.183594$, cube LB $0.098813$, transfer $\le 0.066249$; $L=2$ zero value | `docs/theory_proofs_v1.md` §7 + `study3_summary.json` |
| Theorems 1/1B/1C & Appendix A: $\sqrt{2B}$, $\sqrt{2B/3}$, $g_b(r)$ optima `16.1667` ($b=0.25$) / `10.2566` ($b=0.40$), balanced aliasing reversal, a.s. rate $\frac{r-1}{4r}\log\cosh b$ | `docs/theory_proofs_v1.md` §§2–3, App. A |
| Study 3 primary `(48,128,64,224,0.9)`: transfer `0.108946` vs. menu-only `0.406006` (`[0.391331, 0.420681]`, min gain `0.282385`, $\rho^\star=0.2043$) vs. unrestricted cube `0.038574` (`[0.023899, 0.053249]`, min loss `0.055697`, $\rho^\star=1.0649$) | `study3_summary.json` & `study3_report.md` §2 |
| Study 3 240-row advance grid (`90+90+60`: `48/77/115`), delayed payback `[3, 3]` named / `[3, 4]` analytical, decoder `0/256`, exact rational Lemma 4 (`Gaussian: 8,8,16`; `Laplace: 4,8,8`) | `study3_summary.json` & `study3_report.md` §§3–6 |
| Study 1 (`blocks 32–63`, 128 shards, 106 cells): scale-invariant MAP preserves accuracy under unknown scales (e.g. `B=128, r_s=8, b=0.25`: `1.000` vs `0.188`); over-deep harm; lattices fail materiality gate; spectral DCT negative control | `phase05_summary.json` & `phase05_report.md` |
| Study 2 (`MMLIB100 v2.1`, 150 dev templates, 30 classes, 8 DAG components; 78 confirmation classes / 390 templates sealed): `0/17` passed; `DirectAdaptiveRace` `2.12432` vs `Primary` `2.20140` (`+0.07764` cons. / `+0.07708` ord.); `TimedRace` `2.12153` (`750,909` calls in `14.868s`, `0` vs `235` fallbacks); `NominalSchedule` `2.16517`; sunk $H=\infty$ gaps `+0.069719, +0.073121, +0.079406` | `mmlib_dev_summary.json` & `mmlib_dev_report.md` |
| Prop 1 & Prop 3: $c_t = -\frac{1}{2}t + \frac{a+1}{2}t^2 - \frac{(a+1)(3a+11)}{6}t^3 + O(t^4)$, skew residual $+\frac{a+1}{6}t^3$, kurtosis slope $-\frac{r-1}{2r}(\kappa-3)$, two-world moment-only minimax CVaR regret $\ge 0.09702283$ | `docs/theory_proofs_v1.md` §5 |

---

## 6. Three-Channel Figure Plan

- **Figure 1 (Channel B — Clean Minimalist Vector TikZ/PDF)**: *Archive Acquisition Decision Architecture* — compact conceptual diagram contrasting Advance Menu Access ($C_H = B_t + \lfloor A_{\mathrm{off}}/H\rfloor$, menu-only vs. hypercube probes) and Delayed Menu Access (expiring offline capacity priced at $p A_{\mathrm{off}}$).
- **Figure 2 (Channel A — Reproducible Python PDF from analytic formulas)**: *Two-Regime Replication Allocation* — (a) Weak-signal normalized deficit $4F/B^2$ showing known-scale ($\sqrt{2B}$) vs. scale-invariant ($\sqrt{2B/3}$) optima; (b) Fixed-signal design-averaged exponent $g_b(r)$ (interior peak at $r^\star=16.17$ and $10.26$) vs. conditional-design rate $\frac{r-1}{4r}\log\cosh b$ (monotone in $r$).
- **Figure 3 (Channel A — Reproducible Python PDF directly from `study3_summary.json`)**: *Study 3 Acquisition Interior and Observation-Geometry Reversal* — (a) Risk vs. inheritance $\rho$ at $(M=48, L=128, H=64, C=224)$ showing the sharp crossover between fixed transfer (`0.1089`), best named menu-only control (`0.4060`), and best named unrestricted cube control (`0.0386`) with simultaneous 95% Hoeffding bands; (b) 2D phase-map heatmap of certified `material_gain` / `unresolved` / `material_loss` across $(L, H, \rho)$ for $M=48$ and $M=12$.
- **Figure 4 (Channel A — Reproducible Python PDF directly from `phase05_summary.json` & `mmlib_dev_summary.json`)**: *Design Validation (Study 1) and Operational Negative Boundary (Study 2)* — (a) Study 1 MAP support recovery across replication depth $r_s \in \{2,4,8,16,32\}$ under known vs. unknown nuisance scales; (b) Study 2 `MMLIB100` normalized makespan CVaR across archive-assisted policies vs. direct online competitors (`DirectAdaptiveRace`, `TimedRace`, `DirectSAA`, `QuantileRegression`, `DirectESRegression`, `NominalSchedule`) and advance-menu reuse horizons $H \in \{1, 4, 16, 64, \infty\}$.
