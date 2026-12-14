VERDICT: **FAIL**  
P0_COUNT: **32**  
P1_COUNT: **12**

The frozen numerical results support the primary Study 3 reversal and the Study 2 development failure. However, the manuscript contains **63 inward-rounded interval endpoints**, incorrect statistical interpretations, missing mathematical hypotheses, and violations of the mandatory reporting boundaries.

Counts below group repeated occurrences of the same underlying defect into one finding.

## 1. Verification summary

| Check | Verdict | Verification result |
|---|---|---|
| 1. Study 1 | **FAIL** | All 60 numerical entries in Table 3 match. All reported lattice estimates, paired differences, CIs and DCT results match. The materiality-gate specification is incomplete. |
| 2. Study 2 | **FAIL** | All 12 Table 4 numerical rows and all 17 EC.3 numerical rows match. All 34 Student upper limits independently reproduced. Comparator definitions, power interpretation, simulator throughput and scope claims contain errors. |
| 3. Study 3 | **FAIL** | All 29 stochastic estimates, 163,053,568 calls, 240 advance decisions, 240 delayed calculations and 30 rational scores reproduced. Published interval rounding and minimum guarantees contain errors. |
| 4. Theory and proofs | **FAIL** | All 12 theorem-family labels and 11 EC proof environments examined. Numerical constants and principal analytical formulas reproduced. Several hypotheses, proof statements and units require correction. |
| 5. Ruling, anonymity and integrity | **FAIL** | Ruling violations identified. TeX anonymity passes. Protected Git paths are clean. Repository-wide Git status is nonempty. |

## 2. P0 findings

File references use `S01`–`S09` for the corresponding numbered section files, `T1`–`T5` and `EC1`–`EC3` for the table files, and `GEN` for `generate_figures_and_tables.py`.

Ground-truth references use `R1`, `R2`, `R3` for the respective study reports, `TH` for `theory_proofs_v1.md`, `PR` for `study3_preregistration.md`, and `R8` for `Paper4_R8_Ruling.md`.

### Study 1

| ID | Severity | File:Line | Manuscript Claim | Raw Ground Truth | Required Fix |
|---|---|---|---|---|---|
| 01 | P0 | S07:15, S09:292 | Three challengers evaluated under a seven-control Holm materiality gate. | R1:9–15. Holm family contains **21 contrasts**. Only `DiagQ_4State_Skew` determines the decision. Five adverse groups and four individual vetoes also apply, with a \(10^{-12}\) guard. | Restore the complete joint gate, primary-versus-diagnostic distinction, adverse tolerance \(+0.025\), and numerical guard. |

### Study 2

| ID | Severity | File:Line | Manuscript Claim | Raw Ground Truth | Required Fix |
|---|---|---|---|---|---|
| 02 | P0 | main.tex:64, S01:29 | Direct racing beats transfer on every check, with nominal also outperforming across all 17 checks. | R2:39–55. Racing appears in checks 10, 14, 15, 16. Nominal appears in 13. Checks 3, 5, 17 favor transfer by class point estimate. | Report **0/17 Student-margin passes** and separately identify the direct and nominal wins. |
| 03 | P0 | S07:29, S09:293 | Projected joint power was 0%. | R2:63,89. Both models yield joint-power **lower bounds** of zero. | Report zero lower bounds. Actual joint power is unidentified. |
| 04 | P0 | S07:32 | \(\zeta\) parameterizes shock correlation. | Frozen `scheduler_c.c:120–124` and `scheduler.py:129–137` use drift \(\zeta(2w-1)\). Shared shock coefficients determine dependence. | Identify \(\zeta\) as the exposure-dependent log-duration drift parameter. |
| 05 | P0 | S07:32 | Direct competitors spend all 4,096 calls directly on the target menu. | Frozen `dev_gate.py:292–305,355–368`. Direct quantile and ES regression use 3,584 fitting calls, including off-menu sites, followed by 512 finalist calls. | Restrict the all-menu description to SAA and racing. Specify regression allocations separately. |
| 06 | P0 | T4:22,28, EC3:24,31, GEN:661,797 | All differences use Primary Archive Transfer minus comparator. | R2:31,147,154–155. Check 14 uses **TimedPrimary**. Ordinary difference \(2.196171162-2.121530194=0.074640968\). Untimed primary gives \(0.079868611\). | Explicitly identify the timed-primary exception in both tables and generator. |
| 07 | P0 | S07:51 | Hundreds of thousands of menu evaluations per second. | \(750908.722963/14.868046681=50,504.87\) evaluations/s. | Replace with approximately **50,505 evaluations/s**, or report total calls per decision. |
| 08 | P0 | S07:38, S08:15 | Matrix setup caused the 235 timeout fallbacks. | R2:160–165 records mean setup time of 5.383119 s and 235 fallbacks. The aggregate ledger does not isolate their causal relationship. | Report setup overhead and fallback frequency separately. Remove the unsupported causal attribution. |
| 09 | P0 | S08:15 | 66.7%–85.7% of online calls were off-menu. | At \(r_t=4\), \(4608/6912=66.67\%\) of all online calls and \(4608/5376=85.71\%\) of fitting calls. | Retain the two distinct denominators as correctly specified in S07:45. |
| 10 | P0 | S07:47,51, S08:15 | Empirical noncrossing rules out superiority over \(D_K\), and fast simulation generally guarantees direct dominance. | R2:171 explicitly disclaims establishment of the population frontier. TH:686–694 requires population expected regrets. | Limit the conclusion to the tested development grid and observed race policies. |

### Study 3 and mandatory ruling boundaries

| ID | Severity | File:Line | Manuscript Claim | Raw Ground Truth | Required Fix |
|---|---|---|---|---|---|
| 11 | P0 | S03:100, S06:32–36 | \(d^{\mathrm{named}}\) equals the empirical point estimate, and the observed 0.038574 strictly disproves dominance without qualification. | R8:34–35, R3:34–43. \(d^{\mathrm{named}}\) is the minimum **expected** risk among named rules. The observed minimum estimates it. | Define \(d^{\mathrm{named}}\), distinguish \(\widehat d^{\mathrm{named}}\), and condition empirical dominance conclusions on the simultaneous 95% event. |
| 12 | P0 | S01:27, S02:9, S06:3, S08:12 | Observation geometry alone causes the reversal. | R8:35 expressly prohibits causal attribution to geometry alone. The named controls and probing permissions change together. | Attribute the reversal to the comparison between the specified control classes. |
| 13 | P0 | S08:12 | Increasing reuse into the theorem’s unrestricted regime resolves the empirical partial-inheritance loss. | R8:36. The \([27,220]\) bracket applies at \(\rho=1\). At \(\rho=.9\), the bounds at 220 and 256 remain below transfer risk. | Separate the full-inheritance theorem from the partial-inheritance sensitivity. |
| 14 | P0 | S08:13 | \(L=8,\ H\le64\) gives direct superiority generally. | R3:247–252,272–276. This holds on the stated grid for \(M=48\). At \(M=12,H=64,C=80\), all five inheritance cells are unresolved. | Restore the \(M=48\) qualification. |
| 15 | P0 | S08:14 | Three-deployment payback whenever \(G>0\). | R8:37, R3:318. At \(M=48,L=128,\rho=.9,pA_{\rm off}=\Delta\), named payback is \([3,3]\), analytical payback \([3,4]\). Positive gain alone guarantees eventual payback. | Restore the primary parameters, comparator and analytical bracket. |
| 16 | P0 | T5:9–19 | Three outcome definitions occupy a common outcome-measure column. | R8:38 explicitly requires the three outcome measures in separate columns. | Give Study 1 VaR regret, Study 2 normalized CVaR level and Study 3 normalized CVaR regret separate columns. Existing numerical nonpooling is correct. |
| 17 | P0 | S06:9 | Balanced-likelihood allocation uses equal calls per group. | PR:123 uses cyclic allocation with a truncated final round. At \(L=128\), budgets 32, 224 and 800 are indivisible by 128. | Specify round-robin allocation, with counts differing by at most one. |
| 18 | P0 | T2:11–17, EC1:11–39, EC2:11–19, GEN:548–558,691,738–739 | Published simultaneous intervals and economic brackets preserve outward rounding. | R3:43, PR:154 mandate outward rounding. **63 endpoints** are rounded inward. | Apply directed decimal rounding throughout. Exact affected lines appear in Section 3 below. |
| 19 | P0 | T2:11, GEN:548,552 | Minimum supported gain \(+0.282386\). Loss calculation uses transfer upper endpoint. | Exact minimum gain \(0.2823855473602115\). Loss requires transfer lower minus direct upper. | Publish **+0.282385**. Use the appropriate opposite endpoints for gain and loss. |
| 20 | P0 | T5:15, S06:26, GEN:320 | Certified loss at least 0.056. | Exact supported loss \(0.055697336528175025<0.056\). | Publish **\(\ge0.055697\)** or conservatively \(\ge0.055\). |
| 21 | P0 | GEN:323 | Figure 3 reports \(\rho^\star=0.204\). | R3:47 gives 0.2042671244695923. PR:154 requires upward rounding of point cutoffs. | Use **0.2043**, matching the text, or 0.205 at three decimals. |
| 22 | P0 | S09:283, EC2:11–19 | EC tables supply complete empirical ledgers, including delayed economics. | EC.2 contains nine selected \(H=4\) combinations. The ledger contains 240 delayed rows across 40 distinct \((M,L,\rho)\) combinations. | Identify EC.2 as selected results or supply the complete delayed ledger. |
| 23 | P0 | S06:11, S09:294 | Four-field draft overlap disclosed without the extent of prior outcome exposure. | R8:24, PR:97. The draft exposed the first 32 outcomes for each of 29 risks and all 256 decoder outcomes per archive size. Zero official-namespace draws were exposed. | Restore the exact draft exposure counts and retain five-field official-stream separation. |

### Analytical statements, proofs and figure formulas

| ID | Severity | File:Line | Manuscript Claim | Raw Ground Truth | Required Fix |
|---|---|---|---|---|---|
| 24 | P0 | GEN:135 | Figure 1 states \(\Pr(J'=J)=\rho\). | TH:759 permits coincidence after independent redraw. Hence \(\Pr(J'=J)=\rho+(1-\rho)/D\), which is 0.90078125 at the primary point. | Label \(\rho\) the inheritance probability or display the correct equality probability. |
| 25 | P0 | GEN:167,745, EC2:23 | Strict payback formula stated without a positive-gain condition. | TH:743. The quotient applies only when \(G>0\). Strict payback is impossible for \(G\le0\). | Add the positive-gain condition and infinite-payback branch. |
| 26 | P0 | S03:46,75, S09:172 | Remainder assignment independent of menu difficulty suffices for the stationary weighted-risk identity. | TH:684,709 assumes integrable regret and assignment independent of all task information. | Restore integrability and independence from all task information. |
| 27 | P0 | S04:34 | Every integer-grid maximizer converges to \(\sqrt{2/j}\). | TH:149–151 and S09:78 establish \(r^\star/\sqrt B\to\sqrt{2/j}\). The depth itself diverges. | Restore the missing normalization \(1/\sqrt B\). |
| 28 | P0 | S04:75–78, S09:137 | The noncommuting-limit conclusion holds over unspecified admissible integer depths. | TH:283 specifies the full divisor grid. A restricted grid containing only depth 2 contradicts the second limit. | Require the full divisor grid or explicitly require both the fixed benchmark and scaled competitor. |
| 29 | P0 | S05:26,31, S09:247–258 | Gamma marginal distributions suffice for the joint-mode population and bias argument. | TH:388 requires iid \(R_i\), independent of latent \(Z_i\), with fixed working shape. This independence is used in the posterior and moment factorization. | Restore the independence and fixed-shape assumptions. |
| 30 | P0 | S09:184 | The common variance when both selected groups miss is independent of \(\sigma\). | TH:786. The **double-miss event** is independent of \(\sigma\). The common variance equals \(e^{\sigma b}\). | Correct the independence assertion. Retain conditional error \(1/2\). |
| 31 | P0 | S09:198 | There are 254 rival supports. | TH:855–859. There are 127 other supports with two signs each, producing 254 signed rival hypotheses, plus one opposite-sign hypothesis on the true support. | Correct the hypothesis count description. The displayed union-bound constant is correct. |
| 32 | P0 | S09:200,270 | The delayed net-value inequality mixes normalized and raw units. The non-Gaussian score expansion is stated without its localization condition. | TH:877–881 gives normalized net value \(4[0.37109375-r_A(1)]-1\ge0.21938\). TH:585 requires \(c=O(t)\) for the score expansion. | Multiply the entire net-value expression by \(\Delta\) for raw units. Restore \(c=O(t)\) in the expansion. |

## 3. Exact interval-rounding audit

The generator reproduces the seven existing generated tables exactly when its data-construction statements are evaluated in memory. The rounding defects therefore originate in the generation logic.

### Table 2 — corrected primary intervals

| Direct control | Verified estimate | Manuscript CI | Required outward CI |
|---|---:|---|---|
| Adaptive likelihood | 0.406006 | [0.391331, 0.420680] | **[0.391331, 0.420681]** |
| Two-stage race | 0.469971 | [0.455296, 0.484645] | **[0.455296, 0.484646]** |
| Matched two-group | 0.493223 | [0.493223, 0.493223] | **[0.493222, 0.493223]** |
| Balanced likelihood | 0.497070 | [0.482396, 0.511745] | **[0.482395, 0.511745]** |
| Sign-balanced cube | 0.038574 | [0.023900, 0.053249] | **[0.023899, 0.053249]** |
| IID cube MAP | 0.041870 | [0.027196, 0.056544] | **[0.027195, 0.056545]** |

The matched control can alternatively be presented as an analytical point value with zero Monte Carlo uncertainty.

### Complete inventory of inward-rounded endpoints

Each listed lower endpoint requires a decrease of one unit in the last displayed decimal. Each listed upper endpoint requires an increase of one unit.

| File / quantity | Lower endpoint lines | Upper endpoint lines | Errors |
|---|---|---|---:|
| T2 — primary risks | 13, 14, 16, 17 | 11, 12, 17 | 7 |
| EC1 — stochastic risks | 22, 23, 28, 29, 32, 36, 38, 39 | 11–16, 18, 21–23, 25–31, 33–35, 38 | 29 |
| EC2 — analytical gain | 11, 13, 14, 18 | 15 | 5 |
| EC2 — named gain | 15, 19 | 15 | 3 |
| EC2 — analytical net value | 12, 16, 17, 19 | 12–16, 18 | 10 |
| EC2 — named net value | 12, 15–17, 19 | 14–16, 18 | 9 |
| **Total** | **26** | **37** | **63** |

The primary economic conclusions survive these corrections.

## 4. P1 findings

| ID | Severity | File:Line | Manuscript Claim | Raw Ground Truth | Required Fix |
|---|---|---|---|---|---|
| 33 | P1 | S07:15 | Lattice states described collectively as cold, support-only and signed. | Frozen `transfer.py:18–26` distinguishes calibrated from signed. The nine-mask calibrated lattice excludes the separate signed state. | Specify the respective three- and four-state vocabularies. |
| 34 | P1 | S07:15 | Exploratory post-hoc synthetic advance-menu comparison revealed reversals. | The designated Study 1 ledger and report contain no corresponding comparison. | Supply its frozen evidence reference or remove the unsupported result claim. |
| 35 | P1 | S07:32 | Wall-clock calibration and randomized pairings are described together. | R2:160 separates 1,350 warmed calibration observations from 1,350 randomized evaluation comparisons. | Distinguish calibration and evaluation samples explicitly. |
| 36 | P1 | EC3:31, GEN:797 | Three negative differences and zero upper-limit passes stated without fully specifying the statistic. | Three negative conservative **class** differences. Four negative DAG differences. Check 17 bootstrap upper limit is \(-0.000174345\), below zero. | Specify class point differences and class Student upper limits. |
| 37 | P1 | S03:9,15,102, S04:22 | Known-scale observation and MAP definitions omit some experimental qualifications. | TH:28,43,780 specifies observed design rows, fixed hypothesis-common scales and a fixed MAP tie rule. | Restore these qualifications. |
| 38 | P1 | S04:3, S08:15 | Strict-interior and deeper-design recommendations lack their full feasibility and signal qualifications. | TH:151,277,291,365,973. At \(b=0\) all supports tie. Integer feasibility matters. Typical conditional designs also favor greater fixed depth. | Qualify positive signal, admissible grids, conditional-design reversal and moment-score-only scope. |
| 39 | P1 | S05:3,46–50 | Statistical and acquisition results collectively described as requiring Gaussian replicates and binary CVaR loss. CVaR domain and fixed final means are implicit. | TH:613–627,684. The general frontier accepts integrable regret. Location cancellation requires fixed means and \(0\le\alpha<1\). | Restore the distinct experimental domains and cancellation assumptions. |
| 40 | P1 | S06:9,32–33, S09:200 | \(a_0(L)\) and point crossing calculations are insufficiently defined. | TH:865–875, R3:43. \(a_0(L)=e+(1/2-e)(L-2)/L\). Point crossings use \(P_g=0\). | Define the matched direct rule, \(a_0(L)\), and optimistic point-crossing convention. |
| 41 | P1 | S03:76,96, S06:9, S09:174,184,234 | Symbols \(G,V,r\) have colliding meanings. | \(G\) denotes both per-use gain and special group. \(V\) denotes both \(\operatorname{Var}(R)\) and \(\sum W_j\). \(r\) denotes depth and matched risk. | Assign distinct symbols or explicitly isolate local notation. |
| 42 | P1 | S09:196,258 | \(p_+\) is undefined and expansion coefficients lack explicit normalization. | TH:842 defines positive-sign conditional error. TH:469–483 gives coefficients for \(Ew/a\). | Define \(p_+\) and identify the normalized score. |
| 43 | P1 | S04:15, S09:304 | Profile-mixture likelihood compared directly with averaged invariant likelihood ratios. | TH:904 establishes equality up to a common hypothesis-independent factor and compares the profile with averaged component maxima. | State the common normalization before comparing likelihood values. |
| 44 | P1 | S06:47, S09:294 | Decoder source indexing and numerical-utility limitations are incompletely specified. | PR:168 indexes sources from zero. R8:30 preserves the separate utility’s unresolved P0-R1–R9 limitations and original failed audit disposition. | State zero-based indexing and explicitly confine numerical certification to the frozen Study 3 evaluation. |

## 5. Verified numerical ground truth

| Quantity | Independently verified result |
|---|---|
| Study 1 structure | 32 blocks, IDs 32–63, 128 shards, 106 cells \(=40+40+24+2\), \(M=24\) |
| Study 1 lattice differences | \(+0.04905\ [0.01320,0.08490]\), \(+0.07072\ [0.03180,0.10964]\), \(+0.09356\ [0.04496,0.14215]\) |
| Study 1 DCT | RMSE 0.5956 versus 0.3442, \(\Delta\mathrm{MSE}=+0.23622\ [0.19901,0.27343]\) |
| Study 2 corpus | 540 templates, 108 classes, 33 components, 76 shared exact DAGs across 11 nonsingleton components, preliminary crossing 26 DAGs across 7 components |
| Study 2 split | Development 30/150/8, confirmation 78/390/25, zero structural overlap |
| Study 2 timing | 1,612,800 tuning calls, cap 14.879 s, 750,909 calls in 14.868 s, 235/1,350 = 17.41% transfer fallbacks, 5.383 s setup |
| Study 2 sunk ordinary gaps | \(+0.069719,+0.073121,+0.079406\) |
| Study 2 diagnostics | Sign ranges 0.999248–1.0 and 0.512346–0.993261, skew differences −0.002657/−0.002623, benchmark 2.12194 |
| Study 3 design | 16,384 draws, 29 risks, 163,053,568 calls, \(\Delta=0.8305967021077252\), Hoeffding width 0.014674378368306727 |
| Study 3 primary | Transfer 0.108946, analytical width \(6.1705521\times10^{-20}\), minimum gain 0.282385, minimum loss 0.055697 |
| Study 3 cutoffs | Menu 0.2043 [0.1698, 0.2387], cube 1.0649 [1.0304, 1.0992] |
| Study 3 advance grid | 90 named, 90 analytical, 60 exact equivalences. Decisions 48 gains, 77 losses, 115 unresolved |
| Study 3 cheaper archive | \(M=12\) transfer upper endpoint 0.10923866653787687 |
| Study 3 delayed | Primary named payback [3,3], analytical [3,4]. At \(\rho=1,H=4\), analytical net [0.219380, 0.707897]\(\Delta\), named [0.642861, 0.707897]\(\Delta\) |
| Decoder verification | 0/256 errors at each archive size, implementation verification only |
| Lemma 1 | All 30 exact rational scores and six winning depths reproduced. Gaussian (8,8,16), Laplace (4,8,8) |
| Analytical constants | Both replication optima, crossover bounds, sign-error floor, archive-error bounds and minimax regret 0.09702283392025518 reproduced |

## 6. Mandatory ruling and integrity checks

| Boundary | Verdict | Evidence |
|---|---|---|
| P0-W1 — comparator distinction | **FAIL** | Finding 11. |
| P0-W2 — primary and sensitivity | **FAIL** | Findings 12, 18–21. Both underlying materiality decisions remain correct. |
| P0-W3 — full inheritance separation | **FAIL** | Finding 13. The explicit brackets in S03:118–127 and S06:36 are correct. |
| P0-W4 — denominators and timing | **FAIL** | Findings 15, 22, 25. Grid counts and decoder interpretation pass. |
| P0-W5 — narrow statistical and operational scope | **FAIL** | Findings 10, 16, 38–39. Confirmation exclusion is preserved. |
| Figure 1 theorem numbering | **PASS** | Existing compiled `main.aux` and Figure 1 PDF confirm `Prop. 1 & Thm. 2` and `Thms. 3--5`. |
| TeX double-blind anonymity | **PASS** | All 18 specified TeX files scanned. No identifying author information, institutional affiliations, personal emails, usernames or local paths found. |
| Protected Git status | **PASS** | Empty across all 59 tracked protected files. |
| Protected Git diff against `fceb0cc16f372409a094aada56deffe818d939b8` | **PASS** | Empty working-tree and cached diffs, exit code 0. |
| Repository-wide Git status | **FAIL** | Modified `workflow/loop_active.json` and untracked manuscript/workflow paths. No protected-source changes. |

**Supplement anonymity warning:** `GEN:28` contains an identifying absolute home-directory path. This lies outside the explicitly requested TeX anonymity scan, but must be removed before distributing that script through the anonymous supplement promised in `main.tex:86`.

**Source resolution:** The ruling was located under `batch_008_study3_and_code_stage_closure/attachments/Paper4_R8_Ruling.md`. The equivalent frozen split manifest is `data/mmlib100_manifest.json`. Protected source definitions and the pinned preregistration were consulted for parameters absent from the compact ledgers.

**Read-only compliance:** All calculations ran in memory or stdout. No files were edited, created, regenerated or deleted. No simulation, confirmation evaluation or manuscript compilation was performed.