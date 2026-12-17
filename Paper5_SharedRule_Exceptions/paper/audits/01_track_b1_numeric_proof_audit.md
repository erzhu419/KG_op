# Track B1 — Independent Technical Audit

## 1. Overall verdict

**FAIL — P0 = 0, P1 = 20, P2 = 12**

| Severity | Count | Classification |
|---|---:|---|
| P0 | 0 | Central result invalidation, corrupted primary results, or double-blind identity disclosure |
| P1 | 20 | Material mathematical, numerical, methodological, or reproducibility defect |
| P2 | 12 | Local proof imprecision, reporting inconsistency, rounding, or presentation defect |

**The primary economic results survive independent verification.** The principal concerns are overstated theoretical guarantees, incorrect interpretations of experimental results, several discrepancies between the described and implemented policies, and incomplete evidence for independent replication.

The numerical generation pipeline is substantially stronger than the surrounding prose. All seven generated table fragments and the numerical verification ledger reproduced exactly in memory from the available archived reports.

No files were created, modified, or deleted during this audit.

### Verification boundary

Two requested input locations differ from the available archive.

| Requested input | Actual audit source |
|---|---|
| `study1_eval_1712dd6c/study1_eval_report.json` | `study1_prod_1712dd6c/eval_summary/study1_eval_report.json` |
| `study2_dev_eval_bank.json` | `study2_dev_power_audit_17f64152.json` and `study2_dev_freeze_manifest.json` |

The archived aggregate reports support independent numerical reconciliation. Missing underlying simulation records prevent complete bootstrap and trajectory-level replay. Finding B1-20 addresses this limitation.

## 2. Detailed findings

File references below use the unique section filename prefixes under `paper/sections/`. EC01–EC05 denote the corresponding electronic companion files.

### A. Mathematical validity and proof integrity

| ID | Severity | File & line | Exact issue | Verified ground truth | Concrete fix |
|---|---|---|---|---|---|
| B1-01 | P1 | 03:13–18 | Theorem 1's interpretation claims zero sampling is warranted at small exposure and inspection cannot improve fit-only when \(y\le1\). | These conclusions exceed rate optimality. At \(M=64,r=1,x=4096,\Delta=.2,y=1\), binary-randomized inspection with barriers \((2,21)\) reduces worst-orientation risk from 81.851 to 74.017. | Describe the regimes as rate-optimal constructions. Remove categorical finite-sample dominance claims. |
| B1-02 | P1 | 04:10–14, EC01:67–71 | Theorem 2 extends an exact-vector expected-sample lower bound to every clean prototype without restricting the observation law. Its first expression also divides by zero at \(x=0\). | The proof establishes the binary-submodel bound. At \(M=64,\Delta=.2,\delta=.05\), an admissible uniform-correctness policy can use 1,280 observations on deterministic clean observations, below the asserted 2,091.421. | Specify the binary law or supremum over observation laws. Rewrite the first bound as \([x e^{-\kappa R_0/M}/2-R_0]_+/M\). |
| B1-03 | P1 | 04:49–55, EC01:97 | Theorem 3 presents the inspection guarantees after both branches of the policy. | At \(y\le1\), \(a,b\) are undefined and inspection is skipped. A fitted mismatch is retained with probability one. | Restrict both displayed inspection guarantees to \(y>1\). Give a separate fit-only risk bound and define misses relative to fitted-sign mismatches. |
| B1-04 | P1 | 04:46 | The linear log-bet reportedly loses roughly half the available KL drift. | At \(\Delta=.2\), linear drift is 0.0201355 and exact binary likelihood drift is 0.0810930. The retained fraction is 24.83%. | Report a **75.17% drift loss**. Distinguish drift ratios from realized economic-risk ratios. |
| B1-05 | P1 | 04:65, EC01:109–111 | The shortened-fit and exact pooled-grid derivations omit essential qualifications or terms. | The binomial fit-error calculation requires binary observations or binary randomization during fitting. The pooled expression omits the one-time \(\Delta^2n\) fitting charge, fit-vote tie treatment, and barrier reversal on fitted mismatches. | Restore the complete summation from `docs/theory_proofs_v1.md:676–716`. Specify binary randomization in both stages and add the fitting charge once. |
| B1-06 | P1 | 06:67–73, EC02:44–52 | Corollary 3 partitions \(A\) over finite stopping times without excluding \(\tau=\infty\). | The finite disjoint union equals \(A\cap\{\tau<\infty\}\). The claimed equality under \(Q\) need not hold. The final lower bound remains valid. | Apply the corrected inequality and edge-case conventions given below. |
| B1-07 | P1 | EC03:23–31 | Lemma EC.1 asserts a finite expected crossing time while allowing permanent release failure. | A positive probability of permanent failure before crossing can produce infinite visible crossing time. The lifetime FWER argument survives under the stated latent-process coupling. | Require continued informative observations for the power bound, or formulate that bound for a latent continuation process. |
| B1-08 | P1 | EC03:40–51 | Theorem EC.1 omits explicit correctness at the reference parameter \(\theta\). Its subsequent asymptotic optimality claim lacks a proof. | Correctness exclusively over separating alternatives permits a zero-cost policy when there is one alternative. Data processing requires correctness under both laws. | Require uniform correctness on the reference and alternatives. Specify the independent binary one-flip experiment and prove the joint stopping-time asymptotics. |
| B1-09 | P1 | EC03:56–60 | Theorem EC.2 states an unrestricted \(O(M\log(1+y))\) misalignment guarantee. | The fallback incurs the FWER surcharge from Theorem 1. Taking \(r=1,x=16M^2,\Delta=1/M,\alpha_F=e^{-M^2}\) can satisfy the diagnostic guard while a forced fallback costs order \(M^2\). | Restrict to \(y>1\), impose \(r\log(M/\alpha_F)=O(M)\), define fallback thresholds at the reserved level, and distinguish total risk from residual inspection cost. |
| B1-10 | P1 | 04:89–93, EC01:122, 02:57 | Gap misspecification is described as necessarily violating nominal error control for every smaller gap. | At true gap 0.1999 and barriers \((12,31)\), false-change probability is \(3.4722\times10^{-6}<1/262144\), and miss probability is \(0.0077266<1/128\). | State that validity is no longer guaranteed and actual error can exceed the nominal level. Preserve the demonstrated weak-gap failure. |

### B. Study 1 experimental reporting

| ID | Severity | File & line | Exact issue | Verified ground truth | Concrete fix |
|---|---|---|---|---|---|
| B1-11 | P1 | 05:11–15,44, EC04:18 | Comparator implementation and tuning grids are misdescribed. | Contextual R&S considers batches of 1, 8, 32 and 128, tuning the prior and pilot. CUSUM tunes the barrier, horizon and no-inspection option. The three named methods account for 2,164 configurations. The remaining 266 belong to the additional fixed-rule baseline. | Correct the method descriptions and configuration breakdown. Report 64 development roots per stratum, equivalent to 128 per primary two-stratum anchor. |
| B1-12 | P1 | 05:10,44 | The pooled-grid advantage is attributed causally to surrendering conditional FWER protection. | Both the tuned and fixed pooled policies reuse observations. At the primary anchors, their relevant difference includes the override multiplier, 1 versus 2. The experiment does not isolate the effect of statistical protection. | Report the observed policy differences and the absence of an established conditional guarantee. Remove the causal attribution. |
| B1-13 | P1 | 05:46, EC04:10 | Panel B reports nonexistent prototype counts and calls the largest fitting example a 32-prototype library. | The 36 cells contain \(K=4\) in 12 cells and \(K=16\) in 24. The 35,284-block result uses \(K=16\). \(K=32\) would require 37,607 blocks. | Replace the grid with \(\{4,16\}\) and identify the maximum example as a 16-prototype library. |
| B1-14 | P1 | 05:48, EC04:32 | The 64.50% family false-change probability is compared directly with 499 and 561 coordinate mistakes per 512 roots. | These statistics have different denominators and events. The one-flip total includes 497 false changes and 64 misses. | Compare the theory with roots experiencing at least one weak-site false change under matching conditioning, or remove the claimed empirical agreement. |
| B1-15 | P1 | 05:50, `tables/ec_tab_study1_panels.tex:37–39` | The \(1.19\times\) LP ratio is attributed to coupled joint probes. | At \(\delta=10^{-8}\), genuine joint probing at price 1.5 yields **2.109819×**. Prices 32 and 48 select independent singleton procedures and yield 1.189343× and 1.186239×. | Report 2.11× for joint probes and 1.19× for singleton procedures. Separate the finite experiment from the asymptotic claim. |

### C. Study 2 economic conclusions and reproducibility

| ID | Severity | File & line | Exact issue | Verified ground truth | Concrete fix |
|---|---|---|---|---|---|
| B1-16 | P1 | `main.tex:63` | The abstract reports “up to 99.35%” absorption of static refitting gains. | Expanded P at \(b=4,H=3650\) gives 99.35327%. At \(b=1\) and the same exposure the fraction is **99.40767%**. | Specify the reference cell explicitly or report 99.41% for the larger observed fraction. |
| B1-17 | P1 | 01:32, 07:111, 08:12 | The discussion assigns the CPU-repricing ranking reversals to the wrong policies. | Contextual R&S already beats Pooled Override and Local VA by 12,772 and 20,796 normalized units. Transfer + VA already beats Local VA by 986. Refit + VA exhibits both normalized-to-measured reversals. | Identify Refit + VA as the policy with both reversals. Report that Contextual R&S retains its lead and Transfer + VA reverses against Pooled Override only. |
| B1-18 | P1 | 07:111 | The break-even exposure \(H^*=2352.7\) and 1.55× price multiplier are juxtaposed with measured-CPU results without identifying their pricing basis. | Against Pooled Override, normalized \(H^*=2352.70\), normalized plus controller \(H^*=2391.18\), measured CPU \(H^*=7661.70\). The 1.5514× threshold uses normalized charges. | Label each break-even by pricing convention and distinguish the measured-CPU reversal from the normalized-price sensitivity calculation. |
| B1-19 | P1 | 06:94, 07:82,111 | The selected pooled comparator and studentized patch evidence are mischaracterized. | Primary Pooled Override uses zero fit and B1 directly. At \(H=365\) it also skips overrides, reproducing static Transfer. Of 199 primary VA patches, **125** fall in the stated 15–50 standard-error interval, 73 exceed 50 and one is negative. | Disclose the selected comparator variants. Replace the studentized claim with the verified distribution and identify nine distinct oriented sites behind the repeated patch actions. |
| B1-20 | P1 | EC05:45, archive inventory | The claimed accompanying byte-replay archive could not be substantiated from the available files. | The 150 Study 1 production root ledgers, Study 2 sealed decision rows, 96 evaluation arrays and named development bank were unavailable locally. Aggregate reports, hashes and prior verification records were available. | Supply or identify the anonymized replay bundle, publish an exact input inventory and verify it against the archived hashes before submission. |

### D. Secondary precision and presentation defects

| ID | Severity | File & line | Exact issue | Verified ground truth | Concrete fix |
|---|---|---|---|---|---|
| B1-21 | P2 | 03:30–36 | The exception lower-bound sketch reuses \(z\) without redefining its expectation. | The block-prior argument uses \(z=\Delta^2\mathbb E_{\rm prior}N\). | Define \(z\) explicitly as in EC01:40. |
| B1-22 | P2 | 03:46,52,54, EC01:48 | Conditional failure loss, capped-threshold equality and logarithmic order are imprecise. | Failure loss can equal \(x\). Its unconditional contribution is bounded by \(x/(1+x)\). Capped terminal loss is \(\le M\). Uniform order near \(y=1\) requires \(\log(1+y)\). | Correct the conditioning, inequality and order notation. Retain the FWER surcharge qualification. |
| B1-23 | P2 | 01:17, 04:64–65, `tables/tab2_theory_benchmarks.tex:11–16` | Nearest rounding is presented as a strict certified inequality or exact equality. | The Corollary 1 bound is 1,797.83530985. The shortened-fit FWER bound is 0.00320777237. | Use \(R_1\ge1797.83\) or approximately 1797.84. Use \(\le0.003208\) for the FWER bound. Add a rounding note to Table 2. |
| B1-24 | P2 | 04:93, EC04:32 | A rounded critical threshold and rounded exit probability are used inside precise claims. | \(\Delta_{\rm crit}=0.100679426426\). The value 0.10069 lies below 0.1007 yet above the cliff. Literal \(1-(1-.03184)^{32}\) rounds to 64.49%. | Use the exact critical expression and evaluate the family rate with \(e=0.031843369344\), giving 64.497415%. |
| B1-25 | P2 | EC02:19 | The inventory induction asserts that no-rush ordering always restores position to at most \(T_i\). | A previous emergency surplus can persist. The post-order position is bounded by the maximum of the old position and \(T_i\). | Prove the regular-pipeline bound and the combined \(T_i+\theta_i\) invariant separately. |
| B1-26 | P2 | EC03:67–74 | Budget-displacement proof leaves necessary conventions implicit. | The displayed expectation argument requires nonnegative exposures and loss envelope, zero excess losses on nonswitches, and a consistently defined reduced-budget reference. | State these conditions and define precisely which costs enter \(S\). |
| B1-27 | P2 | 05:35,40, EC04:12, `generate_figures.py:135,366` | Figure 2 overstates its panel coverage and conflates declared with realized exception counts. The shortened-fit comment reverses barrier terminology. | Figure 2 displays Panel A. Both strata have declared \(r=1\). The \(y=1\) boundary observations come from Panel A. The shortened barriers are upper 9 and lower 21. | Label realized flips \(r_{\rm act}\), identify the borrowed boundary cells and correct the script comment. |
| B1-28 | P2 | 01:32, 06:51,79,84 | Support tightening and long-exposure feasibility counts are overstated. | Median tightening factors range from 2.60 to 4.06. The 112–588 figures measure radii. At \(H=36500\), directional counts are B \(5/4\), E \(3/4\), P \(4/4\). | Use 3–5 sites per orientation and identify support radii. Describe the plotted threshold as dashed. |
| B1-29 | P2 | 02:58–60, 06:79,92–94, 07:20 | Materiality target, error allocation and reference signal are insufficiently specified. | The target is \(\mathbb E[Z_s]>0\). Local Betting uses \(0.05/m_e\). The screen uses \(g_*=0.01K_{\rm size}\), with \(K_6=7377.09375\) and \(K_{12}=11755.0015625\). | Supply the scales and use the expectation and familywise-error notation consistently. |
| B1-30 | P2 | 06:12,15, EC05:3,14–15,25 | The promised complete DES specification omits operational parameters and inaccurately describes incumbent rationing and transfer calibration. | Incumbent allocation uses a common artificial tier. Priority allocation uses actual penalties. Transfer selection uses pooled development results after hyperparameter validation. | Document the actual allocation, target, capacity, emergency-cap and demand-generation equations. Separate transfer estimation from validation. |
| B1-31 | P2 | 07:48,61,68,78,105–107 | Several displays mix rounded arithmetic, inspection-only and total pairs, or figure and table coverage. | \(2983.546=784.197+2199.349\). Long-exposure post-fit counts are 14,336 on B and 4,096 on P. Conservative submaterial percentages are 85.94%, 95.68%, 98.58%. Figure 4 covers three expanded-library combinations. | Correct the arithmetic, distinguish post-fit and total counts, round lower bounds downward, and specify display coverage. |
| B1-32 | P2 | 06:40,66, compiled PDF | Two hyperlink destinations precede their theorem headings by one physical page. | Thirteen links to Lemma 2 land on page 18 instead of 19. Eight links to Corollary 3 land on page 19 instead of 20. Printed numbering is correct. | Keep theorem anchors and headings together across page breaks and rebuild the PDF. |

## 3. Special proof audit — Corollaries 2 and 3

### Corollary 2 — PASS

The pointwise sharpness proof is mathematically correct.

For any admissible null \(Q\), the nonnegative shifted variable \(Z+B\) gives

\[
Q(Z\ge g)
\le \frac{\mathbb E_Q[Z+B]}{B+g}
\le \frac{B}{B+g}.
\]

Independence then bounds the probability of \(n\) consecutive qualifying observations by \((1+g/B)^{-n}\).

The proposed randomized rejection probability

\[
\rho=\min\{1,\alpha(1+g/B)^n\}
\]

therefore controls size and attains the power ceiling under \(P=\delta_g\).

The restriction **\(0<g\le U\)** is necessary for the point-mass alternative and is explicitly present in both the statement and proof. The endpoint \(g=U\) is valid.

### Corollary 3 — Correct conclusion, defective stopped-event equality

The correct event identity is

\[
\bigsqcup_{t=0}^{\infty}
\left(A\cap\{\tau=t\}\right)
=A\cap\{\tau<\infty\}.
\]

Consequently, with \(c=\log(1+g/B)>0\), the proof should use

\[
\begin{aligned}
\alpha
&\ge Q(A)\\
&\ge \sum_{t=0}^{\infty}Q(A\cap\{\tau=t\})\\
&\ge \mathbb E_P[\mathbf1_A e^{-c\tau}]\\
&\ge \mathbb E_P[\mathbf1_A e^{-cN}]\\
&\ge p\,e^{-c\mathbb E_P[N\mid A]}.
\end{aligned}
\]

The final step uses conditional Jensen for \(p>0\).

| Edge case | Audit result |
|---|---|
| \(\tau=\infty\) | The corrected inequality remains valid with \(e^{-c\infty}=0\). |
| \(\mathbb E_P[N]=\infty\) | The sample-size lower bound holds trivially. |
| \(P(A)=0\) | Define the right-hand side by continuity as zero. Avoid conditional division. |
| \(0<p\le\alpha\) | The positive-part lower bound is zero. |
| Complete batching | Valid because \(N\ge\tau\) pathwise. |
| \(N\) depends on future batch completion | Valid. The Jensen argument requires integrability and the pathwise inequality. It does not require \(N\) to be a stopping time. |

The resulting bound is preserved exactly.

\[
\boxed{
\mathbb E_P[N]\ge
\frac{p[\log(p/\alpha)]_+}{\log(1+g/B)}
}
\]

The economic necessity conclusion also survives.

## 4. Summary of passed checks

### 4.1 Exact theoretical calculations

Independent Python calculations reproduced the theoretical benchmarks, including binary Wald risks, integer barriers, local minimax optimization and the exact pooled-grid comparisons.

| \(M\) | Optimal \(h^*\) | \(V_{\rm loc}\) | \(U_{\rm tilt}\) | Uniform separation |
|---:|---:|---:|---:|---|
| 16 | 15 | 57.113820 | 66.63157 | No |
| 32 | 19 | 136.265094 | 119.05894 | Yes |
| 64 | 22 | 316.557480 | 232.928 | Yes |
| 128 | 26 | 720.931182 | 479.16831 | Yes |

Additional verified results include the following.

- Theorem 1's central minimax rate and constructive upper-bound order.
- Theorem 2's positive-exposure adaptation inequality and Corollary 1's sharper lower bound.
- Proposition 1's exact minimax formula, including the zero-barrier case.
- Theorem 3's exponential-supermartingale argument and inspection-regime bound.
- Shortened-fit \(M=16\) risks of **40.536066** and **49.584535**.
- Fixed analytical pooled-grid wins in **8/8** binary comparisons.
- Proposition 2's critical threshold and negative-drift nontermination argument.
- At \(\mu=.05\), \(g_+=-0.01027437\), \(g_-=-0.03054762\).
- Weak-site completion upper bound of approximately \(8.35\times10^{-33}\).
- Exact weak-site family false-change probability of **64.497415%**.
- Lemma 1's centering identity, Lemma 2's final support envelope and Lemma 3's mixture-based power ceiling.
- The hidden-vertex obstruction and simultaneous primitive-confidence-region reuse argument.

### 4.2 Study 1

**Campaign totals reconcile exactly.**

| Quantity | Verified |
|---|---:|
| Experimental cells | 150 |
| Cell–root pairs | 125,952 |
| Completed method executions | 1,158,144 |
| Analytical nontermination records | 1,024 |
| Runtime failures | 0 |

All four primary contrast means and archived confidence endpoints agree with the manuscript tables.

| Contrast | Paired mean | 98.75% CI | Exact-Tilt difference | Exact-Tilt 98.75% CI |
|---|---:|---|---:|---|
| C1 | −24.832 | [−47.809, −2.967] | −22.035 | [−45.971, −0.515] |
| C2 | −139.220 | [−152.615, −125.949] | −136.423 | [−146.855, −127.918] |
| C3 | −109.368 | [−177.616, −45.324] | −124.652 | [−201.100, −52.480] |
| C4 | −267.840 | [−307.949, −224.045] | −283.124 | [−311.142, −263.000] |

| Contrast | Single-coordinate CP upper | Full-vector CP upper |
|---|---:|---:|
| C1 | +16.443 | +1,239.332 |
| C2 | −106.538 | +1,116.350 |
| C3 | +31.078 | +9,734.184 |
| C4 | −147.642 | +9,555.464 |

The full-vector sensitivity result is correctly reported as **0/4**.

The factorized ablation values of 95.45%, 4.55% and 9.76% reconcile. The numerical Panel B–G table entries also reconcile, subject to the design descriptions and interpretation defects identified above.

### 4.3 Study 2

| Check | Verified result |
|---|---|
| Development / confirmation networks | 32 / 32 |
| Factorial confirmation cells | 54 |
| Physical confirmation pairs | 11,042,816 |
| Physical trajectories | 22,085,632 |
| Development candidate configurations inspected | 3,294 |
| Policy–cell cost records reconciled | 1,110 |
| Primary fitting split | 61/64 B1, 3/64 B2 |
| Exact binomial interval | [0.98%, 13.09%] |
| Bootstrap atom | 4.630108% |
| Saving in basis points | 6.44 |
| Tranche-2 share | 94.73% |
| Design win counts | 42/54, 43/54, 6/54, 0/54 |
| Expanded B minimum Hamming distance | 8 |
| Empirical distances | 22, 10, 16, 14 |

**Primary adjudication is numerically correct.**

| Refit + VA minus | Mean | Nominal 95% CI | Bonferroni 98.333% CI |
|---|---:|---|---|
| Transfer | −25,800.834 | [−26,486.651, −24,975.074] | [−26,610.952, −24,760.746] |
| Refit Only | −27,334.501 | [−27,832.246, −26,860.091] | [−27,940.291, −26,757.943] |
| Transfer + VA | +1,333.789 | [+784.197, +2,057.975] | [+784.197, +2,263.911] |

The three-part decomposition reconciles at displayed precision.

\[
784.197+175.899+373.693=1,333.789.
\]

Independent reconstruction also confirmed the primary root-level contrast means, optimization variance components, evaluation variance components and leave-one-root-out endpoints.

**The prespecified combined economic criterion remains unmet.**

#### Interaction, certification and materiality

| Check | Verified result |
|---|---|
| Expanded-library \(J\), B / E / P | −199.877 / 0 / +617,826.624 |
| Reference expanded-P absorption | 99.35327% |
| Development support reductions | 65.5%, 61.6%, 75.4% |
| Tightened median radii | 587.7, 111.7, 154.2 |
| Development maximum ceilings | 0.2464, 0.1289, 0.4928 |
| Primary confirmation ceiling | 10.03% |
| Complete certification abstention | 42/54 cells |
| Standard certified patches | 0 |
| Primary pairs and cost saved | 32,448 / 199,058 |
| Simultaneous Reuse crossings | 1,615 across 20 cells |
| Fit crossings / mandatory tail | 0 / 0 |
| Within-batch overshoot | 4,760 across the reported 3,456 rows |
| Materiality adjudication | 24 supported, 34 contradicted, 102 unresolved |
| Unresolved percentage | 63.75% |
| Primary VA unresolved actions | 199/199 |
| Repeated patch actions | 148,809 |
| Contradictions | 7 from 2 distinct oriented sites |

The support and power calculations were checked across the 80 eligible development sites, including directional ceilings and exposure changes.

#### Submaterial opportunity and pricing

The seven-site accounting reconciles exactly at displayed precision.

\[
29,228.910+24,224.753=53,453.663.
\]

The underlying lower-bound capture fractions are 85.94646%, 95.68556% and 98.58858%. The manuscript uses nearest rounding, which requires qualification when introduced with “at least.”

| Comparator | Normalized | Plus controller CPU | Measured CPU |
|---|---:|---:|---:|
| Pooled Override | +8,371.407 | +8,123.082 | −25,887.304 |
| Local VA | +347.793 | −200.973 | −55,430.201 |

The measured-CPU contrast against Contextual R&S is correctly reported as +19,578. The \(H=365\) difference of +59.2 also reconciles, subject to the comparator configuration disclosure in B1-19.

#### Fast control

| Quantity | Verified result |
|---|---:|
| Physical pairs | 137,216 |
| Time per pair | 0.6299 ms |
| Refit + VA mean pairs | 15.19 |
| Local Betting mean pairs | 1,943.25 |
| Refit + VA cost range | 34,673.4–34,721.5 |
| Local Betting cost range | 34,822.8–40,970.9 |

### 4.4 Script integrity and numerical generation

| Check | Result |
|---|---|
| Complete inspection of both generation scripts | PASS |
| Hardcoded empirical result arrays | **0 detected** |
| Archive-root CLI configuration | PASS |
| `PAPER5_ARCHIVE_ROOT` environment configuration | PASS |
| Individual Study 1, development and confirmation directory overrides | PASS |
| Generated TeX fragments reproduced in memory | **7/7 byte-identical** |
| `verify_numbers.json` reproduced in memory | **Byte-identical** |
| Numeric leaves in verification ledger | 2,125 |
| Figure numerical inputs represented in verification ledger | 428 |
| Signed numerical tokens reconciled between generated tables and PDF | 766 |
| Embedded figure PDF streams reconciled | **5/5** |
| `git diff --stat 17f64152 -- src/` | **Empty** |

The figure audit additionally checked plotted theoretical curves, normalized risk ratios, support quantiles, interaction estimates, confidence intervals and pricing bars against their numerical sources.

The generators contain design constants, mathematical parameters, labels and plotting coordinates. I found no hand-entered empirical result arrays.

### 4.5 Internal numbering and references

| Check | Result |
|---|---:|
| Compiled labels inspected | 112 |
| Distinct referenced labels | 61 |
| `\ref` occurrences | 206 |
| `\eqref` occurrences | 29 |
| Undefined references | 0 |
| Incorrect printed reference numbers | 0 |
| Incorrect physical-page hyperlink destinations | 21 |

The compiled numbering correctly covers Theorems 1–3, Corollaries 1–3, Lemmas 1–3, Propositions 1–2, Tables 1–6, Figures 1–5, and the electronic companion's separately numbered results and tables.

### 4.6 Double-blind anonymization and code-agent scar scan

The scan covered all 21 manuscript TeX files, including generated tables, and the complete 50-page `pdftotext` extraction.

| Scan category | TeX findings | PDF findings |
|---|---:|---:|
| Identifying author or affiliation disclosures | 0 | 0 |
| Email addresses and GitHub identifiers | 0 | 0 |
| Local filesystem paths | 0 | 0 |
| Commit SHAs | 0 | 0 |
| Cluster hostnames and scheduler names | 0 | 0 |
| Script and JSON filename scars | 0 | 0 |
| Internal Phase / Tier terminology | 0 | 0 |
| LLM and named code-agent terminology | 0 | 0 |
| Listed internal solver and policy nicknames | 0 | 0 |
| Internal experiment and network identifiers | 0 | 0 |
| Literal currency dollar signs | 0 | 0 |

The PDF author metadata is blank. The affiliation placeholder is anonymous. The supplied round-one PDF matches the current compiled manuscript PDF.

**Main-body length passes.** The discussion ends on physical page 31, References begins on page 31, and the electronic companion begins on page 34. The main body is within the 32-page limit.

## 5. Final disposition

| Audit dimension | Verdict |
|---|---|
| Primary empirical numerical integrity | PASS |
| Generated table and figure integrity | PASS |
| Mathematical proof rigor | FAIL |
| Experimental method descriptions | FAIL |
| Economic interpretation consistency | FAIL |
| Independent raw-data reproducibility | INCOMPLETE |
| Double-blind anonymization | PASS |
| Printed numbering and references | PASS |
| Main-body page limit | PASS |

**Submission recommendation — withhold Track B1 clearance.**

The underlying numerical evidence supports the principal empirical conclusion. Clearance requires correcting the mathematical scope and stopped-event argument, reconciling the reported methods with their implementations, repairing the economic interpretations, and establishing access to the claimed replication materials.

No experimental rerun is presently indicated by the verified numerical results.