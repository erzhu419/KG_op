VERDICT: FAIL  
P0_COUNT: 1  
P1_COUNT: 18  
P2_COUNT: 15

## P0 — Invalid theoretical guarantee

1. **`sec3_theory.tex:117`, `ec1_proofs.tex:115` — Theorem 5.** The proof claims domination of \(m^\circ\) also establishes domination of \(m^\dagger\), preserving the sharp tail guarantee. Counterexample: uniformly permute five losses of \(0.6\) and 55 zeros at cutoff 0, with all losses zero at \(F=1\). For \(n=59,\alpha=0.05\), \(m^\circ=0\) because \(3\le3\), while \(m^\dagger=1\) because \(2.4>2\). Constant cutoff 0 satisfies the stated hypothesis, yet at \(s=0.05\) the tail probability is \(5/60>4/60\). The expected-loss guarantee survives. The claimed sharp-tail preservation fails.

## P1 — Material discrepancies

1. **`sec3_theory.tex:27,30`, `ec1_proofs.tex:19` — Theorem 1(ii-b).** The proof assumes nonincreasing observable terminal loss curves, absent from the explicit theorem hypotheses. With \(n=19,\alpha=.05,F=2\), zero true losses and one observable row changing from \((1,1,0)\) to \((0,1,0)\), the cutoff falls from 2 to 0 despite an unchanged floor of \(1>A_{\rm bud}=0\). The implemented prefix-minimum protocol excludes this counterexample.

2. **`sec3_theory.tex:63,73`, `ec1_proofs.tex:41` — Theorem 2(ii).** Independent full-index indicators do not establish the asserted binomial distribution for every sublevel count. With \(F=2,n=2,\delta=p=.5\), independent full flags and a common fair bit determining all nonfull indices, the true probability of cutoff \(\le0\) is \(1/8\). The manuscript formula gives \(1/16\).

3. **`sec3_theory.tex:87`, `ec1_proofs.tex:49`, `ec3_algorithms_contracts.tex:26–28` — Theorem 3 execution inconsistency.** The claimed DeferDF counterexample requires 236 probes. After 57 first hits, \(u_{(57)}=7\). Each trailing first miss sets \(l_i=8\), making the remaining three queries on that row ineligible under the written algorithm. Its eligibility rule permits at most 230 probes on that path.

4. **`ec1_proofs.tex:106–111` — Theorem 4(ii), saturated-loss regime.** For \(b\ge1\), the displayed inclusion requires \(L>1\), whereas the actual implication is \(L=1\). Exchangeability of clipped curves also fails to establish exchangeability of the unclipped exceedance count \(K^\dagger\). For example, with three randomly positioned saturated rows among 60, excess \(M_{\rm sev}\) on calibration highs and \(2M_{\rm sev}\) on a test high, the asserted inequality gives \(3/60\le3/3600\). The stated bound survives a saturated-loss count. The equality construction also gives calibration sum \(K^\star-1\) in this regime, rather than \((K^\star-1)(b+\varepsilon)\).

5. **`sec3_theory.tex:117,134`, `ec2_counterexamples_prior.tex:7` — Incorrect exact permutation probability.** Manuscript \(0.05168\). Independent exact hypergeometric enumeration gives
   \[
   \frac{3,559,597}{62,739,600}=0.0567360486837659.
   \]
   The smaller-cutoff counterexample still violates \(0.05\). Taking the larger cutoff preserves retention, so the categorical cross-sample-size prohibition exceeds what the counterexample establishes.

6. **`ec1_proofs.tex:69,73` — Proposition EC.2.** The stated Whole head start can be negative. With \(n=59,k=57,v=0\) and upper endpoints \(56\times1,3,15,15\), the hypotheses hold, but \(s'=1,h'=3\) gives \(F_{\rm lead}=-1\). Removing fixed maxima also requires checking whether the rank is already resolved, as recorded in `decision.md:32,49`.

7. **`ec1_proofs.tex:77–81` — Proposition EC.3.** The erasure equivalence fails at boundary cutoffs. For \(n=k=h=1\) and interval \([F,F]\), the claimed safe upper-erasure threshold is zero. Erasing the sole upper bound by resetting it to \(F\) preserves the rank. The analogous lower-bound failure occurs at \([0,0]\).

8. **`ec3_algorithms_contracts.tex:28` — Incorrect binary-search midpoint.** Manuscript \(\lfloor(l+u)/2\rfloor\). `OR_UPGRADE_PREREGISTRATION.md:52` specifies \(\lfloor(l+u-1)/2\rfloor\). For interval \([0,2]\) with all hits, the respective probe counts are two and one.

9. **`ec3_algorithms_contracts.tex:23–25,32–34` — Calibration initialization and fallback.** The algorithm leaves valid wide-bracket CRC witnesses without a defined \(u_i\), omits the negative-budget fallback, and fails to specify the registered three-probe CRC acquisition rule. `OR_UPGRADE_PREREGISTRATION.md:52–65` distinguishes screening, unscreened searches and all valid CRC witnesses. `report.json:1` records R08/Sioux Screened-Whole pin counts of 4/54 against DeferDF counts of 0/0 and 12/12 DeferDF probes.

10. **`ec3_algorithms_contracts.tex:7–12` — Incomplete experimental formulation.** The displayed FC-MCNF formulation omits strong forcing. `OR_UPGRADE_PREREGISTRATION.md:7,23` explicitly includes and verifies strong forcing. This changes the LP relaxation relevant to the reported LP gaps.

11. **`ec3_algorithms_contracts.tex:44` — Online clock boundary.** The algorithm computes the warm start before or alongside clock initialization. `OR_UPGRADE_PREREGISTRATION.md:21` starts the clock before retrieval, feature computation and inference, charging LP completion and model construction.

12. **`sec2_model_contracts.tex:25,30,39`, `sec4_policies_protocol.tex:16`, `ec3_algorithms_contracts.tex:47–48,59` — Certification protocol mismatch.** The manuscript describes zero-tolerance primal verification and scoped restricted predicates without fully distinguishing no-fixing fallback. `OR_UPGRADE_PREREGISTRATION.md:23–32` permits \(10^{-6}\) input residual and integrality tolerances with repair, applies zero tolerance to gap comparisons, and uses the global predicate on unfixed fallback. `report.json:1` records 29 global R08 HiGHS Screened-Whole certificates. `decision.md:33` separately records R13's one-ULP allowance and floating-point comparisons.

13. **`sec4_policies_protocol.tex:19`, `ec3_algorithms_contracts.tex:65` — Selector and sunk-cost accounting.** The manuscript introduces a post-probing decision and states downstream abstention sets \(A_g=0\). `OR_UPGRADE_PREREGISTRATION.md:83–87` freezes decisions before training, calibration and probing, preserving incurred calibration charges upon subsequent abstention.

14. **`sec2_model_contracts.tex:36,43`, `sec4_policies_protocol.tex:30`, `ec4_full_tables.tex:29–62` — Missing expected-loss scoreboard.** The manuscript claims separate CRC reporting. The active tables report service scores and grades without the registered expected-loss results. `report.json:1` gives mean upper-endpoint delivery losses of **0.0126282802** for both HiGHS CRC arms and **0.0235286771** for SCIP UB-CRC-Grid. `OR_UPGRADE_PREREGISTRATION.md:32` also requires first and terminal severity reporting. The loss defined at `sec2_model_contracts.tex:34` is independent of issuance, contrary to its interpretation at line 43.

15. **`sec5_empirical_results.tex:34` — Geant outside-arm substitution.** Manuscript \(3.1565>1.8765\). `report.json:1` gives paid Retrieval \(2.9631500264\), Cold \(3.1564580455\), and \(D_g/200=1.8764899941\). The correct bound is \(+1.0866600323\), consistent with `tab2_primary_rows.tex:7`.

16. **`sec5_empirical_results.tex:77` — False universal penalty claim.** The manuscript states one uncertified solve defeats any sub-second baseline. The exact floor is \(30/32=0.9375\) seconds. One failure and 31 GOOD deliveries at 0.01 seconds produce \(0.9471875\) seconds, beating a 0.99-second baseline.

17. **`sec4_policies_protocol.tex:10` — R13 denominator error.** The manuscript assigns Partial/Whole **123/127 calls and 710.57/521.01 seconds** to five fallback blocks. `decision.md:18` gives **79/40 calls** for those five and 123/127 overall. `ec2_counterexamples_prior.tex:34` assigns **641.56/360.07 seconds** to the five fallback blocks and 710.57/521.01 to all eight.

18. **`gen_or_flagship_figures.py:2,12–17` — Figure verification and anonymity.** The generator claims zero hardcoded numbers, embeds a username-bearing absolute workspace path, and loads `paper_truth_ledger.json`, outside the permitted evidence set. Hardcoded empirical annotations at lines 88, 99, 125, 160–161, 172, 178, 208–221, 241–243, 307, 321, 338, 342 and 362–364 match independently recomputed values at displayed precision. Ground truth for the actual intermediate plotting arrays is **NONE** within the authorized files.

## P2 — Secondary discrepancies and evidence limitations

1. **`sec3_theory.tex:50` — Gross-value factorization.** The manuscript describes gross value as factorizing into \(\mu_0\) and \(\Pr(B_\sigma)\). The exact expression is \(N[\mu_0\Pr(B_\sigma)-\mathbb E(Y_\sigma\mathbf1_{B_\sigma}\mid\mathcal H_t)]\). The stated factorization applies to the upper bound.

2. **`sec3_theory.tex:60,117`, `ec1_proofs.tex:41` — Boundary cases.** Tooth edges occur at \(\lceil h/\delta\rceil-1\), including 19 rather than 20 for \(\delta=.05\). The Chernoff optimizer divides by zero at \(h=n\), where the exact bound is \(p^n\). Theorem 5's binary rank requires the \(F\)-fallback convention when \(h=0\).

3. **`ec2_counterexamples_prior.tex:9` — Incorrect finite KL bound.** Manuscript \(0.06867\). Independent calculation gives
   \[
   \exp[-38D_{\rm KL}(1/38\Vert0.001)]=0.0982281456057.
   \]
   The accompanying exact probability \(0.037305\) and asymptotic substitution \(0.003635\) agree.

4. **`ec1_proofs.tex:47` — Theorem 3 hit-count interpretation.** Post-hit pricing alone does not establish that every remaining Whole call actually hits. For \(m=2,D=2,r=f=1\), with a successful row hitting then missing and uniform failure position, expected actual counts are \(H_W=0.5,M_W=2.5\). The displayed formulas give \(1,2\).

5. **`sec1_intro_lit.tex:12`, `ec2_counterexamples_prior.tex:22` — Strict Markov improvement.** The introduction claims a strictly tighter bound. At \(s=.10\), the exact sharp and Markov bounds both equal \(1/20\).

6. **`sec4_policies_protocol.tex:39,42`, `ec5_provenance.tex:21` — Historical failure attribution.** The cumulative narrative reports zero failed shards, a confirmed timeout and 6,085 core-seconds for nine completed fits. `OR_UPGRADE_PREREGISTRATION.md:170–176,234` records one failed parent shard, exit 137 with exact cause unverified, eight fits billed under 6,085, and the completed ninth R08 fit inside the 17,036 failed-shard charge. The cumulative total remains correct.

7. **`sec1_intro_lit.tex:16`, `sec5_empirical_results.tex:74–75`, `ec5_provenance.tex:5`, `ec9_ulp_forensics_rows.tex:12` — Downward-rounded numerical upper bounds.**

   | Quantity | Manuscript upper bound | Raw maximum |
   |---|---:|---:|
   | Abilene inversion | \(2.91\times10^{-11}\) | \(2.9103830456733704\times10^{-11}\) |
   | Overall inversion | \(5.96\times10^{-8}\) | \(5.960464477539063\times10^{-8}\) |
   | Primal residual | \(4.00\times10^{-11}\) | \(4.001776687800884\times10^{-11}\) |

   Raw locations are `non_overtime_uncertified_forensics.json:22,1045,1217`. All three displayed strict upper bounds are numerically exceeded.

8. **`sec1_intro_lit.tex:14` — Pre-recovery strict inequality.** Manuscript \(\bar\Delta\le-0.9983\). The unrounded nine-graph fee sum from `report.json:1` is \(7996.551955752075\), giving the conditional ceiling \(-0.9982759778760375\). The displayed approximation in `sec4_policies_protocol.tex:44` is correct.

9. **`main.tex:65`, `sec6_conclusion.tex:5` — Reversal attribution.** The abstract associates the HiGHS reversal with all 37 inversions. `report.json:1` and the forensic inventory identify 10 HiGHS Screened-Whole inversions, 24 other HiGHS inversions and three SCIP inversions. The eleventh additional HiGHS non-GOOD outcome is R07 ambiguity. SCIP alone exhibits no reversal, with Screened-Whole/Cold return times \(5.0326/6.3659\) and graded scores \(6.5039/7.1303\). The combined pool does reverse.

10. **`sec5_empirical_results.tex:69,74–75`, `ec5_provenance.tex:5` — Optimality interpretation.** All 37 cases have `Optimal` status and terminal clipped-loss brackets \([0,0]\). The registered loss measures excess beyond the 2% tolerance. These records do not independently establish exact global optimality.

11. **`sec5_empirical_results.tex:116` — France forecast-error attribution.** Manuscript service-gain prediction error \(-0.481\) seconds. `report.json:1` gives Screened-Whole score error \(-0.4811012984\), Retrieval score error \(+0.0104112107\), and actual-minus-estimated gross service gain \(+0.4915125091\) seconds.

12. **`main.tex:65`, `sec1_intro_lit.tex:16`, `sec6_conclusion.tex:5` — France percentage scope.** The 42.5% reduction appears alongside both solver speedups without explicit backend attribution locally. `report.json:1` establishes **42.48350467% for HiGHS under training-and-calibration ownership**. Corresponding SCIP deployment economics are **NONE**. `sec5_empirical_results.tex:114` explicitly preserves the correct boundary.

13. **`ec8_cswarm_rows.tex:6,12` — Threshold precision.** PDH displays \(0.00000\) while the summary reports seven positive thresholds. `report.json:1` gives PDH \(2.072177056724771\times10^{-16}>0\). The summary count is correct, but the displayed threshold obscures the distinction governing statistical stopping eligibility.

14. **`ec2_counterexamples_prior.tex:32–34,38,48–55` — R13 closure evidence limitations.** `decision.md:20,25,50–51` supports \(+3.84\%\), \(+125.75\%\), a restricted ratio of at least 2.15, approximate interval endpoints \(0.005364,0.015101,0.053180\), and joint counterfactual means \(+0.405141,+1.488071\). Ground truth is **NONE** for the additional ratio precision \(2.1563\), nine-decimal interval endpoints, individual full-precision block coefficients, exact target reference \(11{,}707.42\), original-study statistics and the classification of all 26 wide brackets as timeouts. The rounded table is compatible with the reported refinements.

15. **`ec4_full_tables.tex:3–14`, `ec5_provenance.tex:21,36,39` — Evidence coverage.** The authorized seals establish cumulative spending, stage item counts, hash-chain continuity and target-gate arithmetic. Ground truth is **NONE** for independently reconstructing every topology dimension, scheduler watcher decomposition, terminal timestamp match, first-settlement execution path, runtime-version witness and per-shard billing residual. The first-settlement exception itself is explicitly disclosed. The arithmetic \(33+18=51\) is consistent.

## Checks with no additional discrepancies

- **Primary economics, all 24 scenarios and 240 graph-scenario cells — NONE.** Recomputed primary mean \(-7.8683771253\), worst loss \(38.7010114743\), leave-one-out range, influence diagnostics, three-way costs, regret, attainability bound and coverage decomposition agree.
- **Grading and forensic inventory — NONE beyond the items above.** All 3,072 individual grades reconcile. All 37 forensic cases match their graph, arm, target, seed, ULP count and terminal zero-loss bracket. Maximum return is \(0.365609310567379\) seconds.
- **France amortization, price ceilings, SCIP DiD, probe aggregates, 32 prefixes and CS-Warm savings — NONE beyond the items above.**
- **Physical ledger arithmetic — NONE.** \(38{,}739+47{,}585=86{,}324\) core-seconds, \(23.9788889\) core-hours, with the 32-target gate reproduced.
- **Active TeX anonymity and numbering — NONE.** All 28 permitted TeX sources were scanned. All 15 tables, four figures, two algorithms and four multi-panel tables have corresponding labels or panel identifiers. All 16 generated inputs are consumed.
- **Abilene feasibility, zero-BAD risk boundary, Theorem 1 implementation separation, conditional pre-recovery disclosure, first-settlement disclosure and R13 versus confirmation-cohort separation — NONE.**