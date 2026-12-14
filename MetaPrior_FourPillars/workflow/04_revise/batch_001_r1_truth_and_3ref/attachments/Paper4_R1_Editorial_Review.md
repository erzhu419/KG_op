# When Is a Simulation Archive Worth Acquiring?

**Independent editorial review • R1 • Operations Research, Simulation • Regular manuscript**

**Recommendation — Major Revision.** I would return this version before submission. The acquisition example and the replication results can support a paper. The empirical section currently assigns three different meanings to “known scale,” changes the direct comparator across its largest summary, and leaves the scheduling comparison statistic undefined. Those are scientific reporting issues. They survive an otherwise successful copyedit.

The most valuable revision costs no additional simulation. At the paper’s principal setting, one can prove that the fixed archive beats **every** menu-only policy and loses to a feasible unrestricted policy, with a gap exceeding 0.02 in each direction. The analysis below is a reviewer derivation. The registered menu comparison and unrestricted sensitivity should stay intact.

**Reading guide.** Part I contains the decision, proposed passages and analytical derivation. Part II indexes 473 source-specific edits, also supplied as a tab-separated table. Part III records the verdict.

**Basis of review.** Line numbers refer to the supplied 1,579-line `paper4_r1_full_source_textonly.txt`, including the input markers. Its SHA-256 is `c29c8da1a29a3aa921743f541ce1de935595a5eb364a72549319d5d8afae0e6d`. The [specified GitHub commit](https://github.com/erzhu419/KG_op/commit/2e27f5d3d84ced4edcfccc96272a8b588fdf2318) resolves to a code-stage release. I treated the attachment as the manuscript and read selected source, protocol and result files at that commit to check what the experiments did. I did not establish byte identity between the manuscript and a repository file, run the simulation campaign, inspect the anonymous deposit, or assess the rendered figures or pagination. I used the supplied 30-page count and page-limit convention. The comparison with published work is targeted, without an exhaustive priority search.

## Part I — Three referee reports and associate editor synthesis

### Referee 1 · Theory, simulation design and statistical economics

**Recommendation — Major Revision.** The novel part of the design analysis is the price of eliminating the task total under a fair, hidden sign, together with the change in depth when one averages over the random design. The economic contribution is the construction of a decision problem where the same offline evidence can be valuable, worthless, or too expensive. The paper weakens both contributions by asking the reader to assign equal importance to every calculation.

#### What each result establishes

| Result and location | Assessment | Necessary interpretation or revision |
|---|---|---|
| Theorem 1(a,b), §3.2, (2)–(3), EC.2 L877–879 | Correct for common action kernels and fresh Gaussian batches. The constant conditional affinity explains why sequential site choice cannot remove the sign error. A useful specialization of two-point testing. | Give the one-step intuition first. Nonzero sign error does not prove negative transfer. At equal capacity a policy can always ignore its archive. Distinguish raw calls and residual degrees of freedom. |
| Theorem 1(c), (4), EC.2 L881 | Correct projection identity. Its independent-sign extension has one line of algebra once the experiment is specified. | Announce the change from one active pair to several. The residual bound is in expectation over signs. A particular realization may align exactly with the frozen vector. Retain the result without billing it as a separate breakthrough. |
| Proposition 1, §3.3, (5)–(8), EC.2 L885–892 | Correct and helpful accounting. It inverts a given risk curve, leaving the difficult work of bounding that curve to Theorem 2. The two-action Gaussian illustration is clearer than most of the introductory economics. | Equality of infima need not imply an attaining policy. The thresholds use a common integer allowance. The ex ante remainder mixture is another comparison. Stationarity alone cannot justify ignoring target histories. |
| Theorem 2(a,b), §3.4, (9)–(14), EC.2 L896–916 | The primary economic result. The one-use test, analytical error envelope, adaptive search lower bound, information bound and achievable cube policy give a genuine two-sided existence proof. | One use defeats every archive rule with the specified 32 target calls, even with support revealed. The many-use result exhibits one archive policy. The first winning horizon in (14) belongs to that fixed rule. These are different quantifiers. |
| Theorem 2(c), EC.2 L918–919 | The cleanest counterexample in the paper. A fresh fair sign makes the orientation of two groups independent of the archive. Simulating a compatible support internally reproduces the decision-relevant law even for cube probes. | Optimal information value vanishes at equal capacity. This says nothing about how much an extra 12, 48, or 192 target calls can improve a particular test. Correct the grid interpretation below. |
| Theorem 3, §4.2, (15), (17), L287–291, EC.1 L751–794 | The product of the fair-sign mixture likelihoods and the quartic leading term check out. The known-scale optimum follows from an elementary derivative once the coefficient is known. | Use it as the benchmark. At each task, average over its sign before taking the square root. The observed rows form part of the experiment. |
| Theorem 4, (16)–(18), EC.1 L774–794 | A substantial result. The exact Dirichlet coefficient changes the leading breadth penalty from 1 to 3. Localization before expansion is the right way to justify the optimum. | Put the loss $2/c+jc$ before the rational expression. This is a comparison of observation experiments. It does not show that throwing away the totals is minimax among all treatments of the nuisance scales. |
| Remark 1, (19), EC.1 L798–809 | The balanced-pair calculation checks out. It illuminates the role of aliasing. | Two balanced orthogonal sign columns require $4\mid n$. All balanced columns lie in an $(n-1)$-dimensional subspace. At $D=128,n=32$ joint orthogonality is impossible. A designer can use the result for selected pairs. |
| Theorem 5, §4.3, (20)–(22), EC.1 L815–853 | Strongest technical result. Dilation of the nuisance scale controls the loss from normalization with a subexponential factor. Revealing scales and signs, then using a tilted overlap, supplies the converse. The common affinity criterion in (22) matters. | Fix $b,M,D$ for the exponent. Bounded optimizing depth requires a bounded feasible competitor. The noncommuting limits concern the scaled affinity optimizer on the stated budget sequences. They do not solve finite-budget MAP or economic optimization. |
| Corollary 1, (23), EC.1 L857–870 | High explanatory value. The conditional exponent exceeds the exponent of the average error. The rare-design explanation is persuasive. | Compare fixed integers $r$ along typical nested prefixes. This is not an instruction to observe a finite design and choose the largest available depth. Include the final tail-contribution inequality given in Part II. |
| Lemma 1, §5.1, (24)–(25), Table 1, EC.3 | The moments, normalization and grid calculations agree. A useful robustness diagnostic with weaker decision relevance. | The score uses the true column’s alternative mean and its null variance. Multiplying a task’s variance vector by $c$ multiplies $U_s$ by $c^2$. Source scales change the effective weights. There is no competition among false columns in this criterion. |
| Proposition 2, §5.2, (26)–(27), EC.4 L954–990 | Substantive inference result, especially the strict negative sign for every $t>0$ in the Gamma model and cancellation through order two. It is also the largest diversion from the purchase question. | Give the independent-site experiment its own introduction. The site limit comes before the small-dispersion expansion. The expected convergence argument is for Gamma ratios. General positive ratios give a limiting expansion under the stated moments. |
| Proposition 3, §5.3, (28), EC.4 L992–995 | The positive homogeneity argument and the minimax number are correct. The teaching value outweighs the mathematical novelty. | A common shift must affect every fold and the final predictions with fixed means and weights. In part (b) each action keeps its moments across worlds. The actions themselves have different means. Other information about tails can identify the ordering. |

I found no fatal break in the supplied main proofs under these interpretations. The auxiliary Walsh lemma at EC.1 L721–730 establishes pairwise independence across distinct characters on a uniform row. It does not require joint independence of the whole dictionary. The main text should define $\chi_A(x)$ for arbitrary subsets when first using symmetric difference.

#### What deserves a slower explanation

**Before Theorem 1.** The reader has not yet seen an economic comparison. Explain why the sign matters with the special group example, then give one line of intuition about constant affinity. Introduce the rank-one extension as a separate model. The sentence at L175 about “zero-harm adaptation” invites a false inference about comparative regret.

**From §3 to §4.** The manuscript cites Theorem 5 before the reader knows why depth matters. Make the dependency numerical. At $L=128$ the grouping is one-to-one, so $P_g=P_e$. At fixed $M,L,\rho$, the coefficient of $P_g$ in (12) is $(1/2-e)\rho(L-2)/(L-1)$. It vanishes for $L=2$ or $\rho=0$. An analytical reduction in support error matters only to the extent that it changes the risk comparison.

The following values follow directly from (20) at $B_s=256,b=0.4,D=128$. They explain the adopted depth without fitting anything to the simulation outcomes.

| Source depth $r_s$ | Rows $n$ | $K_T A_0^n$ | Upper bound on $P_e$ for $M=12$ | Upper bound for $M=48$ |
|---:|---:|---:|---:|---:|
| 2 | 128 | 1.418246 | 1 | 1 |
| 4 | 64 | 0.529830 | 0.062151 | $7.29\times10^{-12}$ |
| 8 | 32 | 0.366903 | 0.000756 | $1.60\times10^{-19}$ |
| 16 | 16 | 0.404020 | 0.002403 | $1.63\times10^{-17}$ |
| 32 | 8 | 0.709874 | 1 | $9.14\times10^{-6}$ |
| 64 | 4 | 1.964959 | 1 | 1 |
| 128 | 2 | 5.755219 | 1 | 1 |

The multiplier column is rounded to nearest. The last two columns round upper bounds up. Depth eight gives the smallest bound among the informative divisors. A value of one means the bound is uninformative. It is no evidence of certain failure. At $M=48$ even depths four and sixteen have tiny upper bounds. This is an economically important flat region. It explains why the observed losses do not identify a unique best design.

**Suggested transition after Theorem 2**

> The archive helps only if it changes which groups enter the final comparison. With two groups, both enter automatically. With 128 groups, a decoding error can exclude the only low-variance action. In our example, dividing each source budget into 32 rows of eight replicates gives the smallest error bound in (20) among feasible depths. We next study how this tradeoff changes with signal strength and with the information available about task scales.

**Inside §4.** Put the fair-sign cancellation before (17). A column and its negative have the same likelihood after mixing, so the first-order score vanishes. Distinct supports typically differ at order $b^2$ in their mixture densities and at order $b^4$ in affinity deficit. For a single random task, exact agreement has probability $2^{-n}$ and agreement up to sign has probability $2^{1-n}$. These events illustrate the danger of too few rows. The exponent includes near agreement as well. For the closing step in EC.1, take $g_b(r)<c<g_{\rm cond}(r)$. The event $E_n=\{P_e(X)>e^{-Mnrc}\}$ has probability tending to zero, yet the contribution outside it is at most $e^{-Mnrc}=o(E_XP_e(X))$.

**From §4 to §5.** Start with a warning about changing the statistical question. The Gaussian example makes a variance ranking a CVaR ranking. Scheduling need not. Lemma 1 changes the design criterion, Proposition 2 changes the fitted model, and Proposition 3 asks when fitted bias affects decisions. None extends Theorem 2 as a package. Keep every formal result and proof, but place the rational calculation and Table 1 beside the proof if space requires it.

A useful consequence of (27) is easy to miss. For standardized uniform replicates with $\kappa=9/5$ and $r=6$, $aV=1/2$. The uncorrected limiting error is $O(t^2)$ while the corrected error is $t/2+O(t^2)$. A correction can introduce a linear term. This gives the reader a reason to care about the general moment calculation. The simultaneous recalibration identity then explains why a uniform intercept error alone need not affect decisions.

### Referee 2 · Empirical design, direct benchmarks and the three studies

**Recommendation — Major Revision.** Keep the 3 → 1 → 2 order. It works if the first study the reader sees answers the purchase question, the next examines one input to that decision, and the final study tests a different transfer policy in a scheduling environment. Label the studies by question and keep their original numbers as identifiers. Reordering the studies numerically would defer the only direct test of the acquisition model.

#### Study 3 · The comparator is part of the estimand

The preregistration at [L7](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/docs/study3_preregistration.md#L7) designates the menu-only comparison as primary. Adding the two cube rules is a prespecified sensitivity at the same point. Both are planned. They are not co-primary. Correct the abstract, §6.2, Table 2 and Figure 3. The menu and the information available to direct rules are clear in the protocol but only partly described in the article.

| Policy | What the comparison actually tests | Editorial judgment |
|---|---|---|
| Balanced likelihood | Cycle through a random order of groups. Allocation counts differ by at most one. | A useful broad-coverage baseline. At 224 calls for 128 groups, many groups get only one observation. |
| Adaptive likelihood | Sample a group whose current probability of low variance is closest to one half. Break ties by fewer past calls, then fixed random order. | A legitimate model-aware heuristic. High local uncertainty is different from the largest expected reduction in final loss. |
| Two-stage race | Cycle for half the calls. Cycle over the best $\min(8,L)$ groups for the rest. Keep the full posterior for the final action. | At $L=8$ nobody is eliminated. With the tested budgets and paired observations the identical error counts in EC.1 are expected. At $L=128,C=224$, the first stage has only 112 calls. |
| Matched two-group test | Ignore the archive, draw two groups, use 16 calls in each and compare sample variances. | Exact control for the archive’s choice of the first group. It intentionally leaves calls unused when $C>32$. |
| Uniform cube probes | Sample uniformly, update all signed hypotheses, then select the menu action with highest posterior probability of low variance. | Distinguish this rule from the joint support-sign MAP witness in EC.2 L914. |
| Greedy sign-balanced probes | Assign the disjoint-pair products to balance posterior mass between the two variance levels. | Strong structured comparator. Its feasibility depends on being able to choose the products independently. It is not a generic off-menu scheduling policy. |

All stochastic rules use posterior masses $p_{j,+},p_{j,-}$ for the exceptional group and sign, or the equivalent support representation when $L=128$. Write $q_m=\sum_jp_{j,-}+p_{m,+}-p_{m,-}$. They return an argmax of $q_m$ over **all** groups including untested groups. For the greedy cube rule, order $d_j=p_{j,+}-p_{j,-}$ by decreasing absolute value and choose each product to minimize the absolute running signed sum. Put the rule definitions in EC.5. Retain the fixed tie order, handling of ties in the greedy sign assignment, and common random numbers in the supplement. These details are available in the [pinned protocol](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/docs/study3_preregistration.md#L91-L154).

The comparison is fair for the economic question “which complete policy should I buy or run?” It is asymmetric as an algorithm comparison. The fixed archive uses unbiased sample variances on just two groups even though the target mean is known to be zero. Direct likelihood rules use raw observations. For an inexpensive sensitivity, replacing the two sample variances by raw sums of squares changes $e$ from $F_{15,15}(e^{-0.8})=0.066249$ to $F_{16,16}(e^{-0.8})=0.059943$. Substitution in (12) gives about 0.10326 at the primary point. The direction survives. This does not optimize the archive policy.

**Numerical check.** The 29 rows of Table EC.1 reproduce the error proportions and the six-place outward intervals, with 163,053,568 calls. The half-width is 0.0146743783683. Using full precision, the lower bounds on the two primary-setting margins are 0.282385547 and 0.055697337. The nine selected rows of Table EC.2 and the registered 48/77/115 classifications agree with the stated calculation. I also compared the 29 error and call counts, the selected delayed gain and net-benefit intervals, and the 17 scheduling rows with the [Study 3 report](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/study3_results/study3_report.md) and [Study 2 report](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/mmlib_dev_report.md). The displayed numerical precision is consistent. On simultaneous coverage, the risk of the best named rule lies between the minimum of the lower endpoints and the minimum of the upper endpoints, including the exact matched rule. Independence across policies is unnecessary. Simultaneous coverage also does not establish that the empirically best cube rule is truly better than the other cube rule.

Figure 3(a) should attach its two margins to $\rho=.9$ and to the best *tested* rule in each set. The weaker of the two individual cube certificates is about 0.05240. The extrapolated intersection 1.0649 is outside the parameter space. At $\rho=1$, the cube comparison still favors direct simulation strictly on the simultaneous event, but the confidence bound alone does not clear 0.02. The transfer interval is an analytical enclosure for a probability with unknown $P_g$. Its tiny width is neither Monte Carlo uncertainty nor precision about the simulator model.

**A serious qualification to the 240-cell map.** The [registered two-group control](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/docs/study3_preregistration.md#L164) states the limitation explicitly, and the [summary implementation](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_study3/summary.py#L291-L317) uses the matched-test equality for its decision in these cells. At $L=2$ the archive and the matched 32-call rule have identical risk $e$. Equality of *optimal* risks at equal capacity is a second, different identity. The actual direct allowance with advance access is a third comparison.

For either archive size, every finite grid horizon gives the direct policy at least $32+\lfloor3072/256\rfloor=44$ calls. Use 22 per group, ignore any surplus and deploy the lower sample variance. The risk is $F_{21,21}(e^{-0.8})=0.0368629874$. The fixed archive’s disadvantage is 0.0293855352 for all five inheritance weights. Thus all $2\times5\times5=50$ finite two-group cells admit a material direct win against the fixed archive. The original classification is reproducible as a matched-control convention. Calling these cells operational ties is wrong. Preserve registered results and give the sensitivity separately. The ten sunk cases are outside this 44-call calculation.

Show the 90 named comparisons, 90 direct-infimum bounds and 60 matched controls as separate strata. A first marked point in such a grid is not an estimate of the horizon at which an optimized direct policy first loses. At $C\ge2L$, give the simple upper bound $\min\{a_0(L),(L/2)F_{\nu,\nu}(e^{-2b})\}$ with $\nu=\lfloor C/L\rfloor-1$, together with (13). When there are fewer calls, retain the matched upper bound. This short addition explains the analytical losses in the figure.

**Transparency.** Keep the preliminary exposure at L462 and L1124, with the counts in EC.5. State which analysis choices were fixed before that exposure, which changed afterward, and that no draw from the replacement streams entered design. Evidence of different random streams addresses data reuse. It cannot establish that a pilot had no influence on model choice. There is no evidence here that the reported run reused the exposed outcomes. The two 0/256 checks are useful implementation checks only. For scale, even with independent draws a zero count in 256 trials gives a one-sided 95% binomial upper limit of about 0.0116.

#### Study 1 · What changed when scales varied?

Table 3, L544–566, §7.1 L573 and Figure 4(a) currently imply that a decoder which knows the actual task scales performs catastrophically. The [generator](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_var/phase05.py#L140-L174) draws one of $\binom{60}{2}=1,770$ pairs, uses 24 tasks with fair signs and standard normal log scales in the unknown-scale arm, then passes unnormalized variances to a [decoder assuming zero log baseline](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_var/theory.py#L109-L136). The comparator sets $\lambda_s=1$ even when it varies. This is misspecification. A decoder that really observes $S_i^2/\lambda_s$ can reconstruct the proportions. Its optimal Bayes error cannot be worse in expectation under the specified prior. Realized frequencies on 32 blocks need not satisfy a deterministic ordering.

The [paired study summary, Table 3](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/workflow/03_diagnosis/batch_005_phase05_confirmation_results/01_handoff.md#L70-L84) gives a crucial omitted correctly specified unit-scale column. The generator reuses the underlying design and noise, so the unit-scale arm supplies the relevant normalized reference. Label the columns by information available. These are reported frequencies, not estimates of a continuous optimum.

| $B_s$ | $r_s$ | Correct unit-scale reference | Unit scale assumed on variable-scale data | Proportions on variable-scale data |
|---:|---:|---:|---:|---:|
| 64 | 2 | .156 | .031 | .156 |
| 64 | 4 | .438 | .094 | .469 |
| 64 | 8 | .594 | .031 | .438 |
| 64 | 16 | .625 | .000 | .344 |
| 64 | 32 | .344 | .000 | .094 |
| 128 | 2 | .781 | .219 | .719 |
| 128 | 4 | 1.000 | .250 | .969 |
| 128 | 8 | 1.000 | .188 | 1.000 |
| 128 | 16 | 1.000 | .062 | .969 |
| 128 | 32 | 1.000 | .000 | .906 |

At 64 calls, (18) peaks at eight on the grid. Invariant MAP recovered 15 of 32 pairs at four and 14 at eight. A one-block difference is poor evidence for an exact optimum. At 128 calls the lowest reported RMSE, 0.3417, occurs at depth 32 even though recovery and screening recall decline. The [summary routine](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_var/phase05_summary.py#L320-L332) reports the square root of pooled log-variance MSE for a skew-corrected Gamma fit after invariant decoding. Specify the separate $16\times2$ target design. If reporting paired uncertainty on depth differences, use the original block pairs. Marginal hit counts do not determine the discordant blocks.

Supply one number for L573’s currently unsupported downstream claim. In the [separate multi-pair comparison](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/workflow/03_diagnosis/batch_005_phase05_confirmation_results/01_handoff.md#L95-L99) with $B_s=128,b=.25$ and 14 target sites replicated four times, fitted-mean Gaussian VaR regret for global warm–cold transfer was 0.5651 at depth eight and 0.8975 at 32. This is a different experiment from Table 3. Give the endpoint, sign convention and uncertainty if available. Do not imply every metric tracks recovery.

**Lattice decision.** Only the 16-state combination determines the formal decision. The [analysis code](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_var/phase05_summary.py#L177-L214) tests improvement exceeding 0.025 across seven controls within the 21-comparison Holm family, with additional harm checks. A Holm-adjusted $p=1$ for that left-tail alternative cannot establish inferiority. The adverse mean difference of +0.04905 and its pointwise paired 95% interval [0.01320, 0.08490] support choosing the simpler rule for the next study. Call this model selection for these settings. Give the seven controls, equal weighting within blocks, and five grouped and four full-contamination checks in EC.5. Use a separate symbol for the contamination fraction, which has the opposite practical meaning from Study 3’s inheritance parameter. The protected rule [sequentially weights clipped predictors by previous Gamma losses](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_var/transfer.py#L124-L161). Its name alone does not describe it.

**Spectral comparison.** The [actual diagnostic](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_var/phase05.py#L389-L424) fits 28 sites with four replications each and no archive. It places signal on the first or last of 64 frequency coordinates. Retaining the first eight DCT modes excludes the high-frequency signal by construction. A loss to zero is evidence about misspecification. It cannot retire spectral transfer as a family. The published numbers in the paragraph describe DCT8, a different model from a DCT kernel with decaying weights. Provide the FPCA result separately if retaining a direction for that comparison. Label it as an empirical basis fitted on the training inputs.

#### Study 2 · A useful negative decision with an underdescribed experiment

It is appropriate to stop before the 390 held-out templates. This evidence supports a decision against expanding the tested procedure in this application. It cannot establish a universal population ranking. Three changes are essential.

**1. Describe what was bought.** The archive comprises 12 synthetic regimes of each template, with drift $0.04(s-6.5)$ for $s=1,\ldots,12$ and spike probability 0.02. The 64-action menu contains the shortest nominal schedules from the constructed feasible pool. The denominator is the minimum nominal makespan **in that pool**. It need not be the globally optimal project duration. The source-depth schedule is $(8,8,16)$ at $B_s=(64,128,256)$ and target depth is four. The “Known-Scale Transfer” comparator at EC.3 row 6 uses $(8,16,16)$ with the same estimator. It changes only the middle budget. It supplies no true task scales. See the [source tasks](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/dev_gate.py#L284-L305), [depth assignments](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/dev_gate.py#L453-L470) and [menu construction](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/feasible_pool.py#L238-L242).

The method [screens six main and eight interaction groups](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/categorical_transfer.py#L352-L388), fits empirical-Bayes source effects, and [combines a target-only Gamma fit and an archive-informed fit](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/categorical_transfer.py#L442-L464) by approximate evidence weights. It recalibrates a residual CVaR multiplier using four folds of entire sites and spends $8\times64$ fresh calls ranking finalists. It uses a depth rule inspired by §4. It never runs the one-active-pair decoder from Study 3.

**2. Define the estimands before presenting either table.** The [scoring code](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/controls.py#L18-L45) and [evaluation design](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/dev_gate.py#L488-L518) resolve a gap in the paper. For two independent panels $A,B$, each with 4,096 shared scenarios, define

$$
\ell_D(a,z)=z+20\,|D|^{-1}\sum_{i\in D}(Y_{ai}-z)_+,\qquad
c_D(a)=\ell_D(a,z_D(a))=\min_z\ell_D(a,z).
$$

Here $Y$ is normalized makespan and $z_D(a)$ is the lower minimizing empirical quantile. For primary action $P$ and comparator $R$, let $\bar c(a)=[c_A(a)+c_B(a)]/2$. The ordinary and conservative differences are

$$
\delta_{\rm ord}=\bar c(P)-\bar c(R),\qquad
\delta_{\rm cons}=\tfrac12\{\ell_B(P,z_A(P))+\ell_A(P,z_B(P))\}-\bar c(R).
$$

When the actions coincide, set both differences to zero. Otherwise $\delta_{\rm cons}\ge\delta_{\rm ord}$ on every realized pair of panels by minimization. The conservative statistic deliberately makes a transfer win harder. It is neither the difference between the displayed arm means nor itself a 95% upper confidence bound. Explain this before Table 4 and identify the separate timed primary. Use ordinary differences to narrate measured gaps and conservative upper limits for the development decision. Do not interpret failure to show improvement as evidence of 17 significant losses.

Average applicable regimes and budgets within template, templates within class, then classes equally. The component analysis averages within each connected component, then components equally. The 30 classes fall into just eight components linked by shared networks, so the independence assumption behind the class analysis is questionable. The equally weighted component mean also targets a different weighting. The [pinned report](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/mmlib_dev_report.md#L31-L55) gives enough information to restore these definitions. Identify check 7 as selected on the development sample and label regimes 1 and 2 by their parameters. For check 17, the bootstrap upper endpoint is negative, while the prespecified class and component Student upper limits are positive. Keep that exception. A zero lower bound on projected joint power is a separate planning calculation and does not imply zero power.

**3. Show why this difference matters operationally.** At 4,096 paid calls, mean normalized loss is 2.20140 for primary transfer, 2.12432 for adaptive racing and 2.16517 for the nominal schedule. Ordinary differences are +0.07708 and +0.03623. Under the separate 14.879-second cap, the difference is +0.07464 against timed transfer, including its 235 nominal fallbacks out of 1,350 comparisons. The 2,304 sunk-budget calls in Table 4 are an average of three allocations. All three sunk ordinary gaps are positive. This is stronger evidence for a practical stopping decision than the 0/17 count alone.

[Direct SAA](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/controls.py#L284-L316) takes $64\times64$ calls. The race uses $64\times32$ then $8\times256$ fresh calls. Shared shocks across actions, independent surrogate fitting draws, finalist spending, and unequal amounts of off-menu exploration are policy choices. One may compare the resulting packages at matched budgets. One cannot assign the entire difference to the archive or simulator speed. Quantile regression targets a different tail functional at screening. Both regression policies have direct finalist selection. Keep 1,612,800 external penalty-selection calls and separate timing calibration costs visible. The timed protocol is a calibrated time limit with a fallback rule. It does not identify a speed threshold where the policies would exchange rank.

The 85.71% and 66.67% statistics are ratios of totals over equally weighted cells. They are not averages of percentages. In particular the smallest fitting budget has 256 of 512 calls on the menu. The [12-sign noise benchmark](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/categorical_transfer.py#L299-L331) concerns rectangles whose four corners are observed in every source. A rectangle classified as estimable requires only two such sources, so its null disagreement rate depends on the actual count. Under the conditions of Proposition 3(a), an exactly common intercept shift cannot produce even a small nonzero change in scores. Document plausible nonconstant changes instead of treating closeness to zero as evidence of that mechanism.

### Referee 3 · Story, positioning and page budget

**Recommendation — Major Revision.** Keep the opening title question. Its subtitle gives the model but omits the restriction that changes the purchase decision. An optional alternative is **When Is a Simulation Archive Worth Buying? Replication and the Value of Off-Menu Probes**. The existing title is defensible if the abstract leads with the decision.

In [Sun, Apley and Staum (2011)](https://doi.org/10.1287/opre.1110.0932), the nested estimator and the variance criterion give the allocation problem a precise target. In [Keslin et al. (2025)](https://doi.org/10.1287/opre.2023.0378), the reader can identify what information arrives online and what guarantee the offline classifier provides. Use that level of specificity. The main issue with the 195-word abstract is the number of objects a reader has to retain before seeing one decision.

#### Suggested abstract using the R1 evidence alone

> A planner can spend simulation calls on earlier tasks or reserve them for the policies under consideration. We study when the earlier runs repay their cost. Source tasks share a variance interaction with changing signs and baseline scales. When target outcomes cannot be pooled across deployments, we construct a 128-action example in which direct simulation wins at one use and an archive wins at 256 uses under full inheritance. With two variance groups, the archive adds no decision value at equal online capacity. For independent uniform designs and $B$ calls per task, the optimal weak-signal depth for pairwise separation scales as $\sqrt{2B}$ with known scales and $\sqrt{2B/3}$ with variance proportions. At fixed signal, the exponent of average error peaks at bounded depth. At 64 uses and 90% inheritance, normalized 95% CVaR regret was 0.109 for the archive. In 16,384 paired draws, the lowest estimated risk fell from 0.406 to 0.039 when the comparison included off-menu probes. On 150 scheduling templates a separate transfer policy met none of 17 development criteria and trailed direct racing and the nominal schedule.

If the analytical extension below is adopted, replace the last three sentences with the full-class result and identify the experiment as a quantitative comparison of implementable policies. Keep the negative scheduling result. Do not present new analysis as part of the preregistration.

#### Suggested introduction

> A planner facing a menu of 128 alternatives can use spare simulation capacity to test candidates or to learn which decisions tend to affect risk on related tasks. An archive may identify the relevant interaction almost perfectly and still leave the planner uncertain about which schedule to choose. The direction of the interaction can change on the next project.
>
> The return on that information depends on what the planner could do with the same calls. A simulator restricted to complete schedules may reveal little about untested candidates. A simulator that accepts other combinations of decisions can test many candidate interactions in one run. When the menu arrives only after spare capacity expires, the cost of the archive instead depends on how often the information can be reused.
>
> We compare a fixed archive policy with direct simulation under these timing and information constraints. We first construct examples in which reuse changes the preferred policy and in which better knowledge of the interaction has no decision value. We then study how a fixed source budget should be divided between sampled configurations and replications to distinguish candidate interactions. Finally, we compare the policies in the model, examine support recovery separately, and test a transfer procedure for project scheduling.

This version uses the scheduling analogy for motivation. The 128-action model is synthetic. The reader should see explicitly that the actual scheduling experiment has 64 actions and different probes. If the jobs can share outcomes, the direct option also builds an archive. A credible example of the restriction is a batch of simultaneous decisions made before any other target outcomes are available.

#### Related work and editorial focus

Sections 1 and 2 should give readers two claims to remember. One concerns the value of reusable information when the next sign must be learned afresh. The other concerns replication under a particular support-discrimination experiment. The bias and ambiguity results delimit uses of fitted variances. Five equal-weight contribution paragraphs obscure that hierarchy.

The closest additional comparisons are [controlled sensing](https://doi.org/10.1109/TAC.2013.2261188) and [adaptive change of measure in best-arm identification](https://jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf). The former asks how choosing experiments affects discrimination. The latter gives the basic technique behind the menu bound below. Distinguish the paper by its paid reusable data, unknown target sign and restricted terminal actions. Bounded replication by itself, a standard hypothesis-testing inequality, and the arithmetic of dividing offline calls by a horizon do not establish priority. Avoid the global claim at L122 that existing work has only two forms. Present the closest differences and let EC.6 organize the rest.

The ordinary reader has no reason to learn both OSOD and OSOA. Prefer “offline simulation for online decisions” except when naming a paper’s own framework. Spell out GP, OAK, SAA, ES, and functional principal component analysis where used. Replace “direct-control-class reversal” with “the preferred policy changes when off-menu probes are allowed.” Use “fixed policy,” “best tested policy,” and “optimal direct risk” consistently. The first two refer to algorithms. The last is an infimum.

#### A page plan that preserves the results

The targets below are based on visible prose in the flattened file, treating a mathematical span as roughly one unit for the estimate. They are editorial budgets, not forecast TeX line counts. Keep all results, proofs, measured values, statistical exceptions, and disclosures somewhere in the manuscript or companion. Start with the first three cuts and recompile before making the others.

| Priority | Location | Revision | Approximate main-text reduction |
|---:|---|---|---:|
| 1 | §1 L92–108 | Replace five result inventories and the section-by-section itinerary with a short contribution paragraph plus one empirical sentence. Numerical bounds remain in §§3–7. | 600–730 words |
| 2 | §6.2 L509–515 and §3.4 L258–260 | Keep the two estimated minima and two supported gaps in Table 2. Explain the comparator once and move the duplicated bound substitutions to EC.2. | 235–320 |
| 3 | §8 L653–696 | Use one outcome column in Table 5 with each row’s own units. Replace four result recitations with four decisions. Remove the unrelated model-generation research program. | 275–385 |
| 4 | §2 L116–128 | Remove the taxonomy and compress scheduling, regression, and bias citations already classified in Table EC.4. Retain all citations and their exact contributions in EC.6. | 130–190 |
| 5 | §6.1 L462–466, §6.3 L526, §7 L576, L590, L632–645 | Keep uncertainty, exposure notice, sample split, development stop, timeouts and loss comparisons in the main article. Retain the full tolerances, stream design, decoder counts, shared-graph details and repeated numeric lists once in EC.5 or the existing tables. | 205–315 |

The first three cuts free roughly 1,110–1,435 words before essential additions. Budget 300–450 words for comparator definitions, transitions and the scheduling statistic. Put the longer proof refinement in EC.2, with at most a short main-text corollary. A 28–29-page target is plausible. Stop once there is room for float movement. If the text remains near 30, move Table 1 intact next to EC.3 and retain the six winning depths and the close Laplace case in §5.1. Neither smaller type nor compressed proofs are needed. Table 5 can alternatively retain its separate outcome columns if required by the authors’ reporting convention. Removing the duplicated prose is the higher-value cut.

#### Proposed closing paragraph

> Before funding an archive, identify the probes available to direct simulation and whether earlier target observations can be shared. Compare the proposed archive first with a feasible direct policy at the remaining online budget. If direct simulation already has lower expected loss, greater reuse alone cannot rescue that fixed archive under our assumptions. Otherwise, charge the archive for the direct calls it displaces or, when capacity expires, compare its price with the expected gain over the planned deployments. In the scheduling study, direct racing had lower average loss even after the archive cost was treated as sunk. That comparison would have been enough to stop the proposed purchase.

Keep one separate sentence on the need for a slow-simulator application. The last paragraph at L696 describes a different research program and can go. The double-anonymous metadata in the supplied source is plausible. Preserve the AI disclosure and author responsibility. Check the actual anonymous archive for author names, paths, machine identifiers and repository links. The internal release manifest is unsuitable for blind distribution in its present form. The present review contains repository links for the authors and should remain private.

### Associate editor · Decision and ranked revision requests

**Major Revision.** The three reports converge. The manuscript has a plausible central result for the Simulation area and a feasible revision path using the existing studies. I would not seek more runs in the reserved 390 templates. I would insist that a reader be able to tell which experiment each result concerns, what information each policy receives, and how the outcome is computed. The study descriptions currently fail this test in ways that can reverse a reader’s inference.

Severity counts below refer to distinct revision requests. The line edits in Part II implement these requests or supply optional phrasing. They do not count as hundreds of independent scientific objections.

| Rank | Finding | Location and closure test |
|---|---|---|
| **P0-01** | Correct the claimed information available to the scale comparators. | §3.1 L148, §4.1 (15)–(16), §7.1 Table 3 and Fig. 4(a), Table EC.3 row 6. Name the assumed-unit rule, restore the correctly specified reference, define the forecast used for RMSE, and label the scheduling comparator as a depth schedule. The 0.188 claim must no longer describe a decoder given true scales. |
| **P0-02** | Separate matched controls, optimal information value, and extra direct capacity. | Theorem 2(c), §6.3 L519–523, Table EC.2, §8 L687. Keep the registered 48/77/115 totals. Explain the 60 matched ties and give the 50-cell feasible direct sensitivity. Distinguish a mixed grid from a common optimal-policy curve. |
| **P0-03** | Make the scheduling result reproducible and interpretable. | §7.2 L587–645, Tables 4 and EC.3, EC.5. Define the within-template archive, selected depths, estimator, candidate pool, paired panel statistics, identical-choice convention, weighting, timed reference, and decision rule. Distinguish development screening from evidence of inferiority. |
| **P1-01** | Put the strongest defensible purchase comparison at the center. | §3.4 (12)–(14), §6.2 and EC.2 L910–916. The accompanying bounds can establish a full-class reversal for fixed transfer. If omitted, keep all R1 conclusions explicitly limited to the tested sets at the primary point. A comparison of optimal archive policies is still open. |
| **P1-02** | Restore the prespecified hierarchy and actual policy definitions. | L81, §6.1–6.2, Table 2, Fig. 3, EC.5. Mark menu primary and cube sensitivity. Define terminal posterior choice, sampling rules, matched control, endpoint minima, conditional pairing and draft exposure chronology. Identify what was registered versus prespecified in each study. |
| **P1-03** | Show the finite-budget link and state which objective is optimized. | §§3.4–4, (12), (17)–(23), Remark 1, Fig. 2, §8 L689. Explain the selection of depth eight by an explicit bound comparison, the grid hypothesis, pairwise rank constraint, and fixed-depth conditioning. Separate exact aliasing from generally poor separation. |
| **P1-04** | Restrict claims about synthetic validation and rejected methods. | L103, §7.1 L573–576, Table 5, L1122. Restore the one-block difference and RMSE exception. Label the formal lattice decision, pointwise intervals, contamination symbol and single-task spectral stress test. Add a separate FPCA result or remove its directional claim. |
| **P1-05** | Explain the model changes in §5 and the scope of the tail result. | Lemma 1, Propositions 2–3, (24)–(28), EC.3–4, Table EC.4 L1172. Define the score denominator and correction. State what common shifts cancel and why it cannot by itself account for the scheduling gap. |
| **P1-06** | State the economic assumptions before inviting managerial use. | Theorem 1, Proposition 1, L150, L175–213, L686–694. Give a credible no-sharing application. Distinguish copy probability from match probability, infimum ties from attainment, target calls from forgone improvement, and a sufficient example from a necessary condition. |
| **P1-07** | Report the scheduling evidence at its actual level of inference. | L590, L632–645, EC.3 rows 7 and 17, L1123. Preserve graph dependence, data-selected depth, separate power calculation, timed fallbacks, reused delayed draws and menu exposure. Remove causal language about speed and transfer failure. |
| **P1-08** | Reduce the number of coequal contributions and clarify the nearest antecedents. | Abstract, L77–128, §§6–8, Table 5, EC.6. Lead with the decision, consolidate numerical recaps, distinguish discrimination from estimation, and leave a page of float allowance if possible. |
| **P2-01** | Standardize technical terms and numerical labels. | Throughout, especially L284, L306, L319, L339, L369, L492, L511, L916 and EC.4. Preserve exact equalities for identities and use approximation or one-sided rounding for decimals. |
| **P2-02** | Simplify headings, notes and cross-references. | Figs. 1–4, Tables 1–5 and EC.1–EC.4. Replace manual EC table numbers with labels. Use reader-facing policy names, define abbreviations locally and remove duplicate notes. |
| **P2-03** | Clean the source and verify the distribution claim. | L33, L59–62, L701–705, bibliography, EC.5. Retain the AI disclosure. Remove internal synchronization comments. Verify each promised anonymous asset before using the present tense in the availability statement. |

#### Reviewer derivation · A full-class comparison at the primary point

This is an optional sharpening of the existing research question. It is independent of the Monte Carlo sample. It should be labeled additional analysis if adopted. I checked the arithmetic using high-precision finite sums and the actual sign matrix described below.

**A. A lower bound for every adaptive menu policy.** Condition on $\sigma=+1$. Let $P_j$ be the transcript law when group $j$ alone has variance $e^{-b}$, and let $Q$ be an artificial law with variance $e^b$ everywhere. Keep the same adaptive kernels and terminal rule, including randomization. Let $N_j$ count queries to group $j$, $A_j$ denote the event of selecting that group, $q_j=Q(A_j)$ and $s_j=P_j(A_j)$. Under $Q$ the conditional divergence is zero except at group $j$. There it is

$$
k=\mathrm{KL}\{N(0,e^b)\Vert N(0,e^{-b})\}
   =\tfrac12(e^{2b}-1-2b).
$$

The adaptive chain rule and data processing give $\mathrm{kl}(q_j\Vert s_j)\le k E_QN_j$, where $\mathrm{kl}$ is binary relative entropy in nats. By joint convexity, $\sum_jq_j=1$ and $\sum_jN_j\le C$,

$$
\mathrm{kl}(1/L\Vert\bar s)\le kC/L,\qquad
\bar s=L^{-1}\sum_j s_j.
$$

Here $J'$ is uniform marginally even under partial inheritance. With $L=128,C=224,b=.4$, the right-hand side is 0.372348312431. The upper root gives $\bar s\le0.338200057$. The negative-sign branch has nonnegative loss, so

$$
d^\star_{\rm menu}(224)\ \ge\ \tfrac12(1-\bar s)\ >\ 0.330899.
$$

For a proof with no numerical inversion, evaluate $\mathrm{kl}(1/128\Vert.34)=.37500904$ and use monotonicity above $1/128$. This proves $d^\star_{\rm menu}>.33$. Even this simpler bound is enough. Combining it with the published upper confidence limit 0.053249 on a feasible cube rule proves the ordering on the simultaneous coverage event. No extra multiplicity adjustment is needed for the deterministic bound.

**B. A feasible unrestricted rule giving a deterministic upper bound.** The following optional argument also removes the Monte Carlo qualification from the sign and materiality of the reversal. It uses the disjoint pairs in §3.4 and the known zero target mean. It does not apply to arbitrary collections of overlapping interactions.

Choose 128 nonconstant columns of a normalized Hadamard matrix of order 224. For an explicit [Paley construction](https://maths-people.anu.edu.au/~osborn/publications/pdfs/ja-Hons-thesis-2.pdf), use one row of all $+1$ and rows $t=0,\ldots,222$. For $j=0,\ldots,127$, set $z_{tj}=+1$ if $(t-j)^{111}\equiv1\bmod 223$ and $-1$ otherwise. Equivalently the finite block is the quadratic character of $t-j$ with its diagonal set to $-1$. Since 223 is prime and $223\equiv3\bmod4$, each column sums to zero and every two columns are orthogonal. To verify directly, for $i\ne j$ the change of variable $u=(t-i)/(t-j)$ maps $t\ne j$ bijectively to the field except 1. Thus the finite character cross-sum is $-1$. The two diagonal corrections cancel by antisymmetry, and the extra all-positive row adds one. Consequently each of the four ordered sign patterns occurs exactly 56 times for each pair. I also checked all 8,128 distinct column pairs explicitly.

Use query $t$ with Walsh pair coordinates $(1,z_{tj})$ for each $j$. Return the menu group of the largest score $T_j=\sum_t z_{tj}Y_t^2$. This is feasible with 224 target calls, without knowing the sign or the support. Write

$$
W_k=e^b X_k-e^{-b}Y_k',\quad X_k,Y_k'\ \text{independent }\chi_k^2,\qquad
S_k(t)=\Pr(W_k\ge t).
$$

If the true column is $i$ and the sign is positive, $T_i$ has law $W_{112}$. For any fixed rival $j$, write $T_i=D_j+U_j$ for the contributions of rows where the columns disagree and agree. Both have law $W_{56}$ and are independent for that particular rival. The rival score is $T_j=U_j-D_j$. Thus beating $i$ requires $D_j\le0$, with probability $f=F_{56,56}(e^{-0.8})$. On the common event $T_i\ge t$, this implies $U_j\ge t$. A union bound gives

$$
\Pr(\mathrm{error}\mid+)\le 1-S_{112}(t)+127 f S_{56}(t).
$$

When the sign is negative, selecting the true group is the only error. This requires beating any one fixed rival, with probability at most $f$ by sign reversal. No independence between different rivals was used.

For reproduction, let $m=k/2$, $a=e^{-b}/2$, $c=e^b/2$. Conditioning on the subtracted Gamma variable and using the integer-shape Gamma survival function gives, for $t\ge0$,

$$
S_k(t)=e^{-at}\left(\frac c{a+c}\right)^m
\sum_{j=0}^{m-1}\sum_{h=0}^j
\frac{(at)^{j-h}}{(j-h)!}\binom{m+h-1}{h}
\left(\frac a{a+c}\right)^h .
$$

At $t=52$, $1-S_{112}(52)=0.04515357498$, $S_{56}(52)=0.34942511517$, and $f=0.00163154137$. Combining both signs,

$$
d^\star_{\rm cube}(224)
\le \tfrac12[1-S_{112}(52)+127 f S_{56}(52)+f]
<0.059595.
$$

Therefore, at the primary point, with the specified fixed transfer rule,

$$
d^\star_{\rm cube}(224)<0.059595
<r_A(.9)\simeq0.108946
<0.330899<d^\star_{\rm menu}(224).
$$

The gap exceeds 0.02 on both sides. The simulation remains useful because it measures the actual performance of named, implementable rules, including a better empirical cube risk than this analytical upper bound. The result compares a **fixed** archive with two **optimized direct** classes. It does not show that a direct policy beats optimal archive-assisted use of 32 probes at this setting. At full inheritance the same cube upper bound is below $e=0.06624852$, so the first strict archive win against the cube infimum for this fixed rule must be later than 64 uses. The stronger quantifier about every possible archive rule at $H=26$ in the original proof remains useful.

**C. Three inexpensive consequences.**

| Comparison | Computation | Interpretation |
|---|---|---|
| Delayed menu, $M=48,L=128,\rho=.9$ | With $C=32$, part A gives $d^\star_{\rm menu}\ge0.46183408$. The matched policy gives $d^\star_{\rm menu}\le0.49322264$. Thus $0.35288<G/\Delta<0.38428$. | At price $\Delta$, two uses cannot repay the archive and three suffice against the optimal menu-only policy. R1’s [3,4] is valid and loose. |
| Unrestricted, $C=80$ | Retain $h(p_+)+p_+\log(L-1)\ge\log L-Cb^2/4$ in Fano’s inequality, with binary entropy in nats. Invert on the increasing branch up to $1-1/L$. Larger errors already meet the bound. | $d^\star_{\rm cube}(80)\ge0.11488360$. The fixed rule wins at $M=48,H=256,\rho=.9$ and at $M=12,H=64,\rho=.9$, where its upper bound is 0.109239. These are strict wins. The lower bound on the gain is below 0.02. At $H=220,M=48$ the refined bound is only about 0.09226. |
| Full inheritance, fixed archive | Part A gives a lower bound above 0.06973 at $C=1,149$ ($H=11$). Fano gives a bound above 0.06767 at $C=95$ ($H=193$). Part B rules out a cube win for the archive through 64 uses. | The first-win brackets for the specified fixed rule tighten from [2,156] and [27,220] to [2,11] and [65,193], respectively, under the common allowance. Keep the original results as registered and report refinements separately. |

At the same 64-use horizon and 90% copy probability, the 12-task archive thus beats its matched unrestricted direct option strictly, while the 48-task archive loses materially to its matched option. The two comparisons have different total budgets. They do not compare two archive purchases under a single fixed budget. This is a useful practical illustration of the opportunity cost in Proposition 1.

**Space-conscious implementation.** A short main-text corollary can report the ordering. Part A plus the existing empirical cube bound is the smallest defensible upgrade. The full construction and finite sum fit naturally in EC.2 if an entirely analytical claim is desired. This addition requires no change to the registered protocol, no fresh draws, and no release of held-out outcomes.

**Final editorial test.** A reader finishing the abstract should be able to say what is being purchased, which alternative use of the calls is feasible, what the archive cannot reveal, and which comparison is empirical. A reader finishing §7 should be able to reproduce the risk contrast and explain why the development result justified stopping. R1 does not yet pass those tests.



## Part II — Line-by-line editorial audit

The 473 annotations below cover 301 source lines. A source line often contains an entire paragraph. Each excerpt is a literal substring of the numbered input line, preserving TeX spelling, case, punctuation, and spacing. Each line number plus the section or float identifies the passage. The accompanying tab-separated file contains the same entries for sorting and searching.

**How to use these edits.** Read the replacement as wording for its sentence, clause, heading or table entry. Some entries condense a passage whose data remain in a table or in the companion. They are editorial alternatives, not a script for global substitution. Where a replacement begins a new sentence, repunctuate the surrounding clause. Apply the column change to Table 5 as a unit or retain the existing columns. Keep all numerical exceptions and protocol disclosures in at least one indicated location. Wording about the anonymous deposit assumes its inventory is verified.

**Scope.** I read the title, running head, abstract, keywords, headings and text of §§1–8, all nine tables, all four captions, both declarations, the proofs and notes in EC.1–6, and the bibliography. The running head and anonymous placeholders need no change. All 36 bibliography keys are cited, and all explicit reference keys resolve in the supplied text. Bibliographic titles should retain their published wording. The text packet ends the document before appending the bibliography for inspection. I have not treated that packaging as a compilation error or independently authenticated every bibliographic field.

**What the style scan found.** The recurrent problem is compressed technical narration, especially the terms “retirement,” “falsifier,” “ledger,” “certified,” and “gate” used outside their necessary statistical context. The text contains “delineate” and “serves as.” I found no reason to manufacture examples of “underscores” or “not only … but also.” Style cannot establish who wrote a sentence. The authors’ AI disclosure should remain.

**Navigation**

| Passage | Edit range | Count |
|---|---|---:|
| Front matter and abstract | E001–E008 | 8 |
| Introduction | E009–E047 | 39 |
| Related literature | E048–E064 | 17 |
| Acquisition economics | E065–E116 | 52 |
| Replication design | E117–E160 | 44 |
| Statistical limits | E161–E201 | 41 |
| Study 3 | E202–E251 | 50 |
| Studies 1 and 2 | E252–E312 | 61 |
| Discussion and declarations | E313–E339 | 27 |
| EC.1 | E340–E370 | 31 |
| EC.2 | E371–E391 | 21 |
| EC.3 | E392–E400 | 9 |
| EC.4 | E401–E418 | 18 |
| EC.5 | E419–E447 | 29 |
| EC.6 | E448–E473 | 26 |

### Front matter and abstract

#### Source comment

**E001 · L33**  
**Source**  `% Canonical conflict-free macros (synced with TERMINOLOGY_AND_SYMBOLS.md)`

**Revision**  `% Notation`

*Source only. Remove the internal file reference from the anonymous source.*

#### Title and running head

**E002 · L61**  
**Source**  `When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty`

**Revision**  `When Is a Simulation Archive Worth Buying? Replication and the Value of Off-Menu Probes`

*Optional. The existing question is strong. This alternative foregrounds the operational decision.*

#### Abstract

**E003 · L64**  
**Source**  `Historical simulation archives are often justified by statistical transferability, yet recovering shared structure does not guarantee economic value when baseline variance scales are unknown and interaction signs flip across tasks.`

**Revision**  `Should a firm simulate past tasks if those same calls could help it choose a policy today?`

*Open with the resource tradeoff.*

**E004 · L64**  
**Source**  `Within a sign- and scale-uncertain heteroscedastic model over orthogonal Walsh supports, we derive exact replication-design laws and two-sided acquisition frontiers comparing paid archives against direct online simulation under matched budgets and menu-timing constraints.`

**Revision**  `We study tasks that share a pair of factors affecting variance. The direction of the effect can change from one task to the next.`

*Walsh characters are orthogonal under the uniform law. Their realized columns need not be.*

**E005 · L64**  
**Source**  `In the weak-signal limit, eliminating unknown task scales shifts optimal depth from $\sqrt{2B}$ to $\sqrt{2B/3}$ under random designs; by contrast, fixed-signal error exponents peak at bounded depth, proving noncommuting limits, while balanced or conditioned designs reverse depth preference.`

**Revision**  `For independent uniform design rows, the depth that best separates two candidate pairs under weak signals is asymptotic to $\sqrt{2B}$ with known scales and $\sqrt{2B/3}$ with variance proportions. At fixed signal, the error exponent averaged over designs peaks at bounded depth.`

*Define $B$ as calls per task. Keep the two distinct conditioning results in §4.*

**E006 · L64**  
**Source**  `Coupling archive decoding to fresh target polarities, we constructively prove a two-sided acquisition crossover at full inheritance---strict one-use direct dominance and multi-use archive dominance over every menu-confined and unrestricted direct rule---paired with a two-group zero-value falsifier.`

**Revision**  `With 128 groups and full inheritance, direct simulation wins at one use and the archive wins at 256 uses under both probing rules. With two groups, the archive adds no information about which group to choose at equal online capacity.`

*Concrete witnesses displace a chain of labels. State the no-sharing condition in the combined abstract.*

**E007 · L64**  
**Source**  `A pre-registered 16,384-draw study exposes a sharp interior reversal: at identical parameters, archive transfer beats named menu-confined controls yet loses to unrestricted hypercube controls.`

**Revision**  `In 16,384 paired draws, the best tested direct rule had estimated regret of 0.406 with menu probes and 0.039 with unrestricted probes, against 0.109 for transfer.`

*Specify normalized loss and the setting in the integrated abstract. The unrestricted set includes the menu rules.*

**E008 · L64**  
**Source**  `Conversely, across 150 project scheduling templates, paid transfer passes 0 of 17 development checks and trails direct racing, regression, and nominal schedules, showing how probing rules, reuse horizon, and simulator speed govern archive value.`

**Revision**  `On 150 development templates, a scheduling transfer policy met none of 17 criteria and had higher mean loss than direct racing, regression, and the nominal schedule.`

*The simulator speed did not vary experimentally.*

### Introduction

#### §1 · Opening

**E009 · L77**  
**Source**  `Organizations that repeatedly solve stochastic operational problems---selecting project schedules under uncertain activity durations, sizing capacity buffers across regional networks, or configuring service policies under shifting demand---frequently face an upstream capital-allocation question before any single decision is optimized: \emph{should they invest simulation budget in building a historical archive across related tasks, or spend every available simulator call directly on the current decision menu?}`

**Revision**  `A planner must choose a schedule before tomorrow's shift. Should the planner spend scarce simulation calls learning from past projects or reserve them for the schedules under consideration?`

*Use one operational example to make the opportunity cost concrete.*

**E010 · L77**  
**Source**  `In high-dimensional stochastic systems, evaluating an entire menu of candidate policies online is expensive because degrees of freedom outnumber feasible runs.`

**Revision**  `With 128 candidate schedules and 32 calls, even one run per schedule exceeds the online budget.`

*The binding constraint is the number of alternatives relative to calls. The numbers illustrate the model.*

**E011 · L77**  
**Source**  `A natural remedy is to pool historical simulation runs across past tasks and exploit shared structural regularities, such as orthogonal low-order variance interactions that govern tail risk.`

**Revision**  `Past runs may reveal which pairs of decisions affect variability.`

*Avoid assuming orthogonality in the scheduling example.*

**E012 · L79**  
**Source**  `Yet statistical recoverability and operational profitability are fundamentally different criteria.`

**Revision**  `How many target calls does that information save?`

*Replace the abstract contrast with the decision.*

**E013 · L79**  
**Source**  `Cross-task simulation archives confront two pervasive structural hazards that rarely appear in classical single-task metamodeling.`

**Revision**  `We allow baseline variances and the signs of interaction effects to vary by task.`

*Avoid an unsupported prevalence claim.*

**E014 · L79**  
**Source**  `First, \emph{scale uncertainty}: historical tasks operate at heterogeneous baseline noise levels that shift arbitrarily across regimes, plants, or calendars. Second, \emph{sign uncertainty}: even when the same subset of decision interactions drives dispersion across tasks, the direction of each interaction can reverse unpredictably from one deployment to the next.`

**Revision**  `A pair of decisions that raises variability in one plant may reduce it in another, even after adjusting for their different baseline variances.`

*Define the terms once. One example carries both effects.*

**E015 · L79**  
**Source**  `Under sign reversal, transferring signed point estimates from past tasks actively misleads target decisions; only the \emph{support} of the variance surface---which interactions matter, rather than their past signs---can safely transfer.`

**Revision**  `When the target sign is independent and fair, the archive can identify the active pair but leaves the direction of its target effect unknown.`

*A signed estimate need not cause harm. A rule can ignore it.*

**E016 · L79**  
**Source**  `Even when that support is recovered with near-certainty, buying the archive still carries an explicit opportunity cost: every simulator call spent offline is either a call forgone from direct online screening (when decision menus arrive in advance) or an upfront capacity expenditure that must be repaid over repeated future deployments (when offline capacity expires before menus are revealed).`

**Revision**  `If the menu is known in advance, the planner can spend the same calls directly on the candidates. If capacity expires before the menu arrives, future savings must cover the upfront cost.`

*Keep timing and pricing distinct.*

**E017 · L81**  
**Source**  `This paper develops a unified statistical and economic theory for designing and pricing historical simulation archives under sign and scale uncertainty, paired with three pre-registered empirical studies that delineate both where paid archives deliver decisive gains and where they fail. Our analysis treats the buyer's decision as the central organizing object.`

**Revision**  `We compare a fixed archive policy with the best direct policy allowed to use the same resources. The experiments also compare specific implementable rules.`

*Accurately separates theoretical and empirical claims. Identify each study's design status locally.*

**E018 · L81**  
**Source**  `To know whether an archive is worth acquiring, the buyer must simultaneously solve two coupled problems: how to allocate offline budget between design breadth (distinct policies simulated per historical task) and replication depth (independent replications per policy) so that shared variance structure is recovered cleanly despite unknown scales and flipping signs, and how to price the resulting archive against competitive direct online selection rules operating under the same information and call budgets.`

**Revision**  `For a given archive budget, we first ask how many times to replicate each sampled design row. We then assess the resulting decision rule against direct simulation.`

*IID rows can repeat. The manuscript solves two related comparisons, without joint optimization.*

#### Figure 1 · Caption

**E019 · L86**  
**Source**  `Economic architecture comparing paid archive construction against direct online selection under advance menu access ($C_H = B_t + \lfloor A_{\mathrm{off}}/H \rfloor$, menu-confined vs.\ unrestricted hypercube probing) and delayed menu access (expiring offline capacity priced at $p_{\mathrm{off}} A_{\mathrm{off}}$).`

**Revision**  `How menu timing changes the comparison. With advance access, direct simulation has $C_H=B_t+\lfloor A_{\mathrm{off}}/H\rfloor$ calls for menu or unrestricted probes. With delayed access, both policies have $B_t$ calls and the archive costs $p_{\mathrm{off}}A_{\mathrm{off}}$.`

*The caption should explain what changes in the two panels or branches.*

#### §1.1 · Contributions

**E020 · L90**  
**Source**  `Summary of Main Contributions`

**Revision**  `Archive Value and Replication Depth`

*A descriptive heading can replace the introduction to a five-item list.*

**E021 · L92**  
**Source**  `Ordered from the buyer's economic decision down to its supporting statistical foundations, this paper makes five primary contributions:`

**Revision**  `The value of an archive depends on what the analyst could learn by spending the same calls directly.`

*Use one topic sentence, or omit it if the preceding paragraph already says this.*

**E022 · L95**  
**Source**  `Constructive Two-Sided Acquisition Economics`

**Revision**  `When reuse pays`

*Use this heading only if the list stays.*

**E023 · L95**  
**Source**  `We formalize advance-access and delayed-access archive acquisition frontiers in units of target simulator calls and deployment reuse horizons $H$`

**Revision**  `We price the archive in forgone calls when menus arrive early and in loss units when capacity expires`

*The two budgets have different units.*

**E024 · L95**  
**Source**  `On an explicit $K = 128$-action heteroscedastic conditional value-at-risk (CVaR) problem`

**Revision**  `With 128 actions and conditional value-at-risk (CVaR) as the loss`

*Keep the first CVaR definition in the main text.*

**E025 · L95**  
**Source**  `constructively proves \emph{both} strict one-use direct dominance`

**Revision**  `shows that one use favors direct simulation`

*Move the numerical brackets, comparator quantifiers, and bounds to Theorem 2. The condensed passage in Part I replaces the entire list.*

**E026 · L95**  
**Source**  `Holding the exact same archive, budget, and signal amplitude fixed while coarsening the menu to $L = 2$ groups yields a matched zero-value falsifier whose optimal incremental archive value is identically zero at every inheritance probability and horizon.`

**Revision**  `With two groups and equal online capacity, even an optimally used archive has zero incremental value for every inheritance probability and horizon.`

*Specify what is equal. The two groups do not exclude direct gains from additional calls.*

**E027 · L97**  
**Source**  `Noncommuting Replication-Design Laws Under Sign and Scale Uncertainty`

**Revision**  `How replication depth depends on signal strength`

*Use concrete headings. State the mathematical distinction in the sentence.*

**E028 · L97**  
**Source**  `both single-site designs ($n = 1$, no within-task contrast) and single-replicate designs ($r = 1$, no sample variance) carry zero support information`

**Revision**  `one site cannot identify the active pair, and one replicate cannot furnish the sample variance used by our decoder`

*The second case lies outside the defined experiment.*

**E029 · L97**  
**Source**  `Taking the weak-signal limit first ($b \downarrow 0$ before $B \to \infty$) under iid uniform Walsh designs yields exact square-root allocation laws`

**Revision**  `For independent uniform design rows, the weak-signal coefficient of pairwise separation yields two asymptotic depth rules`

*The ratios are asymptotic and the grid condition matters.*

**E030 · L97**  
**Source**  `Taking the budget limit first at fixed signal $b > 0$ overturns this scaling completely`

**Revision**  `At fixed $b>0$, the exponent averaged over designs instead peaks at bounded depth`

*Cut the repeated peak values here. Keep them in §4 and Figure 2.*

**E031 · L97**  
**Source**  `Equally important for experimental design, we show that both balanced orthogonal fixed-column designs and conditioning on a typical realized random design (Corollary~\ref{cor:cond_design}) reverse the fixed-depth preference, isolating the role of rare poor random designs and deliberate design control.`

**Revision**  `For a fixed balanced orthogonal pair, the weak-signal coefficient increases with depth. On typical random designs the limiting exponent increases across fixed depths.`

*These results concern different limits and different criteria.*

**E032 · L99**  
**Source**  `Sign-Reversal Protection and Frontier Accounting`

**Revision**  `What the archive cannot predict`

*The rank-one result is a secondary illustration.*

**E033 · L99**  
**Source**  `Proposition~\ref{prop:breakeven} translates these information limits into exact integer break-even horizons (including ties and ex ante remainder assignment) and highlights a critical one-sided asymmetry: beating a named direct baseline never proves dominance over the direct infimum $d^\star_{\mathcal{Q}}(C)$, whereas a single feasible direct winner disproves dominance of a fixed archive rule.`

**Revision**  `Proposition~\ref{prop:breakeven} converts a direct risk curve into integer thresholds under a common call allowance. A single feasible direct rule can disprove an archive advantage. Proving an advantage over the whole class requires a lower bound on direct risk.`

*Proposition 1 is independent of Theorem 1. The remainder formula reprices the comparison.*

**E034 · L101**  
**Source**  `Controlled Interior Reversal Across Direct Control Classes`

**Revision**  `The effect of permitting off-menu probes`

*For the empirical comparison identify the two sets of tested rules.*

**E035 · L101**  
**Source**  `In a pre-registered single-run simulation experiment`

**Revision**  `In the preregistered comparison`

*Retain draw counts in §6 and move computing details to EC.5.*

**E036 · L101**  
**Source**  `where analytical endpoints alone leave the verdict open`

**Revision**  `where the bounds in Equation~\eqref{eq:direct_lbs} do not order the policies`

*The stated bounds are sufficient. Further analysis is possible.*

**E037 · L101**  
**Source**  `certifying on the simultaneous $95\%$ event a material transfer gain of at least $0.282385$ gap units`

**Revision**  `giving a simultaneous 95\% lower confidence bound of 0.282385 on the gain over the best tested menu policy`

*Keep this once in Table 2.*

**E038 · L101**  
**Source**  `flipping the verdict on the simultaneous $95\%$ event to a material transfer loss of at least $0.055697$ gap units (comparing the specified control classes without claiming causal attribution to probing geometry alone)`

**Revision**  `giving a simultaneous 95\% lower confidence bound of 0.055697 on the loss relative to the best tested unrestricted policy`

*State once in §6 that both the allowed probes and algorithms change.*

**E039 · L101**  
**Source**  `Delayed-access pricing further confirms rapid payback`

**Revision**  `When offline capacity expires, the archive repays a price of one loss gap in three uses against the tested menu rules`

*Keep the analytical interval in Table EC.2 and label the price as illustrative.*

**E040 · L103**  
**Source**  `Design Validation, Operational Negative Boundary, and Supporting Statistical Limits`

**Revision**  `What the other studies establish`

*Prefer the integrated two-paragraph contribution statement in Part I.*

**E041 · L103**  
**Source**  `Study 1 validates scale-invariant recovery under unknown task scales on 32 confirmation blocks, demonstrates how over-deep archives degrade recovery, and empirically retires over-parameterized blockwise borrowing lattices and fixed-frequency spectral transfer.`

**Revision**  `Across 32 blocks, intermediate depths often recovered the active pair more frequently. The prespecified lattice comparison failed its improvement criterion. A separate single-task experiment examined spectral misspecification.`

*Preserve the distinction between the formal test and the diagnostic.*

**E042 · L103**  
**Source**  `with 78 confirmation classes / 390 templates permanently excluded after pre-outcome DAG deduplication and development failure`

**Revision**  `with 390 templates in 78 reserved classes left unevaluated after the development criteria were missed`

*Define DAG when first needed. No templates were removed by deduplication.*

**E043 · L103**  
**Source**  `paid transfer passes $0/17$ one-sided $95\%$ class Student margins`

**Revision**  `none of the 17 one-sided 95\% upper confidence limits met its prespecified margin`

*It is the upper limit that is compared to a margin.*

**E044 · L103**  
**Source**  `even zero-call nominal schedules outperform Primary Archive Transfer`

**Revision**  `the nominal schedule had lower average loss than the primary transfer policy`

*Keep the timing numbers in Table 4 and preserve the timed comparator name.*

**E045 · L103**  
**Source**  `extend replication allocation to non-Gaussian replicates via exact rational kurtosis verification, prove persistent Gamma joint-mode bias and non-Gaussian kurtosis bias restoration, and prove a two-world moment-only minimax CVaR regret floor of $0.097023$`

**Revision**  `examine a non-Gaussian design criterion, the bias of fitted log variances, and the limits of ranking by moments alone`

*The rational computation illustrates the lemma. The minimax value rounds to 0.097023, which slightly exceeds the exact lower bound.*

#### §1.2 · Roadmap

**E046 · L106**  
**Source**  `\subsection{Organization of the Paper}`

**Revision**  `\noindent Sections~\ref{sec:acquisition}--\ref{sec:stat_boundaries} develop the pricing and design results.`

*Use a short transition without a roadmap subheading. The next edit provides the full alternative.*

**E047 · L108**  
**Source**  `Section~\ref{sec:lit} situates our results within the simulation design, offline-to-online selection, heteroscedastic testing, and tail-risk literatures.`

**Revision**  `Sections~\ref{sec:acquisition}--\ref{sec:stat_boundaries} develop the pricing and design results. We present the acquisition experiment first, followed by the design and scheduling studies. Proofs and supplementary results appear in the Electronic Companion.`

*Use this in place of the heading and the entire roadmap. Avoid duplicating the transition directly above.*

### Related literature

#### §2 · Related literature

**E048 · L116**  
**Source**  `Our work sits at the intersection of four literatures in simulation methodology, experimental design, and decision analysis: heteroscedastic simulation metamodeling and replication allocation, offline-simulation-online-decision (OSOD) and ranking and selection, heteroscedastic discrimination and Laplace-bias analysis, and tail-risk simulation and information acquisition economics. Companion Table~EC.4 provides an itemized differentiation matrix across 15 reference families; here we synthesize the methodological distinctions that motivate our formulation.`

**Revision**  `Existing work guides both the allocation of simulation runs and the use of offline data for selection. We ask when learning a variance interaction is worth the calls it displaces. Table~\ref{tab:ec_prior_art} compares the statistical objectives.`

*Remove the taxonomy and the unexplained OSOD versus OSOA switch.*

#### §2 · Replication

**E049 · L119**  
**Source**  `Subsequent design work investigates how to trade off new design sites against repeated evaluations:`

**Revision**  `Subsequent work studies when a new design point is worth more than another replicate.`

*Retain the individual citations with the claims they support.*

**E050 · L119**  
**Source**  `develop likelihood-based heteroscedastic Gaussian process (GP) modeling exploiting replication`

**Revision**  `use replicated observations to fit heteroscedastic Gaussian processes (GPs)`

*Remove the noun stack and vary the consecutive verbs.*

**E051 · L119**  
**Source**  `This shift in statistical experiment produces the noncommuting $\sqrt{2B}$ / $\sqrt{2B/3}$ weak-signal scaling versus bounded fixed-signal depth, together with explicit fixed-column aliasing and conditional-design boundaries.`

**Revision**  `In our experiment an interaction can change sign between tasks. This changes how replication affects the ability to distinguish candidate pairs.`

*The two square-root laws do not constitute the two orders of limits.*

#### §2 · Selection

**E052 · L121**  
**Source**  `Offline Simulation, Contextual Selection, and Ranking and Selection.`

**Revision**  `Offline Simulation and Selection with Covariates.`

*Avoid repeating selection.*

**E053 · L122**  
**Source**  `Recognizing that online response times are often tightly constrained,`

**Revision**  `To reduce the amount of simulation needed at decision time,`

*Tie the claim to the objective.*

**E054 · L122**  
**Source**  `Closer to our cautionary focus on imperfect historical data,`

**Revision**  `For settings with historical arm observations,`

*Avoid attributing an attitude to the literature.*

**E055 · L122**  
**Source**  `Existing OSOD and R\&CS studies evaluate offline simulation either under a fixed offline design or for covariate-driven mean-selection policies.`

**Revision**  `In these models the analyst learns how performance or the preferred action varies with observed covariates. Here the target sign is unobserved and independent of the archive.`

*Use after the covariate papers and before the bandit discussion. Avoid a field-wide exclusion.*

**E056 · L122**  
**Source**  `By contrast, Proposition~\ref{prop:breakeven} and Theorem~\ref{thm:crossover} explicitly price the historical archive in units of competitive direct target calls (under both advance and delayed menu access), couple scale-invariant support recovery to fresh target sign uncertainty, and show that changing the admissible direct probing class and control rules reverses whether buying the archive is profitable.`

**Revision**  `Proposition~\ref{prop:breakeven} prices advance access in forgone calls and delayed access in loss units. Theorem~\ref{thm:crossover} establishes a change in the preferred policy with reuse. Study~3 compares two sets of direct rules at a common horizon.`

*In R1 the theorem establishes a horizon crossover. The study supplies the comparison across policies.*

#### §2 · Discrimination and bias

**E057 · L124**  
**Source**  `Heteroscedastic Discrimination, Scaled Invariance, and Joint-Mode Bias.`

**Revision**  `Variance Discrimination, Scale Invariance, and Joint-Mode Bias.`

*Use the standard invariance term.*

**E058 · L125**  
**Source**  `Testing between heteroscedastic structures connects to optimal discrimination designs`

**Revision**  `Distinguishing two variance models is related to optimal designs for discrimination`

*Distinguish testing against constant variance from identifying an active pair.*

**E059 · L125**  
**Source**  `our fixed-signal analysis explicitly controls the fair polarity mixture and the cost of discarding each task's total variance via the scaled Dirichlet family`

**Revision**  `we use the scaled Dirichlet family to bound the effect of discarding each task's variance total when each task has a fair sign`

*Attach the distributional citation here. Put the profiling distinction in EC.6.*

**E060 · L125**  
**Source**  `proving finite-sample uniform-integrability convergence of expected joint-mode bias, exact double-order skew cancellation to $O(t^3)$, and first-order linear bias restoration whenever replicate kurtosis departs from Gaussianity ($\kappa \neq 3$)`

**Revision**  `showing that the limiting bias is negative under the Gamma law. The skew correction removes the terms in $t$ and $t^2$, but a term in $t$ remains when replicate kurtosis differs from three`

*Uniform integrability is a proof device. The limit in sites comes first.*

**E061 · L125**  
**Source**  `For structured high-dimensional interaction priors, orthogonal additive kernels`

**Revision**  `In the synthetic experiments we use orthogonal additive kernels`

*Move the sentence and its citations to Study 1. Retain the separate reference to interaction models.*

#### §2 · Tail risk and information

**E062 · L128**  
**Source**  `In project scheduling under duration uncertainty,`

**Revision**  `Related work on decisions under uncertainty includes moment bounds and models for project risk.`

*Replace the lead-in and start the citations as a new sentence. The order-statistics work is broader than scheduling.*

**E063 · L128**  
**Source**  `Finally, pricing offline information nets out sampling expenditure much like expected net benefit of sampling \citep{rothery2020} and active anomaly detection \citep{cohen2015}.`

**Revision**  `Our delayed-access criterion subtracts the cost of sampling from its expected benefit \citep{rothery2020}. Adaptive anomaly detection \citep{cohen2015} is relevant to the search for an exceptional group.`

*Separate the accounting precedent from the statistical search problem.*

**E064 · L128**  
**Source**  `a sharp two-world minimax regret floor ($0.097023$) when decisions rely solely on action means and variances---explaining why direct tail observations remain indispensable whenever tail shapes vary across alternatives.`

**Revision**  `a minimax regret of approximately $0.097023$ for two specified worlds. Their first two moments agree across worlds, so a rule using only those moments cannot always rank the actions correctly.`

*Tail observations are one way to distinguish the worlds. Assumptions about the law could also do so.*

### Acquisition economics

#### §3 · Opening

**E065 · L134**  
**Source**  `Problem Formulation and Acquisition Economics`

**Revision**  `The Decision to Buy a Simulation Archive`

*Optional shorter heading.*

**E066 · L136**  
**Source**  `We begin from the buyer's economic decision. Rather than assuming that statistical support recovery automatically justifies offline simulation expenditure, we formalize the sign- and scale-uncertain simulation environment, establish the irreducible cost of protecting against sign reversals, derive exact advance- and delayed-access break-even frontiers, and prove our constructive two-sided acquisition crossover theorem.`

**Revision**  `An archive can identify which interaction affects risk. The buyer must still learn the direction of its effect on the current menu.`

*Start with the mechanism and remove the second roadmap.*

#### §3.1 · Source and target model

**E067 · L138**  
**Source**  `The Sign- and Scale-Uncertain Archive and Target Model`

**Revision**  `Source Tasks and Target Decisions`

*The assumptions are easier to define in the text.*

**E068 · L140**  
**Source**  `A historical \emph{simulation archive} consists of $M \ge 1$ independent source tasks`

**Revision**  `A \emph{simulation archive} contains $M\ge1$ source tasks that are independent conditional on the shared interaction $J$`

*The common latent support induces marginal dependence. Treat the fixed scales as parameters.*

**E069 · L140**  
**Source**  `design sites $X_{s1},\dots,X_{sn} \in \{-1,1\}^d$`

**Revision**  `sampled design rows $X_{s1},\dots,X_{sn}\in\{-1,1\}^d$, which may repeat,`

*Use a fresh replication batch for each row even if two rows coincide.*

**E070 · L142**  
**Source**  `capturing the hardest regime in which past effect directions convey zero marginal sign bias`

**Revision**  `so that neither direction is more likely a priori`

*No stated least-favorable result across all decisions and polarity laws.*

**E071 · L146**  
**Source**  `Replicate $\ell \in \{1,\dots,r\}$ at site $i$ of task $s$ yields $\mu_{si} + \sqrt{\nu_{si}}\,\varepsilon_{si\ell}$`

**Revision**  `Replicate $\ell$ at site $i$ in task $s$ is $Y_{si\ell}=\mu_{si}+\sqrt{\nu_{si}}\varepsilon_{si\ell}$ for $\ell=1,\dots,r$`

*Define the raw response before using it in the sample variance.*

**E072 · L148**  
**Source**  `Because $\lambda_s > 0$ varies arbitrarily across source tasks, we distinguish two archive observation experiments (in both of which the decoder observes the design rows $X_{si}$):`

**Revision**  `Both decoders observe the design rows. They differ in how they use the sample variances.`

*Start the next clause with a capital letter.*

**E073 · L148**  
**Source**  `any two distinct Walsh columns`

**Revision**  `the two columns induced by distinct candidate pairs`

*The realized vectors can coincide. Define $\chi_A(x)=\prod_{j\in A}x_j$ for the symmetric-difference calculation.*

**E074 · L150**  
**Source**  `a target interaction pair $J'$ that inherits $J' = J$ with probability $\rho \in [0,1]$ and otherwise is drawn uniformly from the dictionary.`

**Revision**  `a target pair $J'$. With probability $\rho$ we copy $J$, and otherwise we draw uniformly from all $D$ pairs. Thus $\Prob(J'=J)=\rho+(1-\rho)/D$.`

*Use inheritance for the copying event. Use agreement for equality.*

**E075 · L150**  
**Source**  `Crucially, each target deployment draws a \emph{fresh fair polarity}`

**Revision**  `Each deployment draws a fair sign`

*Remove emphasis and delete the immediately repeated independence qualifier where redundant.*

**E076 · L150**  
**Source**  `Thus an archive that accurately recovers $J$ still cannot determine whether $\chi_J(x) = +1$ or $\chi_J(x) = -1$ lowers target risk without spending online target calls.`

**Revision**  `Even if $J'=J$ and the archive identifies $J$, the archive leaves the target sign equally likely to be positive or negative. In the Gaussian model of Section~\ref{sec:theorem3}, that sign determines which group has lower risk.`

*At this point $W_k$ is general. A variance ordering need not determine it.*

#### §3.2 · Sign risk and Theorem 1

**E077 · L152**  
**Source**  `The Irreducible Price of Sign-Reversal Protection`

**Revision**  `Learning the Target Sign`

*Theorem 1 bounds statistical error.*

**E078 · L154**  
**Source**  `Before comparing archive transfer against direct online screening, we quantify how much target information any adaptive policy requires simply to guard against a sign reversal on a \emph{known} support.`

**Revision**  `Suppose the archive has already identified the active pair. In the Gaussian experiment below, the affinity between the two sign hypotheses is the same at every site.`

*Give the reason adaptive site choice cannot remove the bound before stating it.*

**E079 · L156**  
**Source**  `Adaptive Sign-Reversal Floor and Rank-One Projection Floor`

**Revision**  `Sign Error under Adaptive Sampling and Approximation by One Direction`

*Identify the two distinct experiments.*

**E080 · L157**  
**Source**  `contrast-only histories that observe only within-batch sample variances`

**Revision**  `histories containing only within-batch sample variances`

*Remove the repeated restriction.*

**E081 · L168**  
**Source**  `Suppose an active set $S$ of size $q_{\mathrm{pair}}$`

**Revision**  `In a separate model with multiple active interactions, suppose a set $S$ of size $q_{\mathrm{pair}}$`

*Part (c) changes the model. Independence of the frozen direction from all signs remains essential.*

**E082 · L175**  
**Source**  `rule out zero-harm adaptation when target signs flip`

**Revision**  `give a positive lower bound on sign error at any finite target budget`

*An error floor does not establish excess risk relative to another policy.*

**E083 · L175**  
**Source**  `a single frozen vector can align with at most one degree of freedom, leaving at least $(q_{\mathrm{pair}}-1)b^2$ residual variance energy.`

**Revision**  `on average, projecting onto that direction leaves squared coefficient error of at least $(q_{\mathrm{pair}}-1)b^2$.`

*The inequality is in expectation. Some realizations can be fit exactly.*

**E084 · L175**  
**Source**  `This directly motivates transferring \emph{unsigned support structure} rather than a fixed signed direction.`

**Revision**  `We therefore use the archive to select a candidate pair and use target calls to compare groups.`

*Specify the actual action.*

#### §3.3 · Pricing and Proposition 1

**E085 · L177**  
**Source**  `Advance vs.\ Delayed Acquisition Break-Even Frontiers`

**Revision**  `Break-Even Horizons under Two Menu Timings`

*Avoid stacking modifiers.*

**E086 · L179**  
**Source**  `Fix a stationary deployment marginal distribution with integrable regret`

**Revision**  `Assume every deployment has the same marginal distribution and finite expected regret`

*Retain linearity of expectation. Dependence through the archive is allowed.*

**E087 · L179**  
**Source**  `Crucially, \emph{neither competitor shares online target histories across deployments}; if direct policies were permitted to pool online histories across deployments, direct selection could learn the shared support dynamically over time and $H D_K(C)$ would no longer represent its frontier.`

**Revision**  `Neither policy reuses earlier target outcomes. With such reuse the direct policy could learn the common pair, and its optimal cumulative risk need no longer equal $H D_K(C)$.`

*Give an application such as simultaneous decisions. Use $D_K^{\mathcal Q}$ throughout when both classes appear.*

**E088 · L181**  
**Source**  `A basic one-sided asymmetry governs every empirical comparison against a concrete direct policy with regret $R_{\mathrm{race}}(C)$:`

**Revision**  `A feasible race with risk $R_{\mathrm{race}}(C)$ gives an upper bound on the optimal direct risk.`

*Keep the displayed inequality. This is the argument readers will need in §6.*

**E089 · L185**  
**Source**  `Conversely, beating a named direct policy establishes superiority only over that named control, never over the unrestricted infimum $D_K(C)$ unless paired with an analytical lower bound on $D_K(C)$.`

**Revision**  `To establish an advantage over the entire class, one needs a lower bound on its best attainable risk or a proof that the comparator is optimal.`

*The class could be restricted. Preserve the quantifier.*

**E090 · L187**  
**Source**  `Two operational timing regimes separate how offline calls are priced:`

**Revision**  `Whether unused capacity can fund target calls depends on when the menu arrives.`

*Put the premise before Proposition 1.*

**E091 · L196**  
**Source**  `Then the archive strictly earns its call cost in expected regret if and only if`

**Revision**  `The archive has lower expected regret exactly when`

*Use a direct comparison.*

**E092 · L200**  
**Source**  `Define the additional direct calls required to match or strictly beat transfer by`

**Revision**  `Define the first extra call budgets at which the direct risk infimum weakly or strictly improves on transfer by`

*Matching at the infimum may require an attainment assumption.*

**E093 · L208**  
**Source**  `Then for finite horizons $H \ge 1$: direct screening strictly dominates whenever $H < H^\star(m_{<})$; the two frontiers tie whenever $H^\star(m_{<}) \le H < H^\star(m_{\le})$; and archive transfer strictly dominates whenever $H \ge H^\star(m_{\le})$.`

**Revision**  `For finite $H$, the direct infimum is lower if $H<H^\star(m_{<})$, equals $R_A$ if $H^\star(m_{<})\le H<H^\star(m_{\le})$, and is higher if $H\ge H^\star(m_{\le})$.`

*The threshold statement uses the common integer budget.*

**E094 · L208**  
**Source**  `If the remainder $j = A_{\mathrm{off}} \bmod H$ is assigned ex ante`

**Revision**  `Under a separate rule, assign the remaining $j=A_{\mathrm{off}}\bmod H$ calls in advance`

*Keep the independence conditions and start a new sentence before the replacement risk formula.*

**E095 · L209**  
**Source**  `weak payback holds iff`

**Revision**  `the archive breaks even if and only if`

*Use full prose and put the strict horizon in its own sentence.*

**E096 · L213**  
**Source**  `makes clear why budgets and menu size alone never determine whether an archive is worth buying: one must know both the transfer risk $R_A$ and the direct screening curve $D_K(\cdot)$ under the true observation geometry.`

**Revision**  `shows that the comparison requires both the archive risk and the direct risk curve for the permitted probes.`

*Avoid a universal negative and introduce the next construction.*

#### §3.4 · Construction

**E097 · L215**  
**Source**  `Constructive Two-Sided Acquisition Crossover and Zero-Value Falsifier`

**Revision**  `When Reuse Changes the Preferred Policy`

*Give the two-group case its own descriptive run-in.*

**E098 · L217**  
**Source**  `To prove that the economic tradeoff in Proposition~\ref{prop:breakeven} is genuinely two-sided---neither trivially favoring direct screening nor trivially favoring archives---we construct an explicit CVaR decision environment coupling scale-invariant archive decoding to two distinct direct observation geometries.`

**Revision**  `A menu probe tests one group. An unrestricted probe can split the candidate pairs into two sets. We compare these opportunities while keeping the final actions fixed.`

*Put the key statistical distinction before the 128-action construction.*

**E099 · L225**  
**Source**  `choosing distinct first bits for each action and multiplying by the prescribed product`

**Revision**  `assigning a distinct 128-bit vector of first coordinates to each action and setting each second coordinate to the desired product times the first`

*A single bit cannot distinguish 128 actions.*

**E100 · L229**  
**Source**  `Let $g^\star = g(J')$ denote the special variance group:`

**Revision**  `Write $g^\star=g(J')$ for the exceptional group.`

*State the two sign cases as a separate sentence.*

**E101 · L233**  
**Source**  `so gap-normalized CVaR regret $r_A = R_A / \Delta$ equals the exact probability of deploying a high-variance action.`

**Revision**  `Hence $R/\Delta$ is the probability of choosing a high-variance action for any policy. Write $r_A=R_A/\Delta$ for transfer.`

*Use the general identity before specializing.*

**E102 · L233**  
**Source**  `For each direct probing class $\mathcal{Q} \in \{\mathrm{menu}, \mathrm{cube}\}$, let`

**Revision**  `A menu policy tests only candidate actions. A cube policy can test any binary vector. Both must return a menu action. For each class $\mathcal Q$, let`

*Move the final definitions to the start of this paragraph. Separate the probabilities from their estimates.*

**E103 · L233**  
**Source**  `let $\widehat{d}^{\mathrm{named}}_{\mathcal{Q}}(C)$ denote its Monte Carlo estimate in Study~3.`

**Revision**  `write $\widehat d^{\mathrm{named}}_{\mathcal Q}(C)$ for the minimum of the individual risk estimates in Study~3.`

*Define how selection is performed. The winning estimate need not be unbiased.*

**E104 · L235**  
**Source**  `selects one representative from group $g(\hat{J})$ and one representative uniformly from the remaining $L - 1$ groups`

**Revision**  `selects a representative of $g(\hat J)$, draws a second group uniformly from the other $L-1$ groups, and selects its representative`

*Specify the unit of randomization.*

**E105 · L235**  
**Source**  `conditioning on inheritance and group misses gives the exact gap-normalized transfer risk`

**Revision**  `the comparison has error $e$ if one sampled group is exceptional and average error $1/2$ if neither is. Conditioning on these events gives the normalized risk`

*Give the intuition for the coefficient in (12).*

#### §3.4 · Theorem 2 and discussion

**E106 · L240**  
**Source**  `Constructive Two-Sided Acquisition Crossover and Matched Zero-Value Falsifier`

**Revision**  `Archive Value at One and Many Uses`

*Let part (c) introduce the equal-capacity comparison.*

**E107 · L243**  
**Source**  `even one given $J'$ by an oracle`

**Revision**  `even if the policy observes the target pair $J'$`

*This clarifies that the sign remains unobserved.*

**E108 · L244**  
**Source**  `Multi-use archive dominance across both probing geometries`

**Revision**  `An archive advantage under both probing rules`

*The theorem compares a specified transfer policy to all admissible direct policies.*

**E109 · L249**  
**Source**  `the first strict advance-access archive win thresholds`

**Revision**  `the first horizons at which the specified archive policy has strictly lower risk`

*Identify the policy whose thresholds are bracketed.*

**E110 · L254**  
**Source**  `Matched two-group zero-value falsifier`

**Revision**  `Zero incremental information with two groups`

*Use the same heading in EC.2.*

**E111 · L254**  
**Source**  `Strict advance-access advantage is impossible at any horizon, including sunk archives ($H = \infty$).`

**Revision**  `The archive cannot strictly improve on optimal direct simulation with advance access. This also holds when its acquisition cost is sunk, denoted by $H=\infty$.`

*Distinguish the equal-capacity information result from the finite-horizon cost comparison.*

**E112 · L258**  
**Source**  `Theorem~\ref{thm:crossover} provides the core economic mechanism of the paper. Its proof (Section~EC.2) combines four clean ingredients:`

**Revision**  `Why does reuse change the comparison? At one use the direct policy can sample every action 96 times. At 256 uses it has only 80 calls, while the archive has already localized the interaction.`

*Replace the ensuing proof inventory with the bridge given in Part I. Retain the $M=12$ calculation in EC.2.*

**E113 · L258**  
**Source**  `a fourfold cheaper $M = 12$ archive`

**Revision**  `an archive of 12 tasks at one quarter of the cost`

*State the cost ratio unambiguously.*

**E114 · L258**  
**Source**  `reproduce the exact joint law of any archive-assisted policy`

**Revision**  `reproduce the joint law of the menu orientation and the policy's within-deployment observations and action`

*The argument matches the decision-relevant experiment for one deployment.*

**E115 · L260**  
**Source**  `Two scope caveats deserve emphasis here. First,`

**Revision**  `The brackets in Equation~\eqref{eq:crossing_brackets} bound the first winning horizon under full inheritance.`

*Remove the duplicate bracket summary. Retain the two numerical lower bounds once, at the end of EC.2.*

**E116 · L260**  
**Source**  `which raises the design question tackled next: \emph{how should the buyer choose the offline replication depth $r_s$ inside each source task?}`

**Revision**  `The archive error bound depends on the replication depth. We next ask how to divide the source budget between rows and replications.`

*Give this link its own sentence and name the quantity that connects the sections.*

### Replication design

#### §4 · Opening

**E117 · L266**  
**Source**  `Replication Design for Scale-Invariant Variance Support Recovery`

**Revision**  `Replication Depth for Identifying a Variance Interaction`

*The section also treats known scales.*

**E118 · L268**  
**Source**  `Having established when a recovered support earns its archive cost in Theorem~\ref{thm:crossover}, we now analyze the upstream experimental design problem: \emph{given a fixed call budget $B$ per historical source task, how should the buyer split $B = n r$ between design breadth $n$ and replication depth $r$?}`

**Revision**  `Equation~\eqref{eq:transfer_exact} relates the value of the archive to its probability of missing the target group under inheritance. How should we divide $B=B_s=nr$ source calls between sampled rows and replicates per row?`

*Use $P_g$ to motivate the next criterion. Clarify that $P_g$ measures errors relative to $g(J)$.*

**E119 · L268**  
**Source**  `Under positive signal ($b > 0$; at $b = 0$ all supports tie) and fair random task polarities ($\tau = 0$), single-site designs ($n = 1$) lose all support information because an unknown sign hides whether the lone site is elevated or depressed, while single-replicate designs ($r = 1$) produce no sample variance.`

**Revision**  `At $b=0$ all supports have the same law. For $b>0$ and a fair sign, one row still gives the same mixture for every pair. We require at least two replicates to form the sample variance.`

*This is an observation restriction. Do not assert that raw singletons can never be informative.*

**E120 · L268**  
**Source**  `Whenever an interior divisor $2 \le r \le B/2$ is feasible, optimal depth therefore lies strictly in the interior---and depends dramatically on both whether unknown task scales are eliminated and which asymptotic limit is taken first.`

**Revision**  `For independent uniform rows, any feasible design with $n,r\ge2$ can distinguish two candidate supports with positive probability. We compare these designs under two orders of limits.`

*A fixed design can alias every pair. The conclusion needs a row law and a criterion.*

#### §4.1 · Likelihoods

**E121 · L272**  
**Source**  `observed sample variances $Y_i = S_i^2$`

**Revision**  `sample variances $Y_i=S_i^2$, where we suppress the task index and reserve $Y_{si\ell}$ for raw responses`

*Disambiguate raw observations, sample variances and target probes.*

**E122 · L272**  
**Source**  `dividing the Gaussian-replicate Gamma density by its null ($b = 0$) counterpart`

**Revision**  `dividing the joint density of the scaled sample variances by its density at $b=0$`

*Use the distribution of the actual observations.*

**E123 · L276**  
**Source**  `When task scales $\lambda_s > 0$ are unknown and arbitrary, multiplying all variances in a task by a common positive constant leaves the simplex proportions $p_i = Y_i / S_{\mathrm{tot}}$ ($S_{\mathrm{tot}} = \sum_{m=1}^n Y_m$) invariant; indeed, $p$ is a maximal invariant separating the scaling orbits.`

**Revision**  `Let $S_{\mathrm{tot}}=\sum_iY_i$ and $p_i=Y_i/S_{\mathrm{tot}}$. Two positive variance vectors have the same proportions exactly when one is a positive multiple of the other. Thus $p$ is a maximal invariant under rescaling.`

*Explain the term through the equivalence it represents.*

**E124 · L276**  
**Source**  `Integrating out the task total $S_{\mathrm{tot}} \mid (p, X, \epsilon) \sim \mathrm{Gamma}(T, a\lambda_s^{-1}\sum_i p_i e^{-\epsilon b v_i})$ against the null $\mathrm{Dirichlet}(a,\dots,a)$ marginal \citep{chow2022} yields the scaled Dirichlet likelihood ratio`

**Revision**  `Integrate the joint density of $(S_{\mathrm{tot}},p)$ over $S_{\mathrm{tot}}>0$. Dividing the marginal density of $p$ by its null $\mathrm{Dirichlet}(a,\ldots,a)$ density \citep{chow2022} gives the likelihood ratio`

*The Dirichlet is the null law of the proportions, not a measure for the total. EC.1 gives the correct derivation.*

**E125 · L280**  
**Source**  `Notice that for any fixed polarity $\epsilon$`

**Revision**  `For a given sign $\epsilon$`

*Remove the conversational cue.*

**E126 · L280**  
**Source**  `Under that common normalization, however, because no single scale simultaneously maximizes both polarity components when $\hat{\lambda}_+ \neq \hat{\lambda}_-$, profiling the fair polarity mixture yields a strictly smaller value than averaging the two componentwise maximized likelihoods (Section~\ref{sec:ec_prior_art}).`

**Revision**  `If $\hat\lambda_+\ne\hat\lambda_-$, the two signs require different maximizing scales. Profiling the mixture then gives a strictly smaller value than averaging the two maxima under the same normalization (Section~\ref{sec:ec_prior_art}).`

*Explain the inequality as a consequence of incompatible maximizers.*

#### §4.2 · Weak signals and Theorems 3–4

**E127 · L282**  
**Source**  `Weak-Signal-First Allocation and the Balanced-Column Aliasing Reversal`

**Revision**  `Weak Signals in Random and Balanced Designs`

*Reserve aliasing for agreement up to sign.*

**E128 · L284**  
**Source**  `Let $\cA(f, g) = \int \sqrt{fg}$ denote the Hellinger affinity between two distinct support hypotheses $v, w$ averaged over iid uniform Walsh designs, fair polarities, and Gaussian sample variances.`

**Revision**  `For two candidate supports, let $f$ and $g$ be the joint densities of the observed rows and variance data after averaging over the task sign. Their Hellinger affinity is $\cA(f,g)=\int\sqrt{fg}$. Smaller affinity means greater separation. The fair sign removes the linear likelihood term, so the deficit starts at order $b^4$.`

*Mix before taking the square root. This explains the order of the expansion.*

**E129 · L284**  
**Source**  `Define dimensionless allocation coordinates`

**Revision**  `For compactness write`

*The symbols are reciprocal depth, row count, and total shape.*

**E130 · L286**  
**Source**  `Weak-Signal Known-Scale Allocation`

**Revision**  `Weak Signals with Known Scales`

*Use parallel shorter titles.*

**E131 · L291**  
**Source**  `every maximizer of $F_{\mathrm{known}}$ on the real relaxation $2 \le r \le B/2$ equals`

**Revision**  `the maximizer of $F_{\mathrm{known}}$ over real $r\in[2,B/2]$ is`

*This maximizer is unique.*

**E132 · L294**  
**Source**  `Weak-Signal Scale-Invariant Allocation`

**Revision**  `Weak Signals with Variance Proportions`

*State what the second decoder observes.*

**E133 · L295**  
**Source**  `preserves the $b^4/8$ expansion~\eqref{eq:affinity_expand} with exact leading coefficient`

**Revision**  `gives the same expansion~\eqref{eq:affinity_expand} with coefficient`

*Lead into the display. Keep the grid condition.*

**E134 · L302**  
**Source**  `The $\sqrt{3}$ compression from $\sqrt{2B}$ to $\sqrt{2B/3}$ has a direct statistical interpretation (Figure~\ref{fig:regimes}(a); full Dirichlet-moment proof in Section~EC.1).`

**Revision**  `Why does using proportions reduce the optimal depth by a factor of $\sqrt3$ asymptotically? Figure~\ref{fig:regimes}(a) illustrates the tradeoff. Section~EC.1 gives the derivation.`

*State the interpretation before the formula.*

**E135 · L306**  
**Source**  `The first term $2/c$ prices within-site sample-variance noise ($h = 1/r$), which is identical in both experiments. The second term $j c$ prices loss of design breadth ($q = 1/n$): eliminating the unknown task scale via $S_{\mathrm{tot}}$ triples the breadth penalty from $q$ to $3q$, forcing the buyer to allocate $\sqrt{3}$ times as many distinct sites and $\sqrt{3}$ times shallower depth per site.`

**Revision**  `The term $2/c$ reflects noise in each sample variance. The term $jc$ reflects the loss from sampling fewer rows. Using proportions triples the coefficient of the latter term. The leading-order optimum therefore uses $\sqrt3$ times as many rows and $1/\sqrt3$ as many replications per row.`

*Avoid price language for an information criterion and distinguish rows from distinct policies.*

**E136 · L306**  
**Source**  `Note that for $M$ fixed tasks, independent affinities multiply the leading deficit by $M$; conversely, biased polarities ($\tau \neq 0$) introduce a dominant $O(b^2\tau^2)$ quadratic term to which this fair-sign quartic scaling does not apply.`

**Revision**  `For fixed $M$, conditional independence across tasks multiplies the leading deficit by $M$. With fixed $\tau\ne0$, the deficit instead starts at order $b^2$ (Section~EC.1).`

*These are two separate facts.*

**E137 · L306**  
**Source**  `Furthermore, arbitrary unknown scales alone do not establish minimax optimality of discarding $S_{\mathrm{tot}}$, and without the integer-grid competitor condition (e.g., $B = 2p$ for odd prime $p$) exact grid maximization of~\eqref{eq:F_inv} is required.`

**Revision**  `The result applies to the experiment based on proportions. Minimax optimality over all uses of the variance totals remains open. For $B=2p$ with $p$ an odd prime, compare the only feasible depths, $2$ and $p$, directly.`

*A concrete sparse-grid example is more useful than a disclaimer.*

#### §4.2 · Remark 1

**E138 · L308**  
**Source**  `Design-Aliasing Reversal on Fixed Balanced Orthogonal Columns`

**Revision**  `Two Fixed Balanced Columns`

*The formula also treats nonorthogonal columns.*

**E139 · L309**  
**Source**  `Exact fourth-moment algebra for the scale-invariant experiment~\eqref{eq:lr_inv} yields (Section~EC.1)`

**Revision**  `For variance proportions, the fourth moments computed in Section~EC.1 give`

*Remove promotional language.*

**E140 · L313**  
**Source**  `Deliberate orthogonal design control therefore reverses the depth preference toward the deepest admissible replication depth preserving balance and orthogonality.`

**Revision**  `For this pair, use the greatest depth that preserves balance and orthogonality. Joint balance and orthogonality of all $D$ columns would require $D\le n-1$.`

*For a balanced orthogonal pair, $4$ divides $n$. The 128-column application has only 32 rows per task.*

#### Figure 2 · Caption

**E141 · L319**  
**Source**  `Two-regime replication design.`

**Revision**  `Which replication depth best separates two supports?`

*Use a question as caption only if the two panels answer it.*

**E142 · L319**  
**Source**  `Weak-signal-first normalized affinity deficit $4F/B^2$`

**Revision**  `Normalized weak-signal coefficient $4F/B^2$`

*This is not the deficit itself.*

**E143 · L319**  
**Source**  `$r^\star \approx 22.1 \sim \sqrt{2B}$`

**Revision**  `continuous optimum $r^\star\approx22.1$`

*A finite optimum and a limit are different statements.*

**E144 · L319**  
**Source**  `$r^\star \approx 13.7 \sim \sqrt{2B/3}$`

**Revision**  `continuous optimum $r^\star\approx13.7$`

*Use the same convention for the invariant curve.*

**E145 · L319**  
**Source**  `Fixed-signal-first design-averaged error exponent`

**Revision**  `Exponent of the error probability averaged over designs at fixed signal`

*The expectation precedes the logarithm.*

**E146 · L319**  
**Source**  `bounded interior peaks at $r^\star = 16.17$ for $b = 0.25$ and $r^\star = 10.26$ for $b = 0.40$`

**Revision**  `continuous maxima near 16.17 for $b=0.25$ and 10.26 for $b=0.40$`

*Use approximate values. Keep the legend for the conditional rate.*

#### §4.3 · Theorem 5 and interpretation

**E147 · L323**  
**Source**  `Fixed-Signal-First Allocation, Noncommuting Limits, and Design Conditioning`

**Revision**  `Fixed Signals and the Role of Random Designs`

*The theorem title retains the limit comparison.*

**E148 · L325**  
**Source**  `When signal amplitude $b > 0$ is fixed and the per-task budget $B = n r$ grows large, the square-root scaling breaks down completely.`

**Revision**  `At fixed $b>0$, more replications cannot distinguish two pairs that agree on every sampled row. Such designs help determine the average probability of error.`

*Use a separate sentence for the scale-elimination prefactor. A single observed row with an unobserved fair sign has mixture affinity one.*

**E149 · L325**  
**Source**  `Define the single-row affinity`

**Revision**  `For fixed signs, the row affinity averaged over the design is`

*Use a separate sentence for the scale-elimination prefactor. A single observed row with an unobserved fair sign has mixture affinity one.*

**E150 · L334**  
**Source**  `The averaging multiplier $(D-1)/D$ is sharp given only a common pairwise overlap lower bound.`

**Revision**  `The factor $(D-1)/D$ cannot be increased using only a common lower bound on pairwise overlap.`

*This is a generic inequality rather than an attainment claim for Walsh designs.*

**E151 · L339**  
**Source**  `with uniform $O(\log B / B)$ lower and $O(B^{-1/2})$ upper error terms over all admissible depths.`

**Revision**  `For every admissible depth, the normalized negative log error lies between $g_b(r)-O(\log B/B)$ and $g_b(r)+O(B^{-1/2})$, with uniform constants.`

*End the preceding display with a period. The directions concern the exponent.*

**E152 · L339**  
**Source**  `strictly unimodal on $r \ge 2$ (including boundary peak $r = 2$) and achieves a bounded global maximum`

**Revision**  `strictly unimodal for real $r\ge2$ and has a finite maximizer, possibly at $r=2$`

*Bounded depth is what matters. Use approximate signs for the numerical optima and peak values.*

**E153 · L340**  
**Source**  `Noncommuting limits on a common objective.`

**Revision**  `Order of limits for pairwise affinity.`

*The formal noncommutation is for the scaled optimizer along specified budgets.*

**E154 · L348**  
**Source**  `Theorem~\ref{thm:fixed_signal} resolves an apparent tension in heteroscedastic replication design`

**Revision**  `The two limits differ because a poorly chosen set of rows can dominate average error`

*Connect the limits to the design mechanism.*

**E155 · L348**  
**Source**  `Spending excessive replications on too few random sites therefore leaves an exponentially costly probability $(1/2)^n$ of drawing a poorly separating random design.`

**Revision**  `In one task two columns agree on every row with probability $2^{-n}$. Since a fair sign also makes opposite columns indistinguishable, exact aliasing up to sign has probability $2^{1-n}$.`

*Near-agreement also affects the exponent. Do not equate every poor design with exact agreement.*

**E156 · L348**  
**Source**  `Indeed, conditioning on a realized design exposes this mechanism sharply:`

**Revision**  `We can separate this effect by conditioning on the observed rows.`

*Avoid a second emphatic transition.*

#### §4.3 · Corollary 1 and implications

**E157 · L350**  
**Source**  `Conditional-Design Fixed-Signal Rate`

**Revision**  `Error Exponent Conditional on the Design`

*Keep fixed $r$ explicit in the statement.*

**E158 · L357**  
**Source**  `Rare poor designs dominate the design-averaged expectation $E_X P_e(X)$ even though they occur with vanishing probability.`

**Revision**  `A set of designs whose probability tends to zero accounts for an asymptotically unit share of $\E_X P_e(X)$.`

*EC.1 can show this with one inequality. Use the expectation macro consistently.*

**E159 · L357**  
**Source**  `Practically, a buyer designing an archive must distinguish whether design rows are drawn randomly and priced ex ante (Theorem~\ref{thm:fixed_signal}), already realized and fixed (Corollary~\ref{cor:cond_design}), or deliberately balanced and orthogonalized (Remark~\ref{rem:aliasing}).`

**Revision**  `Theorem~\ref{thm:fixed_signal} averages over random designs. Corollary~\ref{cor:cond_design} compares fixed depths along typical sequences of rows. Remark~\ref{rem:aliasing} treats one deliberately balanced pair.`

*The corollary supplies no rule for choosing a growing depth after inspecting a finite design.*

**E160 · L357**  
**Source**  `Neither the weak-signal affinity expansion nor the fixed-signal exponent alone implies finite-budget MAP optimality or CVaR optimality; those decision conclusions require the explicit economic analysis of Section~\ref{sec:acquisition} and Study~3.`

**Revision**  `The pricing comparison in Section~\ref{sec:acquisition} evaluates a fixed archive design. Optimizing finite-budget CVaR over depths remains open.`

*Section 3 and Study 3 do not establish an optimizer.*

### Statistical limits

#### §5 · Opening

**E161 · L363**  
**Source**  `Supporting Statistical Boundaries: Non-Gaussian Replicates, Joint-Mode Bias, and Tail Ambiguity`

**Revision**  `What Variance Estimates Can Tell Us About Tail Risk`

*A compact heading for the three changes of model.*

**E162 · L365**  
**Source**  `While Proposition~\ref{prop:breakeven}'s acquisition frontier applies to arbitrary integrable deployment regrets, Section~\ref{sec:replication}'s replication-design theorems rely on Gaussian sample-variance experiments (evaluated via Hellinger affinity and MAP support error) and Theorem~\ref{thm:crossover}'s constructive crossover additionally specifies a binary-variance CVaR loss.`

**Revision**  `Proposition~\ref{prop:breakeven} needs only finite expected regret and the stated restrictions on information and budgets. The preceding design results use Gaussian observations, and the crossover example has just two possible loss levels.`

*Separate pricing from the specific experiment.*

**E163 · L365**  
**Source**  `Operational simulators routinely exhibit heavy-tailed or skewed outputs, correlated surrogate fitting, and action-dependent tail shapes. Before turning to our three empirical studies, we summarize three exact statistical boundaries that quantify how departures from Gaussianity affect replication depth, log-variance estimation bias, and moment-based CVaR ranking.`

**Revision**  `For the scheduling study we need to distinguish three questions. How does kurtosis affect a variance score? Can fitting distort the level of log variance? Which errors change a tail-risk ranking?`

*The independent-site calculation does not model a correlated scheduling surrogate.*

#### §5.1 · Moment criterion and Lemma 1

**E164 · L367**  
**Source**  `Non-Gaussian Centered Moment-Score Allocation`

**Revision**  `Replication for a Centered Variance Statistic`

*Name the criterion directly.*

**E165 · L369**  
**Source**  `Relax Gaussianity so that within each site, $r \ge 2$ iid standardized replicates $W_1,\dots,W_r$`

**Revision**  `At each site let $r\ge2$ independent standardized innovations $\varepsilon_1,\ldots,\varepsilon_r$`

*Avoid reusing the action-loss symbol $W$. If adopted, update this subsection and EC.3 consistently.*

**E166 · L369**  
**Source**  `and excess kurtosis $\gamma_R$`

**Revision**  `and excess kurtosis $\gamma_R(r)$`

*The ratio's kurtosis changes with depth even for fixed replicate kurtosis.*

**E167 · L369**  
**Source**  `consider the centered U-statistic`

**Revision**  `consider the centered quadratic statistic`

*Its empirical centering uses every row. The displayed pair summands are not functions of two sites alone.*

**E168 · L372**  
**Source**  `Summing across $M$ independent tasks with effective scale count`

**Revision**  `For the sum across tasks, define the effective number of tasks as`

*Keep the formula for $M_{\mathrm{eff}}$ and start a new sentence after it.*

**E169 · L372**  
**Source**  `the normalized squared signal-to-noise ratio for $b > 0$ equals`

**Revision**  `For $b>0$, divide the squared alternative mean of $\sum_s U_s$ by its null variance and by $M_{\mathrm{eff}}B^2\sinh^4(b)/[2(\kappa-1)^2]$. This gives`

*Bring the normalization up from EC.3.*

**E170 · L376**  
**Source**  `On admissible grids admitting a competitor`

**Revision**  `On feasible grids containing a sequence`

*Avoid repeated stems.*

**E171 · L382**  
**Source**  `At Gaussian kurtosis ($\kappa = 3$), Equation~\eqref{eq:lemma4_opt} recovers the scale-invariant square-root law $\sqrt{2B/3}$ of Theorem~\ref{thm:weak_inv}.`

**Revision**  `For $\kappa=3$, this statistic gives the same leading depth as Theorem~\ref{thm:weak_inv}, although it uses unnormalized variances.`

*Coincidence of constants does not equate criteria.*

**E172 · L382**  
**Source**  `Heavier tails ($\kappa > 3$) inflate within-site sample-variance noise linearly in $(\kappa - 1)/r$, making shallower depths and broader site coverage comparatively more attractive.`

**Revision**  `As $\kappa$ increases, $2/(r-1)$ contributes less to $rV=\kappa-1+2/(r-1)$. The relative gain from further replication therefore falls for this criterion.`

*Greater absolute noise alone would not explain the direction.*

**E173 · L382**  
**Source**  `verifies this shift deterministically`

**Revision**  `illustrates the finite-budget comparison`

*A finite grid illustrates an asymptotic result.*

**E174 · L382**  
**Source**  `achieve exact winning depths`

**Revision**  `maximize the score at depths`

*The table is numerical, with exact calculations underneath.*

**E175 · L382**  
**Source**  `shift to shallower winning depths $(4, 8, 8)$`

**Revision**  `give maximizing depths $(4,8,8)$, with no change at $B=128$`

*The finite-budget shift occurs at two of three budgets.*

**E176 · L382**  
**Source**  `serves as an analytical non-Gaussian bridge rather than a direct MAP or CVaR optimizer.`

**Revision**  `describes the signal in the true column. It gives no guarantee for selection among competing columns or for CVaR regret.`

*Avoid the metaphor. Omit the preceding duplicate clause if using this wording.*

#### Table 1 · Caption, heading and note

**E177 · L388**  
**Source**  `Exact Rational Finite-Depth Moment Scores $\mathcal{S}$ in Lemma~\ref{lem:nongaussian} over $r \in \{2,4,8,16,32\}$`

**Revision**  `Normalized Moment Scores by Replication Depth and Replicate Distribution`

*The heading need not enumerate the columns.*

**E178 · L394**  
**Source**  `Exact Winner`

**Revision**  `Maximizing depth`

*Label the value in the column.*

**E179 · L406**  
**Source**  `Scores evaluate Equation~\eqref{eq:lemma4_score} deterministically via exact rational degree-8 bivariate moment convolution for the true column.`

**Revision**  `We calculated the true-column scores in~\eqref{eq:lemma4_score} using exact moments through order eight (Section~EC.3) and display six decimal places. Bold entries maximize the score in each row.`

*Retain the two rational fractions for the close Laplace case.*

#### §5.2 · Proposition 2

**E180 · L412**  
**Source**  `Persistent Joint-Mode Bias and Non-Gaussian Kurtosis Restoration`

**Revision**  `Bias in the Fitted Log-Variance Intercept`

*The kurtosis is not being restored.*

**E181 · L414**  
**Source**  `Downstream variance-surface transfer commonly fits latent log-variances`

**Revision**  `To isolate bias from fitting, consider independent sites with latent log variances`

*Identify a separate model. Start a new sentence for the working objective.*

**E182 · L414**  
**Source**  `Because the log link is noncanonical for the fixed-shape Gamma likelihood, the joint mode suffers persistent intercept bias even as $m \to \infty$.`

**Revision**  `With one variance estimate per site, the fitted site effects remain noisy as the number of sites grows. Under the Gamma law the joint-mode intercept converges to a value below the true intercept.`

*The noncanonical link alone does not prove the sign or existence of this bias.*

**E183 · L416**  
**Source**  `Joint-Mode Bias, Double-Order Skew Cancellation, and Kurtosis Restoration`

**Revision**  `Intercept Bias Before and After Skew Correction`

*Avoid implying that a correction restores kurtosis.*

**E184 · L417**  
**Source**  `the one-step cubic Gaussian-tilt skew update evaluated at the joint mode Hessian $H_m$`

**Revision**  `the intercept component of the cubic correction to the Gaussian approximation at the joint mode, defined in Step 4 of Section~EC.4`

*Identify the scalar component. Include the Hessian formula in EC.4.*

**E185 · L417**  
**Source**  `Taking the site limit $m \to \infty$ at fixed $t > 0$ first:`

**Revision**  `First let $m\to\infty$ at fixed $t>0$. We then expand the limits as $t\downarrow0$.`

*Preserve the order of limits.*

**E186 · L419**  
**Source**  `Persistent negative bias and expected convergence (Gaussian Gamma model).`

**Revision**  `Gamma sample-variance ratios from Gaussian replicates.`

*The distribution describes the ratio, not a compound Gaussian Gamma model.*

**E187 · L419**  
**Source**  `almost surely and in mean ($\E c_m \to c_t$, $\E \Delta_m \to \Delta_t$, proved via finite-sample uniform integrability)`

**Revision**  `almost surely and in $L^1$, and $\Delta_m\to\Delta_t$ almost surely and in $L^1$`

*Eventual domination suffices. State the limits and leave the uniform integrability argument in EC.4.*

**E188 · L423**  
**Source**  `Thus the one-step skew update cancels \emph{two} asymptotic orders locally.`

**Revision**  `The correction removes the terms in $t$ and $t^2$.`

*Identify the orders.*

**E189 · L424**  
**Source**  `Non-Gaussian kurtosis restoration.`

**Revision**  `When replicate kurtosis differs from three.`

*The opening expansion holds more generally. Keep the moment assumptions.*

**E190 · L424**  
**Source**  `the same working Gamma fit and skew update satisfy`

**Revision**  `write $c_{\mathrm{raw}}=c_t$ and $c_{\mathrm{corr}}=c_t+\Delta_t$ for the two limiting intercept errors. The working Gamma model gives`

*Define the symbols before the approximation.*

**E191 · L428**  
**Source**  `so any departure $\kappa \neq 3$ restores a first-order linear bias after skew correction (and even a non-Gaussian law with $\kappa = 3$ can differ at order $t^2$ through $\E R^3$; Section~EC.4).`

**Revision**  `The corrected bias has a nonzero linear term when $\kappa\ne3$. With $\kappa=3$, the quadratic coefficient can still depend on $\E R^3$ (Section~EC.4).`

*Replace the parenthetical detour with a separate sentence.*

**E192 · L428**  
**Source**  `Moreover, skewed raw outputs couple sample means and sample variances via`

**Revision**  `For raw outputs with third central moment $\mu_3$, the covariance is`

*The covariance formula depends on the third moment. Move this observation to EC.4 if space is tight.*

#### §5.3 · Proposition 3

**E193 · L432**  
**Source**  `Location-Shift Cancellation and Moment-Only CVaR Ambiguity`

**Revision**  `Which Log-Variance Errors Affect CVaR Rankings?`

*“Location” may be mistaken for the raw mean.*

**E194 · L434**  
**Source**  `Finally, Proposition~\ref{prop:joint_mode}'s intercept bias must be linked to actual tail-risk decisions under upper-tail`

**Revision**  `Does a common intercept error change the chosen action? We measure upper-tail risk by`

*Remove the compulsory transition.*

**E195 · L434**  
**Source**  `constant log-variance shifts cancel identically—yet moment-only ranking hits an irreducible tail-shape floor.`

**Revision**  `a common shift cancels from every score. More generally, the first two moments need not determine a CVaR ranking.`

*Separate the algebraic identity from the decision counterexample.*

**E196 · L436**  
**Source**  `Location Cancellation and Two-World Moment-Only Minimax Regret`

**Revision**  `Common Log-Variance Shifts and the Limits of Moment-Based Ranking`

*Make the scope of cancellation explicit.*

**E197 · L438**  
**Source**  `Pathwise location cancellation.`

**Revision**  `Cancellation of a common log-variance shift.`

*Use consistently in the heading, discussion and EC.6.*

**E198 · L438**  
**Source**  `leaves every action score $\hat{q}' e^{(\hat{g}(x)+c)/2} = \hat{q} e^{\hat{g}(x)/2}$ pathwise identical.`

**Revision**  `leaves each action score unchanged, since $\hat{\mu}(x)+\hat q'e^{(\hat g(x)+c)/2}=\hat{\mu}(x)+\hat q e^{\hat g(x)/2}$.`

*The original equality displays only the scale term.*

**E199 · L439**  
**Source**  `Two-world oracle-moment minimax regret.`

**Revision**  `Minimax regret when only means and variances are known.`

*Use “exact moments” in place of “oracle” where possible.*

**E200 · L439**  
**Source**  `There exist two target worlds with two actions $A, B$ having identical oracle means $(\mu_A, \mu_B) = (100, 99.9)$ and identical oracle variances $(\sigma_A^2, \sigma_B^2) = (1, 1)$ in both worlds, yet opposite $95\%$-CVaR optima ($101 < 99.9 + \sqrt{19} \approx 104.2589$ in World~1 vs.\ $101 > 100.9$ in World~2).`

**Revision**  `In both worlds, actions $A$ and $B$ have means $(100,99.9)$ and variances $(1,1)$. In World~1, the respective 95\% CVaRs are $101$ and $99.9+\sqrt{19}\approx104.2589$. In World~2 they are $101$ and $100.9$. Thus the preferred action changes from $A$ to $B$.`

*The moments agree across worlds for each action. The means differ across actions.*

**E201 · L446**  
**Source**  `Proposition~\ref{prop:decision_boundary} directly illuminates Study~2's scheduling findings (Section~\ref{sec:studies12}): constant intercept skew corrections cancel when a residual CVaR multiplier is recalibrated, whereas improving variance predictions alone cannot distinguish competing actions whose tail shapes diverge at identical means and variances.`

**Revision**  `In Study~2 we recalibrate a common residual multiplier. A shift shared by all folds and the final fit would therefore cancel if the means and weights stayed fixed. Different tail shapes can still change the ranking even when each action's mean and variance are known.`

*Neither claim identifies the empirical cause of a scheduling loss.*

### Study 3

#### §6 · Opening

**E202 · L452**  
**Source**  `Study 3: Controlled Acquisition Interior and Direct-Control-Class Reversal`

**Revision**  `Study 3. How the Choice of Direct Policy Affects Archive Value`

*Replace a stack of abstract labels with the comparison being made.*

**E203 · L454**  
**Source**  `Theorem~\ref{thm:crossover} certifies strict one-use direct dominance at $H = 1$ and strict multi-use archive dominance at $H = 256$ under full inheritance ($\rho = 1$), leaving wide interior parameter regions---especially partial inheritance ($\rho < 1$), intermediate reuse horizons ($H \in \{4, 16, 64\}$), and smaller group counts ($L \in \{8, 32\}$)---unresolved by worst-case analytical bounds alone. Study~3 maps this interior empirically in a single pre-registered simulation experiment whose central finding is a sharp reversal between named menu-confined and unrestricted hypercube direct control classes.`

**Revision**  `At full inheritance, Theorem~\ref{thm:crossover} favors direct simulation for one deployment and the archive for 256. Study~3 examines intermediate horizons of 4, 16, and 64 deployments, partial inheritance, and menus with 8 or 32 variance groups. The primary comparison holds the final menu fixed and changes the available direct policies.`

*The theorem gives bounds rather than a worst-case formulation. Reserve the result for the comparison.*

#### §6.1 · Study 3 design

**E204 · L456**  
**Source**  `Pre-Registered Experimental Design and Simultaneous Uncertainty Control`

**Revision**  `Experimental Design and Simultaneous Confidence Intervals`

*Use the statistical procedure in the heading. Retain preregistration in the text.*

**E205 · L458**  
**Source**  `We adopt the exact heteroscedastic CVaR environment of Section~\ref{sec:theorem3} ($K = D = 128$ disjoint Walsh pairs in $d = 256$, $b = 0.4$, $B_s = 256$, $r_s = 8$, $B_t = 32$, $\Delta = 0.830597$) across two archive sizes ($M \in \{48, 12\}$, costing $A_{\mathrm{off}} = 12{,}288$ and $3{,}072$ calls), four variance-group granularities ($L \in \{2, 8, 32, 128\}$), five inheritance probabilities ($\rho \in \{0.0, 0.5, 0.75, 0.9, 1.0\}$), and six deployment horizons ($H \in \{1, 4, 16, 64, 256, \infty\}$).`

**Revision**  `We use the Gaussian model of Section~\ref{sec:theorem3} with 128 disjoint Walsh pairs in 256 dimensions, $b=0.4$, $B_s=256$, $r_s=8$, $B_t=32$, and $\Delta\approx0.830597$. The two archives contain 48 and 12 tasks and cost 12,288 and 3,072 calls, respectively. We cross $L\in\{2,8,32,128\}$ groups with inheritance probabilities $\rho\in\{0,0.5,0.75,0.9,1\}$ and horizons $H\in\{1,4,16,64,256,\infty\}$.`

*Group parameters by what varies and indicate rounding.*

**E206 · L460**  
**Source**  `Because the target law is invariant to $\rho$ marginally for target-only direct policies, all stochastic direct comparisons across the grid reduce to exactly $29$ stochastic direct risks:`

**Revision**  `A direct policy observes the same marginal target law at every $\rho$. We therefore estimate 29 risks and reuse them across inheritance probabilities.`

*Explain why the same estimates recur.*

**E207 · L460**  
**Source**  `three menu-confined direct rules---the \emph{Balanced-Likelihood Menu Rule} (round-robin cyclic allocation across groups, with per-group call counts differing by at most one when $C$ is indivisible by $L$, paired with exact variance-likelihood selection), the \emph{Adaptive-Likelihood Menu Rule} (sequential likelihood-guided allocation), and the \emph{Two-Stage Menu Race} (screening followed by finalist concentration)---evaluated across $(L, C) \in \{8, 32, 128\} \times \{32, 224, 800\}$ ($27$ risks), plus two unrestricted hypercube probing controls---the \emph{IID Hypercube MAP Probe} and the \emph{Sign-Balanced Hypercube Probe}---evaluated at the pre-registered interior capacity $(L, C) = (128, 224)$ ($2$ risks).`

**Revision**  `For each of the nine combinations of $L\in\{8,32,128\}$ and $C\in\{32,224,800\}$, we compare cyclic sampling, adaptive sampling of the group whose posterior probability of low variance is closest to one half, and a two-stage race. The race allocates half the calls cyclically, then samples the best eight groups. At $L=128,C=224$ we also test uniform and greedy sign-balanced hypercube probes. Every rule chooses the menu group most likely to have low variance, including groups it has yet to sample.`

*Full policy definitions are in Part I. At $L=8$ every group advances.*

**E208 · L460**  
**Source**  `In addition, the analytical \emph{Matched Two-Group Direct Test} (which draws two distinct groups uniformly at random without archive data, spends $16$ calls on one representative of each, and selects the smaller sample variance) enters every menu cell with exact gap-normalized risk $a_0(L) = e + (\frac{1}{2} - e)\frac{L - 2}{L}$ and zero Monte Carlo error.`

**Revision**  `In every menu comparison, the Matched Two-Group Direct Test samples two distinct groups uniformly, simulates one representative of each 16 times, and picks the smaller sample variance. Its exact normalized risk is $a_0(L)=e+(\frac12-e)(L-2)/L$.`

*Separate the analytical benchmark from simulated estimates.*

**E209 · L462**  
**Source**  `All $29$ stochastic risks are evaluated in a single execution over $N = 16{,}384$ paired outer draws (32 shards of 512 draws, zero failed draws, $163{,}053{,}568$ total charged calls), using mode-separated five-field Philox counter streams that are cryptographically disjoint from preliminary wiring checks.`

**Revision**  `We used $16{,}384$ independent draws per setting in 32 batches of 512, pairing policies within each setting. All draws completed, using $163{,}053{,}568$ calls.`

*Pairing is within a cell. The random streams depend on the cell.*

**E210 · L462**  
**Source**  `During an early four-field draft check, stream overlap exposed the first $32$ outer outcomes for each of the $29$ stochastic risks and all $256$ auxiliary decoder outcomes per archive size; the mode-separated five-field stream was frozen before any official execution, so zero official-namespace draws were evaluated prior to the single production run.`

**Revision**  `A preliminary four-field random-number scheme reused streams, revealing 32 outcomes for each of the 29 risks and all 256 decoder outcomes at each archive size. Before the study run, we specified a fifth Philox field to separate simulation modes. We evaluated no draws from the new streams before that run.`

*Retain the exposure and timing in EC.5. In the main text identify the change and refer there. State separately which design decisions preceded exposure.*

**E211 · L462**  
**Source**  `To control familywise uncertainty across all $29$ stochastic risks simultaneously at $\alpha = 0.05$, we apply the exact two-sided Hoeffding half-width`

**Revision**  `For a familywise error rate of $0.05$ across 29 risks, the two-sided Hoeffding bound with a union bound gives the common half-width`

*This construction is conservative and does not imply exact coverage.*

**E212 · L466**  
**Source**  `clipping intervals to $[0, 1]$.`

**Revision**  `where we truncate each confidence interval to $[0,1]$.`

*Truncate the interval, not the half-width.*

**E213 · L466**  
**Source**  `All materiality decisions and payback brackets are computed in 80-digit decimal arithmetic with outward rounding (lower interval endpoints and material-loss cutoffs rounded downward; upper interval endpoints, material-gain cutoffs, and point crossing cutoffs rounded upward):`

**Revision**  `We computed decisions and payback bounds to 80 decimal digits. We rounded lower endpoints and loss thresholds down, and upper endpoints, gain thresholds, and estimated crossings up.`

*Keep numerical rules once in EC.5.*

**E214 · L466**  
**Source**  `a \emph{material gain} requires the direct lower bound to exceed the fixed archive transfer upper bound by strictly more than $0.02$ gap units; a \emph{material loss} requires the transfer lower bound to exceed the direct upper bound by strictly more than $0.02$ gap units; all other cells are coded \emph{unresolved}.`

**Revision**  `A gain is material if the lower bound for direct risk exceeds the upper bound for archive risk by more than $0.02$ gap units. Reversing the roles defines a material loss. We leave all other comparisons unresolved.`

*State the directional rule once and preserve the strict inequality.*

**E215 · L466**  
**Source**  `Transfer intervals combine exact~\eqref{eq:transfer_exact} with Theorem~\ref{thm:fixed_signal}'s upper bound on $P_g$ ($P_g < 1.60 \times 10^{-19}$ at $M = 48$; $P_g < 7.56 \times 10^{-4}$ at $M = 12$).`

**Revision**  `We bound archive risk by substituting $0\le P_g<1.60\times10^{-19}$ for $M=48$ or $0\le P_g<7.56\times10^{-4}$ for $M=12$ into~\eqref{eq:transfer_exact} (Theorem~\ref{thm:fixed_signal}).`

*Separate deterministic bounds on risk from confidence intervals.*

#### §6.2 · Primary comparison

**E216 · L468**  
**Source**  `Primary Interior Discovery: Sharp Reversal Between Direct Control Classes`

**Revision**  `Menu Comparison and Prespecified Sensitivity to Off-Menu Probing`

*The protocol designates the menu test as primary.*

**E217 · L470**  
**Source**  `The pre-registered primary interior comparison fixes $(M, L, H, C, \rho) = (48, 128, 64, 224, 0.9)$---an intermediate horizon where advance direct policies receive $C_{64} = 224$ calls per deployment while archive transfer receives $B_t = 32$ calls and inherits the true support with probability $0.9$.`

**Revision**  `The primary comparison covers the menu policies. The prespecified sensitivity analysis adds unrestricted probes at the same setting. We use 48 source tasks, 128 groups, and 64 deployments. Each direct policy receives 224 calls and the archive policy receives 32. With probability $0.9$ the target copies the source support. Otherwise it draws a support uniformly.`

*The mixture weight differs from the probability of a match.*

**E218 · L470**  
**Source**  `report the exact simultaneous comparison across both probing classes.`

**Revision**  `report simultaneous intervals for the simulated risks alongside bounds for the archive rule.`

*Avoid labeling a Monte Carlo result exact.*

#### Table 2 · Caption, rows and note

**E219 · L476**  
**Source**  `Study 3 Pre-Registered Primary Interior Comparison at $(M, L, H, C, \rho) = (48, 128, 64, 224, 0.9)$`

**Revision**  `Study 3. Primary Menu Comparison and Unrestricted Sensitivity at 64 Uses and $\rho=0.9$`

*Retain the 48 tasks, 128 groups and 224 direct calls in the text or note.*

**E220 · L482**  
**Source**  `Direct Control Policy & Point Estimate & Simultaneous 95\% CI & Min.\ Gap vs.\ Archive`

**Revision**  `Direct policy & Estimated risk & Simultaneous 95\% interval & Supported gap`

*The analytical row uses a rounding bracket. Say so in the note.*

**E221 · L484**  
**Source**  `+0.282385 (Gain)`

**Revision**  `$+0.282385$`

*Use a signed bound for direct risk minus archive risk. State the direction once in the note.*

**E222 · L489**  
**Source**  `Sign-Balanced Hypercube Probe`

**Revision**  `Greedy sign-balanced probes`

*Use the same short name in Table EC.1. The two rows are the additional unrestricted policies.*

**E223 · L489**  
**Source**  `$-$0.055697 (Loss)`

**Revision**  `$-0.055697$`

*A negative value is an upper bound for the signed difference, not a minimum gap.*

**E224 · L490**  
**Source**  `IID Hypercube MAP Probe`

**Revision**  `Uniform hypercube probes with Bayes action selection`

*The terminal rule maximizes posterior probability of low variance. It differs from joint MAP decoding in EC.2.*

**E225 · L492**  
**Source**  `\emph{Fixed archive transfer benchmark:} $r_A(0.9) = 0.108946$ (exact analytical width $6.17 \times 10^{-20}$).`

**Revision**  `The archive risk rounds to $0.108946$. Its analytical bounds differ by approximately $6.17\times10^{-20}$.`

*Distinguish rounding, analytical uncertainty, and the unknown error probability.*

**E226 · L492**  
**Source**  `Best named cutoffs (upward-rounded): $\rho^\star_{\mathrm{menu}} = 0.2043$ [0.1698, 0.2387]; $\rho^\star_{\mathrm{cube}} = 1.0649$ [1.0304, 1.0992].`

**Revision**  `For the best policies evaluated, the estimated break-even values of $\rho$ are $0.2043$ for menu probes $[0.1698,0.2387]$ and $1.0649$ for cube probes $[1.0304,1.0992]$. The second value extrapolates beyond the feasible range.`

*An extrapolated intersection is not an attainable probability. Identify point rounding in EC.5.*

**E227 · L496**  
**Source**  `All risks are normalized by $\Delta = 0.830597$. Stochastic controls use $16{,}384$ paired outer draws with simultaneous two-sided Hoeffding half-width $0.014674$ across all $29$ stochastic risks ($\alpha=0.05$) and strict materiality threshold $0.02$ evaluated in 80-digit decimal arithmetic; all displayed interval bounds are outward-rounded (lower down, upper up) and minimum supported gaps are rounded down.`

**Revision**  `We divide risks by $\Delta\approx0.830597$. The 29 simulated risks use $16{,}384$ paired draws and simultaneous 95\% Hoeffding intervals with half-width about $0.014674$. The last column bounds the advantage of the archive ($+$) or direct policy ($-$) against the best policy evaluated in each class. Dashes mark other policies. We round intervals outward and supported magnitudes down. Section~\ref{sec:study3_design} defines the strict $0.02$ margin and EC.5 describes the 80-digit calculations.`

*Define the blank cells and opposing one-sided bounds. Avoid repeating the calculation.*

**E228 · L496**  
**Source**  `The Matched Two-Group Direct Test is exact analytically ($a_0(128) \approx 0.49322263$, outward-bracketed as $[0.493222, 0.493223]$). The unrestricted sensitivity also includes all menu-confined rules.`

**Revision**  `The interval for the Matched Two-Group Direct Test brackets the analytical value $a_0(128)\approx0.49322263$ to six decimals. All menu rules also qualify for the unrestricted comparison.`

*Explain the analytic interval and the nested sets.*

#### Figure 3 · Caption

**E229 · L505**  
**Source**  `Study~3 pre-registered acquisition interior. (a)~Gap-normalized CVaR regret vs.\ support inheritance $\rho$ at $(M, L, H, C) = (48, 128, 64, 224)$: fixed archive transfer $r_A(\rho)$ achieves certified material gain against named menu-confined controls (min.\ gap $\ge 0.282385$) yet flips to certified material loss against named unrestricted hypercube controls (min.\ gap $\ge 0.055697$) on the simultaneous 95\% event.`

**Revision**  `Study~3. (a)~Normalized CVaR regret as $\rho$ varies for 48 source tasks, 128 groups, 64 deployments, and 224 direct calls. At $\rho=0.9$, the archive improves on the best menu rule evaluated by at least $0.282385$ and trails the best unrestricted rule evaluated by at least $0.055697$, with simultaneous 95\% confidence.`

*The numbers refer to the primary point and best evaluated policies. They do not hold across the curve or against every cube rule.*

**E230 · L505**  
**Source**  `Shaded bands show simultaneous 95\% Hoeffding intervals ($\pm 0.014674$).`

**Revision**  `Shading shows simultaneous 95\% Hoeffding intervals for simulated direct risks (half-width approximately $0.014674$).`

*Separate simulation intervals from analytical bounds.*

**E231 · L505**  
**Source**  `Descriptive menu-confined advance-access phase map at $L = 128$ comparing $M = 48$ ($A_{\mathrm{off}} = 12{,}288$) and fourfold cheaper $M = 12$ ($A_{\mathrm{off}} = 3{,}072$).`

**Revision**  `With advance access to the menu and $L=128$, the two archives cost 12,288 calls ($M=48$) and 3,072 calls ($M=12$). The map shows where each archive gains or loses against menu rules.`

*Replace informal cost language and explain the map.*

#### §6.2 · Results and scope

**E232 · L509**  
**Source**  `Holding $(M, L, H, C, \rho)$ and the final $128$-action menu completely fixed, the economic verdict reverses sharply across the two named direct control classes:`

**Revision**  `The final menu contains the same 128 actions in both comparisons.`

*The preceding paragraph already states what is held fixed.*

**E233 · L511**  
**Source**  `\textbf{Menu-confined direct probing ($\mathcal{Q} = \mathrm{menu}$): strong material gain.} Fixed archive transfer achieves $r_A(0.9) = 0.108946$ (exact analytical width $6.17 \times 10^{-20}$). The strongest named menu-confined competitor is the Adaptive-Likelihood Menu Rule with empirical estimate $\widehat{d}^{\mathrm{named}}_{\mathrm{menu}}(224) = 0.406006$ (outward-rounded simultaneous CI $[0.391331, 0.420681]$; Two-Stage Menu Race $0.469971$, Matched Two-Group Direct Test $a_0(128) \approx 0.493223$, Balanced-Likelihood Menu Rule $0.497070$). On the simultaneous $95\%$ event, transfer lowers expected regret relative to the best named menu control by at least $0.282385$ gap units---more than fourteen times the $0.02$ materiality margin.`

**Revision**  `The adaptive rule had the lowest estimated risk among the menu policies tested, $0.406006$, compared with approximately $0.108946$ for the archive. The simultaneous bounds imply an advantage of at least $0.282385$ for the archive.`

*Table 2 gives each estimate, interval, and the archive bracket. Keep the interpretation in the text.*

**E234 · L511**  
**Source**  `Across $\rho$, evaluating the optimistic transfer intercept ($P_g = 0$) with upward rounding gives point crossing cutoff $\rho^\star_{\mathrm{menu}} = 0.2043$ (simultaneous CI $[0.1698, 0.2387]$), with certified material gain for all $\rho > 0.2855$.`

**Revision**  `The estimated crossing is $0.2043$ after rounding up, using the largest possible slope magnitude ($P_g=0$). The simultaneous bounds imply a material gain for $\rho>0.2855$.`

*Separate estimated and supported thresholds. Table 2 retains the interval.*

**E235 · L512**  
**Source**  `\textbf{Unrestricted hypercube probing ($\mathcal{Q} = \mathrm{cube}$): strong material loss.} Allowing direct policies to probe outside the decision menu drops the best named direct estimate by an order of magnitude to $\widehat{d}^{\mathrm{named}}_{\mathrm{cube}}(224) = 0.038574$ (Sign-Balanced Hypercube Probe, outward-rounded simultaneous CI $[0.023899, 0.053249]$; IID Hypercube MAP Probe $0.041870$, CI $[0.027195, 0.056545]$). On the simultaneous $95\%$ event, fixed archive transfer now suffers a certified material loss of at least $0.055697$ gap units,`

**Revision**  `The sign-balanced probe had the lowest estimated risk among the unrestricted policies tested, $0.038574$. The simultaneous intervals imply a loss of at least $0.055697$ for the archive relative to the best tested unrestricted policy.`

*The table already reports the iid control and both intervals. Avoid attributing a causal effect to permission alone.*

**E236 · L512**  
**Source**  `and its literal crossing cutoff $\rho^\star_{\mathrm{cube}} = 1.0649$ (CI $[1.0304, 1.0992]$, certified loss below $0.9836$) falls entirely outside $[0, 1]$.`

**Revision**  `The extrapolated crossing is $1.0649$, outside the feasible range. The loss exceeds $0.02$ for $\rho<0.9836$.`

*Distinguish the extrapolation from the range of supported material loss.*

**E237 · L515**  
**Source**  `Two discipline boundaries keep this headline finding exact. First, recalling~\eqref{eq:frontier_asymmetry} ($d^\star_{\mathcal{Q}}(C) \le d^{\mathrm{named}}_{\mathcal{Q}}(C)$ in expectation, with empirical estimates $\widehat{d}^{\mathrm{named}}_{\mathcal{Q}}(C)$), the menu-confined primary certifies superiority over our specified named menu controls rather than over every theoretically possible menu policy, whereas on the simultaneous $95\%$ event exhibiting a feasible unrestricted control with upper bound $0.053249 < r_A(0.9) = 0.108946$ disproves dominance of the fixed archive rule in the unrestricted class.`

**Revision**  `The menu simulations compare a finite set of rules. For the unrestricted class, the feasible sign-balanced policy has a simultaneous upper confidence limit of $0.053249$, below the archive risk of approximately $0.108946$.`

*This scope statement remains accurate if the analytical extension is included.*

**E238 · L515**  
**Source**  `Second, direct probes and control algorithms change together between the two classes while the final decision menu remains fixed; the contrast compares named control classes without claiming a causal attribution to probing geometry alone, and Theorem~\ref{thm:crossover}'s analytical cube crossing bracket $[27, 220]$ applies strictly at $\rho = 1$ (at $\rho = 0.9$, Equation~\eqref{eq:direct_lbs} yields $0.069959$ at $H = 220$ and $0.098813$ at $H = 256$, both below $r_A(0.9) = 0.108946$, certifying neither horizon as an unrestricted transfer win).`

**Revision**  `The policies differ in both allocation and admissible probes, so this comparison cannot isolate the effect of probe geometry. Section~\ref{sec:theorem3} explains why the full-inheritance bracket $[27,220]$ does not settle the case $\rho=0.9$.`

*Keep the numerical lower bounds at 220 and 256 once in Section 3, line 260.*

#### §6.3 · Grid, payback and implementation

**E239 · L517**  
**Source**  `Full Advance-Access Phase Map, Delayed Payback, and Implementation Verification`

**Revision**  `Archive Cost, Reuse, and Menu Timing`

*Describe the substantive comparisons. Put implementation detail in EC.5.*

**E240 · L519**  
**Source**  `Across both archive sizes ($M \in \{48, 12\}$), the full menu-confined advance-access grid contains $240$ cells comprising $90$ named-policy comparisons, $90$ analytical menu-frontier comparisons, and $60$ exact $L = 2$ two-group equivalences coded unresolved. Descriptively (noting that cells share the $16{,}384$ outer draws per stochastic risk rather than representing $240$ independent experiments; complete $29$-risk ledger in Table~EC.1), $48$ cells certify material gain, $77$ certify material loss, and $115$ remain unresolved. Three clear operational patterns emerge:`

**Revision**  `The 240 advance-access cases comprise 90 comparisons with specified menu policies, 90 with analytical bounds, and 60 two-group comparisons with a matched 32-call rule. The registered classification gives 48 material gains, 77 losses, and 115 unresolved cases, including the 60 matched ties. The simulated cases reuse estimates from Table~\ref{tab:ec_study3_risks}.`

*Add the separate 44-call sensitivity in Part I. These counts have different reference policies.*

**E241 · L521**  
**Source**  `\textbf{Group granularity ($L$) drives menu search difficulty.}`

**Revision**  `With more groups, the direct rules must spread calls over a larger search space.`

*Specify the mechanism without the categorical claim.*

**E242 · L521**  
**Source**  `At $M = 48$, $L = 8$ yields material loss at every finite horizon $H \le 64$ across all $\rho$ (Adaptive-Likelihood Menu Rule achieves $0.000000$ at $C = 800$ and $0.006531$ at $C = 224$), crossing to material gain only for a sunk archive ($H = \infty$, $\rho \ge 0.5$, upward-rounded $\rho^\star = 0.3354$).`

**Revision**  `For $M=48$ and $L=8$, the archive loses materially at every tested $H\le64$ and every tested $\rho$. The adaptive rule made no errors in 16,384 draws at $C=800$ and had estimated risk $0.006531$ at $C=224$. Only the sunk-cost case on this grid showed a material archive gain, at tested $\rho\ge0.5$ (estimated crossing $0.3354$).`

*Zero observed errors do not imply zero risk. Limit universal quantifiers to sampled points.*

**E243 · L521**  
**Source**  `At $L = 32$, losses persist for $H \le 16$ ($0.004578$ at $C = 800$) before transitioning cleanly inside $H = 64$ (best named $0.157043$, $\rho^\star = 0.7768$: loss at $\rho \le 0.5$, unresolved at $\rho = 0.75$, gain at $\rho \ge 0.9$).`

**Revision**  `With 32 groups, losses persist through 16 deployments (estimated direct risk $0.004578$ at $C=800$). At 64 deployments the best observed direct risk is $0.157043$ and the estimated crossing is $0.7768$. The grid shows losses for $\rho\le0.5$, an unresolved comparison at $0.75$, and gains for $\rho\ge0.9$.`

*Break up the nested thresholds.*

**E244 · L521**  
**Source**  `At $L = 128$, the transition occurs earlier at $H = 16$ (best named $0.183655$, $\rho^\star = 0.7251$), with certified material gain across all $\rho \ge 0.5$ at $H = 64$ and $H = \infty$.`

**Revision**  `With 128 groups we first observe a gain at 16 deployments (best direct estimate $0.183655$, estimated crossing $0.7251$). At $H=64$ and $H=\infty$, all tested $\rho\ge0.5$ yield a material gain.`

*The grid locates a first observed gain, not the exact first crossing.*

**E245 · L522**  
**Source**  `\textbf{Archive cost ($M$) shifts the break-even horizon dramatically.}`

**Revision**  `A smaller archive costs less and shows gains sooner on this grid.`

*$M$ counts tasks. The sampled threshold differs from break-even.*

**E246 · L522**  
**Source**  `Cutting archive size fourfold from $M = 48$ ($A_{\mathrm{off}} = 12{,}288$) to $M = 12$ ($A_{\mathrm{off}} = 3{,}072$) increases the transfer risk upper bound at $(L = 128, \rho = 0.9)$ by less than $3 \times 10^{-4}$ (from $0.108946$ to $0.109239$), yet shifts the first sampled material-gain horizon on the $L = 128$ grid from $H = 16$ to $H = 4$ for $\rho \in \{0.9, 1.0\}$ and from $H = 64$ to $H = 16$ for $\rho \in \{0.5, 0.75\}$ (Figure~\ref{fig:study3}(b); exact continuous break-even horizons remain unidentified between grid points).`

**Revision**  `Reducing $M$ from 48 to 12 cuts the cost from 12,288 to 3,072 calls. At $L=128$ and $\rho=0.9$ the risk bound rises by less than $0.0003$, from $0.108946$ to $0.109239$. With 128 groups the first sampled material gain moves from 16 to 4 deployments for $\rho\in\{0.9,1\}$, and from 64 to 16 for $\rho\in\{0.5,0.75\}$ (Figure~\ref{fig:study3}(b)). The grid cannot locate the first profitable integer horizon between sampled values.`

*Reuse is discrete. Separate the archive cost, risk, and threshold effects.*

**E247 · L523**  
**Source**  `\textbf{Delayed-access payback and matched falsifier.}`

**Revision**  `When menus arrive late, payback depends on the gain per deployment.`

*Replace experimental jargon with the economic mechanism.*

**E248 · L523**  
**Source**  `When offline capacity expires before an independent balanced partition and action labels are revealed, direct menu selection is capped at $C = B_t = 32$.`

**Revision**  `If the buyer learns the independent balanced partition and action labels only after offline capacity expires, each direct rule has $B_t=32$ calls.`

*Identify the information and its timing.*

**E249 · L523**  
**Source**  `At $(M, L, \rho) = (48, 128, 0.9)$ and offline cost $p_{\mathrm{off}} A_{\mathrm{off}} = \Delta$, strict payback takes $[3, 3]$ deployments against named controls ($[3, 4]$ analytically); at $H = 4$ and $\rho = 1.0$, outward-rounded net value is $[0.219380, 0.707897]\Delta$ analytically and $[0.642861, 0.707897]\Delta$ against the best named control (Table~EC.2).`

**Revision**  `For 48 tasks, 128 groups, $\rho=0.9$, and an archive price of $\Delta$, the archive pays for itself on the third use against the evaluated rules. The bounds for the best feasible menu policy give three to four uses. With full inheritance and four uses, net value lies in $[0.219380,0.707897]\Delta$ against the optimal menu frontier and in $[0.642861,0.707897]\Delta$ against the best evaluated rule (Table~\ref{tab:ec_study3_delayed}).`

*Replace a degenerate interval in prose and distinguish the two benchmarks.*

**E250 · L523**  
**Source**  `At $L = 2$, exact equivalence guarantees $G \le 0$ and $[\infty, \infty]$ payback across all $60$ delayed rows.`

**Revision**  `With two groups, $G\le0$ in all 60 delayed cases, so the archive never pays for itself strictly.`

*Use words for an infinite payback time.*

**E251 · L526**  
**Source**  `Finally, an independent implementation check of the scale-invariant MAP decoder across $256$ outer archive draws at $M = 48$ and $256$ draws at $M = 12$ (with zero-indexed alternating scales $\lambda_s = \exp[0.5(-1)^s]$ for $s \in \{0,\dots,M-1\}$) produced $0/256$ decoding errors in both cases; this check verifies code execution only and permits no statistical inference about tightness of Theorem~\ref{thm:fixed_signal}'s analytical error bound.`

**Revision**  `The decoder made no errors in 256 independent checks at each archive size, with $\lambda_s=\exp[0.5(-1)^s]$ for $s=0,\ldots,M-1$. These sample sizes cannot resolve error probabilities as small as the bounds in Theorem~\ref{thm:fixed_signal}.`

*Keep in EC.5. The check can inform error rates at coarser precision.*

### Studies 1 and 2

#### §7 · Cross-study transition

**E252 · L532**  
**Source**  `Studies 1 and 2: Design Validation and an Operational Negative Boundary`

**Revision**  `Studies 1 and 2. Support Recovery and Project Scheduling`

*Name the two questions without anticipating the conclusions.*

**E253 · L534**  
**Source**  `Study~3 shows that a simulation archive can deliver large CVaR gains when observation geometry is menu-confined and variance structure is rich, yet flip to a loss once direct probing expands. We now anchor both ends of that economic spectrum with two complementary empirical studies: Study~1 validates the scale-invariant replication laws of Section~\ref{sec:replication} on synthetic heteroscedastic variance benchmarks while testing (and retiring) complex multi-state transfer architectures; Study~2 tests paid archive transfer on a real multi-mode project scheduling library (\textsc{MMLIB100}), establishing a concrete operational negative boundary.`

**Revision**  `Study~3 compares the cost of learning from an archive with that of searching a menu. Study~1 examines how replication affects what the archive can recover. Study~2 asks whether paying for transfer improves project schedules on \textsc{MMLIB100}.`

*There is no common economic scale with two endpoints, and the archive rules differ across studies.*

**E254 · L534**  
**Source**  `Throughout, the three studies measure distinct outcomes---Gaussian $95\%$ VaR regret and log-variance RMSE (Study~1), normalized project makespan CVaR level (Study~2), and gap-normalized CVaR regret (Study~3)---which are reported separately and never pooled across studies.`

**Revision**  `Table~\ref{tab:cross_study} lists the outcomes for each study. We analyze them separately.`

*Report the units once in the synthesis table. Include support recovery there.*

#### §7.1 · Study 1 design

**E255 · L536**  
**Source**  `Study 1: Scale-Invariant Allocation Validation and Mechanism Retirement`

**Revision**  `Study 1. Replication Depth and Alternative Transfer Rules`

*An experiment at a fixed signal cannot verify an asymptotic allocation law.*

**E256 · L538**  
**Source**  `Study~1 evaluates variance-surface recovery and downstream Gaussian $95\%$ VaR regret across $32$ fresh confirmation blocks ($128$ shards, $106$ design cells) under conditionally Gaussian replicates with prescribed Walsh and orthogonal additive kernel (OAK) log-variance surfaces \citep{lu2022oak}. Three pre-specified empirical questions govern the design.`

**Revision**  `We compare support recovery, log-variance error, and Gaussian 95\% VaR regret in 106 settings and 32 fresh confirmation blocks. Replicates are conditionally Gaussian with Walsh or orthogonal additive kernel (OAK) log-variance surfaces \citep{lu2022oak}. We examine replication depth, blockwise transfer, and a separate spectral diagnostic.`

*Keep the 128 computational batches in EC.5.*

#### Table 3 · Caption, headings and note

**E257 · L544**  
**Source**  `Study 1: Exact MAP Support Recovery Under Unknown Nuisance Scales ($b=0.25$, 32 Confirmation Blocks)`

**Revision**  `Study 1. Support Recovery Rates and Log-Variance Error with Unknown Task Scales ($b=0.25$, 32 Blocks)`

*Exact recovery is an event. Its estimated probability is not exact.*

**E258 · L550**  
**Source**  `Known-Scale MAP & Invariant MAP & Screen Recall & Invariant RMSE`

**Revision**  `MAP assuming $\lambda_s=1$ & Invariant MAP & Top-eight recall & Log-variance RMSE`

*Add the correctly specified reference in the text or EC.5.*

**E259 · L566**  
**Source**  `All cells use $M=24$ source tasks with unknown task-specific scales and fair random polarities across 32 fresh confirmation blocks. Invariant MAP matches its known-scale behavior identically because within-task proportions eliminate nuisance scales; under unknown scales, the known-scale decoder collapses while over-deep allocation ($r_s=32$) degrades both invariant MAP recovery and top-eight screen recall.`

**Revision**  `Each of 32 blocks contains 24 source tasks with independent standard normal log scales and fair signs. The first decoder assumes unit scales. The second uses within-task proportions. Recall is the fraction of blocks in which the screen retains the true pair among eight candidates. RMSE is the square root of pooled log-variance MSE for the skew-corrected Gamma fit after invariant decoding.`

*See the Study 1 generator and summary cited in Part I. Report $d=60$, $D=1{,}770$ and the $16\times2$ target design nearby.*

#### §7.1 · Support recovery

**E260 · L572**  
**Source**  `Scale-invariant MAP vs.\ known-scale collapse and over-deep harm.`

**Revision**  `Replication depth and support recovery.`

*Move interpretation to the evidence.*

**E261 · L573**  
**Source**  `Table~\ref{tab:study1_scale_allocation} and Figure~\ref{fig:studies12}(a) summarize exact MAP support recovery across replication depths $r_s \in \{2, 4, 8, 16, 32\}$ at $b = 0.25$ and $M = 24$ source tasks with unknown task-specific scales.`

**Revision**  `Table~\ref{tab:study1_scale_allocation} and Figure~\ref{fig:studies12}(a) compare five replication depths.`

*The table identifies $b$, $M$, and the depths.*

**E262 · L573**  
**Source**  `Because within-task proportions~\eqref{eq:lr_inv} eliminate nuisance scales exactly, the scale-invariant decoder produces identical recovery under known and unknown scales: at $B_s = 128$, invariant MAP reaches $1.000$ at $r_s = 8$ and $0.969$ at $r_s \in \{4, 16\}$, while tracking the exact weak-signal coefficient $F_{\mathrm{inv}}$ closely at $B_s = 64$ (peaking at $r_s = 4, 8$ with $0.469, 0.438$ and collapsing to $0.156$ at $r_s = 2$ and $0.094$ at $r_s = 32$).`

**Revision**  `Rescaling the observations within a task leaves the proportions in~\eqref{eq:lr_inv} unchanged. At $B_s=128$ the invariant rule recovered the support in all 32 blocks at depth 8 and in 31 at depths 4 and 16. At $B_s=64$, $F_{\mathrm{inv}}$ peaks at depth 8, whereas the rule succeeded in 15 blocks at depth 4 and 14 at depth 8.`

*Two distinct maxima differ by one block. Avoid claiming a common optimum.*

**E263 · L573**  
**Source**  `By contrast, applying the known-scale decoder when task scales vary arbitrarily collapses exact recovery to $0.188$ at $(B_s = 128, r_s = 8)$ and $0.000$ at $r_s = 32$.`

**Revision**  `At $B_s=128$ the rule that ignored scale heterogeneity recovered the support in 6 of 32 blocks at depth 8 and in none at depth 32.`

*Varying scales are compatible with a correctly specified known-scale rule if it observes the true scales.*

**E264 · L573**  
**Source**  `Equally striking is the cost of over-deep archiving: concentrating budget at $r_s = 32$ ($n = 4$ sites at $B_s = 128$, $n = 2$ sites at $B_s = 64$) drives top-eight screen recall down to $0.594$ ($B_s = 128$) and $0.000$ ($B_s = 64$), and on multi-pair partial-transfer cells raises fitted Gaussian VaR regret substantially relative to balanced depths ($r_s = 4, 8$).`

**Revision**  `At depth 32, the 64- and 128-call budgets cover two and four rows. Top-eight recall fell to 0 and 0.594, respectively. At $B_s=128$, depth 32 gave the smallest reported RMSE. In a separate multi-pair comparison with $b=0.25$, $B_s=128$, and 14 target sites replicated four times each, fitted-mean VaR regret for global warm--cold transfer rose from 0.5651 at depth 8 to 0.8975 at depth 32.`

*The last comparison is from the pinned Study 1 summary, Table 4. Keep it separate from Table 3.*

#### §7.1 · Lattices and spectral diagnostic

**E265 · L575**  
**Source**  `Empirical retirement of blockwise borrowing lattices and spectral transfer.`

**Revision**  `Blockwise and spectral alternatives.`

*“Retirement” records a project decision rather than an empirical result.*

**E266 · L576**  
**Source**  `Study~1 also tested whether elaborating simple global warm--cold Gamma transfer into multi-state blockwise borrowing lattices improves Gaussian $95\%$ VaR regret across $24$ confirmation cells spanning sign flips, support shifts, and outlier tasks: a four-state $16$-Mask Lattice (separating main effects from pairwise interactions across \emph{cold}, \emph{support-only}, \emph{calibrated}, and \emph{signed} states), a three-state $9$-Mask Calibrated Lattice (excluding the separate signed state), and a Protected Lattice.`

**Revision**  `Across 24 settings with sign changes, support changes, or outlying tasks, we compared global warm--cold Gamma transfer with three rules that allow different borrowing decisions for main effects and interactions. The 16-Mask Lattice allows four states for each block (cold, support only, calibrated, or signed). The 9-Mask Calibrated Lattice omits the signed state. The protected version updates the weights on the 16 alternatives sequentially using their previous Gamma losses.`

*Define the borrowing states and describe the protected rule in EC.5.*

**E267 · L576**  
**Source**  `Under the pre-registered joint materiality gate---in which only the $16$-Mask Lattice determines the formal decision while the other two challengers are diagnostic, evaluated over a $21$-contrast Holm family ($3$ challengers $\times$ $7$ controls, requiring one-sided $95\%$ upper bounds below $-0.025$ with a $10^{-12}$ numerical guard and Holm $p \le 0.05$, alongside five grouped adverse checks and four individual $\rho = 1$ vetoes against Cold-Start OAK at tolerance $+0.025$)---all three lattice challengers failed decisively.`

**Revision**  `Only the 16-Mask Lattice determined the preregistered decision. It failed the improvement criterion. The other two comparisons were diagnostic. Section~EC.5 describes the 21 Holm-adjusted comparisons, numerical tolerance, and adverse-case checks.`

*Do not promote the two diagnostic comparisons into formal tests. Retain the complete criteria at line 1122.*

**E268 · L576**  
**Source**  `Against simple Warm--Cold Skew-Corrected Transfer ($0.7620$ mean fitted regret), the $16$-Mask Lattice ($0.8110$, paired $\Delta = +0.04905$, $95\%$ CI $[0.01320, 0.08490]$, Holm $p = 1$), $9$-Mask Calibrated Lattice ($+0.07072$, CI $[0.03180, 0.10964]$), and Protected Lattice ($+0.09356$, CI $[0.04496, 0.14215]$) all lost on fitted regret.`

**Revision**  `Mean fitted regret was $0.7620$ for Warm--Cold Skew-Corrected Transfer and $0.8110$ for the 16-Mask Lattice (paired increase $0.04905$, pointwise 95\% interval $[0.01320,0.08490]$, Holm-adjusted $p=1$ for improvement). Relative to the same baseline, regret rose by $0.07072$ for the 9-Mask rule $[0.03180,0.10964]$ and $0.09356$ for the Protected rule $[0.04496,0.14215]$.`

*The paired intervals are pointwise. Holm adjustment concerns the one-sided improvement tests.*

**E269 · L576**  
**Source**  `Likewise, fixed-frequency discrete cosine transform (DCT) and functional PCA transfer---evaluated in a separate negative-control diagnostic excluded from the materiality gate---degraded variance estimation under high-frequency misspecification (RMSE $0.5956$ for $8$-mode DCT vs.\ $0.3442$ for the zero baseline, $\Delta\mathrm{MSE} = +0.23622$, CI $[0.19901, 0.27343]$).`

**Revision**  `In a separate single-task diagnostic we fitted discrete cosine transform (DCT) and functional principal component models to 28 sites with four replications each. When the last of 64 frequency coordinates carried the signal, the first eight DCT modes omitted it. RMSE was $0.5956$ for this fit and $0.3442$ for the zero predictor. The increase in MSE was $0.23622$ (pointwise 95\% interval $[0.19901,0.27343]$).`

*No archive enters this experiment. Add the distinct functional PCA estimate in EC.5 if making a directional claim about that fit.*

**E270 · L576**  
**Source**  `Both multi-state blockwise lattices and fixed-frequency spectral transfer were therefore retired in favor of simple global warm--cold transfer, motivating direct economic evaluation of archive acquisition against target-only screening in Studies~2 and~3.`

**Revision**  `We therefore used global warm--cold transfer in Study~2. Study~3 instead isolates the value of support information with a two-group variance test.`

*Do not imply that Study 3 evaluates the selected Study 1 algorithm.*

#### Figure 4 · Caption

**E271 · L581**  
**Source**  `Studies~1 and~2 empirical findings. (a)~Study~1 exact MAP support recovery across source depth $r_s$ under unknown task scales ($b = 0.25$, 32 confirmation blocks): scale-invariant MAP tracks the interior peak while known-scale MAP collapses and over-deep $r_s = 32$ degrades recovery. (b)~Study~2 \textsc{MMLIB100} class-average normalized $95\%$-CVaR makespan across 150 development templates (lower is better): direct online racing, regression, and even zero-call nominal schedules outperform paid archive transfer.`

**Revision**  `(a)~Study~1. Fraction of 32 blocks with correct support recovery at each depth under unknown task scales ($b=0.25$). The invariant rule attained its highest observed rate at depth 4 or 8, depending on budget. (b)~Study~2. Class means of normalized 95\% CVaR of makespan on 150 \textsc{MMLIB100} development templates. Racing, regression, and the nominal schedule all yielded lower means than the primary transfer rule.`

*Describe estimands, remove evaluative verbs, and keep development scope visible.*

#### §7.2 · Study 2 design

**E272 · L585**  
**Source**  `Study 2: Multi-Mode Project Scheduling Negative Boundary on MMLIB100`

**Revision**  `Study 2. The Cost of Transfer in Multimode Project Scheduling`

*The study compares policies in a specified setting.*

**E273 · L587**  
**Source**  `To test whether scale-invariant variance archive transfer earns its call cost in a realistic combinatorial operations simulator, Study~2 evaluates multi-mode resource-constrained project scheduling (MRCPSP) on the \textsc{MMLIB100} benchmark \citep{vanpeteghem2014}, using the official v2.1 release comprising $540$ project templates across $108$ parameter classes.`

**Revision**  `We evaluate paid transfer in the multimode resource-constrained project scheduling problem (MRCPSP) using the 540 templates in 108 parameter classes of \textsc{MMLIB100} v2.1 \citep{vanpeteghem2014}.`

*Let readers assess realism. Distinguish the library from the simulated shocks.*

**E274 · L589**  
**Source**  `Pre-outcome DAG deduplication and permanent confirmation exclusion.`

**Revision**  `Separating projects with shared networks.`

*The design groups related examples rather than removing duplicates.*

**E275 · L590**  
**Source**  `Structural inspection of the corpus prior to any outcome simulation revealed substantial network sharing across parameter classes: the $540$ templates partition into $33$ connected directed acyclic graph (DAG) components, with $76$ shared exact DAGs occurring across $11$ nonsingleton components (keeping exact-DAG identity strictly separate from Weisfeiler--Lehman graph fingerprints). A naive class split would cross $26$ exact DAGs across $7$ components.`

**Revision**  `Before simulating outcomes, we linked classes sharing the same directed acyclic graph (DAG). The resulting graph of classes had 33 components, 11 of which contained multiple classes sharing 76 distinct DAGs. We checked exact DAG identity separately from Weisfeiler--Lehman fingerprints. Splitting by class alone would have put 26 DAGs from seven components in both samples.`

*Distinguish the overlap graph from each scheduling DAG. Retain the algorithmic distinction in EC.5.*

**E276 · L590**  
**Source**  `Regrouping all $33$ connected DAG components yielded a zero-overlap partition into \textbf{30 development classes} ($150$ templates, $8$ DAG components) and \textbf{78 held-out confirmation classes} ($390$ templates, $25$ DAG components) with zero shared files, resource tables, DAGs, or classes across splits.`

**Revision**  `We assigned whole components to development (8 components, 30 classes, 150 templates) or confirmation (25 components, 78 classes, 390 templates). The samples shared no files, resource tables, DAGs, or classes.`

*Report the split without audit language.*

**E277 · L590**  
**Source**  `Following pre-specified governance, confirmation release required passing a joint $17$-check development gate plus at least $80\%$ projected joint power for the $78$ held-out classes. Because the development gate failed decisively ($0/17$ checks passed; zero projected joint-power lower bounds under both $78$-class and $25$-component models), confirmation evaluation was permanently closed; per custody records, no confirmation outcome evaluation or held-out execution occurred.`

**Revision**  `The protocol required all 17 development criteria and projected joint power of at least 80\% before confirmation. None of the 17 criteria was met, and the projected lower bound on joint power was zero under both the 78-class and 25-component models. We ended the study without evaluating the 390 confirmation templates.`

*Distinguish a zero lower bound from an estimate of zero power. Retain the stopping decision.*

**E278 · L592**  
**Source**  `Protocol and main development results.`

**Revision**  `Menus, simulation budgets, and outcomes.`

*Describe the contents of the paragraph.*

**E279 · L593**  
**Source**  `For each development template, we construct a $64$-schedule feasible menu, evaluate three activity-duration shock regimes parameterized by exposure-dependent log-duration drift $\zeta$ and tail-spike probability $p$, $(\zeta, p) \in \{(0.0, 0.02), (0.45, 0.02), (-0.45, 0.075)\}$ (with shared shock factors inducing cross-activity dependence), and fix a total paid budget of $4{,}096$ simulation calls per decision (using a compiled C99 serial schedule generator).`

**Revision**  `We use the 64 feasible schedules with the shortest nominal makespans in each candidate pool. Shared shocks correlate activity durations. Regimes 0, 1, and 2 set the log-duration drift and spike probability $(\zeta,p)$ to $(0,0.02)$, $(0.45,0.02)$, and $(-0.45,0.075)$, respectively. The fixed budget is 4,096 calls per decision to a C99 serial schedule generator.`

*The regime numbers follow the implementation and resolve Table EC.3.*

**E280 · L593**  
**Source**  `Under source budgets $B_s \in \{64, 128, 256\}$ across $12$ source tasks, Primary Archive Transfer (Warm--Cold Skew-Corrected Transfer) spends $12 B_s$ calls offline and allocates the remaining $3{,}328$, $2{,}560$, or $1{,}024$ online target calls to surrogate fitting and finalist ranking.`

**Revision**  `For each template, source task $s=1,\ldots,12$ uses drift $0.04(s-6.5)$ and spike probability $0.02$. The primary rule combines target-only and archive-informed Gamma fits using their approximate marginal likelihoods. At $B_s=64,128,256$ it uses respective source depths 8, 8, and 16, with target depth 4. After spending $12B_s$ calls it has 3,328, 2,560, or 1,024 target calls, including 512 for the eight finalists.`

*Identify what is transferred and the role of the design criterion.*

**E281 · L593**  
**Source**  `Among direct competitors, Direct SAA and Direct Adaptive Race spend all $4{,}096$ calls directly on the target menu, whereas Direct Quantile Regression and Direct ES Regression allocate $3{,}584$ fitting calls (including off-menu sites) followed by $512$ finalist calls.`

**Revision**  `Sample average approximation (SAA) uses 64 replications for each schedule. Adaptive racing uses 32 for each schedule and 256 fresh replications for each of eight finalists. Quantile and expected shortfall (ES) regression use 3,584 calls for fitting, including sites outside the menu, and 512 to rank finalists.`

*Common shocks and the use of fresh samples for final selection belong in EC.5.*

**E282 · L593**  
**Source**  `Separate independent namespaces select ridge penalties ($1{,}612{,}800$ calls outside evaluation budgets) and calibrate a locked $95$th-percentile wall-clock cap of $14.879\,\mathrm{s}$ from $1{,}350$ warmed calibration observations prior to $1{,}350$ randomized head-to-head evaluation pairings.`

**Revision**  `We selected ridge penalties using 1,612,800 additional calls. In 1,350 separate calibration runs after warm-up, the 95th percentile was 14.878636 seconds. We rounded it up to 14.879 seconds for 1,350 randomized paired comparisons.`

*Retain the distinction between calibration and evaluation costs.*

**E283 · L593**  
**Source**  `Outcomes measure $95\%$-CVaR makespan normalized by each template's minimum nominal duration (lower is better), evaluated on fresh paired test panels.`

**Revision**  `We divide each simulated makespan by the smallest nominal makespan in the template’s candidate pool. For each selected schedule we average empirical 95\% CVaR over two independent panels of 4,096 scenarios each. Lower values are better.`

*The minimum is within the constructed pool. See the paired contrasts in Part I.*

#### Table 4 · Caption, rows and note

**E284 · L599**  
**Source**  `Study 2: MMLIB100 Development Evaluation Across 150 Project Templates (30 Classes, 8 DAG Components)`

**Revision**  `Study 2. Normalized Makespan CVaR on 150 MMLIB100 Development Templates in 30 Classes and 8 Components`

*Name the measured quantity, retaining the sampling structure.*

**E285 · L605**  
**Source**  `Calls / Decision & Mean CVaR & Class $\Delta$ (Cons.) & Class $\Delta$ (Ord.) & DAG $\Delta$ (Cons.)`

**Revision**  `Mean calls & Mean CVaR & Class diff. (conservative) & Class diff. (ordinary) & Component diff. (conservative)`

*Avoid using the Study 3 risk gap for Study 2 differences. Define the conservative calculation in EC.5.*

**E286 · L611**  
**Source**  `Full-Budget Cold OAK`

**Revision**  `Target-only OAK, full budget`

*Define OAK at first use and distinguish the incremental rule in EC.3.*

**E287 · L617**  
**Source**  `Direct Race (Sunk $H=\infty$)`

**Revision**  `Direct race, online budget only ($H=\infty$)`

*The archive cost is sunk in the comparison. The direct policy itself has no archive.*

**E288 · L617**  
**Source**  `2,304`

**Revision**  `2,304 on average`

*This is the arithmetic mean of 3,328, 2,560 and 1,024. Prefer the shorter entry if the column heading says mean.*

**E289 · L620**  
**Source**  `Finite-Panel Moment Benchmark`

**Revision**  `Moment rule with an independent selection sample`

*The 64 alternatives each use 4,096 outcomes from an extra panel. The benchmark receives no zero-cost oracle information.*

**E290 · L620**  
**Source**  `0*`

**Revision**  `$0^{*}$`

*Match the superscript formatting used for the timing comparison and identify excluded draws in the note.*

**E291 · L624**  
**Source**  `CVaR is normalized by each template's minimum nominal makespan (lower is better). Positive $\Delta$ (Primary Archive Transfer minus comparator, except ${}^\dagger$Wall-Clock Direct Race which subtracts from Wall-Clock Transfer, mean CVaR $2.19617$) favors the comparator over archive transfer.`

**Revision**  `Lower normalized makespan CVaR is better. Positive differences favor the comparator. Ordinary differences subtract its mean from the primary mean. For the conservative difference we evaluate each primary quantile on the other panel (Section~EC.5). The timed reference is Wall-Clock Transfer (mean $2.19617$). The sunk-budget race uses 2,304 calls on average.`

*The dagger row has a separate baseline. The conservative statistic is asymmetric.*

**E292 · L624**  
**Source**  `Across all 17 pre-specified development checks, 3/17 conservative class point differences were negative and 0/17 class Student one-sided 95\% upper limits passed, permanently closing confirmation evaluation (all 78 confirmation classes / 390 templates remain excluded).`

**Revision**  `Three of 17 conservative class differences favored transfer. No one-sided 95\% upper $t$ limit fell below its prescribed margin (Table~\ref{tab:ec_study2_17checks}). We did not evaluate the 78 confirmation classes (390 templates).`

*A bound can fall below a margin. It cannot itself pass a check.*

**E293 · L624**  
**Source**  `Wall-Clock Direct Race averages $750{,}909$ C99 calls in $14.868\,\mathrm{s}$ ($\approx 50{,}505$ calls/s) under the locked $14.879\,\mathrm{s}$ cap with $0/1{,}350$ fallbacks (vs.\ $235/1{,}350 = 17.41\%$ timeout fallbacks for Wall-Clock Transfer).`

**Revision**  `Under a $14.879\,\mathrm{s}$ cap, direct racing averaged 750,909 calls in $14.868\,\mathrm{s}$ (about 50,505 calls per second). It needed no fallback in 1,350 comparisons. Transfer timed out in 235 (17.41\%).`

*Make the per-decision average and fallback counts explicit.*

**E294 · L624**  
**Source**  `*The finite-panel moment benchmark uses $64 \times 4{,}096$ out-of-budget draws and carries no certified oracle interpretation.`

**Revision**  `$^{*}$The moment benchmark uses $64\times4{,}096$ additional draws outside the decision budget. Its finite sample supplies a reference value, with no optimality guarantee.`

*Clarify the zero charged calls and avoid certification language.*

#### §7.2 · Results

**E295 · L630**  
**Source**  `Table~\ref{tab:study2_mmlib} and Figure~\ref{fig:studies12}(b) document a decisive negative boundary (complete 17-check table with class, DAG-component, and bootstrap upper limits in Table~\ref{tab:ec_study2_17checks}):`

**Revision**  `Table~\ref{tab:study2_mmlib} and Figure~\ref{fig:studies12}(b) report results for the development sample. Table~\ref{tab:ec_study2_17checks} gives all 17 tests, including upper limits by class, by component, and by bootstrap.`

*Remove the evaluative label and nested aside.*

**E296 · L632**  
**Source**  `\textbf{Direct online screening dominates at matched calls and matched wall-clock time.} Primary Archive Transfer achieves class-average normalized CVaR $2.20140$, trailing Direct Adaptive Race ($2.12432$, class conservative gap $+0.07764$, ordinary $+0.07708$), Direct SAA ($2.12940$, $+0.07255$), Direct Quantile Regression ($2.13556$, $+0.06630$), Direct ES Regression ($2.14684$, $+0.05505$), and even the Zero-Call Nominal Schedule ($2.16517$, $+0.03680$).`

**Revision**  `At 4,096 calls, direct racing reduced mean normalized CVaR from $2.20140$ to $2.12432$ relative to the primary transfer policy. SAA, both regression methods, and the nominal schedule also had lower means.`

*Table 4 preserves every difference and level. Avoid interpreting a one-sided failure to show benefit as proof of dominance.*

**E297 · L632**  
**Source**  `Under the locked $14.879\,\mathrm{s}$ wall-clock cap, Wall-Clock Direct Race averages $750{,}909$ C99 evaluations per decision in $14.868\,\mathrm{s}$ ($\approx 50{,}505$ evaluations/s) with $0/1{,}350$ fallbacks ($2.12153$), beating Wall-Clock Transfer ($2.19617$, which averages $5.383\,\mathrm{s}$ in surrogate matrix setup and records $235/1{,}350 = 17.41\%$ timeout fallbacks) by conservative class gap $+0.07514$ (ordinary $+0.07464$).`

**Revision**  `With the same time limit, racing averaged $2.12153$ and transfer $2.19617$. Transfer spent an average of $5.383\,\mathrm{s}$ on matrix setup and required a fallback in 17.41\% of decisions.`

*Table 4 contains throughput, the cap, and the gaps. Retain setup time here.*

**E298 · L633**  
**Source**  `\textbf{No advance-menu crossing even for sunk archives.} Even when archive construction calls are treated as wholly sunk ($H = \infty$), direct adaptive racing spending only the leftover online target calls ($3{,}328$, $2{,}560$, or $1{,}024$) still beats Primary Archive Transfer by ordinary gaps of $+0.069719$, $+0.073121$, and $+0.079406$ at $B_s \in \{64, 128, 256\}$.`

**Revision**  `When we treated archive costs as sunk, racing had only the 3,328, 2,560, or 1,024 calls left for online use. It still reduced mean normalized CVaR by $0.069719$, $0.073121$, and $0.079406$, respectively, for $B_s=64,128,256$.`

*Limit the comparison to tested budgets and report ordinary differences once.*

**E299 · L633**  
**Source**  `Across all $17$ development checks, only $3/17$ conservative class point differences favored transfer (two alternate depth choices and Incremental Cold OAK) and $0/17$ conservative class Student one-sided $95\%$ upper limits cleared their margins.`

**Revision**  `The three favorable point estimates concerned alternative source depths of 8 and 32 and Incremental Cold OAK. None met the prespecified upper-limit criterion.`

*Identify the rows in Table EC.3 and avoid repeating the decision rule.*

#### §7.2 · Diagnostics and interpretation

**E300 · L636**  
**Source**  `Operational mechanisms behind the negative boundary.`

**Revision**  `Interpreting the scheduling results.`

*The diagnostics do not identify causes.*

**E301 · L637**  
**Source**  `Four concrete diagnostics explain why archive acquisition fails on \textsc{MMLIB100} and prevent misinterpretation:`

**Revision**  `Several design features affect how we interpret the observed differences.`

*Remove the sentence if the preceding heading is retained.*

**E302 · L639**  
**Source**  `\emph{Off-menu fitting dilution and depth--exposure coupling.}`

**Revision**  `\emph{Where the fitting calls went.}`

*Replace technical shorthand with the measurable allocation.*

**E303 · L639**  
**Source**  `At target depth $r_t = 4$, surrogate fitting consumes $2{,}816$, $2{,}048$, and $512$ calls across $B_s \in \{64, 128, 256\}$ while placing only $256$ calls on the actual $64$-action menu per cell. Across equally weighted budget cells, summed off-menu calls constitute $4{,}608 / 5{,}376 = 85.71\%$ of fitting calls ($4{,}608 / 6{,}912 = 66.67\%$ of all online calls including finalist ranking).`

**Revision**  `At $r_t=4$, the three fitting budgets were 2,816, 2,048, and 512 calls in order of increasing $B_s$. Each included 256 menu calls. With equal weights across budgets, sites outside the menu accounted for 4,608 of 5,376 fitting calls (85.71\%) and 4,608 of 6,912 online calls (66.67\%), including finalist ranking.`

*Use counts to identify both denominators. The shares are ratios of totals.*

**E304 · L639**  
**Source**  `Varying $r_t \in \{2, 4, 8\}$ moves on-menu exposure ($128, 256, 512$) jointly with depth, while shrinking $B_s$ frees online target budget simultaneously.`

**Revision**  `Increasing $r_t$ from 2 to 4 to 8 raises the number of menu calls from 128 to 256 to 512. Reducing $B_s$ also increases the total online budget. These comparisons cannot isolate depth alone.`

*Make the confounding explicit.*

**E305 · L640**  
**Source**  `\emph{Noisy sign disagreement rather than certified native reversals.}`

**Revision**  `\emph{Sign disagreement under noise.}`

*Name the diagnostic without a defensive contrast.*

**E306 · L640**  
**Source**  `Recording whether at least one of $m = 12$ estimated source contrasts takes each sign yields probability $1 - 2^{1-12} = 0.999512$ even under independent continuous fair noise with zero true effect. Observed all-source sign-disagreement fractions ($0.999248$--$1.0$ across the $12$ defined cells; $0.512346$--$0.993261$ across estimable rectangles) therefore document descriptive noisy sign disagreement rather than proved native structural reversals.`

**Revision**  `For each pair of activities we compare the four mode combinations in a $2\times2$ contrast. We require all four in at least two sources for an estimable contrast and in all 12 for the common subset. The fractions showing both signs were $0.512346$ to $0.993261$ among estimable contrasts and $0.999248$ to $1$ in the 12 settings with a common subset. Independent continuous fair noise alone gives probability $1-2^{1-12}\approx0.999512$ of both signs among 12 sources.`

*The noise benchmark applies to 12 observed signs. Smaller subsets require their own denominator.*

**E307 · L641**  
**Source**  `\emph{Sunk-comparison and timing scope.}`

**Revision**  `\emph{What the sunk-cost comparison measures.}`

*Replace audit language with a precise heading.*

**E308 · L641**  
**Source**  `The absence of an empirical crossing against the observed direct race rules out superiority of Primary Archive Transfer over that race on these development cells (consistent with~\eqref{eq:frontier_asymmetry}), without claiming a population proof of the direct frontier $D_K$ or that $m_{\le} = 0$. Moreover, nominal schedules are reconstructible from project data, and delayed-access comparisons in \textsc{MMLIB100} reuse sunk draws rather than independently testing menu-arrival timing.`

**Revision**  `The observed race had lower mean loss in the development sample. This comparison does not identify the population frontier $D_K$ or establish $m_{\le}=0$. Because project data reveal the nominal schedules and the delayed calculation reuses the sunk-cost draws, Study~2 supplies no independent test of menu timing.`

*Keep the limitations and explain why they matter.*

**E309 · L642**  
**Source**  `\emph{Location cancellation and finite-panel benchmark.}`

**Revision**  `\emph{Skew correction and the reference schedule.}`

*Use terms that readers can connect to the fitted policies.*

**E310 · L642**  
**Source**  `The small skew-minus-raw difference ($-0.002657$ ordinary / $-0.002623$ conservative) is compatible with, rather than a causal proof of, Proposition~\ref{prop:decision_boundary}(a)'s exact pathwise cancellation.`

**Revision**  `Skew correction changed the ordinary contrast by $-0.002657$ and the conservative contrast by $-0.002623$ relative to the raw fit. Proposition~\ref{prop:decision_boundary}(a) explains when a common location shift cancels exactly. The observed differences alone cannot establish that mechanism.`

*State the condition before the inference. Explain any deviations from the proposition's assumptions.*

**E311 · L642**  
**Source**  `Similarly, the Finite-Panel Moment Benchmark ($2.12194$, built from $64 \times 4{,}096$ out-of-budget draws) sits $0.00041$ above Wall-Clock Direct Race and serves purely as a finite-panel reference with no certified oracle status.`

**Revision**  `The moment benchmark averaged $2.12194$, or $0.00041$ above timed direct racing. Sampling error in this reference precludes treating it as an optimum.`

*Table 4 retains the simulation cost.*

**E312 · L645**  
**Source**  `Seen alongside Study~3, Study~2 completes the paper's central economic argument: on this scheduling benchmark, where a compiled C99 simulator executes roughly $50{,}505$ menu evaluations per second ($750{,}909$ calls per $14.87\,\mathrm{s}$ decision) and surrogate fitting diverts two-thirds of online calls off-menu, paid archive transfer trails direct racing even when historical data are treated as sunk.`

**Revision**  `In this application, the primary transfer rule trailed racing even when the archive was free to reuse.`

*Possible end-of-section cut. The budget and timing details already appear above, under distinct protocols.*

### Discussion and declarations

#### §8 · Opening

**E313 · L651**  
**Source**  `Managerial Guidelines, Scope Boundaries, and Concluding Remarks`

**Revision**  `When to Buy a Simulation Archive`

*Use the decision question instead of a list of section functions.*

**E314 · L653**  
**Source**  `Table~\ref{tab:cross_study} synthesizes the probability models, distinct outcome metrics, stopping protocols, and economic verdicts across our three empirical studies. Taken together with Theorems~\ref{thm:reversal}--\ref{thm:fixed_signal} and Propositions~\ref{prop:breakeven}--\ref{prop:decision_boundary}, the paper provides a concrete operational playbook for deciding whether to acquire a historical simulation archive and how to design its replications.`

**Revision**  `Table~\ref{tab:cross_study} distinguishes three questions. Can the archive recover shared structure? Does that information improve decisions? Is the improvement worth the calls spent collecting it?`

*Replace the theorem inventory with a bridge to decision making.*

#### Table 5 · Caption, column structure, rows and note

**E315 · L659**  
**Source**  `Cross-Study Synthesis: Probability Models, Separated Outcome Measures, Budgets, and Acquisition Verdicts`

**Revision**  `Models, Outcomes, Budgets, and Findings in the Three Studies`

*Avoid announcing editorial safeguards in the caption.*

**E316 · L665**  
**Source**  `Study & Probability Model & Study 1 Metric\newline(Gauss.\ VaR Regret / RMSE) & Study 2 Metric\newline(Norm.\ CVaR Level) & Study 3 Metric\newline(Gap-Norm.\ CVaR Regret) & Budget \& Stopping Rule & Headline Verdict`

**Revision**  `Study & Model & Outcome & Budget and decision rule & Finding`

*Merge three largely empty metric columns into one. Change the tabular definition and rows together.*

**E317 · L667**  
**Source**  `\textbf{Study 1}\newline Synthetic\newline Validation & Heteroscedastic Walsh/OAK variance benchmarks, conditionally Gaussian replicates, fair/biased polarities & Log-variance RMSE and Gaussian $95\%$ VaR regret & --- & --- & 32 confirmation blocks ($106$ cells); 21-contrast Holm gate (spectral excluded) & Invariant MAP validated; $r_s=32$ harms; lattices \& DCT retired`

**Revision**  `Study 1. Synthetic designs & Conditionally Gaussian Walsh and OAK models with fair or biased signs & Support recovery, log-variance RMSE, and Gaussian 95\% VaR regret & 32 confirmation blocks, 106 settings, 21 Holm-adjusted comparisons, separate spectral diagnostic & At $b=0.25$ invariant recovery peaked at depth 4 or 8 in Table~\ref{tab:study1_scale_allocation}. The primary lattice missed its criterion. The eight-mode DCT increased RMSE under high-frequency misspecification.`

*Show which result is specific to the displayed subset. Place the study rows in reading order.*

**E318 · L669**  
**Source**  `\textbf{Study 2}\newline \textsc{MMLIB100}\newline Scheduling & 150 dev MRCPSP templates ($30$ classes, $8$ DAG components; $390$ confirmation templates sealed), 3 shock regimes & --- & Normalized $95\%$-CVaR makespan (vs.\ min.\ nominal) & --- & $4{,}096$ paid calls ($12B_s$ offline + online) and $14.879\,\mathrm{s}$ cap; 17 Student checks & \textbf{Negative boundary}: $0/17$ passed; direct racing \& nominal win`

**Revision**  `Study 2. Scheduling & 150 \textsc{MMLIB100} development templates in 30 classes and 8 components, 3 shock regimes, 390 unused confirmation templates & 95\% CVaR of makespan divided by minimum nominal makespan & 4,096 calls including $12B_s$ archive calls for transfer, separate $14.879\,\mathrm{s}$ time limit & No development criterion was met (0 of 17). Racing and the nominal schedule had lower mean loss.`

*Use distinct resource regimes and state the direction of the comparison.*

**E319 · L671**  
**Source**  `\textbf{Study 3}\newline Acquisition\newline Interior & Theorem~\ref{thm:crossover} Walsh-pair Gaussian model ($K=D=128$, $d=256$, $b=0.4$), fresh fair sign $\sigma$, $L \in \{2,8,32,128\}$ & --- & --- & Gap-normalized $95\%$-CVaR regret ($R/\Delta$, $\Delta=0.830597$) & Single run, $16{,}384$ draws across $29$ risks; sim.\ Hoeffding $\pm 0.014674$, $0.02$ margin & \textbf{Control-class reversal} at $(48, 128, 64, 224, 0.9)$: menu gain ($\ge 0.282385$) vs.\ cube loss ($\ge 0.055697$)`

**Revision**  `Study 3. Archive acquisition & Gaussian Walsh pairs with $K=D=128$, $d=256$, $b=0.4$, a fresh fair sign and $L\in\{2,8,32,128\}$ & Normalized 95\% CVaR regret $R/\Delta$, $\Delta\approx0.830597$ & 16,384 paired draws per risk, 29 simultaneous Hoeffding intervals (half-width about $0.014674$), margin $0.02$ & At the primary setting in Table~\ref{tab:study3_primary}, the archive gained at least $0.282385$ against the best menu rule tested and lost at least $0.055697$ against the best unrestricted rule tested.`

*Keep the model and margins. Replace the unexplained tuple with a table reference.*

**E320 · L675**  
**Source**  `The three studies evaluate fundamentally distinct outcome measures, placed in separate columns and never pooled or compared numerically across rows.`

**Revision**  `Each outcome uses its own units. We analyze the three studies separately.`

*Use this clarification only once, here or at line 534.*

#### §8.1 · Decision questions

**E321 · L681**  
**Source**  `A Four-Question Playbook for Operations Practitioners`

**Revision**  `Four Questions Before Investing in an Archive`

*Avoid business-consulting shorthand.*

**E322 · L683**  
**Source**  `Before funding offline simulation campaigns to build reusable variance or risk archives, a decision maker should evaluate four diagnostic criteria in order:`

**Revision**  `Start with the direct simulation policies that the decision maker can actually use.`

*The order is a practical suggestion, with no proof of optimal sequencing.*

**E323 · L686**  
**Source**  `Study~3 demonstrates an order-of-magnitude reversal between the specified menu-confined and unrestricted hypercube control classes at identical budgets, reuse horizons, and inheritance probabilities ($\widehat{d}^{\mathrm{named}}_{\mathrm{menu}} = 0.4060$ vs.\ $\widehat{d}^{\mathrm{named}}_{\mathrm{cube}} = 0.0386$ against $r_A(0.9) = 0.1089$, comparing the two named control classes without claiming a causal attribution to probing geometry alone).`

**Revision**  `At the primary setting in Study~3, the archive beat every menu rule tested but lost to both policies that could probe outside the menu. The rules also used different allocation methods.`

*Keep the main finding and confounding. The values are already in Table 2.*

**E324 · L686**  
**Source**  `When practitioners are restricted to testing candidate menus directly---because operational policies can only be simulated as deployed packages---historical archives can amortize rapidly. When the simulator permits unrestricted exploratory probing over underlying feature coordinates, direct online controls can outpace archive transfer; Theorem~\ref{thm:crossover}'s analytical unrestricted bracket $[27, 220]$ guarantees archive dominance strictly at full inheritance ($\rho = 1$), whereas at $\rho = 0.9$ the unrestricted analytical lower bounds at $H = 220$ and $H = 256$ remain below $r_A(0.9)$ and do not certify an unrestricted transfer win.`

**Revision**  `Benchmark the archive against the strongest feasible direct policy, including exploratory probes whenever the simulator allows them. The unrestricted crossing bracket in Theorem~\ref{thm:crossover} assumes full inheritance.`

*Avoid a general claim of rapid payback. Preserve the lower bounds once in Section 3.*

**E325 · L687**  
**Source**  `How complex is the menu's variance structure ($L$) relative to online budget ($B_t$)?`

**Revision**  `How many variance groups must the direct policy search with its available calls?`

*The comparator may have $C_H>B_t$ under advance access.*

**E326 · L687**  
**Source**  `When candidate actions cluster into only a few variance groups ($L = 2$, Theorem~\ref{thm:crossover}(c); or $L = 8$ at $H \le 64$ with $M = 48$ in Study~3, noting that at $M = 12, H = 64$ the $L = 8$ cells are unresolved), direct online screening identifies the low-variance group without paying offline acquisition costs. Archives earn their cost only when the number of distinct variance groups is large relative to $B_t$ and the shared support persists across deployments ($\rho$ above the empirical cutoff).`

**Revision**  `With two groups and a fresh fair sign, the archive has no incremental value at equal online budgets. With eight groups and 48 source tasks, it lost at all tested horizons through 64. With 12 source tasks and 64 deployments the eight-group comparison remained unresolved. Estimate both the number of groups and the persistence of the shared support before extrapolating these results.`

*No universal necessary condition for value follows from these sampled settings.*

**E327 · L688**  
**Source**  `Are offline calls transferable to target menus, or does offline capacity expire?`

**Revision**  `Can the buyer spend unused archive calls on the target menu?`

*Ask about the actual opportunity cost.*

**E328 · L688**  
**Source**  `Under advance menu access, archive calls carry an explicit opportunity cost $C_H = B_t + \lfloor A_{\mathrm{off}}/H \rfloor$, so single-use ($H = 1$) or low-reuse settings favor direct simulation (Theorem~\ref{thm:crossover}(a)).`

**Revision**  `With advance access, a direct policy has $C_H=B_t+\lfloor A_{\mathrm{off}}/H\rfloor$ calls. The opportunity cost of the archive is the reduction in direct regret $D_K(B_t)-D_K(C_H)$. The one-use example favors direct simulation (Theorem~\ref{thm:crossover}(a)).`

*A call budget and the value of discarded calls have different units. One example is not a universal low-reuse law.*

**E329 · L688**  
**Source**  `Under delayed menu access---for example, idle cluster capacity available overnight before morning schedules arrive---direct online budgets remain capped at $B_t$, so any positive per-use gain $G > 0$ guarantees eventual payback (yielding strict payback of $[3, 3]$ deployments against named controls and $[3, 4]$ analytically at Study~3's primary point $(M, L, \rho) = (48, 128, 0.9)$ when $p_{\mathrm{off}} A_{\mathrm{off}} = \Delta$).`

**Revision**  `If overnight capacity expires before morning schedules arrive, direct simulation has only $B_t$ calls. For $G>0$, the archive yields a strict net gain once $HG>p_{\mathrm{off}}A_{\mathrm{off}}$. In the delayed example in Table~\ref{tab:ec_study3_delayed} with $\rho=0.9$, 48 tasks, and 128 groups, this takes three uses against tested policies and three to four against the menu frontier when the price is $\Delta$.`

*Distinguish the delayed illustration from the primary advance-access comparison. State the actionable inequality.*

**E330 · L689**  
**Source**  `Does simulator speed outstrip surrogate overhead and off-menu dilution?`

**Revision**  `How much direct simulation fits in the time needed to fit the surrogate?`

*Time and off-menu shares are different quantities.*

**E331 · L689**  
**Source**  `Study~2 illustrates the operational flip side: on \textsc{MMLIB100}, the planned fixed-call Primary Archive Transfer allocation places $85.7\%$ of fitting calls ($66.7\%$ of all online calls) off-menu at $r_t = 4$, while in the separate matched wall-clock benchmark compiled C99 direct racing executes roughly $50{,}505$ menu draws per second ($750{,}909$ calls within the $14.879\,\mathrm{s}$ cap) against Wall-Clock Transfer, which averages $5.383\,\mathrm{s}$ in surrogate matrix setup and records $17.41\%$ timeout fallbacks. On this fast-simulator benchmark, direct racing outperforms paid archive transfer even when archive calls are treated as sunk.`

**Revision**  `Compare policies under both call and time limits. In Study~2, two thirds of the online calls in the fixed-budget design went outside the decision menu. In the separate timed comparison, fitting overhead left the transfer rule vulnerable to timeouts. Racing also achieved lower mean loss when historical calls were free to reuse.`

*Retain exact counts in Section 7. Separate the two benchmarks without implying that one diagnoses the other.*

**E332 · L689**  
**Source**  `When archive acquisition \emph{is} justified under positive signal ($b > 0$) on admissible integer grids, buyers should match replication depth to both scale uncertainty and design control: use scale-invariant within-task proportions under unknown task scales, avoid over-deep archives under random designs (Theorems~\ref{thm:weak_inv} and~\ref{thm:fixed_signal}), adjust shallower under heavy-tailed replicates via the moment-score heuristic (Lemma~\ref{lem:nongaussian}), and shift deeper only when deliberate orthogonal balanced designs are feasible (Remark~\ref{rem:aliasing}) or when fixed-depth performance is conditioned on a realized typical design (Corollary~\ref{cor:cond_design}).`

**Revision**  `For an archive with unknown scales, variance proportions offer a design criterion under fair signs. Compare feasible depths using the appropriate signal regime. Higher kurtosis favors lower asymptotic depths for the statistic in Lemma~\ref{lem:nongaussian}. The fixed-pair and conditional results do not select a depth for an arbitrary realized design.`

*Move outside the fourth item. A fixed-depth conditional rate does not justify a growing-depth prescription, and kurtosis does not directly optimize CVaR.*

#### §8.2 · Limitations and conclusion

**E333 · L692**  
**Source**  `Scope Boundaries and Directions for Future Research`

**Revision**  `Limits and Extensions`

*Remove redundant nouns.*

**E334 · L694**  
**Source**  `Several clear modeling boundaries delimit our conclusions and open promising avenues for future research. First, our acquisition bounds assume independent probe innovations, fresh fair target polarities, and \emph{no cross-deployment pooling of online target histories}; allowing direct policies to accumulate and share online histories across sequential deployments would tighten the direct frontier $D_K$ dynamically over $H$.`

**Revision**  `The acquisition results assume independent probe innovations, fresh fair target signs, and no sharing of online histories between deployments. A direct policy that retains those histories could learn the support as deployments accumulate and reduce the value of a purchased archive.`

*Retaining observations can help but need not strictly improve performance.*

**E335 · L694**  
**Source**  `Second, our theoretical replication laws treat equal per-site depths over binary Walsh dictionaries, whereas adaptive multi-stage archive designs, non-binary continuous interaction kernels, and heterogeneous replicate distributions merit further analysis.`

**Revision**  `Our replication results concern equal depths and binary Walsh dictionaries. Adaptive replication, continuous features, and site-specific noise laws require separate analysis.`

*Keep assumptions and extensions together.*

**E336 · L694**  
**Source**  `Third, Study~2 permanently closed confirmation evaluation on \textsc{MMLIB100} following development failure, and all three studies intentionally keep their distinct outcome scales separate; extending empirical acquisition frontiers to slow, genuinely expensive discrete-event simulators (where single replications require seconds or minutes) is an important next step.`

**Revision**  `Study~2 ended after development. A useful test of the timing argument would compare both policies on a discrete-event simulator requiring seconds or minutes per replication.`

*Remove duplicated governance and distinct-metric reminders. Preserve the proposed test.*

**E337 · L696**  
**Source**  `Finally, this paper fixes a structural prior family---orthogonal Walsh variance supports under sign and scale uncertainty---and develops the statistical replication design and economic pricing apparatus needed to evaluate when such an archive earns its cost. A compelling open frontier lies one level above: designing automated outer loops that propose candidate structural meta-priors (spanning monotonicity, convexity, symmetry groups, regime thresholds, and tail families), subject each candidate hypothesis to adversarial falsification and direct-simulation economic gates of the kind derived here, and recursively refine surviving structural hypotheses while rigorously guarding against adaptive post-selection leakage across held-out tasks.`

**Revision**  `We fixed the family of variance interactions in advance. If analysts choose a structural model from candidate restrictions such as monotonicity, convexity, symmetry, thresholds, or tail behavior, they should evaluate the chosen model on fresh tasks against direct simulation at the same cost.`

*A broad proposal for recursive model invention changes the subject. Keep one sentence on selection or conclude with the purchase criterion.*

#### Acknowledgments

**E338 · L702**  
**Source**  `Generative AI tools assisted with numerical verification scripts and manuscript editing. The authors independently verified all analytical proofs, experimental code, and reported figures and bear sole responsibility for the work.`

**Revision**  `The authors used generative AI to help write numerical verification scripts and edit the manuscript. The authors independently checked the proofs, experimental code, and reported figures and take full responsibility for the work.`

*Preserve this disclosure and the authors’ responsibility. Do not add tasks, tools, or checks that did not occur.*

#### Data and Code Availability

**E339 · L705**  
**Source**  `All analytical verification routines, synthetic and scheduling experiment generators, pre-registered protocols, and deterministic figure and table scripts are provided in the anonymous online replication supplement accompanying this manuscript.`

**Revision**  `The anonymous replication supplement contains the analytical verification routines, generators for the synthetic and scheduling experiments, preregistered protocols, and deterministic scripts for the figures and tables.`

*Use a direct inventory and confirm the supplement contains each item before submission.*

### EC.1

#### EC.1 · Walsh lemma

**E340 · L719**  
**Source**  `Throughout the Electronic Companion, all logarithms are natural, Gamma distributions are parameterized by shape and rate, and symbols follow the main text. We begin with the elementary pairwise independence property of random Walsh rows used throughout Sections~\ref{sec:acquisition}--\ref{sec:stat_boundaries}.`

**Revision**  `We use natural logarithms and parameterize Gamma laws by shape and rate. The proofs of the results in Sections~\ref{sec:acquisition}--\ref{sec:stat_boundaries} use the following pairwise independence property.`

*Remove the generic notation assurance and identify the lemma's role.*

**E341 · L721**  
**Source**  `Row Independence of Distinct Walsh Columns`

**Revision**  `Pairwise Independence of Walsh Characters on a Uniform Row`

*The lemma concerns two characters evaluated on one row. Independence across rows is a design assumption.*

**E342 · L730**  
**Source**  `Applying this independently across rows $X_{s1},\dots,X_{sn}$ establishes that any two distinct candidate columns $v, w \in \{-1,1\}^n$ are independent Rademacher vectors. Joint independence across the entire dictionary is neither required nor assumed.`

**Revision**  `With independent rows $X_{s1},\dots,X_{sn}$, the columns indexed by distinct supports are independent Rademacher vectors in pairs. The full dictionary need not be jointly independent.`

*Distinct supports can produce identical realized columns. The distinction matters for aliasing.*

#### EC.1 · Invariant likelihood

**E343 · L736**  
**Source**  `For a single Gaussian source task with $n$ sites, equal depth $r \ge 2$, shape $a = (r-1)/2$, total shape $T = na$, and sample variances $Y_i = S_i^2 = \nu_i R_i$ ($R_i \sim \mathrm{Gamma}(a, a)$, obtained by an orthogonal rotation with first row $\mathbf{1}^\top / \sqrt{r}$ that eliminates $\mu_{si}$), write $Y_i = l p_i$ on the positive orthant where $l = S_{\mathrm{tot}} = \sum_{i=1}^n Y_i$ and $p_n = 1 - \sum_{i<n} p_i$.`

**Revision**  `Consider one Gaussian source task with $n$ sites and $r\ge2$ replicates per site. Set $a=(r-1)/2$ and $T=na$. An orthogonal rotation with first row $\mathbf{1}^\top/\sqrt r$ isolates the sample mean. The residuals give $Y_i=S_i^2=\nu_iR_i$ with independent $R_i\sim\mathrm{Gamma}(a,a)$. Write $Y_i=l p_i$, where $l=S_{\mathrm{tot}}=\sum_i Y_i$ and $p_n=1-\sum_{i<n}p_i$.`

*Separate the distributional argument from the change of variables.*

**E344 · L738**  
**Source**  `Factoring $l$ from each proportion column in the Jacobian leaves columns $e_i - e_n$ ($i < n$) and $p$, whose determinant has modulus $\sum_i p_i = 1$; hence the Jacobian modulus is $l^{n-1}$.`

**Revision**  `Factoring $l$ from each of the $n-1$ proportion columns leaves $e_i-e_n$ for $i<n$ and a final column $p$. The remaining determinant has absolute value $\sum_i p_i=1$, so the absolute Jacobian determinant is $l^{n-1}$.`

*Name the determinant and count its factors.*

**E345 · L742**  
**Source**  `Integrating $l > 0$ yields $\Gamma(T) m^{-T}$, showing $S_{\mathrm{tot}} \mid (p, X, \epsilon) \sim \mathrm{Gamma}(T, m)$ and marginal null ($b = 0$) law $p \sim \mathrm{Dirichlet}(a,\dots,a)$ \citep[eqs.~(2.4)--(2.6)]{chow2022}.`

**Revision**  `The integral of $l^{T-1}e^{-ml}$ over $l>0$ is $\Gamma(T)m^{-T}$. Hence $S_{\mathrm{tot}}\mid(p,X,\epsilon)\sim\mathrm{Gamma}(T,m)$. Under the null $b=0$, $p\sim\mathrm{Dirichlet}(a,\dots,a)$ \citep[eqs.~(2.4)--(2.6)]{chow2022}.`

*Specify the integral and identify which distribution requires the null.*

#### EC.1 · Theorems 3–4

**E346 · L751**  
**Source**  `In either experiment, let $L_v = (L_{v,+} + L_{v,-})/2$ and $G_v = \sqrt{L_v}$ (taking the square root after mixing the fair polarities).`

**Revision**  `In each experiment we first average the likelihood ratios over the two equally likely signs, $L_v=(L_{v,+}+L_{v,-})/2$, and then set $G_v=\sqrt{L_v}$.`

*Make the order of operations explicit without a parenthetical instruction.*

**E347 · L757**  
**Source**  `Differentiating $G_v = L_v^{1/2}$ produces sums of constants times $G_v$ times products of $L_v^{(j)} / L_v$ of total order $k$, giving squared fourth-derivative envelope`

**Revision**  `Each term of $G_v^{(k)}$ is a constant times $G_v$ times a product of factors $L_v^{(j)}/L_v$ whose derivative orders sum to $k$. Thus the following function bounds $|G_v^{(4)}|^2$`

*Replace a compressed derivation with a precise bound.*

**E348 · L761**  
**Source**  `Because $X_+ \sim \mathrm{Gamma}(T, a)$ and $a(1 - e^{-b_0}) < a$ (fixing, e.g., $b_0 = 1$), this envelope is integrable. Evenness of $L_v$ in $b$ (by fair-sign symmetry), $L_v(0) = 1$, and Taylor's theorem through order three with fourth-derivative envelope establish the $L^2$ expansion in both experiments.`

**Revision**  `Under the null, $X_+\sim\mathrm{Gamma}(T,a)$. The envelope is integrable because $a(1-e^{-b_0})<a$ for any fixed $b_0>0$. Fair signs make $G_v$ even in $b$, with $G_v(0)=1$. Taylor's theorem through order three and the fourth-derivative bound give the stated $L^2$ expansion.`

*Eliminate the arbitrary numerical example and identify the function being expanded.*

**E349 · L764**  
**Source**  `Both signs agree at $b = 0$, and $v_i^2 = 1$ yields`

**Revision**  `The second derivatives $L_+''(0)$ and $L_-''(0)$ agree. Using $v_i^2=1$ gives`

*The first derivatives can have opposite signs at zero.*

**E350 · L785**  
**Source**  `Global localization and unique limiting depth ratio.`

**Revision**  `Bounds and limit for the optimal depth ratio.`

*State what the argument determines.*

**E351 · L786**  
**Source**  `Evaluating at the feasible competitor $r_0 = \sqrt{2B/3}$ (large $B$)`

**Revision**  `For large $B$, evaluating both continuous objectives at $r_0=\sqrt{2B/3}$`

*Distinguish a feasible point of the relaxation from a divisor of the budget.*

**E352 · L794**  
**Source**  `On an admissible integer divisor grid $\cR_B \subseteq \{r \in \N : r \mid B,\, 2 \le r \le B/2\}$ admitting a competitor $\tilde{r}_B/\sqrt{B} \to c_j$, substituting $\tilde{r}_B$ into the localization bound and expansion forces every grid maximizer to satisfy $r^\star/\sqrt{B} \to c_j$; at fixed $B$ on a finite grid, a positive gap in $F$ dominates $O_B(b^6)$ as $b \downarrow 0$.`

**Revision**  `Suppose $\cR_B\subseteq\{r\in\N:r\mid B,\,2\le r\le B/2\}$ contains a sequence $\tilde r_B$ with $\tilde r_B/\sqrt B\to c_j$. The same bound and expansion at $\tilde r_B$ imply $r^\star/\sqrt B\to c_j$ for every grid maximizer. At fixed $B$, a positive difference in $F$ contributes at order $b^4$ and hence dominates the $O_B(b^6)$ remainder for sufficiently small $b>0$.`

*Separate the grid approximation from the small-signal comparison.*

**E353 · L794**  
**Source**  `to which the quartic allocation does not apply.`

**Revision**  `so a nonzero sign bias changes the leading design criterion.`

*Explain why the allocation changes.*

#### EC.1 · Remark 1

**E354 · L805**  
**Source**  `Balance annihilates $k = 1$; $v_i^2 = w_i^2 = 1$ makes the quadratic term`

**Revision**  `Balance removes the linear term. Since $v_i^2=w_i^2=1$, the quadratic term is`

*Use a direct explanation of the expansion.*

**E355 · L809**  
**Source**  `At $|\gamma_{\mathrm{col}}| = 1$, the mixtures coincide identically.`

**Revision**  `When $|\gamma_{\mathrm{col}}|=1$, the two columns agree up to sign and have the same mixture law.`

*Explain why aliasing destroys discrimination.*

#### EC.1 · Theorem 5

**E356 · L822**  
**Source**  `Fix two distinct supports and fixed polarities`

**Revision**  `Fix two distinct supports and let the respective polarities be`

*Remove the repeated modifier. The signs need not be distinct.*

**E357 · L822**  
**Source**  `so averaging the product of square-root densities over the observed row factors pointwise and gives shifted row affinity`

**Revision**  `so the expectation of the product of the two square-root densities factors at each $x$. The resulting row affinity is`

*Clarify the operation that factors.*

**E358 · L828**  
**Source**  `Writing $d_v = \sum_i p_i e^{-\epsilon b v_i}$, $d_w = \sum_i p_i e^{-\epsilon' b w_i}$, and $\delta = \log(d_w / d_v)$, both sums lie in $[e^{-b}, e^b]$, so $|\delta| \le 2b$. Factoring the conditional Gamma totals (rates $a d_v$ and $a e^{-z} d_w$, shape $T$) and applying~\eqref{eq:ec_gamma_aff} conditionally yields`

**Revision**  `Let $s_v=\sum_i p_i e^{-\epsilon b v_i}$, $s_w=\sum_i p_i e^{-\epsilon' b w_i}$, and $\delta=\log(s_w/s_v)$. Both sums lie in $[e^{-b},e^b]$, so $|\delta|\le2b$. The conditional totals have Gamma laws with shape $T$ and rates $as_v$ and $ae^{-z}s_w$. Applying~\eqref{eq:ec_gamma_aff} to these laws gives`

*Reserve $d_v$ for $p^\top v$ in the weak-signal proof.*

**E359 · L832**  
**Source**  `Because $(\log\cosh x)'' = \sech^2 x \le 1$ with value and derivative zero at $0$, $\log\cosh x \le x^2 / 2$,`

**Revision**  `The function $f(x)=\log\cosh x$ satisfies $f(0)=f'(0)=0$ and $f''(x)=\sech^2 x\le1$. Thus $f(x)\le x^2/2$,`

*The second derivative is one at zero. The original modifier can attach to the wrong function.*

**E360 · L836**  
**Source**  `Under uniform prior, MAP error given hypothesis $i$ satisfies $p_i \mathbf{1}\{p_j \ge p_i\} \le \sqrt{p_i p_j}$; summing over the $D - 1$ rivals gives`

**Revision**  `Let $p_i$ denote the joint density under hypothesis $i$. With a uniform prior, a MAP error under $i$ requires $p_j\ge p_i$ for some $j\ne i$. Integrating $p_i\mathbf{1}\{p_j\ge p_i\}\le\sqrt{p_i p_j}$ and summing over the $D-1$ alternatives gives`

*Distinguish a pointwise density inequality from an error probability.*

**E361 · L839**  
**Source**  `Reveal scales and realized polarities (which cannot increase minimum Bayes error). Condition on these revealed variables and rescale to unit baseline; every pair of supports has independent rows with row affinity $A_0$.`

**Revision**  `Revealing scales and polarities can only reduce the minimum Bayes error. Conditional on these variables, rescale to unit baseline. Rows are independent, and their affinity is $A_0$ for every pair of supports.`

*Use the direction of the information inequality to motivate the argument.*

**E362 · L843**  
**Source**  `Pairing indices $k$ and $D + 2 - k$ in $\sum_{i < j} \min(p_i, p_j) = \sum_{k=2}^D (k - 1) p_{(k)}$ shows that weights minus $D/2$ are opposite with the nonpositive weight on the larger density, proving`

**Revision**  `In $\sum_{i<j}\min(p_i,p_j)=\sum_{k=2}^D(k-1)p_{(k)}$, the weights on indices $k$ and $D+2-k$ deviate from $D/2$ by equal amounts in opposite directions. The larger density receives the smaller weight, so`

*Explain the ordering argument.*

**E363 · L850**  
**Source**  `Certified endpoint bracketing of $N(k(r-1))$ via degree-20 Taylor bounds yields`

**Revision**  `Degree-20 Taylor bounds give opposite signs for $N(k(r-1))$ at the endpoints of each interval below. Thus`

*Replace a verification label with the actual root argument.*

**E364 · L850**  
**Source**  `(integer $16$, $g_{0.25}(r^\star) = 0.0068297591$)`

**Revision**  `(integer optimum $16$, continuous peak $g_{0.25}(r^\star)\approx0.0068297591$)`

*Distinguish the integer solution from the rounded continuous peak.*

**E365 · L850**  
**Source**  `(integer $10$, $g_{0.40}(r^\star) = 0.0160103917$)`

**Revision**  `(integer optimum $10$, continuous peak $g_{0.40}(r^\star)\approx0.0160103917$)`

*Use the same distinction for the second optimum.*

**E366 · L853**  
**Source**  `sandwiching the pairwise affinity between`

**Revision**  `which places the pairwise affinity between`

*Use literal language for the bound.*

#### EC.1 · Corollary 1

**E367 · L858**  
**Source**  `By Lemma~\ref{lem:row_indep} and the strong law of large numbers, on a single probability-one design event $X$, for every task, distinct pair $(v, w)$, and fixed $(\epsilon, \epsilon') \in \{-1,1\}^2$, all four joint sign configurations $(\epsilon v_i, \epsilon' w_i)$ have empirical frequency $1/4 + o(1)$ (giving $n/2 + o(n)$ mismatches per task, $n/4 + o(n)$ of each orientation). Condition on this design $X$.`

**Revision**  `By Lemma~\ref{lem:row_indep} and the strong law, each of the four values of $(\epsilon v_i,\epsilon' w_i)$ has empirical frequency $1/4+o(1)$ almost surely. There are finitely many tasks, support pairs, and sign pairs, so this holds simultaneously. Fix any such design $X$. Each task has $n/2+o(n)$ mismatches, with $n/4+o(n)$ in each orientation.`

*Explain the simultaneous conditioning without an overloaded opening.*

**E368 · L860**  
**Source**  `Applying the geometric-mean overlap inequality and ordering lemma from Theorem~\ref{thm:fixed_signal}`

**Revision**  `Applying the overlap and ordering inequalities in the proof of Theorem~\ref{thm:fixed_signal}(a)`

*The ordering step is an argument within the proof, not a separately labeled lemma.*

**E369 · L866**  
**Source**  `For known scale ($z = 0$) or scale-invariant integration over $I = [-2b - T^{-1/2}, 2b + T^{-1/2}]$ (noting $|\delta| \le 2b$ pointwise on the simplex),`

**Revision**  `At known scale, use $A_{n,X}(0)$. For the invariant experiment, $|\delta|\le 2b$ throughout the simplex, so integration over $I=[-2b-T^{-1/2},2b+T^{-1/2}]$ gives`

*The display covers the invariant case only.*

**E370 · L870**  
**Source**  `choosing any rate $c$ strictly between them shows $\Prob_X\{P_e(X) > e^{-Mnrc}\} \to 0$, proving that rare poor designs dominate $\E_X P_e(X)$.`

**Revision**  `choose $c$ strictly between the two rates. Then $E_n=\{P_e(X)>e^{-Mnrc}\}$ satisfies $\Prob_X(E_n)\to0$, while $\E_X[P_e(X)\mathbf{1}_{E_n^c}]\le e^{-Mnrc}=o(\E_X P_e(X))$ by Theorem~\ref{thm:fixed_signal}.`

*Show the relative contribution to mean error. A small probability alone does not establish dominance.*

### EC.2

#### EC.2 · Theorem 1

**E371 · L877**  
**Source**  `Because the archive distribution and conditional policy action kernel coincide across the two worlds, factoring the path densities sequentially and integrating out the final observation and action multiplies the preceding path affinity by $d_b$ at each of the $N$ steps (and extra independent estimator randomization preserves affinity).`

**Revision**  `The two worlds have the same archive law and use the same rule for selecting the next action given the history. Integrating out the last observation and action therefore multiplies the affinity of the preceding history by $d_b$. This recursion holds for all $N$ steps and is unchanged by independent randomization of the estimator.`

*Make the adaptive argument readable and distinguish the observation law from the action rule.*

**E372 · L879**  
**Source**  `the high-to-low variance ratio equals $e^{2b}$ times an $F_{k,k}$ random variable`

**Revision**  `the ratio of the two sample variances, with the higher population variance in the numerator, has law $e^{2b}Z$ for $Z\sim F(k,k)$`

*The population ratio is deterministic. Reserve $F_{k,k}$ for the CDF.*

**E373 · L881**  
**Source**  `For any nonzero frozen vector`

**Revision**  `For any fixed nonzero vector`

*Use the usual mathematical term.*

#### EC.2 · Proposition 1

**E374 · L886**  
**Source**  `For nested direct policy classes (ignoring extra calls),`

**Revision**  `A direct policy can ignore additional calls. Thus`

*Explain why the risk is monotone.*

**E375 · L888**  
**Source**  `giving the exact three-regime partition in $H$.`

**Revision**  `which gives the three ranges of $H$ in the proposition.`

*Drop the promotional modifier.*

**E376 · L890**  
**Source**  `yielding per-deployment decision gain`

**Revision**  `so the expected gain per deployment is`

*Specify that the comparison is in expectation.*

**E377 · L892**  
**Source**  `Negating observations from Action~2 renders every call conditionally $N(\theta\Delta/2, s_0^2)$ even under adaptive sampling, so optimal sign classification achieves error`

**Revision**  `Reverse the sign of each observation from action~2. Conditional on $\theta$, the transformed observations are iid $N(\theta\Delta/2,s_0^2)$ even if actions are chosen adaptively. The sign of their sum has Bayes error`

*Identify the actual decision rule.*

#### EC.2 · Theorem 2

**E378 · L897**  
**Source**  `With $K = D = 128$ disjoint Walsh pairs in $d = 256$, $b = 0.4$, $M = 48$, $B_s = 256$, $r_s = 8$, $n = 32$, $a = 7/2$, $T = 112$, $A_{\mathrm{off}} = 12{,}288$, and $B_t = 32$, note that for $Y \sim N(0, \nu)$, $\CVaR_{0.95}(Y) = \sqrt{\nu}\,\phi(\Phi^{-1}(0.95))/0.05$, giving the exact gap $\Delta$ in~\eqref{eq:cvar_gap} and making gap-normalized regret equal to the probability of deploying a high-variance action.`

**Revision**  `Use the design in Section~\ref{sec:theorem3}. The $n=32$ sites and $r_s=8$ replicates per site give $a=7/2$ and $T=112$. For $Y\sim N(0,\nu)$, $\CVaR_{0.95}(Y)=\sqrt{\nu}\,\phi(\Phi^{-1}(0.95))/0.05$. Thus~\eqref{eq:cvar_gap} gives the loss gap $\Delta$, and expected regret divided by $\Delta$ is the probability of choosing a high-variance action.`

*Replace the parameter list with a cross-reference and retain the derived constants.*

**E379 · L900**  
**Source**  `(For the fourfold cheaper witness $M = 12$, $A_{\mathrm{off}} = 3{,}072$, $C_{64} = 80$, $P_g \le 127(K_T A_0^n)^{12} < 7.56 \times 10^{-4}$, giving $r_A(1) \le 0.066574$.)`

**Revision**  `With $M=12$ the archive costs $3{,}072$ calls and $C_{64}=80$. The same calculation gives $P_g\le127(K_T A_0^n)^{12}<7.56\times10^{-4}$ and $r_A(1)\le0.066574$.`

*Give the lower-cost design a proper sentence and eliminate “witness.”*

**E380 · L903**  
**Source**  `Reveal $J'$ to transfer. Knowing $g^\star$, returning $g^\star$ declares $\sigma = +1$ and returning any other group declares $\sigma = -1$, so error equals positive regret.`

**Revision**  `Give the archive policy the target pair $J'$. Its choice then defines a sign test that declares $\sigma=+1$ if it selects group $g^\star$ and $\sigma=-1$ otherwise. A test error occurs exactly when the chosen action has positive regret.`

*Identify the policy and distinguish an event from a numerical loss.*

**E381 · L907**  
**Source**  `Direct receives $C_1 = 12{,}320$ calls: spending $96$ calls per action (leaving $32$ unused) and choosing the smallest sample variance incurs error`

**Revision**  `The direct rule has $C_1=12{,}320$ calls. It uses $96$ per action, leaves $32$ unused, and selects the action with the smallest sample variance. Its error probability is`

*Replace engineering shorthand and separate allocation from the bound.*

**E382 · L907**  
**Source**  `For odd $k$, both $F_{k,k}(e^{-2b})$ values are verified deterministically via the $\mathrm{Beta}(k/2, k/2)$ substitution $x = (1 - \sin\theta)/2$:`

**Revision**  `For odd $k$, substituting $x=(1-\sin\theta)/2$ in the $\mathrm{Beta}(k/2,k/2)$ integral gives`

*State the calculation directly.*

**E383 · L909**  
**Source**  `Multi-use archive dominance and brackets`

**Revision**  `Bounds on the first profitable reuse horizon`

*Name what the intervals bound.*

**E384 · L910**  
**Source**  `Condition on $\sigma = +1$ (revealed to direct), so`

**Revision**  `Tell the direct policy that $\sigma=+1$. Conditional on this event,`

*Specify the information provided to the decision maker.*

**E385 · L912**  
**Source**  `Reveal $\sigma = +1$, and let $p_+$ denote the policy's conditional error probability given $\sigma = +1$.`

**Revision**  `Again give the direct policy the sign, and write $p_+$ for its error probability conditional on $\sigma=+1$.`

*Eliminate the duplicated condition.*

**E386 · L914**  
**Source**  `Issue $C$ iid uniform cube probes, decode $(J', \sigma)$ by MAP over $2D = 256$ signed hypotheses, and deploy any optimal action for the decoded pair.`

**Revision**  `The direct policy samples $C$ points independently and uniformly from the hypercube, estimates $(J',\sigma)$ by MAP over $2D=256$ possibilities, and chooses an optimal action for that estimate.`

*Replace an implementation instruction with a policy description.*

**E387 · L916**  
**Source**  `\emph{Partial-inheritance cutoffs and delayed payback:} Defining $a_0(L) = e + (\frac{1}{2} - e)\frac{L - 2}{L}$ and rewriting~\eqref{eq:transfer_exact} as $r_A(\rho) = a_0(L) - s\rho$ with $a_0(128) \approx 0.4932226332$ and $s = (\frac{1}{2} - e)\frac{126}{127}(\frac{127}{128} - P_g) > 0$, transfer beats direct risk $d$ iff $\rho > (a_0 - d)/s$ (optimistic point crossing cutoffs evaluate at $P_g = 0$).`

**Revision**  `\emph{Partial inheritance and delayed payback.} Equation~\eqref{eq:transfer_exact} gives $r_A(\rho)=a_0(L)-s_L\rho$, where $a_0(L)=e+(\frac12-e)(L-2)/L$ and $s_L=(\frac12-e)(L-2)(1-1/L-P_g)/(L-1)$. At $L=2$ the slope is zero. At $L=128$, $a_0(128)\approx0.4932226332$ and $s_{128}>0$. Transfer improves on normalized direct risk $d$ if and only if $\rho>(a_0(128)-d)/s_{128}$. The reported point estimates use $P_g=0$.`

*The original slope silently specializes to 128 groups. The two-group slope is zero.*

**E388 · L916**  
**Source**  `yields four-use normalized net value at least $4[0.37109375 - r_A(1)] - 1 \ge 0.21938$ (i.e., at least $0.21938\,\Delta$ in raw CVaR units).`

**Revision**  `gives a net benefit over four deployments of at least $\Delta\{4[0.37109375-r_A(1)]-1\}\ge0.21938\,\Delta$, using $e<0.06624853$ and the bound on $P_g$.`

*The coarser displayed bound $r_A(1)\le0.066249$ alone gives $0.219379$. Identify the precision used.*

**E389 · L918**  
**Source**  `Matched two-group falsifier`

**Revision**  `Zero value with two groups`

*A theorem establishes equivalence. “Falsifier” suggests an empirical test.*

**E390 · L919**  
**Source**  `A direct menu rule can simulate an independent scale-invariant archive internally and run any archive-assisted menu rule, matching conditional action and response kernels inductively.`

**Revision**  `A direct menu policy can generate an independent invariant archive from its marginal law and use it to follow any archive policy restricted to the menu. Induction on the number of calls gives the same joint law of actions and observations.`

*Describe the simulation argument in statistical language.*

**E391 · L919**  
**Source**  `The returned log-variance $b U \chi_{\widetilde{J}'}(x)\chi_{\widetilde{J}'}(x_1)$ reproduces the exact cube law`

**Revision**  `The resulting observation has log-variance $b U \chi_{\widetilde{J}'}(x)\chi_{\widetilde{J}'}(x_1)$ and hence the required Gaussian law`

*The simulator returns an observation. Its variance is a distributional parameter.*

### EC.3

#### EC.3 · Lemma 1

**E392 · L923**  
**Source**  `Rational Moment Verification`

**Revision**  `Exact Calculation of Moment Scores`

*Describe the calculation in Table 1.*

**E393 · L931**  
**Source**  `The fourth moment of the first sum retains only fourfold coincidences and index pairs, giving $O(r^2)$.`

**Revision**  `Only terms with four equal indices or two equal pairs contribute to the fourth moment of the first sum, so it is $O(r^2)$.`

*Explain the index counting without shorthand.*

**E394 · L933**  
**Source**  `Exact U-statistic moments.`

**Revision**  `Mean and null variance of $U_s$.`

*The global centering matrix makes a second-order U-statistic interpretation unclear.*

**E395 · L934**  
**Source**  `Only index pairs $\{k, l\} = \{i, j\}$ with both linear terms survive because any missing sign has mean zero; independence gives`

**Revision**  `Only $\{k,l\}=\{i,j\}$ and the product of the two linear terms contribute. Every other term contains a sign to an odd power. Independence gives`

*Identify why the other terms vanish.*

**E396 · L940**  
**Source**  `Normalization and global localization.`

**Revision**  `Normalization and bounds on the maximizing depth.`

*Identify the purpose of the bounds.*

**E397 · L941**  
**Source**  `On any compact interval $r = c\sqrt{B}$,`

**Revision**  `For $r=c\sqrt B$ with $c$ in a compact subinterval of $(0,\infty)$,`

*It is the ratio $c$ that remains in a compact interval.*

**E398 · L945**  
**Source**  `Using a feasible competitor approaching $c_0 = \sqrt{4/[3(\kappa - 1)]}$`

**Revision**  `Evaluating the score at a feasible depth with $r/\sqrt B\to c_0=\sqrt{4/[3(\kappa-1)]}$`

*Specify the normalization of the comparison depth.*

#### EC.3 · Moment calculations

**E399 · L949**  
**Source**  `Exact rational degree-8 bivariate moment convolution`

**Revision**  `Computing the joint moments through degree eight`

*Move algorithmic detail out of the heading.*

**E400 · L950**  
**Source**  `Writing $S_2 = \sum_{j=1}^r W_j^2$, $S_1 = \sum_{j=1}^r W_j$, and $m_k = \E W^k$, raising the truncated bivariate exponential generating polynomial $\sum_{2i + j \le 8} \frac{m_{2i+j}}{i!\,j!} x^i y^j$ to power $r$ by repeated squaring in exact rational arithmetic (discarding monomials of weighted degree $2i + j > 8$) recovers every exact joint moment $\E[S_2^i S_1^j]$ needed to expand $R = (S_2 - S_1^2/r)/(r - 1)$ through its fourth central moment. Inputting exact even moments $(1, 1, 3, 15, 105)$ (Gaussian) and $(1, 1, 6, 90, 2520)$ (standardized Laplace) with zero odd moments verifies $\E R = 1$, exact $V = \Var(R)$, exact $\gamma_R$, and all rational scores in Table~\ref{tab:lemma4_rational} deterministically.`

**Revision**  `Let $S_2=\sum_j W_j^2$, $S_1=\sum_j W_j$, and $m_k=\E W^k$. The coefficient of $x^iy^j$ in $(\sum_{2u+v\le8}m_{2u+v}x^uy^v/(u!v!))^r$, multiplied by $i!j!$, gives $\E[S_2^iS_1^j]$ for $2i+j\le8$. We use repeated squaring with rational arithmetic and discard terms of weighted degree above eight. These moments determine the first four moments of $R=(S_2-S_1^2/r)/(r-1)$. The even moments from order zero through eight are $(1,1,3,15,105)$ for Gaussian observations and $(1,1,6,90,2520)$ for standardized Laplace observations. All odd moments vanish. Substitution gives $\E R=1$, $V$, $\gamma_R$, and the scores in Table~\ref{tab:lemma4_rational}.`

*Replace repeated claims of exactness with the coefficient rule, including the factorials needed to reproduce the calculation.*

### EC.4

#### EC.4 · Proposition 2

**E401 · L957**  
**Source**  `Strict convexity, Lambert-$W$ equation, and almost-sure limit.`

**Revision**  `Existence and consistency of the empirical root.`

*Name the result. The proof supplies the algebra.*

**E402 · L958**  
**Source**  `the Hessian quadratic form of $\cL$ in direction`

**Revision**  `the Hessian quadratic form of $\cL$ in any nonzero direction`

*Strict positivity excludes the zero direction.*

**E403 · L962**  
**Source**  `where $W$ is the unique positive real Lambert branch and $\Omega(x) = W(e^x)$.`

**Revision**  `where $W$ is the principal real branch of the Lambert function and $\Omega(x)=W(e^x)$.`

*Use standard terminology for the branch on positive arguments.*

**E404 · L962**  
**Source**  `For every rational $\varepsilon > 0$, the strong law at $c_t \pm \varepsilon$ and $\pi_m/m \to 0$ give opposite empirical score signs eventually almost surely; intersecting countably many events proves $c_m \to c_t$ almost surely.`

**Revision**  `Fix rational $\varepsilon>0$. By the strong law and $\pi_m/m\to0$, the empirical scores at $c_t-\varepsilon$ and $c_t+\varepsilon$ eventually have opposite signs almost surely. On the intersection of these countably many probability-one events, $c_m\to c_t$.`

*Make the order of the quantifiers explicit.*

**E405 · L965**  
**Source**  `whose integrable derivative vanishes at $\pm\infty$.`

**Revision**  `which vanishes at both endpoints and has an integrable derivative.`

*Integrating the derivative calls for the density's endpoint values.*

**E406 · L971**  
**Source**  `Globally controlled remainder expansion to $O(t^4)$.`

**Revision**  `A fourth-order bound on the remainder.`

*Describe what is bounded.*

**E407 · L976**  
**Source**  `controlling $\E|\cE| = O(t^4)$ without interchanging an infinite series with expectation.`

**Revision**  `so $\E|\cE|=O(t^4)$ for bounded $c$ in the Gamma case.`

*State the range and model that justify the fifth moment.*

**E408 · L978**  
**Source**  `One-step cubic skew update and finite-sample expected convergence.`

**Revision**  `Cubic skew correction and convergence of expectations.`

*Convergence is an asymptotic assertion.*

**E409 · L979**  
**Source**  `Multiplying the Gaussian density by the signed cubic polynomial $1 + \frac{1}{6}\sum_i w_i (s_i^\top h)^3$ (which integrates to $1$ by oddness) yields additive mean update`

**Revision**  `Weight the Gaussian density by $1+\frac16\sum_iw_i(s_i^\top h)^3$. The resulting signed measure has total mass one because the cubic term is odd. Its first moment is`

*The weighted density integrates to one. The cubic weight itself can be negative and is not Lebesgue integrable.*

**E410 · L985**  
**Source**  `To establish expected convergence ($\E c_m \to c_t$, $\E \Delta_m \to \Delta_t$) in the Gamma model, let $Q_i = R_i e^{\sqrt{t} Z_i}$, $c_p = \alpha_p - \alpha_0$, and let $c_m^0$ be the flat empirical root ($\bar{w} = a$).`

**Revision**  `To prove convergence of expectations under the Gamma model, set $Q_i=R_i e^{\sqrt{t} Z_i}$ and $c_p=\alpha_p-\alpha_0$. Let $c_m^0$ be the unpenalized root, defined by $\bar w=a$.`

*“Flat” is ambiguous between the prior and the score.*

**E411 · L985**  
**Source**  `Writing $S = \sum_i w_i(c_m) \ge \min\{ma, S_m(c_p)\}$, we have`

**Revision**  `Define $S_m(c)=\sum_i w_i(c)$. Since $S_m$ decreases and $c_m$ lies between $c_m^0$ and $c_p$, $S=S_m(c_m)\ge\min\{ma,S_m(c_p)\}$. Consequently`

*Define $S_m$ where it is first used.*

**E412 · L985**  
**Source**  `and double-order cancellation`

**Revision**  `and cancellation of the linear and quadratic terms, giving`

*Name the two canceled terms.*

**E413 · L987**  
**Source**  `Non-Gaussian kurtosis restoration and sixth-moment boundary.`

**Revision**  `How the fourth and sixth moments affect the remaining bias.`

*The correction changes bias. It does not restore kurtosis.*

**E414 · L988**  
**Source**  `forcing $c_{\mathrm{raw}} = (\frac{1}{2} - aV)t + O(t^2)$; because`

**Revision**  `so the scores at $c=\pm Kt$ have opposite signs for any fixed $K>|1/2-aV|$ and small $t>0$. Thus the root is $O(t)$, and substitution gives $c_{\mathrm{raw}}=(\frac12-aV)t+O(t^2)$. Since`

*Justify using a local expansion at the unknown root.*

**E415 · L988**  
**Source**  `multiplying standardized uniform replicates by an independent factor whose square is $1 \pm \sqrt{2/3}$ equally`

**Revision**  `multiplying each standardized uniform replicate by a separate independent positive factor whose square takes the values $1\pm\sqrt{2/3}$ with equal probabilities`

*A common factor shared by all replicates would introduce dependence.*

**E416 · L988**  
**Source**  `while leaving the $O(t^2)$ skew update unchanged.`

**Revision**  `while leaving the coefficient of $t^2$ in the skew update unchanged.`

*Specify the coefficient being compared.*

#### EC.4 · Proposition 3

**E417 · L993**  
**Source**  `Under the Rockafellar--Uryasev representation $\CVaR_\alpha(W) = \inf_{z \in \R}\{z + (1-\alpha)^{-1}\E(W - z)_+\}$ \citep{rockafellar2000} (for discrete laws, left/right derivatives $1 - \Prob(W \ge z)/(1-\alpha)$ and $1 - \Prob(W > z)/(1-\alpha)$ fill the upper $1 - \alpha$ tail mass exactly, including ties), shifting every fold and final log-variance prediction by a common constant $c \in \R$ multiplies every residual by $d = e^{-c/2} > 0$.`

**Revision**  `Use $\CVaR_\alpha(W)=\inf_{z\in\R}\{z+(1-\alpha)^{-1}\E(W-z)_+\}$ \citep{rockafellar2000}. At a minimizing $z$, the left and right derivatives give $\Prob(W>z)\le1-\alpha\le\Prob(W\ge z)$, so a discrete upper tail includes the required fraction of ties. Adding $c\in\R$ to the log-variance predictions in every fold and in the final fit multiplies each standardized residual by $d=e^{-c/2}>0$.`

*Separate the tie convention from the scaling argument.*

**E418 · L995**  
**Source**  `Equalizing the increasing and decreasing branches at $p^\star = 0.1/(d_B + 0.1) \approx 0.02977166$ yields the exact minimax floor`

**Revision**  `The two regrets agree at $p^\star=0.1/(d_B+0.1)\approx0.02977166$. This minimizes their maximum and gives the two-world minimax regret`

*Restrict the equality to the specified pair of distributions.*

### EC.5

#### EC.5 · Opening

**E419 · L999**  
**Source**  `Extended Empirical Ledgers and Verification Protocols (Studies 1--3)`

**Revision**  `Additional Results and Experimental Procedures for Studies 1--3`

*Use the usual terms for results and methods.*

**E420 · L1001**  
**Source**  `Tables~\ref{tab:ec_study3_risks}--\ref{tab:ec_study2_17checks} supply the empirical ledgers underlying Sections~\ref{sec:study3}--\ref{sec:studies12}: the complete ledger of all $29$ stochastic direct risks in Study~3 (totalling $163{,}053{,}568$ simulator calls across $16{,}384$ paired outer draws each), nine selected $H = 4$ rows from Study~3's $240$-row delayed-access ledger ($40$ distinct $(M, L, \rho)$ combinations across $6$ horizons) at $p_{\mathrm{off}} A_{\mathrm{off}} = \Delta$, and the complete $17$-check development gate in Study~2 on \textsc{MMLIB100}.`

**Revision**  `Table~\ref{tab:ec_study3_risks} reports all 29 direct risk estimates in Study~3. Table~\ref{tab:ec_study3_delayed} gives nine delayed-access comparisons at $H=4$. Table~\ref{tab:ec_study2_17checks} reports all 17 prespecified development comparisons in Study~2.`

*Move the sample sizes and grid specifications to the table notes, where they already appear.*

#### Table EC.1 · Caption, heading and note

**E421 · L1007**  
**Source**  `Study 3: Complete Ledger of All 29 Stochastic Direct Risks ($16{,}384$ Paired Outer Draws Each)`

**Revision**  `Study 3. Estimated Error Probabilities for 29 Direct Comparisons Based on $16{,}384$ Paired Draws Each`

*Identify the quantity shown.*

**E422 · L1013**  
**Source**  `Direct Control Policy & Errors & Simulator Calls & Point Estimate`

**Revision**  `Direct policy & Errors & Simulator calls & Estimated risk`

*Trim the labels and clarify the estimate.*

**E423 · L1042**  
**Source**  `IID Hypercube MAP`

**Revision**  `Uniform hypercube probes with Bayes action selection`

*Align with Table 2 and the protocol.*

**E424 · L1043**  
**Source**  `Sign-Balanced Hypercube`

**Revision**  `Greedy sign-balanced probes`

*Align with the revised label in Table 2.*

**E425 · L1047**  
**Source**  `Total charged calls across all 29 stochastic risks equal $163{,}053{,}568$ with zero failed draws. Simultaneous two-sided Hoeffding half-width is $0.014674$ ($\alpha=0.05$), clipped to $[0,1]$ and outward-rounded to six decimals (lower bound down, upper bound up).`

**Revision**  `The 29 comparisons used $163{,}053{,}568$ simulator calls. All draws completed. The simultaneous two-sided 95\% Hoeffding intervals have half-width $\sqrt{\log(2\cdot29/0.05)/(2\cdot16{,}384)}\approx0.01467438$ before truncation to $[0,1]$. We round endpoints outward to six decimal places.`

*The interval is truncated, and the displayed half-width is approximate.*

#### Table EC.2 · Caption, headings and note

**E426 · L1056**  
**Source**  `Study 3: Selected Delayed-Access Per-Use Gains $G$ and Payback Horizons at $H=4$, $p_{\mathrm{off}} A_{\mathrm{off}} = \Delta$ ($C = B_t = 32$; Subset of Full 240-Row Delayed Grid)`

**Revision**  `Study 3. Gains per Deployment, Payback Horizons, and Net Benefits after Four Deployments under Delayed Access`

*Keep the budget and selection details in the note. Only net benefit is evaluated at a fixed horizon.*

**E427 · L1062**  
**Source**  `Analyt.\ $G/\Delta$ & Analyt.\ Payback & Named $G/\Delta$ & Named Payback & Net Val.\ ($H=4$, An.) & Net Val.\ ($H=4$, Nm.)`

**Revision**  `$G^\star/\Delta$ & $H^\star_{\rm pay}$ & $G^{\rm named}/\Delta$ & $H^{\rm named}_{\rm pay}$ & $4G^\star/\Delta-1$ & $4G^{\rm named}/\Delta-1$`

*Use gain notation distinct from the grouping map and the exceptional group.*

**E428 · L1076**  
**Source**  `Nine selected $H=4$ rows from the full 240-row delayed-access ledger (40 $(M, L, \rho)$ combinations $\times$ 6 horizons). Offline capacity expires before independent balanced partition and action-label reveal, capping direct selection at $C = B_t = 32$.`

**Revision**  `We report nine cases at $H=4$ from 40 settings $(M,L,\rho)$ and six horizons. Offline capacity expires before the independent partition and labels are revealed, leaving $C=B_t=32$. Set $G^\star/\Delta=d^\star_{\mathrm{menu}}(32)-r_A(\rho)$ and $G^{\rm named}/\Delta=d^{\rm named}_{\mathrm{menu}}(32)-r_A(\rho)$. The matched test bounds both direct risks above by $a_0(L)$.`

*Name the optimal and finite-policy comparisons and explain the common upper bound.*

**E429 · L1076**  
**Source**  `Strict payback equals $1 + \lfloor p_{\mathrm{off}} A_{\mathrm{off}} / G \rfloor$ when $G > 0$ (and is impossible, denoted $\infty$, whenever $G \le 0$) at $p_{\mathrm{off}} A_{\mathrm{off}} = \Delta$. All displayed brackets are outward-rounded to four decimals. At $L=2$, exact zero archive information value yields $G \le 0$ and $[\infty,\infty]$ payback across all $\rho$ and $H$.`

**Revision**  `At $p_{\mathrm{off}}A_{\mathrm{off}}=\Delta$, strict payback for either gain $G$ occurs at $1+\lfloor\Delta/G\rfloor$ for $G>0$ and never ($\infty$) otherwise. Gain and net-benefit intervals are rounded outward to four decimals. At $L=2$ the matched test has the same risk as the fixed archive policy, so $G^{\rm named}=0$ here and $G^\star\le0$.`

*Separate the zero information value of an optimally used archive from the fixed rule's possible loss.*

#### Table EC.3 · Caption, rows and note

**E430 · L1085**  
**Source**  `Study 2: Complete 17-Check Development Gate on MMLIB100 (30 Classes and 8 DAG Components)`

**Revision**  `Study 2. Prespecified Comparisons on the \textsc{MMLIB100} Development Sample (30 Classes and 8 DAG Components)`

*Use a descriptive caption. Define the decision rule in the note.*

**E431 · L1091**  
**Source**  `Student $U$ & DAG $\Delta$ & DAG $U$ & Boot $U$`

**Revision**  `Class $U_t$ & DAG $\Delta$ & DAG $U_t$ & Class $U_{\rm boot}$`

*Distinguish the grouping unit from the interval method.*

**E432 · L1098**  
**Source**  `Known-Scale Transfer`

**Revision**  `Transfer with depths from the known-scale criterion`

*This row changes the depth schedule from $(8,8,16)$ to $(8,16,16)$. It does not reveal task scales.*

**E433 · L1099**  
**Source**  `Best Constant Depth $(2,8)$`

**Revision**  `Best fixed depth pair on development data $(2,8)$`

*State that it was chosen by mean final CVaR on the development sample, and use this comparison descriptively.*

**E434 · L1107**  
**Source**  `Direct Race (Regime 1)`

**Revision**  `Direct race, $(\zeta,p)=(0.45,0.02)$`

*The regimes are indexed from zero in the evaluation. Give the parameters.*

**E435 · L1108**  
**Source**  `Direct Race (Regime 2)`

**Revision**  `Direct race, $(\zeta,p)=(-0.45,0.075)$`

*These are the second and third regimes in the prose list.*

**E436 · L1109**  
**Source**  `Incremental Cold OAK`

**Revision**  `Target-only OAK, remaining online budget`

*Define the budget even though the comparator uses no historical information.*

**E437 · L1113**  
**Source**  `Differences equal Primary Archive Transfer minus comparator (except ${}^\dagger$Check 14, which uses Wall-Clock Transfer minus Wall-Clock Direct Race under the locked $14.879\,\mathrm{s}$ cap) in units of template minimum nominal makespan (negative favors transfer).`

**Revision**  `Positive differences favor the comparator. We evaluate the primary policy’s quantile from each panel on the other panel and subtract the comparator’s average within-panel CVaR. Equal choices have difference zero. Outcomes are normalized by the minimum nominal makespan in the candidate pool. $\dagger$ Check 14 compares timed transfer with direct racing under the same $14.879\,\mathrm{s}$ cap.`

*Define both forms algebraically in EC.5 as in Part I.*

**E438 · L1113**  
**Source**  `$U$ denotes the one-sided 95\% Student upper limit on conservative class differences ($n=30$ classes; DAG $U$ uses $8$ DAG components; Boot $U$ uses $10{,}000$ paired class bootstrap resamples). Only 3/17 conservative class point differences are negative (IDs 3, 5, 17; four DAG point differences are negative) and 0/17 conservative class Student upper limits clear their margins (Check 17's bootstrap upper limit $-0.00017$ does not alter the Student-margin gate).`

**Revision**  `We compute one-sided 95\% $t$ upper limits $U_t$ from conservative differences for 30 classes or eight DAG components. The bootstrap upper limit $U_{\rm boot}$ uses $10{,}000$ paired class resamples. Class estimates favored transfer in checks 3, 5, and 17, and component estimates favored it in four checks. None of the 17 class $t$ upper limits fell below its margin. In check 17 the bootstrap limit was $-0.00017$, but the prespecified class $t$ limit was $+0.00008$.`

*Do not describe a bootstrap limit as a Student limit. State which quantity determines a pass.*

#### EC.5 · Study protocols and numerical limits

**E439 · L1119**  
**Source**  `Verification and governance notes.`

**Revision**  `Study design and implementation.`

*Replace oversight terminology with a methods heading.*

**E440 · L1120**  
**Source**  `Three protocol details accompany these ledgers:`

**Revision**  `The studies used separate procedures for screening, confirmation, and numerical checks.`

*Prefer deletion under the heading. This is a short alternative if a lead-in is needed.*

**E441 · L1122**  
**Source**  `\emph{Study 1 confirmation structure and mechanism retirement.} All $106$ design cells across $32$ confirmation blocks ($128$ shards) were evaluated on fresh seeds disjoint from exploratory screening.`

**Revision**  `\emph{Study 1. Confirmatory comparisons.} We evaluated 106 design cells in 32 confirmation blocks, divided into 128 computational batches. We used separate random seeds for exploratory screening and confirmation.`

*Separate computational batches from experimental units.*

**E442 · L1122**  
**Source**  `The pre-registered joint materiality gate covered $21$ primary contrasts ($3$ lattice challengers $\times$ $7$ controls, with only the $16$-Mask Lattice determining the formal decision and the other two diagnostic, requiring one-sided $95\%$ upper bounds below $-0.025$ with a $10^{-12}$ guard and Holm $p \le 0.05$, plus five grouped adverse checks and four individual $\rho = 1$ vetoes against Cold-Start OAK at adverse tolerance $+0.025$).`

**Revision**  `The preregistered Holm family included 21 contrasts between three lattice methods and seven controls. Only the 16-Mask Lattice determined the decision. The other two methods were diagnostic. The decision required one-sided 95\% upper bounds below $-0.025$ with a numerical tolerance of $10^{-12}$ and Holm-adjusted $p\le0.05$. Five grouped checks and four individual comparisons with all source tasks contaminated against Cold-Start OAK also had to satisfy the $+0.025$ harm tolerance.`

*Reserve the inheritance symbol for Study 3. The one-sided margin checks and the pointwise paired intervals answer different questions.*

**E443 · L1122**  
**Source**  `Fixed-frequency spectral transfer (DCT and functional PCA) was evaluated as an explicit negative-control diagnostic outside the materiality gate. All outcome quantities in Study~1 (log-variance RMSE and Gaussian $95\%$ VaR regret) remain strictly separated from Studies~2 and~3.`

**Revision**  `We also examined fixed DCT modes and functional principal components in a separate single-task diagnostic without transfer. The diagnostic did not enter the formal comparison. Study~1 reports support recovery, log-variance RMSE and Gaussian 95\% VaR regret.`

*Only the DCT example is quantified in the R1 prose.*

**E444 · L1123**  
**Source**  `\emph{Study 2 custody and confirmation closure.} Pre-outcome DAG deduplication partitioned the $540$ \textsc{MMLIB100} v2.1 templates into $30$ development classes ($150$ templates, $8$ DAG components) and $78$ confirmation classes ($390$ templates, $25$ DAG components) with zero structural overlap. Because $0/17$ development checks cleared their one-sided $95\%$ class Student margins (yielding zero projected joint-power lower bounds under both $78$-class and $25$-component models), confirmation evaluation was permanently terminated; per custody records, no confirmation outcome evaluation or held-out execution was performed.`

**Revision**  `\emph{Study 2. Development and confirmation samples.} Before simulating outcomes, we grouped the 540 \textsc{MMLIB100} v2.1 templates by shared DAGs. Development used 30 classes (150 templates in eight components). We reserved 78 classes (390 templates in 25 disjoint components) for confirmation. None of the 17 one-sided 95\% class $t$ limits met its margin. The lower bound on projected joint power was zero under both the 78-class and 25-component models. Under the stopping rule, we ended the study without running any simulations on the confirmation sample.`

*Retain the disjoint split, failed criteria, power results, and unrun sample. Remove chain-of-custody language.*

**E445 · L1124**  
**Source**  `\emph{Study 3 deterministic arithmetic and numerical-utility scope.} All primary Study~3 intervals, crossing cutoffs, and $240$-row advance / $240$-row delayed decisions were certified in $80$-digit decimal arithmetic with strict outward rounding on fixed parameter grids using mode-separated five-field Philox streams (following an early four-field draft wiring overlap that exposed the first $32$ outcomes for each of the $29$ stochastic risks and all $256$ decoder outcomes per archive size, with zero official-namespace draws evaluated before the single production run).`

**Revision**  `\emph{Study 3. Preliminary results and random streams.} An overlap in the preliminary four-field Philox streams exposed the first 32 outcomes for each of the 29 risk estimates and all 256 decoder outcomes at each archive size. We fixed a new five-field scheme separating simulation modes before drawing any outcomes from the new streams. We used these streams once for the reported experiment. On the fixed grids, we computed all primary intervals, crossing thresholds, and classifications for the 240 advance-access and 240 delayed-access cases in 80-digit decimal arithmetic with outward rounding.`

*Disclose what was seen before the final experiment. Distinguish the stream design from numerical precision.*

**E446 · L1124**  
**Source**  `The auxiliary $256$-draw archive decoder check ($0/256$ errors at both $M = 48$ and $M = 12$ under zero-indexed alternating scales $\lambda_s = \exp[0.5(-1)^s]$) verifies code execution only and supports no tightness claim for Theorem~\ref{thm:fixed_signal}'s analytical bound.`

**Revision**  `With $\lambda_s=\exp[0.5(-1)^s]$ for $s=0,\ldots,M-1$, the decoder made no errors in 256 trials at each of $M=12$ and $M=48$. These trials check the implementation and are too few to assess the sharpness of the bounds in Theorem~\ref{thm:fixed_signal}.`

*Quantify the check without suggesting it validates rare-event accuracy.*

**E447 · L1124**  
**Source**  `Separately, an auxiliary general-purpose analytical utility module accompanying the supplement carries unresolved numerical precision limitations at extreme parameter combinations (such as complement loss for inheritance probabilities close to one under high budgets) and carries no general-purpose numerical certification; all numerical certifications in this manuscript are confined strictly to the fixed-grid Study~3 evaluation routines.`

**Revision**  `Our numerical checks cover the fixed Study~3 grids. The supplement's separate general-purpose routine can lose precision at extreme settings, including complements of inheritance probabilities near one at large budgets. We have no error guarantee for that routine.`

*Keep the unresolved limitation and its scope while removing engineering boilerplate.*

### EC.6

#### EC.6 · Profiling and positioning

**E448 · L1127**  
**Source**  `Componentwise Profiling Identity and Prior-Art Differentiation Matrix`

**Revision**  `Profiling the Scale Parameter and Comparison with Related Work`

*Replace patent-style language.*

**E449 · L1129**  
**Source**  `Componentwise profiling vs.\ mixture invariance.`

**Revision**  `Profiling before and after averaging over signs.`

*Identify the operations whose order matters.*

**E450 · L1134**  
**Source**  `Maximizing over $\lambda > 0$ yields $\hat{\lambda}_\epsilon = n^{-1}\sum_{i=1}^n Y_i e^{-\epsilon b v_i}$, and substituting $\hat{\lambda}_\epsilon$ back coincides with the scaled Dirichlet likelihood ratio~\eqref{eq:lr_inv} up to a common factor independent of both $(v, \epsilon)$. Thus the scale-invariant likelihood coincides with profile likelihood \emph{componentwise} at fixed polarity up to that common normalization. Under that normalization, however, a sum of profile likelihoods does not generally equal the profile of the fair polarity mixture: whenever $\hat{\lambda}_+ \neq \hat{\lambda}_-$, no single $\lambda$ simultaneously maximizes both terms, so profiling the mixture yields a strictly smaller value than averaging the two componentwise maximized likelihoods.`

**Revision**  `Maximization gives $\hat{\lambda}_\epsilon=n^{-1}\sum_iY_i e^{-\epsilon b v_i}$. For each sign, the maximized likelihood equals the invariant likelihood ratio in~\eqref{eq:lr_inv} times a factor independent of $v$ and $\epsilon$. If $\hat{\lambda}_+\ne\hat{\lambda}_-$, no common scale maximizes both components. The maximum of the equally weighted mixture is then strictly smaller than the average of the two maxima.`

*State the identity once and compare averages on both sides.*

**E451 · L1136**  
**Source**  `Itemized prior-art differentiation.`

**Revision**  `Relation to previous work.`

*Use an ordinary literature heading.*

**E452 · L1137**  
**Source**  `Table~\ref{tab:ec_prior_art} maps our contributions across $15$ reference families by statistical experiment, estimand, and economic decision constraint, without asserting priority over any established distribution, skew-correction method, scheduling objective, or regression estimator.`

**Revision**  `Table~\ref{tab:ec_prior_art} compares the experiments, estimands, and decision problems in 15 strands of related work.`

*Delete the blanket priority disclaimer. The comparison should identify the incremental result.*

#### Table EC.4 · Caption, headings and 15 comparisons

**E453 · L1141**  
**Source**  `Prior-Art Differentiation Matrix Across 15 Reference Families (Experiment, Estimand, and Decision Boundary)`

**Revision**  `Related Work by Statistical Experiment, Estimand, and Decision Problem`

*Use the caption to identify the comparison.*

**E454 · L1148**  
**Source**  `Reference Family & Established Object or Method & Specific Result Here and Its Boundary`

**Revision**  `References & Previous results & Contribution and scope`

*Avoid administrative terms in column headers.*

**E455 · L1150**  
**Source**  `Small-dispersion PQL bias`

**Revision**  `Small-dispersion bias in penalized quasi-likelihood`

*Expand the abbreviation at its first use in the table.*

**E456 · L1150**  
**Source**  `Proposition~\ref{prop:joint_mode} fixes one variance observation per site and known latent variance $t$, proving strictly negative limiting shift $c_t < 0$ (and convergence in mean) for the noncanonical fixed-shape Gamma log link.`

**Revision**  `With one variance observation per site and known $t$, Proposition~\ref{prop:joint_mode} shows that the intercept error in the fixed-shape Gamma model with a log link converges in mean to $c_t<0$.`

*Specify what converges in the noncanonical model.*

**E457 · L1152**  
**Source**  `Proposition~\ref{prop:joint_mode} derives the explicit joint-Hessian intercept update yielding $(a+1)t^3/6 + O(t^4)$ after the site limit and proves linear bias restoration when $\kappa \neq 3$.`

**Revision**  `After the number of sites tends to infinity, the corrected intercept bias is $(a+1)t^3/6+O(t^4)$ in the Gamma model. It has a linear term when replicate kurtosis differs from three (Proposition~\ref{prop:joint_mode}).`

*State the limit order and identify which model gives the expansion.*

**E458 · L1154**  
**Source**  `Theorem~\ref{thm:weak_inv} derives the exact fair-sign mixture deficit and $\sqrt{2B/3}$ scaling; Theorem~\ref{thm:fixed_signal} bounds the finite-budget cost of discarding $S_{\mathrm{tot}}$; Section~\ref{sec:ec_prior_art} isolates componentwise vs.\ mixture profiling.`

**Revision**  `Theorem~\ref{thm:weak_inv} gives the leading coefficient of the fair-sign affinity deficit and the depth law $r^\star\sim\sqrt{2B/3}$. Theorem~\ref{thm:fixed_signal} bounds the error after discarding $S_{\mathrm{tot}}$. This section compares profiling before and after mixing.`

*The expansion gives a leading coefficient rather than an exact finite-signal deficit.*

**E459 · L1156**  
**Source**  `Theorems~\ref{thm:weak_known}--\ref{thm:weak_inv} discriminate a shared Walsh support across multi-task archives under random task polarities and quantify the exact $\sqrt{3}$ scale-elimination penalty.`

**Revision**  `For random designs with fair task signs, the weak-signal optimal depth under scale invariance is asymptotically $1/\sqrt3$ times the known-scale depth (Theorems~\ref{thm:weak_known}--\ref{thm:weak_inv}).`

*The ratio is asymptotic and compares depths, not risks or costs.*

**E460 · L1158**  
**Source**  `Theorems~\ref{thm:weak_inv} and~\ref{thm:fixed_signal} prove noncommuting limit orders on a common pair-affinity objective; Remark~\ref{rem:aliasing} and Corollary~\ref{cor:cond_design} delimit fixed-column and conditional-design reversals.`

**Revision**  `For the same pairwise affinity criterion, the optimal normalized depth depends on the order of the signal and budget limits (Theorems~\ref{thm:weak_inv} and~\ref{thm:fixed_signal}). Remark~\ref{rem:aliasing} treats balanced columns, and Corollary~\ref{cor:cond_design} gives the rate conditional on the design.`

*Name the quantity whose limits differ.*

**E461 · L1160**  
**Source**  `Both competing hypotheses carry active variance supports; Theorem~\ref{thm:fixed_signal} explicitly controls the fair polarity mixture and scale elimination with uniform finite-budget bounds.`

**Revision**  `Both hypotheses specify an active variance interaction. Theorem~\ref{thm:fixed_signal} bounds the error uniformly over replication depths when signs are fair and task scales are removed.`

*State what is bounded and over which designs.*

**E462 · L1162**  
**Source**  `Proposition~\ref{prop:breakeven} prices reusable archives against competitive direct selection as opportunity cost and distinguishes advance from delayed menu timing.`

**Revision**  `Proposition~\ref{prop:breakeven} values offline calls by the direct screening they displace when menus are available in advance and by their price when capacity expires.`

*Specify the opportunity cost under each timing regime.*

**E463 · L1164**  
**Source**  `GP-based OCBA`

**Revision**  `Optimal simulation budget allocation with Gaussian process regression`

*The compact form has not been defined near this table.*

**E464 · L1164**  
**Source**  `Proposition~\ref{prop:breakeven} fixes the admissible direct class; Theorem~\ref{thm:crossover} bounds $d^\star_{\mathcal{Q}}(C)$ across both menu-confined and unrestricted cube probing under no cross-deployment target sharing.`

**Revision**  `For the policy classes in Proposition~\ref{prop:breakeven}, Theorem~\ref{thm:crossover} bounds optimal direct regret $d^\star_{\mathcal{Q}}(C)$ under menu and hypercube probing. Each deployment uses only its own target observations.`

*Describe the restriction on information directly.*

**E465 · L1166**  
**Source**  `Our economic comparison prices buying historical simulation information for a future menu under a specified loss and direct competitor class.`

**Revision**  `We compare the cost of an archive with the expected reduction in loss relative to direct selection from a future menu.`

*Remove the stacked pricing metaphor.*

**E466 · L1168**  
**Source**  `marginal-moment persistence models`

**Revision**  `models for persistence under marginal moment constraints`

*Keep the published title unchanged in the bibliography.*

**E467 · L1168**  
**Source**  `Proposition~\ref{prop:decision_boundary}(b) constructs two explicit worlds with identical oracle moments and opposite $95\%$-CVaR optima, pricing missing tail information via minimax regret ($0.097023$).`

**Revision**  `In Proposition~\ref{prop:decision_boundary}(b), two laws have identical means and variances but different 95\% CVaR minimizers. The minimax regret over these two laws is approximately $0.097023$.`

*Limit the numerical result to the constructed example.*

**E468 · L1170**  
**Source**  `Study~2 establishes an empirical negative boundary on \textsc{MMLIB100} where fast C99 direct racing beats paid archive transfer; allocation theory alone gives no scheduling guarantee.`

**Revision**  `On the 150 \textsc{MMLIB100} development templates, direct racing with the compiled simulator had lower mean normalized makespan CVaR than the tested archive policy.`

*Identify the sample and response. Avoid a general claim about scheduling or a programming-language label.*

**E469 · L1172**  
**Source**  `Proposition~\ref{prop:decision_boundary} isolates the fundamental ambiguity of tail ranking based solely on action means and variances, which direct tail draws resolve.`

**Revision**  `Proposition~\ref{prop:decision_boundary}(b) shows that action means and variances alone need not identify the action with the lowest CVaR.`

*The proposition does not prove that finite tail samples determine the correct ranking.*

**E470 · L1174**  
**Source**  `Proposition~\ref{prop:breakeven} separates advance from delayed menu access, governing how many calls direct CVaR selection can spend relative to an upfront archive.`

**Revision**  `Proposition~\ref{prop:breakeven} gives the direct simulation budget under advance and delayed menu access.`

*Name the comparison without a chain of modifiers.*

**E471 · L1176**  
**Source**  `Proposition~\ref{prop:decision_boundary}(a) proves pathwise location cancellation for a single recalibrated residual multiplier; Study~2 benchmarks direct quantile and ES regression directly against paid transfer.`

**Revision**  `In Proposition~\ref{prop:decision_boundary}(a), recalibrating one residual multiplier cancels a common shift in all predicted log variances. Study~2 compares quantile and ES regression with paid transfer.`

*Clarify the scale affected and remove “direct … directly.”*

**E472 · L1178**  
**Source**  `expected net benefit of sampling (ENBS)`

**Revision**  `expected net benefit of sampling`

*Avoid a single-use acronym.*

**E473 · L1178**  
**Source**  `Theorem~\ref{thm:crossover} couples common-support recovery to a fresh target polarity and priced deployment horizon; a fixed transfer policy's gain can be negative, whereas optimal use has nonnegative gross value at equal online capacity.`

**Revision**  `Theorem~\ref{thm:crossover} shows how reuse affects the value of support information when each target has a fresh sign. At equal online budgets, an optimal policy can ignore the archive. A fixed policy can incur extra loss by using it.`

*Distinguish option value from the performance of a particular policy.*

## Part III — Structured convergence summary

The counts refer to the ranked requests above. “Aligned” refers to the three assessments in this simulation. The submission goal remains open. The suggested calculations address the existing purchase decision.

```text
VERDICT: major_revision
P0_COUNT: 3
P1_COUNT: 8
P2_COUNT: 3
NEW_DIRECTION_PROPOSED: no
DISAGREEMENT_STATUS: aligned
GOAL_ACHIEVED: no
```
