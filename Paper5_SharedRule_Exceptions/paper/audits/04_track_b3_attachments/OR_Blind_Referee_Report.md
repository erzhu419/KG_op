# The Price of Finding Exceptions to Shared Decision Rules in Simulation Optimization

**Blind recommendation — Reject & Resubmit.** The finite-exposure theory warrants a new submission. The evidence does not yet tell a decision maker when to pay for refitting once local inspection is available.

Only the submitted manuscript and bibliography were used. I checked the proofs and recomputed quantities recoverable from the text. The figures, raw records, code and registration documents described in EC.5 were unavailable for replay. Equation numbers follow the main text. All source line numbers refer to the supplied text file. New derivations below are referee calculations.

## Part 1 — Blind three-referee panel

### Referee 1 · Theoretical and statistical foundations

**Theorem 1, §§2–3, (2)–(9), EC.1.1–2.** I find no fatal error in the rate. On the binary submodel the stopped likelihood cancels the policy kernels. Bounded increments and finite expected sample size justify interchanging expectation and summation. Nearest-rule decoding, Fano for $K\ge4$ and two-point testing for small $K$ work. The block prior stays within the exception budget. The displayed block error drops nonnegative mistakes on other coordinates of flipped blocks. The factor two in the clean-block query bound is correct even for adaptive allocation.

The lower bound combines two experiments through $\max(A,B)\ge(A+B)/2$. It identifies two contributions **up to constants**. It does not price a marginal dollar of inspection, force separate stages, or demonstrate that $y=1$ is an optimal finite-sample switch. The paper acknowledges the last limitation. The conditional Hoeffding and truncated stopping arguments are sound. The proof needs fresh draws satisfying (4) given the full past. Independence from Stage 1 is stronger than the model guarantees. The protected rate also needs the stated restriction on $r\log(M/\alpha_F)$, with the implied constant fixed.

**Theorem 2 and Corollary 1, §4.1, (10)–(11), EC.1.3.** Hidden-index KL, the direction of data processing, entropy relaxation and exact-vector bound check out. At $M=64$ the cap 25.96 gives 1,797.8353. This is a lower bound for the same policy under a clean-risk constraint. The inspector costing up to 232.93 faces a different constraint. The result gives no matching frontier for every cap. At $x=M^3$, a clean fitting price of order $\log M$ requires $\log K=O(\log M)$.

**Proposition 1, §4.2, (12), EC.1.4.** The posterior factorization, stopped identity and private rounding argument work. The equality for Bayes loss assumes posterior-optimal actions given the sampling rule. Other terminal rules give an inequality. The restricted-class conclusion requires fair marginals and genuinely local stopping and decisions. Verify this property for each library before calling the benchmark optimal there.


<!-- page -->

### Referee 1 · Protection after selection

**Theorem 3, §4.3, (13), EC.1.5.** The chord inequality, opposite-sign supermartingale, two-sided stopping argument, overshoot and fit-failure charge are valid. The miss bound concerns mismatches with the fitted sign, even when the fitted prototype is wrong. The guarantees apply on the inspection branch. At $M=16$, rounding both stages and shortening the fit to 272 yields worst-orientation risks 40.5361 and 49.5845, as stated. I reproduced the following values from the formulas, including the exact finite sum for the fixed pooled candidate. The last two columns average over prototype orientations.

| $M$ | $V_{\rm loc}$ | Tilt bound | Tilt clean / flip | Fixed pooled clean / flip |
|---:|---:|---:|---:|---:|
| 16 | 57.114 | 66.632 | 51.34 / 60.20 | 29.54 / 42.98 |
| 32 | 136.265 | 119.059 | 94.93 / 109.66 | 59.09 / 89.31 |
| 64 | 316.557 | 232.928 | 181.10 / 216.39 | 140.86 / 194.24 |
| 128 | 720.931 | 479.168 | 389.44 / 449.92 | 307.21 / 440.59 |

**A consequential counterargument to §5.1, lines 376 and 440.** What exactly is conditioned on? Fresh Tilt controls false changes given the full fitting transcript. The fixed pooled candidate in EC.1.5 can control them given the selected vector on the binary anchors, despite reuse. The distinction affects the interpretation of all eight comparisons.

Fix the Stage 1 schedule, other sites' fitting votes and tie randomization. For a candidate row $s$ correct at $j$, the event $\hat s=s$ is increasing in the site's truth-aligned fitting sum. The chance of falsely overriding $s_j$ from the clipped starting score is decreasing in that sum by EC.1's exit formula. Opposite monotonicity gives nonpositive covariance. Before conditioning on selection, the false crossing probability for that fixed sign is at most $e^{-\ell l_{\rm ov}}$ by Ville applied from the first paid visit. Averaging and dividing by the probability of selection therefore gives

$$
\Pr(\text{any false change}\mid\hat s=s)
\le M e^{-\ell l_{\rm ov}}\le \frac{M}{(1+M^2)^2}<0.05.
$$

This holds for positive-probability rows at the four anchors. Private rounding throughout produces a bounded-law variant. Fair independent tie-breaking equalizes orientations. The argument gives neither the conditional miss bound nor protection given every fitting observation. An already crossed reused score can make error certain on a particular transcript. Raw dependent nonbinary implementations require separate analysis.

<!-- page -->

### Referee 1 · Misspecification and inventory support

**Proposition 2, §4.4, (14), EC.1.6.** Both strict drift cases are correct. The safe alternating prefix genuinely proves positive nontermination probability. The extension to bounded Tilt requires a positive truth-oriented conditional drift bounded away from zero. A positive unconditional mean alone would be insufficient. A smaller gap removes the nominal uniform guarantee. It need not cause a violation for every observation law.

**Omitted equality case.** At $|\mu|=\Delta_{\rm crit}$, one nondegenerate log walk has zero drift and oscillates, giving almost sure exit. The mean exit time is infinite. To see why, condition on $m$ safe alternating pairs. The two remaining log thresholds grow linearly in $m$. For the negative-drift walk a small positive exponential moment is $\rho<1$, so its crossing probability at fresh time $t$ is bounded by $e^{-cm}\rho^t$ for some $c>0$. Its contribution in absolute value to the stopped zero-drift walk is bounded by a constant times $e^{-cm}\sum_t t\rho^t$. The other exit contributes at least order $m$ with probability tending to one. Finite expected time would contradict zero-mean optional stopping. This completes the boundary without invalidating either strict case.

**Lemma 1, §6.1, (15)–(16), EC.2.1.** The common shortage baseline cancels pathwise. The known mean offset recovers incumbent cost in expectation. The signs in $Z_s$ and the unit-count envelope agree with the stated lost-sales law, provided there is no recirculation or uncharged external supply. Centering removes the unbounded demand component. It does not itself deliver a narrow interval.

**Lemma 2, §6.2, (17), EC.2.2 and EC.5.1.** The pair-of-days argument is plausible but uses a stronger control law than EC.5 specifies. Issuing a rush whenever stock is below threshold subject only to a daily cap permits 3 units at stock 4, threshold 5 and cap 3. Stock then becomes 7, contradicting the proof's intermediate bound of 5. The induction also requires incoming regular trucks to reduce order size. State both order equations, unit ages and the dispatch-to-demand clock. The $w=2$ fast control cannot invoke $w\ge L$ for any listed shelf life. These are proof-to-implementation checks. I have no evidence that the actual simulator overshot an endpoint. A support violation would put every guarantee relying on the affected endpoint in doubt.

<!-- page -->

### Referee 1 · What certification can cost

**Lemma 3, Corollaries 2–3, §6.2, (18)–(20), EC.2.3.** Contaminating the alternative by a point mass at $-B$ gives a valid null in the stipulated scalar i.i.d. experiment. The randomization in Corollary 2 attains the upper envelope at $\delta_g$. This maximizes power over both tests and alternatives at each fixed $(g,n)$. No single test is shown optimal for all alternatives, horizons or inventory laws. Corollary 3 correctly applies Jensen conditional on switching. Charging all dispatched pairs through $N\ge\tau$ works even if $N$ is not a stopping time. Distinguish a finite decision time from a rejection time infinite on retention.

**The economic conclusion is too broad.** At the primary buffer cell, $\alpha=0.05/32$, the maximal planning ceiling is 0.1003 and the power target is 0.5. At that site the necessary sample count for the target, as a multiple of the cap, is approximately

$$
\frac{\log(0.5/\alpha)}{\log(0.1003/\alpha)}=1.386.
$$

Yet $g_*=0.01K_{\rm size}$ is an **excess** over the materiality hurdle. If expected incumbent cost equals the reference cost, the raw benefit at this alternative is 2% and buys roughly two caps. This example shows why violating the chosen cap can coexist with satisfying the necessary profitability inequality. Neither fact establishes positive value. At other gaps, a screened site can be highly detectable. Figure 3's $W/\hat\sigma_D$ uses the raw contrast. The test depends on the negative endpoint $B_s$ of the materiality contrast and on $g/B_s$.

**A stronger bridge available from the submitted arguments.** For scalar $Z\in[-B,U]$, put $q_\mu=(B+\mu)/(B+U)$. Privately round each $Z$ to a Bernoulli draw with probability $(B+Z)/(B+U)$. For i.i.d. laws with mean $\mu$ the resulting stream has parameter $q_\mu$. At a fixed horizon the randomized upper-binomial test of $q_0$ against $q_g$ attains worst-case power over all means at least $g$. The two endpoint laws belong to the class, so the Neyman–Pearson bound caps the worst-case power of every competing test at that same value. This complements Corollary 2 with a maximin result and links Proposition 1 to unknown gaps. It assumes scalar information and a specified design alternative. The inventory law need not attain either extremum.

<!-- page -->

### Referee 1 · Electronic Companion stress tests

**EC.3.1 and EC.3.2.** The hidden-vertex coupling works for exact evaluations or identical off-vertex observation kernels with no timing leakage. Equal means alone are insufficient. The lifetime error argument works when the null, level and witness are frozen at birth, only subsequent admissible evidence is used, and the conditional mean restriction holds for latent blocks given the entire pre-release history. The failure indicator for the current block need not be predictable. The no-prior-failure indicator must be. Require a positive scale, nonnegative predictable exponential bets, explicit crossing rules, and conditional expected visit bounds given birth. Moment-corrected clipping also requires rescaling the corrected variable. The clipping counterexample has mean 0.97 as reported.

**EC.3.3.** The coupled-menu LP is a correct necessary condition. Separate infinite expected cost before invoking the stopped chain rule. For the finite-cost case, the finite menu and positive prices give integrability. Product probes give the stated LP value when $p<M$. Calling it the optimal cost at a fixed error level is unjustified. The proof establishes asymptotic attainment for fixed $M,\Delta,p$ as $\delta$ tends to zero. A factual-only experiment is uninformative against a rival when their observable laws coincide.

**EC.3.4 has a missing branch.** The small aligned bound charges fallback only after a fit or diagnostic error. If the diagnostic is skipped by the spending test, the direct sweep must be charged with probability one. For $M=64$, $x=64^3$, $r=1$, $\Delta=.2$, $G=64$ singleton cells, $\gamma=.25$ and $\alpha_F=.05$, one gets $Q=15$, $n_g=486$. The diagnostic costs 291.60, exceeding $64\log65=267.16$. The displayed aligned bound would be about 320.21, below even the deterministic clean linear sweep cost of 344.04. This refutes an unconditional reading if the skipped branch uses that sweep. Qualify the bound and specify the direct fallback. Panel F also purchases a stronger oracle, so equal block prices require interpretation.

**EC.3.5.** Budget displacement follows by splitting on simultaneous coverage if $S$ uses a single explicit reference and the excess losses are integrable. The conditional-reuse result is a simultaneous implication with invariant primitive laws. It supplies no general coverage conditional on selection. State finite rival sets or use an infimum, with a convention for singletons. These two results and the hidden cube example could be cut with little loss to the paper's argument.

<!-- page -->

### Referee 2 · Study 1 and the comparative claim

**§§5.1–5.3, Tables 2–3, EC.1.5 and EC.4.** The experiment tests a development selection procedure with 64 roots per stratum and a particular 50–50 clean/one-flip mixture. Theorem 3 bounds worst-case risk. The two estimands can rank methods differently. Keeping all registered results visible is a strength. The study still needs the most informative comparison available from its own mathematics.

Assuming the selected pooled candidate differs from the fixed one only through the override multiplier, as line 440 suggests, substituting 1 for 2 in EC.1's sum gives the following equal-weight risks. Confirm the precise frozen rules before treating these checks as final.

| $M$ | Exact Tilt | Pooled 1 | Pooled 2 | Tilt minus 1 | Tilt minus 2 |
|---:|---:|---:|---:|---:|---:|
| 64 | 198.747 | 216.924 | 167.552 | −18.177 | +31.196 |
| 128 | 419.677 | 494.588 | 373.900 | −74.911 | +45.777 |

Tilt still wins against the selected policy. The exact C3 difference is substantially smaller in magnitude than the empirical −109.368. A feasible fixed rule reverses both signs. Its post-evaluation discovery prevents a confirmatory superiority claim. Exact integration still makes it a valid counterexample to dominance. One selection exercise cannot estimate the expected penalty from tuning on small development samples.

**Rare losses.** The four Bonferroni bootstrap intervals favor Tilt. The sensitivity checks pass 0/4 at the full-vector scale and 2/4 at the coordinate scale. I recover Table 3B by adding, at each loss scale, the average excess of a one-sided Clopper–Pearson upper endpoint over Tilt's observed any-mistake frequency, with tail probability 0.003125 per stratum. The formula is missing. Even with zero errors at 2,048 roots, the full-vector addition would be

$$
x\big[1-0.003125^{1/2048}\big]=737.31\ (M=64),\qquad 5{,}898.45\ (M=128).
$$

These exceed every reported margin. The test has little resolving power here. A frequency correction alone cannot cover changes in conditional severity or an unbounded stopping bill. Conversely, a fit error can be repaired locally. The minimax separation survives. Empirical superiority under the chosen stress criterion remains unestablished. For C2 and C4, exact Tilt plus a valid one-sided lower bound on the mean of prespecified truncated comparator losses would address the relevant direction of risk.

<!-- page -->

### Referee 2 · Which design choice actually failed?

**The 36 Walsh losses are informative about the chosen fit count.** They do not show that nonadaptive fitting intrinsically costs this much. The proof of (8) ignores how often a rival's half-score is exactly zero. For a rival with disagreement fraction $p\ge\eta$, let $m=\Delta(1-2r/(\eta M))$. On a disagreement the conditional mean of the half-score $W$ is at least $m$. Use the chord bound in Theorem 3 with $\lambda=\operatorname{atanh}(m)$ to obtain

$$
\mathbb E[e^{-\lambda W}\mid\mathcal F_{t-1}]
\le 1-p+p\sqrt{1-m^2}\le 1-\eta(1-\sqrt{1-m^2}).
$$

A union bound preserves the paper's fit-error target with

$$
n=\left\lceil\frac{\log((K-1)(1+x))}
{-\log(1-\eta(1-\sqrt{1-m^2}))}\right\rceil .
$$

At $M=64$, $K=16$, $\eta=1/4$, $r=1$, $\Delta=.2$ and $y=1$, this changes 35,284 blocks to **2,853**. Fit-only risk is at most $114.12+64+4096/4097=179.120$, below $V_{\rm loc}=182.578$ at $h=12$. This is a uniform bound for a revised policy. It leaves all registered results intact. Check fair marginals before describing this as separation from every restricted local rule.

**The 95.45% mechanism is path-dependent.** At $M=128$ changing thresholds first raises linear risk by 4.146. Changing them after the statistic lowers risk by 47.018. The interaction has magnitude 51.164. Moreover, $\cosh\ell+U\sinh\ell=1+2\Delta(U+\Delta)/(1-\Delta^2)$ is an affine factor calibrated at mean $-\Delta$ and equals $e^{\ell U}$ on binary observations. The primary gain reflects known-null calibration against the specified zero-null linear bet. A general superiority claim for exponential over linear betting would be unwarranted.

**Stress cases.** Pooled wins all 20 Panel C cells. Dense flips and the 32 weak coordinates violate the design assumptions. The single-site error 0.0318434 gives 64.50% for 32 independently observed, correctly fitted weak signs. The square-root supermartingale bound on linear completion also checks out. In Panel D, (5) at $x=64^3$ would charge 3,992 and 4,488 for the reported 499 and 561 errors alone, above totals 1,340.65 and 1,464.26. State the heterogeneous loss actually used. This is an unresolved definition, insufficient evidence of a computation error.

<!-- page -->

### Referee 2 · Study 2 and the bootstrap atom

**§§7.1–7.3, (21)–(23), Tables 4–5, EC.5.** The three-intervention design has 32 confirmation networks. Prices and horizons generate repeated evaluations of overlapping portfolios. The 11,042,816 physical-pair total reconciles as $80(64)(2080)+96(4096)$. It is consistent with extensive shared streams. The estimand averages over optimization randomness and fresh evaluation paths conditional on this catalog and frozen development choices. It does not average over new catalogs, new transfers, or a continuous ten-year inventory trajectory.

**Primary buffer result.** Denote the static policies by $T,F$ and their inspected versions by $TI,FI$. At expanded B, $b=4,H=3650$, $FI-T=-25{,}800.834$, $FI-F=-27{,}334.501$ and $FI-TI=+1{,}333.789$. Thus $F-T=+1{,}533.667$ and $J=-199.878$. Refitting already hurts before inspection. The gain over static transfer is 6.44 basis points and 94.73% accrues in tranche 2. The combined claim fails. The 0.1% design precision target permits a half-width near 40,090, far larger than the third contrast. Passing that screen cannot establish power for this question.

**The atom is real under the stated coupling.** The fee, extra inspection and operating components sum exactly. Omitting all three discordant roots occurs with probability $(61/64)^{64}=0.046301$. This places a point mass at 784.197 if, on every agreement root, both inspectors have identical counts and actions under resampling. It pins both percentile lower endpoints provided mass strictly below the fee is below about 0.8333%. Report that mass, the mass at equality and the three root contributions. Conditional on discordance the observed mean excess beyond the fee is $(1333.789-784.197)64/3=11{,}724.63$.

The article correctly avoids a zero-event formula for three disagreements. A different sensitivity concerns an entirely unseen outcome. A new outcome occurring with 2% probability is absent from 64 independent roots with probability $0.98^{64}\approx27.4\%$. Replacing 2% of the empirical law by a difference of $-66{,}000$ would move the mean to about $-13$. This illustrates sensitivity, without asserting that this outcome is feasible under the actual policy. Use the recorded decisions to impose realistic bounds. The empirical bootstrap still assigns no probability to unseen fitted-rule outcomes. Neither leave-one-out stability nor Bonferroni adjustment repairs sparse support. A stronger analysis would evaluate every possible locked fallback on matched fresh streams, separately estimate fitting probabilities, and propagate both sources of uncertainty. Preserve common evaluation blocks across methods and all roots, including any cross-site dependence. Describe the result as an estimated conditional premium with an approximate interval.

<!-- page -->

### Referee 2 · Substitution and certification

**The abstract assigns the principal percentage to the wrong portfolio.** The reported 99.35% belongs to expanded priority allocation at $b=4,H=3650$. It is a secondary comparison on 16 eligible sites. The primary reference case is expanded safety buffer. The correct calculation on priority is

$$
1-\frac{C(FI)-C(TI)}{C(F)-C(T)}
=1-\frac{-4021.7}{-621848.3}=99.3533\%.
$$

The interaction is approximately +617,827. A nominal interval of $[-14{,}094.4,7{,}821.2]$ for the residual does not establish equivalence. The ratio needs joint uncertainty with its denominator. Report a decision-relevant tolerance on the residual and separate this result from the 99.41% maximum at $b=1$. At $b=16$, the medium-exposure residual is −17,454. At short exposure all three signs reverse. The original priority library's inspected transfer is cheaper than expanded refit plus inspection by approximately 1,612. The large static denominator depends on development selecting P3 instead of P1. There was no induced drift.

**The 160-way audit is defensible conditional on the support law.** Two valid two-sided constructions at $0.05/320$ per construction and orientation, intersected across 160 orientations, give a union-bound error budget of 0.05. This requires the proper two-sided allocation within each procedure. Independence between the constructions is unnecessary. State the handling of empty intersections. The evaluation bank is independent of optimization but also supplies the economic estimates and post-hoc partitions.

The audit supports 24 orientations, contradicts 34 and leaves 102 unresolved. All 199 primary FI patches involve just nine unresolved oriented sites. The 198 very large studentized statistics make a useful diagnostic, without certifying a single one of these decisions under the specified audit. The seven contradictions among 148,809 repeated actions concern two sites. Their frequency cannot estimate a family error probability. Differentiate a materiality contradiction from a wrong raw sign, especially for methods targeting raw gains.

**Abstention.** The screened procedures match Refit Only in 42 cells and never patch in 54. The unscreened primary diagnostics also issue no patches. The 1,615 simultaneous-reuse crossings occur in 20 cells under different eligibility for inspection, protection and reuse rules. Report crossings in the selected direction and implemented switches separately. Only a matched control can isolate the value of reuse.

<!-- page -->

### Referee 2 · Cost accounting and reproducibility

**The seven-site bound is correct on the evaluation bank.** Against B1, the most any binary policy can recover on the three estimated material sites is 29,228.910. The other 22 non-adverse sites contribute at most zero. Therefore the saving $S_a$ on the seven remaining sites satisfies $S_a\ge G_a-29{,}228.910$. The opportunities sum exactly to 53,453.663. The reported conservative fractions of 85.94%, 95.68% and 98.58% are credible. The partition uses the same noisy estimates as the savings and selects signs after observation. It establishes neither a lower bound on true savings nor a causal penalty for the 1% hurdle. Directly report actions and contributions by site. Reclassify and value on independent folds as a sensitivity check.

**Repricing holds actions fixed.** The primary FI minus Pooled difference moves from +8,371 to +8,123 with controller time and to −25,887 with measured times. Table 6 implies measured simulation charges near 9,453 for FI, 58,645 for Pooled and 88,591 for Local VA, about 3.10, 3.22 and 3.29 times normalized charges. Tripling all normalized simulation charges while keeping controller charges already gives $8123+2(3054-18236)=-22{,}241$. Much of the reversal is the absolute price level. FI versus Local VA moves from +348 to −201 with controller time alone. Contextual R&S still leads FI by 19,578 at measured prices. The normalized fixed-action break-even exposure against Pooled, about 2,353, depends on retaining both current plans. Retuning for $H=365$ illustrates behavior change but does not optimize for measured prices.

**Accounting requiring reconciliation.** At the primary cell, the two post-fit caps are 1,008 and 1,020. Their sum across sites is 32,448, or 32,576 with fitting. At $H=36{,}500$ the §7.4 buffer totals imply 512 fitted pairs. EC.5 implies $F-T=784$ in original B at $b=1,4$. If B1 is the lowest-cost static rule and the same cells are meant, a fit fee near 3,137 for 512 pairs is impossible. A 128-pair fit would imply 14,464 total given 14,336 post-fit. Also reconcile the original priority premium of roughly 3,225 with the cited 256 fitting pairs. Identify the actual cells before correcting any number.

I recounted 42, 43 and 6 wins against $T,F,TI$. The 0/54 overall result is reported but the table omits the other competitors needed to check the six remaining cells. Give winner and runner-up costs in each cell.

<!-- page -->

### Referee 3 · Contribution, literature and journal fit

**There is a credible Simulation Area paper here.** The strongest contribution is a decision-theoretic price for robustness to a hidden exception under paid sampling and finite deployment exposure. At $x=M^3$ and fixed $K$, constraining clean risk to the fitting order forces quadratic one-flip risk. A policy willing to inspect can keep worst-case risk of order $M\log M$. This is an actionable warning against promising cheap clean-world performance and reliable protection simultaneously. The exact local benchmark gives the theory finite-sample content.

**The current framing overdraws that result.** Theorem 1 has a fixed library, common known gap, exogenous radius and no distinguished transfer. Section 6 fixes a fallback and changes the target to a materiality test. Study 2 compares algorithms whose effective targets, budgets and reuse rights differ. For expanded B the estimated nearest raw-sign distance is 10, while the theorem admits at most one exception. Three material departures concern yet another target. Expanded E is an illustration of money spent without observed improvement. It does not empirically instantiate the constrained-risk theorem.

Study 1's 0/4 sensitivity passes and eight losses to a feasible pooled candidate weaken a comparative claim. Study 2's failed criterion and 0/54 lowest costs make a recommendation to deploy FI untenable. Neither set of results disqualifies a paper about information costs. They do require an affirmative result explaining how to choose an action before knowing the winning rule. A factorial contrast is a useful diagnostic. Its novelty as a general economic principle is unestablished.

**Literature.** All 22 bibliography keys appear in the text and all cited keys resolve. Sixteen references are concentrated in the literature paragraph at line 109. The paper should compare decision models and theorem conclusions directly.

- Against Chick–Gans, Chick–Frazier and Chick–Li–Hong, isolate the consequences of finite exposure, minimax loss and a coupled portfolio.
- Against Shen et al., Keslin et al. and Alban et al., distinguish new-context prediction, the fixed catalog, and the actual implementation of the custom Bayesian comparator.
- Against Haupt et al. and Malloy–Nowak, explain what changes when mistaken coordinates carry a price and exact support recovery is optional. Exhibit the resulting optimization over sampling and residual errors.
- Against Wald, Kaufmann et al., Howard et al. and the betting references, separate standard likelihood, stopping and testing tools from any new economic result.

The submission does not establish literature priority for the contamination argument or the adaptation technique. The blind constraint precludes checking outside sources. My objection concerns the manuscript's demonstration of novelty.

<!-- page -->

## Part 2 — Hostile kill-argument

I recommend rejection because the manuscript never solves the economic decision on which its principal managerial conclusion depends. Suppose a firm already possesses a transferred rule and can inspect it locally. What measurable feature of that rule justifies buying a refit? The minimax theorem cannot answer. Its parameter space gives no rule privileged transfer status, and its lower bound compares a clean library with a separate experiment in which the prototype is revealed. The certification theorem begins after a fallback has been locked. Neither result prices the benefit of replacing that fallback before inspection.

The inventory study supplies one striking percentage where the missing decision analysis should be. Its 99.35% comes from a secondary priority portfolio where development selected a poor rule. The primary portfolio has no static refitting gain to absorb. Worse, the fitting budget was selected for static refitting and imposed on the inspected policy. The experiment therefore prices a specific implementation whose tuning ignores the very interaction presented as the discovery.

A method can lose every benchmark and still support an important economics paper. For that defense to work here, the authors must predict when inspection erases the value of refitting and when it preserves it. The present manuscript recognizes those regimes only after observing their costs.

## Part 3 — Prioritized remediation plan

**P0** items block submission in the present framing. **P1** items materially improve the research case. **P2** items sharpen presentation. “Reanalysis” means new calculation on already generated records, conditional on their availability. “New runs” means fresh policy or simulator executions. Keep every new comparison distinct from the original registered tests.

### P0 · Rejectable issues

**P0.1 — Fix the headline and the inference it carries.** Abstract, §1.1 items 1–2, §7.3, Figure 4, §8.1 item 1, lines 63, 102–103, 665–676 and 793. Replace “reference portfolio” in the percentage claim with “secondary expanded priority-allocation portfolio at batch 4 and exposure 3,650.” State that the primary test failed. Give both signed differences and the nominal residual interval, describe 99.35% as a point estimate, and remove any implication of practical equivalence. Keep 99.41% out of the abstract. **Manuscript only.**

**P0.2 — Supply the missing decision result or narrow the paper.** §§1, 3–4, 6, 7.3, (23), §8.1 and EC.5.2. Derive the residual value of correcting a wrong fallback after inspection as in Part 4. State assumptions under which refitting pays, and evaluate the implied decision using separately estimated inputs. Until then, remove “only when,” “directly mirrors” and unqualified recommendations to audit transfer. Specify who pays for that audit. **New analysis and reanalysis for the full thesis. A narrower minimax paper can be reframed in prose.**

<!-- page -->

### P0 · Proof obligations and traceable results

**P0.3 — Define protection at the correct information level.** §2.3 Table 1, §4.3 Theorem 3, §5.1 item 2, §5.3 and EC.1.5, lines 157–176, 294, 376, 440 and 927. Specify separately unconditional error, error given $\sigma(\hat s)$ and error given the complete fitting history. Replace categorical loss of protection under reuse with a precise statement of what fails to follow from the fresh-data proof. Include the monotonicity argument for the binary case or explain which documented implementation condition precludes it. Retain the difference in miss protection. **Proof and prose only.** Exact policy comparisons are P1.1.

**P0.4 — Close the support argument before relying on the audit.** Lemmas 1–2, (15)–(17), EC.2.1–2, EC.5.1, lines 953–964 and 1187–1199. Define remaining on-hand $I_i$ and regular pipeline $P_i$ after aging. State whether regular dispatch is at most $[T_i-I_i-P_i]_+$ and rush quantity is $\min\{\bar e_i,[\theta_i-I_i]_+\}$ in disruption. Specify rush age, availability, supplier releases, DC order recursion, allocation rounding, tie-breaking and that the buffer increment is applied once before ordering. Use the coarse support or a separate proof for the short warm-up. Verify the actual logic against the invariants for both arms. **Specification and implementation audit. Recalculate endpoints, screens and certificates if behavior differs. Regenerate trajectories only if the simulator changes.**

**P0.5 — Reconcile two quantities that cannot be recovered as printed.** §5.3, EC.4.2, lines 444, 1145, 1175 and §7.4, EC.5.2–3, lines 682, 1205, 1230–1236 and 1250–1256. For weak gaps print $x$, the mask law, each true gap, sampling cost and terminal loss. If nominal scaling was retained, verify the terminal term $(x/M)\sum_j(\Delta_j/\Delta)\mathbf1\{a_j\ne\theta_j\}$. For the twelve active long-exposure cells give library, batch, fitted pairs, active sites, post-fit pairs and total. Explain whether quoted totals are examples. **Reanalysis of existing ledgers, then manuscript correction.**

**P0.6 — Limit claims of economic impossibility.** §§6.2–3, (18)–(20), §7.4 and §8.1 item 4. State that the design declined inspection at the planning signal and cap. Reserve statements of unprofitability for a specified $d,g,p,\alpha,B_s,c_j$. Remove “futile” as a prospective inference. **Manuscript only.**

<!-- page -->

### P1 · Theory and controlled experiments

**P1.1 — Eliminate avoidable comparison noise.** §§5.1–3, Tables 2–3 and EC.1.5. Print the exact selected and fixed pooled configurations and integrate both using the existing sum. Report orientation-specific maxima as well as mixture means. For uncertainty about tuning, repeat development selection with independent splits or quantify selection frequencies on the development bank, then use exact risk to evaluate each choice. **New finite sums. Selection stability requires development reanalysis or new development roots.**

**P1.2 — Replace a needlessly conservative sensitivity analysis of geometry.** §3.2 (8), §5.3 Panel B, EC.1.2 and EC.4.2. Add the disagreement-conditioned fit bound on page 7. Retain the 36 registered losses and append a focused sensitivity at the stated Walsh design, reporting fit error, fitting cost, local visits and deployment loss. Check fair marginal feasibility by finding a probability vector over the class that balances every coordinate. **Proof and arithmetic for the example. Reanalysis or new policy runs for other cells.**

**P1.3 — Reconstruct the tail check and ablation.** §5.2, Table 3B and EC.4. State the per-stratum tail allocation, definition of mistake, adjustment and whether the bootstrap is percentile. Call the adjustment a stress test. For Contextual R&S, predefine a truncation value and use a valid lower mean bound as on page 6, or provide a validated rare-event analysis. Report both orders of the two-factor ablation and the interaction. Show the affine known-null factor on binary inputs. **Prose and existing summaries for the mechanism. New analysis for robust comparator inference.**

**P1.4 — Repair or prune EC.3.** EC.3.1–5, especially lines 1027, 1055 and 1060–1064. Add the latent-filtration and release conditions, give a separate direct-sweep bound for a skipped diagnostic, specify the query cap and require fresh fallback with diagnostic decisions discarded on fallback. Distinguish the LP value from finite-error optimal cost. If the extensions do not support the central argument, move only the necessary pieces into EC.4. **Proof and prose only.**

**P1.5 — Make the two studies reconstructible.** §§5.1, 6.3, 7.1 and EC.4–5. Print the cell matrix, generative laws, sampling schedules, seeds shared by design, development grids, exact selection criterion, and selected settings. Give the contextual prior, features, likelihood, posterior update, EVSI approximation, stop and fallback, along with CUSUM, local betting and fit-only results. Define how fitting observations are reused, how ties are resolved and which comparator is custom. **Protocol documentation and export of existing settings and results.**

<!-- page -->

### P1 · Application, inference and positioning

**P1.6 — Separate selection uncertainty from inspection outcomes.** §§7.1–2, (21)–(22), Table 4 and EC.5.2. State the exact three-way pass rule, multiplicity family, utility margins and crossed resampling algorithm, including the displayed variance estimates. Show paired counts and costs on the three discordant roots, and bootstrap proportions below and at the fee. Estimate alternative fallback frequencies including uncertainty for unobserved categories. Show the minimum unseen benefit and probability that would change the decision. **Reanalysis. Add fresh roots if claiming stable rare-event inference.**

**P1.7 — Quantify the interaction.** §7.3, (23), Figure 4 and Table 5. Jointly resample the four policies to report uncertainty for $J$, $FI-TI$ and the ratio when the static denominator is separated from zero. Report variation by site, tranche and batch. Prespecify an economic equivalence margin for future confirmation. Label all secondary comparisons descriptive or account for their selection. **Reanalysis. A population or prospective equivalence claim requires new confirmation.**

**P1.8 — Put formal and practical inspection on comparable terms.** §§6.2–3, Figure 3, §7.4, EC.5.3. Report $B_s$, $n_{\rm cap}$, and $g_{\min}=B_s[(p/\alpha)^{1/n_{\rm cap}}-1]$ for positive caps alongside the audited $g$ intervals and raw benefit $d$. Show unique-site decisions and empty intersections. Compare both signs with the same family, screen, local budget and stopping rule, toggling reuse alone. Compare $\gamma=0,.01$ with all else fixed. **Reanalysis and matched policy replays.** If streams do not cover the required draws, add targeted runs.

**P1.9 — Make pricing and generalization explicit.** §§7.3–5, Table 6, EC.5.3. Disclose timing units, hardware, CPU-to-cost conversion, common price multipliers, and price-specific winners and costs. Include cellwise winners to substantiate 0/54. Label break-even exposures as fixed decisions. Optimize fit effort including zero jointly with inspection on development before claiming a price-specific policy advantage. For population claims draw independent catalog pairs and evaluate between-catalog variability. **Reporting and reanalysis for conditional results. New tuning and independent catalogs for broader recommendations.**

**P1.10 — Explain the nearest theoretical overlap.** §1.2 and §8. Replace the citation inventory with a comparison of decision spaces, information, loss, error requirements and principal rates against the named papers on page 11. Explicitly distinguish established tools from the paper's mathematical contribution. **Literature analysis and writing, no simulation.**

<!-- page -->

### P1 · A possible stronger minimax result

**P1.11 — If the paper leads with minimax theory, pursue a first-order constant.** §§3–4, (6), (10)–(13) and EC.1.2–5. The following referee derivation suggests that the high-exposure risk can be sharpened substantially. It is an optional route to a stronger theorem. **Proof work only.**

Fix a prototype. Choose a uniform set $S$ of $k-1$ flips and hide a uniform $J$ outside it, for $1\le k\le r$. Compare the joint laws of $(S,J,T)$ under $S$ and $S\cup\{J\}$, with $T$ the stopped transcript. Let $a=M-k+1$ and let $R$ dominate both shell risks. Conditional on $S$, $J$ is hidden under the first law, so KL is at most $\kappa R/a$. Given the larger flip set under the second law, $J$ is uniform within its $k$ elements. Thus the two error probabilities at $J$ are at most $MR/(xa)$ and $MR/(xk)$. Bretagnolle–Huber gives

$$
\frac{MR}{x}\left(\frac1a+\frac1k\right)
\ge \frac12 e^{-\kappa R/a},\qquad
R\ge \frac a\kappa W_0\!\left(\frac{\kappa xk}{2M(M+1)}\right),
$$

where $W_0$ is the principal Lambert function. For fixed $\eta$, $M,y\to\infty$, take $k=\lceil r/\log y\rceil$. Then $a/M\to1$ and the Lambert term is asymptotic to $\log y$. In the Tilt upper bound, count correct and wrong coordinates disjointly as $MB_{\exp}+r(A_{\exp}-B_{\exp})$ on fit success. For the unconstrained rate take the override probability bound $r/x$. The second term is $O(M)$ since $r\log(M/r)\le M/e$. Fitting costs $O_\eta(M+\log y)$ and the remaining terms are lower order. This suggests $R_r^*\sim (M/\kappa)\log y$ along these sequences. State all asymptotic qualifications explicitly.

### P2 · Local corrections

- EC.1.3, line 887. At $x=0$ the lower bound vanishes. A policy can still pay for samples.
- §4.2 and EC.1.4. Include $h^*=0$ in the main description. Use a lower inequality for arbitrary terminal actions. State how Table 2 constructs the caps. I obtain them by rounding $\Delta^2\lceil 2\log(1+x)/\Delta^2\rceil+x/(1+x)$.
- §4.4 and EC.1.6. Complete the equality case on page 3 or explicitly exclude it. Write finite expectation and almost sure termination separately.
- §§2, 6–7. Use distinct symbols for scalar KL and inventory contrast, transfer and threshold, pilot fitting budget and expediting fee, true sign and emergency target. Define $h,s,f,\lambda$ in the rule list. Label (17) conservative outer bounds and distinguish computed radii from true support.
- §§5 and 7. Define “root” and “owner” on first use. Replace “verified,” “sealed” and similar process descriptions with the sampling or dependence fact relevant to inference. Give unit costs to sufficient precision to reproduce the fee. State when percentages are rounded downward.
- §§5.3 and 8. A binary loss count and a distributional infinite expectation answer different questions. Describe the 1,024 records as analytic classifications. Avoid inferring validity from empirical screens alone. Clarify that repeated 56-period exposure and unmodeled switching friction are assumptions.

<!-- page -->

## Part 4 — Final editorial verdict

### Reject & Resubmit

The single revision with the highest payoff is to **derive and validate a decision rule for refitting after accounting for what local inspection will already correct**. It can connect the paper's three models without forcing the inventory example into the sparse class.

For a fixed catalog and binary choices without ties, assume fresh inspection depends on the locked rule only through its local sign, with the same protocol after transfer and refit. Let $\delta_j$ be the probability of a wrong refit sign minus the probability of a wrong transfer sign. Let $v_j=F_H|\mathbb E D_j|$. Write $\alpha_j^I$ for a false switch given a correct sign, $\beta_j^I$ for retention given a wrong sign, $m_j^C,m_j^W$ for the corresponding expected pair counts, and $C_f$ for incremental fitting cost. Conditioning on the initial sign gives

$$
C(FI)-C(TI)=C_f+\sum_j\delta_j
\left[v_j(\beta_j^I-\alpha_j^I)+c_j(m_j^W-m_j^C)\right].
$$

Static refitting replaces the bracket by $v_j$. The bracket is the residual economic cost of a wrong fallback. Even perfect correction can leave a cost difference if wrong signs take longer to inspect. With a common residual $w>0$, refit exactly when the expected reduction in wrong signs exceeds $C_f/w$. This is a referee proposal. For shared budgets or history-dependent inspection, condition on the entire fallback and inspection state instead.

**A numerical prediction.** On the $M=64$ binary anchor, the fresh Tilt barriers $(12,31)$ give $\alpha^I=0.00000345$, $\beta^I=0.00770732$, $m^C=60.00$ and $m^W=153.34$ by EC.1. The residual is $w=35.289$ scaled units per corrected fallback error, versus $v=4096$ before inspection. The fit costs 26.60. Refitting therefore needs to remove more than 0.754 expected errors after accounting for inspection, compared with just 0.00649 under static deployment. For instance, an expected improvement of half a fallback error pays for static refitting but leaves a loss of $26.60-0.5(35.289)=8.96$ after inspection. This is a policy-specific calculation, with no estimate imported from the inventory catalog.

For a wrong fallback with $g>0$ and switch power $p$, Corollary 3 bounds its residual economic loss below by $v_j(1-p)+c_jp[\log(p/\alpha)]_+/\log(1+g/B_s)$. With a raw-beneficial but submaterial correction, validity forces $p\le\alpha$. These are restrictions on certified decisions. VA has no such guarantee. Estimate the residuals independently, predict the sign of the refit decision before evaluation, and compare with always transferring and always refitting under matched inspection. Demonstrate both sides of the crossover on independent catalog pairs. A convincing result here would give the negative findings a predictive explanation and make a serious case for publication.
