# 1. Editorial decision

**Keep the design paper. Close MMLIB100. Authorize one bounded economic study after a proof amendment.** The proposed acquisition title is supportable if the paper can say when an archive beats even an optimally adaptive direct competitor. The current package establishes two allocation regimes and a credible operational rejection. It leaves the key economic frontier as an input.

## What I would authorize today

1. **Track A gets a qualified pass.** I found no fatal mathematical error in the stated central results. Lead with Theorems 1, 1B and 1C. Tighten the interpretation of the probability law, the limits and the decision loss. Proposition 2 is useful accounting. Sections 9–11 below propose the missing constructive result.
2. **Track B is closed.** Keep `confirmation_release_ready = false`. Permanently exclude the 78 classes, 390 templates and 25 components from further work on this paper. Retain the failed development gate, including the zero-call comparison. No refit, new split or alternate primary.
3. **Study 3 has one question.** At a fixed menu size and online budget, how much shared structure must survive to justify paying for the archive? Freeze an analytical positive case, an exact zero-value case and a competitive comparison between them. Use the kurtosis calculation as a deterministic check.
4. **Hold `code_stage_complete`.** The next step is a narrow preregistration and proof review. The handoff to writing depends on completion and traceability, regardless of the sign of the study result.

## Audit boundary

I compared all three attachments with [KG_op at 95095bb5](https://github.com/erzhu419/KG_op/commit/95095bb5ab318f9d21511d6cfe70b0633198dbdd), inspected the theory, decision code and summarizer, and ran the isolated theory tests. The reported evaluation pin is `4ce12e63`. The measured gate and custody history come from the supplied record. I did not regenerate the cluster shards, rerun the full suite, inspect any project instances or independently certify past access logs. The proposed example is new analytical work. No Study 3 outcomes exist in this review.

---

# 2. The replication results

**Theorems 1 and 1B pass.** The fair polarity is one latent draw for the entire task. Integrating it before taking square roots kills the first derivative. The squared distance of the second-order terms yields $b^4F/8$ with remainder $O_B(b^6)$. For known scales $F=n(n-1)a^2$. I accept the invariant density, the Dirichlet reduction in (1) and the localization of both real optimizers.

- State the experiment as equal-depth, iid observed Walsh rows under specified support and sign laws. Removing a per-task total defines a restricted statistical experiment. Arbitrary unknown scales alone do not prove minimax optimality of that restriction.
- The order is weak signal first, budget second. Write $\sqrt{2B}$ and $\sqrt{2B/3}$ as optima of the leading coefficients, with the actual integer grid. The balanced, orthogonal fixed-column counterexample belongs in the main text.
- For biased signs, growing dictionaries or simultaneous $b=b_B$, recheck the leading terms and rates. In particular, the fixed-budget remainder does not justify a claimed transition at a specific finite $b\sqrt B$.

**Theorem 1C passes.** I checked the polarity mixture cost, the scale integral over the expanded interval, the tilted second-moment bound and the ordering argument for $(D-1)/D$. This last constant is sharp given only common pairwise overlap. That qualification matters for the Walsh family.

$$
g_b(r)=\frac{1}{r}\log\frac{2}{1+\cosh(b)^{-(r-1)/2}} .
$$

The two continuous roots recompute to $16.1666550849$ and $10.2566009335$. The integer answers are 16 and 10 when feasible. The uniform remainder in (10) allows optimizing over moving grids at fixed $b,M,D$. The explicit divisor sequences establish noncommutation for **pair affinity**. The fixed-signal MAP exponent agrees. Finite MAP optimality and a CVaR optimum do not follow.

**Editorial change.** Put the words “averaged over random designs” in the theorem statement. Conditioning on a typical design can reverse the depth recommendation even when the rows came from the stipulated law.

---

# 3. A useful conditional-design corollary

**Recommended strengthening, separate from the pinned proof.** Take fixed $b>0$ with fixed integer $r\ge2$, fixed $M,D$, and nested iid design sequences. Let $P_e(X)$ denote Bayes error conditional on the realized designs, averaging over support, signs and responses. For either observation scheme, almost surely,

$$
\lim_{n\to\infty}\frac{-\log P_e(X)}{Mnr}
=\frac{r-1}{4r}\log\cosh b .
$$

**Argument.** For each pair of distinct characters and each fixed choice of their signs, all four sign combinations have asymptotic frequencies $1/4$. There are finitely many such events. With signs revealed, mismatches occur in $n/2+o(n)$ rows per task. Each contributes $\operatorname{sech}^{a} b$ to affinity. Under the geometric-mean law the two mismatch orientations have opposite log-ratio means and finite common variance. The total mean is $o(n)$ and variance $O(n)$ at fixed $M,r,b$. Hence $E_Q|L|=o(n)$ and the overlap lower bound in §3.2 loses only $\exp[-o(n)]$.

For the upper bound repeat the scale integral conditionally. The normalized log of the full fixed-sign product affinity is

$$
-\frac a n\sum_i\log\cosh\!\left(\frac{z+b(\epsilon' w_i-\epsilon v_i)}{2}\right).
$$

Its four empirical weights converge, giving uniform convergence on the compact interval $[-2b-1,2b+1]$. The limit is even and strictly concave with maximum $-(a/2)\log\cosh b$ at zero. The expanding factor $O(\sqrt T)$ from integrating out scale and the finite mixture and union factors cost $o(n)$ in log units. The known-scale case uses $z=0$. This matches the lower bound.

**Consequence.** At fixed $r$ this exponent increases with depth. Rare poor designs matter to the error averaged over draws. The corollary gives no optimizer for growing $r$. If it enters the manuscript, independently review it and state which design law the buyer actually controls.

---

# 4. Lemma 4 and the kurtosis check

**Pass for the stated score.** The numerator is the squared alternative mean of a statistic evaluated at the true column. The denominator is its null variance. It does not include competition among false columns. It is possible for maximizing this ratio to fail to maximize support recovery or improve a tail decision.

With $q=1/n$, $A_n=1-2q+2q^2$ and $D_n=1-2q+3q^2+\gamma_R(2q^2-3q^3)$, the normalized objective is

$$
\mathcal S=(1-q)\frac{A_n^2}{D_n}
\left[1+\frac{2}{(\kappa-1)(r-1)}\right]^{-2}.
$$

Here $\gamma_R$ is excess kurtosis of the sample-variance ratio, while $\kappa$ is the raw standardized fourth moment of a replicate. Under the common output law, finite eighth moment, $\kappa>1$ and fixed scale weights, the leading loss is $3r/B+4/[(\kappa-1)r]$. Thus $r^\star\sim\sqrt{4B/[3(\kappa-1)]}$ on suitable grids. The effective task count can approach one under scale concentration.

## Exact finite-depth check

I computed the winning depths on $\{2,4,8,16,32\}$ with rational arithmetic.

| Replicate law | $\kappa$ | $B=64$ | $B=128$ | $B=256$ |
|---|---:|---:|---:|---:|
| Standard normal | 3 | 8 | 8 | 16 |
| Standardized Laplace | 6 | 4 | 8 | 8 |

For Laplace at $B=128$, depths 4 and 8 score $0.678191$ and $0.678920$. This is too close to make a noisy argmax a pass condition.

**Verification contract.** For $U=\sum W_i^2$ and $V=\sum W_i$, expand $R=(U-V^2/r)/(r-1)$ through degree four. Convolve moments of $(W^2,W)$ exactly up to raw degree eight. The accompanying checker implements this calculation independently of the repository. Retain all grid values and cross-check (11)–(14). This checks the finite criterion without a second empirical study. It does not test field transfer or the robustness of a misspecified Gamma likelihood.

---

# 5. Joint mode and tail decisions

**Proposition 1 passes with a wording repair.** The model has iid latent effects, fixed shape $a$, known $t$, and one variance observation per site. The empirical score argument gives an almost-sure limiting intercept shift as the site count grows. Only then does the expansion take $t\downarrow0$. Call this a persistent limiting shift. A claim about convergence of finite-sample expected bias needs uniform integrability.

**A short fix for expected bias.** In the Gamma model put $Q_i=R_i e^{\sqrt t Z_i}$. For the flat empirical root $c_m^0$, averaging (16) in logs and levels gives $\overline{\log Q}\le c_m^0\le ta+\log\bar Q$. These bounds give uniform integrability by finite second moments of $Q$ and $\log Q$. The penalized root lies between the flat root and $c_p=\alpha_p-\alpha_0$. For the skew update $J_m^{-1}\le t+1/\sum w_i$. At the fitted root $\sum w_i\ge\min(ma,\sum w_i(c_p))$. For fixed integer $\ell>1/a$ and $m\ge\ell$, the reciprocal of the latter sum at $c_p$ is bounded by $\ell^{-1}\prod_{i\le\ell}w_i(c_p)^{-1/\ell}$, integrable by (16) near zero and independence. This controls both terms of the update and permits convergence in mean.

The conditional Jensen argument gives $c_t<0$ for every $t>0$ in the specified Gamma model. I accept the controlled Lambert-W remainders and the Schur complement. With $A=a+1$, the raw and one-step corrected limits are

$$
c_t=-t/2+At^2/2-A(3a+11)t^3/6+O(t^4),
\qquad c_t+\Delta_t=At^3/6+O(t^4).
$$

The signed cubic update cancels two orders locally. This does not establish an exact posterior mean, improved rankings, or an all-$t$ sign for the residual in a fitted correlated GP.

**Non-Gaussian extension.** Carry $R>0$, $ER=1$, $ER^3<\infty$ and independence explicitly into the sample-variance specialization. A finite sixth raw moment and an atomless replicate law suffice for those moment and positivity conditions after standardization. The corrected slope is $-(r-1)(\kappa-3)/(2r)$. A non-Gaussian law can have $\kappa=3$ and a different second-order coefficient. The covariance identity $\operatorname{Cov}(\bar Y,S^2)=\mu_3/r$ is correct.

**Decisions.** The common shift cancels pathwise only for identical means, folds and weights, a shift shared across folds and final predictions, and a recalibrated scalar tail multiplier. At $\alpha=0$ keep the infimum or qualify threshold attainment for losses unbounded below. At $.95$ the atom calculation is sound. The two worlds imply a stronger minimax statement. If a randomized moment-only rule selects B with probability $p$, worst regret is at least $\max\{3.25889894p,\,0.1(1-p)\}$, hence at least $0.0970$. This directly prices the missing tail information.

---

# 6. Reversal and break-even economics

**Theorem 2 passes.** At each common history the policy kernel agrees across worlds. Gaussian affinity is constant over the chosen sites because $|\chi|=1$. The product affinity is $c=\operatorname{sech}(b)^{Nq_{\rm obs}/2}$. This proves the stated root-risk inequality. Use $q_{\rm obs}=r$ for raw batches and $r-1$ only when the entire history uses variance contrasts. The number of calls is fixed. For an equal-prior sign decision the same affinity implies

$$
P_{\rm err}\ \ge\ (1-\sqrt{1-c^2})/2 .
$$

This follows from total variation bounded by $\sqrt{1-c^2}$ via Cauchy–Schwarz. The balanced two-site variance comparison has exact error $F_{k,k}(e^{-2b})$, with $F$ the CDF and $k$ residual degrees of freedom per side. These are different statements.

The projection equality assumes a nonzero frozen direction in the true span. In a larger orthonormal dictionary with active set $S$ the exact residual is $b^2(q_{\rm pair}-\|v_S\|^2/\|v\|^2)$ for $v\ne0$. The same lower floor holds.

**Proposition 2 passes as accounting.** Preserve the distinct strict and weak thresholds, common integer budget, ex ante remainder rule, and the two-action location example. Explicitly impose no sharing of online histories on both competitors. With sharing, a direct policy can learn the common support over time and $H D_K(C_H)$ need not price its best performance.

For a feasible race with population risk $R_{\rm race}(C)$,

$$
D_K(C)\le R_{\rm race}(C).
$$

A genuine population loss to it at $B_t$ suffices to rule out a strict transfer advantage at every horizon. A win against that race alone cannot certify a win over the infimum. If the frontier is unattained, equality compares values only. If transfer optimizes over rules including “ignore archive,” its online regret cannot exceed the online-only optimum. A fixed fitted policy can lose.

---

# 7. Close the operational experiment

**The failed gate is decisive for release.** It is a development result on 150 templates, 30 classes and eight connected components. Preserve both aggregation schemes. Checks 3, 5 and 17 cleared their class point margins. Zero of 17 cleared the required one-sided upper-limit rule. For check 17 the class limit was $+0.00008087$ against zero. The two power screens failed. A zero lower bound on joint power would not prove zero power.

| Comparator | Ordinary gap | Conservative gap | Class upper limit |
|---|---:|---:|---:|
| Direct adaptive race | +0.077083 | +0.077637 | +0.089621 |
| Direct SAA | +0.071996 | +0.072554 | +0.084041 |
| Direct ES regression | +0.054556 | +0.055048 | +0.068101 |
| Nominal schedule | +0.036226 | +0.036799 | +0.055856 |
| Timed race | +0.074641 | +0.075142 | +0.086548 |

The last row uses TimedPrimary. Positive means higher normalized loss for the primary. The split-panel calculation cross-evaluates the primary quantile and uses the rival’s empirical minimum. It is intentionally asymmetric. A positive upper limit cannot establish statistically significant harm. For a formal reverse claim, reverse the roles and respect the dependence structure.

**Sunk comparison.** The ordinary $H=\infty$ gaps at $B_s=64,128,256$ are $+0.069719,+0.073121,+0.079407$. Report no crossing against the tested race on the observed grid. The report itself warns against identifying the optimum. Remove the handoff's claim of empirical proof that $m_\le=0$.

**Time and oracle.** There were 235/1,350 timed primary fallbacks (17.41%). The cap governs usable results at checkpoints. The moment diagnostic estimates moments and a pooled multiplier from $64\times4,096$ separate action paths outside the paid budget. It is a finite-panel benchmark. The observed $0.00041$ difference carries no certified oracle interpretation.

---

# 8. Correct four mechanism claims

## A. Observed sign disagreement

The function `_sign_rectangles` in `categorical_transfer.py` marks a rectangle when at least one estimated contrast has each sign. For $m$ independent continuous fair signs with zero true effect,

$$
P(\text{both signs})=1-2^{1-m}=0.99951171875\quad(m=12).
$$

Several all-12 fractions are $0.999498$–$0.999533$. Across estimable rectangles the reported fractions range from $0.512346$ to $0.993261$, with no estimable rectangles at $64/32$. The toy null is a counterexample to identification, not a fitted null for these dependent data. Marginal cells also average different activity backgrounds. Delete “native reversal prevalence.” Retain noisy sign disagreement. Any stronger interpretation requires matched backgrounds and independent estimation of reproducible signs.

## B. Call allocation and depth

`dev_gate.py` orders menu sites first. At $r_t=4$, fitting uses $2,816$, $2,048$ and $512$ calls, including 256 on-menu each. Across equally weighted budget cells the **ratio of summed counts** off-menu is $4,608/5,376=85.71\%$ during fitting and $4,608/6,912=66.67\%$ including finalist calls. The pool fraction $96.875\%$ is irrelevant to these counts. At $r_t=2,4,8$, fitting alone puts $128,256,512$ calls on-menu. Depth and exposure move together. Reducing $B_s$ also frees target budget.

## C. Common-shift cancellation

The ordinary skew-minus-raw contrast is $-0.002657$ and the conservative contrast is $-0.002623$. Neither identifies a common shift. Retain the algebraic test.

## D. Delayed access

The menu is reconstructible from nominal ranking in `feasible_pool.py`. The delayed comparison reuses the sunk decisions. It prices expiring capacity under an assumption and provides no independent test of information timing.

**Custody language.** The pre-outcome structural audit examined the corpus. Say “no confirmation outcome evaluation and no held-out cluster upload, per custody record.” Avoid “never accessed.” Keep exact-graph and WL fingerprint matches distinct unless graph isomorphism was certified.

---

# 9. A theorem linking design to regret

**Proposed addition.** This is an analytical construction derived after the handoff. It does not confer a win on the MMLIB policy.

Take $K=D=128$ prespecified disjoint Walsh pairs in $d=256$. Draw the archive support $J$ uniformly. Use Theorem 1C with $b=0.4$, $M=48$, $B_s=256$, $r_s=8$, $n=32$, arbitrary positive per-task scales and independent fair task signs. The paid archive costs $A=12,288$ calls. Each deployment gets $B_t=32$ independent raw draws. Both policies know the model and receive no other deployments’ target feedback.

Partition the pairs and actions into $L$ equal groups using maps $g$ and $h$. Construct distinct menu rows so that

$$
\chi_j(x_k)=1-2\,\mathbf 1\{g(j)=h(k)\}.
$$

Choose the first bit in each pair freely and the other to give the required product. The target inherits $J$ with probability $\rho$ and otherwise redraws $J'$ uniformly, including possible coincidence. Draw a fresh fair target sign $\sigma$. At any permitted query $x$ return $N(0,\exp[\sigma b\chi_{J'}(x)])$, where $J'=J$ on inheritance. The two CVaRs differ by

$$
\Delta=\frac{\phi(\Phi^{-1}(.95))}{.05}(e^{b/2}-e^{-b/2}).
$$

Normalize regret by $\Delta$. Decode one archive pair by invariant MAP. Sample 16 times in its predicted group and 16 times in a uniformly chosen other group. Pick the smaller unbiased sample variance. With $P_g$ the archive group error against $J$, this policy has **exact risk**

$$
\frac{R_A}{\Delta}= e+\left(\frac12-e\right)\frac{L-2}{L-1}
\left[\rho P_g+(1-\rho)(1-1/L)\right],
\qquad e=F_{15,15}(e^{-0.8}).
$$

If either tested group is correct, the sign comparison errs with probability $e$. Otherwise both groups have the same response law and average regret $1/2$ over the fair sign. A wrong first group misses again with probability $(L-2)/(L-1)$.

---

# 10. A strict two-sided crossing

Use $L=128,\rho=1$. All risks below are in units of $\Delta$. Theorem 1C gives $T=112$ and $P_g\le127(0.366903166)^{48}<1.60\times10^{-19}$. The policy on page 9 costs at most $0.066249$ in normalized regret.

**One deployment.** Even revealing the correct support leaves a fresh sign decision. The adaptive raw affinity is $\operatorname{sech}(.4)^{16}$. Thus every archive-assisted policy limited to 32 target calls has regret at least

$$
\frac{1-\sqrt{1-\operatorname{sech}(.4)^{32}}}{2}>0.021078 .
$$

Direct gets $12,320$ calls. Take 96 per action and choose the smallest sample variance. When one action is good, union bound over 127 rivals. When one is bad, it must beat one specified good action. The average error is at most $64F_{95,95}(e^{-.8})=0.00396050$. Direct wins even against optimal use of this fixed archive.

**Repeat deployments.** Under the positive sign, precisely one group is good. Couple a direct search to an all-high-variance simulator until it visits that group. On the null path, at most $C$ visits and one final guess can cover the uniform hidden group. Consequently

$$
D_K(C)/\Delta\ \ge\ \tfrac12[1-(C+1)/L]_+ .
$$

At $H=256$, $C=80$ gives $0.18359375$. The transfer policy wins against **every** menu-only rule. At $H=156$, $C=110$ already gives $0.06640625$. Hence $2\le H^\star(m_\le)\le156$ for this policy, without identifying the exact crossing.

**Matched falsifier.** For $L=2$, the two groups have opposite signs for every pair. The fresh fair polarity absorbs the group orientation. Conditional on any archive, the complete target menu response law is unchanged. A direct rule can simulate an independent archive as randomization. Its optimum at $B_t$ is at least as good as transfer. This holds with the same $K,B_t$ and every $\rho$.

---

# 11. Stress the economic interpretation

## Let direct methods probe the whole cube

At $L=128$, condition on the positive sign and even reveal that sign to direct. A correct decision identifies $J'$. For any history and chosen probe, write $Z=b\chi_{J'}(x)\in\{-b,b\}$. Gaussian maximum entropy and Hoeffding’s lemma give, using natural logs,

$$
I(J';Y\mid\text{history},x)
\le \tfrac12(\log E e^Z-E Z)\le b^2/4 .
$$

The action kernel adds no information conditional on the history. The chain rule and Fano’s inequality give the unrestricted direct lower bound

$$
D^{\rm cube}_K(C)/\Delta \ge
\tfrac12[1-(Cb^2/4+\log 2)/\log K]_+ .
$$

It is $0.09881256$ at $C=80$, still above $0.066249$. The one-use direct rule is also feasible here. Shared random shocks across probes, online learning across clients and target side information would require new experiments and bounds.

**A stronger direct control.** On iid uniform cube probes, decode the full signed support by MAP, then choose its optimal group. With $u=\operatorname{sech}(.4)^{1/2}$, the opposite polarity on the same support has affinity $u^C$. Each different signed support has affinity $[(1+u)/2]^C$ by pairwise independence. A union bound yields
$$
D^{\rm cube}_K(C)/\Delta\le u^C+254[(1+u)/2]^C.
$$
At $H=26$, $C=504$, this is $0.015160$ or less, below the genie lower bound for transfer. At $H=220$, $C=87$, Fano gives $0.0699586$ or more. Thus the unrestricted strict crossing for the same fixed transfer policy lies in $[27,220]$ at $\rho=1$. These are sufficient bounds, with no claim of exact optimality.

## How much inheritance is enough?

At $L=128$, write normalized risk as $a_0-s\rho$ from page 9. Here $a_0=0.4932226332$ and $s=(1/2-e)(126/127)(127/128-P_g)$. The marginal direct problem does not depend on $\rho$. For $s>0$ transfer beats a normalized direct risk $d$ exactly when $\rho>(a_0-d)/s$. Treat endpoints and ties literally. At $H=256$, $\rho\ge0.726$ suffices for menu-only and $\rho\ge0.924$ for arbitrary probes. These are sufficient conditions from lower bounds.

## Timing and cheaper archives

With expiring capacity set $pA=\Delta$ as a transparent illustration. At $L=128,\rho=1$, one use cannot repay this price, since random choice costs $0.5\Delta$ on average. Four uses yield at least $0.21938\Delta$ net value by the $C=32$ menu bound. Separately, only 12 sources already give error below $0.067005$ at $H=64$ versus the same $C=80$. The 48-source witness does not optimize archive size.

---

# 12. Study 3 preregistration proposal

**Question.** In the unproved interior, how much inheritance is needed to outperform a direct policy that knows the exact observation law? The two endpoints are deductions. Label those cases as positive and negative controls, with no p-values attached.

**Primary comparison.** Lock $L=128$, $H=64$, $\rho=0.9$, menu-only. Report the best named control versus the fixed archive procedure. The unrestricted sensitivity uses this same point. The scientific result is the risk curve and its uncertainty even if the primary is inconclusive.

## Fixed design

- Use pages 9–11. Keep $K=128$, $B_t=32$, $b=.4$, $B_s=256$, $r_s=8$ and $M=48$. Take $L=2,8,32,128$. Use $\rho=0,.5,.75,.9,1$ and report the continuous threshold. Keep $M=12$ as a prespecified cheaper reference evaluated by (7).
- In advance access, report $H=1,4,16,64,256,\infty$. The corresponding paid direct capacities are $12,320,3,104,800,224,80,32$. The analytical bounds apply at every horizon. Simulate menu-only $C=800,224,32$ for $L=8,32,128$, plus the single unrestricted sensitivity on page 13. Report unsolved cells as intervals. Include $L=2$ by exact decision equivalence.
- In delayed access, draw an independent random balanced partition and assign the action labels **after** archive construction. No target simulator is available before this reveal. Offline capacity expires. Compute $G$ from $C=32$, then report the price ceiling $HG/A$ and the illustrative price on page 11. A sunk archive has zero incremental price. A timing comparison reusing draws is one coupled calculation.
- Each target call generates an independent Gaussian outcome. Charge each action evaluation once. No shared shocks within a policy. For reproducibility use $\lambda_s=\exp[0.5(-1)^s]$. Use independent costed streams per action, with common prefixes for paired rules. Key the generator by immutable study ID, cell, outer draw, stream type and query index. Unit-test that algorithms never see hidden draws. Direct sees the actual menu and knows $b$ and the zero mean. Archive learning uses sample variances. The comparator gets the full raw target data.

**Efficiency.** Since the marginal target law is unchanged by $\rho$, estimate each direct risk once. Evaluate transfer through the exact risk in §9 with $0\le P_g\le P_e$ bracketed by (7). This integrates out sampling uncertainty on the archive side. A small independent simulation of the decoder is a code check only. No claims about accuracy of the bound may be inferred from observing zero errors.

---

# 13. Direct competition and stopping

**Do not port the old race.** Its sub-64 fallback and the surrogate’s 512-call finalist reserve make them unsuitable here. Collapse duplicate groups first. Both the direct and transfer policies may return any group. Use a random order independent of the hidden state for all ties.

1. **Matched target-only control.** Choose two distinct groups uniformly, use exactly 16 draws per group and the variance test. Its risk is $a_0$. Extra capacity may be ignored. Include this exact value in every comparison.
2. **Balanced likelihood rule.** Spend $C$ calls in repeated round-robin order over the groups, truncating the final round. Update the $2L$ hypotheses (special group, polarity) with the known raw Gaussian likelihood and uniform prior. Return the group with maximum posterior probability of low variance, including untested groups.
3. **Adaptive likelihood rule.** Update the same posterior after every observation. Sample the group with posterior low-variance probability closest to $1/2$. Break ties by fewest calls then frozen order. Use the same final rule. This is an admissible heuristic.
4. **Two-stage direct race.** In the first $\lfloor C/2\rfloor$ calls follow the balanced rule. Retain the top $\min(8,L)$ groups by low-variance probability. Balance remaining calls over finalists and recompute the posterior with all data. Permit any final group.

**One unrestricted sensitivity.** At $L=128,C=224$ ($H=64$), add two direct policies. Use iid cube rows for one. For the other, at each step sort groups by decreasing $|d_j|$, with $d_j$ the posterior mass on $(j,+)$ minus that on $(j,-)$. Choose each character sign to minimize the running absolute sum $|\sum_j d_j\chi_j|$, breaking ties with independent fair bits. Disjoint pairs realize all choices. Both return the menu action most likely to have low variance. Include the menu-only rules in this richer class as well.

**Precision and decision.** For each simulated cell take 16,384 independent outer draws of support, sign, menu and observations. Pair policies within draws. For the 29 stochastic risks, simultaneous two-sided Hoeffding half-width is $\sqrt{\log(2\cdot29/.05)/(2\cdot16384)}<0.014675$. Clip to $[0,1]$. Take minima of respective endpoints including the exact control. This covers the best named rule's expected risk.

Declare a material gain only if the lower risk bound for the best control exceeds the transfer upper bound by $0.02$ gap units. Reverse the bounds for a material loss. Otherwise report unresolved. This is a proposed study tolerance, independent of the MMLIB margin. Report all values. No extra seeds, adaptive grid, replacement policies or new application after inspection.

---

# 14. Prior art and novelty

**The 14 rows are useful scope notes. They do not establish priority.** Retain the following boundaries and add the closest missing competitors. The review concerned estimands and claims, with targeted source checks. It is not an exhaustive priority search.

- **Rows 1–3.** [Breslow and Lin](https://doi.org/10.1093/biomet/82.1.81) address small dispersion under canonical links. [Katsevich](https://arxiv.org/abs/2306.07262) treats skew adjustment more generally. [Chow](https://arxiv.org/abs/2201.11013) supplies the scaled Dirichlet law. Add [Lee and Nelder](https://academic.oup.com/jrsssb/article/58/4/619/7027935) and [Ning, Hui and Welsh](https://www3.stat.sinica.edu.tw/statistica/fp/SS-2023-0343.html). Sell the fixed-shape Gamma log-link sign result and its particular cubic remainder.
- **Rows 4–6.** Wang–Chen, Binois et al. and Lanteri et al. belong. Add [Goos, Tack and Vandebroek](https://doi.org/10.1016/S0378-3758(00)00156-7) on optimal designs using sample variances and [Sun, Apley and Staum](https://ideas.repec.org/a/inm/oropre/v59y2011i4p998-1007.html) on bounded inner replication for conditional-expectation variance. Add [Li, Liu and Ying](https://doi.org/10.1214/16-AOS1532) for composite Chernoff indices. Claim the explicit normalization penalty and the two limit orders under a common criterion. Profiling the task scale coincides up to factors with the invariant likelihood for fixed polarity. A sum of profile likelihoods need not equal the profile of the mixture.
- **Rows 7–8.** A ranking-and-selection review and GP-OCBA miss the closest work. Add [Hong and Jiang](https://ideas.repec.org/a/wsi/apjorx/v36y2019i06ns0217595919400153.html), [Liu et al.](https://doi.org/10.1080/24725854.2021.2018739) and [Keslin et al.](https://doi.org/10.1287/opre.2023.0378) on offline simulation, constrained online use and contextual selection.
- **Rows 9–14.** Retain Goh–Hall, Bertsimas et al., Peng–Chen, Khayyer et al., Troop et al. and the ES regression family for applications, moment ambiguity and controls. Separate two-step ES from joint estimation. Avoid novelty claims about project CVaR, known-moment ambiguity or the basic regression.

**Add an economics row.** [Offline best-arm identification](https://arxiv.org/abs/2306.09048), [biased offline data](https://proceedings.mlr.press/v286/yang25b.html), [active anomaly detection](https://arxiv.org/abs/1403.1023) and [expected net benefit of sampling](https://doi.org/10.1016/j.jval.2020.01.004) are close precedents. The proposed contribution couples common-support recovery to a fresh polarity and a priced deployment frontier. The fixed-policy gain can be negative. It is distinct from optimally used information value.

---

# 15. Release checklist for the writing team

**P0. All are required for the acquisition-title route.**

1. **Freeze the evidence.** Record the full review and evaluation commits, raw-to-summary manifest, tuning and timing namespaces, compiler, environment, and immutable gate receipt. Distinguish the MMLIB producer digest `92847d38…43ce` from the Phase-0.5 source digest `320e4ad9…c972`. Reconcile the theory file’s 683 lines and 30 test functions / 71 collected cases with the stale 679 / 54 labels. Preserve the full-suite 290-pass record separately.
2. **Sign the seal.** Keep the split, DAG grouping and access protections. Record structural preprocessing separately from outcome evaluation. Preserve `joint_gate_passed = false` and `confirmation_release_ready = false` indefinitely. No confirmation access is needed for release.
3. **Repair the claims.** Commit the errata on pages 2–8. Retain the Phase-0.5 lattice failure and spectral retirement. Separate the probability models, stopping rules and budget units of the two completed studies.
4. **Review and freeze Study 3.** Independently verify the new bounds and disclosure assumptions. Hash the protocol, exact estimator and controls, run manifest, sample counts, dependencies and decision rules before any outcomes. Test hand-enumerable cases for both signs, duplicates, posterior normalization, missing groups, budget truncation and delayed access. Forbid target-history pooling.
5. **Report once.** Reproduce the exact moment table and economic endpoints separately from the exploratory and predeclared results. Account for every seeded draw and failed run. Verify the counts, intervals and decisions from saved results in a read-only replay. Keep nulls and inconclusive comparisons. No success requirement.
6. **Hand off.** Supply a result-to-artifact index, equation-to-assumption map, prior-art changes, one frozen release ID and disposition of every material audit item. Then set `code_stage_complete = true` for that ID.

**P1.** Put the conditional-design rate in the appendix if independently checked. Put direct selection and transfer on one budget axis. Use “When Is a Simulation Archive Worth Acquiring?” with a subtitle delimiting the model. If the additional study is declined, explicitly narrow the scope to replication design and a failed operational transfer test.
