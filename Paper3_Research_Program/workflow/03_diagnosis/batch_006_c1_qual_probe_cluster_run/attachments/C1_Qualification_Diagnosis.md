# Candidate 1 (ECPF-SCBO): strategic qualification diagnosis

**Decision: terminate Candidate 1 in the current OR / MS / NeurIPS qualification funnel and advance Candidate 3.**

The decisive problem is not merely failure to outperform an uncertified comparator. Independent checks contradict the handoff's strongest claims about productive pruning and the absence of a midpoint artifact. The certification implementation remains useful infrastructure. The current evidence does not qualify a distinctive top-venue allocation mechanism.

## Evidence scope and provenance

- Repository: https://github.com/erzhu419/KG_op
- Published commit: `c0976fffcf5a24461d98ef17868008afd33b312e`.
- Audited run commit: `41e73a86123175f40b37b13702806df77d541ec1`.
- The attached summary and the checked-out published summary are byte-identical: SHA-256 `c5681d43e82803cb89e29378988c544b059f3cb31785f6fce9d3f88d1a9f51cb`.
- The optimizer, model, and benchmark sources are unchanged between those commits. The review did not modify tracked repository files.
- The review independently reran the 15 ECPF ServiceNet/Regime B runs. Candidate counts, terminal mean, AUC mean, and mean per-run candidate cost match the published summary exactly.
- A separate, fresh, fixed-size population check evaluated the ServiceNet/Regime A midpoint. It is an off-budget diagnostic, was not supplied to any optimizer, and does not replace the frozen v1 scoring.
- This is not a claim to have independently re-executed all 300 original arm runs or re-audited every original remote receipt.

Key frozen sources:

- [Summary](https://github.com/erzhu419/KG_op/blob/c0976fffcf5a24461d98ef17868008afd33b312e/Paper3_Research_Program/candidate1_progressive_fidelity/experiments/c1_qual_probe_summary.json).
- [Optimizer and scorer](https://github.com/erzhu419/KG_op/blob/41e73a86123175f40b37b13702806df77d541ec1/Paper3_Research_Program/candidate1_progressive_fidelity/src/optimizers/ecpf_arms.py).
- [Benchmarks and analytical bounds](https://github.com/erzhu419/KG_op/blob/41e73a86123175f40b37b13702806df77d541ec1/Paper3_Research_Program/candidate1_progressive_fidelity/src/benchmarks/stochastic_ops_benchmarks.py).
- [Aggregation and gates](https://github.com/erzhu419/KG_op/blob/41e73a86123175f40b37b13702806df77d541ec1/Paper3_Research_Program/candidate1_progressive_fidelity/experiments/run_c1_qual_probe.py).
- [Betting and GP implementation](https://github.com/erzhu419/KG_op/blob/41e73a86123175f40b37b13702806df77d541ec1/Paper3_Research_Program/candidate1_progressive_fidelity/src/models/betting_cs_and_hetgp.py).

## 1. Findings that change the strategic decision

### 1.1 The ServiceNet/Regime A midpoint is not established infeasible

The frozen 10,000-scenario holdout reports midpoint constraint 1 as `+0.0045969708`. Its standard error is approximately `0.00760958`: the estimate is only 0.60 standard errors above zero. Nevertheless, the scorer declares it infeasible and replaces its objective `16.755967` with `-66`.

An independent check used the unchanged simulator, the fixed policy `x=0.5` in all 28 augmented coordinates, `numpy.random.default_rng(736119503)`, and exactly 10,000,000 scenarios in 100 chunks of 100,000. Results:

| Quantity | Independent estimate |
|---|---:|
| Objective | 16.6874696678 |
| Constraint 1 | -0.0026264612 |
| Constraint 2 | -0.1403456509 |
| Cheap constraint | -0.375 |

The exact supports at this point are `[-0.23, 2.97]` and `[-0.235, 0.57]`. With per-constraint error probability `0.005`, the fixed-sample Hoeffding upper bound is

\[
U_j=\bar G_j+(b_j-a_j)\sqrt{\frac{\log(1/0.005)}{2n}}.
\]

It gives `U_1=-0.0009794219` and `U_2=-0.1399313176`. Both are negative; a union bound gives joint coverage at least 99%. A valid empirical-Bernstein calculation also gives negative upper bounds, `-0.0018012136` and `-0.1400971684`. These calculations need neither Gaussian observations nor a Student-t approximation. See Maurer–Pontil, Theorems 1 and 4 [R1].

**The handoff's population claim that all reference policies are strictly infeasible is contradicted by strong independent finite-sample evidence.** Consequently, “zero trivial-policy artifact” is not a defensible conclusion.

The reported ECPF terminal mean in this cell is `2.5612478`. Replacing the falsely floored reference value by its independently estimated feasible profit reverses the point comparison: `2.56125 - 16.68747 = -14.12622`. This is a diagnostic comparison, not a new equal-budget experiment or a statistically established superiority claim for the midpoint. The midpoint did not receive a free 10-million-sample operational certificate. The optimizer's 15-run uncertainty also remains substantial.

The frozen v1 metric is reproducible as a finite-pool score. That does not make its reference label population truth. Defining the target to be that particular 10,000-point pool would change the population-expectation problem stated in the theorems.

### 1.2 The apparent 2.22-times throughput cell is driven by a failed run

The reproduced ServiceNet/Regime B candidate counts for seeds 0 through 14 are:

`649, 49, 48, 58, 52, 43, 46, 47, 47, 46, 52, 47, 53, 47, 48`.

| Statistic | Reproduced result |
|---|---:|
| Mean candidate count | 88.8 |
| Median candidate count | 48 |
| Seed 0 candidate count | 649 |
| Seed 0 certified incumbents | 0 |
| Seed 0 terminal utility and AUC | -66, -66 |
| Other 14 runs' mean count, diagnostic only | 48.7857 |
| Mean terminal utility, all 15 runs | 13.8005961795 |
| Mean AUC, all 15 runs | -7.6153986584 |

Keep seed 0 in all performance comparisons. Its exclusion here only explains the misleading mean. The successful runs did not typically explore twice as many designs as Full-R; their counts are roughly 20–22% larger than 40.

Candidate-pooled cost is also misleading. `40960 / 88.8 = 461.26`, whereas the mean of the 15 run-level costs `40960 / N_seed` is `791.97`. The failed high-throughput run receives disproportionate weight in the pooled telemetry.

### 1.3 Most showcased Certificate A events are analytical exclusions

In the reproduced ServiceNet/Regime B cell:

- Total Certificate A prunes: **810**.
- Prunes with an already-positive exact lower constraint bound: **696**, or **85.93%**.
- These 696 all stop at the first 32-sample rung.
- Seed 0 supplies **635/810** A prunes, including **620** deterministic exclusions.
- Only **114/810** A prunes are not explained by the deterministic lower-bound test.

The RU observable satisfies

\[
G_j(x,\eta_j,\omega)\ge w_j\eta_j-\tau_j.
\]

Thus `w_j * eta_j > tau_j` establishes infeasibility before any simulation. For the first constraint, this is simply `eta_1 > tau_1`. Every arm should receive the same free precheck or an equivalent restriction of its admissible threshold domain.

The current candidate-generation cheap filter checks the resource constraint but omits this available condition. ECPF discovers these impossible designs after 32 samples; Full-R can spend 1,024. That differential is an implementation asymmetry, not evidence of powerful statistical sequential elimination. It does not require intentional cheating to undermine the interpretation.

The handoff's causal claim that large-scale pruning creates the best cell's success is therefore unsupported: the bulk of the apparent throughput comes from an unsuccessful run, and the bulk of the pruning comes from facts already known analytically.

### 1.4 Full-R stops include already-certified candidates

In the same replay, **65 of the 410 `full_R` stops have `certified_feasible=True`**. Therefore, the handoff's statement that all such candidates were neither pruned nor certified is false.

The optimizer caps incumbent pairing at 128. Promotion always requires a strictly positive paired mean, even when the win test previously crossed. Hence

\[
r_{\rm pair}=128,\quad\bar D_{128}\le0
\quad\Rightarrow\quad
\text{no later candidate-only rung can permit promotion under that incumbent.}
\]

Additional candidate samples do not change the frozen paired mean. They can help the surrogate or trigger A, but cannot overcome the promotion veto.

A minimal deterministic witness using the unchanged engine produces a second candidate with `reps_x=1024`, `reps_inc_paired=128`, `certified_feasible=True`, `promoted_to_incumbent=False`, and `stop_reason=full_R`. This is a real allocation defect. Repairing it is not a novel inference theorem.

### 1.5 The positive AUC results are real, but do not isolate the proposed mechanism

Under the frozen metric:

| Comparison | Inventory | ServiceNet |
|---|---:|---:|
| AUC gain vs Certified-Full-R | +7.56 [0.21, 15.37] | +17.36 [8.90, 27.11] |
| Terminal gain vs Certified-Full-R | +1.08 [-7.52, 10.36] | +0.73 [-13.09, 17.31] |
| AUC gain vs Certified-Fixed | +30.75 [21.74, 39.87] | +41.49 [31.48, 51.16] |

But Certified-Fixed spends 75% of its budget before verification starts. Its early certified-incumbent AUC is structurally suppressed. Certified-Full-R records incumbent events after the full evaluation rather than releasing certificates along the same rung schedule. Consequently, the AUC contrasts combine earlier information release, different allocation, different incumbent replacement, and the deterministic-filter issue.

The necessary controls would include early-reporting Full-R, interleaved low-r/verification, and identical analytical prefilters. Their absence does not prove all observed AUC gains would vanish; it prevents attribution of those gains to a distinctive statistical pruning mechanism.

The gate's alleged terminal noninferiority is also not a test. `wins_auc_and_not_worse_at_end` checks a positive AUC lower confidence bound and a nonnegative terminal **point mean**. A terminal CI extending to -13.09 is not evidence of noninferiority.

The domain contrasts contain 15 balanced paired seed blocks, not 30 independent observations. Increasing bootstrap resamples to 100,000 does not increase that information. The formal JSON has three passing gates and one failing gate; “3.5/4” is a post-hoc narrative subdivision.

## 2. Section 4 Question 1: fixable bottleneck or fundamental ceiling?

**There are fixable implementation defects and a genuine local information barrier. Neither establishes a universal 30D impossibility theorem. The strategic research candidate should nevertheless be terminated.**

Dimension does not appear in the single-candidate bounded-mean test. Its difficulty depends on the actual gap, variance, support, testing level, and available replications. High-dimensional adaptive search affects which candidates arrive and how many testing opportunities consume alpha; it does not by itself prove a three-to-five-times screening ceiling.

Conversely, the 1,533 naive suboptimality prunes do not quantify safely available headroom. They arise on different adaptive candidate and incumbent trajectories and may include wrong eliminations. They cannot be substituted into an exact-test savings calculation.

The current package is not qualified for OR/MS/NeurIPS. Its mathematical ingredients are established: RU lifting, bounded betting inference, high-dimensional constrained BO, heteroscedastic surrogate design, and CRN comparisons. Combining them can still be useful, but needs a demonstrably distinctive allocation insight or compelling operational results under strong controls. Neither survives this qualification evidence.

Relevant close prior art is more challenging than the brief acknowledges. Healey, Andradottir and Kim already use dormancy to suspend sampling of constrained systems [R2]. Shi et al. study finite-budget feasibility allocation [R3]. Binois et al. explicitly trade replication against exploration with a heteroscedastic GP [R4]. Pearce et al. integrate CRN into BO [R5]. These papers do not implement the identical setting, but make “exact C plus suspension” insufficient as a novelty claim.

### Theory corrections

**Theorem 1:** The conditional fresh-stream / predictable-betting / IUT / alpha-spending structure is a defensible route to run-wide feasibility error at most 0.05. It does not promise zero error. The original empirical scorer audits incumbent events, not every receipt marked certified. Zero detected violations under a 10,000-sample classifier is narrower than the theorem's event.

**Theorem 2:** RU projection equivalence is established and useful. At fixed x and eta, the fixed-n lifted average avoids the plug-in minimization bias. This does not make a selectively stopped average or `s_tau^2/tau` unbiased. All five arms already use the augmented RU coordinates, so their differences cannot establish a unique CVaR-bias-removal benefit for ECPF.

**Theorem 3:** A conditional per-test stopping bound does not prove global search dominance, positive terminal gain, or rejection at 32–64 samples. The dominance subsection is not justified by the supplied stopping argument. For equal marginal variances, independent-pair variance is `2*sigma^2`, CRN variance is `2*sigma^2*(1-rho)`, and their ratio is `1/(1-rho)`, not the claimed `4/(1-rho)`. Any additional cost factor needs an explicitly defined comparator.

The tested variables are bounded and often clipped. The theorem should not be presented as exact inference for arbitrary unbounded heavy tails. The custom four-grid MAP/LOO GP is also not automatically interchangeable with the canonical fully Bayesian SAAS algorithm simply because it uses related shrinkage priors.

## 3. Question 2(i): can tighter CRN, EB, or Studentized tests rescue B?

### A genuine distribution-free information barrier

Take differences supported in `[-210,210]`. Consider the apparently easy alternative `D=-5` deterministically. An allowed mean-zero null has

\[
P_0(D=-5)=210/215,\qquad P_0(D=210)=5/215.
\]

Under the null, the probability of seeing the same all-negative 128-prefix is `(210/215)^128 = 0.0491979330`. The actual first-slot B threshold is 3660, so its level is `delta=1/3660`.

If any exact test rejects by 128 with probability q on the deterministic alternative, the null yields that same data path with probability 0.0491979330. Therefore

\[
0.0491979330q\le1/3660,
\qquad q\le0.00555357.
\]

**Even an optimal randomized test cannot exceed about 0.56% power on this alternative by 128 observations while being valid over that entire bounded class.** An always-rejecting rule on the constant negative path requires at least 349 samples. Under the current 0.75 factor clamp, even ideal maximum-factor growth needs at least 464. Later proposal levels are smaller still.

This is an information limitation, not merely loose analysis. Studentization cannot erase an admissible rare-positive-contamination null.

### Which replacements are legitimate?

- Exact analytical CRN-envelope tightening is legitimate when it covers every possible scenario and is fixed before observing that candidate's stream. Sample extrema, empirical quantiles, or learned Lipschitz constants are not exact supports. Clipping the paired difference changes its mean unless corrected.
- Valid empirical-Bernstein confidence sequences are legitimate alternatives. The existing ONS betting method is already variance adaptive; changing the test name is neither a guaranteed power improvement nor a new research mechanism [R6]. Selecting the most favorable of several tests requires a valid mixture or error allocation.
- Wang–Ramdas' exact t-process setting is Gaussian with unknown variance [R7]. Shared randomness does not make these skewed, capped, rare-shock differences Gaussian or conditionally symmetric. An empirical normality test cannot establish the needed exact assumption.
- Perez-Ortiz et al.'s invariant testing construction has model and filtration conditions [R8]. It is not a distribution-free escape. A fixed-threshold crossing restricted by futility remains a subset of a valid crossing event; more elaborate optional composition must respect the relevant filtration.
- Separating `alpha_prune` from `alpha_feas` is mathematically allowed. Raising pruning risk does not affect C if C is unchanged, but weakens the safe-elimination claim. Arbitrary GP pruning is a resource-allocation heuristic, not an exact A/B certificate.

**Answer:** exact improvements may be possible for particular simulator pairs. The handoff does not identify a principled replacement that eliminates the proven range/cap barrier or restores a distinctive paper contribution.

## 4. Question 2(ii): does futility preserve C, and is that a rescue?

**Yes, futility can preserve C. No, it does not preserve a global desirable-contender retention claim, and it does not rescue this research candidate.**

Fix the candidate and RU thresholds before its fresh stream. Allocate its feasibility level predictably and require

\[
\sum_t\delta_{t,C}\le0.05.
\]

Keep the original valid one-sided processes. Certify only when every constraint test has crossed its threshold. For any truly infeasible candidate, at least one true null must be rejected before C certifies it. Conditional IUT validity bounds this by `delta_t,C`; summing across candidates gives familywise error at most 0.05.

Observed-data futility, GP-based suspension, or resource reallocation can coexist with this proof. They must not retrospectively change alpha, reuse an old stream for a newly optimized eta without valid adjustment, or reset and retry tests for free. Reinvesting saved samples creates new tests, so the new run's error event is not literally a subset of the old run's event. The alpha ledger, rather than informal monotonicity, protects the new algorithm.

Theorem 1(3) explicitly concerns elimination by A or B. A rule retiring a candidate because its estimated constraint is positive at 256 can discard a truly feasible and superior candidate. Call it `RETIRED_FOR_ALLOCATION`, not `CERTIFIED_INFEASIBLE` or `CERTIFIED_SUBOPTIMAL`. At or near a constraint boundary, a strong uniform finite-horizon retention guarantee requires separation assumptions or more samples.

### Two precise, valid engineering rules

**Frozen-comparison retirement:** at the 128-pair cap, if the paired mean is nonpositive, the current implementation cannot promote later under the fixed incumbent. Retiring there preserves that candidate's eventual promotion decision under the old rule, but changes GP information and subsequent search. It does not prove true suboptimality.

**Certificate reachability retirement:** for C with support `[L_j,U_j]`, `L_j<0<U_j`, and clamp c, any future observation increases wealth by at most

\[
q_j=1+c(-L_j)/U_j.
\]

If the constraint has not previously crossed its threshold and

\[
\log M_{j,r}+(R-r)\log q_j<\log(1/\delta_{t,C}),
\]

then no possible continuation can certify it under this exact test before R. Retiring it loses no possible certificate under that fixed test/horizon. This uses current wealth, while separately checking whether the running maximum already crossed. It still does not establish population infeasibility.

These rules are cleaner than treating `hat_g>0` as a certificate of futility. They are repairable allocation choices, not evidence of a new statistical principle. More aggressive predictive conditional-power rules remain heuristics unless their predictive law and error claim are proved.

The promised 120–200 candidates also lacks a ledger justification. At total budget 40,960, 120 designs require average charged cost at most 341.33; 200 require at most 204.8. Stopping every candidate at 512 yields at most 80, before pairing. A 256-candidate / 128-incumbent pattern costs 384 and supports only about 106.7 designs. More proposals matter only if they lead to better decisions; the 649-candidate failed run is the direct counterexample.

## 5. Question 2(iii): is Gate 1b a fair requirement?

An exact-safety method does not logically need to beat every uncertified method on early utility. Equal-safety competitors should be primary, and uncertified Full-R can remain a transparent risk–utility contrast.

But an explicitly labeled uncertified comparator is not cheating. Its violation frequency is an observed limitation, not permission to alter the metric after seeing the result. The current AUC already assigns `-66` to infeasible incumbents and to abstention. Calling a replacement “safety-penalized AUC” does not create a new comparator unless the penalty actually changes; such a change would require a prospectively justified decision loss.

The frozen Gate 1 failure remains a failure. Reclassifying Gate 1b prospectively would not fix the other problems: the contradicted midpoint premise, deterministic-filter advantage, failed-run throughput artifact, reporting delays, absence of terminal superiority, and insufficient novelty.

## 6. Final strategic disposition

There is no demonstrated universal impossibility theorem against certification-aware BO. There is also no longer a qualified empirical lead supporting a bounded rescue of this Candidate 1 thesis.

Another round would need to repair analytical prefiltering, frozen incumbent comparison, certificate reporting, verification timing, held-out feasibility assessment, noninferiority testing, and contribution attribution together. Adding known dormancy or predictive futility would then begin a substantially new mechanism search. That is not a small final upgrade to an almost-qualified candidate.

Preserve the exact-C component, fresh-stream design, budget ledger, deterministic replay, and corrected negative findings as infrastructure. Archive the current research candidate and advance Candidate 3 under its own prospective qualification question. This decision does not certify Candidate 3's success. No repository archival or branch mutation was performed as part of this review.

## References

- [R1] Maurer and Pontil, *Empirical Bernstein Bounds and Sample Variance Penalization*, COLT 2009, Theorems 1 and 4. https://www.learningtheory.org/colt2009/papers/012.pdf
- [R2] Healey, Andradottir and Kim, *Efficient comparison of constrained systems using dormancy*, EJOR 224(2):340–352, 2013. https://doi.org/10.1016/j.ejor.2012.08.012
- [R3] Shi et al., *Dynamic Sampling Allocation Under Finite Simulation Budget for Feasibility Determination*, INFORMS Journal on Computing 34(1):557–568. https://pubsonline.informs.org/doi/10.1287/ijoc.2020.1057
- [R4] Binois et al., *Replication or exploration? Sequential design for stochastic simulation experiments*. https://arxiv.org/abs/1710.03206
- [R5] Pearce, Poloczek and Branke, *Bayesian Optimization Allowing for Common Random Numbers*. https://arxiv.org/abs/1910.09259
- [R6] Waudby-Smith and Ramdas, *Estimating means of bounded random variables by betting*. https://arxiv.org/abs/2010.09686
- [R7] Wang and Ramdas, *Anytime-valid t-tests and confidence sequences for Gaussian means with unknown variance*. https://arxiv.org/abs/2310.03722
- [R8] Perez-Ortiz et al., *E-statistics, group invariance and anytime-valid testing*, Annals of Statistics 52(4):1410–1432, 2024. https://doi.org/10.1214/24-AOS2394

STRATEGIC_VERDICT: KILL_C1_ADVANCE_C3
