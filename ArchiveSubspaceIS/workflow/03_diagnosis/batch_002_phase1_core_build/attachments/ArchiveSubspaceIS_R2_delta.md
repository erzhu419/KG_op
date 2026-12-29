# ArchiveSubspaceIS | Round 2 delta decision

**GO for a narrow Phase 2 development study. HOLD sealed confirmation.** Retain the title *When Should a Simulation Archive Guide Rare-Event Sampling?* and preserve the original v1 and v2 scorecards, including failures.

[Run 343f1f58](https://github.com/erzhu419/KG_op/commit/343f1f58b407a5af2ae3838728d718c8a821e12e) · [Dossier 27ffed30](https://github.com/erzhu419/KG_op/commit/27ffed306318db99304eb7fcb34a9c5ec90af407) · Batch `50d1912e`. The attached dossier matches the Git blob and the manifest hash begins `49e2afa341d67d4b`. I independently replayed the three named IEEE cases from source, including a refit of the 49,152-draw archive, and evaluated the 27 exact-null model bounds. The remaining empirical comparisons rely on the supplied results. Local NumPy 2.3.5 and SciPy 1.17.0 differ from the cluster versions. No sealed inputs, remote executions or repository edits were used.

## 1. Two corrected diagnoses

### Exact null

For IEEE at $p=.02,B=512$, the same seeds reproduce 2.041261 for fitted CVaR MSE/MC and 3.279325 for the paired bootstrap upper endpoint. All three activations had $H=3$. True CVaR is 133.86294.

| Replay, zero-based | Sum of weights on positive losses | Largest positive-loss weight | Fitted threshold | Fitted CVaR | Squared error |
|---:|---:|---:|---:|---:|---:|
|25|10.2255|9.0170|120.3654|125.0831|77.09|
|73|0.1817|0.1629|0|3.8823|16,894.97|
|127|1.6596|1.1102|0|40.5148|8,713.87|

The last two rows account for 99.70% of **activated** squared error. The nominal MC denominator over the 200 replications was 151.705 versus population 211.361. The large observed ratio combines inadequate positive-tail mass on activation with an unusually small reference denominator. The sample has too few activations to identify the population conditional risk.

For nonnegative losses with empirical unnormalized Rockafellar–Uryasev (RU) minimization over $\eta\ge0$, let $t=1-\beta=.01$, $n=B-n_0$, $m=nt$. Sort losses descending. Each row contributes its loss times $a_i=\min(W_i,(m-\sum_{j<i}W_j)_+)/m$. Any unfilled fraction contributes zero. This is the fractional allocation underlying [RU for discrete distributions](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf).

* A largest-loss observation with $W\ge m$ can fill the tail. A later observation can only finish the remaining fraction. A sufficient no-single-row condition is $\alpha>1/m$, since $W\le1/\alpha$. The thresholds are .89286, .43103 and .20492 at the three budgets. This is a capacity bound, not a guarantee that the tail is adequately sampled.
* If $\sum_{L_i>0}W_i<m$, the fitted threshold is zero and $\widehat C=\sum W_iL_i/m$. Track the fill fraction, sign of error, positive-loss maximum weight, threshold and the number of effective tail observations. A global maximum weight often belongs to a zero-loss row.
* **Primary remedy** — retain $n_0=(16,24,24)$, use $h=(3,4,4)$ and keep $\alpha=.10$. The two difficult aligned IEEE cases had $H\ge4$ in all 160 replays. Check the remaining tasks, especially minority flips. For 24 probes and $p=.02$, activation drops from .01182772 to .00123401.
* **Secondary challenger** — freeze $\alpha(H)=.25$ at accepted $H=4,5$ and .10 at $H\ge6$, conditional on the pilot only, using the actual density in the denominator. It preserves fixed-functional unbiasedness. It prevents a single observation from filling the tail only at $B=512$ among the three budgets when .25 is used. It gives no 6.25-fold RU risk guarantee. The test of whether this helps is a reduction in both conditional squared error and underfill at matched aligned performance.

### Secondary modes

[The G-C implementation](https://github.com/erzhu419/KG_op/blob/343f1f58b407a5af2ae3838728d718c8a821e12e/ArchiveSubspaceIS/src/archive_subspace_is/gates_and_estimators.py#L133-L176) returns $(b_ju_j,b_j(1-u_j))$. Thus the pair masses are always $(.138746,.251799,.609455)$ on this fit. A further shrinkage of these totals toward $b_j$ does nothing.

| Development case | Replayed probability / CVaR MSE-VRF | Any pair with zero hits | Share of probability SSE from these replays |
|---|---:|---:|---:|
| Cost dispersion .18, target 3 | .7573 / 11.9002 | 2/80 | .011% |
| Aligned target 5 | 1.5326 / 17.8439 | 5/80 | 2.85% |

On target 3, replays 67 and 34 contributed 56.3% of probability SSE. All three pairs were hit in each replay. On target 5, replay 59 contributed 50.45% with counts $(1,2,4)$. Keep these observations. High sensitivity to one or two errors calls for more precision and independent density analysis.

Using the same independent 40,000 nominal rows per task as the runner, re-evaluate $E_P[W1_E]$ over the 80 frozen pilot decisions. This measures **raw per-draw efficiency**, without control or pilot cost. Values are plug-in estimates on development cases. The fixed-hinge second moments use the bank threshold and are descriptive.

| Pair total / sign rule | Target 3 VRF | Target 5 VRF | Fixed-hinge second moment relative to G-C, targets 3 / 5 |
|---|---:|---:|---:|
| G-C / G-C | 1.759 | 2.436 | 1.000 / 1.000 |
| G-C / G-A | 1.766 | 2.450 | .993 / .990 |
| G-A / G-C | 2.225 | 2.584 | .769 / .929 |
| Equal blend of G-C and G-A totals / G-C | 2.034 | 2.551 | .849 / .945 |
| Normalized square root of archive totals / G-C | 2.111 | 2.632 | .813 / .913 |
| 25% symmetric proposal mixed into G-C | 1.664 | 2.321 | 1.081 / 1.092 |

The empirical pattern favors changing **pair allocation**. Try just two challengers with frozen G-C orientation probabilities. First use $b'_j=\sqrt{b_j}/\sum_k\sqrt{b_k}$, the midpoint in log weights between archive and uniform, equivalently the minimizer of the sum of KL divergences from the new allocation to those two distributions. Second use $b'_j=(b_j+a_j)/2$ with $a_j=\pi^A_{j+}+\pi^A_{j-}$. This guarantees at least half the original mass and $q'\ge q_C/2$ for equal defense. Account for unequal sign exposures through smoothed hit rates if changing the G-A design. These are proposals for validation, not optimality claims. Evaluate on new tasks and archive draws. Do not select a separate winning parameter per domain.

## 2. A replacement G5 test at the same risk tolerance

For the three specified exact-null laws only, define $C$ as population CVaR, $M_k$ as the MSE of nominal fitted RU on $k$ observations and $a=P(H\ge h)$. By the top-tail allocation and Jensen's inequality, with remaining mass at zero,

$$
(\widehat C-C)^2\le C^2+\frac{1}{nt}\sum_i W_i(L_i^2-2CL_i)_+.
$$

Fresh, correctly weighted integration conditional on every active pilot gives $A=C^2+E_P[(L^2-2CL)_+]/t$ as a uniform active-state MSE bound. Therefore

$$
R_{\rm RU}\le [(1-a)M_n+aA]/M_B.
$$

This upper bound handles both underfill and concentration, requires finite second moments and does not depend on sign choices. Use the actual finite-sample $M_n$, since $B/n$ is a probability variance ratio. At IEEE $p=.02$ the nominal RU fallback ratios are 1.20152, 1.17064 and 1.08099. No false activations in 200 draws cannot establish zero population activation.

| Worst bound within each budget over the three registered probabilities | 128 | 256 | 512 |
|---|---:|---:|---:|
| IEEE fitted RU | 1.22972 | 1.20156 | 1.18430 |
| KF49 fitted RU | 1.15207 | 1.11200 | 1.06825 |
| Supply fitted RU | 1.20912 | 1.15958 | 1.11038 |

The accompanying bounds script derives $M_n$ from binomial exceedance counts and nested survival probabilities. The IEEE calculation uses finite exponential-spacing sums. The other two use numerical integration. Report the maxima for raw and clipped two-fold probability separately, 1.18154 and 1.18232. The maximum activation probability is .003686 rounded upward. These are model calculations for the revised rule. The original 15/27 score remains unchanged. The original three-hit rule's analytical upper bound exceeds 1.25 in four cells, which is inconclusive on actual risk.

**Exact acceptance rule.** Freeze one candidate before evaluation. For each of the 27 cells require all of the following.

1. Verify independent complement generation, law, full proposal denominator, fallback, budgets and fitted-basis independence. Keep the one-sided 95% Clopper–Pearson lower limit of .95 on fresh unconditional pilots. Confirm the analytical binomial tail too.
2. Require an upper bound at most 1.25 on each of raw probability, clipped controlled probability and fitted RU. Enclose the numerical input probabilities, truth, moments and integration errors. Maximize the ratio over those enclosures, using a lower denominator. A quadrature-order sensitivity check is insufficient for a formal certificate. If a bound is inconclusive, mark that cell unresolved unless a separately prespecified valid test passes.
3. Run an independent diagnostic that samples $H$ under its exact binomial probabilities and forces positive-probability activation strata for precision. Conditional on $H=k$ under the exact null, the hit subset is uniform among $k$-subsets. Feed the resulting exposures and hits to the actual gate, then integrate on independent fresh rows. Combine risks with exact binomial weights. Use this for implementation verification. An unconditional bootstrap with zero sampled activations cannot reproduce their risk. With $h=4,n_0=24,p=.02$, 500 ordinary replays still miss every activation with probability .539.
4. For a statistical alternative to numerical certification, fix sample sizes in advance. Within each stratum estimate the expectation of the paired difference $D=(\widehat C-C)^2-1.25(\widehat C_{\rm MC}-C)^2$. For finite bounded losses use one-sided Hoeffding bounds on the stratum means, or on their weighted sum with radii based on $\sum_s w_s^2(b_s-a_s)^2/R_s$ for independent samples in $[a_s,b_s]$. For unbounded losses use rigorous tail allowances, with truth uncertainty propagated. Accept only if the resulting 95% upper bound is at most zero. This can be expensive. Prefer the model bound. Do not choose a more favorable test after results. For one fixed global pass requiring every component, intersection–union testing at 5% controls false global promotion. Use simultaneous bounds for jointly advertised cell guarantees or selection among candidates.

## 3. Publication and release conditions

* **Preserve the original questions.** The [manifest](https://github.com/erzhu419/KG_op/blob/343f1f58b407a5af2ae3838728d718c8a821e12e/ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2.json) retains G2 and G4, while the [runner](https://github.com/erzhu419/KG_op/blob/343f1f58b407a5af2ae3838728d718c8a821e12e/ArchiveSubspaceIS/scripts/run_phase1_dev_study.py#L844-L871) reports v2 G2/G4 without pass logic. Explicitly amend the prospective scientific question or retain the hold. Do not relabel the old failures.
* **Correct the comparisons.** Across 12 tasks per domain, rounded values give 5.709× for G-C, 5.631× for G-B and 4.679× for Sym0 against MC. A direct pairwise G-C/Sym0 harmonic score is about 1.276×. Dividing 5.71 by that comparison does not recover Sym0's MC score. Export all common arms. Original G3 covers IEEE and KF. Supply's 1.57× probability ratio is below 2. Report probability bias diagnostics as diagnostics. A pointwise interval crossing zero cannot establish equivalent regret.
* **Qualify the mechanism.** The [leakage routine](https://github.com/erzhu419/KG_op/blob/343f1f58b407a5af2ae3838728d718c8a821e12e/ArchiveSubspaceIS/scripts/run_phase1_dev_study.py#L231-L247) fixes the static proposal. The reported 1.99× cannot bound gated controlled probability. Recompute raw moment contributions per realized pilot and estimate control effects separately. KF49 liquidates after at least two calls and a nonlinear excess test. $S=4\bar\Phi(1.7)=.1783$, far above mean event probability about .0089. OMC covers the event with a 10% nominal mixture. Include a paired-trigger intersection comparator or qualify the oracle claim. Compare G-C directly with Sym0, static, G-A and G-B for both estimation and decisions.
* **Fix P1-04.** Across 12 regenerated 40,000-draw IEEE banks, all 145,610 off-trigger nominal AGC redispatches violated at least one generator box limit. The corrective solver found zero additional severe overloads there, and no aggregate infeasibilities occurred in those banks. This does not prove support. Before returning zero require a feasible dispatch witness or solve recourse, including aggregate checks. Expand OMC support to include failed feasibility checks or use full defense. Repeat checks for all six policies and charge deterministic premiums consistently.
* **Fix P1-05.** Retain the quadratic variant under its own name. Add the [published transformation](https://arxiv.org/abs/2102.07060) and [risk-specific calibration](https://arxiv.org/pdf/2106.10236), including Jacobian and budget accounting. A zero loss threshold requires an explicitly justified positive-scale formulation or an applicability caveat.
* **Prospective v2.1 option.** On fresh development tasks and archive draws, one frozen rule must pass the revised G5 and probability integrity requirements. At $B=256$ require per-domain one-sided 95% lower bounds above one on directly paired harmonic CVaR efficiency against MC and archive CE, plus a cross-domain bound above one against Sym0. Require a positive paired reduction in IEEE and Supply regret against OMC and MC, and prespecify the directional IEEE versus KF OMC interaction. Keep the registered IEEE/KF rotation criterion. Test the actual gate against unguarded proposals on independent disjoint shifts. For the superiority contrasts, fix a paired nested resampling plan over independent archive draws, task clusters and replays including a fresh reference resample. Use the 5th percentile of directly recomputed gains as an approximate lower bound, with a prespecified failure rule if denominators vanish. Size the number of independent clusters before the study and check coverage on calibration problems. Use tie-aware regret and tolerance PCS. Only claim equivalence with a prespecified operational margin and two one-sided tests. For strong “when” claims, predict the advantageous regime from pre-outcome information and test that rule on held-out tasks. Label all these as new, prospective criteria. Reconfirm only endpoints represented in the sealed domains.

**Final disposition** — Phase 2 development can proceed. Retain the sealed hold until the prospective protocol is approved, numerical or statistical safety is established, physics and comparators are repaired, and one rule passes the independent evaluation. No approval to open IEEE-300 or KF49 confirmation follows from this audit.

