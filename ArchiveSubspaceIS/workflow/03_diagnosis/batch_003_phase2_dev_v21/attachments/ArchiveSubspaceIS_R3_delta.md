# ArchiveSubspaceIS | Round 3 decision and proposed v2.2 amendment

**GO for one prospectively frozen development test. HOLD confirmation.** Preserve v2.1 as failed. Use one primary across all domains, `focused_G_C_sqrt` with capped 1.45 pilot scaling. Both the multiplier and the primary were chosen during development. No v2.1 candidate passed the registered selection procedure.

I compared the [uploaded dossier at 579fc59d](https://github.com/erzhu419/KG_op/blob/579fc59da0a485388aca8d5e2b29df913b66772b/ArchiveSubspaceIS/workflow/03_diagnosis/batch_003_phase2_dev_v21/05_plan_fidelity_and_integrity_audit.md) with its branch copy. Both have Git blob `986531c53594ff937b14e95c4e12fbd4ff6c9e47`. The [runner](https://github.com/erzhu419/KG_op/blob/e4e410bdacdde3bc27279b340cf004e4ef458a64/ArchiveSubspaceIS/scripts/run_phase2_dev_study.py) and [manifest](https://github.com/erzhu419/KG_op/blob/e4e410bdacdde3bc27279b340cf004e4ef458a64/ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2_1.json) were checked at executed SHA `e4e410bd`. All computations below use the disclosed development design or separate mathematical unit tests. I did not access the sealed splits or the full cluster output, rerun the entire matrix, or independently reproduce the KF49 data probe.

## 1. Freeze the estimator

For every oriented archive center $m_j$ use $c_j=1.45m_j/\max(1,1.45\|m_j\|/4)$ and its negative for the focused pilot only. A zero center stays zero. Preserve the original exposure allocation, pilot width 0.35, $n_0=(16,24,24)$, $h=(3,4,4)$, fresh integration rows, original component centers and scales, the full-mixture likelihood calculation, and fixed defense 0.10. Explicitly pass the schedule. The estimator's default argument alone would give $h=3$ at every budget.

Use pair totals $\sqrt{b_j}/\sum_l\sqrt{b_l}$ and the existing G-C sign rule. Archive square-root weighting removes pilot randomness from pair totals. The pilot still controls activation and signs. Larger radii can saturate hit rates, making those rates less informative about relative target mass. Keep `adapt` as a labeled ablation, drop `adapt_alpha` from contention, and disable the runner's best-passing-candidate selection. A failure by the primary ends this version.

**Why P2.** The dossier's four rounded KF49 norms imply pilot radii 3.998–4.000 at 1.45, compared with 3.308–3.408 at 1.20. The intervention has direct dev evidence under `adapt`. The combination with `sqrt` still needs validation on KF49. The constant is development-selected and common across domains. It has no optimality guarantee.

P1 is a useful sensitivity analysis. Its quantile level and cap are choices. A projected norm includes transverse variation and tends to rise with rank. For a unit direction $u$ and projected vector $Y$, $\|Y\|^2=(u^\top Y)^2+\|(I-uu^\top)Y\|^2$. The second term contributes no evidence of progress along that ray. If testing it, retain labels from the original antipodal fit before shrinkage and the 3.0 main-center cap. Reassigning against final centers can change the clusters. Changing the fit or the pilot width simultaneously would confound attribution.

**Limits of the diagnosis.** Jensen contraction is real. The fit also deliberately shrinks and caps the centers. Four ray pairs need not correspond individually to six corners. KF49 uses signed scores with at least two calls above 1.70 **and** squared excess above 1.05. Inspect every target polarity and both antipodes. Report hits by signed ray, abstention, sign errors or sign concentration, and conditional integration risk. Decompose scalar MSE and mean regret into activation and fallback contributions. Hold streams fixed for the old/new comparison. The scalar probe cannot prove G4.

### Independent replay, development seed 2027

At $B=256$ I reproduced the Supply-80 aligned scalar results over all 12 targets and 80 replays each, with the pinned 80,000-row reference per task. Efficiencies below are direct equal-task harmonic comparisons to MC.

| Pair rule and pilot | Controlled probability | CVaR | Abstention |
|---|---:|---:|---:|
| sqrt, 1.20 | 1.3679 | 3.5927 | 1.46% |
| sqrt, cluster Q75 or 1.45 | 1.4159 | 3.8244 | 0% |
| adapt, 1.20 | 1.3456 | 3.5715 | 1.46% |
| adapt, 1.45 | 1.3296 | 3.7827 | 0% |

The five uncapped Q75 values were 4.050–4.393. P1 and P2 both put all five pilots at radius 4. All 15 shifted Supply tasks × 80 replays abstained under P2. Pooled controlled-probability and CVaR MSE/MC were 1.1120 and 1.0869. The adapt arm had more hits and slightly worse controlled-probability efficiency on this panel.

I also reconstructed the 439-row IEEE tail and evaluated the pilot on 12 aligned and 12 N−2 tasks × 80 replays each. No rule abstained. Mean aligned hits rose from 10.06 to 11.72 with P2. For the same noise, the mean total variation distance between the old and new signed component probabilities was 0.000480 for sqrt vs 0.037604 for adapt on aligned days, and 0.000072 vs 0.030851 on N−2 days. Weight stability alone cannot establish performance. The largest aligned sqrt change was 0.10324. I did not complete an IEEE-wide scalar sweep for the new radius.

### Theorem 5 and its boundary

For a fixed archive write each probe as $Z_i=U(c_i+\sigma\xi_i)+(I-UU^\top)\epsilon_i$ with fresh independent Gaussian noise. If the **loss** depends only on the fitted complement, changing $c_i$ preserves its law. Under common noise the complement is identical in exact arithmetic. Thus the count is still binomial, the schedule and worst-case active-state bound are unchanged, and stage-two probability unbiasedness follows conditionally on the pilot. This does not imply bitwise equality in floating point, zero fitted-CVaR bias, or uniform safety on partly aligned shifts.

I recomputed 27/27 analytical cells with maxima 1.181581, 1.182356 and 1.229715 for raw probability, controlled probability and CVaR. These are scoped to the three calibrated laws and the numerical assumptions in [safety_certificates.py](https://github.com/erzhu419/KG_op/blob/e4e410bdacdde3bc27279b340cf004e4ef458a64/ArchiveSubspaceIS/src/archive_subspace_is/safety_certificates.py). The conditional verifier at lines 371–407 injects a random hit mask given $H=k$. It bypasses the pilot sampler. In the nine IEEE controls I matched old and new pilot hit vectors and stage-two estimates over 1,800 paired trials. All abstained. I separately tested one activating path at each budget from a different stream. The hit masks, proposal probabilities and estimates agreed there as well. Those targeted unit tests contribute no evidence to the unconditional frequency estimate.

**Optional check for partial alignment.** For a loss depending on $V^\top Z$ with orthonormal $V$, put $R=V^\top U$ and $S=I-(1-\sigma^2)RR^\top$. For the same fixed probe sequence, let $D^2=\sum_i\|S^{-1/2}R(c'_i-c_i)\|^2$. The absolute change in activation probability is at most $2\Phi(D/2)-1$. Whiten the joint Gaussian probes and project onto the difference of their means. The two densities cross at the midpoint, giving this total variation distance. This controls a change in activation probability only. A small overlap can still matter over 24 trials. Include a partial-overlap sweep.

## 2. Proposed v2.2 scorecard text

These rules are prospective. Preserve the old scorecard and publish an amendment log. A missing metric, nonfinite bound, invalid denominator, missing arm or unauthorized input blocks promotion. Do not substitute a different primary or rerun with a new seed after failure.

### G1 | Probability and RU integrity

Retain the probability and weighted target-zero-mass diagnostics at $|z|\le2.58$ in every aligned domain-budget cell. Add a deterministic check on each replay. With nonnegative losses and the same two-fold split of independent observations as the runner, require $L\le U+10^{-10}\max(1,|L|,|U|)$, where $L$ is the pooled fitted RU minimum and $U$ is the out-of-fold objective. The pooled minimum is no larger than the pooled objective at the first fold optimizer. Replacing the first fold's own optimizer by the second fold's optimizer can only increase that objective, giving $U$.

At the population level, minimization gives $E[L]\le C$. Cross-evaluation of each threshold on independent rows gives $C\le E[U]$. Neither assertion requires an observed finite-run average to have the right sign.

For each cell, use the average of $T$ task means. For a reference $C_t$ with independent uncertainty $s_{0t}$ and $R_t$ paired algorithm replays, define separately for $X=L,U$

$$
z_X=\frac{T^{-1}\sum_t(\bar X_t-C_t)}
{T^{-1}\sqrt{\sum_t(s_{Xt}^2/R_t+s_{0t}^2)}}.
$$

Here $s_{Xt}^2$ is the replay variance of the full replay statistic. Use the upper statistic's own variance including fold dependence. Count each task's shared oracle once. The replay variance must be computed across complete upper estimates, never across individual held-out rows. This formula assumes independent task streams conditional on the archive and tasks. Otherwise use the covariance of the weighted sum.

**Primary reference rule.** With analytical truth set $s_{0t}=0$. With a fitted simulation oracle, split each independent bank into eight equal disjoint blocks before looking at outcomes. On each compute both the RU minimum and the held-out upper statistic. For $z_L$ replace $C_t$ by the average block **upper** and for $z_U$ use the average block **lower**, with the corresponding block variance divided by eight as $s_{0t}^2$. This direction preserves the expectation inequalities even with atoms. Use the full bank for the descriptive point estimate and report the block gap. If the reference is too imprecise, enlarge it by a prespecified rule independent of method rankings. A fitted oracle itself has downward bias. Treat its naive z-scores as sensitivity diagnostics.

**Pass** each cell when $z_L\le 2.0$ and $z_U\ge-2.0$, in addition to the deterministic checks. For zero SE use the exact directional inequality with the declared numerical tolerance. These diagnostics measure compatibility with the theory. They cannot prove absence of bias or give simultaneous 95% guarantees.

**Independent IEEE-118 check.** I replayed the original adapt arm at 1.20 and $B=512$ over 12 targets × 80 replays. All 960 deterministic inequalities held. The mean fitted and upper values were 187.51457 and 195.80851. Against the full-bank estimate 186.19985, their SEs were 2.41191 and 2.48331, giving **+0.5451 and +3.8693**. Against the eight-block reference (mean lower 184.84512 and upper 192.05217), the corresponding directional scores were **−1.5652 and +4.4820**. Both diagnostics pass. The block bracket is appreciably wider, so publish both. These data support a sampling-noise explanation and cannot establish the exact population bias.

### G2 and G3 | Estimation and rotation

Keep the registered G2 and G3 numerical thresholds, including the direct all-task lower bound against Sym0. Do not divide two harmonic efficiencies against MC to reconstruct a comparison. Keep equal domain weights. Pair resampling across arms. Account for reference-bank uncertainty once per task and use the same regenerated reference for all arms. State clearly when inference is conditional on one archive.

In the [v2.1 arm matrix](https://github.com/erzhu419/KG_op/blob/e4e410bdacdde3bc27279b340cf004e4ef458a64/ArchiveSubspaceIS/scripts/run_phase2_dev_study.py#L454-L490), both axis arms inherit the old `PRIMARY`. For v2.2 use each axis baseline's own basis, fit and masses with the **same** sqrt transformation, 1.45 multiplier, cap, width, schedule, defensive mass, and CV code. Keep legacy results separately. Pass the radius explicitly. The CE helper also calls the pilot sampler. Keep the registered CE and report a radius-matched CE sensitivity, designated before new outcomes are observed.

### G4 | Decision quality

Maintain paired 95% regret intervals below zero against MC and union OMC on the IEEE and Supply aligned tasks. Keep the two near-tie tasks per domain diagnostic. Several approaches tie at zero tolerance-adjusted regret. The runner supplies 20, 20 and 19 R&S arms on IEEE, KF49 and Supply respectively.

For KF49, retain the operational **relative** 15% equivalence margin against union OMC. Remove the conflicting parenthetical value of 0.030. For task $t$ let $D_t$ be mean primary regret minus mean union OMC regret, and $M_t$ the paired mean MC regret. Require both

$$
U_{.95}(D-0.15M)<0,\qquad U_{.95}(-D-0.15M)<0.
$$

For independent tasks, $U_{.95}(X)=\bar X+t_{.95,T-1}s_X/\sqrt T$ under the paired t model. For blocked sampling, form contrasts on independent balanced blocks or use design-based stratification with fixed polarity weights and independent within-polarity replications. Predeclare the estimand and variance estimator. Propagate shared policy-bank uncertainty through the rankings. Keep pair-intersection OMC separate and prominent. Its reported 0.0558 regret is substantially below either G-C result.

The [implemented test](https://github.com/erzhu419/KG_op/blob/e4e410bdacdde3bc27279b340cf004e4ef458a64/ArchiveSubspaceIS/scripts/run_phase2_dev_study.py#L875-L925) is a 5% TOST with a **90%** interval and a random margin treated as fixed. The dossier's adapt 95% interval implies SE 0.01445 and a 90% half-width of 0.02595. At a frozen 0.0273 margin this would leave only about 0.00135 for the absolute observed gap. The implied 90% interval is about [−0.0107, 0.0411].

Under independent Gaussian differences, SD 0.05005, true gap zero and that fixed margin, integrating over sample variance gives powers 17.4%, 83.0% and 96.2% at 12, 32 and 48 tasks. These numbers diagnose fragility. They do not size the proposed relative test for sqrt. Start with a separate balanced KF49 R&S panel of 48 tasks across eight odd sign patterns. Before the fresh run, use old development streams to simulate the paired relative test including truth noise and task heterogeneity. Lock the smallest balanced size attaining the declared power target, for example 90% at zero difference. Retain the original 12-task scalar panel. If the test fails, report that equivalence was not established. Do not switch to noninferiority after observing the sign.

### G5 | Keep the two claims separate

**Exact null.** Keep every existing analytical, orthogonality, unconditional CP and activation-stratified check, including the same 1.25 cap and 0.95 abstention lower limit. Add common-noise full-pilot hit-vector and frozen-proposal comparisons for the new radius. Verify active histories separately. Do not pool them into unconditional counts. Where the holdout uses different null laws, recertify those laws or label the old controls as development controls.

**Empirical shift.** In each predeclared domain × budget × metric cell, define one common scale

$$
x_a=\frac1T\sum_t \frac{\operatorname{MSE}_{a,t}}{\operatorname{MSE}_{MC,t}},
\qquad a\in\{G,S,Y\}
$$

with $G$ the primary, $S$ static and $Y$ symmetric. Use raw probability, controlled probability and CVaR separately. A shift is harmful for a comparator when its $x$ exceeds 1. Require $x_G\le1.25$ and $x_G<\min\{\max(1,x_S),\max(1,x_Y)\}$. If either ungated arm helps or ties MC, the primary must beat MC. If both hurt, the primary must beat both and respect the cap. This is a safety objective. Publish all three values, the direct paired comparisons, the pilot overhead and the worst task as well. For example, a primary at 0.9 and static at 0.1 clears safety but loses substantial efficiency.

**Operational pass.** Require one-sided $U_{.95}(x_G)\le1.25$ and either

1. $U_{.975}(x_G-1)<0$, or
2. both $U_{.975}(x_G-x_S)<0$ and $U_{.975}(x_G-x_Y)<0$.

Here $U_q$ is a paired one-sided upper confidence limit at level $q$. The two routes split the 5% error allowance. The second route and overall all-cells decision are conjunctions. This avoids selecting a test by the observed sign of a noisy baseline. The result is a single global claim if all cells pass. It does not grant simultaneous interval coverage for all individual estimates.

For a fixed stress panel and archive, use 20,000 paired bootstrap draws of **whole replay vectors** within task across methods. Use the same resampled MC denominator and oracle for every arm on that task. Form contrasts within each draw. Freeze the resampling seed and upper percentile convention in the manifest. Use analytical marginal truths where available, especially at the 1% atom boundary. Otherwise propagate oracle uncertainty with an independent bank resampled once per task per draw. At a nonunique RU minimizer a smooth plug-in bootstrap can fail. Use a valid reference interval or a law-specific calculation. The KF49 empirical shifts permit the existing independent-book calculation at 0.005, 0.010 and 0.018. The closure shifts permit the existing Supply discrete law. Their marginal laws are tractable even though neither family has to be orthogonal to the fitted subspace. Report limitations where intervals are approximate. If claiming inference to new tasks or archives, add outer independent sampling units with resampling matched to that design. Three KF49 shift severities constitute a fixed panel.

Size this gate before the new run. For the three KF49 shift rates, even an always-abstaining estimator with known probability truth and the runner's shared streams has an approximate SE of 0.0584 for $x_G$ at 128 and 80 replays. Its nominal ratio is 1.14286. An idealized delta-method calculation gives about 204 replays per task for 90% power on that cap alone. Use old development data to plan the full conjunction, including activation and CVaR. A small unconditional sample with no activations cannot resolve rare losses. Audit activation frequencies and conditional errors separately. Empirical bounds do not replace Theorem 5.

The [v2.1 safety implementation](https://github.com/erzhu419/KG_op/blob/e4e410bdacdde3bc27279b340cf004e4ef458a64/ArchiveSubspaceIS/scripts/run_phase2_dev_study.py#L1200-L1230) checks direct harmonic comparisons to the ungated arms. Table 5 reports pooled ratios against MC. The proposed amendment uses a common equal-task MC scale. Neither Table 5 nor ratios of its entries constitute a retrospective pass.

## 3. Release checklist

1. Commit the frozen estimator, named comparator settings, scorecard, per-cell replay counts, analysis code, task families, oracle budgets, power assumptions and seeds before the fresh sweep. Keep v2.1 failed. Remove the four-way selector, check all denominators, and update the runner's hard-coded 80-replay and 12-task checks wherever the new design differs. Test failure paths with a deliberately failing primary and a passing challenger.
2. Use a genuinely unused suite such as 2028 with a new independent stream. Refit the archive, regenerate targets and references and run once. No result-dependent switch to the locked development seed. Replays on one archive establish conditional performance. Use additional independent archive fits for broader claims about sensitivity to $J$.
3. Freeze a separate two-domain confirmation protocol and dry-run it on development fixtures. Define the IEEE-300 solver and feasibility checks, archive construction and coordinate map, KF49 covariance and window rules, no use of 2011–2017, comparator support, hypotheses, aggregation, fixed budgets, uncertainty handling, stopping and failure policy. Keep Supply development-only. Define confirmatory endpoints explicitly. A three-domain dev scorecard cannot simply be run on two domains. Permit an infrastructure retry only for a documented failure with no result-dependent change.
4. For the predictor, name the chosen candidate, fit coefficients and normalization only on development data, and freeze the threshold. Compare against $H\ge h$ alone, exclude exact controls in a sensitivity analysis, and report partial-overlap behavior. The [runner](https://github.com/erzhu419/KG_op/blob/e4e410bdacdde3bc27279b340cf004e4ef458a64/ArchiveSubspaceIS/scripts/run_phase2_dev_study.py#L976-L1036) uses replay 0 for features and 79 or 199 remaining replays for labels. Task-cluster holdout across three fitted archives does not test new-archive prediction. Do not refit on confirmation labels.
5. Verify input allowlists, code and manifest hashes, frozen Paper 4 tree, budget ledgers, stage separation and results export. Record one release decision. With all these items prospectively fixed and verified, an all-pass fresh v2.2 run authorizes a single sealed evaluation without another method-selection round. Any missing item or failed gate leaves it locked.

**Verdict** — Revise the protocol, then run the frozen development test. The paper's strongest defensible decision is when a gated archive helps under limited information. Preserve the KF49 pair-intersection win and the IEEE static win where they occur.
