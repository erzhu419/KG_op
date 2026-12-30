# ArchiveSubspaceIS | Round 5 manuscript handoff

**Decision on 30 December 2026** — Close the code stage. Begin manuscript drafting. Keep the sealed study permanently closed. The binding confirmation failed overall (C1 and C5 passed, C2–C4 failed). The original scorecard failed overall (only C1 passed). Neither a better title nor an appendix diagnostic changes either decision.

## Recommended paper

**When Should a Simulation Archive Guide Rare-Event Sampling?**  
*Projection, tail severity, and the cost of transfer under small budgets*

The strongest result is a distinction between **using an archive**, **choosing a representation**, and **choosing an objective**. The strongest IEEE comparator itself uses the archive. Give it equal prominence. The scientific question is whether the archive helps the integrand that drives the decision, and what evidence makes it safe to rely on the archive.

### Suggested abstract

Simulation archives can reveal directions associated with large losses. Those directions may represent only a subset of the ways a loss occurs. We study importance sampling that uses an archive to learn a subspace, spends part of a fixed simulation budget probing transfer, and preserves nominal variation outside that subspace. We separate projection error from proposal mismatch and quantify the cost of abstention under specified orthogonal controls. In a prospectively amended, held-out evaluation, the procedure reduced mean squared error for 99% conditional value-at-risk relative to crude Monte Carlo by harmonic factors of 7.22 and 6.61 on power-system and portfolio tasks at a budget of 256. It failed the joint confirmation criteria for comparative estimation, rotation and policy selection. On the power system, positive losses were common, probability estimation deteriorated and an archive-selected coordinate proposal performed best for tail risk. In the portfolio study, rotation beat matched coordinate selection, while a structural proposal yielded lower decision regret. These results identify circumstances in which archive information transfers to severity estimation while offering little protection for frequency estimation or policy comparisons.

Use the projection-error sentence after including the argument below. This is proposed manuscript text, not a claim of priority over the literature.

## 1. Put the mathematical decision criterion first

Condition on the fitted archive, a fixed target and a fixed subspace $U$. Let $Y=U^\top Z$ have nominal density $\phi$, $g$ be a square-integrable integrand with positive variance, $\mu=\mathbb E_Pg$ and $n=B-n_0$. Given independent pilot history $\Pi$, draw $n$ fresh IID rows with projected density $q_\Pi$ and nominal conditional complement. Use the full defensive mixture in $W=\phi(Y)/q_\Pi(Y)$, including nominal rows. Define

$$
a_g(y)=\mathbb E_P[g^2\mid Y=y],\quad J_g=\int\phi(y)\sqrt{a_g(y)}\,dy,\quad
q^\star_g(y)=\phi(y)\sqrt{a_g(y)}/J_g.
$$

**Proposed exposition lemma.** For the raw sample mean of $Wg$,

$$
n\,\mathrm{MSE}(\hat\mu)=
\underbrace{J_g^2-\mu^2}_{\text{best projected variance}}
+\underbrace{J_g^2\,\mathbb E_\Pi\chi^2(q^\star_g\Vert q_\Pi)}_{\text{proposal mismatch}}.
$$

Indeed $\mathbb E_{Q_\Pi}[(Wg)^2]=\int \phi^2 a_g/q_\Pi=J_g^2\{1+\chi^2(q^\star_g\Vert q_\Pi)\}$. Every pilot history gives the same conditional mean. The projected oracle is an unrestricted reference, and the mismatch term includes the cost of the defensive constraint. If a strictly positive density is required, interpret the unconstrained optimum as an infimum when it vanishes on part of the support. Transfer beats budget-$B$ MC precisely when the right side is below $(1-n_0/B)\operatorname{Var}_P(g)$. This separates what the projection permits, how well the proposal approximates it, and what the pilot costs. The experiment observes their combined effect. It does not separately identify the two terms.

For $g=1_E$ with $E=\{L>0\}$, $0<p=P(E)<1$, let $m=\mathbb E_\Pi\mathbb E_P[W_\Pi\mid E]$. The criterion simplifies to

$$
R_{\rm raw}=\frac{B}{B-n_0}\frac{m-p}{1-p},
\qquad R_{\rm raw}<1\iff m<1-\frac{n_0}{B}(1-p).
$$

At $B=256$, $n_0=24$ and the median IEEE reference estimate $\hat p=.3406$, break-even is **0.9382**. The dossier's **1.47–2.03** range for $\hat m$ is above even 1. These are reference-bank estimates. Common exceedances alone do not imply harm. The criterion explains why this particular proposal lost. The Round 4 population lower bound for the clipped CV, $\mathrm{MSE}(\hat p_{\rm cv})\ge .9801\,\mathrm{MSE}(\hat p_{\rm raw})$, explains why that control cannot repair a large loss.

For a fixed threshold, use $g=(L-\eta)_+$ to obtain a different oracle density. At the fitted RU threshold, report **finite-sample MSE ratios**, since minimizing the empirical objective can introduce downward bias. Retain the bracketing-in-expectation argument. For policy selection with shared shocks, even the fixed-threshold comparison involves the *difference* of two policy hinges. Its second moment contains a covariance term. A reduction for one scalar loss need not improve regret. No claim about exact regret follows from this lemma.

### One mechanism the paper can show without new computation

The [archive selector](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/subspace.py#L63-L98) retains losses strictly above the larger of zero and each archive task's empirical 95th percentile. With 4,096 rows, the maximum retained count per task is 205. IEEE retained **2,460 = 12 × 205**, saturating that cap every time. KF49 retained **621 / 49,152 = 1.26%** overall. The same selection rule learned from very different portions of the loss law. This is an observed archive-side asymmetry, not proof of the cause of the performance reversal.

The [leakage statistic](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/scripts/run_sealed_confirmation.py#L868-L911) is $\sum_{\Pi,i} W_{\Pi i}1\{0<L_i\le\hat\eta\}/\sum_{\Pi,i} W_{\Pi i}1\{L_i>0\}$ on nominal reference draws. Hence **98.0–99.7% is the estimated share of the raw indicator second moment** from moderate losses. Their contribution to the fixed-threshold squared hinge is zero. The corresponding simple count fraction would be approximately $1-.01/p$ absent ties, around 97.1% at the median. Do not label the weighted share a hit count, a variance fraction, or a fraction of estimated CVaR.

## 2. Claim hierarchy

| Priority | Supported statement | Required qualification |
|---|---|---|
| Primary theory | Objective-specific sampling, full-support probability estimation and specified exact-null protection | The certificate applies to its particular loss laws and orthogonality conditions. C1 checks consistency. Failure to reject cannot prove unbiasedness. |
| Primary held-out result | At 256, harmonic CVaR MSE gains versus MC were 7.22× and 6.61×, with paired lower bounds 4.849 and 4.986. | The overall package and C2 failed. IEEE CE lower bound 0.542 and equal-domain symmetric DIS bound 0.961 preclude the registered superiority claim. |
| Safety evidence | All 18 exact-null cells and 12 designated shift cells passed. KF49 shift abstention avoided large ungated losses at a cost of roughly 5–13% versus MC. | All six IEEE shift probability checks failed. IEEE CVaR beat MC, without establishing superiority to static or symmetric DIS. The two-domain evaluation is conditional on the fitted archives. |
| Representation | KF49 rotation beat matched axes on all three metrics, with 6.98× paired CVaR gain. IEEE gave 0.94× and the tuned axis arm reached 22.20× versus MC. | C3 failed. Tuned axes change rank and fitted modes. KF49 matched axes abstained 97%, so the comparison includes activation. Neither single-bus causality nor under-selection of the optimal rank has been identified. |
| Decisions | On KF49 the primary reduced mean regret by 73.5% versus MC. | C4 failed. Regret was 40.0% higher than structural OMC, 0.1102 versus 0.0787. Pair-intersection OMC reached 0.0463. IEEE had 1.470 versus 1.429 for MC and 0.583 for tuned axes. Only tolerance-based PCS saturated. |
| Descriptive | At 256 the primary had the highest equal-domain harmonic CVaR point estimate of 16 common arms, 6.90× versus 6.86× for adapt. Taking the lower gain of each arm across the two domains, the primary led at 6.61×. | The latter summary is exploratory. No significant lead over adapt was established. The primary won neither individual domain outright. Show the 512 results, including IEEE 2.35×, symmetric 3.18×, tuned axis 19.62× and primary target 4 at 0.59×. |

The [paired harmonic calculation](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/scripts/run_sealed_confirmation.py#L840-L850) is the reciprocal of the mean of taskwise primary-to-reference MSE ratios. Thus the 0.94× direct result need not equal $7.22/6.33$. Use VRF only with an explicit MSE-based definition. Preserve the per-task ratios, the denominator, and the fact that the pooled 6.90× is descriptive.

The [policy-bank interval](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/scripts/run_sealed_confirmation.py#L1007-L1036) for KF49 versus MC holds observed selection frequencies fixed and resamples the reference bank. Label it as sensitivity to the finite bank. For the registered KF49 equivalence test $D-.15M$ had mean about .0197 and upper bound .0360. The symmetric formula implies a lower one-sided bound around +.0034 using rounded inputs. This is an exploratory check of magnitude, not a new registered inferiority test. Avoid describing the margin miss as slight.

## 3. A referee's strongest challenge to the predictor

At 128 and 256 the two predictors each agreed with all 45 later-replay CVaR labels. At 512 each missed three. The [frozen scoring code](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/scripts/run_sealed_confirmation.py#L1107-L1175) compares the gated primary with MC using replays after replay zero. The binding condition requires complete zero-shot evaluations. It sets no minimum accuracy. The labels are empirical outcomes of an algorithm that itself uses the gate.

Table 4 implies the following pooled confusion matrix for the binary rule.

| Gate | Observed CVaR gain | Observed no gain |
|---|---:|---:|
| Activate | 107 | 1 |
| Abstain | 2 | 25 |

A retrospective rule using only benchmark membership reproduces those decisions. Predict gain for all aligned cells and all IEEE shifts (108 rows), and no gain for the KF49 shifts and exact nulls (27 rows). This yields the same 132/135 accuracy and 0.9716 binary AUC. The 9 correct KF49 shift abstentions and the listed errors account for the entire split. This observation is a confounding check, not an alternative field policy. Keep it in the paper. There is no demonstrated incremental within-regime discrimination here. Report 45 tasks across three budgets, the paired-day grouping and the two nearly neutral null reversals. Call the result prospective agreement with estimated CVaR gains relative to MC. It cannot select the best sampler or certify probability safety.

## 4. One optional exploratory table

Use the standalone companion reader outside the frozen repository. It checks the receipt-pinned prepared metadata and both NPZ digests. It decodes only `U`, `tail` and `k_axis` from each bank, with no target results or new fitting. The table contains both domains and the two already evaluated axis ranks per domain. Keep it regardless of the pattern.

Let $\ell_j=\|U_{j,:}\|^2$, $k=3$, $s_j=\bar Z_j^2+\tfrac12(\widehat{\mathrm{Var}}_0 Z_j-1)^2$ on archived tail rows, with variance divisor equal to the row count. Let $S_m$ consist of the $m$ largest scores, using the frozen stable ordering. Report

- Effective number of coordinates $k^2/\sum_j\ell_j^2$ and its fraction of $d$.
- Selected overlap $C_m=\sum_{j\in S_m}\ell_j/k$, the uniform-subset reference $m/d$, and the top-$m$ leverage ceiling.
- Fraction of total marginal-axis score on $S_m$. This is a descriptive archive statistic with no target-risk interpretation.

Use $m=3,8$ for IEEE and $m=3,7$ for KF49. A large jump in selected score with little extra leverage indicates that the added axes have strong marginal distortions but little overlap with the rotation. High overlap means broad agreement in represented directions. Neither outcome adjudicates optimal rank. The axes are [independent Gaussian input coordinates](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py#L886-L895), mapped through a Cholesky factor. Sparse coordinates need not correspond to sparse physical buses. The [tuned rank](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/baselines.py#L435-L475) maximizes an archive Gaussian score and hit its search cap on IEEE. The Wishart procedure tests a different property. The table cannot identify which design difference produced the 22.20× outcome.

The actual prepared banks were unavailable for this review. The companion reader passed deterministic checks on known matrices, basis rotation, digest mismatch rejection and input preservation. On the machine holding the original completed folder, its optional invocation is

```bash
python -B ArchiveSubspaceIS_R5_geometry.py /path/to/completed/run
```

Omit the table if provenance cannot be checked. Do not regenerate missing banks. Drafting can start immediately.

## 5. Reporting and custody

Use the following disclosure in the methods or reproducibility appendix.

> The original development promotion criterion was unmet. Before accessing the confirmation outcomes, we registered a narrower CVaR-centered protocol while retaining the original scorecard for parallel reporting. Three live launches produced two terminal technical failures before reduction and one completed reduction. The first stopped while parsing the phase-shifting transformer. The second completed preparation and encountered a corrective LP solver failure during sharding. Two technical addenda changed the simulator implementation. The estimator, scientific scorecards, comparators and live seeds were retained. The authors report that no scientific outcomes from the failed launches were inspected. We report both scorecards from the single completed reduction and performed no subsequent confirmation run.

Do not describe the whole sequence as incident-free or as three independent replications. The original same-code infrastructure retry rule did not cover these changes. The second failed receipt records preparation and a failure at shard 0088 with 119 stages pending. Use scheduler records to support the separate 117/120 operational count. The absence of a reduction is verifiable from the receipts. Absence of inspection is an author attestation.

The [pre-tightening solver audit](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/05d_codex_highs_fallback_audit.md) recorded zero P0 findings, one P1 threshold-classification concern and one P2 documentation gap. The [release code](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py#L757-L841) tightened the first four scaled feasibility checks to relative tolerance $10^{-8}$ and allows $10^{-6}$ on a final dual-simplex attempt. The addendum's list omits that final attempt and the day-ahead retry details. Report the implemented sequence. If existing logs establish usage and residuals, disclose them. Otherwise leave usage unknown. The prior synthetic examples are not evidence of an error in a completed live row. No rerun is warranted for this review.

**Scope of generalization.** IEEE is a new grid with 12 paired operating days and one deterministic N-2 topology. The positive-loss probabilities are estimated from 20,000-row reference banks. KF49 uses 2018–2025 covariance to construct fresh archive and target tasks in that regime. The adversarial rotations are engineered relative to the original books. This is neither a chronological trading backtest nor transfer of the old fitted basis to a new time period. Make the existing archive assumption explicit, including 49,152 archive calls per domain, pilot charges and separate policy accounting.

### Evidence verified for this handoff

- The supplied dossier matches the [GitHub dossier](https://github.com/erzhu419/KG_op/blob/b2ddbc077b3606ad697b06e61084b878f94a0a76/ArchiveSubspaceIS/workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/05_plan_fidelity_and_integrity_audit.md) byte for byte. I recomputed the v2.2 and confirmation source digests as `1b7fd67c…` and `ba6e4ccf…` from the executed revision.
- I checked all four manifest hashes, both terminal receipt hashes and the [completed receipt](https://github.com/erzhu419/KG_op/blob/b2ddbc077b3606ad697b06e61084b878f94a0a76/ArchiveSubspaceIS/workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/06_completed_live_reservation_receipt_confirm_v1_1b.json). Its SHA-256 starts `5487ed5c`. It lists exactly 242 distinct stage digests, zero pending stages and an empty incident list for v1.1b. Its reduce entry starts `44c864fe`.
- I checked the [dual scoring logic](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/scripts/run_sealed_confirmation.py#L1277-L1305) and the numerical contrasts above. I did not have the full summary, shard outputs, completed banks or rehearsal outputs to rehash independently. Outcome numbers come from the dossier. No simulations, solver calls, code changes to the project or scorecard changes were made.

**Handoff** — Code stage complete. Manuscript drafting approved. Scientific confirmation failed overall. Optional descriptive table only. No live rerun, tuning or replacement of the primary.

