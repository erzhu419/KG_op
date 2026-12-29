# ArchiveSubspaceIS · Round 4 release ruling

**Choose Path A. Freeze the estimator now. Hold live access until an amended protocol is registered and rehearsed.** The original joint probability-and-severity promotion attempt failed. A narrower prospective test can still answer a valuable question for Operations Research. When can an archive help estimate extreme loss and choose policies, even when the archive misses some ways a loss can occur?

This is a read-only review of the [Round 4 dossier](https://github.com/erzhu419/KG_op/blob/a3a73cc8b00a2e35c51bc5777376b4387dd43d7e/ArchiveSubspaceIS/workflow/03_diagnosis/batch_004_phase2_dev_v22_and_confirm_prep/05_plan_fidelity_and_integrity_audit.md) and [executed code](https://github.com/erzhu419/KG_op/tree/b7c90df1c9daf305202fa7dbd33f0c991160a746/ArchiveSubspaceIS). The numerical replication below uses only IEEE-118. Other domain and panel results come from the dossier. I did not rerun 96 shards, inspect sealed assets, perform the rehearsal or change the repository.

## 1. The decision-relevant replication

I refit the rank-two M1 archive with 425 tail rows and two ray pairs. I regenerated the nominal 40,000-draw bank, the actual signed proposals for all 80 pilots and the 80 paired MC and primary integration runs at each budget for `ieee118-n2-9`. The bank gave 1,225 hits, $\hat p=0.030625$ and $\widehat{\mathrm{CVaR}}_{.99}=320.398$. Each of these pilots activated. The last column is a separate population calculation derived below.

| Budget | Raw $p$ MSE / MC | CV $p$ MSE / MC | CVaR MSE / MC | Day-9 CVaR VRF | Lower limit on population CV $p$ MSE / MC |
|---:|---:|---:|---:|---:|---:|
| 128 | 5.434 | 5.435 | 0.1774 | 5.64× | 1.375 |
| 256 | 2.876 | 2.897 | 0.1312 | 7.62× | 1.328 |
| 512 | 2.822 | 2.804 | 0.2144 | 4.66× | 1.262 |

The dossier's **5.2–8.3×** refers to the full 12-day shift panel. Likewise, `x_S=1.140` and `x_Y=1.219` at 256 are panel values. For `p_cv`, panel `x_G` is 1.195, 0.890 and 0.964. Only 128 fails the upper safety cap. All three fail the benefit requirement. The adverse day is real, but those are distinct findings.

### What the proposal actually missed

Write $E=\{L>0\}$, $Y=U^\top Z$, $\Pi$ for a frozen pilot history, and $r_\Pi$ for the tilted density divided by nominal density in the projected coordinates. The full weight is $W_\Pi=1/(\alpha+(1-\alpha)r_\Pi)$, with $W=1$ on abstention. A small $\|Y\|$ does not determine $r_\Pi$. The direction and signed mixture matter.

At 256, crossing the independent nominal hits with the signed pilot proposals gave the following results.

- 507 of 1,225 hits had $\|Y\|<2$. Their mean weight was **3.862** and just **2.17%** of those hit–pilot combinations had $W>9$. They supplied **89.46%** of the raw probability second moment.
- I defined small losses by $0<L\le\hat\eta$, using the bank's fitted 99% VaR of 221.214. Of 826 such hits, 400 had low projection. Their mean weight was 3.922 and 2.25% exceeded 9. This uses a stated cutoff and a different bank from the 12,000-draw diagnostic.
- All 826 small hits together supplied **79.43%** of the raw second moment and exactly **zero** of the squared fixed-threshold hinge. The ratio $\sum W(L-\hat\eta)_+^2/\sum(L-\hat\eta)_+^2$, averaged over pilots, was 0.124. That ratio explains the mechanism. The fitted RU estimator's finite-sample MSE is measured separately.

**Recommended paper wording** — “Under the outage, the archive proposal undersampled moderate losses. These losses dominated the probability estimator's second moment but made no contribution to the fixed-threshold CVaR hinge. The separation is consistent with the leakage mechanism in Theorem 3.”

Avoid claiming that 47% of hits received weight 10 or that the geometric count verifies a particular theorem threshold. For $\delta_\epsilon=\Pr_{\Pi,P}(r_\Pi\le\epsilon\mid E)$ on the active histories, the observed values at $\epsilon=(.001,.01,.05,.10,.25)$ were $(0,.0049,.0620,.1257,.2384)$. The corresponding plug-in raw risk floors from $m\ge\delta_\epsilon/(\alpha+(1-\alpha)\epsilon)$, truncated at zero, were $(0,.016,.452,.718,.800)$. No single one establishes harm. The full mean weight does.

## 2. A stronger result for the frozen estimator

Condition throughout on a fixed archive and task. Let $n=B-n_0$, $0<p=P(E)<1$, and $m=\mathbb E_\Pi\mathbb E_P[W_\Pi\mid E]$. On each of the $n$ fresh iid proposal rows write $X=W1_E$ and $C=W-1$. Change of measure gives $\mathbb E_Q X^2=p\,\mathbb E_P[W\mid E]$ for each pilot. Both the raw and cross-fitted probability estimators have conditional mean $p$. Hence

$$
R_{\rm raw}=\frac{\operatorname{MSE}(\hat p_{\rm raw})}{p(1-p)/B}
=\frac{B}{n}\frac{m-p}{1-p}.
$$

At 256, $(\hat m,\hat R_{\rm raw})$ was $(.157,.162)$ on aligned day 1, $(.952,1.049)$ on aligned day 9 and $(1.787,1.999)$ on N-2 day 9. The final ratio differs from the observed 2.876 because the former estimates population risk and the latter divides two noisy 80-replay MSEs. At 256 the empirical MC denominator was 77.1% of the plug-in Bernoulli variance.

### Why the current probability control cannot rescue this day

The [implementation](https://github.com/erzhu419/KG_op/blob/b7c90df1c9daf305202fa7dbd33f0c991160a746/ArchiveSubspaceIS/src/archive_subspace_is/gates_and_estimators.py#L326-L345) clips each opposite-fold slope to $[0,.01]$. Conditional on $\Pi$, put $V=\operatorname{Var}_Q(X)$ and let $\bar b$ be the row-weighted mean of expected opposite-fold slopes. Then

$$
\operatorname{Cov}_Q(X,C)=V-p(1-p),\qquad
n\operatorname{Cov}(\hat p_{\rm cv},\hat p_{\rm raw}\mid\Pi)
=V-\bar b[V-p(1-p)]\ge .99 V.
$$

For different rows $i,j$, the term involving $b_{-i}C_i X_j$ has zero expectation because $C_i$ is centered and independent of the pair $(b_{-i},X_j)$. For $j=i$, the slope is independent of its held-out row. Cauchy–Schwarz and integration over pilots now give

$$
\boxed{\operatorname{MSE}(\hat p_{\rm cv})\ge .9801\,\operatorname{MSE}(\hat p_{\rm raw}).}
$$

The maximum possible population reduction from this clipped correction is 1.99%. This statement applies to the implemented full-support iid mixture and cross-fit, including abstention. A ratio from a finite collection of replays need not obey the population inequality.

### A retrospective lower confidence bound

The last column of the table uses a conservative argument that respects the shared bank. It is an exploratory, fixed-procedure calculation, separate from the registered gates. Assume independent pilot histories, independent iid nominal draws, and independence between those streams. Allocate $a=.05/(2\cdot72)$ across two steps and 24 fixed IEEE days times three budgets. Only the selected days were replayed here. The union bound allows choosing a day within that family and requires no independence across budgets. It does not cover selection among estimators or studies.

1. Given the nominal bank of $h$ hits, put $F_j=h^{-1}\sum_i W_{\Pi_j}(Z_i)$, $\mu_h=\mathbb E_\Pi[F_j\mid\mathrm{bank}]$. Markov's inequality and pilot independence imply $\Pr(a^{1/80}\min_j F_j>\mu_h\mid\mathrm{bank})\le a$.
2. Given $h$, $\mu_h/10$ averages $h$ independent $[0,1]$ quantities with mean $m/10$. For such a quantity $T$, $e^{sT}\le 1+T(e^s-1)$ for $s>0$, yielding the binary KL upper-tail bound. Take $z=a^{1/80}\min_j F_j/10$ and solve $\mathrm{kl}(z\|u)=\log(1/a)/h$ on $0<u<z$. Monotonicity of the lower endpoint and a union bound give $m\ge10u$ at the stated family coverage. Assign zero if there are no hits or $z=0$.

Here $10u\simeq1.2275>1$ at every budget, so $(m-p)/(1-p)\ge m$ and $R_{\rm cv}\ge .9801(B/n)10u$. Even the lower limits exceed 1.25 for this one day. This result concerns the conditional population MSE relative to true crude MC variance. It gives no panel-wide failure verdict and treats neither the 98,000 hit–pilot combinations nor the three budgets as independent replicates.

## 3. Why I would stop method development

For a projected proposal with density $q(y)$ and nominal density $\phi(y)$, the second moment for integrand $f$ is $\int \phi(y)^2 \mathbb E[f^2\mid y]/q(y)\,dy$. Minimizing this integral gives $q_f\propto\phi\sqrt{\mathbb E[f^2\mid y]}$ without a floor. With $q\ge\alpha\phi$ the solution is $\phi\max\{\alpha,c\sqrt{\mathbb E[f^2\mid y]}\}$, with $c$ chosen to normalize. The two conditional moments for $1_E$ and $(L-\eta)_+$ generally differ. This calculation concerns a fixed hinge and explains the competing sampling objectives.

Increasing defensive mass, changing rank or reserving a probability-only stratum can help a particular contingency. None offers a demonstrated uniform improvement at the same budget and unchanged CVaR risk. Nor do the two optima prove that the present estimator is Pareto optimal. A future study could test different allocations for the two objectives. Another choice fitted to day 9 would give weak evidence for the present paper.

## 4. Proposed prospective confirmation amendment

The [current manifest](https://github.com/erzhu419/KG_op/blob/b7c90df1c9daf305202fa7dbd33f0c991160a746/ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1.json) requires `requires_v2_2_all_passed=true`. The [evidence check](https://github.com/erzhu419/KG_op/blob/b7c90df1c9daf305202fa7dbd33f0c991160a746/ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py#L161-L219) recomputes the full scorecard. The condition for the earlier clearance was therefore unmet. Preserve `all_passed=false`, all original metrics, every unsuccessful development round and the v1.0 gate. Record the exception as a **new, dated test of a reduced claim** selected after seeing the suite_seed=2028 development results. If the study cannot formally amend its release conditions, keep it sealed.

I recommend the following exact scoring rules for `confirm_v1.1`. Pass the package only if all five components pass. From the same immutable outputs also publish the original v1.0 scientific scorecard, clearly labeled. No second attempt and no choice between scorecards after observing results.

| Endpoint | Binding rule in the proposed amendment |
|---|---|
| C1 · Integrity | For the six domain-budget cells, compute the existing oracle-aware $z$ values for raw probability, CV probability and target zero mass. Form 18 two-sided normal $p$-values and require no rejection by Holm at family level .05. Keep zero replay violations of $L\le U+10^{-10}\max(1,\lvert L\rvert,\lvert U\rvert)$ and every eight-block $z_L\le2,\ z_U\ge-2$. Fail on missing required statistics. |
| C2 · Aligned CVaR at 256 | Require paired one-sided 95% lower bounds strictly above 1 versus MC **and** archive-projected CE separately on each domain. Require the same versus symmetric no-pilot DIS on the equal-domain aggregate. Retain the IEEE point threshold of at least 2× versus structural OMC for CVaR. Report the original probability threshold and outcomes as mandatory secondary results. |
| C3 · Rotation at 256 | Retain all six point thresholds, at least 2× against the radius- and pair-matched axis comparator on raw probability, CV probability and CVaR in each domain. |
| C4 · Decisions at 256 | Preserve the paired IEEE regret tests with both upper ends of the two-sided 95% intervals below zero versus MC and structural OMC. For the balanced KF49 panel of 48 tasks, with $D=G-M$ and $M$ structural OMC regret, require both one-sided upper 95% bounds for $D-.15M$ and $-D-.15M$ below zero. Show the pair-intersection comparator beside them. |
| C5 · Controls and shifts | Keep **all 18** exact-null cells and every original control, including orthogonality, abstention CP lower bound, Theorem 5, stratified check and common-noise invariance. Require the existing shift test below in **12** metric-budget cells, all nine KF49 cells plus all three IEEE CVaR cells. Publish all six IEEE probability cells with original pass flags, task-level values and worst days. Require complete zero-shot evaluation of both frozen predictors with no undefined labels or refits. |

For C5 let $x_A$ be the equal-task average of MSE ratios relative to MC for arm $A$, with $G,S,Y$ the primary, static and symmetric proposals. Retain the original fixed-task, paired 20,000-draw bootstrap and require

$$
U_{.95}(x_G)\le1.25\quad\land\quad
\left[U_{.975}(x_G-1)<0\ \lor\
\{U_{.975}(x_G-x_S)<0\ \land\ U_{.975}(x_G-x_Y)<0\}\right].
$$

Assign the shift metric sets by **design before access**, regardless of observed overlap or benefit. A pass supports average performance on the tested days and topology. It supplies no per-day guarantee. The exact-null certificate has different assumptions.

For C1 the first Holm cutoff corresponds to $|z|\simeq2.9913$. The dev $z=2.627$ gives a two-sided $p=.00861$ and a 27-fold adjusted value of .233 if smallest. The 23.8% family-error calculation assumes independent tests, which is implausible with common replays. Holm handles dependence given valid marginal tests. Here the normal approximation remains a diagnostic and failure to reject cannot certify unbiasedness. On nonnegative losses at threshold zero also check $\hat p_{\rm raw}+\widehat P(L=0)=\bar W$ per replay and report the drift of $\bar W$ from 1.

For C2 preserve the [paired estimator](https://github.com/erzhu419/KG_op/blob/b7c90df1c9daf305202fa7dbd33f0c991160a746/ArchiveSubspaceIS/scripts/run_sealed_confirmation.py#L609-L647), the reciprocal of the mean taskwise primary-to-comparator MSE ratio. Dividing two marginal harmonic VRFs gives a different quantity. The IEEE CE lower bound **0.936** leaves superiority unresolved. In the other two dev domains CE abstained 100%, making the pooled bound **2.018** especially unsuitable as a substitute.

## 5. Release checklist and manuscript limits

- **P0 — Register before any live access.** Freeze `focused_G_C_sqrt`, radius 1.45, cap 4.0, width .35, scale 1.15, $\alpha=.10$, $n_0=(16,24,24)$, $h=(3,4,4)$ and the existing CV clip. Pin the original failed scorecard and its full provenance, frozen predictor, amended manifest, analysis code and all live seeds. Bind eligibility to that specific review and unchanged evidence. Require one shared reservation across versions. Preserve the documented infrastructure-only retry policy.
- **P0 — Rehearse the release build.** The [runner](https://github.com/erzhu419/KG_op/blob/b7c90df1c9daf305202fa7dbd33f0c991160a746/ArchiveSubspaceIS/scripts/run_sealed_confirmation.py#L136-L195) and [eligibility check](https://github.com/erzhu419/KG_op/blob/b7c90df1c9daf305202fa7dbd33f0c991160a746/ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py#L222-L267) currently share seeds between rehearsal and live operation. In the amendment, separate rehearsal streams while retaining the registered live seeds. Run `--dry-run-dev --rehearsal` with case57 and authenticated 1999–2010 KF49, no smoke or synthetic fixture, 8/16/16 replays. Require all panel, provenance, RU, null and predictor checks. Use rehearsal only for integrity. Verify scorecard serialization on success and failure. Then permit one live run.
- **P1 — Preserve evidence in that run.** Before rehearsal, retain nominal hit projections and losses, signed pilot counts or resulting proposal masses and effective $\alpha$, plus paired task outputs. The current [oracle](https://github.com/erzhu419/KG_op/blob/b7c90df1c9daf305202fa7dbd33f0c991160a746/ArchiveSubspaceIS/scripts/run_sealed_confirmation.py#L291-L323) stores losses without projected coordinates. Compute actual hit weights and hinge contributions for every IEEE task with no extra simulator calls. Report all adverse tasks even if the narrower package passes.
- **P1 — Keep the predictor claim precise.** The [existing predictor](https://github.com/erzhu419/KG_op/blob/b7c90df1c9daf305202fa7dbd33f0c991160a746/ArchiveSubspaceIS/scripts/run_sealed_confirmation.py#L776-L802) already tests ridge and $H\ge h_{\min}$ using replay 0 and later **CVaR** labels. The dev 223/225 represents 75 tasks at three budgets. For the binary rule AUC equals balanced accuracy. Report confusion counts by domain and shift class, results excluding exact nulls, and errors on partial overlap. Group budgets within task for uncertainty. Do not infer probability protection from this label.
- **P2 — Scope the claims.** The 5.61× is the highest pooled CVaR point estimate among common arms. OMC leads pooled probability 2.68× to 2.28×. KF49 regret improves over structural OMC, 0.1098 versus 0.1247, while pair-intersection OMC attains 0.0521 and 71.67× CVaR VRF. KF49 confirmation fits an archive within the held-out covariance regime and tests transfer across tasks in that regime. IEEE tests multiple operating days on one chosen outage. Neither design establishes universal shift safety.

**Final decision** — Freeze development. Keep the current unlock closed. Authorize one prospective CVaR and decision confirmation after the amendment and qualifying rehearsal. Preserve a negative probability result as part of the main paper.

### Reproduction

Use the companion `ArchiveSubspaceIS_R4_probe.py` in the pinned Linux environment with the project directory as its argument. The optional `--moments-only` flag omits the expensive integration replays. The script regenerates only IEEE-118 dev data and reports both empirical replay ratios and conditional weight diagnostics. The reference bank is finite. The code does not change the official scorecard.

