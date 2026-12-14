# Paper 4 | B3 pre-submission ruling

*When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty*  
Operations Research · Simulation Area · 14 December 2026

**Hold for a focused minor revision.** I find no fatal scientific, mathematical or disclosure defect in the signed-off text. Four issues warrant changes before submission. The paper can close all four with the existing results. The two policy calculations in Part IV are new analytical extensions developed in this review. They are optional, outside the registered record and absent from the signed-off source.

## I. Strongest rejection argument

> I recommend rejection because the paper has yet to show which of its results should change a simulation buyer’s decision. In the positive example, 128 disjoint binary interactions permit the analyst to implement an arbitrary sign matrix, Gaussian CVaR reduces to identifying a variance class, and every customer is barred from learning from other customers’ simulations. The offered justification for that last restriction is simultaneous commitment. A centralized planner can pool simulation outputs before committing a decision. That distinction can reverse the purchase recommendation at the authors’ own long-horizon parameters. Proposition 4 correctly prices one transfer rule against optimized direct experimentation, yet its two archive sizes face different opportunity budgets. A buyer with one budget still lacks a prescription for dividing it. Nor does the replication theory supply one. The leading affinity criterion, exact support recovery and operational regret favor different depths, and the paper’s own bounds make three depths economically indistinguishable in its showcase. The scheduling study changes the response law, policy, action geometry and observation protocol together. Its archive loses even to the nominal schedule. That candid failure leaves the journal with a sharp example of controlled sensing and several statistical results whose joint operational significance remains unclear.

## II. Four findings and minimum viable repairs

### P1-01 | State what the buyer can buy and what each decision maker can observe

**Abstract, §§1, 3.2–3.3, 6.2–6.3, 8.** The formal no-sharing condition is explicit. The example offered to justify it at source lines 114 and 208 is insufficient. Waiting for field outcomes does not prevent pooling simulated observations, a common option for a single planning group. The effect is first order. At full inheritance and 256 deployments, relaxing only this restriction admits direct risk below 0.01637 even though every purchaser with 32 target calls per deployment faces risk above 0.021078. Part IV gives the construction.

**Replace the motivation with the following contract.**

> Each deployment may use the common purchased archive and its own simulator history. Until its choice is irrevocable, it cannot receive another deployment’s probe responses, estimates, or decisions, including through a central planner. Separate clients allowed to consult a common historical data product but prohibited from exchanging current simulation outputs provide one example. Simultaneous field commitments alone do not impose this restriction. We price a specified purchase with a fixed per-client online allowance. The seller can generate historical off-menu designs even when a client can evaluate only its current menu.

This makes the source-versus-target access asymmetry visible. The two offers at $H=64$ imply direct counterfactual budgets of $32+3072/64=80$ and $32+12288/64=224$. Under a common envelope of 224, a buyer allowed to recycle the difference could buy 12 tasks and retain **176** online calls per deployment. That is a different problem. Add one sentence after Proposition 4 excluding optimization over purchase size and this type of hybrid. The paper already distinguishes a fixed archive rule from optimal direct policies at line 506. Keep that distinction. No stronger theorem is required.

**Propagate the contract into the recommendations.** These are consequences of one scope issue.

- Replace “transfers safely” with “the historical support is informative about the target support when inheritance is positive, while the new polarity remains fair.” An optimal user can ignore data. Fixed borrowing can still be harmful.
- At $L=2$ the construction holds the number of actions fixed and **changes their feature vectors**. Each product row has 64 negatives in place of one. The comparison of probing classes holds the physical menu fixed at a given $L$.
- Write $H^\star_{\rm cube}\in[65,193]$ for the first strict fixed-policy win at $\rho=1$. Direct wins through 64 and transfer is guaranteed from 193 onward. Use the corresponding $[2,11]$ bracket for the menu. Avoid writing $H\in[65,193]$ as the winning region.
- The three-use result is expected net payback against menu-only probes at $C=32,\ M=48,\ L=128,\ \rho=.9,\ p_{\rm off}A_{\rm off}=\Delta$. The 89-use example at $\rho=.1$ is a sufficient menu bound at the same price. The $M=48,L=8$ statement “only when sunk” applies to the tested grid, with $H=256$ unresolved. Every finite $H>A_{\rm off}$ also gives $C_H=32$ under the floor convention.

### P1-02 | Tie the depth calculation to a purchase threshold and stop where the mathematics stops

**Abstract, §§1, 3.3, 4–5, 7.1, 8, EC.1, EC.3–4, EC.6.** The paper itself gives the correct limitations at lines 387 and 413. Its summary and managerial prescriptions occasionally outrun them. In Table 3 at $B_s=64$ both leading coefficients maximize at $r_s=8$. Observed unit-scale and invariant MAP recovery maximize at 16 and 4. The latter differs from 8 by one block. At $B_s=128$, the best displayed invariant RMSE occurs at 32. These outcomes concern different objectives. Call Study 1 a finite-grid recovery and policy-selection diagnostic.

**Use this connection in place of a generic recommendation to change depth.** Put $q_L=(1/2-e)(L-2)/(L-1)$ and let $d$ be a specified direct risk in gap units. Conditional on $L>2,\rho>0,b>0$, the fixed rule wins exactly when

$$
P_g < \frac{d-e}{\rho q_L}-\frac{1-\rho}{\rho}\left(1-\frac1L\right).
$$

A direct lower bound on the right gives a sufficient buy test. A feasible direct upper bound can rule out a purchase when the archive risk exceeds it. This turns the error bound in Theorem 5 into an economically sufficient design test. At the primary point the menu lower bound gives a support-error tolerance of about **0.573**. The cube witness yields a negative tolerance since $0.059595<e$. Even perfect source support recovery cannot rescue this fixed rule there. At $M=48$, depths 4, 8 and 16 can change its normalized risk by at most $q_{128}\rho\,7.29\times10^{-12}<3.14\times10^{-12}$. The depth-8 bound is sharpest among those displayed. The economic decision is insensitive within that set.

**Optional contrast using the same offer.** An archive with one row of depth 256 per source has $P_g=127/128$ and fixed-rule risk 0.493223. A feasible direct rule samples eight distinct groups 28 times each and chooses the smallest raw second moment. If the special group is sampled, the sum of the two sign-specific error bounds is at most $8 F_{28,28}(e^{-0.8})$. Otherwise the average error is $1/2$. Thus

$$
d^\star_{\rm menu}(224)\le\frac12(1-8/128)
+\frac{8}{256}\,8 F_{28,28}(e^{-0.8})<0.473545 .
$$

So a one-row archive loses to menu probing while the 32-row archive wins at the same price. This extreme allocation lies outside the interior optimization grid. It is a consequence of the model, with no empirical claim. It shows exactly why breadth can matter while fine depth optimization may not.

**Scope edits for this same issue.**

- Specify “weak-signal depth maximizing the leading pairwise Hellinger deficit” and “conditional exponents at fixed depths.” Distinguish the two limit orders and retain the admissible-grid condition. Use “iid design rows” at line 336. Sampling with replacement does not guarantee distinct sites.
- At line 378 agreement gives a zero row log-likelihood ratio **under matched fixed polarities**. In the mixture, an agreeing row can identify the shared sign and thereby help interpret another row. For example, the columns $(+,+)$ and $(+,-)$ differ in their two-row dependence even though row one agrees. Full-task equality up to sign is genuine aliasing.
- Use §5 to identify what can break between the variance experiment and a decision. Lemma 1 optimizes a true-column moment score. Proposition 2 concerns independent sites and fixed latent dispersion. Replace the general causal claim at line 419 with “Under correctly specified Gamma ratios the joint mode has a strictly negative limiting intercept shift. Under misspecification its leading coefficient is $1/2-aV$.” Standardized uniform replicates at $r=8$ give $aV=.475$, hence a **positive** leading shift. Proposition 3's moment-only floor does not apply to a rule observing residual tails. Its common-shift result assumes unchanged means, folds and recalibration.

### P1-03 | Make the negative operational evidence interpretable

**§7, EC.5, Table 5.** The development failure is reported honestly. A reader is still missing two facts needed to interpret the change of setting. The template library supplies deterministic project structures. The stochastic overlay and within-template source regimes are synthetic. The C99 implementation uses an event-driven parallel schedule generation scheme. “Serial schedule generator” at line 558 describes a different scheduling procedure if read in its technical sense.

**Replace the method description with a short EC paragraph.** The following matches the pinned parser, scheduler and evaluation driver.

> Decisions specify activity modes. At each event, release simultaneous completions, scan ready jobs by decreasing nominal remaining path length with increasing job ID as tie-break, and start each feasible job. Advance to the earliest completion. The implementation is single-threaded. Given nominal duration $d_i$, let $w_i=u_i/(u_i+v_i)$, where $u_i,v_i$ are the two renewable resource requests divided by their respective capacities, using $w_i=1/2$ when both vanish. We impose a synthetic shock law
> $$
> G_i=.11W+.18[w_iP_1+(1-w_i)P_2]+.12\epsilon_i,\qquad
> T_i=d_i\exp\{\zeta(2w_i-1)+G_i-\operatorname{Var}(G_i)/2\}(1+1.5w_i J_{\rm shock}).
> $$
> The independent standard normals $W,P_1,P_2$ and independent Bernoulli$(p)$ shock are shared within a scenario. The standard normal variables $\epsilon_i$ are independent across activities and independent of the common shocks. The fit uses independent scenarios by site. Menu races and finalist comparisons pair actions on common scenarios, charging each action–scenario evaluation.

Keep the source-regime parameters, fitting/finalist split and timed fallbacks already in the text. The three sunk comparisons rule out a crossing **observed against this race on the development grid**. At lines 451 and 577 say the skew difference is compatible with attenuation of a common level error. Under otherwise identical inputs, a pure common shift alone would give zero. The contrast does not establish a causal decomposition.

**Recover the design history in one sentence.** The Round 8 manifest explicitly separates a prior exploratory comparison from the Study 1 confirmation. The manuscript presents the winner among surrogates without that useful transition. Add “A separate, post hoc equal-cost direct race on the multi-pair menus substantially outperformed the selected transfer rule, motivating the paid comparison in Study 2.” The internal ledger gives 0.1017 for direct, 0.1034 in an independent replay, versus 0.8321 at depth 8 for transfer. These are exploratory summaries with different aggregation from the 0.5651 cell. Keep them outside the registered 21 contrasts. No result is being reclassified. The same history gives no basis for claiming protection of the selected model against severe contamination.

### P1-04 | Certify the strict information bound used for materiality

**Proposition 4(b), EC.2 line 853.** Both numerical KL values are correct. Reporting numerical integrals without an enclosure is the weakest proof step because the stronger margin uses a strict inequality. Combined with binary-entropy Fano, the older $0.04$ bound proves the direction at $C=80$ and leaves the stated $>0.025$ margin unproved. The following paragraph closes the gap.

For $s=\pm1,\ w_+=.45,\ w_-=.55,\ Z\sim N(0,1)$, define

$$
g_s(t)=-\log\!\left[w_s+(1-w_s)
\exp\{sb-(e^{2sb}-1)t/2\}\right].
$$

Then $D(P_s\Vert Q)=E g_s(Z^2)$, and $g_s$ is concave as the negative log-sum-exp of affine functions. Partition $|Z|$ at $0,.25,.50,\ldots,4,\infty$. In bin $[a,c)$ put $p=2[\Phi(c)-\Phi(a)]$, $m=1+2[a\phi(a)-c\phi(c)]/p$, taking $\infty\phi(\infty)=0$. Conditional Jensen gives $D(P_s\Vert Q)\le\sum p g_s(m)$. The two upper sums are below **0.036796** and **0.036311**, respectively. This includes the unbounded tail. For reproducibility the accompanying checker encloses $\operatorname{erf}(x)$ by integrating the degree-100 Taylor polynomial in $t^2$ for $e^{-t^2}$, adding absolute remainder at most $2x^{203}/(\sqrt{\pi}\,101!\,203)$. The entropy slack at $p_+=.27$ is $0.00084091$ nats. This establishes the strict $0.135$ bound with room to spare and is independent of the numerical utility excluded at Round 8.

## III. Claim-by-claim disposition

| Signed-off item | Decisive check and boundary |
|---|---|
| Abstract | The one-use, 256-use, two-group and interior conclusions have the stated directions. Clarify that it is a 128-action constructed Gaussian experiment, 16,384 draws **per stochastic risk**, named controls in the simulation and direct-class claims in the subsequent proof. The 150 templates are development evidence. See P1-01 and P1-02. |
| Theorem 1, EC.2 | Per-batch affinity $\operatorname{sech}(b)^{q_{\rm obs}/2}$ is history-independent, so common adaptive kernels preserve the product. The estimation, testing, balanced $F$ and frozen-direction projection arguments hold. The projection is a squared coefficient loss, with no universal regret interpretation. |
| Proposition 1, EC.2 | Integer strict and weak frontiers have the correct order, including $m=0,\infty$. The remainder variant requires independent ex ante allocation. The two-action Gaussian example and strict positive-gain payback formula are consistent. The restriction is equal per-use allowances under the stated information structure. |
| Theorem 2, EC.2 | At one use, the balanced screen has risk at most 0.003961 against a universal sign floor above 0.021078. At 256 uses under full inheritance the original direct lower bounds 0.18359375 and 0.09881256 exceed the fixed rule’s 0.066249 upper bound. For two groups, $U=\sigma\chi_{J'}(x_1)$ is independent of the archive and support, and the simulation argument reproduces unrestricted requests. See P1-01. |
| Theorems 3–4, EC.1 | Mixing signs before taking square roots, the $L^2$ remainder at fixed $B$, Dirichlet moments, continuous localization and divisor qualification hold. The linear breadth coefficients are 1 and 3. Sign imbalance changes the order. Pairwise independence suffices. Balanced orthogonal designs give a different conditional criterion. |
| Theorem 5, Corollary 1, EC.1 | The scale-shift integration, mixture cost, overlap ordering and uniform exponent support bounded fixed-signal depth for fixed $M,D$ with a feasible benchmark. The reversed limit orders use a common pair-affinity objective. The conditional exponent $(r-1)\log\cosh(b)/(4r)$ compares fixed depths on typical prefixes. See P1-02. |
| Lemma 1, EC.3 | The replicate variance, centered quadratic moments and localization require the stated moment conditions. The score maximizers on the reported grids are $8,8,16$ for Gaussian and $4,8,8$ for Laplace. The statistic is distinct from the deployed top-eight screen and from likelihood decoding. |
| Proposition 2, EC.4 | Strict posterior Jensen, the uniform-integrability argument, Lambert expansion and joint-Hessian correction yield $c_t+\Delta_t=(a+1)t^3/6+O(t^4)$ after the site limit. The non-Gaussian residual is $(1-aV)t+O(t^2)$. See P1-02. |
| Proposition 3, EC.4 | Homogeneity gives pathwise cancellation under a common shift. The two-point laws preserve each action's own moments. Equalizing the two regret branches gives 0.0970228339 for the restricted moment experiment. |
| Proposition 4, EC.2 | The adaptive null uses $\mathrm{kl}(1/128\Vert\bar s)$ in the right direction. Checked all 8,128 Paley pairs and the original finite survival sum, yielding 0.059594005343. Menu risk exceeds 0.33089997. At 32 probes the forward bound exceeds 0.46183408 and reverse KL puts each menu policy below 0.53. The two inequalities $2(.53-.10894593)<1<3(.46183408-.10894594)$ certify three uses. Entropy-Fano at 80 and 95 probes and the new brackets check. P1-04 concerns the displayed proof of the stronger margin. |
| Study 1, EC.5 | Three scale regimes, fresh blocks, separate screen, RMSE and VaR, lattice failure and spectral retirement are consistent with the tracked record. The leading coefficients do not predict the exact finite-grid winners. See P1-02 and P1-03. |
| Study 2, EC.5 | The 17 rows reconcile to the development ledger within the reporting precision. Three negative conservative point differences, zero upper-limit passes, eight development DAG components. Ordinary and conservative race gaps are $+.07708$ and $+.07764$. The 235 timed transfer fallbacks, noisy sign disagreement and 4,608/5,376 off-menu fitting calls are disclosed. No inference on 390 excluded templates. |
| Study 3, EC.5 | All 29 stochastic rows, counts, estimates and outward six-decimal intervals match the compact report. All nine displayed delayed rows reconcile. 163,053,568 calls, 90 named, 90 analytical and 60 matched cells give 48/77/115. Primary 0.406006, sensitivity 0.038574. Preserve the four-field draft exposure, replacement stream separation, decoder check and the 50 finite two-group opportunity-cost comparisons. Keep the registered analytical payback bracket separate from Proposition 4. |
| EC.6 and contribution positioning | Maximizing each polarity likelihood and then mixing generally differs from profiling a common scale after mixing. The 15-family matrix can support a bounded contribution in support discrimination, fresh signs and priced observation rights. Keep priority claims off the general KL device, skew correction and break-even arithmetic. No broad priority search is implied. |

**Reading the history.** Round 8 licensed drafting from the frozen studies. It did not certify Proposition 4. Its caution about the old $0.098813$ bound at $\rho=.9$ was correct. The new binary-entropy bound exceeds 0.11488360, which changes the inference without changing the registered ledger. Preserve both dates and both layers of evidence. A code-stage PASS and a submission decision serve different purposes.

## IV. Two optional analytical results from this review

These results address the strongest anticipated objections. Use them only as separately reviewed post-study analysis. Neither is needed to preserve the signed-off theorems. In particular, neither changes any registered grid label.

### A. The reversal survives optimal use of the same purchase

Keep $(M,L,H,C,\rho)=(48,128,64,224,.9)$, independent target innovations, no sharing, and 32 target calls if buying. Define $r^\star_{A,\rm cube}$ as the infimum of normalized risk over every rule using that archive and at most 32 arbitrary cube probes. I obtain

$$
d^\star_{\rm cube}(224)<0.054589
<0.07541011<r^\star_{A,\rm cube}
\le r_A(.9)<0.330899<d^\star_{\rm menu}(224).
$$

Thus even optimal use of this particular purchase loses by **more than 0.02082** to unrestricted direct simulation. Any restriction of post-purchase probes that still permits the original policy preserves the ordering. No claim about purchases of other sizes follows.

**Direct upper bound.** In the signed paper's Paley construction use exactly the same probes, scores and $\theta=52$. Let $R(t)=P(-W_{56}\ge t)$, obtained from $S_{56}$ by exchanging the rates. For the positive sign, split $D_j\le0$ by $-D_j\in[t_i,t_{i+1})$ with cuts $0,2,4,6,\infty$. If the true score is at least 52 and the rival beats the true group, the independent agreement sum must exceed $52+t_i$ in that bin. Thus replace $fS_{56}(52)$ in EC.2 by

$$
B=\sum_{i=0}^{3}[R(t_i)-R(t_{i+1})]S_{56}(52+t_i),\qquad R(\infty)=0 .
$$

Retain the original negative-sign bound $f=R(0)$. The direct upper bound becomes $[1-S_{112}(52)+127 B+f]/2=0.0545883834345\ldots$. This is a sharper probability bound for the very same decision rule.

**Archive lower bound.** Give the purchasing policy the inheritance indicator. Upon inheritance also reveal $J'$. On redraw the archive is independent private randomization. Redraw includes accidental coincidence, so conditioning on $J'\ne J$ here would be incorrect. Granting information can only lower optimal loss. Any policy using fewer calls can be padded with ignored draws.

**Redraw branch.** Reveal the sign and keep only its positive half. Success requires identifying the uniform support. For a single response write $m=(p_++p_-)/2$ for the equal mixture of the two Gaussian densities and $z=\sqrt{p_+p_-}/m$. For either sign $s$,

$$
\int p_s^2/m=2-E_m z^2\le 2-(E_m z)^2=2-\operatorname{sech} b=:j.
$$

Use a common null generating independent responses from $m$ with the same adaptive query kernels. For each support the transcript likelihood ratio $L_i$ has $E_0 L_i^2\le j^{32}$ by iterated conditioning. For disjoint terminal events $E_i$ selecting group $i$, Cauchy–Schwarz gives

$$
\frac1{128}\sum_i E_0[L_i\mathbf1_{E_i}]
\le \frac{j^{16}}{128}\sum_i\sqrt{P_0(E_i)}
\le j^{16}/\sqrt{128}.
$$

The sign-averaged redraw risk is at least $(1-j^{16}/\sqrt{128})/2>0.35944306$.

**Inheritance branch.** Knowing the support reduces the decision exactly to testing the sign. Let $V_n(p)$ be minimum sign error with $n$ probes remaining and prior $p=P(\sigma=+)$. It is concave as an infimum of affine risks of policies. Start with $V_0(p)=\min(p,1-p)$. On $p_i=i/G,\ G=64$, initialize $w_{0,i}=V_0(p_i)$. Lower-bound the continuation value by chords between previously obtained lower bounds. This is conservative by concavity, without any claim that the numerical approximation itself is concave.

For an orientation $+1$ query, a squared observation $y^2$ adds $y^2\sinh b-b$ to the log odds. Write $\ell(p)=\log[p/(1-p)]$. For $0<i<G$ use thresholds

$$
t_{ij}=\left[\frac{\ell(p_j)-\ell(p_i)+b}{\sinh b}\right]_+,\qquad
t_{i0}=0,\quad t_{iG}=\infty .
$$

For each bin $j=0,\ldots,G-1$, put $A_\pm=P(e^{\pm b}\chi^2_1\in[t_{ij},t_{i,j+1}))$ and $P=p_i A_+ +(1-p_i) A_-$. Integrating the chord exactly gives

$$
U_i=\sum_{j=0}^{G-1}
\left\{\big[(j+1)P-iA_+\big]w_{n,j}
+\big[iA_+-jP\big]w_{n,j+1}\right\}.
$$

Indeed the predictive integral of the posterior over the bin equals $p_i A_+$. The opposite orientation exchanges the sign labels, giving $U_{G-i}$ by symmetry. Set $w_{n+1,i}=\min(U_i,U_{G-i})$ and both endpoints to zero. Nonnegative interpolation weights and concavity give $w_{n,i}\le V_n(p_i)$ by induction. The checker yields $w_{32,32}>0.04385090$. Combining the full interval enclosures with weights .9 and .1 gives the lower bound $0.0754101233449\ldots$ and a margin of at least $0.0208217399103\ldots$. Use the unrounded endpoints before rounding the final claim.

### B. A pooled direct rule reverses the 256-use comparison

At $H=256,\rho=1,C=80$ unrestricted direct clients share the same support and have independent target signs. Allow them to exchange first-stage **simulator** summaries before they all commit. Keep each cap fixed. Label the 128 supports by seven bits. For each bit assign 36 distinct clients, using 252 in total. A voter takes 24 observations with all characters positive and 24 with character $j$ equal to $(-1)^{\mathrm{bit}(j)}$. Vote one if the absolute log ratio of the two raw sums of squares exceeds 0.5. Disjoint Walsh pairs make every probe feasible.

For a zero bit, error is $2F_{24,24}(e^{-0.5})$. For a one bit either polarity gives $F_{24,24}(e^{-0.3})-F_{24,24}(e^{-1.3})$. Both are below .233. Conditional independence across voters and counting ties as errors give a support error bound

$$
7P\{\operatorname{Bin}(36,.233)\ge18\}<.003039 .
$$

After the majority estimate, voters whose estimated bit is zero add 32 all-negative probes. Those whose estimated bit is one add 16 all-positive and 16 all-negative probes. The four remaining clients can use 32 of each. For the estimated support, take the first 32 observations of each character, compare raw sums of squares, and choose the special group iff the sign estimate is positive. Each voter uses 80 calls and the four nonvoters need at most 64.

To avoid selection bias, couple this policy to one taking the second stage prescribed by the **true** bit. On correct decoding the two rules coincide, so a union bound uses the unconditional error of the coupled oracle, $F_{32,32}(e^{-0.8})$. Thus pooled direct risk per client is at most **0.016368763**. Even allowing pooled purchaser data, revealing the common support leaves each fresh sign independent of the others. With 32 calls per client the sign floor remains **0.021078492**. This comparison relies on the original individual call caps. It establishes the practical importance of the explicit isolation condition and leaves Theorem 2 intact.

## V. Evidence boundaries and submission decision

I read the signed-off text with SHA-256 `b72ac1730d068078e6492394efb500dd86fdfe20e39c77f614b1f847a03f0356` and the Round 8 ruling. I checked the [release manifest](https://github.com/erzhu419/KG_op/blob/94e05cfcf7c688f8fc8e65fa50ec2fdb47213486/MetaPrior_FourPillars/docs/code_stage_release_manifest.md), [Study 3 registration](https://github.com/erzhu419/KG_op/blob/94e05cfcf7c688f8fc8e65fa50ec2fdb47213486/MetaPrior_FourPillars/docs/study3_preregistration.md), [compact results](https://github.com/erzhu419/KG_op/blob/94e05cfcf7c688f8fc8e65fa50ec2fdb47213486/MetaPrior_FourPillars/workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/study3_results/study3_summary.json), the tracked Studies 1–2 records including the [exploratory decision record](https://github.com/erzhu419/KG_op/blob/94e05cfcf7c688f8fc8e65fa50ec2fdb47213486/MetaPrior_FourPillars/workflow/03_diagnosis/batch_005_phase05_confirmation_results/04_triage_decision.md), and relevant [scheduling](https://github.com/erzhu419/KG_op/tree/94e05cfcf7c688f8fc8e65fa50ec2fdb47213486/MetaPrior_FourPillars/src/metaprior_mmlib) and [screening](https://github.com/erzhu419/KG_op/tree/94e05cfcf7c688f8fc8e65fa50ec2fdb47213486/MetaPrior_FourPillars/src/metaprior_var) sources.

The review covers scientific claims in the supplied text. It does not independently reconstruct the untracked Study 1 raw results or certify every bibliographic entry, PDF layout, graphical rendering, current branch diff, original cluster custody or raw-shard replay. I did not open any excluded template, run a study, or change project files. The separate checker uses mpmath 1.3.0 interval arithmetic with 85 decimal digits of working precision. Its assertions passed. It is a reproducible numerical enclosure, without a formal proof-assistant certification.

**Decision.** Make the four corrections and submit the bounded acquisition result. Retain the scheduling failure in the main text. An editor can still judge the constructed example too narrow. Part IV.A would be the highest-value optional addition if the authors have space to audit a new proof. Part IV.B changes how the operational assumptions should be explained even if omitted. No new experiment, release or evaluation of excluded classes is justified.

```text
VERDICT: minor_revision
P0_COUNT: 0
P1_COUNT: 4
```
