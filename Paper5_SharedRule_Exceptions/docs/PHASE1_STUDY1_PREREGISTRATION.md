# Paper 5 | Phase 1 preregistration for Study 1

**Proposed version 1.0 · 17 December 2026 · CPU only · Zero live LLM expenditure**

Base revision [2c12781512fbaa117dd7d416bd930e8d6141415d](https://github.com/erzhu419/KG_op/tree/2c12781512fbaa117dd7d416bd930e8d6141415d/Paper5_SharedRule_Exceptions). Preserve the original revision and raw archive. Tag a new implementation after the numerical fix, comparator implementation and preflight. This is a proposed preregistration, not a record of an executed campaign.

## 1. Decisions and estimands

**Primary question.** At fixed information rights, does sharing a finite public library reduce sampling cost plus downstream loss relative to competent local and pooled policies? What does it cost to protect against an unseen exception?

**Keep three experiments separate.**

- Panels A–D and F study economic recommendations, allowing wrong decisions. For equal gaps score each path by $R=\Delta^2 N+(x/M)d_H(a,\theta)$. Include every diagnostic and failed or discarded probe. F diagnostics cost one per draw, not one per group decision.
- Panel E studies compulsory, uniformly correct vectors. Report expected cost, family error, its uncertainty, and cost divided by the analytical information lower bound. Do not rank economic recommendations alongside these certificates.
- Panel G studies ever rejecting a true claim in a root. False patches, a wrong fitted prototype, missed exceptions, abstentions and mistaken terminal decisions are separate endpoints.

All synthetic policies use only the declared interface. Public inputs include the design, rules, available radius bound, gap where specified, cost and exposure. Never expose the actual prototype, exception count or mask, evaluation labels, treatment metadata that identifies them, or future seeds. Preserve exact rational inputs 1/5 and 1/20 in the reference implementation. Use outward or exact comparisons at decision boundaries.

**Status of prior information.** The four Phase 0 separation rows, the four-path traces, development experiments and the analytical design calculations in this document are already known. They are calibration cases. New independent simulation roots can test implementation and finite performance. No empirical priority or blind discovery claim attaches to a prediction constructed from these cases.

## 2. Locked matrix

The code in Section 9 expands 150 unique configurations and 125,952 cell–root pairs before methods. The count includes four validation fixtures. Use independent cell–root draws with method pairing inside each root. If pairing across cells is subsequently introduced, retain the shared root as the uncertainty cluster. Do not multiply the number of independent worlds by the number of methods, coordinates or arms.

| Panel | Cells | Data and scientific purpose |
|---|---:|---|
| A | 48 | Opposite prototypes. Short horizon, fitting, inspection boundary and adaptation with one unseen flip. |
| B | 36 | Vary library geometry and radius. Include the regime in which conservative fitting is too expensive. |
| C | 20 | Paired sampling with identical marginal means, plus amplitude and heteroscedasticity. |
| D | 12 | Near-threshold checks, excess exceptions, unequal gaps and two nearly identical patterns. |
| E | 12 | Known product-law vector experiments at three prices and four error targets. |
| F | 18 | Paid group presence with full and incomplete covers, outside exceptions and deliberate bypass. |
| G | 4 | Lifetime false rejection under all-true, mixed, selected and clipped experiments. |

Unless specified, $\Delta=1/5$, $\alpha_F=1/20$, observation price one, and $H=x/\Delta^3$. The public radius is $r$ and the actual number of exceptions is $k$ (field “flips”). Use the same declared $r$ and policy in the clean and flipped cases. For the clean-only strategy always configure zero as its assumed exception count in both cases. That assumption is an ablation.

**Generation.** Draw a uniform prototype index and a size-$k$ mask uniformly without replacement, independently of the prototype. For opposite patterns use all plus then all minus. For Walsh geometry with active length $L$ use rows $i=0,\ldots,K-1$ and columns $j=0,\ldots,M-1$. Set $s_{ij}=(-1)^{\operatorname{popcount}(i\ \mathrm{AND}\ j)}$ on $j<L$ and $+1$ elsewhere. The minimum distance is $L/2$ on the specified rows. Expose the library to every compatible method. Use the first library row for tied scores, unless a method explicitly randomizes. Apply a common random permutation to labels and all associated features before release and record its inverse for scoring. Mask locations in D-near with one flip are chosen outside the unique disagreement coordinate.

**Scalar binary experiment.** Conditional on $j$, independently return $Y=+1$ with probability $(1+\Delta\theta_j)/2$, otherwise $-1$. Keep the full observation tape hidden. Study 1 tests information access and decision patterns, not a claim about ambient optimization dimension.

**Panel C.** In a paired cell set $\nu$ to 0.28, 0.52 or 0.76. Generate binary costs $A,B$ with probabilities $P(1,1)=P(0,0)=(1-\nu)/2$, $P(1,0)=(\nu+\Delta\theta_j)/2$ and $P(0,1)=(\nu-\Delta\theta_j)/2$. Return only $Y=A-B$. Marginals are unchanged, and correlations are $+0.5,0,-0.5$ in that order. One block costs the same across these three cells and represents two physical arms. For amplitude $v$ use $Y=\pm v$ with positive probability $(1+\Delta\theta_j/v)/2$. Use $v=1/2$ everywhere in ampHalf and alternate $1/2,1$ by original coordinate in hetero. Keep the realized channel hidden from solvers beyond its declared bounded equal-gap rights. Assess matched price and raw block counts. Separate variance reductions from search effects.

**Panel D.** The two boundary multipliers $63/64,65/64$ bracket $y=1$ and complement A's equality point. The 8- and 32-flip cases intentionally exceed the public radius 1. In unequal, alternate gaps $0.05,0.35$ by original coordinate. Keep nominal $\Delta=0.2$ as the economic scale and use $(x/M)\sum_j(\Delta_j/\Delta)\mathbf1_{\{a_j\ne\theta_j\}}$ for terminal loss. Treat exact-gap variants as stress controls in this panel and withdraw their exact-gap guarantees. In near, separation is $1/64$ and the only admissible integer radius is zero. Test explicitly that positive radius is refused. A one-flip execution under the zero-radius working model is out of class. Include the hidden-vertex ceiling and the deterministic two-flips-in-one-cell fixture as exact tests outside the stochastic grid.

**Panel E.** Draw a uniform vector on the full cube. Each joint draw contains independent binary coordinates. Share the same menu within each comparison. Price singles at one, vectors at $p$. Test joint acquisition and independent acquisition even when one loses. The exact lower bound is $\min(M,p)\operatorname{kl}(1-\delta,\delta)/D$. Register the factual-only identical-law zero-row example separately. No family-error Monte Carlo claim at $10^{-8}$ is possible with this panel size.

**Panel F.** Full cover uses consecutive cells of four, $G=M/4$. Partial cover uses 16 consecutive cells of three covering 48 of 64 coordinates. Leave the remaining 16 outside. The inside or outside mask is uniform over its specified region. Expose cells after relabeling. Given the fit, a group observation is a fresh sign of mean $+\gamma$ for at least one mismatch and $-\gamma$ otherwise, including singleton and outside queries. No free feedback about the actual event is released. Use the same control of fitted errors and fallback reserve as the proof. Retain all disallowed attempts as bypasses. For the partial $M=64$ tests expect $Q=13$. At $\gamma=0.5$, $n_g=121$ and the gate admits. At $\gamma=0.2$, $n_g=753$ and it bypasses. At full $M=128$ even the 0.2 signal is admitted. Confirm 11 admissions and 7 bypasses across F. No DES-specific group signal is assumed.

## 3. Decision procedures and rights

**Required economic methods on A–D**, including difficult or unfavorable cells, follow below. In F retain the scalar references and the additional diagnostic methods. Pin separate implementation hashes and charge actual computation. A comparator credited with extra information must be labeled as such.

1. **Zero sampling and BestDevFixed.** Report first prototype, independent fair signs, and a fixed rule selected by minimum mean deployment loss on a separate development panel. In a symmetric world the latter may tie all other prototypes. No selection on evaluation roots.
2. **DirectBinaryMinimax.** Use the optimal integer threshold of Section 4. If $Y$ is nonbinary, privately draw $Z\in\{-1,1\}$ with $P(Z=1\mid Y)=(1+Y)/2$ and discard $Y$ for subsequent decisions. Use $Z=Y$ in binary cells. Charge no extra simulator block for private randomization. For $h=0$ recommend independent fair signs. This is the exact local minimax comparator in its specified class.
3. **DirectAdaptiveRaceCRN.** Use raw contrasts, both signed sums and the gap-aware boundary $b=\log(\kappa x/M)$. If $b\le0$ use fair signs. Otherwise compare the proven bound $M(b+\ell)/\kappa+x e^{-b}$ to $x/2$ before sampling and use the cheaper option. On sampling, stop each coordinate at $|\ell\sum Y|\ge b$. Also retain the unrounded random-walk threshold from method 2 applied to raw cumulative observations as an empirical sensitivity. The latter loses the exact binary optimization guarantee.
4. **TwoStageExceptionSolver-v1.** Preserve the pinned code and its no-sampling rule. Run fixed $r=0$ on both members of each adaptation pair as a separate clean-only arm. Also report the public-$r$ fitted recommendation immediately before inspection, charging the fitting work. Comparing this variant with the sweep isolates inspection value.
5. **TwoStageGapTilt.** Keep the same fit size. For $y>1$ use the exponential factors of Section 4, change level $a=\min(r/x,\alpha_F/M)$ and keep level $b=1/(2y)$. Recompute the staged upper bound with these levels and $A,B$ from Section 4. Use no sampling if that bound is at least $x$, with the original first-row default. For $y\le1$ use v1. Run a secondary arm with the same levels and the original linear factors, and an exponential arm with v1 levels. These distinguish the effect of tuning from changing evidence. Only A's eight high-exposure cells require both extra arms. In F use the frozen v1 scalar fit and fallback for every diagnostic comparator. Do not give one group method the improved scalar engine in that comparison.
6. **PooledPlusLocalOverride.** Choose a uniform-fit count from $\{0,\lceil n/8\rceil,\lceil n/2\rceil,n\}$ with $n$ the public fit bound. Pick the top-scoring rule, then use raw cumulative evidence including the fit to override its sign at coordinate $j$ when $-\ell\hat s_j\sum Y_j$ reaches a development-tuned upper threshold. Freeze the fitted sign if the opposite boundary is reached. Choose the two magnitude thresholds independently from $\{1/2,1,2\}\log(1+x/M)$ with a floor of 0.25, or skip all overrides as a separate candidate. Check the final fit sums at the end of fitting before accumulating fresh observations toward the two thresholds. Count fit observations once. No formal FWER credit for selected reuse. Retain the actually tuned winner.
7. **Contextual R&S.** Implement a finite-context pooled Bayesian ranking-and-selection control. Use a uniform prototype prior and independent flips with working probability $\epsilon\in\{1/(2M),r/M,2r/M,0.1\}$ clipped to $[1/(2M),0.25]$. Use the binary channel of method 2. For each pattern form the marginal likelihood by integrating the two signs at each coordinate. Update the joint posterior after every batch, retain uncertainty in the prototype and choose posterior modal signs by coordinate. At each iteration buy a batch at the coordinate maximizing the expected reduction in posterior portfolio Hamming loss per block, integrating over its possible binomial counts. Choose the best positive net gain after subtracting $\Delta^2$ per block, otherwise stop. Here a posterior modal sign tie favors the first library row. Prefer the smaller batch, then smaller public coordinate index on a gain tie. Use batch sizes $\{1,8,32,128\}$ and a uniform pilot of either zero or one block per coordinate. Tune the working prior and pilot only on development data. This is a defined contextual control, not a claimed replication of any named paper. Score against truth. Cap only this empirical control at $\lceil x/\Delta^2\rceil$ paid draws and return the best current vector if the next batch would exceed the cap.
8. **Tuned-CUSUM.** For comparison with the linear sweep use a fresh post-fit, per-site reflected statistic $W\gets\max(0,W-\hat s_j Y-\Delta/2)$, flipping on crossing $h$ and retaining at a fixed inspection horizon. Select $h\in\{2,4,8,16\}$ and horizon $\{32,128,512\}$ on development data. Include no inspection. No blanket FWER credit. Run on A and C only in cells where the primary v1 plan actually sweeps.

**Additional guard methods on F.** Compare the pinned localizer with the identical fit without diagnostics, a sweep of all eligible singleton presence tests with the same outside check and prices, and a randomly repartitioned cover of identical membership and cell sizes. For the singleton comparator preallocate error using the actual maximum number of tests $|U|+\mathbf1_{\{U^c\ne\varnothing\}}$, use the same $\rho$ rule, apply the same cost gate and fresh fallback. Also report an always-attempt version as a priced diagnostic reference. For the partition comparison the menu must explicitly admit both trees to both methods, or randomize the public tree as a paired change of experimental design. Do not compare unequal access as an algorithm effect. Compare statuses, total paid blocks, accepted mistakes, cap breaches, outside discoveries and fallback spend.

**Panel E procedures.** Independent coordinate likelihood ratios, the fixed-size joint Hoeffding procedure, joint sampling with individual likelihood-ratio exits frozen, and the menu choice using joint if $p<M$, singles otherwise. Use $\log(M/\delta)$ boundaries and uniform tie handling. Record the LP dual, feasibility, actual cost and ratio to the lower bound. A mixture of single and joint draws can be an additional empirical comparator.

**Fixtures only.** ScopeVeto-Only requires a genuine zero-remaining-exposure opportunity. Check $H=0$ and a matched positive-exposure fork. Flat-FIFO-Margin and Flat-Signed-Exact receive the identical evidence region, queue and action sets for the three weight shifts in Lemma 2, exact boundary cases $29/69,31/51$, and a global-refit failure case. Signed recomputation must retain, abstain and switch at weights $0.2,0.5,0.8$. There is no scheduling claim from a static one-shot decision. These controls do not add fake factorial cells.

## 4. Analytical calibration and proposed strengthening

Use $\ell=\log((1+\Delta)/(1-\Delta))$, $\kappa=\ell/\Delta$, $D=\ell\Delta$.

### Exact local comparator

On the full cube, take independent uniform sign priors and binary observations. Given a transcript, the parameter-independent action, stopping and randomization kernels cancel in the posterior. Let $H_j=|\sum Y_j|$ at termination. The posterior error at $j$ is at least $1/(1+e^{\ell H_j})$. Integrability and the stopped sum give

$$
\Delta E N_j=E[\theta_j\sum Y_j]=E[H_j\tanh(\ell H_j/2)].
$$

Consequently the following lower bound holds and is attained by stopping each absolute sum at the minimizing integer $h$, reporting its sign or an independent fair action at $h=0$.

$$
V_{\rm loc}=\min_{h\in\mathbb Z_{\ge0}}
\left[M\Delta h\tanh(\ell h/2)+\frac{x}{1+\exp(\ell h)}\right].
$$

The attained risk is identical at every sign vector. Private binarization extends achievability to every admitted bounded conditional law since the conditional binary probabilities are then fixed. This gives full-cube minimax equality. On a restricted class containing two opposite prototypes paired with the same fixed mask, the same lower bound applies to genuinely local rules. Each local stopping rule and terminal action must use only its own data, public inputs and exogenous randomization. Other coordinates cannot convey information via allocation, ordering, termination, time or budget depletion. Under a fair choice between the opposite patterns each marginal is fair, which suffices for the same local posterior proof. The bound does not apply to unrestricted pooling on a restricted class.

For $\Delta=1/5$ enumerate exactly using $t=(2/3)^h$, replacing the two terms by $M\Delta h(1-t)/(1+t)$ and $xt/(1+t)$. Stop when the increasing first term exceeds the best value. Break ties toward smaller $h$.

### Exponential two-sided inspection for known gaps

For $U=\hat s_j Y$ let the evidence for keeping be $\exp(\ell\sum U)$ and for changing be $\exp(-\ell\sum U)$. When $E[U\mid\text{past}]\le-\Delta$, the convex chord on $[-1,1]$ gives

$$
E[e^{\ell U}\mid\text{past}]
\le\cosh\ell-\Delta\sinh\ell=1.
$$

The reverse test is symmetric. The true-directed log drift is $\ell\Delta$ and overshoot is at most $\ell$. With change level $a$ and keep level $b$ use $A=(\log(1/a)+\ell)/\kappa$ and $B=(\log(1/b)+\ell)/\kappa$. Replace the two inspection costs in the original proof and use

$$
U_{\rm tilt}=\Delta^2 n+MB+rA+\frac{MA}{1+x}
 +\frac{x}{M}(Ma+rb)+\frac{x}{1+x}.
$$

For dyadic values of $Y$ in this campaign, test the sums by exact powers of $3/2$ after clearing the denominator. Equivalently certify boundaries by outward arithmetic with equality handled explicitly. The factor does not test the general null $E[U]\le0$. A fair sign would have mean exponential factor $\cosh\ell>1$. Never transfer this formula to the DES without an independently justified gap.

| $M$ | Optimal $h$ | $V_{\rm loc}$ | Protected tilt upper | Frozen v1 upper |
|---:|---:|---:|---:|---:|
| 16 | 15 | 57.113820 | 66.631567 | 168.389036 |
| 32 | 19 | 136.265094 | 119.058940 | 350.146195 |
| 64 | 22 | 316.557480 | 232.928000 | 754.387988 |
| 128 | 26 | 720.931182 | 479.168310 | 1646.480094 |

These rows apply to two opposite prototypes, $x=M^3$, $r=1$. Freeze the original certificate alongside these separate proposed results. At $M=64$ deterministic observations $Y=\Delta\theta$ force at least 124 visits per site in v1 after its 665 fit blocks, because even the smaller boundary is 128 and the favorable factor is 1.04. Thus the frozen policy has worst risk at least 344.04. The local comparator guarantees 316.557481. This is a substantive negative calibration.

### Sharper price of adaptation

For the same policy under both worlds, draw a uniform coordinate $J$. Compare the joint laws of $(J,T)$ under the clean world and the world flipped at $J$ with $T$ the full transcript. Their KL is at most $\kappa R_0/M$. Let $p$ be the average clean coordinate error and $q$ the average probability of retaining the wrong original sign under the corresponding flip. Data processing gives

$$
\kappa R_0/M\ge\operatorname{kl}(p,1-q)
\ge -h_2(p)-(1-p)\log q.
$$

Here $h_2$ denotes binary entropy in nats. For $z=R_0/x\le1/2$, $p\le z$ implies

$$
R_1\ge\frac{x}{M}\exp\left[-\frac{\kappa R_0/M+h_2(z)}{1-z}\right].
$$

It gives 26.377339, 255.673527, 1797.835310 and 10166.203517 at the four original caps. These are improved analytical bounds. The clean-budget constraint and the protected strategy's uniform guarantee describe different policies. Neither result proves dominance over every pooled alternative.

## 5. Independent statistical checks

In each G cell use 8,192 independent fresh roots and a lifetime error budget 0.05. The primary indicator is any first rejection of a true registered claim. Never use a variable number of tested hypotheses as the denominator. Preserve the root's first crossing in the ledger.

- **fair.** Reproduce the seven-sign two-orientation fixture, unit bets with levels 0.025 and 0.05/6. Enumerate the 128 strings separately and require exact probability 3/128.
- **child.** Allocate 0.025 to a parent receiving deterministic $+1$ under a false zero-mean upper null, unit bet until rejection. Start a true child at wealth one with level 0.025. Give it 128 fresh independent fair signs with fraction 1/2. No inherited data or wealth.
- **select.** Sample eight exploratory fair signs, select the first positive orientation if present or the first arm otherwise. Register eight claims in that cyclic order, each at 0.05/8. For 512 rounds, visit the current highest-wealth process, breaking ties by registered order, use a fresh fair sign with bet 1/2. Give idle processes factor one. The exploratory signs are never credited.
- **clip.** Use the null $Z=1-Y_B$ with $Y_B=100$ with probability 0.01 and zero otherwise. At each of 256 rounds the valid primary arm clips at two and subtracts the known exact bias 0.97, then uses bound three, bet 1/2 and level 0.05. Implement the ordinary conservative moment correction separately and require acceptance of its registered envelope. The uncorrected clip is an intentionally invalid diagnostic control. Keep it outside the primary FWER tally.

Use one-sided Clopper–Pearson endpoints with tail 0.05/4 per G cell. Require each upper endpoint at most 0.06, equivalent to at most 443 events per 8,192 roots. This is an engineering tolerance. A failed screen triggers investigation with the original panel retained. This simulation check cannot establish the theorem. Keep one-sided endpoint 1 when all trials have an event. Repair the interior rational tail example before launch and require a non-undercovering endpoint for tested exact rational cases.

## 6. Inference, tuning and execution

**Primary predictions.** The exact local and tilted bounds should have the ordering in Section 4. Test actual v1 and alternative implementations at the A anchors. Treat the M=16 row as open. The threshold $y=1$ specifies the proof policy's decision, not a predicted exact indifference price. Compare forced fit-only and forced inspection at the two neighbors in D and the A equality case for $M=64$. When forcing below the threshold, evaluate the same two-sided formula using $b=\min(0.95,1/(2y))$ and fresh observations. Mark all such forks as auxiliary. Never add marginal fork effects into a whole-policy gain.

**Analytical checks for rare errors.** For the binary opposite-pattern model, compute fit failure by the binomial CDF, retaining the tie rule. Conditional on a correct fit, $k$ signs are wrong. Conditional on a bad fit, $M-k$ are wrong. For v1 propagate the survivor mass on the number of favorable observations after $n$ visits by binomial transitions with probabilities 0.6 and 0.4. Remove mass at the two crossing boundaries after each transition. Sum survivor probabilities for expected visits and first-exit mass for errors. Use exact products or enclosed arithmetic. At truncation $T$ with survivor mass $S_T$, remaining probability of error is at most $S_T$. Remaining expected visits are bounded by
$S_T(\log(1/q)+\log(1+\Delta)-T\log(1-\Delta))/(\Delta^2/2)$ for the true-direction level $q$. Propagate error to the economic scale. Require a remaining scaled uncertainty below $10^{-5}$ for the four high-exposure anchor sizes. For the exponential rule in the binary model the walk has constant integer barriers. Use exact absorption probabilities and Wald's identity. With the plus direction oriented to truth, upper integer barrier $u$, lower barrier $-l$ and $t=(1-\Delta)/(1+\Delta)$, the wrong-exit probability is $q=(t^l-t^{u+l})/(1-t^{u+l})$ and mean length is $[u(1-q)-lq]/\Delta$. Report these results alongside sample averages. Do not interpret zero simulated mistakes as zero terminal risk.

**Numerical preflight reference.** At $M=64$, $x=64^3$, uniform opposite prototypes, $r=1$, binary outputs, and the 665-block fit, a numerical survivor recursion for the original linear procedure gives approximate risks 654.1874 and 662.4477 (zero and one actual flip). For the new tilted procedure with $a=1/x$, $b=1/128$, the corresponding risks are approximately 181.1027 and 216.3918. Expected terminal loss for the tilted one-flip case is approximately 32.46. Keep the sampling and deployment components separate. These are analytical preflight predictions from the model, not a new bank of observed runs. Recompute them independently with the stated tail safeguards.

**Performance inference.** Primary empirical contrasts are tilt minus PooledPlusLocalOverride and tilt minus contextual R&S at $M=64,128$ in A at $x=M^3$. For each method compute the equal-weight average over clean and one-flip risks, then paired differences within each world type. Use 20,000 stratified paired bootstrap replicates and Bonferroni two-sided 98.75% intervals for these four contrasts. Report conditional means by world and the worse of the two means separately. Bootstrap intervals are descriptive when rare outcomes are undersampled. For a positive claim require the upper limit below zero and an additional tail sensitivity that preserves the sign. For example, give a simultaneous binomial upper bound on the probability of any unobserved error for each affected arm and multiply by the largest relevant terminal loss. Use exact evaluation where available. If unresolved, publish the uncertainty. A tie is not evidence of equivalence. Other comparisons are exploratory.

**Tuning.** Before evaluation, use 64 roots per candidate per public design and actual flip stratum on a distinct development stream, choosing one configuration by mean scaled risk with equal weight across admissible clean and nonzero strata, breaking ties by fewer paid blocks then lexicographic ID. Use the same tuned configuration for both clean and flipped worlds. Hide actual flip placement, number and the outcome of mask generation. Transfer D's out-of-class settings from the closest corresponding A public design, except near, which tunes on its public clean model. Use the A grid for C at matching public inputs. Transfer the nearest A configurations to F and the two D boundary neighbors (prefer the equality point for the latter). Freeze one choice across the matched pair. Do not tune on G or on the identities of failed roots. Report offline tuning expenditure separately. Cache exact duplicate decisions and shared prefixes when mathematically identical, preserving counterfactual charges for each method.

**Root allocation.** Use a versioned, length-delimited tuple hashed with SHA-256 to seed independent namespaces for development, dry run, evaluation and bootstrap. Freeze evaluation seed words after method freeze and before observing outcomes. An example public namespace is “P5-S1-2c127815-v1”. Index by cell ID and root ID, then independent channels for world, mask, permutation, scalar streams by context and visit, joint vectors by draw, group probes by fitted pattern, set and visit, and solver-private routing by method. Preserve cross-method pairing on equivalent observations. Isolate post-fit and fallback streams from a method's own earlier data. Release no seed-derived information to a controller. Use one thread per worker on node001–node006, block by host, rotate method order and resume interrupted jobs without selecting cheaper replacements.

**Feasibility.** Before committing the evaluation namespace, run eight dry roots per cell using separate tapes. Validate rational thresholds, all three branch types, cap fallback, sample accounting, restart equivalence and runtime. Estimate aggregate CPU with actual contextual update costs. If required, accelerate via exact batched binomial computations or caching, preserving statistical and monetary semantics. Freeze any reduced design before inspecting evaluation outcomes, version it and report the difference. Do not silently truncate the unbounded stopping rules. The fixed number of roots above is a proposed computational allocation and does not guarantee power for arbitrary rare losses.

## 7. Release decisions

- **Before production.** Resolve P1-14, test numerical enclosures and state the proof scope clarifications. Reproduce original and new analytical tables independently. Preserve the original linear solver as a separate method. Verify the 150-cell digest and archive the method, environment and seed manifests.
- **Integrity.** Zero undeclared access, reset, wrong denominator, lost paid block or silent timeout. The pinned v1 plan should produce A counts of 8 declines, 24 fits without sweeps and 16 sweeps. B should give 2 declines, 22 fits without sweeps and 12 sweeps. Any departure requires reconciliation.
- **Science.** Release the theory if its assumptions and independent proofs survive. Release a stronger empirical algorithm claim only for the preregistered comparisons with credible precision. If simpler pooled methods tie or win, retain the economic theory and narrow the algorithm claim. A measured counterexample to the v1 solver is a valid result. Mechanism claims require nondegenerate interventions.
- **Application.** No Study 1 result certifies a group-presence signal, common exact gap or sparse radius in the inventory model. Freeze a separate Phase 2 protocol before sampling any confirmation outcomes.

## 8. Files to retain per root

Record the base and method commits, cell and root keys, public inputs, world truth in a sealed scoring record, policy, tuning ID, prototype, fit correctness, visits by stage and coordinate, levels, products or replay references, first crossings, every fallback reason, decisions, false changes, misses, exposure-weighted loss, charges, CPU and wall time, failures and completion status. Reconcile physical observations against ledger counts. Aggregate ties and failures visibly.

## 9. Canonical cell generator

Python 3, standard library only. The expected count is 150, with 125,952 cell–root pairs. The SHA-256 of the sorted, compact JSON byte string is **911ad42d0a54f2649f8c5cc9e8e5ce35866704e505f09069a1e52e29cfc8fc98**.

~~~python
from fractions import Fraction as Q
from itertools import product
from math import log,ceil
from collections import Counter
import json,hashlib
rows=[]
def add(panel,n,**fields):
    rows.append(dict(panel=panel, roots=n,**fields))
def scalar(P,n,m,k,L,r,t,x,law='binary',**kw):
    add(P,n,M=m,K=k,geometry='opposite' if L==2*m else 'walsh'+str(L),eta=str(Q(L,2*m)),r=r,flips=t,x=str(Q(x)),y=str(Q(x)*r/(m*m)),noise=law,**kw)
for m in (16,32,64,128):
    for x,t in product((1,32,m*m//4,m*m,4*m*m,m**3),(0,1)):
        scalar('A',2048 if x==m**3 else 512,m,2,2*m,1,t,x)
for m,k,L,r in [(32,4,32,1),(64,4,64,1),(64,16,64,1),(64,16,32,1),(64,16,64,3),(128,16,128,6)]:
    for y,t in product((Q(1,4),Q(1),Q(4)),(0,r)):
        scalar('B',512,m,k,L,r,t,y*m*m/r)
for law,x,t in product(('pair28','pair52','pair76','ampHalf','hetero'),(4*64**2,64**3),(0,1)):
    scalar('C',512,64,2,128,1,t,x,law)
for y,t in product((Q(63,64),Q(65,64)),(0,1)):
    scalar('D',512,64,2,128,1,t,y*64**2)
for x,t in product((4*64**2,64**3),(8,32)):
    scalar('D',512,64,2,128,1,t,x)
for t in (0,1):
    scalar('D',512,64,2,128,1,t,64**3,'unequal')
    scalar('D',512,64,2,2,0,t,64**2,'near')
for p,delta in product(('3/2','32','48'),('1/20','1/200','1/10000','1/100000000')):
    add('E',1024,M=32,price=p,error=delta)
for m,g in product((32,64,128),('1/5','1/2')):
    for t in ('clean','inside'):
        scalar('F',512,m,2,2*m,1,int(t!='clean'),m**3,cover='full',placement=t,gamma=g)
for g,t in product(('1/5','1/2'),('clean','inside','outside')):
    scalar('F',512,64,2,128,1,int(t!='clean'),64**3,cover='partial',placement=t,gamma=g)
for test in ('fair','child','select','clip'):
    add('G',8192,test=test)
for i,row in enumerate(rows):row['id']='P5-%03d'%(i+1)
assert len(rows)==150 and len(set(str({k:v for k,v in r.items() if k!='id'}) for r in rows))==150
blob=json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
print(Counter(r['panel'] for r in rows),sum(r['roots'] for r in rows),hashlib.sha256(blob).hexdigest())
~~~
