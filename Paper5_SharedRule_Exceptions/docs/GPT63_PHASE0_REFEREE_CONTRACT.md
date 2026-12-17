# Paper 5 | Proposed Phase 0 theorem and test contract

**17 December 2026 · Referee proposal for independent proof review**

**Working title** — *The Price of Finding Exceptions to Shared Decision Rules in Simulation Optimization*

When does sharing a rule across contexts save more simulation effort than it costs to locate and repair consequential exceptions? The scientific object is the cost of a terminal portfolio of decisions. A structural claim, its rejection, a proposed repair and a deployable decision have different semantics.

This is a proposed replacement for the three coequal pillars in v2. The mathematics includes a proof argument and a reproducible finite example. It establishes no priority claim and reports no experiments on the authors' code. General Bayesian optimization, latent regime tracking and LLM reliability lie outside this model. No live model calls are required.

## 1. Information rights

Freeze the following before accessing confirmation data.

1. Observable contexts, public covariates, reference weights, total exposure, horizon and simulator law versions. Start with stationary contexts.
2. Two feasible policies per context and a fixed total-cost definition. Specify warm-up, terminal inventory value and service obligations. Charge any shortlist generation separately. Shortlist guarantees are relative to that list.
3. One atomic observation is a fresh joint common-random-number (CRN) block. Count every simulated arm, underlying trajectory and batch separately. The theorem permits one scalar contrast from one selected context per paid block. Richer side observations change the lower bound.
4. A public family of rules mapping context features to local policy rankings. Publish its induced sign patterns, duplicates, pairwise disagreements and computational cost. The theorem takes the family as available before sampling. A generator trained with confirmation outcomes needs its own selection argument.
5. Separate error budgets for false structural rejections, false action certificates and evaluation-stage inference. Track economic costs separately.
6. A fixed reference or an isolated direct solver. Specify whether deployment uses economic recommendations or requires a separate noninferiority certificate. These protocols have different costs.

## 2. Validity lemma for revised structural claims

A contract records its birth, law version, estimand, guard, full eligible tuples, orientation, tolerance, predictable sampling protocol, range or moment envelope, dependencies, error allocation and consequence of rejection. In v2 the field $W_h$ lacks an explicit definition. Use it for the witness set and keep its sampling law separately.

For each node $h$ let the null be the intersection of conditional inequalities

$$
H_h=\bigcap_{w\in W_h}\{\mathbb E[Z_{w,t}\mid\mathcal F_{t-1},w]\le 0\},
\qquad Z_{w,t}=a_w^\top Y_t-b_w.
$$

Conditioning includes the complete pre-reveal design. Under a fixed simulator and fresh random streams this recovers the desired static contrasts. A condition averaged over a reference context distribution requires sampling from that distribution or justified weighting. An arbitrary adaptive subpopulation need not preserve that null.

At a stopping-time birth register a predictable level $\alpha_h$ with $\sum_h\alpha_h\le\alpha_F$ on every path. For example, spend $\alpha_F/[i(i+1)]$ at the $i$th birth, or use a summable prefix code over all possible node addresses including internal nodes. Use only subsequent blocks for a new node unless a simultaneous event already covers its claim.

For $|Z|\le L$, start at one and multiply by $1+\lambda_t Z/L$ with $0\le\lambda_t\le1$ chosen before observing the block. Leave idle processes unchanged. Each true null gives a nonnegative supermartingale in the global filtration. Conditional Ville at birth and the union bound give

$$
\Pr\{\exists h\text{ true},\ \sup_{t\ge b(h)} E_{h,t}\ge 1/\alpha_h\}
\le \mathbb E\sum_h\alpha_h\mathbf 1\{H_h\text{ true at birth}\}\le\alpha_F.
$$

This assumes the truth of the frozen claim is determined by the fixed law and birth information. Law changes create new versions. No crossing implies neither truth nor decision safety. If a global intersection test crosses, use separate simultaneous evidence before crediting a specific diagnosis.

**Filtration audit.** Include prompts, earlier observations, simulator state visible to the proposer, running jobs, failure codes and completion times. The simplest implementation seals a complete block, then releases blocks in registered order without revealing partial outcomes to the sampling controller. Model informative missingness or abstain. Never discard expensive outcomes because they time out. Several preregistered tests can use a block if each increment is conditionally valid. Never count the shared block as independent evidence or multiply dependent factors without a joint argument.

**Power conditional on access.** Mix witness-specific processes with preweights $\pi_w$. For one persistent witness with drift at least $\Delta>0$, take the exponential factor $\exp(\lambda Z-\lambda^2L^2/2)$ with $\lambda=\Delta/L^2$. At its own visits, expected log growth is at least $\Delta^2/(2L^2)$ and the positive overshoot is at most $\Delta/L$. Stopping first at a bounded time and then taking limits gives

$$
\mathbb E N_w \le \frac{2L^2}{\Delta^2}
\left[\log\frac{1}{\alpha_h\pi_w}+\frac{\Delta}{L}\right]
$$

for visits needed to cross its sufficient component threshold, assuming continued sampling. A conditional routing floor $q$ before crossing bounds expected rounds by this expression divided by $q$. Charge all other probes and arms. An unknown gap needs a valid adaptive bet or a mixture over scales. A deadline requires reporting power by that deadline, cost through it and the unresolved fraction.

### 2.1 Mandatory counterexample to a global power claim

On the binary cube let $f_0(0)=1/2$, $f_0(x)=1/2+\Delta$ elsewhere with $0<\Delta<1/2$. For one hidden nonzero vertex $v$, change only $f_v(v)$ to $1/2-\Delta$. The original function is coordinatewise nondecreasing. The alternative changes the optimum and violates this order. Until the first visit to $v$ the noiseless transcripts coincide. Under $f_0$ the sum over nonzero vertices of visit probabilities by $n$ point queries is at most $n$. Thus a level-$\alpha$ test has power at most $\alpha+n/(2^d-1)$ for some alternative. An optimizer required to return an $\epsilon<\Delta$ optimum on each alternative with probability at least $1-\delta$ must, under $f_0$, query or output each $v$ with probability at least $1-\delta$. Summing gives a lower bound of $(1-\delta)(2^d-1)-1$ on expected distinct point queries even under $f_0$. Side information revealing unqueried points invalidates the coupling and needs a different oracle model.

## 3. Main theorem candidate | Learning a rule and searching for its exceptions

### 3.1 Statistical experiment

Consider $M$ equally weighted contexts and $K\ge2$ distinct patterns $s\in\mathcal S\subseteq\{-1,+1\}^M$, with pairwise Hamming distance at least $\eta M$ for fixed $\eta>0$. Define

$$
\Theta_r=\{\theta\in\{-1,+1\}^M:\min_{s\in\mathcal S}d_H(\theta,s)\le r\},
\quad r\in\mathbb Z,\quad 0\le r<\eta M/4.
$$

A chosen context $j$ returns $Y\in[-1,1]$, the cost of action $-1$ less the cost of action $+1$, with conditional mean $\Delta\theta_j$, $0<\Delta\le1/2$. A positive mean favors action $+1$. The vector $\theta$ is fixed. No extra response, duration or seed metadata may reveal the hidden pattern. Each block costs $c>0$ in the same units as normalized operating loss. Sampling can adapt and stop, with finite expected total count $N$. A terminal action vector $a$ is used over total exposure $H$, spread equally over contexts in expectation. There is no free deployment feedback or hard deadline. Assume known $r,\Delta,H,c$ in this theorem. Study unknown values separately.

Define $x=H\Delta^3/c$ and scaled risk

$$
R_\theta=\frac{\Delta^2}{c}\mathbb E_\theta
\left[cN+\frac{H\Delta}{M}d_H(a,\theta)\right]
=\Delta^2\mathbb E_\theta N+\frac{x}{M}\mathbb E_\theta d_H(a,\theta).
$$

Take the infimum over adaptive strategies and supremum over the declared patterns with exceptions and admissible observation laws. The proposed order is

$$
R_r^*\asymp_\eta
\underbrace{\min\{x,\log K+\log(1+x)\}}_{\text{learning the shared pattern}}
+\underbrace{M\log(1+xr/M^2)}_{\text{searching for exceptions}}.
$$

Multiply by $c/\Delta^2$ for unscaled risk. This expected economic loss criterion allows wrong terminal actions. It imposes no oracle labels, perfect diagnostics or simultaneous correct-selection constraint. The proof below indicates how a fixed false-patch budget fits the sparse case.

### 3.2 Lower bound argument

Restrict to independent binary outputs with $\Pr(Y=1\mid j)=(1+\Delta\theta_j)/2$. One differing coordinate contributes

$$
D=\Delta\log\frac{1+\Delta}{1-\Delta}=\kappa\Delta^2,
\qquad 2\le\kappa\le 2\log 3.
$$

The KL divergence of stopped transcripts is the sum of expected query counts at differing coordinates times $D$. The policy's conditional sampling rule is identical given the same history. Apply the chain rule to a truncated experiment and pass to the limit, or use integrability of the stopped log likelihood with bounded increments.

**Pattern term.** Restrict to the prototypes and write $z=\Delta^2\sup_s\mathbb E_s N$. With a uniform prior over prototypes, transcript mutual information is at most $\kappa z$ by the average pairwise KL bound. Nearest-pattern decoding of $a$ fails only when at least $\eta M/2$ entries are wrong. For $K\ge4$, Fano implies either $z$ is order $\log K$ or larger, or average loss is order $x$ or larger. Two distinct prototypes also give a sum of testing errors at least $e^{-\kappa z}/2$ by Bretagnolle–Huber. Taking the larger of the sampling and deployment lower bounds and minimizing over $z$ gives order $\log(1+x)$, covering small $K$ too. Combining gives the first term up to constants.

**Exception term.** For $r\ge1$, reveal the prototype for free. Partition $rm$ coordinates into $r$ disjoint groups of size $m=\lfloor M/r\rfloor$. Independently per group, leave it clean with probability one half or flip one uniformly selected coordinate with probability one half. Fix the other groups. For coordinate $i$ in group $g$, the sum of its error probabilities under the clean group and its single-flip alternative is at least $e^{-D\mathbb E_{g,0}N_i}/2$. Weight the pair by $1/(2m)$, sum over $i$, and apply Jensen. The expected number of mistakes in the group is at least

$$
\tfrac14\exp\{-D\mathbb E_{g,0}N_g/m\}.
$$

Average over the other groups. Since $\sum_g\mathbb E[N_g\mid g\text{ clean}]\le 2\mathbb E N$ under this prior and $rm\ge M/2$, a further application of Jensen gives expected errors at least $(r/4)\exp(-4D\mathbb E N/M)$. With $z=\Delta^2\mathbb E N$, the Bayes risk is at least

$$
z+\frac{xr}{4M}\exp(-4\kappa z/M).
$$

Minimizing over $z\ge0$ gives order $M\log(1+xr/M^2)$. The maximum of the pattern and exception lower bounds is at least half their sum. For the full cube, use $M$ singleton groups and sample all coordinates equally for an upper bound, with no sampling at small $x/M$ and $\lceil 2\log(1+x/M)/\Delta^2\rceil$ visits per coordinate otherwise. Its minimax rate is $M\log(1+x/M)$. These are different parameter classes. A classwise rate comparison cannot prove strict pointwise domination of direct methods.

### 3.3 Upper bound argument

Choose the cheaper upper bound between no sampling with risk at most $x$ and the following two-stage strategy.

**Fit the pattern.** Sample contexts independently and uniformly. Maximize $\sum_t s_{j_t}Y_t$ over the library. For any rival, the expected per-block half-score difference favoring the true prototype is at least $\Delta(\eta-2r/M)\ge\eta\Delta/2$, with observations in $[-1,1]$. A sufficient sample count is

$$
n=\left\lceil\frac{8\log((K-1)(1+x))}{\eta^2\Delta^2}\right\rceil.
$$

Hoeffding and a union bound give misdecoding probability at most $1/(1+x)$. Enumeration cost is outside this statistical oracle model and must be timed in the DES implementation.

**Decide whether to inspect.** Put $y=xr/M^2$. If $y\le1$, keep the fitted pattern. On correct decoding the scaled cost of leaving all exceptions unresolved is at most $xr/M=My$, of the same order as $M\log(1+y)$ in this region. Wrong decoding adds at most $x/(1+x)$. This is an economic recommendation with unresolved risk.

**Inspect when $y>1$.** For each estimated sign $s_j$ run fresh products

$$
E_j^- = \prod_t(1-\Delta s_jY_t),\qquad
E_j^+ = \prod_t(1+\Delta s_jY_t).
$$

Only visits to $j$ enter its products. Stop on the first crossing of $1/a_0$ by $E_j^-$ or $1/b_0$ by $E_j^+$, changing the sign only in the first case. Take $a_0=M/(2x)$ and $b_0=1/(2y)$. Conditional on the fitted pattern, the probability of changing a correct sign is at most $a_0$ and the probability of missing an incorrect sign is at most $b_0$. These are deliberately asymmetric.

For the product moving toward the correct decision the mean log increment is at least $\Delta^2/2$. This follows by lower bounding the concave log by its chord on $[-1,1]$, then using the binary KL divergence to a fair coin. The positive overshoot is at most $\log(1+\Delta)$. The scaled expected sample costs per correct and incorrect fitted sign are bounded respectively by

$$
B=2[\log(1/b_0)+\log(1+\Delta)],\qquad
A=2[\log(1/a_0)+\log(1+\Delta)].
$$

Here $A\ge B$. On correct decoding, scaled inspection cost is at most $MB+rA$ and residual action loss at most $(x/M)(Ma_0+rb_0)=M$. On wrong decoding the extra expected contribution is bounded by $(MA+x)/(1+x)$. Since $r\log(M/r)\le M/e$, the stated order follows. For $r=0$ skip inspection. The no-sampling alternative completes the minimum.

**Optional strong false-patch control.** Replace $a_0$ by $\min\{M/(2x),\alpha_F/M\}$. For this single post-fit sweep Ville and a union bound give conditional probability at most $\alpha_F$ of ever changing a correct fitted sign. The extra scaled cost in the inspection region is at most order $(r+M/(1+x))\log(M/\alpha_F)$. For fixed $\alpha_F$ and $r\log(M/\alpha_F)=O(M)$ this is absorbed by the displayed rate. If other tree tests also run, use only the sweep's allocated share. This control does not protect incorrect signs left in place or certify the fitted prototype.

## 4. A sharper tradeoff when the existence of an exception is unknown

Use the same strategy on the clean and single-flip classes. Let $R_0$ bound its worst scaled risk on the clean class, and $R_1$ denote its worst scaled risk on the exactly-one-flip class. For every clean prototype $s$ and its variant $s^{(j)}$ flipping only context $j$, compare the event $a_j\ne s_j$ on the binary submodel. Bretagnolle–Huber gives

$$
P_s(a_j\ne s_j)+P_{s^{(j)}}(a_j=s_j)
\ge \tfrac12 e^{-D\mathbb E_s N_j}.
$$

Average over $j$, use Jensen, $\Delta^2\mathbb E_s N\le R_0$ and the average clean error bound $R_0/x$. This yields

$$
\boxed{R_1\ \ge\ \frac{x}{M}\left[\tfrac12 e^{-\kappa R_0/M}-R_0/x\right]_+.}
$$

For fixed $K$, $x=M^3$ and a clean risk of order $\log M$, the worst single-flip risk is at least order $M^2$. The $r\le1$ strategy can attain order $M\log M$. No single policy achieves both class rates at this scaling. This is a direct test of the claim that an optimizer can exploit structure cheaply and also be uniformly protected against unknown local errors.

### 4.1 Finite numerical check

Let $M=64$, two opposite prototypes, $\Delta=0.20$, $x=M^3$, $\alpha_F=0.05$. Align each uniform draw by multiplying $Y$ by the sign of the first prototype at that context, then take the sign of the sum. A clean-only design needs 624 blocks for the displayed sufficient bound. Its worst clean scaled risk is at most 25.96. Every policy at that clean budget has worst one-flip scaled risk above 899.49. A design allowing at most one flip uses 665 fit blocks followed by fresh sequential inspection. Its worst risk over both classes is below 754.39. These are conservative bounds, not measured or optimal costs. The example does not assert a gap at smaller $M$.

~~~python
from math import ceil, exp, log, log1p

M, d, alpha = 64, 0.20, 0.05
x = M**3
y = x / M**2
kappa = log((1+d)/(1-d))/d
n0 = ceil(2*log1p(x)/d**2)
n1 = ceil(2*log1p(x)/((1-2/M)**2*d**2))
clean = d**2*n0 + x/(1+x)
cap = 25.96
one_flip_lower = x/M*max(0, 0.5*exp(-kappa*cap/M)-cap/x)
a, b = min(alpha/M, M/(2*x)), 1/(2*y)
A, B = (2*(log(1/p)+log1p(d)) for p in (a,b))
robust = d**2*n1 + M*B + A + M*A/(1+x) + x/M*(M*a+b) + x/(1+x)
assert n0 == 624 and n1 == 665
assert clean <= cap and one_flip_lower > 899.49 and robust < 754.39
print(n0, n1, clean, one_flip_lower, robust)
~~~

The fit bound for two opposite prototypes uses conditional aligned mean at least $\Delta(1-2/M)$ in the correct direction. The inspection bounds use fresh outcomes and are conditional on the fit. The adverse binary law for the lower bound is a member of the bounded class.

### 4.2 Uniform action correctness changes the science

Require a decision for each context and probability of any wrong action at most $\delta<1/2$ for every clean and single-flip instance. On the clean binary submodel, data processing of the sign decision gives

$$
\mathbb E_s N\ge
\frac{M\,\operatorname{kl}(1-\delta,\delta)}
{\Delta\log((1+\Delta)/(1-\Delta))}.
$$

Each alternative changes only one coordinate, so each coordinate must be sampled. For the example above with $\delta=0.05$, the lower bound is 2,091.42 expected blocks. It applies even when the shared rule is correct. A guarantee conditional on issuing a certificate requires a separate coverage analysis. Unlimited abstention can trivialize the claim.

### 4.3 A meaningful route to a stronger OR result

An inventory simulation may yield a vector of coupled outputs. Define a set of allowed experiments $u$, their costs $c_u$ and their joint output laws $P_\theta^u$. Include initial evidence only if its sampling process is specified. For every decision-changing alternative $\theta'$ derive

$$
\sum_u \mathbb E_\theta N_u\,\mathrm{KL}(P_\theta^u\Vert P_{\theta'}^u)
\ge \operatorname{kl}(1-\delta,\delta).
$$

Minimize $\sum_u c_u\mathbb E_\theta N_u$ under these constraints. This is a necessary information bound. A matching allocation and stopping rule requires additional proof. A shared probe helps only when it supplies dependable information about multiple plausible exceptions per unit cost. Preserve dependence inside a block. A vector of correlated cost components need not identify any counterfactual policy gap. Give the same diagnostics to direct and flat controls.

## 5. Deployment, recertification and spending

**Economic recommendation mode.** Measure recommendation loss plus sampling cost and give confidence intervals across independent worlds. False-patch FWER has the scope specified above. The rate in Section 3 belongs to this mode.

**Protected deployment mode.** Freeze the complete proposed policy, the fallback, the evaluation law and any protected strata. Use fresh paired outcomes or previously funded simultaneous intervals. Certify the upper bound on expected loss difference against the fallback. A portfolio-average certificate can hide stratum loss. Require per-stratum bounds where mandated. This layer costs samples and may eliminate the economic benefit.

Let $U_t$ simultaneously upper bound conditional expected cost increases versus an isolated frozen reference, with coverage $1-\beta$. If excess nondeployment spend is at most $\tau$ and $\sum_t h_t[U_t]_+\le\Gamma$ over switches for known exposure weights $h_t$, then excess cost plus conditional-mean loss is at most $\tau+\Gamma$ on the coverage event. For per-use excess bounded above by $B$ and $\sum h_t\le H$, its expectation is at most $\tau+\Gamma+\beta BH$. Include every diagnostic, paid proposal, delay and displaced baseline opportunity in the appropriate accounting. If keeping the direct method alive is expensive, charge it. For total budget $B_0$ with $b$ reserved, explicitly report the value lost by reducing the direct method from $B_0$ to $B_0-b$. The bound does not cover realized simulator fluctuations.

**Reuse.** Keep an assumption-independent simultaneous region $C_t$ for primitive means. For minimization retain a feasible action $a$ when

$$
\min_{b\ne a,\ b\in A'_j}\ \inf_{\theta\in C_t}
[\mu'_j(b;\theta)-\mu'_j(a;\theta)]>0.
$$

Include every new rival. Use a certified separation oracle for an implicit action set or qualify the shortlist. Changed objective weights with invariant primitive laws are a genuine reuse case. With unchanged targets a valid raw certificate already persists. A conditional certificate that depended on a refuted rule must be recomputed without it. A shared fit or global hyperparameter update requires a complete dependency bound or a global recheck.

**Acceptance fixture.** Let the two primitive paired gaps lie simultaneously in $[2.9,3.1]$ and $[-4,-2]$. For a new public weight $w$, the gap is $(1-w)\theta_1+w\theta_2$. At weights $0.2,0.5,0.8$, the bounds are $[1.52,2.08]$, $[-0.55,0.55]$, $[-2.62,-0.98]$. Require retain, unresolved and switch respectively. Both definitive outcomes need zero new blocks. Exact signed flat recomputation must return the same decisions.

## 6. Minimum Phase 0 test contract

| Case | Required behavior |
|---|---|
| One hidden vertex in a monotone cube | Show the power ceiling and charge every queried vertex. |
| All true boundary nulls | Estimate root-level ever-false-rejection frequency with one-sided uncertainty. |
| False parent, true retained child | Reject any inherited post-selection evidence unless simultaneous coverage already applies. |
| Several tests sharing one block | Count one physical block, preserve joint dependence, check each marginal increment. |
| Arm selected after seeing its CRN mate | Refuse confirmatory credit. |
| Expensive trajectories selectively time out | No silent deletion or completion-order evidence. |
| Counterexamples excised from validation | Evaluate the entire patched-plus-fallback policy on the original reference law. |
| Guard keeps one parity class | Fail tuple coverage even though point mass is one half. |
| Rare costly stratum removed | Fail protected exposure coverage or require explicit fallback and risk review. |
| Clipping a true mean null changes its sign | Require an envelope with bias allowance or register a different estimand. |
| Alias, restart, rollback, failed patch | Preserve charge, allocated level, rejection, seed history and descendants' revocations. |
| No remaining affected exposure | Decline before dispatch. Distinguish known future schedules from forecasts. |
| One flip among many contexts | Reproduce Section 4.1, then run a separate stochastic implementation check. |
| Perturbed global fit | Revisit all potentially affected decisions, including outside the syntactic guard. |
| Signed-gap fixture and exact ties | Return the three specified decisions and abstain at a strict zero boundary. |
| Identical flat and graph traces | Credit no scheduling or indexing effect. Check overhead separately. |
| Hidden recurrent fair state | Do not claim sublinear regret against an informed oracle. |
| Inactive factorial treatment | Suppress mechanism attribution when an intended intervention never operates. |

## 7. Launch gates

- **Phase 0.** Independently verify both directions of the finite theorem. Freeze estimands, family projection, information rights, error allocations, loss units and versioning. Run the adversarial fixtures and a small timing pilot. Stop if the DES allows no meaningful mapping from candidate rules to decision contrasts.
- **Phase 1.** Predeclare positive and negative regions of $x$, $xr/M^2$, separation and witness access. Include near-colliding patterns, unequal gaps, no structure, mixed-truth trees and one hidden exception. Compare sharing alone, inspection alone, their combination and direct contextual racing. Validate risk rather than selecting a win count. A Monte Carlo screen cannot prove a nominal error bound.
- **Phase 2.** Use one independently specified inventory model. Freeze development and confirmation networks, service constraints and interventions separately. Require a prespecified useful advantage over an equally informed baseline at comparable quality, or narrow the result to a boundary study. No artificial runtime padding. Report cases where a fast direct solver wins.
- **Phase 3.** Optional proposer experiment after the OR result stands alone. Randomize dispatch within root and time block. Include failures and declined proposals. Compare fixed-trajectory repricing with actual reruns at changed tariffs. No empirical claim of universal proposer value.

## 8. Initial priority checks

These sources constrain the novelty claim. The bibliography is selective.

- [Waudby-Smith and Ramdas, bounded betting](https://arxiv.org/abs/2010.09686), [Choe and Ramdas, filtration changes](https://arxiv.org/abs/2402.09698), and [Wang and Ramdas, heavy-tailed confidence sequences](https://arxiv.org/abs/2202.01250).
- [Xu and Ramdas, online testing with e-values](https://proceedings.mlr.press/v238/xu24a.html), [Zecchin et al., adaptive learn-then-test](https://proceedings.mlr.press/v267/zecchin25a.html), and [Gu et al., sequential pairwise ranking](https://proceedings.mlr.press/v306/gu26l.html).
- [Réda et al., fixed-confidence misspecification, Section 3.1](https://proceedings.neurips.cc/paper/2021/file/d5fcc35c94879a4afad61cacca56192c-Paper.pdf), [Harding and Kandasamy, sampling cost and terminal loss](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b0dfe8236981ba84b4d98a7ed0426f0b-Abstract-Conference.html), and [Wu et al., cost-aware pairwise exploration](https://proceedings.mlr.press/v258/wu25c.html).
- [Malloy and Nowak, sequential sparse recovery](https://arxiv.org/abs/1212.1801), [Castro, adaptive sensing lower bounds](https://arxiv.org/abs/1206.0648), and [Wang et al., multistream sparse recovery](https://jmlr.org/papers/v25/22-1310.html).
- [Keslin et al., ranking and contextual selection](https://ideas.repec.org/a/inm/oropre/v73y2025i5p2695-2707.html), [Li et al., contextual simulation allocation](https://www.sciencedirect.com/science/article/pii/S0377221725006794), and [Ziomek et al., unknown GP priors](https://proceedings.mlr.press/v258/ziomek25a.html).
- [POPPER](https://proceedings.mlr.press/v267/huang25n.html) and the 2026 preprints [EvidenceTree](https://arxiv.org/abs/2612.02770), [adaptive multiple testing](https://arxiv.org/abs/2609.26651), [evidence-gated LLM priors](https://arxiv.org/abs/2606.01730) and [LIMBO](https://arxiv.org/abs/2612.06880).

The contribution to defend is the joint price of learning shared decision patterns and searching for local departures under a specified simulation interface, especially the cost of adapting to unknown exceptions. Review novelty against these neighboring problems before adopting theorem numbering.
