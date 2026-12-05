# Ruling: kill C2 and advance to C1

**The reported gains support a structured-surrogate advantage within this probe. They do not establish a successful misspecification shield or a top-venue contribution. More seriously, I found a benchmark sanity-check failure: querying the ordinary midpoint $x=0.5\mathbf 1$ first gives an anytime-utility lower bound above every reported arm’s mean in all four R1/R2 cells.**

The scoring diagnosis raises a legitimate methodological question, but “descendant/collider leakage” mischaracterizes the underlying mathematics. Theorem 2’s conditional log-loss identity can remain correct while optimization fails. The proposed rollout replacement changes what that theorem guarantees, and Theorem 3’s prediction-to-optimization argument is not valid as written.

I read all three attachments, inspected the benchmark, GP bank, optimizer, qualification runner, and roadmap at the specified commits, and independently reproduced the midpoint evaluations below. The summary SHA-256, code digest, and specification digest match the reported values. I did **not** rerun the 240 arm runs or independently reconstruct their bootstrap intervals from raw shard receipts; the numerical contrasts below come from the verified [authoritative summary](https://github.com/erzhu419/KG_op/blob/1f7c9dc6a3522550e123e115e75528db14db1dbd/Paper3_Research_Program/candidate2_causal_blanket/experiments/c2_qual_probe_summary.json).

## 1. Is the R1/R2 lift genuine, artifact-free, and top-venue worthy?

**Genuine as a within-protocol comparison: yes. Artifact-free or sufficient for a top-venue claim: no.**

### What the reported contrasts actually establish

First, the headline range $+0.125$–$+0.137$ in $A$, and $+0.196$–$+0.258$ in final utility, describes **Supply/R1**, rather than the full R1/R2 result.

| Cell | Safe − SAAS: $\Delta A$ | Safe − Composite: $\Delta A$ | Safe − Naive: $\Delta A$ |
| --- | --- | --- | --- |
| Supply/R1 | +0.1374 | +0.1250 | **−0.0188** |
| Traffic/R1 | +0.0922 | +0.0699 | **−0.0271** |
| Supply/R2 | +0.1295 | +0.1160 | **−0.0159** |
| Traffic/R2 | +0.1016 | +0.0881 | **−0.0232** |

The positive ambient-baseline contrasts are substantial and consistent across the ten seeds. However, **every R1/R2 point estimate favors Naive over Safe on the primary metric**. The Traffic/R1 and Traffic/R2 Safe-minus-Naive bootstrap intervals are entirely negative.

The supported conclusion is:

> Providing these implementations with the declared local inputs and function-network structure substantially improves their search on these fixed synthetic instances.

The unsupported conclusion is:

> The new misspecification shield delivers the substantial improvement.

Your strongest positive evidence belongs to the function-network component. Local GP modeling with propagated network uncertainty is already central to BOFN; that architectural benefit cannot itself carry the novelty claim for this candidate. [proceedings.nips.cc](https://proceedings.nips.cc/paper_files/paper/2021/hash/792c7b5aae4a79e78aaeda80516ae2ac-Abstract.html?utm_source=chatgpt.com)

### The decisive artifact: a single ordinary midpoint query

The benchmark defines utility as

$$
u(f)=\operatorname{clip}\!\left(
\frac{f-f_{\mathrm{low}}}{f_{\mathrm{high}}-f_{\mathrm{low}}},
0,1
\right).
$$

The anytime metric averages the best feasible utility observed so far. Both definitions are directly implemented in [the benchmark](https://github.com/erzhu419/KG_op/blob/01772f31f603fffae5135ac28bc81693121b6078/Paper3_Research_Program/candidate2_causal_blanket/src/benchmarks/network_benchmarks.py) and [the optimizer metrics](https://github.com/erzhu419/KG_op/blob/01772f31f603fffae5135ac28bc81693121b6078/Paper3_Research_Program/candidate2_causal_blanket/src/optimizers/fnbo_arms.py).

I evaluated the standard box midpoint, without fitting a model or searching:

$$
x_0=(0.5,\ldots,0.5).
$$

It satisfies **all cheap and expensive constraints** in every cell below.

| Cell | Raw objective at $x_0$ | Utility at $x_0$ | Largest reported arm mean $A$ |
| --- | --- | --- | --- |
| Supply/R1 | 1.204512 | **0.933943** | 0.5626 |
| Traffic/R1 | 1.169704 | **0.816712** | 0.5838 |
| Supply/R2 | 1.287373 | **1.000000** | 0.6162 |
| Traffic/R2 | 1.255815 | **0.970506** | 0.6700 |

This has an immediate mathematical consequence. Consider a policy that queries $x_0$ first and then makes any remaining 49 queries. Because the incumbent is retained,

$$
U_t\ge u(f(x_0))\quad\forall t,
\qquad
A=\frac1{50}\sum_{t=1}^{50}U_t
\ge u(f(x_0)).
$$

**A center-first policy therefore has a guaranteed score on these deterministic instances exceeding every reported arm’s mean anytime score.**

This is a post-probe diagnostic, not a preregistered fifth arm. It does not alter the arithmetic of the original comparisons. It does reveal that the qualification protocol omitted a simple, highly effective reference design. The headline improvements measure recovery from an unnecessarily weak starting protocol, without demonstrating competitive performance against this basic alternative.

For Supply/R2, placing the midpoint first in the common initialization would make clipped incumbent utility equal one immediately. There would be no remaining optimization headroom under the current metric.

### “0.97” does not mean “97% of optimum”

The reference upper anchors are constants, not certified optimal values. Supply/R2 uses $f_{\mathrm{high}}=1.22$, yet the feasible midpoint already achieves $1.287373$.

As an additional deterministic check, $x=0.52\mathbf1$ is feasible and exceeds the upper anchor in **both** R2 domains:

- Supply: $f=1.321565>1.22$.
- Traffic: $f=1.293565>1.28$.

Consequently, the handoff’s statement that Naive reaches approximately “97% of optimal feasible utility” should be removed. It reaches approximately 0.97 on a clipped, reference-scaled metric whose ceiling is attainable by a simple central design.

At the midpoint, the R2 modifications also **reduce every modified node’s stress relative to R1**, improving the raw objective by approximately $0.08286$ in Supply and $0.08611$ in Traffic. R2 additionally shifts both utility anchors downward by 0.04. These facts help explain the apparent R2 success without establishing resilience to consequential misspecification.

### Other qualifications that matter

The Composite control addresses a real fairness issue: it receives the same intermediate outputs and $\Phi$. Nevertheless, it does not isolate only “cascade sparsity destruction.” The network arm also changes input masks, GP regularization, and dependence between output predictions through shared sampled parents. A matched-prior comparison and a flat ancestor-input control would be needed to separate these mechanisms.

The SAAS baseline is a substantive MAP-style implementation, using shrinkage and selection among fixed shrinkage values. That approach has precedent in the original SAAS paper. It should still be described as the tested MAP variant; the original paper distinguishes it from fully Bayesian inference and reports greater robustness from NUTS in its experiments. [proceedings.mlr.press](https://proceedings.mlr.press/v161/eriksson21a/eriksson21a.pdf?utm_source=chatgpt.com)

There is also a genuine implementation artifact: Composite-Global-SAAS iterates through spec.topo_order while consuming a shared sampling RNG. Reversing the declared graph therefore assigns different random draws to node identities, changing a nominally graph-free baseline’s trajectory. This need not bias its expected performance, but it contaminates exact paired R1-versus-R3 graph-corruption comparisons. Use canonical node order or node-specific random streams.

Finally, ten optimizer seeds on each fixed instance are not ten independent operational networks. The 100,000 bootstrap resamples do not increase that underlying sample size.

**Answer to Q1:** the within-probe differences are credible; their scientific interpretation is substantially inflated. The midpoint result alone prevents me from treating this probe as evidence of top-venue optimization performance.

## 2. Is “reversed-edge descendant/collider leakage” a publishable discovery, and how should Theorems 2/3 change?

**There is a real possible failure mechanism. Its current name, causal attribution, and claimed theoretical consequences need correction.**

### Conditional scoring is not intrinsically invalid under a reversed order

For any acyclic declared ordering,

$$
Q_t(y\mid x)
=
\prod_{v=1}^M q_{v,t}(y_v\mid x,y_{<v})
$$

defines a normalized joint distribution, provided each conditional is normalized. Evaluating this joint density at the observed vector necessarily evaluates its factors using observed preceding coordinates.

That remains valid when the ordering reverses the physical causal graph. A statistical factorization does not have to follow the physical causal direction to represent a joint distribution.

Therefore:

- Observed-parent scoring is not automatically future-data leakage.
- Conditioning on a descendant is not automatically collider bias.
- A high Expanded weight does not itself prove incorrect probabilistic scoring.
- The original pathwise mixture inequality can hold exactly while optimization performs poorly.

The defensible diagnosis is more specific:

> **An expert can predict a node well conditional on realized parent states, yet predict it poorly during deployment because those states must be generated by inaccurate upstream models. Local conditional scores do not necessarily assign this deployment error to the downstream expert.**

The 99.92% weight is consistent with that explanation, but does not establish it as the cause of the Traffic/R3 failure. R3 simultaneously changes direct-input masks, parent sets, and topological order. Attribution requires frozen-prefix conditional-versus-rollout comparisons or counterfactual ablations.

### A precise counterexample

Here is a clean mathematical formulation of the mechanism.

At a fixed $x$, suppose

$$
Y_1=f(x)+\epsilon,\qquad
Y_2=Y_1+\eta,
$$

where $\epsilon\sim N(0,s^2)$ and $\eta\sim N(0,\tau^2)$ independently. Define

$$
\kappa=\frac{s^2}{s^2+\tau^2}.
$$

Under the reversed ordering $Y_2\rightarrow Y_1$, the **exact** conditional is

$$
p_{\mathrm{rev}}(Y_1\mid x,Y_2)
=
N\!\left(
f+\kappa(Y_2-f),
\frac{s^2\tau^2}{s^2+\tau^2}
\right).
$$

The exact pure-$x$ marginal is

$$
p_{\mathrm{amb}}(Y_1\mid x)=N(f,s^2).
$$

Observed-parent conditional scoring favors the reverse expert by

$$
\mathbb E\!\left[
\log p_{\mathrm{rev}}-\log p_{\mathrm{amb}}
\right]
=
I(Y_1;Y_2\mid x)
=
\frac12\log\!\left(1+\frac{s^2}{\tau^2}\right).
$$

This advantage becomes arbitrarily large as $\tau\to0$.

Now suppose the deployed upstream predictor is biased:

$$
q_2(Y_2\mid x)=N(f+b,s^2+\tau^2).
$$

Propagating it through the exact reverse conditional produces

$$
Q_{\mathrm{rev}}(Y_1\mid x)
=
N(f+\kappa b,s^2),
$$

so

$$
\operatorname{KL}\!\left(
P(Y_1\mid x)\,\|\,Q_{\mathrm{rev}}(Y_1\mid x)
\right)
=
\frac{\kappa^2b^2}{2s^2},
$$

while the pure-$x$ predictor has zero marginal error.

**A local conditional-score winner can thus be a worse deployed marginal predictor.** No collider is needed. The joint likelihood still penalizes the upstream error; the issue is local credit assignment and the predictive target relevant to the decision.

This is worth retaining as a proposition and diagnostic. It is not, by itself, a demonstrated new general phenomenon. Prediction-induced input shifts and compounded errors have substantial precedent in sequential prediction. [proceedings.mlr.press](https://proceedings.mlr.press/v15/ross11a.html?utm_source=chatgpt.com)

### Clean rollout scoring: integrate parent uncertainty

Before observing the current simulator output, freeze a reference upstream predictive law $R_{\mathrm{pa}(v),t}(\cdot\mid x_t)$. Define

$$
r_{v,k,t}(y\mid x_t)
=
\int
p_{v,k,t}(y\mid x_t,z_{\mathrm{pa}(v)})
\,R_{\mathrm{pa}(v),t}(dz\mid x_t).
$$

This is a normalized marginal forecast for node $v$, based on information available before the query outcome.

Two tempting substitutes are different:

$$
p_{v,k,t}\!\left(y\mid x_t,\mathbb E[\widetilde Y_{\mathrm{pa}}]\right)
$$

discards parent uncertainty and nonlinear propagation, while

$$
\mathbb E_{\widetilde Y_{\mathrm{pa}}}
[-\log p_{v,k,t}(y\mid x_t,\widetilde Y_{\mathrm{pa}})]
$$

is not the negative log marginal density.

For Monte Carlo implementation, freeze parent particles before observing $Y_t$, form a finite mixture of normalized predictive densities, and score the **log of that mixture**. Replacing observed contexts with sampled contexts requires care; related naïve substitutions can produce inconsistent objectives. [arxiv.org](https://arxiv.org/abs/1511.05101?utm_source=chatgpt.com)

### Replacement Theorem 2: a valid marginal-prediction oracle inequality

Let

$$
\bar q_{v,t}(y)=\sum_{k=1}^K w_{v,k,t}r_{v,k,t}(y),
$$

and update

$$
w_{v,k,t+1}
=
\frac{w_{v,k,t}r_{v,k,t}(Y_{v,t})}
{\bar q_{v,t}(Y_{v,t})}.
$$

For positive initial weights $\pi_{v,k}$, the standard telescoping argument gives, pathwise,

$$
\boxed{
\sum_{t=1}^N-\log\bar q_{v,t}(Y_{v,t})
\le
\min_k
\left[
\sum_{t=1}^N-\log r_{v,k,t}(Y_{v,t})
+\log\frac1{\pi_{v,k}}
\right].
}
$$

This remains valid for adaptively fitted experts and predictable reference upstream laws. Summing over nodes gives an $O(M\log K)$ overhead for **the sum of node-marginal log losses**.

The limitations must appear in the theorem statement or immediately afterward:

1. The comparator uses the same realized query sequence and reference upstream laws.
2. This is not automatically the posterior over the original $K^M$ deployed ancestral networks.
3. Marginal accuracy does not identify joint dependence or nonlinear feasibility probabilities.
4. Downstream rollout scores now depend on upstream predictions, weakening the old noninterference interpretation.
5. This does not compare optimization performance against a baseline running on its own trajectory.

For example, distributions supported equally on $(0,0),(1,1)$ and on $(0,1),(1,0)$ have identical coordinate marginals but different probabilities of $Y_1+Y_2\le 1/2$. A node-marginal theorem cannot establish the needed joint feasibility result.

If you use

$$
\ell_{v,k,t}
=
\lambda\ell^{\mathrm{cond}}_{v,k,t}
+(1-\lambda)\ell^{\mathrm{roll}}_{v,k,t},
$$

exponential weighting becomes a generalized aggregation procedure. A suitable regret statement can be developed for that loss, but the geometric combination of densities is not automatically normalized. **The original joint-likelihood theorem cannot simply be relabeled “dual prequential.”**

### Replacement Theorem 3: calibration, with an explicit joint-law assumption

For the actual deployed joint predictive law $Q_t$, suppose

$$
K_N
=
\sum_{t=1}^N
\mathbb E\,
\operatorname{KL}(P_t^\star\|Q_t)
<\infty.
$$

Then any measurable feasibility event $\mathcal A_t$ satisfies

$$
\boxed{
\mathbb E\sum_{t=1}^N
\left|
P_t^\star(\mathcal A_t)-Q_t(\mathcal A_t)
\right|
\le
\sqrt{\frac{NK_N}{2}}.
}
$$

For bounded utility $U\in[a,b]$,

$$
\boxed{
\mathbb E\sum_{t=1}^N
\left|
\mathbb E_{P_t^\star}U-\mathbb E_{Q_t}U
\right|
\le
(b-a)\sqrt{\frac{NK_N}{2}}.
}
$$

These follow directly from total variation, Pinsker, and Cauchy–Schwarz. They are valid prediction results. They are **not** optimization-regret or policy-noninferiority results.

A coherent way to obtain the joint KL premise is to aggregate a tractable bank of complete joint forecasters using their joint log scores. One then obtains a comparator joint-KL bound plus a prior penalty. That changes the architecture and forfeits some of the present unrestricted per-node mixing story.

For deterministic simulators, an alternative is to use explicit approximation/confidence bounds, or distributional scores that remain meaningful for point-mass outcomes. Proper scoring-rule theory provides such alternatives, including energy scores. [sites.stat.washington.edu](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf?utm_source=chatgpt.com)

### Four corrections required in the existing theoretical brief

**First: the deterministic KL problem.** Conditional on fixed physics and a queried $x$,

$$
P^\star(\cdot\mid x)=\delta_{Y^\star(x)}.
$$

Against a continuous Student-$t$ forecast,

$$
\operatorname{KL}(\delta_{Y^\star(x)}\|Q_t)=\infty.
$$

A finite observed log density does not make that KL finite. You need an explicit stochastic observation model, a carefully specified Bayesian interpretation, or declared smoothing. Smoothing also changes the calibrated feasibility event.

**Second: the Thompson-sampling argument is unsupported.** The sampled maximizing action is correlated with the sampled function. Its sampled value at the selected maximizer cannot be replaced by an unconditional predictive mean at that action.

If $P^\star$ is reinterpreted as the exact Bayesian predictive law, the problem is especially visible: with two equiprobable reward vectors $(1,0)$ and $(0,1)$, exact posterior prediction has zero predictive-distribution error, yet Thompson sampling has expected first-step regret $1/2$. Perfect predictive calibration does not eliminate learning regret.

A valid TS theorem needs additional exploration analysis. Russo–Van Roy’s information-theoretic approach explicitly uses an information ratio; Pinsker alone does not supply it. [jmlr.org](https://www.jmlr.org/papers/v17/14-087.html?utm_source=chatgpt.com)

**Third: the scored and deployed laws differ materially.** The [implementation](https://github.com/erzhu419/KG_op/blob/01772f31f603fffae5135ac28bc81693121b6078/Paper3_Research_Program/candidate2_causal_blanket/src/models/causal_blanket_gp.py) scores Student-$t_5$ densities using latent variance plus fitted noise/nuggets, while acquisition samples Gaussian latent GPs. The claimed universal $0.035$-nat correction is unjustified: that particular comparison assumes matched scales, whereas these scales differ and their ratio can become extreme.

The squared-hinge constraints also violate the stated global Lipschitz assumption on $\mathbb R^M$. A restricted physical domain or appropriate higher-moment argument could repair the statement, but the current assumptions do not cover the implementation.

**Fourth: Theorem 1 does not prove the advertised exponential separation.** The ambient lower bound $\Omega(\varepsilon^{-(2+d/\nu)})$ is a noisy GP-bandit result, while your favorable network argument invokes deterministic observations. Moreover, a lower bound over an unrestricted ambient Matérn class need not apply to the same bounded-degree compositional subclass. Both the observation model and function class must match for an oracle-complexity separation. [proceedings.mlr.press](https://proceedings.mlr.press/v65/scarlett17a.html?utm_source=chatgpt.com)

### Novelty ruling

The literature matrix also omits **Graph Agnostic Causal Bayesian Optimisation** by Mukherjee et al. It explicitly treats unknown or partially known graphs, function networks with soft interventions, and examples with missing and reversed edges. This does not eliminate your possible computational niche, but it invalidates the matrix’s suggestion that only Durand et al. address relevant graph uncertainty. [arxiv.org](https://arxiv.org/html/2411.03028v1?utm_source=chatgpt.com)

**Answer to Q2:** preserve the conditional-versus-rollout counterexample. Treat the Traffic/R3 explanation as a testable diagnosis. Do not present it as established collider leakage or a standalone breakthrough. A publishable contribution would require a useful correction, guarantees for the actual deployed procedure, and convincing decision-level evidence; those are currently missing.

## 3. How should R2 and Ambient be redesigned honestly?

**Choose the physical problem independently of which algorithm wins. Preserve benign misspecification as part of the evaluation.**

### R2: introduce consequential coupling without selecting for Naive failure

“Modify R2 until Naive breaks” is not an acceptable design principle. Missing edges need not harm optimization: the omitted effect may be small, predictable from retained variables, irrelevant near good decisions, or favorable to the same operating policy.

A legitimate redesign would have the following features.

**Retain the existing R2.** Label it as a benign-spillover development case. Its result is scientifically informative: rigid network BO can perform well despite these omitted effects. Do not remove that observation because it contradicts the intended narrative.

**Specify physics before graph masking.** Generate capacities, demands, routing, shared resources, and true couplings first. Then apply a separately specified graph-corruption mechanism. Do not place spillovers according to which expert you want to win.

For example, an illustrative downstream queue mechanism is

$$
q_v^+
=
\left[
q_v+d_v+\sum_u r_{uv}s_u-s_v
\right]_+,
$$

with independently specified service capacities and storage constraints. Increasing upstream discharge can improve an upstream objective while increasing downstream congestion. The conflict follows from the chosen conservation mechanism. Its severity should follow a capacity/demand distribution or external calibration, not Safe-versus-Naive performance.

**Freeze a severity distribution or grid.** Include zero, mild, moderate, and severe coupling, multiple locations, and multiple physical instances. Use method-blind quantities to characterize difficulty: feasibility prevalence, nominal-policy constraint margins, or physical overload ratios. Publish the entire frozen grid, including cases where Safe also fails.

**Fix the metric and initialization.** Report raw incumbent objective, raw constraint values, and clipping frequency. If a normalized score is useful, use independently fixed reference scales and label them accurately. Include the nominal operating design or midpoint in common initialization where appropriate. The revised experiment should retain optimization headroom after that initialization.

**Separate development from confirmation.** Fresh optimizer seeds on the same hand-adjusted functions do not provide independent validation of benchmark construction. Use untouched physical instances as well as untouched seeds. Any v2 protocol is a post-result amendment; v1 remains a failed qualification.

For an OR submission, independently justified operational mechanisms and a credible simulator/application would matter much more than attaching supply or traffic terminology to another formula network.

### Ambient: distinguish two different predictor roles

The proposed parent-preserving expert is reasonable, but it should remain separate from the pure-$x$ fallback.

| Expert | Inputs or structure | Intended role | Remaining vulnerability |
| --- | --- | --- | --- |
| Local | $x_{S_v},y_{\mathrm{pa}(v)}$ | Efficient prediction with a useful declared graph | Omitted effects |
| Expanded | Wider declared neighborhood | Nearby missing dependencies | Wrong parent declarations |
| Parent-preserving ambient/residual | Local mechanism plus ambient-$x$ correction | Long-range effects while retaining useful parent information | Upstream rollout error |
| Pure ambient | $x$ only | Graph-independent reduced-form prediction | High-dimensional learning difficulty |

A coherent residual construction is

$$
y_v=h_v(x_{S_v},y_{\mathrm{pa}(v)})+r_v(x),
$$

which can be modeled jointly using an additive kernel,

$$
k_v((x,p),(x',p'))
=
k_{\mathrm{local}}((x_{S_v},p),(x'_{S_v},p'))
+
k_{\mathrm{residual}}(x,x').
$$

This propagates component uncertainty within one model. If fitting residuals separately, use honest prefix or out-of-fold base predictions. Residuals from the same nearly interpolating GP can conceal the omitted structure.

Neither construction guarantees success. A parent-preserving residual model still depends on upstream forecasts; pure-$x$ prediction can remain difficult within 50 evaluations. Even eventual fallback to the same GP class does not recover the trajectory of an independently run baseline after earlier queries and trust regions have diverged.

### Do not make expert identity a success criterion

The Ambient weight being tiny is not, on its own, a scientific failure. It matters if deployment prediction or decisions suffer.

Likewise, the clean-root Expanded weight is not automatically a software bug. In the current code, Local and Expanded use different GP priors and fitting procedures despite sometimes sharing inputs. Expanded may legitimately predict better.

If their predictors are made identical, their likelihood ratio is one, so their posterior weight ratio remains the prior ratio:

$$
\frac{w_{\mathrm{Local},t}}{w_{\mathrm{Expanded},t}}
=
\frac{\pi_{\mathrm{Local}}}{\pi_{\mathrm{Expanded}}}.
$$

Parity does not force Local to dominate. Deduplicate identical predictors and merge their prior mass, or retain them as distinct modeling choices. Do not tune the bank until its labels match the planted strata.

**Answer to Q3:** the redesign is feasible, but it requires a new, method-independent benchmark protocol and a more carefully defined predictor bank. The proposed modifications are not yet an established cure.

## 4. Final strategic ruling

**I recommend archiving C2 and advancing to C1.**

The decisive evidence is broader than the failed $0.08$ threshold:

| Qualification issue | Current evidence |
| --- | --- |
| Competitive optimization performance | A simple feasible center-first policy dominates all reported mean anytime scores in R1/R2 |
| Incremental value of the shield | Safe trails Naive in every R1/R2 mean-$A$ comparison |
| Robustness to scrambled graphs | Traffic/R3 fails noninferiority and does not improve meaningfully over Naive on $A$ |
| Valid decision-level theory | The log-loss identity is useful, but the proposed optimization-regret bridge is unsupported |
| Distinct methodological novelty | Potentially useful diagnosis; substantial prior art and no validated corrective advantage |

The [frozen roadmap](https://github.com/erzhu419/KG_op/blob/01772f31f603fffae5135ac28bc81693121b6078/Paper3_Research_Program/workflow/ROADMAP.md) calls for advancing after qualification failure. A justified exception would require a narrowly identified implementation defect whose correction preserves a credible scientific test. Here, the proposed rescue changes the scoring target, expert bank, benchmark mechanisms, initialization, metric interpretation, and theorem statements simultaneously.

That is a new development program. Calling it “one clean Round 4 fix” understates its scope and would make a positive result difficult to attribute.

Preserve three things from C2: the complete negative qualification result, the verified structured-surrogate advantage under the original protocol, and the conditional-versus-rollout counterexample. Withdraw the claims of demonstrated misspecification safety, exponential sample-complexity separation, and a proved constrained-TS regret bridge.

**The engineering audit supports confidence that the implemented probe ran as specified. The scientific evidence supports stopping this candidate.**

STRATEGIC_VERDICT: KILL_C2_ADVANCE_C1
