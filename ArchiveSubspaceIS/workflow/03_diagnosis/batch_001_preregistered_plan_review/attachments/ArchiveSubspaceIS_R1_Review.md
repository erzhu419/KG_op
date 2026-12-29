# ArchiveSubspaceIS | Round 1 referee report

**Operations Research · Simulation and risk · 29 December 2026**

**Decision — REVISE_REQUIRED.** Continue development of the probability estimator and run a targeted pilot study. Hold the confirmatory freeze and all sealed evaluations. Suggested title — *When Should a Simulation Archive Guide Rare-Event Sampling? Projection Error and Transfer Tests under Small Budgets.*

A credible paper would explain **when a small target experiment can detect transferable tail geometry and when the archive should be ignored**.

[Reviewed commit 0d858dafe877](https://github.com/erzhu419/KG_op/commit/0d858dafe877a11f078e932196024824cfcc16bc) · [Plan](https://github.com/erzhu419/KG_op/blob/0d858dafe877a11f078e932196024824cfcc16bc/ArchiveSubspaceIS/workflow/02_plan/PREREGISTERED_RESEARCH_PLAN.md) · [Roadmap](https://github.com/erzhu419/KG_op/blob/0d858dafe877a11f078e932196024824cfcc16bc/ArchiveSubspaceIS/workflow/ROADMAP.md) · [Genesis](https://github.com/erzhu419/KG_op/blob/0d858dafe877a11f078e932196024824cfcc16bc/ArchiveSubspaceIS/workflow/ORIGIN_GENESIS.md)

All three uploaded files matched the commit's Git blobs. I checked the IEEE-118 file, analytical examples and an independent synthetic gate experiment. The reviewed commit supplies plans and development grid inputs. It does not supply the simulator and per-replay records needed to reproduce the reported development scores. Treat the grid, KF49 and historical DES performance figures as author-reported. No sealed input was inspected and no repository file was changed.

## Referee's strongest objection

The Gaussian density cancellation is sound. Its validity for a fixed expectation says little about the quality of an estimated tail minimum, the cost of missing one failure direction, or the probability of choosing a better reserve policy. A referee can reconstruct the archive matrix from an existing dimension-reduction kernel, challenge the estimated third direction, and use a conditional first-overload sampler to beat the flagship benchmark. The decisive evidence would be a transfer advantage over both a competent archive method and the strongest available structural sampler under fully charged target budgets. The retired policy experiments motivate the change of problem. A finite-budget BO comparison cannot identify an irreducible optimization gap without restricted and unrestricted optimum certificates.

| Claim | Disposition | Required correction |
|---|---|---|
| T1 | Retain (a,b), replace (c) | Distinguish raw IS, fitted control, fixed-threshold loss and fitted CVaR. |
| T2 | Replace | State the frame and symmetry group, account for dependence and quantify error relative to the target. |
| T3 | Replace both parts | Measure relative density on missed sets. Separate a growing-shift idealization from the capped implementation. |
| T4 | Replace | Prove a null-class upper bound and a two-world power limitation. Treat fitted CVaR and policy choice separately. |

## 1. Finite-sample mathematics

Write $P$ for the nominal law, $p=P(E)$ for the event probability, $Q$ for the final law and $q$ for its density on $Y=\hat U^\top Z$. Use $n=B-n_0$ and $\mathrm{VRF}=\mathrm{Var}(\widehat p_{\rm MC,B})/\mathrm{Var}(\widehat p)$ unless explicitly using an equal final sample size. Condition on the archive, all model selection, the pilot and the realized proposal.

### T1 | What survives cross-fitting and optimization

**Change of measure.** With an orthonormal frame, the orthogonal coordinates are independent under $P$. Generate the final projected draw independently of its nominal complement. The remaining randomness in the simulator must keep its correct conditional law. If $q\ge\alpha\phi_k$, then $W=\phi_k/q\le1/\alpha$. Any integrable fixed functional is estimated without bias using the ordinary, unnormalized ratio. No lower bound on component scale is needed for this identity. Do not clip the output or self-normalize it under this claim. A correct mixture denominator uses the actual frozen weights and all components.

**Raw variance.** Since $E_Q W^2 1_E=E_P W1_E\le p/\alpha$,

$$
\operatorname{Var}_Q(\widehat p)\le \frac{p/\alpha-p^2}{n},\qquad
\frac{\operatorname{Var}_Q(\widehat p)}{p(1-p)/n}\le\frac{1/\alpha-p}{1-p}.
$$

For $P=N(0,1)$, $Q=.1P+.9N(3,1)$ and the leftmost 1% event, quadrature gives **10.09045** against the asserted ceiling of 10. The infeasible coefficient $\beta=p$ gives $p+W(1_E-p)$ with variance at most $p(1-p)/\alpha$ per draw. The oracle linear control does at least as well. Fitting the coefficient has a cost.

**Exact two-fold accounting.** Put $X=W1_E$, $C=W-1$, $v=E C^2$ and $\beta_*=\operatorname{Cov}(X,C)/v$. For $v=0$ set the slope to zero. Use two independent, equal-sized IID folds with identical training rules. A slope trained entirely outside the evaluation fold makes its product with the evaluation mean of $C$ mean zero. All centering, regularization, clipping and hyperparameter selection must respect this separation. Keep dependent pairs in the same fold if using them, and rederive the variance for that design.

For $D=\widehat\beta-\beta_*$ and $\bar C$ from the **same training fold**, finite second moments give

$$
\operatorname{Var}(\widehat p_{\rm CF})=
\frac{\operatorname{Var}(X-\beta_*C)}{n}+
\frac{v E D^2}{n}+\frac{(E[D\bar C])^2}{2}.
$$

To verify, expand the two-fold mean as the average oracle residual minus $(D_1\bar C_2+D_2\bar C_1)/2$. Orthogonality kills both residual cross terms. Independence yields the displayed two training terms. Thus mean-square slope consistency suffices for first-order oracle variance, since $E\bar C^2=2v/n$. Specify the ridge convention and its limit. A fixed ridge on a normalized loss generally converges to a shrunken slope. Do not reuse the IID standard error of the fitted summands in small samples.

**CVaR.** Set $t=.01$ and $F(\eta)=\eta+E_P(L-\eta)_+/t$. Use the unnormalized estimator $\widehat F(\eta)=\eta+\sum_i W_i(L_i-\eta)_+/(nt)$ over $\eta\ge0$. The objective is convex in $\eta$. Its minimum is a concave functional of the empirical measure, so

$$
E\min_\eta\widehat F(\eta)\le \min_\eta F(\eta)\le E F(\widehat\eta_{\rm train}).
$$

The right-hand quantity can be estimated by evaluating a trained threshold on independent folds. This brackets **expectations**, not an interval with samplewise coverage. An $\eta$-independent mean-zero correction translates the full sample curve, leaving its minimizer and expected bias exactly unchanged. A varying coefficient needs separate convexity and uniform-error analysis. Train its tuning out of fold.

For $L\sim{\rm Bernoulli}(.01)$ the true CVaR is 1. Nominal empirical RU equals $\min\{1,H/(.01n)\}$ for $H\sim{\rm Bin}(n,.01)$. Exact binomial sums give the following values.

| $B$ | Full MC mean | Mean after fallback | $n$ |
|---:|---:|---:|---:|
| 128 | .64562 | .63623 | 112 |
| 256 | .74784 | .73673 | 232 |
| 512 | .82564 | .82136 | 488 |

If $P(L>0)\le .01$ is certified in advance, zero is an optimal threshold and $100 E L$ is a linear estimand. A low value of $P(L>250)$ does not certify this. Report the mass at zero, at the VaR and above it, and use fractional mass at ties. Stratify results around the 1% boundary. Compare mean squared error, bias and quantile coverage to an independent high-precision reference. In the general case a control variate cannot make a fitted RU minimum unbiased. See [Rockafellar and Uryasev on general loss distributions](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf) and [Owen and Zhou on mixture controls](https://artowen.su.domains/reports/seis.pdf).

### T2 | Recovery, invariance and identification

**Symmetry.** A common orthogonal change $O$ sends the selected projector to $O\widehat P O^\top$ when the retained cluster has a cutoff gap. The basis is defined only up to a right rotation. Two square roots of a given nonsingular covariance induce such a change for that task. Different task covariances can induce different rotations after a Cholesky reorder. Pooling unregistered frames can turn two identical spikes into orthogonal ones. Fix a common physical factor frame and transform all tilts and test data consistently.

Global task reversal preserves the population operator and the finite-sample law. Pathwise equality needs paired or explicitly reflected inputs and an equivariant tie rule. A partial sign change can alter cross moments and cluster centers. Positive rank-preserving transformations require strictly increasing maps, identical order-statistic conventions and co-transformed cutoffs, including the zero fallback. No invariance of the entire loss or operational decision follows. Run common-rotation, independently rotated-task, whole-sign, partial-sign, tied-atom and zero-hit tests separately.

**What is identified.** For a binary tail label $H_m$ with mean $p_m$, the population matrix satisfies

$$
p_m\Delta_m=E[(H_m-p_m)ZZ^\top].
$$

This is a principal Hessian directions kernel. The squared, uncentered version is related to, but distinct from, SAVE. See [Cook and Li](https://doi.org/10.1214/aos/1021379861) and [El Masri, Morio and Simatos on optimal projected Gaussian IS](https://computo-journal.org/published-202402-elmasri-optimal/). A rank-one event $a<|Z_1|<b$ with $0<a<1<b$ and $a\phi(a)=b\phi(b)$ has zero second-moment excess by integration by parts. Squaring cannot rescue it. A gap is an identification assumption.

**Pooling.** For a fixed threshold, independent selected observations and weights $w_m$ summing to one, the pooled population estimand is $D_w=\sum_m w_m\Delta_m$. Sample weighting favors frequent-hit regimes. It optimizes a noise term under comparable tails, potentially suppressing infrequent target-relevant directions. Separate estimation error and mismatch to the desired target operator $D_T$. Under independent rows with a uniform sub-Gaussian projection bound $K$, fixed counts $n_m>0$ and fixed weights conditional on those counts, a scalar Bernstein bound over a sphere net gives, with probability at least $1-2e^{-x}$ up to universal constants,

$$
\|\widehat D_w-D_T\|\lesssim
K^2\left[\sqrt{(d+x)\sum_m w_m^2/n_m}
+(d+x)\max_m w_m/n_m\right]+\|D_w-D_T\|.
$$

Divide by the appropriate target eigengap with a Davis–Kahan constant when perturbation is small. Independent row error, random task heterogeneity and target mismatch require separate arguments. Uniformly sub-exponential coordinates alone do not give this quadratic concentration statement. Empirical tail ranks, antithetics and shared source draws violate a naive IID reduction. Set thresholds on a separate block or use the conditional argument below. With equal counts and independent groups the leading term scales as the inverse square root of the number of tasks. Shared draws can remove that gain. Freeze a policy for empty tails, including all-empty fallback.

**The third direction is fragile.** For $d=99,N=633$, $c=d/N=.156398$. In the ideal Gaussian spiked model, population excess $\theta$ separates at $\sqrt c=.39547$, while the sample excess bulk edge is $2\sqrt c+c=.947342$. For a supercritical simple spike the limiting squared alignment is $(1-c/\theta^2)/(1+c/\theta)$, below one for fixed finite $\theta,c>0$. The reported .956 clears the sample edge by **.008658**, with gap **.043** to .913. A raw bulk edge alone does not make the probability of overestimating rank vanish. Counting 633 selected rows does not establish 633 independent observations. Even five double-hit antithetic pairs yield the illustrative weight-based effective count $633^2/(633+10)=623.16$. A substituted effective count is only a sensitivity check. Report “selected three” and allow $k=0$. See [Paul, Theorems 2 and 4](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A17n418.pdf).

For a weak mode with isolated excess $\theta\approx\pi_j(r_j^2-1)$ and $r_j=3$, the ideal separation threshold corresponds to $\pi_j\approx.0494$. A 5% mode is almost exactly at that illustrative boundary. This approximation requires aligned independent spike contributions. It is not a detection guarantee for the empirical grid spectrum.

**A finite-sample replacement under a common ridge.** Suppose archive selection depends on a shared $r$-dimensional Gaussian projection and independent auxiliary noise. Combine each independent base draw, its antithetic copy and exact cross-task reuses into one group $g$ with normalized selected multiplicity $w_g$. Condition on all projected coordinates $y_g$ and selection information, with no dependence on complements. In the true frame

$$
S=I+\widehat D_{\rm SW}=\begin{pmatrix} A&C\\C^\top&D\end{pmatrix},\quad
D=\sum_g w_g e_g e_g^\top,\quad e_g\stackrel{\rm iid}{\sim}N(0,I_{d-r}).
$$

Interlacing gives $\lambda_{r+1}(S)\le\lambda_{\max}(D)$. For each candidate $r=0,\ldots,7$ simulate the conditional weighted Gaussian complement maximum, using a plus-one Monte Carlo tail test. Return the first nonrejected rank or 8. Overestimating the true ridge dimension requires rejecting its true test and has probability at most the specified level. This controls over-selection only. A weak or contracting direction can be missed. When $\lambda_{\min}(A)>\lambda_{\max}(D)$, the lower block eigen-equation bounds the sine error by $\|C\|/(\lambda_{\min}(A)-\lambda_{\max}(D))$. The conditional law of $C$ is $(\sum w_g^2 y_gy_g^\top)^{1/2}G$ with standard Gaussian $G$. This route accommodates empirical tail selection under the stated model. Treat it as a sensitivity diagnostic on a grid with approximate ridge structure.

**Which estimator to build.** Keep SW as the reference. Add capped task weights and a two-sided competitor. For a centered Gaussian with covariance $\Sigma$, uncentered empirical second moment $S_m$ and $n_m$ IID observations,

$$
E(S_m-I)^2=(\Sigma-I)^2+
\{\operatorname{tr}(\Sigma)\Sigma+\Sigma^2\}/n_m.
$$

Even under the null the extra term is $(d+1)I/n_m$. Under signal it is anisotropic. A scalar edge subtraction cannot fix it. Compare independent-block symmetrized products $(\widehat\Delta_A\widehat\Delta_B+\widehat\Delta_B\widehat\Delta_A)/2$ at a common fixed threshold, with an explicit low-count rule. These can be indefinite. Ordinary deflation merely recovers successive principal components. Shrinkage toward identity leaves eigenvectors unchanged. Reweighting has value if it focuses on undercovered event mass. Tune rank, mode count, weight cap, shrinkage and defensive fraction on whole held-out source tasks using nominal means of $1_E\phi_k/q$ and $(L-\eta)_+^2\phi_k/q$ at a separately trained threshold. Use an outer task split for evaluation.

### T3 | Leakage, coverage and what the complement costs

Use $Q=\alpha P+(1-\alpha)R$, where $R$ excludes the defensive component. Let $A\subset E$ have $P(A)=p\delta>0$. A measurable definition is $A_\epsilon=E\cap\{dR/dP\le\epsilon\}$. It suffices that $R(A)\le\epsilon P(A)$. Set $D=\alpha+(1-\alpha)\epsilon$. Cauchy–Schwarz separately on the two pieces gives

$$
M_2=E_Q[W^2 1_E]\ge
\frac{(p\delta)^2}{Q(A)}+\frac{[p(1-\delta)]^2}{Q(E\setminus A)}
\ge \frac{p\delta}{D}+p^2(1-\delta)^2.
$$

Omit any zero-mass piece in this display. The second term matters when converting to a **variance**. For $D\le1/2$, $(1-\delta)^2\ge1-\delta/D$, so

$$
\mathrm{VRF}_{\rm raw,equal\ n}\le D/\delta .
$$

For larger $D$ retain the first two-region bound and subtract $p^2$ before taking a ratio, provided the denominator is positive. Exact zero residual mass yields the proposed ceiling in the design range. Full-support Gaussian components give positive residual mass on every positive-nominal-mass set. For $\alpha=.1,\delta=.05,\epsilon=.01$ the bound is **2.18**, not exactly 2. The Gaussian left-tail example with tilt 1.9 has $R(E)/P(E)=.001188$, $M_2=.098944<.1$ and VRF .100157 exceeding .1. “Negligible” needs a number. A line’s share of observed blackouts is not the low-density fraction. Report the whole coverage curve with uncertainty on an independent truth bank. Soft weights do not bound this fraction.

This statement concerns the raw estimator for a fixed proposal. In repeated pilot selection, average conditional variances, not ceilings on VRF. A fitted control changes the integrand. As an extreme example, for $Q=\alpha P+(1-\alpha)P(\cdot\mid E^c)$ an oracle slope $(1-\alpha p)/(1-\alpha)$ makes the controlled variable constant despite complete leakage.

**Stronger link between T2 and T3.** For $a(y)=P(E\mid Y=y)$ put $s=E_\phi\sqrt a$ and $q_*(y)=\phi_k(y)\sqrt{a(y)}/s$. Direct substitution gives

$$
M_2(q)=s^2[1+\chi^2(q_*\|q)],\qquad
\operatorname{Var}_Q(W1_E)=\underbrace{s^2-p^2}_{\text{variation left by projection}}+
\underbrace{s^2\chi^2(q_*\|q)}_{\text{proposal mismatch}}.
$$

The square-root optimizer already appears in [Choe, Byon and Chen, Theorem 2](https://ebyon.engin.umich.edu/wp-content/uploads/sites/162/2015/08/2015.Technometrics.StocahstImportanceSampling.pdf#page=5). The contribution to pursue is the connection to archive geometry, false activation and finite-budget transfer. Under $q\ge\alpha\phi_k$ the optimum is $\phi_k\max\{\alpha,c_0\sqrt a\}$ by a Lagrange multiplier with normalizing $c_0$. The same calculation uses $E[(h-\beta)^2\mid Y]$ for a fixed-slope control and $E[(L-\eta)_+^2\mid Y]$ for a fixed RU hinge. This explains why hit counts alone can misallocate CVaR sampling effort.

For the halfspace $u^\top Z>b$, $\|u\|=1$ and $\rho=\|\widehat U^\top u\|$, the optimal projected raw second moment obeys

$$
\lim_{b\to\infty} b^{-2}\log M_2(q_*)=-1/(2-\rho^2).
$$

For $0<\rho<1$ the conditional probability is $\bar\Phi((b-\rho y)/\sqrt{1-\rho^2})$ along a single projected direction. Substitute $y=bt$ in $s$, apply Gaussian tail bounds and minimize $t^2/2+(1-\rho t)_+^2/[4(1-\rho^2)]$ at $t=\rho/(2-\rho^2)$, then double the exponent. The endpoints follow directly. At $\rho=0$ the best raw proposal is nominal. At any fixed $\rho<1$ the rate falls short of the $-1$ exponent for $p^2$. This is an exact cost of projection even though the complement cancels in the density ratio.

**Large deviations.** The cap $\|c_j\|\le3$ with fixed scales precludes logarithmic efficiency for arbitrarily remote thresholds even in one dimension. For a single bounded shift and fixed $\sigma\ge1$, the leading exponent of $M_2$ for a right tail is $-1+1/(2\sigma^2)$ on the $b^2$ scale. Even an uncapped $N(b,1)$ has $M_2=e^{b^2}\bar\Phi(2b)$ and $M_2/p^2\sim\sqrt{\pi/2}\,b$. Bounded weights and bounded relative error are distinct.

For an idealized theorem, index the rare sets by rarity, cover every relevant piece by $c_j^\top y\ge\|c_j\|^2$ and use those growing shifts. On piece $j$, $W\le \sigma^k e^{-\|c_j\|^2/2}/[(1-\alpha)\pi_j]$ for $\sigma\ge1$. Require matching event rates, negligible exponential costs of $k\log\sigma$, mixture mass and any uncovered pieces. For $M$ equal-weight components the weight penalty is $\log(M/(1-\alpha))$. For unequal weights use the smallest relevant mass. Noncollinearity alone proves no failure of one tilt. For $Z_1>b$ or $Z_2>3b$, the second event is exponentially negligible even under defensive fallback, so tilting only the first suffices. Specify competing equal-rate separated modes for a negative result. A fixed positive probability of falling back to MC also destroys logarithmic efficiency for a gated estimator. For a $p_b^{2+o(1)}$ second-moment target the fallback contribution $a_b p_b$ must itself meet that rate.

### T4 | A safety certificate and a limitation on power

**Null.** Sufficient for the IID pilot calculation is $P(E\mid Y)=p$ almost surely, independent fresh complements at every probe, projected pilot laws absolutely continuous with respect to the nominal projection, and a fixed terminal count. The projected law may adapt predictably. Orthogonal *leading eigenspaces* and an N−2 network perturbation do not establish this condition. The eight antithetic pairs in the roadmap fail the binomial premise. For an even complement event of probability .01 the false activation at $H\ge2$ is $1-.99^8=.07726$. Balanced signs can be probed independently. For 24 independent probes at .01 the exact tail is .023854, while the combinatorial bound is .0276. A threshold is Neyman–Pearson optimal only for an appropriate family of alternatives.

For $\beta=P(H\ge h)$ let $v_Q=E_Q W^2-1=\chi^2(P\|Q)$. Under the null the exact ratio for raw probability and its upper bound are

$$
R=\frac{B}{n}\left[1+\frac{\beta E(v_Q\mid\mathrm{active})}{1-p}\right]
\le\frac{B}{n}\left[1+\frac{\beta(1/\alpha-1)}{1-p}\right].
$$

This follows from $E_Q W^2 1_E=pE_Q W^2$. If every conditional pilot hit probability is only bounded by $p_{\max}$, binomial domination and T1 still give the conservative raw upper bound at $p_{\max}$ when $p\le p_{\max}$. The exact formula and lower bound require the stronger null. Under it, $R\ge B/n$. At $B=256$ this is 1.10345. The observed .936 can occur with noisy empirical MSEs. It cannot be the population advantage under that model. Audit the reference, denominator, sample reuse and meaning of orthogonality.

**A finite-sample safeguard for the fitted control.** On the exact null $\beta_*=p$, the oracle variance per draw is $p(1-p)(1+v_Q)$. Clip only the trained probability slope to $[0,.01]$. For $p\in[.003,.02]$ the largest value of $(\widehat\beta-p)^2/[p(1-p)]$ is at most $.02/.98$. From T1 and Cauchy–Schwarz, the two excess terms together are at most $2v_Q E D^2/n$. Thus a uniform bound for this modified, equal-fold estimator is

$$
R_{\rm CF}\le\frac Bn\left[1+9\,\beta_{\max}(1+2\cdot .02/.98)\right]\quad(\alpha\ge.10).
$$

This trades some aligned control efficiency for a guarantee. It does not cover the original unrestricted ridge or $p$ outside the declared interval.

| $B$ | $n_0$ | $h=2$ false activation | $h=2$ raw upper | $h=3$ false activation | $h=3$ raw upper | $h=3$ clipped CF upper |
|---:|---:|---:|---:|---:|---:|---:|
|128|16|3.986%|1.561|.369%|1.182|1.182|
|256|24|8.261%|1.941|1.183%|1.223|1.226|
|512|24|8.261%|1.845|1.183%|1.163|1.165|

The table uses $p_{\max}=.02$. Exceeding a bound target does not establish empirical harm. For a raw certificate extending through .0302 use $h=4$, with upper ratios 1.155, 1.159 and 1.102. Decide the class before seeing a target's truth. A single conservative rule over the larger class costs power. No minimax optimality follows without an explicit loss, alternative class, competing procedures and matching lower bound.

**No general fitted-CVaR guarantee.** For $L=1+\varepsilon 1_E$ with $p=.01$ and $\gamma=1$, nominal empirical RU lies in $[1,1+\varepsilon]$. For example, an active proposal with a shifted equal-variance Gaussian component can have all final weights below .005 with positive probability. At $\eta=0$ its raw weighted objective is then at most $.5(1+\varepsilon)$. For fixed $B$ the relative MSE can diverge as $\varepsilon\downarrow0$. This is a counterexample to extrapolating the probability certificate to the raw fitted minimum.

**Decision loss.** For true policy risks $C_a$, errors $e_a=\widehat C_a-C_a$, and $a_*$ optimal,

$$
E[C_{\widehat a}-C_{a_*}]\le E\max_a|e_a-e_{a_*}|
\le \sqrt{\sum_{a\ne a_*}E(e_a-e_{a_*})^2}.
$$

A $1/\sqrt V$ improvement of this upper bound requires the paired second errors, including bias, to shrink accordingly. Common noise can cancel exactly in differences even with large marginal variance. A new method can reduce both marginal variances while increasing difference variance. Estimate regret, PCS, paired bias, gap distributions and near-optimal PCS on independent policy truth. For $K=6$ with $B=128$ total policy calls there are only 21 complete scenarios, before pilot allocation. If $B$ is per policy the total is $6B$. State the unit for every method and count all policy-specific pilot evaluations. The probability table uses one event per pilot call. A maximum over six policies requires recalibration.

## 2. Which gate deserves a development run?

### Separate the power problem from the proposal problem

Let $a$ be aligned fallback probability and $V_{\rm on}$ be the reciprocal of the mean conditional variance ratio among activated proposals, relative to equal-$n$ MC. Conditional unbiasedness gives exactly

$$
V_{\rm total}=\frac{1-n_0/B}{a+(1-a)/V_{\rm on}}.
$$

At $B=256$, keeping the same active quality as a sign-matched static reference costs 9.375% even with no fallback. I use **80% of sign-matched static VRF** as a proposed development criterion for “near-static.” The original plan gave no numerical definition. At $V=9.63,17.79$ it requires $a\le1.539\%,.791\%$, respectively. For 12 independent equally informative live probes, 12 dead probes and $h=3$, this implies live hit probabilities of at least .5133 and .5498. Even a perfect activated estimator cannot exceed $(1-n_0/B)/a$.

With six silent signs and six live signs the flat pseudocount assigns the silent signs $3/(H+6)$ of **nondefensive** mass. Multiplying by $1-\alpha$ gives total proposal mass assigned through those components. A claimed 35% requires per-replay counts and an explicit denominator. In a simplified disjoint model where only the live contribution matters and $p$ is small, 35% dilution plus the pilot leaves about $.65(232/256)=59\%$ of static efficiency. Actual observed retentions in targets 3, 2 and 4 are 54%, 73% and 47%. Estimate the cause with paired interventions at fixed samples, proposals and pilots.

**Two-world limitation.** A synthetic example deliberately matches two headline numbers. Take $Y\sim N(0,1)$ and $E_1=[2.39136144,2.50671134]$, so $p=.0023$. A .10 defensive mixture with a normal centered at the midpoint and scale 1.05 gives raw static VRF 17.79 by quadrature. In 12 independent probes per sign the live hit probability is .043805 and the dead rate is $8.34\cdot10^{-7}$. Fallback is 90.53% for $h=2$ and 98.63% for $h=3$.

Couple this world to $E_0=\{Z_\perp>\Phi^{-1}(1-p)\}$ using the same pilot draws and gate randomization. For binary feedback without an identifying task label both transcripts coincide on joint zero hits, with probability $.584192(1-p)^{24}=.552783$. A rule activating at most 5% under $E_0$ must abstain at least 50.28% under $E_1$. Its total VRF is at most **1.803** even if activation has zero variance. This argument concerns that fixed pilot and fresh-estimation architecture. With scale .05 on the pilot alone the live hit rate becomes .7513 and $P(H<3)=.0000358$. Miscentered narrow probes can fail. Test both radial overshoot and off-center events.

### Designs to compare

For each design use independent probes, a fixed total $n_0$, $H\ge3$ in the stated $.003$–$.02$ class, and a fresh final sample with the full realized mixture denominator. This preserves probability unbiasedness. Let $b_j$ be a smoothed archive weight for **pair** $j$, summing to one. Preserve source orientation labels through any antipodal deduplication. If different sources disagree on the orientation convention, a common global sign needs registration first.

1. **Proposed sign hierarchy, operationalized.** Activate sign groups with at least one hit after passing the global gate. Allocate group mass $H_s/H$ and conditional weight $(h_{js}+.5)/(H_s+.5J)$. This removes all silent-group pseudocounts. A lone missed minority sign can remove every reversed mode. Keep this as a comparator and report its missed-mass curve. The numerical results below apply to this implementation of the hierarchy.
2. **Pairwise sign allocation.** Keep total mass $b_j$ and allocate sign $+$ a fraction $.5+.45\,\mathrm{sign}(h_{j+}-h_{j-})$ for equal exposures, with the rest on sign $-$. With unequal exposure use binomial evidence including nonhits. An unprobed pair retains its prior. This separates polarity learning from estimating many unstable magnitudes.
3. **Average common and local sign models — recommended primary challenger.** Give prior probability $1/2$ to a common fair sign and $1/2$ to independent fair signs. Let $\ell_{j\pm}$ be the likelihood under each sign hypothesis from the pair’s pilot hits and misses, with frozen live/dead probabilities. Set $G=(\prod_j\ell_{j+}+\prod_j\ell_{j-})/2$, $D=\prod_j[(\ell_{j+}+\ell_{j-})/2]$, and $w=G/(G+D)$. Then

$$
u_j=w\frac{\prod_i\ell_{i+}}{\prod_i\ell_{i+}+\prod_i\ell_{i-}}+
(1-w)\frac{\ell_{j+}}{\ell_{j+}+\ell_{j-}},\qquad
\pi_{j+}=b_j(.01+.98u_j),\quad\pi_{j-}=b_j-\pi_{j+}.
$$

Use log space. This costs linear time in the number of pairs. Treat hit probabilities as a working model calibrated on held-out archive tasks. It can be wrong without biasing the final probability estimate. Flat Dirichlet counts from fixed-stratum Bernoulli observations are a smoothing rule, not the conjugate posterior for optimal mixture weights.

4. **For changing mode importance, fit a second-moment objective.** For fixed pilot strata with mixture density $r=\sum_j(n_j/n_0)q_j$, minimize over $\pi_j\ge\epsilon\pi_j^0$, $\sum_j\pi_j=1$,

$$
\frac1{n_0}\sum_i\frac{g_i^2\phi_k(Y_i)^2}{r(Y_i)q_\pi(Y_i)}+
\lambda\,{\rm KL}(\pi\|\pi^0).
$$

At a fixed candidate the unpenalized score estimates the second moment, including overlap. The score at its own optimizer is optimistic. Set $g=1_E$ or an independently fixed hinge, or predefine a normalized combination. Use broad full-support pilot strata with controlled tails for this approach. Narrow pilot densities can give infinite score variance. Fit in the archive if target hits are too few. Compare to [He and Owen on convex mixture optimization](https://arxiv.org/abs/1411.3954).

With $J=15$ there are up to 30 arms for 16 or 24 probes. “Balanced across every mode” is impossible. Freeze a priority or randomized pair sampling scheme before target access and keep a floor for unprobed pairs. For sign learning, compare narrow draws around source medoids against broad draws and a two-radius design. Probe widths serve detection. Final widths serve integration. Use independent complement draws even when the projected signs are balanced. When $H$ counts hits from other modes, binomial sign likelihoods can mislead. Check overlap by held-out response matrices.

### Independent diagnostic experiment

Six independent oriented scores $s_j(\rho Y_j+\sqrt{1-\rho^2}V_j)$, with independent standard Gaussian $Y,V$, exceed a common threshold in union with $p=.005$. The sign vector flips 0, 2 or 6 coordinates. The six archive directions and equal pair weights are supplied exactly. This is deliberately favorable to the gate. The final proposal uses centroids $\pm3e_j$, scale 1.15, $\alpha=.10$ and $B=256$. Each pilot has two probes per sign per pair. Broad probes use the same centers and width as the final components. Focused probes use $\pm4e_j$ and width .35 for selection only. Averaging uses working live and dead rates .60 and .05.

I integrated the hit probabilities analytically and sampled independent pilot outcomes and nominal draws conditional on the union, using the first exceeding coordinate. For each method, $M_2=pE_{P(\cdot\mid E),\,\rm pilot}W$. The table reports ratios of averaged moments after subtracting $p^2$ and charging pilot calls. Each cell uses 32 independent blocks of 16,384 paired draws. The accompanying script reports delta-method Monte Carlo errors. These are exploratory calculations, not application results or archive estimation tests.

| Alignment $\rho$ | Signs flipped | Sign-matched static VRF | Broad flat, 2 hits | Focused hierarchy, 3 hits | Focused pair, 3 hits | Focused average, 3 hits | Average retention |
|---:|---:|---:|---:|---:|---:|---:|---:|
|1.0|0|34.61|14.62|31.26|29.59|31.01|89.6%|
|1.0|2|34.61|14.66|25.44|29.59|30.95|89.4%|
|1.0|6|34.61|14.62|31.26|29.59|31.01|89.6%|
|.9|0|6.08|3.06|5.09|5.15|5.45|89.8%|
|.9|2|6.08|3.06|4.21|5.15|5.22|86.0%|
|.9|6|6.08|3.06|5.10|5.15|5.45|89.8%|
|.7|0|1.00|.78|.83|.83|.90|90.1%|
|.7|2|1.00|.78|.71|.83|.80|80.6%|
|.7|6|1.00|.78|.84|.83|.90|90.2%|

At $\rho=.9$ with two flips the **same averaging rule** scored 2.62 with broad and 5.22 with focused pilots. Broad probes abstained 12.77% at three hits, focused probes about .0013%. With the same focused probes the hierarchy reached 4.21. Pilot power and partial polarity both matter. At $\rho=.7$ all active designs lose to MC even though retention sounds good. Require an absolute MC comparison as well. At exact independence and $p=.005$ all fixed-design three-hit rules share the same binomial false activation. Stability under near-orthogonal and mixed shifts needs actual measurement.

For the application experiment, compare frozen source-only static, the sign-matched oracle as a diagnostic, symmetric no-pilot, static with dummy calls, gate-only with oracle active weights, and the actual gates. Cross pilot widths with weighting rules and hold $H$ threshold fixed in the causal comparison. Report conditional variance after activation, aligned false abstention, total live and dead mass, and the independent missed-mass curve. Test overshoot failure on bounded windows, bent failure sets and unequal sign strengths.


## 3. Benchmark and competitor audit

### The grid comparator that can overturn G2

The [pinned case file](https://github.com/erzhu419/KG_op/blob/0d858dafe877a11f078e932196024824cfcc16bc/ArchiveSubspaceIS/data/pglib_opf_case118_ieee.m) matches SHA-256 `b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78`. It has 118 buses, 99 positive demands, 186 positive branch ratings, 54 generator records and **19 with positive active capacity**. The translation notes list 35 synchronous condensers and a statistical line-capacity model. [The PGLib task force report, Table V](https://molzahn.github.io/pubs/PGLib_OPF_Task_Force_Report.pdf) confirms TL-Stat. Use “official benchmark ratings.” Treat DC MW thresholds derived from MVA ratings as a modeling choice.

I computed undirected unweighted shortest paths over all in-service lines, then restricted to demand buses. The minimum eigenvalue of $[\rho^{d_{ij}}]$ is .002391 at .70, crosses zero near .705660, and is −.016615 at .75 and −.030972 at .80. The plan does not specify the diagnostic $\rho$, so this is a failure mode, not a finding that its actual simulation used an invalid matrix. Pin the distance, $\rho$, matrix hash, numerical tolerance and handling of disconnected components. A normalized graph heat kernel is a PSD alternative if selected in advance. A hidden PSD repair changes the simulated law.

**Use a conditional union sampler in addition to a PTDF mean shift.** If initial flows satisfy $F=f_0+AZ$ under the actual balancing model, write each signed initial overload as a Gaussian halfspace $H_j$. Include any shortage or reserve triggers needed to cover the event. Let $S=\sum_jP(H_j)$ and $N(z)=\sum_j1_{H_j}(z)$. Draw a trigger with probability $P(H_j)/S$, then a nominal Gaussian conditional on that halfspace by truncating one projection. The resulting density is $\phi_d(z)N(z)/S$. This is the [Owen–Maximov–Chertkov union sampler](https://arxiv.org/abs/1710.06965) adapted to a possibly smaller downstream event.

If $E\subseteq\cup_jH_j$ is proved, the estimator $S1_E/N$ is unbiased for the downstream cascade probability. Its second moment is at most $Sp$, giving

$$
V_{\rm trigger}\ge (1-p)/(S-p),\qquad
V_{\rm candidate}\ge3V_{\rm trigger}\ \Longrightarrow\
S\ge p+3(1-p)/V_{\rm candidate}.
$$

For reported target 3, taking $p=.0023$ and VRFs at face value, G2 requires **$S\ge.17055$ for static 17.79× or $S\ge.31343$ for gated 9.62×**. Compute this sum first. The actual value of $S$ remains to be measured. The result assumes equal charged sample counts and the support proof. If a positive-loss path is possible without a modeled trigger, use $q=\phi_d[\alpha+(1-\alpha)N/S]$ and retire the previous performance bound. For RU the trigger cover must include every positive hinge for every threshold used. A 250 MW trigger-set argument alone is insufficient. If this structural sampler wins, test archive reweighting of trigger **severity conditional on initiation**, with exact mixture ratios, as a separately registered extension.

**Physical validation.** Specify the meaning of .78 margin, dispatch objective and any piecewise-linear approximations, treatment of taps and parallel lines, generation and reserve caps, negative shocks, redispatch, island balance, tripping order, simultaneous trips, shedding, event cutoff and termination. Verify dispatch residuals, power conservation, no-shock behavior, first overloads and a stratified sample of full traces with an independent implementation. A flat derivative of a relay indicator says little about MW severity after shedding. Demonstrate the discrepancy between linear flow stress and cascade severity. Report the fraction of failures requiring successive trippings. Select outages by a frozen engineering rule, without screening on the method’s failures or success. Separate a constructed exact independence test from the N−2 stress test.

**Scale and time transfer.** A 99-dimensional basis cannot be applied unchanged in 191 dimensions. Predeclare either a physically defined map with no target outcomes, or a newly generated, disjoint source archive on the second grid. The second tests the frozen algorithm on a new network and requires its own archive-cost accounting. The same decision arises for covariance frames across KF periods. State which objects transfer. Do not use sealed outcomes to construct sources, thresholds or regime weights.

**KF49 and supply.** Call the financial experiment a public-return-calibrated Gaussian barrier model. Specify return units, missing sentinels, weighting, covariance estimator, lag, draw horizon, construction of any path from 49 factors, exposures, barrier and liquidation mechanics. Pin a causal time split. Separate estimating a new covariance from historical observations and forecasting with information available at the decision date. Build the direct exposure comparator from whitened book vectors $A^\top w_j$ for $X=\mu+AZ$, exact one-dimensional conditional draws when possible, and pathwise bridge or conditional simulation when appropriate. If the loss depends only on three known spreads, explain why any operator would pay to relearn their span.

Supply-80 is a synthetic stress test. A common orthogonal rotation of IID Gaussian noise tests coordinate sensitivity without changing the law. Include a rotation-free mechanistic loading matrix, off-archive corridors and partial overlap. Test a range of realized policy gaps, including the old near tie. Increasing separation aids PCS and can make a strict win impossible at ceiling. Keep risk regret primary for operational interpretation and report both exact and tolerance PCS.

### What counts as a serious baseline

| Registered arm | Minimum fair implementation |
|---|---|
| `crude_mc` | All $B$ calls. Use analytical $p(1-p)/B$ where independent truth supports it. Add antithetic MC separately when that information is available. |
| `cold_full_ce_is` | Predefine level sizes, smoothing, covariance regularization, zero-hit fallback and estimation reserve. Compare to a viable diagonal or isotropic alternative. A singular empirical full covariance is avoidable. |
| `cold_subspace_ce_is` | [Uribe et al.](https://arxiv.org/pdf/2006.05496) construct iCEred with gradients of a smoothed failure indicator. Run that version with a legitimate differentiable limit state and charged gradients if available. Label a derivative-free spectral surrogate explicitly and include [gradient-free projected CE](https://arxiv.org/abs/2012.11241). |
| `deo_murthy_ssis` | Use the [componentwise transformation and Jacobian](https://arxiv.org/pdf/2102.07060) and [tail-risk-specific algorithm](https://arxiv.org/pdf/2106.10236). Freeze units, sign treatment and hyperparameter selection. The method need not learn a direction from nominal target failures. Pure isotropic inflation is an ablation. |
| `naive_warm_is` | Match defense, mixture capacity and controls. Add warmed target adaptation or archive CE under the same information and a no-pilot `rot_static` competitor. Direct copying alone is too weak. |
| `zerosim_proxy_best_is` | Freeze selection from source tasks. Report signed PTDF shifts and the conditional trigger sampler separately, plus financial and supply analogues. Charge every target finite difference. An oracle selected by target truth is a diagnostic. |
| `axis_aligned_archive_dis` | Match rank, tuning budget, pilot, mixture and CV. Also allow independently tuned rank. Report both to separate sparsity from rank selection. |
| `unimodal_archive_dis` | Distinguish a single Gaussian, an antipodal pair and multiple pairs. Freeze how the mean and sign are selected. |

Add a **matched-information archive competitor** using projected Gaussian CE or direct archive mixture fitting with the same independent gate, $W-1$ control and budget. A rotated full-space low-rank mixture can reproduce the proposed law when given the same centers and covariance. Isolate archive learning with shuffled labels, mismatched tasks, varying archive size and a strong source-only static method. Count source construction and tuning separately from online calls. At 65,536 source draws and $B=256$ the simulation cost alone equals 256 target budgets. Report amortized cost over realistic reuse counts, plus wall time and target-only results when the archive is already available.

### Freeze discrepancies and statistical design

| Issue | Required resolution before a new freeze |
|---|---|
| Plan sections 3–4 vs Roadmap sections 2–3 | Choose SW or equal-task primary, independent 16/24 probes or paired 16, per-mode or one-bit gate, 3 or 4 theorems, and 8 or 6 comparators. Make one versioned machine-readable manifest authoritative. |
| Tail and rarity rules | Distinguish positive losses, empirical 5% exceedances and blackouts above 250 MW. Specify quantile ties, empty tasks and the rule for zero threshold. Targets 3, 1 and 5 fall outside $.003$–$.02$. Preserve all six. |
| Selective rare-subset summary | Four targets have $p\le.01$, including target 0 at .0042 with **1.41× static, 1.05× gated**. Target 3 has **2.82× axis-aligned**. The reported restricted ranges omit these values. The supplied KF table directly shows 5.04× and 5.63×. Document the provenance of 6.13× separately. |
| G1 | Use independent high-precision references with their uncertainty, per-task bias and simultaneous diagnostics. A zero estimated SE cannot pass silently. Under an illustrative independent standard normal model, 108 three-sigma checks have a 25.3% chance of at least one exceedance. BiasZ is a diagnostic. |
| G2 and G3 | Preserve the original thresholds and report the original scorecard. Freeze whether ratios are per task or per domain and the weights. One useful supplement is the reciprocal of the mean within-task estimator-to-MC MSE ratio. For a baseline comparison use the ratio of the two matched aggregates. A different formula needs a versioned amendment. G3 is redundant if G2 already requires 3× against the matched axis arm on exactly the same cells. |
| G4 | Resolve whether KF is in scope. Specify total or per-policy calls, truth resolution, ties, common proposal versus common random streams, and joint pilot logic. Use confidence bounds for paired regret differences and PCS differences. Predefine behavior when baseline regret is zero. |
| G5 | Preserve 90% as the original gate and add 95% as the stricter design target requested in review. Distinguish fixed $p$, an interval of $p$ and empirical outages. Include $B=128$ as a declared extra stress cell. Require a lower confidence bound for abstention and upper bound for MSE ratio. |
| Validation and confirmation | State whether 2011–17 will ever be used, after which freeze and for what decision. Lock the sole final configuration, code, seeds, task list, truth generator and analysis before any allowed sealed run. A revised study cannot retroactively satisfy the original registration. |

The existing pooled IEEE figures of 2.91× static and 1.54× gated are below G2’s 5× hurdle. The six rounded entries imply equal-task harmonic VRFs of approximately 3.18 and 1.91, illustrating why the aggregation formula and raw records matter. The partial-flip KF value 5.04× barely clears the MC point threshold and does not show a 3× win over the 5.63× no-pilot candidate. Keep the original distinction between candidates and the eight baselines, but show the strongest source method in the paper.

**Reproducible scorecard.** Freeze the random generator, independent archive and truth seeds, the number of archive draws (1,024 example vs 4,096 diagnostic), $J$ selection including a rule for two or three true modes, initialization and deduplication, sign registration, the exact ridge scaling and a fallback for zero centroid norm. The proposed positive-part shrinkage is a heuristic after clustering. A James–Stein risk theorem does not automatically extend to these selected, capped centers. Use the same pilot and archive budgets for matched ablations. Couple base randomness across methods while preserving each nominal or proposal law. Preserve individual estimates, event counts, selected rank, model weights, cost and paired differences.

**Inference.** Predeclare paired task-level comparisons with replays nested inside task and independent archive rebuilds for claims about archive variability. Use simultaneous one-sided intervals or an explicit intersection–union testing plan for the conjunction, accounting for selection among methods. Keep final confirmation independent. Pilot-only testing is cheap. The one-sided 95% exact lower limit for 292/300 is 95.24% for one fixed cell. Even 40/40 gives only 92.78%. At least 59/59 are needed for a single-cell lower limit above 95%. For variance ratios, 40 independent Gaussian replays give a reference relative standard error of $\sqrt{2/39}=22.6\%$ for a single sample variance, before rare-event skew. Size the safety study from independent development variability and a prespecified precision target. Report influential misses, weight tails, zero-hit rates and reference error. More simulation seeds cannot create independent tasks.

**Reproduction.** Run `python ArchiveSubspaceIS_R1_checks.py` with NumPy and SciPy. Add `--case118 path/to/pglib_opf_case118_ieee.m` for the optional checksum-guarded grid check. The script performs no network calls. Its random seed, pilot laws and Monte Carlo block size are fixed. It supplies examples and mechanism tests only. It neither implements the full proposed system nor verifies the authors’ development VRFs.

## 4. Convergence

```yaml
P0:
  - Replace the false raw variance ceiling, fitted-CVaR unbiasedness, rank consistency, leakage and minimax claims.
  - Reconcile the freeze, count policy calls, correct the reported ranges and preserve the original scorecard.
  - Establish the first-trigger support condition and specify the conditional structural and matched-archive competitors.
  - Freeze a calibrated pilot, truth procedures, aggregate definitions and adequately powered safety checks.
P1:
  - Run the paired sign, width, fallback and conditional-variance decomposition on development tasks.
  - Evaluate rank stability, low-density coverage, heterogeneous archives and nonorthogonal shifts.
  - Validate grid mechanics and distinguish cross-grid mapping from on-grid archive rebuilding.
P2:
  - Report amortization, near ties, severity-sensitive mode weights and calibrated uncertainty plots.
new_direction_proposed: "Yes. Link projection loss to the power of a small transfer test. Keep AS-DIS as the estimator."
disagreement_status: "Open on theorem scope, safety and the evidence for dominance."
goal_achieved: no
verdict: REVISE_REQUIRED
```
