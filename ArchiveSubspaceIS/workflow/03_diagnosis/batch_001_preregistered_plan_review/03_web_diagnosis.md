PREREGISTERED_RESEARCH_PLAN.md文档ROADMAP(4).md文档ORIGIN_GENESIS(1).md文档

# Round 1 Handoff — Pre-Registered Research Plan Stress-Test (`ArchiveSubspaceIS`)

- **Repository**: `https://github.com/erzhu419/KG_op`
- **Branch**: `paper8/archive-subspace-is`
- **Attached Documents**:
  1. `ArchiveSubspaceIS/workflow/02_plan/PREREGISTERED_RESEARCH_PLAN.md` (complete pre-registered plan, mathematical formulation, 4 OR theorems, verified preliminary diagnostics on real PGLib-OPF IEEE 118-bus and unpermuted Kenneth French 49-industry, 8-baseline matrix, and 5 pre-registered falsification gates)
  2. `ArchiveSubspaceIS/workflow/ROADMAP.md` (north-star provenance anchors, external dataset URLs/SHA-256 checksums, concrete prior-work contrasts, milestones)
  3. `ArchiveSubspaceIS/workflow/ORIGIN_GENESIS.md` (evolution arc from July 2026 conception through Nov–Dec 2026 policy-screening falsifications to Dec 29 zero-bias subspace IS inversion)

## Context & Key Preliminary Evidence Already Verified Before This Review
1. **Hard Contrast Establishing Why This Paradigm Succeeds**:
   - Policy-space archive screening (`B1` 48D semiconductor fab, `B2` 60D omnichannel fulfillment, `21.48M` DES replications) was decisively falsified: even with **`98.33%` exact bottleneck recall** on `B2`, hard-freezing non-selected controls lost **`-14.20%`** to full-dim BO and degraded **`+16.29%–26.95%`** under shift due to irreducible truncation bias.
   - Subspace importance sampling (`AS-DIS`) is **mathematically exact zero-bias** for ANY subspace $\hat{U}$ because complement dimensions cancel identically in $W(Z) = \phi_k(\hat{U}^\top Z) / q_{\hat{U}}(\hat{U}^\top Z)$.
2. **Verified Unconstructed & Non-Axis-Aligned Pre-Registration Diagnostics**:
   - **Official `PGLib-OPF` IEEE 118-Bus** (`118` buses, `99` demand buses, `186/186` official `rateA`, graph-distance spatial correlation, zero planted support, `max_abs_local_gradient == 0`): sample-weighted pooled $\bar{\Delta}_{\mathrm{SW}}$ recovered exact `auto k_hat = 3` dense eigenvectors (`L1/L2 = [6.97, 7.07, 7.83]`) and delivered **`4.34×`, `9.63×`, `17.79×` VRF** on unseen rare-event dispatch regimes (`p <= 0.01`) before control variates, while axis-aligned screening failed (`0.54×–0.93×`, pooled `0.92×`).
   - **Standard Unpermuted Kenneth French 49-Industry Long-Short Spreads** (`1999–2010` dev split, partial per-spread sign flip `[+1,-1,+1]`): Marchenko–Pastur recovered exact `k_hat = 3` (`90.9%` subspace energy vs `41.1%` axis-aligned), delivering **`5.04×–6.13×` VRF** (vs `1.09×` axis-aligned) BEFORE control variates, while our Binomial ModeGate (`h_min=2, n0=24`) achieved **`97.3%` abstention** (`MSE/MC = 0.936`) on strictly orthogonal adversarial sector rotation (vs `2.674` without gate).

## Specific Review Mandate for ChatGPT Web `6.3 Astra Pro` (Max)
Please respond in **English** with a ruthless *Operations Research* referee & methodologist stress-test covering:
1. **Theorems 1–4 Rigor & Edge Cases**: Check exact proof obligations and hidden traps in (a) cross-fitted $(W-1)$ CV & weighted Rockafellar–Uryasev $\mathrm{CVaR}_{0.99}$ concavity bias, (b) BBP phase transition / finite-sample eigengap when pooling heterogeneous archive tasks ($\bar{\Delta}_{\mathrm{SW}}$ vs $\bar{M}$ vs weighted/deflated covariance), (c) our **Defensive Leakage Floor** ($\mathrm{VRF} \le \alpha/(p_{\mathrm{leak}}/p)$), and (d) minimax negative-transfer safety under $B \in \{128, 256, 512\}$.
2. **Solving the ModeGate Dead-Antipode Dilution Trade-Off**: On IEEE-118, `rot_static` hit `9.63×–17.79×` while naive `rot_modegate` dropped to `6.99×–9.62×` because doubling `6` modes to `12` (`+modes ∪ -modes`) with flat `tau=0.50` gave ~35% weight to dead opposite-sign modes. Please evaluate our proposed **2-level hierarchical sign-group + mode gate** vs **≥2 alternative zero-bias Stage-1/Stage-2 gate designs** that preserve BOTH `>= 95%` adversarial abstention AND near-static VRF under partial or global sign flips!
3. **OR Referee Kill-Argument Check on Benchmarks & Baselines**: Check whether `PGLib-OPF IEEE 118-Bus` (dev) + `IEEE 300-Bus` (sealed confirmation) + `Unpermuted KF49` (`1999–2010` dev / `2018–2025` sealed) + `Rotated Supply-80`, compared against all 8 baselines (including `deo_murthy_ssis`, `cold_subspace_ce_is`, and a **white-box linear Stage-0 PTDF proxy baseline** on IEEE-118!), leaves ANY referee attack vector open.
4. **Structured Convergence Block**: End with explicit `P0`/`P1`/`P2` plan items, `new_direction_proposed`, `disagreement_status`, `goal_achieved: no`, and `verdict`.

# Round 1 — Independent OR Referee Stress-Test

**Verdict: REVISE_REQUIRED**

**Continue the research direction. Do not freeze the current mathematical blueprint or authorize sealed confirmation.**

I verified all three attachments against GitHub commit [0d858dafe877](https://github.com/erzhu419/KG_op/commit/0d858dafe877a11f078e932196024824cfcc16bc), independently checked the IEEE-118 input, derived counterexamples to the proposed theorems, and ran a separate six-mode Gaussian gate experiment.

The complete mathematical audit, replacement proofs, experimental specifications and reproducible calculations are available here.

The reported IEEE and KF49 performance remains author-reported because the reviewed commit does not contain the corresponding simulator and replay records. No sealed data were accessed.

---

# 1. Executive assessment

The inversion from policy-space screening to proposal-space importance sampling is scientifically sound. It removes the deterministic policy restriction that undermined the previous research direction.

However, **all four proposed theorems require material revision**.

| Dimension | Assessment |
| --- | --- |
| Fundamental research direction | **GO** |
| Preliminary empirical signal | Promising |
| Mathematical correctness as written | **FAIL** |
| Algorithmic novelty as currently positioned | Insufficiently differentiated |
| Benchmark credibility | Repairable |
| Baseline completeness | **FAIL** |
| Potential for *Operations Research* | Credible after restructuring |
| Phase 1 implementation | Conditional GO |
| Sealed confirmation | **HOLD** |

### Strongest referee kill-argument

> The manuscript combines established Gaussian subspace importance sampling, supervised dimension reduction, defensive mixtures and pilot-based adaptation. Its central unbiasedness argument establishes a standard change-of-measure identity, while its stronger claims concerning finite-sample safety, dimension recovery, tail-risk estimation and decision improvement remain unproved or false. The flagship power-system experiment may admit a substantially stronger analytical importance sampler than any included comparator. Consequently, the evidence does not yet establish that archive learning provides incremental value over existing statistical and structural methods.

This is the objection the research program should be designed to defeat.

---

# 2. Theorem-by-theorem mathematical audit

## T1 — Exact unbiasedness and defensive variance

**Disposition: retain T1(a,b), replace T1(c).**

The complement cancellation is correct. Conditional on the archive and independent pilot,

$$
W(Z)=\frac{\phi_k(\hat U^\top Z)}
{q_{\hat U}(\hat U^\top Z)}
$$

gives exact unbiasedness for any integrable fixed functional.

The cross-fitted probability estimator also remains unbiased with strictly independent evaluation folds.

### P0-01. The defensive variance bound is false

The proposed bound

$$
\operatorname{Var}(\hat p)
\le \frac1\alpha\operatorname{Var}_{MC}(\hat p)
$$

does not generally hold for ordinary IS.

The correct bound is

$$
\boxed{
\frac{\operatorname{Var}(\hat p)}
{\operatorname{Var}_{MC}(\hat p)}
\le
\frac{1/\alpha-p}{1-p}
}
$$

at equal final sample sizes.

I independently constructed a Gaussian counterexample using $\alpha=.1$, a shifted component $N(3,1)$, and the nominal leftmost 1% event.

| Quantity | Result |
| --- | --- |
| Proposed upper bound | 10.000 |
| Actual variance ratio | **10.09045** |

The stronger bound can be recovered for an oracle control coefficient. A fitted coefficient incurs an estimation cost.

### P0-02. Cross-fitting preserves unbiasedness but can increase variance

For two equal independent folds, define

$$
X=W1_E,\quad C=W-1,\quad
v=\operatorname{Var}(C),
$$

and $D=\hat\beta-\beta_*$, where $\beta_*$ is the population-optimal coefficient.

I obtain the exact decomposition

$$
\boxed{
\operatorname{Var}(\hat p_{\rm CF})
=
\frac{\operatorname{Var}(X-\beta_*C)}n
+\frac{vE[D^2]}n
+\frac{(E[D\bar C])^2}{2}
}
$$

where $\bar C$ comes from the same training fold as $D$.

The last two terms are nonnegative. This is a useful replacement theorem because it identifies the finite-budget cost of learning the control.

### P0-03. Weighted CVaR remains biased

For the weighted RU objective,

$$
\widehat F(\eta)=
\eta+\frac1{.01n}\sum_i W_i(L_i-\eta)_+,
$$

the relevant inequality is

$$
E\left[\min_\eta\widehat F(\eta)\right]
\le
\min_\eta E[\widehat F(\eta)].
$$

The objective is convex in $\eta$. Its optimized value is concave in the empirical measure, including for discrete loss distributions. [sites.math.washington.edu](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf?utm_source=chatgpt.com#page=1)

An $\eta$-independent mean-zero CV correction leaves this bias **exactly unchanged**.

For $L\sim\operatorname{Bernoulli}(.01)$, the true CVaR is 1. Exact binomial calculations give:

| Budget | Expected MC CVaR | Expected fallback CVaR |
| --- | --- | --- |
| 128 | 0.6456 | 0.6362 |
| 256 | 0.7478 | 0.7367 |
| 512 | 0.8256 | 0.8214 |

This is particularly relevant to blackout losses with large atoms at zero.

**Recommendation:** accompany probability unbiasedness with a separate finite-sample CVaR bias analysis. Use MSE as the primary tail-risk efficiency measure.

---

## T2 — Multi-task spectral recovery

**Disposition: replace the current consistency claim.**

### P0-04. IEEE-118's third eigenvector is statistically fragile

For the supplied diagnostics,

$$
d=99,\quad N_{\rm tail}=633,\quad c=.156398.
$$

The ideal Gaussian spiked-covariance model distinguishes the population BBP threshold from the observed sample bulk edge. [www3.stat.sinica.edu.tw](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A17n418.pdf?utm_source=chatgpt.com)

| Quantity | Value |
| --- | --- |
| Population excess-spike threshold $\sqrt c$ | 0.395472 |
| Sample MP excess edge | 0.947342 |
| Observed third eigenvalue | 0.956000 |
| Margin above edge | **0.008658** |
| Third–fourth eigengap | 0.043000 |

The third direction is extremely close to the nominal edge.

Moreover, for the approximation

$$
\lambda_j\approx\pi_j(r_j^2-1)
$$

with $r_j=3$, the ideal population separation threshold corresponds to

$$
\pi_j\approx4.94\%.
$$

**The minor mode capable of imposing your proposed 2× leakage ceiling is almost exactly at the illustrative spectral detectability boundary.**

That connection deserves substantially more theoretical attention.

### P0-05. The claimed invariance group is too broad

| Transformation | Validity |
| --- | --- |
| Common orthogonal rotation | Projector equivariance holds |
| Global task sign reversal | Population invariance holds |
| Finite-sample sign reversal | Requires appropriate coupling |
| Partial mode sign flips | No general invariance |
| Strictly increasing loss transformation | Requires consistent threshold and tie handling |
| Independent task-specific Cholesky changes | No general pooled invariance |

The last issue matters especially for cross-period KF49 transfer.

### Recommended spectral design

Retain sample-weighted pooling as M1. Compare it against:

1. Capped task-weighted pooling.
2. Independent-block squared-excess estimation.
3. Coverage-weighted spectral refinement using held-out archive tasks.

For M2, even Gaussian observations produce

$$
E[(S-I)^2]
=
(\Sigma-I)^2+
\frac{\operatorname{tr}(\Sigma)\Sigma+\Sigma^2}{n}.
$$

Consequently, squaring noisy empirical matrices introduces anisotropic bias.

The detailed report also develops a conditional weighted-Wishart rank test using eigenvalue interlacing that accommodates antithetic duplication and shared archive draws under an exact common-ridge assumption.

This is preferable to treating the nominal MP edge as an exact finite-sample recovery certificate.

---

## T3 — Defensive leakage and asymptotic efficiency

**Disposition: preserve the leakage insight, rewrite both claims.**

### P0-06. A rigorous leakage theorem is available

Write

$$
Q=\alpha P+(1-\alpha)R,
$$

and let $A\subset E$ satisfy

$$
P(A)=p\delta,\qquad R(A)\le\epsilon P(A).
$$

Define

$$
D=\alpha+(1-\alpha)\epsilon.
$$

Applying Cauchy–Schwarz independently to the covered and uncovered regions gives

$$
M_2\ge
\frac{p\delta}{D}+p^2(1-\delta)^2.
$$

For $D\le1/2$, this implies the exact equal-sample raw-IS ceiling

$$
\boxed{\mathrm{VRF}\le\frac{D}{\delta}}.
$$

Your original expression follows when $\epsilon=0$ within the proposed defensive-weight range.

For positive Gaussian components, exact zero residual density is generally impossible.

| $\alpha$ | Leakage fraction | Residual density allowance | VRF ceiling |
| --- | --- | --- | --- |
| .10 | 5% | 0 | 2.00× |
| .10 | 5% | .01 | 2.18× |
| .10 | 6% | 0 | 1.67× |

The revised theorem is valuable. It gives a measurable definition of leakage that can be evaluated on independent validation samples.

### P0-07. The current implementation cannot claim logarithmic efficiency

The fixed centroid cap $\|c_j\|\le3$ prevents the shifts from following increasingly remote dominating points.

Even the classical ideal Gaussian shift $N(b,1)$ for $Z>b$ satisfies

$$
\frac{M_2}{p^2}
\sim \sqrt{\frac{\pi}{2}}b.
$$

It achieves logarithmic efficiency while failing bounded relative error.

Separate the implementable fixed-budget algorithm from an idealized growing-shift asymptotic theorem.

---

# 3. The strongest new theoretical direction

I recommend making the following result the mathematical center of the paper.

## Projection error and proposal error decomposition

For a fixed archive subspace, define

$$
a(y)=P(E\mid Y=y),\qquad
s=E_{\phi_k}\sqrt{a(Y)}.
$$

The optimal unrestricted projected proposal is

$$
q_*(y)=\frac{\phi_k(y)\sqrt{a(y)}}s.
$$

The square-root proposal has prior art in stochastic importance sampling, particularly Choe, Byon and Chen (2015). [ebyon.engin.umich.edu](https://ebyon.engin.umich.edu/wp-content/uploads/sites/162/2015/08/2015.Technometrics.StocahstImportanceSampling.pdf?utm_source=chatgpt.com#page=5)

However, applying it to archive-subspace transfer yields a particularly useful decomposition:

$$
\boxed{
\operatorname{Var}_Q(W1_E)
=
\underbrace{s^2-p^2}_{\text{Residual projection error}}
+
\underbrace{s^2\chi^2(q_*\|q)}_{\text{Proposal mismatch}}
}
$$

This cleanly separates the two scientific problems.

- T2 determines how much useful information the archive captures.
- T3 determines how efficiently the proposal exploits that information.
- T4 determines whether the target pilot can recognize transferability.

For a Gaussian halfspace $u^\top Z>b$, writing $\rho=\|\hat U^\top u\|$, I obtain

$$
\boxed{
\lim_{b\to\infty}
\frac{\log M_2(q_*)}{b^2}
=
-\frac1{2-\rho^2}
}
$$

through a one-dimensional Laplace calculation.

| Projection alignment | Optimal second-moment exponent |
| --- | --- |
| 0 | −0.500 |
| 0.80 | −0.735 |
| 0.90 | −0.840 |
| 0.95 | −0.911 |
| 1.00 | −1.000 |

This explains precisely why fixed projection error can destroy asymptotic efficiency even when the likelihood ratio remains unbiased.

**This is a stronger research direction than making complement cancellation the headline theorem.**

---

# 4. Solving the ModeGate dilution problem

## 4.1 The current safety theorem fails at the upper end of the registered rarity range

The exact binomial model requires independent complements and

$$
P(E\mid Y)=p.
$$

Orthogonality of leading estimated eigenspaces alone is insufficient.

At $p=.02$, the registered $h_{\min}=2$ produces the following results.

| Budget | Pilot | False activation | Raw MSE upper bound |
| --- | --- | --- | --- |
| 128 | 16 | 3.99% | 1.561 |
| 256 | 24 | **8.26%** | **1.941** |
| 512 | 24 | **8.26%** | 1.845 |

Thus, the current gate cannot guarantee the requested 95% abstention throughout the registered range.

### Recommended correction

Use $h_{\min}=3$ for the declared $p\in[.003,.02]$ class.

| Budget | Abstention guarantee | Raw MSE upper | Clipped cross-fit MSE upper |
| --- | --- | --- | --- |
| 128 | 99.63% | 1.182 | 1.182 |
| 256 | 98.82% | 1.223 | 1.226 |
| 512 | 98.82% | 1.163 | 1.165 |

The last column uses my proposed modification of clipping the independently trained probability control coefficient to $[0,.01]$. Its finite-sample proof is included in the report.

These guarantees concern probability estimation under the exact null. They do not automatically extend to CVaR or N−2 outages.

A further implication is that under exact independence, the population raw MSE ratio must satisfy

$$
R\ge\frac{256}{232}=1.10345.
$$

The reported KF49 ratio of 0.936 is compatible with noisy empirical estimates. It cannot represent the population advantage under the claimed null model.

---

## 4.2 Dead antipodes explain only part of the efficiency loss

Let $a$ denote the aligned-task fallback probability and $V_{\rm on}$ the variance reduction conditional on activation.

Then

$$
\boxed{
V_{\rm total}
=
\frac{1-n_0/B}
{a+(1-a)/V_{\rm on}}
}
$$

exactly for conditionally unbiased probability estimators.

At $B=256$, retaining 80% of sign-matched static VRF requires the following, assuming activated proposals match static efficiency.

| Static VRF | Maximum aligned fallback |
| --- | --- |
| 9.63× | 1.539% |
| 17.79× | **0.791%** |

I constructed a separate Gaussian interval event matching $p=.0023$ and static VRF $17.79\times$.

With 12 probes per sign:

- $h=2$ produces **90.53% aligned fallback**.
- $h=3$ produces **98.63% aligned fallback**.

A two-world coupling argument further establishes that any binary-feedback gate using that fixed pilot and requiring 95% adversarial abstention has total VRF at most **1.803×** on this example.

Therefore, no sign-weighting rule can universally deliver both objectives without assumptions about pilot informativeness.

---

## 4.3 Three competing zero-bias gate designs

### G-A — Your proposed hierarchical sign-group gate

Retain as a mandatory challenger.

Activate sign groups using group hit evidence, then allocate smoothed weights within surviving groups.

Its primary vulnerability is a partial reversal affecting a low-probability minority mode. Missing that mode can eliminate an entire relevant sign group.

### G-B — Pairwise sign allocation

Preserve archive mass $b_j$ at the antipodal-pair level. Estimate orientation within each pair:

$$
u_j=.5+.45\operatorname{sign}(h_{j+}-h_{j-}),
$$

$$
\pi_{j+}=b_ju_j,\qquad
\pi_{j-}=b_j(1-u_j).
$$

This avoids spending scarce observations relearning every mode's total importance.

### G-C — Global/local sign model averaging

**Recommended primary challenger.**

Assign prior probability $1/2$ to a common global orientation and $1/2$ to independent per-mode orientations.

Compute posterior support for both models, then combine their sign probabilities using a small residual floor.

This permits strong global evidence to inform unobserved modes while allowing individual exceptions when the target supports them.

The computation scales linearly in the number of antipodal pairs.

### Critical improvement applicable to all three

**Separate the pilot distribution from the final estimation distribution.**

The discarded pilot can concentrate around archive failure medoids, use smaller variances or probe multiple radial distances.

The final proposal retains the defensive mixture and exact likelihood ratio.

This provides an additional degree of freedom for improving detection power without compromising final probability unbiasedness.

---

## 4.4 Independent numerical stress-test

I implemented a separate Gaussian six-mode experiment with:

- $B=256,\ n_0=24,\ p=.005$.
- Six active directions and twelve candidate antipodes.
- Zero, two or six sign reversals.
- Broad and focused pilots.
- Independent Gaussian complement shocks.
- 524,288 conditional-event evaluations per alignment/sign configuration.

The experiment supplies the true archive directions, deliberately isolating gate behavior. I use 80% static retention as a proposed definition of near-static efficiency.

### Results

| Alignment | Flipped modes | Static oracle | Hierarchical | Pairwise | Model averaging |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 0/6 | 34.61× | **31.26×** | 29.59× | 31.01× |
| 1.0 | 2/6 | 34.61× | 25.44× | 29.59× | **30.95×** |
| 1.0 | 6/6 | 34.61× | **31.26×** | 29.59× | 31.01× |
| 0.9 | 0/6 | 6.08× | 5.09× | 5.15× | **5.45×** |
| 0.9 | 2/6 | 6.08× | 4.21× | 5.15× | **5.22×** |
| 0.9 | 6/6 | 6.08× | 5.10× | 5.15× | **5.45×** |
| 0.7 | 2/6 | 1.00× | 0.71× | **0.83×** | 0.80× |

The most informative intervention was at alignment 0.9 with two flipped modes.

| Design | VRF |
| --- | --- |
| Broad pilot, flat pseudocounts, $h=2$ | 3.06× |
| Broad pilot, model averaging, $h=3$ | 2.62× |
| Focused pilot, hierarchical, $h=3$ | 4.21× |
| Focused pilot, pairwise, $h=3$ | 5.15× |
| Focused pilot, model averaging, $h=3$ | **5.22×** |

**Model averaging with focused probes retained approximately 86–90% of static efficiency under strong alignment.**

The weak-alignment experiment also demonstrates a failure regime. Even an accurate sign decision cannot compensate for an inadequate subspace.

These are independent synthetic findings. They do not establish corresponding IEEE or KF49 performance.

---

# 5. Benchmark and baseline kill-argument audit

## 5.1 IEEE-118 — Two independently verified vulnerabilities

### A. The physical-data claim is overstated

The pinned IEEE-118 input matches the declared SHA-256 checksum.

| Property | Verified |
| --- | --- |
| Buses | 118 |
| Positive-demand buses | 99 |
| Positive branch ratings | 186 |
| Generator records | 54 |
| Positive active-generation capacity | **19** |
| Synchronous condensers | 35 |

The file explicitly identifies statistical thermal-rating construction. The official PGLib report also classifies IEEE-118 under TL-Stat. [GitHub](https://github.com/power-grid-lib/pglib-opf/blob/master/pglib_opf_case118_ieee.m?utm_source=chatgpt.com)

Describe this as an official third-party benchmark with statistically constructed ratings. The cascade simulator, spatial shocks and operational policies remain researcher-designed.

### B. The spatial correlation matrix can be invalid

I reconstructed undirected shortest-path distances from the actual IEEE-118 input and computed the smallest eigenvalue of

$$
\Sigma_{ij}=\rho^{d_{\mathrm{graph}}(i,j)}.
$$

| $\rho$ | Minimum eigenvalue |
| --- | --- |
| 0.60 | 0.05484 |
| 0.70 | 0.00239 |
| 0.75 | **−0.01661** |
| 0.80 | **−0.03097** |

The zero crossing occurs near **0.705660**.

The plan does not disclose the diagnostic value of $\rho$. I therefore cannot determine whether the existing simulation encountered this problem.

Freeze the covariance construction and any PSD correction explicitly.

---

## 5.2 The most dangerous missing baseline

### P0-08. Conditional PTDF first-overload importance sampling

A linear PTDF mean-shift comparator is insufficient.

Owen, Maximov and Chertkov developed an importance sampler specifically for Gaussian unions of rare events in power-system reliability. [arxiv.org](https://arxiv.org/abs/1710.06965?utm_source=chatgpt.com)

Suppose initial balanced DC flows are affine:

$$
F=f_0+AZ.
$$

Represent every signed initial overload as a Gaussian halfspace $H_j$, and define

$$
S=\sum_jP(H_j),\qquad
N(z)=\sum_j1_{H_j}(z).
$$

Sample one trigger with probability $P(H_j)/S$, then sample a Gaussian conditional on that trigger.

If every downstream blackout requires one of these initiating events, the estimator becomes

$$
\hat p=\frac{S1_E}{N(Z)}.
$$

Its VRF satisfies

$$
\boxed{
V_{\rm trigger}\ge\frac{1-p}{S-p}
}
$$

under the support condition.

This produces a remarkably cheap preliminary falsification test for G2.

For IEEE target 3:

| Candidate | Reported VRF | Necessary $S$ to beat trigger sampler by 3× |
| --- | --- | --- |
| rot_static | 17.79× | ≥0.17055 |
| rot_modegate | 9.62× | ≥0.31343 |

**Compute $S$ before the full cluster sweep.**

If the support condition holds and $S$ falls below these thresholds, the current point performance cannot satisfy the proposed 3× dominance criterion against this comparator.

If blackouts can occur without the modeled triggers, use a defensive trigger mixture and withdraw this particular performance bound.

This is the single most consequential benchmark recommendation in my review.

---

## 5.3 Baseline fidelity

| Baseline | Required action |
| --- | --- |
| crude_mc | Retain full-budget comparator |
| cold_full_ce_is | Regularize covariance and specify zero-hit fallback |
| cold_subspace_ce_is | Distinguish actual iCEred from derivative-free adaptations |
| deo_murthy_ssis | Implement exact componentwise transformation and Jacobian |
| naive_warm_is | Add a competitive archive-adaptive variant |
| zerosim_proxy_best_is | Add conditional PTDF trigger sampling |
| axis_aligned_archive_dis | Match rank, modes, controls and tuning budgets |
| unimodal_archive_dis | Distinguish one Gaussian from one antipodal pair |

Deo–Murthy SSIS uses componentwise scaling and a change-of-variables Jacobian. Characterizing it as simple isotropic radial inflation risks creating a straw-man baseline. [arxiv.org](https://arxiv.org/pdf/2102.07060?utm_source=chatgpt.com)

Similarly, Uribe et al.'s iCEred explicitly uses gradients of smoothed failure indicators. [arxiv.org](https://arxiv.org/pdf/2006.05496?utm_source=chatgpt.com)

Gradient-free projected CE and optimal extreme-eigenvalue projection methods already exist. They materially weaken a novelty claim centered solely on spectral dimension reduction. [sciencedirect.com](https://www.sciencedirect.com/science/article/am/pii/S0951832021005019?utm_source=chatgpt.com#page=1)

Add a matched-information archive competitor using historical projected CE and the same defensive and pilot resources.

---

# 6. Pre-registration integrity issues

Several discrepancies should be corrected before implementation.

| Issue | Severity |
| --- | --- |
| Plan specifies sample-weighted pooling, roadmap specifies equal-task pooling | P0 |
| Plan specifies independent 16/24 probes, roadmap specifies 16 antithetic probes | P0 |
| Four theorems in plan, three in roadmap | P1 |
| Eight baselines in plan, six in roadmap implementation milestone | P1 |
| Registered $p\in[.003,.02]$, several diagnostics outside this range | P0 |
| Maximum 30 antipodal components with only 16–24 pilot calls | P0 |
| No defined 99D-to-191D cross-grid transfer mechanism | P0 |
| R&S budget per policy versus total budget unresolved | P0 |

### The reported rare-event subset also requires correction

All four IEEE targets satisfying $p\le.01$ are:

| Target | Probability | Axis-aligned | Static | ModeGate |
| --- | --- | --- | --- | --- |
| 3 | .0023 | 2.82× | 17.79× | 9.62× |
| 2 | .0048 | 0.93× | 9.63× | 6.99× |
| 4 | .0091 | 0.79× | 4.34× | 2.05× |
| **0** | **.0042** | **0.54×** | **1.41×** | **1.05×** |

The stated rare-event range of 4.34–17.79× excludes target 0. The stated axis-aligned upper bound of 0.93× excludes target 3.

Both should be corrected proactively.

### Current promotion status

| Gate | Round 1 assessment |
| --- | --- |
| G1 — Unbiasedness | Probability identity supported, CVaR unresolved |
| G2 — Dominance | **Existing pooled IEEE results below threshold** |
| G3 — Rotation | Promising, controlled comparison pending |
| G4 — Decision improvement | Unestablished |
| G5 — Safety | Current theorem insufficient |

Forty replays are also inadequate for a strong empirical safety certificate. Even 40 successful abstentions out of 40 produce a one-sided 95% exact lower bound of only 92.78%.

The reported 292/300 does yield a single-cell one-sided lower bound of approximately 95.24%.

---

# 7. Recommended Phase 1 research strategy

I would preserve the research direction while changing the implementation order.

| Priority | Experiment | Decision |
| --- | --- | --- |
| 1 | Analytical PTDF trigger bound | Determine whether G2 remains attainable |
| 2 | Original versus focused pilot factorial | Identify the source of gate degradation |
| 3 | Hierarchy versus pairwise versus model averaging | Establish partial-flip robustness |
| 4 | SW versus capped pooling versus corrected squared pooling | Establish spectral reliability |
| 5 | Rank, principal angle and leakage response curves | Connect theory with performance |
| 6 | Strong archive and domain-specific competitors | Establish incremental contribution |
| 7 | Full paired development sweep | Apply frozen promotion criteria |

The original five gates should remain visible. Any amended criteria should receive a separate version and justification before further experiments.

My preferred working title is:

> **When Should a Simulation Archive Guide Rare-Event Sampling? Projection Error and Transfer Tests under Small Budgets**

This positioning gives the paper a coherent statistical contribution, an operational decision problem and a falsifiable central claim.

---

# 8. Structured convergence block

YAML

`round: 1
reviewed_commit: 0d858dafe877a11f078e932196024824cfcc16bc

P0:
  - Correct the raw defensive variance bound.
  - Separate probability unbiasedness from fitted CVaR bias.
  - Replace the MP rank-consistency theorem.
  - Quantify leakage through relative proposal density.
  - Separate capped implementation from asymptotic efficiency.
  - Replace minimax claims with calibrated null-class guarantees.
  - Implement the conditional PTDF trigger comparator.
  - Reconcile registration conflicts and incomplete evidence ranges.
  - Define cross-grid transfer and total policy budget accounting.

P1:
  - Compare focused and broad pilot distributions.
  - Evaluate hierarchical, pairwise and model-averaged sign gates.
  - Compare SW, capped pooling and corrected squared-excess pooling.
  - Add matched-information archive and projected CE competitors.
  - Validate grid physics and covariance positive definiteness.
  - Power the safety and paired decision experiments adequately.

P2:
  - Report archive amortization and runtime.
  - Include near-tie policy sensitivity.
  - Report empirical leakage and projection-error curves.
  - Refine the manuscript title and novelty positioning.

new_direction_proposed: yes
new_direction:
  - Projection-error and proposal-mismatch decomposition.
  - Finite-budget transfer detection and power limitations.
  - Focused pilot with global-local sign model averaging.

disagreement_status: OPEN
research_direction: CONTINUE
phase_1_build: CONDITIONAL_GO
full_dev_sweep: HOLD_PENDING_P0
sealed_confirmation: HOLD
goal_achieved: no
verdict: REVISE_REQUIRED`

ArchiveSubspaceIS_R1_Review.mdArchiveSubspaceIS_R1_checks.py

ChatGPT 可能会出错。请核查重要信息。
