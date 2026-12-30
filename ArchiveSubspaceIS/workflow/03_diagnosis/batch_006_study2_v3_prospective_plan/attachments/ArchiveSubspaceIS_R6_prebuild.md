# ArchiveSubspaceIS · Round 6 pre-build ruling

**Revise the design before implementation. Proceed with one prospective study after the P0 amendments below are locked.** This is design approval conditional on corrections. It gives no clearance for live data access or execution.

I reviewed the [blueprint at 10cc1013](https://github.com/erzhu419/KG_op/blob/10cc1013763ccf0311aaa0f68ad0dd709f6bf57c/ArchiveSubspaceIS/workflow/03_diagnosis/batch_006_study2_v3_prospective_plan/01_handoff.md), whose Git blob matches the supplied attachment, the [exploratory geometry record](https://github.com/erzhu419/KG_op/blob/10cc1013763ccf0311aaa0f68ad0dd709f6bf57c/ArchiveSubspaceIS/workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/07_exploratory_archive_geometry_table.md), and the relevant frozen implementation. The [release-to-HEAD comparison](https://github.com/erzhu419/KG_op/compare/14ac04dc8908cfb9348d144880ae72bc534d6a69...10cc1013763ccf0311aaa0f68ad0dd709f6bf57c) contains workflow changes only. No case200 file, Study 1 simulation bank, or historical returns were opened. No simulations, project edits or study implementation were performed. The numerical examples below are analytic calculations.

## P0 amendments in order

1. **Protect the original source digest.** Move the complete new package to `ArchiveSubspaceIS/study2/`, including its own `src/`, tests, scripts, registry, manifests and outputs. The [old source enumeration](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py#L182-L189) recursively hashes Python files under `ArchiveSubspaceIS/src/`. Even purely additive files at the proposed paths change its recomputed digest. Pin imported Study 1 code read-only, including all transitive dependencies used by v3, and test both original digests. No Study 1 data or release loaders as a route into Study 2.
2. **Separate calibration, archive fitting, validation, and sealed targets.** Score the geometry and objective rules as archive surrogates. Compare the actual deployed algorithms prospectively. Report how many genuinely independent archive decisions were made.
3. **Keep the weighted slope cap with a new proof.** Replace every use of the old 0.01 variance factor in v3. Distinguish probability theory from the loss-law-specific fitted-CVaR certificate.
4. **Guarantee policy coverage.** Verify nested OPF expansions, or explicitly evaluate every policy on every scenario in the new adapter. Confirm support for every estimator and every policy.
5. **Construct a true null at the angle endpoint.** Use the augmented rotation below, or downgrade a square rotation to empirical stress only.
6. **Freeze inferential units, estimands and fallback paths.** Make near-best selection and objective performance binding. Present arm rankings, selected mixing weights and ungated collapses as diagnostics.

## 1. B2 · Score the archive without mistaking it for the deployment law

### Primary proposal

Use `q_sym_sqrt` for the primary selector. Fix the archive-selected pair masses proportional to $\sqrt{b_j}$ with half on each sign. This differs from the frozen `as_dis_sym0_nopilot`, which uses $b_j$. Use the same LOAO exclusions, splits, mode settings and nominal rows for both representations. No shared nominal innovations across archive tasks. If archived shocks were shared, exclude all shared draw groups from training or generate independent archives prospectively. Fit every transform, statistic, rank and mode using only the training tasks.

A signed proposal estimated on the opposite half is a legitimate conditional alternative. It targets a different sign learner. Two thousand nominal observations do not reproduce 16 or 24 focused probes. Neither archive candidate is generally unbiased for deployment risk. For a random deployed proposal $q_\Pi$, average its likelihood ratios over histories when histories exist. Jensen gives $\mathbb E_\Pi[1/q_\Pi]\ge1/\mathbb E_\Pi[q_\Pi]$ pointwise, and the mean density need not be the symmetric density.

Do not reconstruct focused pilot histories by reweighting nominal rows. For a single $N(c,s^2I_k)$ probe against $N(0,I_k)$, the nominal second moment of the probe density ratio is
$$
[s^2(2-s^2)]^{-k/2}\exp\{\|c\|^2/(2-s^2)\}.
$$
At $\|c\|=4$, $s=.35$, this is about 45,548 for $k=3$ and 1.80 million for $k=8$. This calculation concerns emulation of the **pilot**, not the bounded defensive integration weights. If real offline pilot histories are indispensable, register a separate archive-only call budget on every held-out archive task and candidate. My preferred design stays with stored nominal draws.

### Finite-sample score

Keep antithetic pairs intact. In each direction use 1,024 independent pairs for training the threshold or surrogate slope and 1,024 pairs for evaluation. For the hinge let $g=(L-\hat\eta)_+$ and $b=0$. For probability use $g=1_E$ and a slope $b$ frozen using the training half only, based on $\widehat{\mathbb E}_P[(W-1)1_E]/(\widehat{\mathbb E}_P W-1)$ clipped as proposed. If that denominator is nonpositive or effectively zero, set $b=0$ under a fixed numerical rule. For $\alpha=1$ always use zero slope.

Let $h_i=g_i-b$ and $z_j$ be the average of $h_i$ in evaluation pair $j$. With $G$ evaluation pairs set
$$
D=\frac{(\sum_j z_j)^2-\sum_j z_j^2}{G(G-1)},\qquad
N_Q=\overline{Wh^2}-D,\qquad N_P=\overline{h^2}-D.
$$
The bars average **individual row squares**, never squared pair averages. Independent pairs give $\mathbb E[D]=(\mathbb E_P h)^2$. Thus the two components estimate the correct fixed-threshold or fixed-slope variances conditionally. The ratios and selected minimum can still be biased. Use
$$
\widehat R_t=\frac{B}{B-n_0}\frac{N_{Q,12}+N_{Q,21}}{N_{P,12}+N_{P,21}}
$$
before equal-task aggregation. Treat the two split directions as dependent. This is a fixed-hinge score, not finite-sample fitted RU MSE. For probability it omits slope-training risk and pilot proposal variability. For $\alpha=1$ decided **offline**, take $B$ nominal draws with score exactly 1. For nominal fallback **after** a pilot, retain the overhead $B/(B-n_0)$ for fixed-integrand scores. The actual fitted RU MSE ratio on fallback is $M_{B-n_0}/M_B$.

Each evaluation half has only about 20 nominal observations above a continuous population 99th percentile. Bounded $W$ does not bound $Wg^2$ for unbounded $g$. Finite fourth moments suffice for finite variance of the weighted second-moment estimate at a fixed threshold. The random denominator of a ratio needs separate control. Log the number of contributing pairs, largest pair contribution, $(\sum_j d_j)^2/\sum_j d_j^2$ for pair contributions $d_j=\sum_{i\in j}W_i h_i^2$, and paired score differences. Treat the effective count as a diagnostic. Do not trim, winsorize or drop candidate-specific tasks.

**Suggested deterministic failure policy.** Require a finite, positive pooled nominal denominator and nonnegative finite variance estimates. Recompute numerical issues through a fixed stable arithmetic path. Require all 12 matched tasks for a switch. On an unresolved hinge comparison default the basis to R and mark selection unsupported. On an unresolved probability screen choose full-budget MC for that objective. Exclude incomputable joint grid candidates, retaining MC. Report every such fallback. An invalid comparison cannot count as successful validation of the selector. Rank zero is a defined nominal branch. Match its cost in both proxy and deployment.

Retain the 0.90 ratio and at least 7 of 12 wins for switching to A. This is a prespecified asymmetric switching margin favoring the incumbent. It has no statistical significance interpretation and need not favor the simpler model. The common $B/(B-n_0)$ multiplier cancels in a like-for-like R/A comparison. The selector is per **archive/regime**, not per unseen task. Refit the two frozen candidates once on the full archive with common, preassigned seeds. The selector must reproduce its chosen arm exactly for identical options and random streams.

**Free sign sensitivity.** For fixed $\alpha$, threshold and coefficient, the active density is affine in each sign fraction $u_j\in[.01,.99]$ under [G_C_sqrt](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/gates_and_estimators.py#L166-L217). The empirical weighted second moment is convex in the sign vector. Its maximum over that box occurs at a vertex. With at most six pairs, enumerate at most 64 vertices and include abstention separately. This is a sensitivity envelope for that fixed empirical integrand. It does not bound future tasks, fitted slopes that change with the signs, or fitted RU risk. Keep it out of the primary decision.

## 2. B1 · A replacement probability certificate and a genuine joint decision

### Keep the weighted cap, change the justification

Condition on the archive and the pilot history, including the active mixture. Integrate using two independent IID halves of equal size $\ell=(B-n_0)/2$. Put $X=W1_E$, $V=W-1$, $v=\mathrm{Var}_Q(V)$, $t=\mathrm{Var}_Q(X)$, and $c=\mathrm{Cov}_Q(X,V)=p(m-1)$ with $m=\mathbb E_P[W\mid E]$. Use the within-training-half ridge slope clipped to $[0,\min(1,\bar X)]$. Let $b$ denote that random slope and $\gamma=\mathbb E b$. Each half applies only the other half's slope. Set $b=0$ for constant weights, keep unnormalized weights, and do not clip the final estimate.

Conditional unbiasedness follows from $\mathbb E_Q V=0$ and opposite-fold independence. This full-support argument does not apply to a proposal restricted to a trigger union. In particular a single weight-10 hit in a training half of 56 permits a cap of 0.1786. The old pointwise slope bound fails. An unweighted hit fraction estimates $Q(E)$, which can be quite different from $p$. No replacement cap is needed.

**Exact finite-sample identity.** With $n=2\ell$ and $\bar V$ from the same training half as $b$,
$$
n\,\mathrm{Var}(\hat p_{\rm cv}\mid\Pi)
=t-2\gamma c+v\mathbb E b^2+\ell\,\mathrm{Cov}(b,\bar V)^2
=\mathrm{Var}(X-\gamma V)+v\,\mathrm{Var}(b)+\ell\,\mathrm{Cov}(b,\bar V)^2 .
$$
To verify it, write the estimator as the average of $\bar X_1-b_2\bar V_1$ and $\bar X_2-b_1\bar V_2$. Each term has variance $(t-2\gamma c+v\mathbb E b^2)/\ell$. The covariance between the two terms equals $\mathrm{Cov}(b,\bar V)^2$ by independent halves. Ordinary fixed-slope variance misses both fitting penalties. Optimal fixed slope is $c/v$ for $v>0$. If $m<1$, even the optimal nonnegative fixed slope is zero. A large $p$ does not specify the optimal slope.

**Exact-null bound.** Suppose the event is independent of the sampled coordinates, each pilot uses a fresh nominal complement, and there is no pilot reuse in integration. Conditional on activation, $1_E$ is independent of $W$, so $t=p(1+v-p)$ and $c=pv$. The cap ensures $0\le b\le\bar X$, hence $\mathbb E b^2\le p^2+t/\ell$. Cauchy–Schwarz gives $\ell\mathrm{Cov}(b,\bar V)^2\le v\mathrm{Var}(b)$. Drop the nonpositive term $-2\gamma pv$ to obtain
$$
\frac{n\,\mathrm{Var}(\hat p_{\rm cv}\mid\Pi)}{p(1-p)}
\le F(p,\ell,v)
=1+\frac{v}{1-p}\left(1+2p+\frac{2(1+v-p)}{\ell}\right).
$$
Use $v\le v_{\max}=1/\alpha-1$ for every active history. With $a=\Pr\{\mathrm{Bin}(n_0,p)\ge h\}$, unconditional relative MSE is at most
$$
R_{\rm cv}\le \frac Bn [1+a\{F(p,\ell,v_{\max})-1\}].
$$
Use $1+v_{\max}/(1-p)$ for the raw active factor. For rank zero use the actual fallback branch. With the original schedule $(3,4,4)$, $p\le.02$, $\ell\ge56$ and $\alpha\ge.10$, $F\le13.825$. The union bound $a\le {n_0\choose h}p^h\le.00448$ gives **$R_{\rm cv}<1.209$**. This is a new probability bound under the stated structural null assumptions. It does not require an assumption of a small realized slope.

| Budget | Original $h$ | CV upper bound at $.02$ | CV upper bound at $.035$ | CV upper bound at $.035$ with $h=4$ |
|---:|---:|---:|---:|---:|
| 128 | 3 | 1.197 | 1.403 | 1.173 |
| 256 | 4 | 1.119 | 1.220 | 1.220 |
| 512 | 4 | 1.063 | 1.152 | 1.152 |

Values round upward using exact binomial tails and $\alpha=.10$. A bound above 1.25 is a failure to certify. The rate on an archive does not imply a bound on every target. **My recommendation is to retain the original schedule for the frozen comparison and named controls.** If extending the probability guarantee through $.035$ is a central claim, prespecify $h=4$ at all three budgets for v3 and apply identical pilot rules to its matched ablations. The primary 256 comparisons are unaffected. Choose before any Study 2 outputs. This extension gives no general RU guarantee.

### What carries over to fitted CVaR

The [frozen certificate](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/safety_certificates.py#L285-L339) is limited to particular loss laws. Preserve named synthetic null laws as controls if desired, generated anew without historical data. Construct a common independent complement to the union of the compared fitted bases. Require independence of the **entire loss**, not only its trigger. Reuse a law's bound only if its distribution and estimator assumptions are identical. Otherwise derive new nominal fitted-RU risks $M_B,M_n$ and active bound $A$ with controlled errors, or label the check empirical. The existing form $[(1-a)M_n+aA]/M_B$ has no direct $\alpha$ improvement. Larger $\alpha$ improves the maximum weight, not the unbiasedness theorem or necessarily the RU certificate.

The [stratified verifier](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/safety_certificates.py#L371-L470) uses the old estimator and old unsampled-stratum factor. In the new package replace both. Retain exact references, active-history sampling, unsampled mass, error accounting, abstention CP checks and common-noise invariance. Offline selection is valid conditionally on the archive, but does not make an arbitrary new target a null.

### Decision rules at a common budget

- **Separate requests.** For a frequency-only request, route to full-$B$ MC unless the prespecified archive score is strictly below 1. For severity-only use `v3_auto`. They are two service modes. If both are run independently the combined cost is $2B$. Do not compare that pair with a one-budget joint estimate.
- **One joint request.** Include full-$B$ MC as the $(1,1)$ risk option with no pilot. Among grid points with finite $\overline R_{p,\mathrm{cv}}\le1.15$, minimize $\overline R_{\rm hinge}$, breaking exact ties toward larger $\alpha$. Fix the basis first, then the mixing weight for each budget. Use a single pilot and a single set of integration rows for both estimates. Neither the probability nor severity score is guaranteed monotone in $\alpha$. For fixed coefficient and integrand, the second moment is convex in $\alpha$, which does not identify its minimum.
- **Meaning of 1.15.** This is an archive screening margin. For a common target independent of the sampled coordinates, $p=.30$, $B=256$, activation probability is .9576. Take one allowed rank-one pair at the [integration radius cap](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/subspace.py#L318-L338) of 3, standard deviation 1.15 and $\alpha=.75$. For $D=\{|Y|\le2\}$, $P(D)=.95450$ and either tilted sign gives $.19226$, so $Q_\Pi(D)=.76394$ for every active sign split. By conditioning $W$ on $1_D$, $v\ge(P(D)-Q_\Pi(D))^2/[Q_\Pi(D)(1-Q_\Pi(D))]=.20136\ldots$. At this null the oracle slope $p$ minimizes the conditional variance, giving factor $1+v$ before pilot overhead. Even that oracle therefore has relative MSE **at least** $(256/232)(1+.9576\times.20136)>1.316$. The larger 1.456 value obtained by substituting $v=1/3$ is only a limiting calculation for arbitrarily separated tilts. The finite-radius example suffices to reject any unconditional safety inference from the archive screen. The rare-domain choice of .10 is a prediction, not a theorem.

Retain a paired raw, old-cap and adaptive-cap comparison on the exact same stored integration rows. Record the chosen density, slope by fold, frequency of zero slopes, per-objective losses, fallback stage and actual simulation ledger.

## 3. Domain 2A · Calibrate a regime, preserve blind targets

**Sequence.** Freeze a separate calibration design before opening the grid. Use calibration operating days and shocks disjoint from the 12 LOAO archive days, final target days, oracle banks and all pilot/integration streams. If retaining exactly 12 archive tasks for the selector, add the calibration days to a separate ledger. Tuning $\sigma$ on all 12 and subsequently calling each task held out creates an indirect path from its losses to the other tasks' training distribution. A different acceptable design nests all calibration inside each training fold but requires more archived material. Use independent streams across tasks. Pair rare and common days deliberately if desired and carry those pairs through inference.

**When bisection works.** For fixed day, fixed day-ahead dispatch, affine load $d_0+\sigma\Delta$, fixed generator bounds, ratings and threshold, the zero-loss set is the projection of a convex feasibility set in demand and dispatch. It contains $d_0$ if the base dispatch is feasible. Its intersection with each outward ray is an interval starting at zero. Therefore positive loss is nondecreasing along that ray. Reuse identical nominal shocks over the $\sigma$ grid. This proof does not extend automatically to componentwise load clipping, volatility-dependent policy or cost changes, redrawn shocks, or day rejection depending on $\sigma$.

Predefine the economically acceptable volatility bracket, endpoint checks, maximum iterations, tolerance and handling of negative loads and solver ambiguity. Use the same policy-zero, premium-free event for calibration and estimation. For a concrete rule, find the smallest bracketed $\sigma$ with pooled equal-day empirical rate at least the lower band endpoint, then require the result to be inside the band. A jump over the band, nonmonotonicity beyond numerical tolerance or unreachable band is a recorded design failure. Never switch grids or tune against actual target rates. Report calibration and separately realized archive and target rates with uncertainty. Apply a corresponding rule to 2B or remove its assumed rare-rate band.

**Policy separation.** Fix six economically defensible actions in advance. If selecting a menu, lock the finite candidates, deterministic tie rule and independent calibration audit before access. Use common shocks across policies, simultaneous paired uncertainty for all policy differences, predeclared units for the 2% tolerance and a positive scale floor. Require evidence of distinct best actions across calibration days as well as meaningful gaps. A constant winning action or obvious pointwise dominance is uninformative. Preserve close and reversed targets. Report exact and tolerance-based PCS, regret, gap distribution, and a zero-target-call policy selected by archive-average risk.

**Critical implementation check.** The inherited [OPF evaluation path](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/ieee_corrective_opf.py#L414-L440) computes other policies only when policy zero has positive blackout loss. This requires every policy to expand the base feasible region. Regional reserve reallocation can shrink a component. Then even MC and reference policy values can be wrong. Unless nesting is guaranteed, evaluate all policies on all shocks and derive a union covering all policies or use full-support defensive OMC. Account for fixed premiums separately where required. Test a deterministic shock with zero base loss and strictly positive loss under another policy.

The [old case loader](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py#L615-L636) has an explicit asset allowlist. Use a new isolated loader with preregistered provenance, source hash verification, formats, eligibility, connectivity, reference bus, generator and rating checks. Do not assume compatibility with this unopened case. Freeze an N-2 selection and infeasibility policy using topology only. A single selected outage supports a conditional claim. The [last scaled solver attempt](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py#L757-L841) permits $10^{-6}$ relative checks. Specify day-ahead and corrective retry chains, original-unit residuals, primal/dual checks and tight adjudication of threshold-straddling cases. Log every fallback and stop on unresolved classifications. Never recode solver failure as zero loss, positive loss or a dropped draw.

## 4. 2B and 2C · New recourse design and controlled loss of information

### Supply-120-NL

This is a new designed simulation family. The grid is a new case within an existing domain. The angle sweep is a controlled intervention on the supply family. These are three regimes in two application families plus a mechanism experiment. Do not call them three independent external replications.

- Use nondecreasing slopes and an epigraph of affine pieces for a convex piecewise-linear emergency surcharge. A true quadratic surcharge gives a QP if optimized inside recourse. A convex quadratic applied after the LP must be described as a different decision model.
- Freeze the shock map, covariance construction, demand/capacity nonnegativity, full recourse through priced emergency or shortage variables, objective units, policy timing and threshold. Define a genuine zero-loss region, e.g. $L=(C_{\rm recourse}-c_0)_+$ with $c_0$ set on independent calibration tasks. Ordinary strictly positive costs would make $P(L>0)=1$. Keep premiums out of the event.
- Use independently generated network/environment blocks if claiming that LOAO adapts across networks. A coast reversal must change target exposure while leaving the fitted archive fixed. Freeze support checks, budget, calibration and shift definitions before generating the live network.
- Say that no tractable exact trigger is supplied to the black-box methods. LP duals or network cuts may yield useful structural proxies. Retain a defensive nominal-cut or capacity-shortfall proxy in a separate information class if inputs permit. Include a coordinate-basis projected CE and a simple archive convex mixture of R and A with fixed 50/50 mass and full mixture denominator. A cheap fixed hedge is a direct rival to hard selection. Share a single fixed pilot allocation or use a fully specified no-pilot symmetric mixture. Add antithetic MC and the archive-only policy baseline. Keep both frozen symmetric and static samplers. Never grant proxy methods free target evaluations.

### Why the original square rotation is insufficient

For orthonormal $U,V$ with $U^\top V=0$, the square rotation
$$
Q_\theta=I+(\cos\theta-1)(UU^\top+VV^\top)+\sin\theta(VU^\top-UV^\top)
$$
satisfies $U^\top Q_\theta U=\cos\theta I$. Under nominal Gaussian inputs, $L(Q_\theta^\top Z)$ has the original distribution. This rotates a specified frame exactly. If the original loss also depends on $V$ or the actual active basis differs from $U$, a 90° rotation need not remove dependence on $U$. For example, $L(Z)=\|Z\|^2$ is unchanged by every square rotation and continues to depend on any nonzero $U$.

### Recommended replacement with exact endpoints

Let $S$ be an orthonormal basis of the union of the fitted R and A spaces and any additional archive frames claimed to be null. Fix it before target outcomes. Write $r=\dim S$, $\rho=\cos\theta$. Introduce independent $\xi\sim N(0,I_r)$ per shock and pass to the unchanged 120-input simulator
$$
X_\theta=(I-SS^\top)Z+S\{\rho S^\top Z+\sqrt{1-\rho^2}\,\xi\}.
$$
This is the first 120 coordinates of a rotation in $O(120+r)$, not $O(120)$. It costs no additional simulator calls. Use the same transformation for all shocks, objective components, pilots and policies in the controlled experiment. Each method tilts $Z$ in its original space and computes weights on that original input. Keep $\xi$ nominal. For fair method comparisons use the same nominal auxiliary innovations within paired streams. Independently seed pilots and integration rows.

Under the nominal law $X_\theta$ is standard Gaussian at every angle. At zero it equals $Z$. At 90° it is independent of $S^\top Z$ even under proposals tilting only that frame. Set the endpoints exactly in arithmetic. Consequently $H$ has the required binomial law at 90° for these methods with independent complements. Do not extend that assertion to an arbitrary full-space comparator. Use the same base tasks across angles and share the nominal reference law, including policy costs. Avoid creating an apparent angle effect by changing random task features or oracle error. The endpoint is a structural null for the sampled channel. The new LP's RU risk still needs its own certification or empirical test.

### A theorem that can anchor Study 2

For a fixed integrand $g$ and sampled channel $Y=S^\top Z$, write $a_\rho(y)=\mathbb E[g(X_\theta)^2\mid Y=y]$ under the nominal law. Define the Gaussian averaging operator $T_u f(y)=\mathbb E f(uy+\sqrt{1-u^2}\xi)$. Then $a_\rho=T_\rho a_1$. For $0\le\rho_2\le\rho_1$ and $\rho_1>0$, $a_{\rho_2}=T_{\rho_2/\rho_1}a_{\rho_1}$. Jensen and preservation of Gaussian measure give
$$
J_{\rho_2}=\mathbb E\sqrt{a_{\rho_2}}\ge\mathbb E\sqrt{a_{\rho_1}}=J_{\rho_1}.
$$
Thus the Round 5 best projected variance $J_\rho^2-\mu^2$ increases weakly toward nominal variance as the angle grows. For the defensive version let $s=q/\phi\ge\alpha$, $\mathbb E s=1$ and $T=T_{\rho_2/\rho_1}$. Gaussian reversibility follows from exchangeability of a correlated Gaussian pair. Hence
$$
\mathbb E[a_{\rho_2}/s]=\mathbb E[a_{\rho_1}T(1/s)]
\ge\mathbb E[a_{\rho_1}/(Ts)]
\ge\inf_{u\ge\alpha,\ \mathbb E u=1}\mathbb E[a_{\rho_1}/u].
$$
Taking the infimum over $s$ proves the same monotonicity for the defensive optimum. The argument applies to each fixed subframe of $S$ by integrating out the others. It does **not** imply monotonicity of a learned gate, the fitted RU minimum, the finite-budget VRF or the AUC. A measured curve for the learned procedure is a test of operational behavior, not a direct measurement of the oracle. The intervention controls information in the sampled channels without assuming knowledge of a true LP active subspace.

## 5. Proposed binding scorecard and implementation release

These are prospective recommendations. Supersede the draft explicitly, retain a dated change log, and freeze the final rules before opening any live case or generating the live network. Do not amend the failed Study 1 scorecards. The following version makes the scientific proof obligations explicit.

### Inference contract

- Use $B=256$ for primary performance comparisons. Retain all three budgets for integrity, exact controls, safety and mandatory performance reporting. Define $V_c=[\sum_t w_t\,\mathrm{MSE}_{ct}/\mathrm{MSE}_{MC,t}]^{-1}$ with equal task weights within a regime. Aggregate with weights $(1/4,1/4,1/2)$ for 2A-Rare, 2A-Common and 2B if the estimand is two equally weighted application families. Resample each reported functional directly with common reference draws. A ratio of two harmonic VRFs differs from harmonic pairwise relative efficiency.
- Freeze independent archive blocks if making a claim about the selector over archives. With one archive per regime, there are at most three selection decisions. Hundreds of target replays cannot establish consistency across archives. If new archives are unaffordable, explicitly limit inference to the fitted archives. For power planning use disjoint rehearsal fixtures and fixed synthetic effect scenarios, never live outcomes. State the minimum informative sample size and the anticipated interval width in the registration.
- Pair arms by task and replay, carry paired operating days and angle panels together, resample independent archive blocks first where available, and propagate finite reference-bank uncertainty using shared resampled blocks for all arms and policies. For a prespecified fixed panel, hold tasks fixed and label inference conditional. Use independent high-accuracy reference banks, monitor reference uncertainty against the smallest method MSE and policy gaps, and freeze the bank size or a blinded precision rule before the run. Bootstrap intervals with few clusters are approximate. Do not treat 12 overlapping LOAO fits as independent validation trials.
- Define zero, missing and degenerate cases before release. An undefined reference denominator, missing required class, unresolved calibration or invalid solver result precludes the corresponding positive claim. No task deletion. A package claim requiring all component tests is an intersection–union claim. Test each required directional component at one-sided .05 with valid inference for that component. For individual discoveries across a family report Holm-adjusted tests or simultaneous bounds. Keep ranks and diagnostic contrasts descriptive.

### S2-1 · Integrity

Enumerate the family of all primary probability outputs, routes, regimes and budgets before execution, including any explicitly tested grid ablations. Apply Holm at .05 to oracle-aware two-sided bias checks. Require full coverage, zero violations of the registered replay RU inequality with fixed tolerance, the original expectation-bracket checks and the $10^{-12}$ weight identity on nonnegative zero-threshold losses. Include each actual deployed weighting branch and separate deterministic tests for every grid value. Use the identity with the raw event estimate only. Full-support $W-1$ control assumptions do not apply to nondefensive trigger proposals. Prove conditional unbiasedness independently of consistency tests.

### S2-2 · Basis selection

For each of the three regimes require paired one-sided lower 95% bounds on $V_{\rm auto}/V_R$ and $V_{\rm auto}/V_A$ of at least .90 and on $V_{\rm auto}$ above 1.5 for CVaR. If the same arm is used on every matched row with identical streams and denominator defined, the ratio to that arm is identically one. Rank and win counts are descriptive. Strict first place is impossible when all selections equal a fixed competitor. For an **incremental adaptation** claim separately require genuine selection differences across archives and paired aggregate superiority over both fixed rules. Otherwise report only conditional near-best performance. Report a fixed R/A mixture, CE, symmetric DIS and other common arms even when the selector loses.

### S2-3 · Objectives

For 2A-Common require lower 95% bounds of at least .95 on the frequency-only VRF, .80 on joint frequency VRF and 3 on joint CVaR VRF. The .80 floor means an MSE-ratio ceiling of 1.25. To claim 1.15 instead, require an upper bound of 1.15 or equivalently a VRF lower bound of $1/1.15=.869565\ldots$. Keep 1.15 as the screening value if using the original .80 validation floor. On 2A-Rare and 2B require joint gains with lower bounds above 1.2 and 2.5 respectively for frequency and severity. Report selected $\alpha$, predicted versus realized risk, and all frequencies of MC fallback. Keep $\alpha=.10$ selection and legacy collapse as falsifiable descriptive predictions. A better-than-expected comparator must not mechanically invalidate a sound algorithm.

### S2-4 · Decisions

Require paired task-level 95% confidence intervals for primary minus MC regret strictly below zero in each decision panel, with fixed definitions of task population, policy budget and regret. Preserve the six-policy ledger including shared pilot and actual physical calls. For the stronger all-comparator claim, predeclare a positive scaling constant for each regime from independent calibration data, for example the fixed practical loss tolerance. Compute the equal-domain mean of paired regret differences divided by that constant. Require each relevant upper bound below zero. If the selector exactly matches a competitor, report a tie and withhold strict dominance. Keep structural comparators in their own information class. Report PCS, tolerance-based PCS, regret distributions and policy-bank sensitivity regardless of outcomes. R&S gains are a separate hypothesis because policy contrasts involve covariance between losses.

### S2-5 · Safety and within-regime discrimination

1. For every named synthetic exact-null cell require verified orthogonality and law, CP lower 95% abstention bound at least .95, recertified analytic ratios below 1.25, stratified ratios at most 1.25 and common-noise invariance. Report the stratified check as Monte Carlo evidence. Test offline bypass separately from forced activation so always choosing MC cannot hide broken code.
2. For the genuine shifts on 2A-Rare and 2B and the 90° endpoint, freeze the binding metrics by arm and regime. My recommendation is to require one-sided upper 95% bounds on the equal-task MSE ratio at most 1.25 for primary CVaR and jointly advertised frequency protection at all three budgets. Include raw probability as a mandatory reported outcome and include it as binding only if advertised as safe. State which empirical shifts may lack a structural null. An ungated loss is informative but unnecessary for safety. Show worst tasks and all intermediate losses.
3. With only eight **matched base tasks** at all angles, limit the claim to a descriptive experiment. For inferential prediction claims, allocate more independent base tasks before lock, e.g. 48 subject to prospective power analysis. Keep all angles and budgets of each base task together. Fifty-six task-angle cells do not constitute 56 independent tasks. Never include $\theta$ in the deployed predictor. Freeze one deployment score, preferably $H/n_0$ at 256, with features from replay zero and CVaR-vs-MC labels from later independent replays. The binary $H\ge h$ AUC is balanced accuracy. Preserve it as an operational secondary comparator, and likewise any genuinely frozen ridge. Scores on a probability scale need a fixed independent calibration map. Raw hit rate is not automatically a forecast probability.
4. Keep intermediate-angle pooled AUC at least .80. Also require evidence beyond angle alone. Use concordance averaged over positive–negative pairs **within each of the five intermediate angles**, ties worth half, with an equal-angle average and a task-clustered one-sided 95% lower bound above .50. Require both classes in each prespecified stratum for that test. If a stratum has one class, report inconclusive and do not silently remove it. Report an angle-only score, task-specific reversals, confusion counts and a sensitivity analysis for near-unit noisy labels. Even perfect pooled AUC cannot establish incremental discrimination when membership or angle predicts every label.

## 6. Build, audit and stop rules

**Before implementation** freeze design choices, routes, allowed structural information, effective archive/task counts, truth budgets, errors, estimands, fallback and custody rules. **Before live access** freeze audited executable hashes, dataset release identity, source authentication procedure, all generation and scheduling-independent seeds, and preregister the scorecard. If authentication needs an unopened asset's digest, use a documented independent custodian or single locked acquisition step before scientific parsing. Never modify the loader to pass a failed case by changing eligibility after access.

**Read-only audit and rehearsal** should cover source-digest preservation under installation, disjoint stream IDs and antithetic group IDs, zero rank and empty modes, alphas 1 and .10, a weight-10 event, no-hit training halves, planted unsupported policy loss, common-shock costs, one-class prediction, equality to the selected arm, manifest/receipt replay rejection, and the Gaussian endpoint identities on deterministic fixtures. Exercise real solver paths on approved separate rehearsal fixtures. Keep any extended v3 estimator testing outside the frozen Study 1 harness. Smoke tests do not qualify as release rehearsal.

**Live run** uses one immutable reservation, a frozen pre-target checkpoint for calibration/LOAO decisions, complete call and failure ledgers, no result-dependent retries and a single final reduction with all gates exposed. If a technical failure occurs, preserve the failure and follow the registered incident procedure. Do not silently substitute a new asset or seed. Proceed to writing even on mixed results.

**Manuscript structure.** Report Study 1's failed joint confirmation, successful checks and subsequent exploratory geometry. State explicitly that those observations motivated Study 2. Present the objective-specific risk identity, the adaptive probability bound and the controlled information-loss result before the intervention. Give separate Study 2 verdicts on selection, probability/severity trade-offs, decisions and empirical transfer. A defensible title remains *When Should a Simulation Archive Guide Rare-Event Sampling?* The most useful contribution is a decision rule with a measurable cost and a precisely limited guarantee.

**Status** — Study 1 permanently closed. Study 2 design approved subject to P0 amendments. Implementation follows design lock. Live execution remains on hold through independent audit and rehearsal. No new method-selection round after prospective outputs.

