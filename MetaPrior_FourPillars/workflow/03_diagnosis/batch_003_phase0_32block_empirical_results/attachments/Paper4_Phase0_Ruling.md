# Paper 4 · Phase 0 editorial decision

**REPAIR. Approve one frozen Phase 0.5. Hold Phase 1 confirmation.** The simulation design question survives. The evidence for a superior transfer algorithm remains insufficient. A cheap correction helps the cold and global competitors too. The decisive comparison is the value of separate block decisions after every eligible method has been corrected.

## What I checked

The attached handoff matches [03dddb35fb01270af7ec26030eb1b78688c4bb9f](https://github.com/erzhu419/KG_op/tree/03dddb35fb01270af7ec26030eb1b78688c4bb9f/MetaPrior_FourPillars). It is one commit beyond 54893e36, with no model changes in that step. I checked the pinned source, experiment definitions, summary rules, tests, documentation and the previous ruling. The attachment is a selection of aggregate results. The original shard directory is excluded from the repository.

I independently replayed the contamination comparison using the pinned generators, model code and evaluator for the original 32 blocks and 16 cells. I used the final solver throughout. I also evaluated the specified prediction correction on the same development data without changing the evidence, kernel, archive, menu or tuning. The attached computation package contains 512 reconstructed rows. I did not revalidate the 128 original shard files. All replay estimates are exploratory.

## Three claims to retract immediately

1. **15 of 16 VaR wins.** The actual result against the regularized two-slope control is 14 with the true mean and 8 with the predeclared full-dimensional fitted mean. The latter is primary.
2. **Exact universal replication optimum.** The square-root rule optimizes a weak-signal coefficient in a known-baseline, single-pair experiment. The deployed screen profiles out scale. These experiments can prefer different allocations.
3. **Zero harm.** The field `harm_fraction` is the analyst's margin. Zero is its default setting. The 112 checks provide diagnostics for a sequential Gamma risk bound. They certify neither absence of decision harm nor terminal predictive superiority.

**Publication strategy.** Lead with when to trade coverage for replication and when to transfer structure without direction. If calibrated global borrowing ties the block model, publish the design result with the simpler procedure, conditional on a substantive operational demonstration. Do not sell the number of masks as novelty.

---

# What the replay actually shows

The following are equal-cell means over the contamination experiment, with lower values preferred. RMSE is the square root of pooled MSE. Regret is excess true Gaussian 95% cost quantile over the best of the same 200 candidates. A plus sign denotes the leading skew correction to conditional predictions only.

| Method | RMSE | Fitted mean | True mean |
|:--|--:|--:|--:|
| GammaEB | 0.6261 | 0.7869 | 0.4211 |
| GammaEB + | 0.5247 | 0.7652 | 0.4319 |
| GlobalWarmCold + | 0.5289 | 0.7442 | 0.4263 |
| TargetOnlyOAK + | 0.5397 | 0.8673 | 0.5328 |
| UnconditionalPool + | 0.6056 | 0.7355 | 0.4550 |
| Signed2SlopeGammaReg | 0.5650 | 0.8148 | 0.5114 |
| LogVarGaussian OAK | 0.6296 | 0.7755 | 0.4712 |
| ArchiveOnly | 0.6468 | 0.7400 | 0.4482 |

## Paired interpretation

I averaged cell differences **within** each block and formed pointwise 95% Student intervals across the 32 blocks. The weighting is an editorial sensitivity analysis. A cell-win count is descriptive. The menu and target are shared across corruptions, and each of four clean cells uses a separately generated archive.

- Raw GammaEB minus the two-slope control gives $-0.09024$ with interval $[-0.13133,-0.04914]$ under oracle means and $-0.02796$ with $[-0.07249,0.01658]$ under fitted means. The second oracle loss is wrong support at 25% contamination, $0.41814>0.40926$, in addition to coherent reversal at 100%.
- Corrected GammaEB minus corrected global borrowing gives fitted regret $+0.02097$ with $[-0.00901,0.05095]$ and MSE $-0.00447$ with $[-0.01075,0.00181]$. Neither endpoint establishes superiority.
- Corrected GammaEB minus two-slope gives fitted regret $-0.04961$ with $[-0.09534,-0.00389]$. This is exploratory. The corrected global comparison is the harder test.

Averaging the four clean archives into one of 13 settings gives fitted regret $0.7940$ versus $0.7868$ for corrected EB and global. The conclusion is unchanged. Both weighting schemes and omission of development block 0 are in the replay package.

---

# The allocation claim needs a new estimand

For fair latent source signs, one active Walsh pair, known baseline, independent uniform sign designs and $B=nr$ **per source**, put $a=(r-1)/2$. As $b\to0$ at fixed $B$, $t=ab^2+O(b^4)$. The leading coefficient in the information proxy is

$$
F_B(r)=n(n-1)a^2=\frac{B(B-r)(r-1)^2}{4r^2}.
$$

Its continuous interior maximizer solves $r^2+r=2B$. On an integer grid maximize $F_B$ among admissible divisors, including ties. Finite-signal $J=M\min\{nt,n(n-1)t^2\}$, actual support success, screening recall, prediction loss and operational regret are separate quantities.

**Counterexample in the handoff.** At $B=32,b=.45$, $J$ peaks at $r=4$, MAP recovery at 8, actual screen recall at 4 and DecodedGamma RMSE at 4. At $B=128,b=.25$ the [pinned test](https://github.com/erzhu419/KG_op/blob/03dddb35fb01270af7ec26030eb1b78688c4bb9f/MetaPrior_FourPillars/tests/test_theory.py#L70-L84) explicitly requires weak optimum 16 and finite-$J$ optimum 8. I evaluated the exact design grid. **63/85** original error intervals equal $[0,1]$. The remaining 22 have positive lower bounds. None provides an upper bound below one. Supplemental affinity bounds are separate.

## Three mismatched experiments

- The decoder knows $b$, sign law, zero baseline and that one pair is active. The [screen](https://github.com/erzhu419/KG_op/blob/03dddb35fb01270af7ec26030eb1b78688c4bb9f/MetaPrior_FourPillars/src/metaprior_var/archive.py#L106-L142) drops every one-site task, searches the quadratic dictionary, then retains at most six mains and eight pairs. With one fair-sign site, uniform-prior MAP success is $1/1770$. The observed count was zero.
- DecodedGamma has a standard normal coefficient prior. DecodedLog uses an unpenalized correlation. Add $\hat\beta=\sum_i\phi_i Z_i/[N+\psi_1(a)]$ with the matching prior, and include $\hat g=0$, whose RMSE is exactly $b$. At $.25$ this beats the highlighted $.29$–$.35$.
- For balanced target sign tests $k=(B-N)/2$ from contrasts. With known mean and raw observations $k=B/2$ is invariant to allocation. With several active effects the design must also identify them. The current allocation panel fixes the target at $16\times2$.

---

# A sharper theory for unknown source scale

**Proposed derivation for independent verification.** The common log-variance level may vary arbitrarily by task. With common shape $a$ within each task, normalize $p_i=S_i^2/\sum_jS_j^2$. This statistic is maximal invariant to a positive common multiplier. Under the null it is Dirichlet$(a,\ldots,a)$. Let $T=na$, $v_i=\phi_u(X_i)$ and latent polarity $\sigma\in\{-1,1\}$. Integrating out the positive total by a change of variables gives the exact density ratio relative to the null

$$
L_v(\sigma)=\exp(-a\sigma b\sum_i v_i)
\left(\sum_i p_i e^{-\sigma b v_i}\right)^{-T}.
$$

A single site gives no scale-free information even with known polarity. For fair polarity the averaged ratio is $1+b^2 H_v/2+O(b^4)$, where

$$
H_v=T^2(p^\top v-\bar v)^2+T[(p^\top v)^2-1].
$$

For distinct nonconstant Walsh terms, the two sign columns are independent under iid uniform designs. The off-diagonal coefficient of $v_i v_j$ in $H_v$ is twice

$$
c_{ij}=T(T+1)p_i p_j-aT(p_i+p_j)+a^2.
$$

Taylor expanding the square-root densities and averaging over designs yields

$$
1-\operatorname{Aff}(P_u,P_v)
=\frac{b^4}{8} n(n-1)E[c_{12}^2]+O(b^6).
$$

For $n\ge2$, Dirichlet moments $E[p_1^i p_2^j]=(a)_i(a)_j/(T)_{i+j}$ give

$$
E[c_{12}^2]=a^2
\frac{T^3+(2-2a)T^2+(2a^2+2a+1)T-6a^2}
{(T+1)(T+2)(T+3)} .
$$

At $B=128$ this coefficient times $n(n-1)$ is **2437.00 at 8** and **2334.38 at 16**. The known-baseline counterpart gives 2940 and 3150. The preference reverses already at weak signal.

Taking the weak limit first, then $r\asymp\sqrt B$, the normalized criterion is $1-3r/B-2/r+O(B^{-1})$. Its local balance suggests $\sqrt{2B/3}$. This is a candidate for analysis in the invariant experiment. It is not a proved universal optimum for the implemented screen. Test the exact invariant decoder separately.


---

# Separate the remaining diagnostics

## The sign experiment

The exact balanced sign-error formula and the joint root-risk inequality concern different functionals. At $N=28,r=2,b=.4$, the raw sign error is $0.019178$ and zero mistakes in 64 has probability $0.28958$. This does not give the probability of the joint RMSE flag. The [summary code](https://github.com/erzhu419/KG_op/blob/03dddb35fb01270af7ec26030eb1b78688c4bb9f/MetaPrior_FourPillars/src/metaprior_var/summary.py#L95-L123) uses a binomial interval for mistakes and Student intervals on each world's MSE for that flag.

With $k=28$, $U,V$ iid $\chi_k^2$ and $L=\sinh(b)(e^bU-e^{-b}V)$, the exact equal-odds Bayes joint root risk is

$$
4b\sqrt{E[(1+e^L)^{-2}]}=0.19215215 .
$$

Two deterministic integrals agree. This exceeds the population lower bound $0.09018960$. In a separate simulation of one million 32-block experiments under this law, the flag fired **8.596%** of the time (Monte Carlo SE 0.028 percentage points). A joint estimate at most $0.0255$ occurred **1.563%** of the time. These are single-cell probabilities. Keep the flag and report its calibration. The observation alone establishes neither leakage nor its absence.

## The sequential guarantee

The 112 entries cover two aggregators over 24 sign-world, 16 partial and 16 contamination cells. The pass indicator uses the largest **mean** gap and ignores its upper confidence limit. The maximum curvature is initialized at zero. A nonpositive maximum is reported as zero. With width $L=.1$, every clipped predictor incurs cumulative KL at most $Na(e^L-1-L)\le.2172$, below even the smallest penalty $\log(2)/\eta\ge1.532$. All 24 weak-sign method/world comparisons pass that inequality automatically. Report actual excess over cold, the penalty and the fraction of nonvacuous comparisons.

## Spectral control

The raw curves are orthogonal transforms of iid uniform scores. Their covariance is $I/3$ and there is no distinguished population principal subspace. FPCA8 is exchangeable with respect to the first and last mode. Its high-frequency win cannot establish recovery of a privileged frequency. The zero rule has population RMSE $0.6/\sqrt3=0.3464$, below the displayed unadjusted low-frequency best $0.3787$ and high-frequency best $0.4228$. Keep this as a misspecification control. Add matched random rotations and equal-rank linear fits.

---

# Phase 0.5 · Correct prediction first

For one fixed Gaussian prior, denote the mode by $\tilde g$, $W=\operatorname{diag}(w_i)$ with $w_i=a_iS_i^2e^{-\tilde g_i}$, $\Sigma=(K^{-1}+W)^{-1}$ and $C_{*X}=K_{*X}(I-W\Sigma)$. Use the existing stable dual solve for singular factor kernels. With $u=g_X-\tilde g$, integration of the posterior score and Gaussian conditioning give

$$
E[g_*\mid D]-\tilde g_*=
C_{*X}W E[e^{-u}-1+u\mid D].
$$

This identity is exact. Replacing the expectation by $\operatorname{diag}(\Sigma)/2$ yields the **leading** skew correction. For $v=w\odot\operatorname{diag}\Sigma$ implement

$$
\hat g_*=\tilde g_*+\tfrac12 K_{*X}[v-w\odot(\Sigma v)] .
$$

The error is bounded in sup norm by $\|C_{*X}W\|_\infty$ times the maximum over sites of $|E u_i^2-\Sigma_{ii}|/2+E[e^{|u_i|}|u_i|^3]/6$. No universal sign follows for arbitrary cross-covariances. See [Tierney and Kadane](https://www.math.mcgill.ca/dstephens/680/Handouts/OldPDFs/TierneyKadane-1986-JASA.pdf), [Cseke and Heskes](https://proceedings.mlr.press/v9/cseke10a.html) and [Katsevich](https://arxiv.org/abs/2306.07262) for prior work on posterior approximations and skew corrections.

## Engineering requirements

1. Correct each conditional prediction before mixing. In this comparison keep source EM, hyperparameters, modes, evidence and mask probabilities fixed. Never insert the corrected vector into a mode-based evidence expression.
2. Apply to all eligible Gamma latent Gaussian fits, including factor, basis, spectral, cold, global, pooled, SKIM-FA, DSP and oracle controls. Preserve unmodified frequentist controls. Add a separate prior-matched Bayesian slope control. Jointly estimated raw means require mixed derivatives.
3. Correct both current and fresh-site predictions in every protected prefix, then clip. Score each prefix before observing its response. At zero observations return the prior. Freeze the shape ceiling, range and order before data collection.
4. Check dual versus dense forms to $10^{-9}$ on well-conditioned fixtures. Compare intercept-only, factor, intercept-plus-factor, near-collinear and representative joint fits with quadrature or independently converged posterior sampling. Check evidence and mask weights separately.

---

# What deserves a formal proposition

**Retract the Fisher-information claim.** $Z=\log S^2-\psi(a)+\log a$ is an invertible observation transformation. Its exact log-Gamma experiment and the Gamma experiment have identical Fisher information $a$. The ratio $a\psi_1(a)$ compares efficient asymptotic variance with the loss from relying on an unweighted average of corrected logs in a common-scale model, expressed as naive variance divided by efficient variance. It equals 2.4674 at two replications and 1.4022 at four. It cannot predict the ratio of two finite-sample GP risks.

Under a flat intercept prior with fixed shape function and $A=\sum_i a_i$, the exact intercept posterior mean minus mode is $\log A-\psi(A)$. At $28\times2$ it is $0.03614$. A free intercept alone does not explain a $0.33$ discrepancy. The pinned model uses an intercept prior of variance four. Spatial centering splits level and within-panel error. Sampling bias and variance require repeated-dataset expectations.

## Candidate proposition · Persistent joint-mode bias

Let $g_i=\alpha_0+u_i$, with independent $u_i\sim N(0,t)$, known $t>0$, fixed Gamma shape $a$, and a flat or fixed proper normal prior on $\alpha$. Define the conditional mode $m_i(c)$ by

$$
m_i(c)=t[aS_i^2e^{-c-m_i(c)}-a] .
$$

As the number of independent sites grows, the joint MAP intercept tends to the unique root $c_t$ of $E m_i(c)=0$ and $c_t<\alpha_0$. Indeed, the conditional posterior score at the true intercept gives the same equation for $E[u_i\mid S_i^2]$ with the exponential inside the expectation. Strict Jensen and monotonicity put this mean above the conditional mode. Its unconditional expectation is zero. The mode decreases continuously in $c$, giving the result by a monotone law-of-large-numbers argument.

An additional small-$t$ expansion, after the site limit, gives

$$
c_t-\alpha_0=-\tfrac12t+\tfrac{a+1}{2}t^2-\tfrac{(a+1)(3a+11)}6t^3+O(t^4).
$$

The leading skew update cancels the first two terms, leaving $(a+1)t^3/6+O(t^4)$. The next page details the calculation. The strict bias mechanism is more promising than a standard correction formula. Check precedence against [GLMM bias correction](https://academic.oup.com/biomet/article-abstract/82/1/81/255361) and independently verify the remainder before making a novelty claim.

---

# Bias expansion and evidence limits

Put $c=c_t-\alpha_0$, $G\sim\operatorname{Gamma}(a,1)$ and $Z\sim N(0,1)$ independent. For $y=G e^{\sqrt t Z-c}$ and $w=aS_i^2e^{-c_t-m_i(c_t)}$ the score equation reads

$$
w=y e^{t(a-w)},\qquad E w=a .
$$

The solution is $\operatorname{LambertW}(ty e^{ta})/t$. For positive integer $k$ its finite Taylor calculation through order $m$ uses

$$
E w^k =
\sum_{j=0}^{m}
\frac{(-1)^j k(k+j)^{j-1}}{j!}t^j
(a)_{k+j}\exp\!\left[(k+j)(ta-c)+\tfrac12(k+j)^2t\right]
+O(t^{m+1}).
$$

Here $(a)_h$ is the rising factorial. One can justify truncation on the positive ray by applying Taylor to $(\operatorname{LambertW}(z)/z)^k$ on a fixed neighborhood of zero and bounding the scaled remainder outside that neighborhood by a constant times $z^{m+1}$. All required moments of $y$ are uniformly bounded for bounded $c$ and small positive $t$. Matching $Ew=a$ gives the expansion on the preceding page.

For the intercept-plus-independent-effect covariance, the conditional intercept precision contribution from a site is $w/(1+tw)$. Conditional on the intercept the site's Gaussian variance is $t/(1+tw)$. In the site limit the remaining marginal variance due to the intercept vanishes. Therefore the intercept correction tends to

$$
\frac{t}{2}\frac{E[w/(1+tw)^2]}{E[w/(1+tw)]}.
$$

Substitute the series for $k=1,2,3,4$. The first two bias terms cancel. At $a=.5,t=.5$, deterministic quadrature gives an uncorrected limit near $-0.17183$ and corrected limit near $+0.00213$.

**Scope.** The independent latent effect represents a limiting model of locally flexible regression. The derivation does not prove the same bias for the fitted OAK mask ensemble. The empirical contamination replay does show mean error moving from $-0.34593$ to $-0.06236$, squared level error from $.21616$ to $.10035$ and within-panel MSE from $.17579$ to $.17496$. Almost the entire improvement concerns the level. A constant error of $-.35$ scales the Gaussian risk premium by $e^{-.175}=.8395$, which changes decision rankings when the mean varies.


---

# Phase 0.5 · Covariance and states

**Freeze four states as the full challenger, with a nested three-state ablation.** Retain the original three as a historical control. The new three omit the fixed positive state. A zero-mean normal slope can learn either sign. It cannot express prior preference for a positive effect at zero target data.

For each source block let $\Phi$ be its retained Walsh features, $\mu$ the coefficient mean, $V=C+U$ the sum of task and estimation covariance, $Q=V+\mu\mu^\top$ and $u=\Phi\mu$. The pinned trace is $\operatorname{tr}Q$. Let $K_0$ denote the corresponding cold block, and keep $\epsilon=.05$. Keep the original target intercept variance of four throughout.

1. **Cold.** Mean zero, covariance $K_0$.
2. **Fixed signed.** Mean $u$, covariance $\Phi V\Phi^\top+\epsilon K_0$, unchanged.
3. **Calibrated signed.** Mean zero, covariance $uu^\top+\epsilon K_0$. This is a standard-normal scalar slope on the frozen archive direction plus a cold residual. Include a pure slope comparator with no residual and matched intercept prior. The existing two-slope penalty $0.5\|\beta\|^2$ already implements normal slope MAP with a free intercept.
4. **Structure.** For the energy-only repair first use $(1-\epsilon)\Phi Q\Phi^\top+\epsilon K_0$ with zero mean. For independent sign transfer the proposed structural state instead uses $\operatorname{diag}(Q_{11},\ldots,Q_{pp})$ in place of $Q$. This preserves its trace and equals $E_D[DQD]$ for independent diagonal random signs. Retain the full $Q$ comparison. Off-diagonals can carry signed information.

The previous $0.5/\operatorname{tr}Q$ multiplier was an energy-matching design choice from the earlier review. The measured source scales make it a poor default here. Remove it before considering any scale grid. The trace includes uncertainty and selection effects. It is not unbiased signal energy. No estimator prevents every adverse realization.

**Mask accounting.** Start with $1/2$ on the cold-cold mask and $1/16$ on each other old mask. Split each existing signed coordinate's probability equally between fixed and calibrated variants, independently within its parent mask. Sum probabilities for duplicate priors. Empty blocks revert to cold. At zero target data the weights equal the declared prior. Freeze these settings and reject target-dependent energy normalization.

---

# A hard test of partial transfer

## Use a rank limitation that survives finite archives

Take $q$ disjoint orthonormal interaction terms with target coefficients $\theta=b e$, where the entries of $e$ are independent fair signs independent of the archive. Write $v$ for the source's frozen pair score in the full Walsh basis and $A$ for actual target support. For $v\ne0$ even an oracle choosing its scalar slope after seeing target truth has

$$
E_e\min_\beta\|\theta-\beta v\|^2
=b^2\left(q-\frac{\|v_A\|^2}{\|v\|^2}\right)
\ge(q-1)b^2 .
$$

This follows from orthogonal projection and $Eee^\top=I$. For $v=0$ the loss is $qb^2$. Under the product law a separate main-effect slope and intercept cannot reduce this pair loss. The statement covers the original linear log-variance predictions before nonlinear clipping. At $q=3,b=.25$ the lower bound is **0.125**. A zero population mean does not make a finite archive score zero. Do not zero the comparator.

## Frozen diagnostic design

- Use $d=100$, $M=24$, three randomly located disjoint pairs and three shared mains. Keep the original $n=16,r=4$ case. For $B=64,128$ use $r=2,4,8,16,32$ where feasible. Include the single-pair analytic control and $b=.25,.40$ chosen in advance. These are diagnostic design choices. Do not search for the first winning cell.
- Keep the same latent supports, task signs and target menus across allocations, with independent sites and batches inside each design. Couple budget variants using common indexed noise arrays and separate training and truth streams. The original allocation experiment changes the latent support and target data with the cell index.
- Report oracle support, known-baseline decoder, scale-free decoder and deployed screen separately. Predefine high recall, for example mean recall at least 0.80 on the declared strong arm. Always retain low-recall cells. Failure there is an archive-design result.
- Require screened per-pair Gamma ridge, a diagonal random-effects control, global warm/cold, unconditional pooling, raw and prior-matched slopes, Gaussian observation controls and zero or pooled levels. Compare fixed signed, calibrated, structure and cold under common likelihood and equal forecast treatment.

The multi-pair setting tests generalization beyond the single-support theorem. High screen recall is a mechanism diagnostic. It is insufficient as a primary success criterion.

---

# Phase 1 · Stochastic project crashing

**Choose activity acceleration for repeat industrial projects.** A hospital and an inference service are queueing settings. Perishable lot sizing is an inventory setting. Project crashing gives a direct mechanism for variance reversal and an operational choice separate from all three.

Use [MMLIB100](https://github.com/MarioVanhoucke/MMLIB-Multi-Mode-Resource-Constrained-Project-Library) precedence networks, execution modes and resource demands as the structural benchmark. Use raw activity-mode decisions subject to a fixed acceleration budget. Simulate positive duration multipliers from shared weather, work-package productivity and independent activity shocks. Use a fixed nonanticipative scheduling and rescheduling policy. Keep all tasks within an archive on the same activity template. Hold out whole project templates for confirmation. Label the uncertainty overlay as simulated. [Goh and Hall](https://bpb-us-w2.wpmucdn.com/u.osu.edu/dist/d/122813/files/2023/05/GohHallMS2013.pdf) provide precedent for risk-sensitive project crashing.

## Native partial reversal, without planted signs

Consider two parallel paths and independent $U,V\sim\mathrm{Unif}[0,1]$. Set $T=\max(\mu_1-x_1+U,\mu_2-x_2+V)$ and $\delta=(\mu_1-x_1)-(\mu_2-x_2)$. For $d=|\delta|<1$ direct integration gives

$$
V_T(d)=\frac1{18}+\frac{d^2}{12}+\frac{d^3}{18}
-\frac{d^4}{4}+\frac{d^5}{6}-\frac{d^6}{36}.
$$

For $0<d<1$, $V_T'(d)=d(1-d)^2(1+3d-d^2)/6>0$. Switching the longer path reverses both marginal variance sensitivities. The mixed log-variance derivative $-(\log V_T)''(d)$ changes from $-2.9754$ at $d=.1$ to $+1.1368$ at $.5$ while main directions remain unchanged if the same path is longer. Small rectangular mode contrasts inherit these signs by integration. Network behavior remains an empirical question.

## Primary decision

Minimize 95% CVaR of completion time on a common feasible menu, using $C(x)=\min_z\{z+20E(T(x)-z)_+\}$. Cross archive depth and target depth at equal cost, sharing templates, regimes and menus. Evaluate decisions on independent paths with paired uncertainty. Include direct sample-average, critical-path, quantile and tail-regression controls at equal charged calls and time. A cheap network recursion alone cannot justify tiny simulation budgets. Measure the cost of rescheduling and allow direct methods to exploit cheap simulations.

---

# Build gates and claim boundaries

## P0 · Before additional evidence is collected

1. **Correct the record.** Preserve the initial handoff. Append the 16-cell fitted and oracle contrasts, the two oracle losses and the fact that the harm margin was an input. The final audit note names be783e36. The later solver patch changes executable code. The [schema fingerprint](https://github.com/erzhu419/KG_op/blob/03dddb35fb01270af7ec26030eb1b78688c4bb9f/MetaPrior_FourPillars/src/metaprior_var/shards.py#L108-L111) omits solver code. Record the producer commit per shard, environment, source digest and baseline agreement over cases predating the patch.
2. **Freeze the ladder.** Preserve raw results. Compare correction alone, removal of trace normalization, diagonal versus full shape and the added calibrated state as prespecified contrasts. The 32 blocks, including screen-development block 0, are development data. Never count the 16-block probe as independent.
3. **Separate estimands.** The primary score for the operational evaluation uses estimated means and directly evaluated tail losses. For non-Gaussian maxima the Gamma contrast score can target variance in expectation under iid sampling. The exact likelihood, Gamma MGF guarantee and Gaussian quantile formula need separate justification. Compare a shared fitted location-scale tail model with direct tail prediction. Test the effect of correcting only the intercept versus only the centered shape.
4. **Set a materiality threshold.** State the minimum reduction in delay days or delay cost before seeing confirmation. Power the design on independent template-level differences, including the cost of repeated source tasks. Keep a single final method and a fixed set of controls. Do not count menus or cells as independent units.

## P1 · Production and paper decision

**Advance the block model** only if the one-sided upper confidence bound for its paired operational loss difference is below the negative prespecified benefit against both corrected global borrowing and a matched slope baseline, with an acceptable harm bound on adverse regimes. Require direct tail and computational comparisons. A better fitted mean must be shared by all models.

**Pivot to design** if that fails but a frozen allocation strategy improves decisions versus practical budget splits at equal total cost on unseen projects. **Kill the OR performance claim** if neither succeeds. A theory paper may remain viable if the scale-free information and bias propositions survive proof and prior-art checks.

The strongest paper order is a resource-allocation question, the known- and unknown-scale information experiments, the sign limit, a parsimonious calibrated estimator, and an operational test. Keep the protected cumulative-KL result subsidiary unless the operational policy actually consumes those sequential forecasts.

