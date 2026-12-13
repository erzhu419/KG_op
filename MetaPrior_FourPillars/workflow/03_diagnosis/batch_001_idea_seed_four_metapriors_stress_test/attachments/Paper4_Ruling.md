# When can simulations share a variance surface?

**PIVOT. Reject the four-pillar paper as proposed. Approve a clean restart of Route C for falsification only.** The testable contribution is to distinguish an archive that identifies *which inputs* affect variance from one that also identifies *the direction* of the effect. At two replications per site the difference is measurable.

## What survives the review

**Route C.** Estimate $g(x)=\log\operatorname{Var}(Y\mid x)$ under a small target budget. First test predictions on fresh sites. Then test whether they improve one fixed operational decision, using the same mean model and candidate set for all variance methods. Source tasks are part of the statistical experiment. Their number alone says little.

**Route A.** Keep its centered, low-order covariance as one candidate within C. Drop compulsory shared structure across mean and variance, separate horseshoe machinery, a universal spectral law and any certification claim. Fitting the same architecture twice does not define a joint dependence model.

**Route B.** Use one new operational simulator with a raw schedule. Treat a nominal rollout as optional side information available at equal cost to every comparator. Smooth trajectories can still have variance driven by threshold crossings. If simple functional PCA wins, discard the trajectory machinery.

## Publication case

**Technometrics** is the natural first target for replication, variance prediction and validation. **JMLR** needs evidence that the proposed computational method exploits the information boundary developed here. **Operations Research** needs a consequential decision or replication allocation result on a new stochastic system. These are editorial judgments. No design can guarantee acceptance or eliminate all overlap concerns.

Keep the 12-dimensional exposure map, all Paper 1 data and simulator families, search policies, verification slots, proofs and code outside Paper 4. A new directory alone does not establish independence. Avoid optimal-set localization and binary-moment exclusions as well.

## What would kill the project

If a source score with a signed target slope, or a matched additive variance regression, captures the gains on independently held-out regimes, drop the elaborate transfer model. If the theory remains strong, write the paper on the limits of transfer and the allocation of replications. Do not market an algorithmic win.

---

# The evidence changes two premises

## What the old switch actually did

The three supplied files match the [Paper 4 commit](https://github.com/erzhu419/KG_op/tree/bbf6dabe7f654301a14007005e763d64952ef4de/MetaPrior_FourPillars/workflow/01_brainstorm) exactly. Its legacy paths were unavailable. I separately checked [the Paper 1 implementation at 794ddcb4](https://github.com/erzhu419/KG_op/blob/794ddcb4289fc860a12af5b08fa73ffe79007584/SC-OLH-KG/v2_or/models/tempered_hvd_posterior.py). This is a code comparison. I did not reproduce the November ledger or establish that the historical version was identical.

- Lines 383–396 and 668–671 return early on empty data. The shape release is zero below four observations. Record the number of paid initial sites separately from the number of subsequent search steps.
- Lines 684–718 use fitted within-site variances divided by replication count for the **sample means**. The release statistic omits uncertainty in the functional prediction.
- Lines 730–739 threshold the larger of two shape releases at 0.65 and can force a target-only variance refit. Lines 771–807 still blend source and target mean structures. A flag does not establish complete removal of all prior information.

The reported 145/172 is a reason to instrument these paths. It is not evidence of literal empty-data release. In $\lambda=[1-m/Q]_+$, replacing $m$ by $m-2$ **increases** release for the same $Q$ when unclipped. A Stein theorem for a Gaussian vector cannot be attached to fitted, correlated Gamma regressions by changing that constant.

## Prior work that sets the bar

[SKIM-FA, Theorem 2 and Corollary 3](https://www.jmlr.org/papers/volume24/21-1403/21-1403.pdf) already gives weighted, sparse functional ANOVA and the exact linear-time pair formula. [Lu et al.](https://proceedings.mlr.press/v162/lu22b.html) give OAK. [Boukouvalas, Eq. 4.19](https://publications.aston.ac.uk/id/eprint/39333/2/Boukouvalas_Alexis_2010.pdf) gives a Gamma variance likelihood alongside a GP mean. [Wang and Chen, §3.2](https://informs-sim.org/wsc16papers/029.pdf) give the corrected log variance and trigamma noise. [RAHBO](https://papers.nips.cc/paper/2021/hash/8f97d1d7e02158a83ceb2c14ff5372cd-Abstract.html) and [ERAHBO](https://rlj.cs.umass.edu/2026/papers/Paper150.html) cover related mean–variance decisions and replication.

[Robust historical priors](https://onlinelibrary.wiley.com/doi/abs/10.1111/biom.12242), [meta sparse regression](https://proceedings.mlr.press/v130/wang21f.html) and [exponential aggregation](https://arxiv.org/abs/0803.2839) rule out broad first-of-kind claims. The three results below are proposed derivations with proof arguments. They have not been certified as new in the literature.

---

# Specify the observation experiment

Write $Y_{ij}\mid x_i\sim N(f_i,e^{g_i})$ independently given the surfaces. Choose $r_i$ before seeing the batch. Let $\nu_i=r_i-1$, $a_i=\nu_i/2$, $Q_i=\sum_j(Y_{ij}-\bar Y_i)^2$ and $S_i^2=Q_i/\nu_i$. The conditionally independent summaries obey

$$
\bar Y_i\sim N(f_i,e^{g_i}/r_i),\qquad
S_i^2\sim\operatorname{Gamma}(a_i,\ \mathrm{rate}=a_i e^{-g_i}).
$$

**Primary experiment.** Use only within-site contrasts for variance transfer. This removes arbitrary site-specific means. For a candidate log variance $h$, the negative log likelihood up to data constants and its derivatives are

$$
\ell_i(h)=a_i(h+S_i^2e^{-h}),\quad
\ell_i'(h)=a_i(1-S_i^2e^{-h}),\quad
\ell_i''(h)=a_i S_i^2e^{-h}.
$$

With a fixed proper Gaussian prior the conditional mode is unique. Laplace approximates the posterior and evidence. Check it against quadrature on scalar examples and posterior sampling on a small fixed panel, particularly at $r=2$. Do not estimate the GP's entire hyperparameter vector from 16 targets.

**Full-data challenger.** Include the normal mean factor for models that estimate $f$ jointly. It contains additional scale information. The contrast information per site is $a_i$, compared with $r_i/2$ for known $f_i$. At $r=2$ that is half the information. Count the raw responses only once.

## Correct the log transformation

$$
Z_i=\log S_i^2-\psi(a_i)+\log a_i,\qquad
E Z_i=g_i,\qquad \operatorname{Var} Z_i=\psi_1(a_i).
$$

The proposed extra division by $\nu_i$ is correct only if the numerator denotes $Q_i$. Otherwise it inserts a $-\log 3$ offset at four replications. The variances at two and four are **4.93480** and **0.93480**. For $r=2$, $Z_i$ is highly skewed. Use a moment-matched Gaussian model as a control. Exact log-Gamma likelihood on $Z_i$ loses no information.

These noise variances cannot be compared directly with $v/r$ on another scale. Under constant $g$ and equal $r$, the pooled corrected log variance based on $\sum Q_i$ has variance $\psi_1(Na)$, versus $\psi_1(a)/N$ for the average of individual corrected logs. This is a reason to include a pooled constant.

---

# Use one structured covariance

## Pillars 1 and 2 belong together

Fix a common product reference $\nu=\bigotimes_j\nu_j$ in the **final** coordinates. For a scalar covariance $k_j$, write $m_j(s)=\int k_j(s,t)d\nu_j(t)$ and $c_j=\int m_j(s)d\nu_j(s)>0$. Use the conditional covariance

$$
q_j(s,t)=k_j(s,t)-m_j(s)m_j(t)/c_j .
$$

Normalize its integrated diagonal to one if nondegenerate. The integral of $q_j$ in either argument is zero. Distinct subset components are then mutually orthogonal under the chosen product measure. Their finite-sample design columns need not be orthogonal.

A DCT of independent uniform inputs generally gives dependent scores. For iid centered uniform $U,V$ and $Z_\pm=(U\pm V)/\sqrt2$, $\operatorname{Cov}(Z_+^2,Z_-^2)=(EU^4-3(EU^2)^2)/2\ne0$. A budget constraint or rollout can do the same. Generate feasible schedules from independent bounded scores, or label the product law as a reference and assess performance under the actual design. Never claim deployment orthogonality by rotation alone.

## Compute all pairs without enumerating them

For one input pair let $q_j$ denote its scalar kernel value, $p_j,b_{\ell j},\gamma_\ell\ge0$ and $t_{\ell j}=b_{\ell j}q_j$. Use

$$
K_M=\sum_j p_jq_j,\qquad
K_I=\frac12\sum_{\ell=1}^R\gamma_\ell
\left[\left(\sum_j t_{\ell j}\right)^2-\sum_j t_{\ell j}^2\right].
$$

This represents weights $\sum_\ell\gamma_\ell b_{\ell j}b_{\ell k}$ for $j<k$. It is positive semidefinite by the product rule for kernels. Use $R=1$ initially, separate interaction loadings from main weights and avoid hard heredity. Normalize each block's total integrated variance. Compute the second elementary symmetric polynomial by updating $e_2\gets e_2+e_1t$ before $e_1\gets e_1+t$ if cancellation matters.

One entry costs $O(Rd)$ after preprocessing. Dense fitting costs $O(RdN^2+N^3)$ per factorization cycle with fixed $R$, plus source fitting, masks and iterations. Independent weights, posterior gates or stored means for all pairs require quadratic space in general. Keep transferred functions in a fixed kernel expansion. Even a perfect recurrence cannot repair a quadratic parameterization.


---

# Separate sensitivity from transfer

## Pillar 4 is optional and must be identifiable

With standardized scores $z_j=\langle x,e_j\rangle$ in a physically declared time or graph basis, compare $g_L(z)=b z_1$ and $g_H(z)=b z_d$. They have identical scalar regularity. On an exchangeable reference, a common scalar Matérn gives them equal prior treatment. A fixed weight $\lambda_j\propto(1+\omega_j^2)^{-s}$ on unit-trace main kernels changes the expected energy ratio of components $d$ and $1$ to $\lambda_d/\lambda_1$. A weighted linear model equivalently penalizes $\sum_j\beta_j^2/\lambda_j$.

This is a hypothesis about how the **response depends on input modes**. The smoothness of an input curve or of $g_j$ as a scalar function does not imply it. An anisotropic Matérn or free component scales may reproduce that preference. In particular $p_j=\lambda_j a_j$ with unrestricted $a_j>0$ is a reparameterization. Fix the ratios or constrain the residual scales. Use flat weights on unordered variables. Compare raw, transformed-flat, transformed-decay and permuted-decay fits with equal trace.

## Pillar 3 should distinguish three kinds of borrowing

Use two disjoint blocks $j\in\{M,I\}$ for mains and pairs. On sources alone fit an additive random-effects model with per-task intercepts, a common penalized mean $m_j$ in the block's kernel span and independent deviations of covariance $C_j$. Use the Gamma likelihood and regularize the source fit. Freeze tuning by leaving out entire source tasks. With 24 tasks, do not fit an unrestricted covariance across 11,175 pairs.

For each block use three states. Denote the archive-independent cold kernel by $K_j^0$ and a regularized variance of source prediction by $V_j=C_j+U_j$, where $U_j$ represents uncertainty about the common mean. One explicit choice gives these three priors in order.

$$
(0,K_j^0),\qquad
(0,\mathcal N[V_j+m_jm_j^\top]),\qquad
(m_j,V_j).
$$

These transfer nothing, second-moment shape only, or signed predictions. $\mathcal N$ matches the cold integrated diagonal and can mix in a fixed small cold fraction. The outer product denotes the kernel $m_j(x)m_j(x')$. A target intercept with the same weak proper prior in every model absorbs scale shifts.

This is a specified block-diagonal EB approximation. If the source fit estimates cross-block correlations, retain them coherently or declare their removal. A factorized prior does not imply independent posterior blocks.

---

# Replace release with continuous weights

For each of the nine states $b$ of the two blocks let $m_b,K_b$ be the total prior mean and covariance at target sites, including intercept and any common discrepancy. Write $L(g_X)=\exp[-\sum_i\ell_i(g_i)]$. Source-fitted hyperparameters are frozen. The exact EB reference uses

$$
Z_b=\int L(v)\,dN(v;m_b,K_b),\quad
\bar g_b=Z_b^{-1}\int v L(v)\,dN(v;m_b,K_b),\quad
w_b=\frac{\pi_b Z_b}{\sum_c\pi_c Z_c}.
$$

With independent Gaussian prior blocks the conditional posterior mean of block $j$ and its marginal state weight are

$$
\widehat g_j(x)=\sum_b w_b\left[
m_{jb}(x)+K_{jb}(x,X)K_b^{-1}(\bar g_b-m_b)\right],
\qquad q_{js}=\sum_{b:b_j=s} w_b .
$$

For a linear observation model this reduces to Gaussian conditioning. Here the bracket follows by conditioning a Gaussian block on the latent total and averaging over its Gamma-updated posterior. Use solves and a positive definite total covariance. The Gamma likelihood accounts for observation noise. Do not add another observation nugget for that same noise. For a linear Gaussian approximation the predictive covariance in site space is $X\Sigma_0X^\top+K_{\rm nl}+V_{\rm obs}$. Source coefficient covariance alone has the wrong dimension.

## What to implement

A simple predeclared prior puts $1/2$ on all-cold and $1/16$ on each other mask. This is an example, not an optimized allocation. At zero sites $Z_b=1$ and $w_b=\pi_b$. Fit all blocks jointly within each mask. With $W$ the diagonal likelihood Hessian at the mode $\tilde g$, Laplace uses $\bar g_b\approx\tilde g$ and

$$
\log Z_b\approx -\sum_i\ell_i(\tilde g_i)
-\tfrac12(\tilde g-m_b)^\top K_b^{-1}(\tilde g-m_b)
-\tfrac12\log\det(I+K_b W).
$$

**Choose one outer weighting rule.** Use the protected rule in Theorem 3 for sequential point prediction. Use the evidence formula above as an exact statistical reference. Do not multiply both weights. If the product instead delivers predictive densities, ordinary sequential mixing with each expert's normalized density $p_{bi}$ gives a pathwise cumulative log-loss excess over expert $b$ of at most $\log(1/\pi_b)$. This follows by retaining its term in $\sum_b\pi_b\prod_i p_{bi}$. It does not protect terminal RMSE.

---

# Theorem 1 · What the archive can identify

**Experiment.** Sites have iid uniform sign coordinates on $\{-1,1\}^d$. The dictionary has $P\ge 2$ distinct nonconstant Walsh terms $\phi_u(x)=\prod_{j\in u} x_j$, typically mains or pairs. An unknown shared index $u$ gives source log variance $g_s(x)=\sigma_s b\phi_u(x)$ with known $b>0$, known baseline zero and independent latent signs $E\sigma_s=\tau_s$. Task $s$ has $n_s$ independent sites, with $r_s$ independent Gaussian replications at each. The data are the contrasts. No metadata reveal signs. Tasks, designs and simulation streams are independent across sources. Assume the sign laws are known for the upper bound.

Let $p_+,p_-$ be one task's Gamma densities for log variance $\pm b$, $m=(p_++p_-)/2$, $D=(p_+-p_-)/(p_++p_-)$ and $t_s=E_mD^2$. For $a_s=(r_s-1)/2$, direct integration of the square root of their product gives

$$
\rho_s=(\cosh b)^{-a_s},\qquad 1-\rho_s\le t_s\le 2(1-\rho_s).
$$

The inequalities follow from $1-\sqrt{1-D^2}$ lying between $D^2/2$ and $D^2$. Define the information measure

$$
J_s=\min\{n_s t_s,\ \tau_s^2 n_st_s+n_s(n_s-1)t_s^2\},\qquad J=\sum_s J_s .
$$

**Claim.** The minimax probability of choosing the wrong index satisfies

$$
\left[1-\frac{J+\log 2}{\log P}\right]_+
\ \le\ \inf_{\hat u}\sup_u P_u(\hat u\ne u)
\ \le\ \min\{1,(P-1)e^{-J/128}\}.
$$

For a uniform index prior, the same upper bound holds for the expected posterior mass on incorrect indices. A target with known positive polarity contributes another $Nt_\star$. The value of the archive therefore depends on within-task depth and polarity. At small $b$, $t_s\asymp a_s b^2$ for fixed replication. Fair latent signs reduce the weak per-task information to order $n_s(n_s-1)a_s^2 b^4$. For one site it vanishes exactly, regardless of replication count.

**Numerical warning.** For 24 fair-sign sources with 16 sites, two replications, $b=0.1$ and $P=\binom{150}{2}$, $t_s\le0.004986$. The lower bound on archive-only support error exceeds **91%**. This is an illustration with specified source depth, which the proposal leaves open. It addresses exact recovery. Small amplitudes can make prediction easy even when support recovery is impossible.

---

# Proof of the information threshold

Suppress $s$. Against iid $m$ with the same covariates, the task likelihood ratio is $L_u=E_\sigma\prod_i(1+\sigma\phi_u(X_i)D_i)$. Its second moment is

$$
E L_u^2=\tfrac12(1+\tau^2)(1+t)^n+\tfrac12(1-\tau^2)(1-t)^n .
$$

Its logarithm bounds the KL divergence and is at most $nt$. The even binomial sum is at most $\cosh(nt)$. The odd/even ratio is $\tanh(n\operatorname{arctanh} t)\le nt$. For $n\ge2$ use $\log\cosh(nt)\le n^2 t^2/2\le n(n-1)t^2$. For $n=1$ use $\log(1+\tau^2t)\le\tau^2t$. Add over tasks and apply Fano with a uniform index.

For the upper bound take distinct $u,v$ and let $A$ be their one-task Hellinger affinity. For any statistic $T$, Cauchy–Schwarz gives

$$
(E_u T-E_v T)^2\le4(1-A)(E_uT^2+E_vT^2).
$$

Set $W_i=\phi_u(X_i)D_i$. Conditional on sign, its mean is $\sigma t$ under $u$ and zero under $v$, with second moment $t$ under both. For $\bar W$ the expectation gap is $\tau t$ and the sum of second moments is at most $t^2+2t/n$. When $nt\le3$ this yields $1-A\ge\tau^2nt/20$.

For $n\ge2$ use $T=\binom n2^{-1}\sum_{i<j} W_i W_j$. Its gap is $t^2$. Conditional variance for iid variables with mean $\mu$ and variance $V$ is $4\mu^2 V/n +2V^2/[n(n-1)]$, by expanding around $\mu$. The conditional mean of $T$ is sign invariant. Hence the sum of second moments is bounded by $t^4+4t^3/n+4t^2/[n(n-1)]$. This gives $1-A\ge n(n-1)t^2/100$ for $nt\le3$. Together the two bounds imply $1-A\ge J_s/120$.

When $nt\ge3$, expand the two sign mixtures and use subadditivity of square roots. Distinct Walsh terms disagree half the time for either sign. Thus $A\le2[(1+\rho)/2]^n\le2e^{-nt/4}\le e^{-nt/128}$. Multiply affinities over tasks. A wrong likelihood beats the true likelihood with probability at most the affinity. Its posterior mass is at most the square root of the likelihood ratio. Summing proves both claims.

**Scope.** This is a finite statistical benchmark. Scanning all supports can cost $O(P)$ per site. The proof makes no claim that a rank-one interaction kernel implements the optimal decoder.


---

# Two consequences for the claims

## A narrow separation from isotropic GP prediction

Let $P=\binom dq$ for $q=1$ or $2$, $X_i$ iid uniform on the cube, and $g=\beta\phi_u$ of degree $q$. Any predictor of the form $c+\sum_{i=1}^N\alpha_i k_i(X_i,x)$ with a radial kernel at each training site satisfies

$$
E\|\widehat g-g\|_{L^2(\nu)}^2\ge\beta^2(1-N/P)_+ .
$$

Indeed, changing variables to $X_i\odot x$ shows that the degree-$q$ Walsh coefficients of each section are proportional to the row $(\phi_v(X_i))_{|v|=q}$. The row span has rank at most $N$. Its expected projector has equal diagonal entries by permutation symmetry, each at most $N/P$. The squared distance from the true coefficient vector to this span proves the bound, even with fitted radial scales and coefficients.

If the archive supplies $u$, the coefficient $N^{-1}\sum_i\phi_u(X_i)Z_i$ has exact risk $\psi_1(a)/N$. If an independent archive decoder supplies a possibly wrong index, clipping this estimate to $[-b,b]$ for $|\beta|\le b$ gives risk at most $\psi_1(a)/N+2b^2 P(\hat u\ne u)$. This connects archive quality to prediction. Gains require the upper bound to fall below the radial floor. At $d=150,q=2,N=28$ the floor is $0.99749\beta^2$.

This statement covers constant-mean, target-section radial log-GP predictors. It excludes ARD, a nonconstant transferred mean, extra centers, nonlinear outputs and adaptive designs. Compare with [invariant kernel theory](https://arxiv.org/abs/2102.13219). Do not claim an impossibility for entire software packages.

## Adversarial archives can erase support information

For identical weak, fair-sign source tasks let $P_u,P_v$ denote clean task laws and suppose iid Huber contamination $(1-\epsilon)P+\epsilon Q$. The two contamination classes intersect if $\operatorname{TV}(P_u,P_v)\le\epsilon/(1-\epsilon)$. A common density can then cover $(1-\epsilon)\max(p_u,p_v)$ and fill the remaining mass.

The second moment in the proof of Theorem 1 and the triangle inequality through the common reference give $\operatorname{TV}(P_u,P_v)\le\sqrt{e^{n(n-1)t^2}-1}$. In that overlap regime even infinite archives cannot discriminate the two supports uniformly. This is an adversarial construction allowing arbitrary bad task distributions. A fixed fraction of known sign flips is a different experiment.

---

# Theorem 2 · Day-one sign reversal

Fix $d=150$, independent sign scores and $\phi=z_1z_2$ on the first two ordered modes. The archive always contains 24 positive tasks, $g_s=b\phi$. Give the estimator $b$, $\phi$ and $f=0$ if desired. Withhold the target sign and its contamination label. The targets are $g_\pm=\pm b\phi$, with $Y\mid z\sim N(0,e^{g_\pm(z)})$. All other variables are irrelevant. Reference signals $b=0.05$ and $0.40$ separate the weak and strong regimes in the same construction.

Define $R_\pm=(E_\pm\|\widehat g-g_\pm\|_{L^2(\nu)}^2)^{1/2}$. Put $q=r$ for all responses or $q=r-1$ for sample variances alone. For every estimator and even adaptive site choices on this cube,

$$
A=(\cosh b)^{-Nq/2},\qquad R_++R_-\ \ge\ 2b A .
$$

**Proof.** At every site the conditional affinity is $(\cosh b)^{-q/2}$ independent of the chosen sign. Iterated integration over the common design policy gives $A$. Multiply the triangle inequality $2b\le\|\widehat g-g_+\|+\|\widehat g-g_-\|$ by $\sqrt{p_+p_-}$ and integrate. Apply Cauchy–Schwarz separately to the two terms.

The exact baseline $g=0$ has $R=b=\operatorname{SD}_\nu(g)$. Even with raw data, $R_+\le0.75b$ at $b=0.05$ forces $R_-/b\ge1.2104$ for $(N,r)=(16,2)$ and at least $1.1148$ for $(28,4)$. The proposed 0.05 allowance fails **if** the reference is this cold predictor and the scale is that population SD. The packet has not defined the SD or these exact comparators.

## An exact decision and estimation control

For balanced designs let $T_i=qS_i^2$ for contrasts or $T_i=\sum_jY_{ij}^2$ for raw data. The log likelihood ratio is $\Lambda=\sum_i\phi_i[\sinh(b)T_i-qb]$. With prior probability $p$ on the positive sign the Bayes estimate is $b\phi\tanh[(\operatorname{logit}p+\Lambda)/2]$. Varying $p$ gives the supported squared-risk frontier.

With equal odds the minimax sign error is $F_{k,k}(e^{-2b})$, where $k=Nq/2$ and $F$ is the F-distribution CDF. This follows by comparing two independent scaled chi-squares with equal degrees of freedom and using symmetry. At $(16,2,0.05)$ error is **0.44549** from contrasts and **0.42197** from raw data. For upper Gaussian 95% VaR the regret per error is $2\Phi^{-1}(0.95)\sinh(b/2)$.

---

# Theorem 3 · A defensible protection rule

Condition on any archive fixed before observing the target, including one that is entirely adversarial. At step $i$, the site and batch size are predictable, fresh sample variances have the stated Gamma law, and each mask forecasts a log variance $h_{bi}$ using only earlier observations and the current site. Suppose truth and forecasts lie in a common interval of width $L$. The interval must cover truth by assumption. Clipping predictions alone cannot ensure it.

Use $\ell_i$ from the observation model, $U=e^L$ and $0<\eta\le[2U\max(1,a_{\max})]^{-1}$. This is generalized aggregation of EB forecasts. The weights are not posterior probabilities of transfer.

$$
w_{bi}=\frac{\pi_b\exp\{-\eta\sum_{j<i}\ell_j(h_{bj})\}}
{\sum_c\pi_c\exp\{-\eta\sum_{j<i}\ell_j(h_{cj})\}},
\qquad m_i=\sum_b w_{bi}h_{bi}.
$$

Write $D_i(h)=a_i[e^{g_i-h}-1-(g_i-h)]$, the conditional Gamma KL divergence. Then

$$
E\sum_i D_i(m_i)\le
\min_b\left\{E\sum_iD_i(h_{bi})+\frac{\log(1/\pi_b)}{\eta}\right\}.
$$

**Proof.** Suppress $i$ and condition on the past. Put $z=e^{g-h}$, $c=1-\eta e^{g-m}\ge1/2$. The Gamma moment generating function gives

$$
F(h)=E e^{\eta[\ell(m)-\ell(h)]}
=e^{a\eta(m-h)}(c+\eta z)^{-a},\quad
\frac{F''}{F}=\frac{a\eta\{a\eta[(1-\eta)z-c]^2-cz\}}{(c+\eta z)^2}.
$$

The squared bracket divided by $cz$ is at most $\max(z/c,c/z)\le2U$. Thus $F$ is concave, $\sum_b w_b F(h_b)\le F(m)=1$, and Jensen's inequality on the log gives expected loss at most the expected negative log of the weighted likelihood update divided by $\eta$. Telescope normalizers and subtract the expected true score.

**Boundary.** The cold penalty per step averages to $\log(1/\pi_0)/(\eta N)$. For $L=1$, $a_{\max}=1.5$, $\pi_0=1/2$, $N=16$ and maximal $\eta$, this is about **0.353 nats**. For iid sites and fixed $r$, convexity bounds fresh-site risk of the average of prefix forecasts against the average expert trajectory. The guarantee does not apply to a final refit, individual paths, counterfactual search histories, terminal RMSE or VaR. Laplace forecasts can enter as experts because only predictability and range are required.


---

# Phase 0 · Controls that can falsify the idea

## Run the sign test before a BO comparison

Use balanced sites and the same archive in both worlds. Hide the target sign in metadata, seeds, file names and normalization. Keep training randomness independent from evaluation panels. At weak signal, gains that violate the joint bound beyond sampling uncertainty indicate leakage, changed estimands or a scoring bug. At $b=0.40$ the exact contrast sign errors are 0.13941 at $(16,2)$ and 0.00548 at $(28,4)$. Persistent wrong-way borrowing here is actionable. A tie with the one-dimensional oracle on this test is sufficient.

Next give mains a stable signed effect and randomize only the pair sign, then reverse their roles. Add a support shift with matched marginal variance. This is the decisive test of *partial* transfer beyond a global weight. Cross source depth and task count at fixed archive cost. Separate independent sign changes, coherent wrong tasks, wrong support and random outliers at 0%, 25%, 50% and 100%. Do not let a contamination label pick a prior.

## Start with inexpensive controls

1. Pooled target variance, archive-only prediction, target-only prediction, unconditional pooling, a global warm/cold mixture and an oracle informed of the transferable blocks.
2. A frozen archive log-variance score $u$ recalibrated on the target as $g=\alpha+\beta u$, with signed, ridge-regularized $\beta$. For fixed $\beta$, $\hat\alpha=\log[\sum_i a_i S_i^2e^{-\beta u_i}/\sum_i a_i]$. This leaves one convex scalar fit. Include a two-slope version using separate main and interaction scores. It can reverse signs.
3. A common-basis Gamma ridge or spline regression, matched Gamma SKIM-FA/OAK, and a source random-effects regression with the identical archive. On ordered data add truncated DCT and training-only FPCA with the same downstream fit.
4. Add [DSP](https://proceedings.mlr.press/v235/hvarfner24a.html) and [MLE/MSR](https://proceedings.mlr.press/v267/papenmeier25a.html), [hetGP](https://www.jstatsoft.org/article/view/v098i13), [bhetGP](https://arxiv.org/abs/2507.07815), sparse ARD and transferable GP controls. State where RGPE, SHGP and SAAS were adapted to predict variance. Compare their variance fits on the same response and likelihood where possible. Run the native joint methods with access to raw data as well.

The named BO studies do not prove failure on this experiment. [Gramacy's publication list](https://bobby.gramacy.com/papers/) lists bhetGP as forthcoming in *Statistical Science*. The earlier dating in the scan should be corrected.

---

# Phase 0 · Conditions for a production build

## P0 · Freeze before the first comparison

**Budget and independence.** Specify sites, paid replications, histories, failed fits, source sites and replications per task, reuse of randomness, tuning budget and archive construction. Compare $16\times2$ with $8\times4$ and $28\times2$ with $14\times4$ at equal cost. Also retain the planned fixed-site factorial to separate site coverage from replication. Under the contrast likelihood use independent batches. Correlated scenarios across sites require a joint likelihood or a separate sensitivity analysis.

**Loss and truth.** Evaluate integrated squared log-variance error on independent sites with analytic truth or a separately costed, high-precision reference. Log of a noisy variance estimate needs bias control. Use a single decision task, such as minimizing true 95% cost VaR on a fixed candidate set. Estimate truth on an independent panel and quantify Monte Carlo uncertainty in both the winner and comparator. Keep mean models identical and add an oracle-mean diagnostic.

**Model validity.** Heavy traffic can produce atoms at zero, skewness and fat tails. For iid outputs with a finite variance the expected Gamma score still targets $\log v$ since $ES^2=v$, but exact uncertainty and Theorem 3 require the Gamma experiment. Two laws with identical mean and variance can have different quantiles. Compare direct quantile or exceedance prediction in that setting. An $L^2$ residual of size $\epsilon$ can be $\epsilon/\sqrt p$ on a set of mass $p$. Do not turn it into a pointwise safety floor.

## P1 · Evidence required for escalation

Use independent archive–target blocks as inference units. Keep route selection, pilot exploration and confirmation disjoint. Report effect sizes and paired uncertainty, including adverse tails. For a 25% root-of-aggregate-MSE reduction, test $E[L_{\rm new}-0.5625L_{\rm ref}]<0$ with squared losses. Define the harm denominator in advance and require a one-sided upper confidence bound below the margin. Control selection and multiplicity for separate claimed wins. Prior retention is a diagnostic.

**Go** if the structured model adds material value over signed two-slope and global controls on partial shifts and an independent operational family, within a powered harm margin. **Pivot** to the information limit if simple controls tie. **Kill** the safety claim if the real simulator violates the likelihood or the decision benefit disappears. Synthetic noise added to a deterministic engineering benchmark is a stress test only. No pilot or cluster run was conducted in this review.

