ORIGIN_GENESIS.md文档01_literature_and_competitors.md文档02_competing_routes_and_pilot.md文档

You are acting as a hostile Senior Area Editor for Operations Research / JMLR / Technometrics doing a pre-coding novelty, theory, and killer-flaw stress-test on a brand-new standalone Paper 4 ("Four Structural Meta-Priors for High-Dimensional Heteroscedastic Simulation Surrogates & Transfer", cleanly disjoint from Paper 1 SC-OLH-KG on 12D psi + 3-slot certification, Paper 2 OptSet-Loc on MILPs, and Paper 3 on binary moments).

Repository: https://github.com/erzhu419/KG_op (branch: paper4/four-meta-priors, commit: bbf6dabe7f654301a14007005e763d64952ef4de, subfolder: MetaPrior_FourPillars/).

Three concise documents are attached:
1. `ORIGIN_GENESIS.md`: Original July 2026 first-principles vision + exact code-level forensic post-mortem of the 6 mutations that killed the Nov 22 `v2_or` implementation.
2. `01_literature_and_competitors.md`: 2024-2026 SOTA scan (Hvarfner VanillaBO ICML'24 / Papenmeier ICML'25, OAK Lu et al. ICML'22, hetGP/bhetGP Patil-Gramacy 2024-2025, SAASBO, RGPE/SHGP).
3. `02_competing_routes_and_pilot.md`: Clean-slate restart vs. Nov 22 continuation, 3 competing candidate routes (Route A: Unified 4-Pillar LF-OAK-HVD; Route B: Uncompressed Trajectory-Field LF-OAK; Route C: Minimal Variance-First Spectral-Orthogonal EB), and our Phase-0 falsification pilot.

Please deliver a ruthless, constructive, mathematically concrete verdict answering ALL 4 questions in Section 3 of `02_competing_routes_and_pilot.md`:
1. **Restart vs. Continue & Route Selection (Route A vs B vs C, or clean fusion)**: Which single route gives the highest Tier-S publication odds with ZERO "kitchen-sink" risk and ZERO overlap with Paper 1? Explicitly tell us if any of the 4 pillars should be fused, redefined, or pruned BEFORE coding.
2. **Mathematical & Algorithmic Killer-Flaw Audit**:
   - Exact likelihood for the heteroscedastic variance channel at small replications $r \in \{2,4\}$: Gaussian approximation on bias-corrected $\log S_i^2$ vs. exact Gamma/chi-square Laplace-approximated log-variance GP on $S_i^2 \sim \frac{v(x_i)}{r_i-1}\chi^2_{r_i-1}$?
   - Exact $O(d)$ Newton-Girard OAK + pairwise interaction transfer without $O(d^2)$ blowup or noisy hard pruning.
   - Exact mathematical non-redundancy of Pillar 4 (low-frequency spectral smoothness) vs. standard Matérn smoothness.
   - Exact component-wise Empirical-Bayes shrinkage formula (eliminating the Nov 22 `145/172` $n=0$ suicide-release bug AND surviving 25%-100% adversarial negative transfer).
3. **Deep, Provable Theorem Set (2-3 non-trivial theorems)**: Propose exact theorem statements/assumptions that would impress an OR/JMLR referee (NOT textbook corollaries!).
4. **Phase-0 Falsification Pilot & Sharpest Day-1 Counterexample**: Identify any loopholes or easy baselines in our pilot design, and specify the single sharpest counterexample we must test on Day 1 to prove (or kill) this direction fast.

Please format your response cleanly with a clear Go/Pivot/Kill verdict, exact math equations, and prioritized P0/P1 pre-coding requirements.

# Paper 4 — Senior Area Editor ruling

## **PIVOT — Conditional GO for Phase 0. NO-GO for the current four-pillar proposal.**

I verified that all three attachments match [commit bbf6dabe](https://github.com/erzhu419/KG_op/tree/bbf6dabe7f654301a14007005e763d64952ef4de/MetaPrior_FourPillars/workflow/01_brainstorm) exactly. I also inspected the relevant legacy implementation separately on the Paper 1 integration branch and checked the closest competing literature.

**My recommendation is a clean-slate restart around Route C, incorporating a restricted version of Route A's covariance model.**

The most promising discovery is a distinction missing from the current proposal. An archive can identify **which functional components influence simulation variance while providing misleading information about the direction of their effects**. These two forms of transfer have different information requirements, different failure modes and potentially different optimal replication allocations.

That distinction could sustain an independent paper.

The complete 13-page review includes the mathematical derivations, proof arguments, algorithm specification and revised experimental protocol.

---

# 1. Route selection and novelty verdict

| Route | Editorial assessment | Decision |
| --- | --- | --- |
| A — Unified LF-OAK-HVD | Excessive simultaneous claims, weak attribution of novelty, substantial implementation risk | **KILL as flagship** |
| B — Trajectory-field LF-OAK | Defensible physical motivation, vulnerable to FPCA and representation-only explanations | **Retain as application** |
| C — Variance-first transfer | Clear statistical bottleneck, independently falsifiable contribution, strongest theory potential | **GO after redesign** |

My proposed working title is:

> **When Can Simulation Experiments Share a Variance Surface? Structural Transfer under Limited Replication**

### The literature scan misses a potentially fatal competitor

**Agrawal and Broderick, JMLR 2023, SKIM-FA** already provides sparse orthogonal functional ANOVA, nonlinear interactions and linear-in-dimension kernel evaluation. Theorem 2 and Corollary 3 derive essentially the weighted pairwise kernel being proposed here. [jmlr.org](https://www.jmlr.org/papers/v24/21-1403.html?utm_source=chatgpt.com)

The other proposed ingredients also have substantial precedent.

| Proposed contribution | Existing precedent |
| --- | --- |
| Orthogonal additive GP | Lu et al., ICML 2022. [proceedings.mlr.press](https://proceedings.mlr.press/v162/lu22b.html?utm_source=chatgpt.com) |
| Bias-corrected log variance and trigamma noise | Wang and Chen, WSC 2016, §3.2. [informs-sim.org](https://informs-sim.org/wsc16papers/029.pdf?utm_source=chatgpt.com) |
| Gamma sample-variance likelihood combined with GP mean | Boukouvalas, Eq. 4.19. [publications.aston.ac.uk](https://publications.aston.ac.uk/id/eprint/39333/2/Boukouvalas_Alexis_2010.pdf?utm_source=chatgpt.com#page=76) |
| Risk-aware optimization with unknown mean and variance | RAHBO, NeurIPS 2021, and ERAHBO, RLJ 2026. [papers.nips.cc](https://papers.nips.cc/paper/2021/hash/8f97d1d7e02158a83ceb2c14ff5372cd-Abstract.html?utm_source=chatgpt.com) |
| Robust borrowing through historical-prior mixtures | Schmidli et al., Biometrics 2014. [Wiley Online Library](https://onlinelibrary.wiley.com/doi/abs/10.1111/biom.12242?utm_source=chatgpt.com) |

A referee can reasonably describe the current Route A as an assembly of established methods.

The remaining contribution must explain **when structural variance transfer is statistically possible, what an archive must contain, and how much protection against incorrect transfer costs.**

### Disposition of the four pillars

| Pillar | Pre-coding decision |
| --- | --- |
| P1. Low-order ANOVA | **Keep.** Restrict initially to main effects and pairs. |
| P2. Orthogonality | **Fuse with P1.** It is the identification convention for the covariance model. |
| P3. Invariant sparsity | **Redefine.** Separate support transfer, signed-effect transfer and target-only estimation. Remove causal-invariance language. |
| P4. Spectral smoothness | **Demote to an optional domain-specific hypothesis.** Disable on unordered inputs. |
| Shared mean–variance structure | **Remove as a requirement.** Keep the mean model common across variance comparisons. |
| Residual-energy certification | **Kill immediately.** The proposed justification is mathematically insufficient. |

**Venue positioning:** Technometrics is the most natural initial target. JMLR becomes credible with a matching information-theoretic characterization and a computational method that exploits it. Operations Research requires an additional consequential simulation-design or operational-decision contribution.

For Paper 1 isolation, exclude its exposure map, simulator families, historical data, acquisition policies, certification cascade, proofs and implementation. A fresh directory alone cannot guarantee editorial independence.

---

# 2. Mathematical and algorithmic killer-flaw audit

## 2.1 P0 — Use the exact Gamma likelihood

Assume conditionally independent Gaussian simulation replications

$$
Y_{ij}\mid x_i\sim N(f_i,e^{g_i}),
\qquad g_i=\log v(x_i).
$$

Define

$$
\nu_i=r_i-1,\qquad a_i=\frac{\nu_i}{2},
\qquad S_i^2=\frac{\sum_j(Y_{ij}-\bar Y_i)^2}{\nu_i}.
$$

Then

$$
\boxed{
S_i^2\mid g_i
\sim\operatorname{Gamma}
\left(a_i,\ \mathrm{rate}=a_i e^{-g_i}\right)
}
$$

The negative log likelihood, up to constants, is

$$
\ell_i(g_i)=a_i(g_i+S_i^2e^{-g_i}).
$$

Its derivatives are particularly convenient.

$$
\ell_i'=a_i(1-S_i^2e^{-g_i}),
\qquad
\ell_i''=a_iS_i^2e^{-g_i}>0.
$$

With fixed proper Gaussian priors, the conditional posterior has a unique mode.

**Use exact Gamma likelihood with Laplace posterior approximation.** Validate the approximation against numerical integration or posterior sampling on a small predefined panel.

The corrected log-variance observation remains useful as a baseline.

$$
Z_i=\log S_i^2-\psi(a_i)+\log a_i,
$$

$$
E[Z_i]=g_i,\qquad
\operatorname{Var}(Z_i)=\psi_1(a_i).
$$

There are two errors in the current documents.

| Replications | Exact log-variance noise variance |
| --- | --- |
| $r=2$ | $\pi^2/2=4.934802$ |
| $r=4$ | $\pi^2/2-4=0.934802$ |

- The literature document's lower endpoint of approximately 1.64 is incorrect for $r=4$.
- Route A divides $S_i^2$ by $r_i-1$ again. If $S_i^2$ already denotes unbiased sample variance, this introduces a systematic $-\log 3$ error at four replications.

One further qualification is essential. The contrast-only likelihood discards information about variance carried by the sample mean. Its Fisher information for $g_i$ is $(r_i-1)/2$, compared with $r_i/2$ when the true mean is known.

Include an exact joint-likelihood challenger. The primary contrast-only experiment is justified by robustness to unknown site-specific means.

## 2.2 P0 — Exact linear-time pairwise covariance requires restricted transfer

For a scalar kernel, define the OAK projection

$$
q_j(s,t)=k_j(s,t)-
\frac{m_j(s)m_j(t)}{c_j},
$$

where

$$
m_j(s)=\int k_j(s,z)d\nu_j(z),
\qquad c_j=\int m_j(s)d\nu_j(s).
$$

Normalize each nondegenerate projected kernel to unit integrated diagonal.

For pairwise interactions, impose nonnegative factorized weights

$$
w_{jk}=\sum_{\ell=1}^{R}
\gamma_\ell b_{\ell j}b_{\ell k}.
$$

Then the exact pairwise kernel is

$$
\boxed{
K_I=
\frac12\sum_{\ell=1}^{R}\gamma_\ell
\left[
\left(\sum_j b_{\ell j}q_j\right)^2
-\sum_j b_{\ell j}^2q_j^2
\right].
}
$$

This costs $O(Rd)$ per kernel entry, with dense fitting costing approximately

$$
O(RdN^2+N^3)
$$

per factorization cycle.

Start with $R=1$. Give interactions separate loadings from main effects. Otherwise strong heredity can suppress a pure interaction with zero marginal effects.

**The hard limit:** arbitrary independent transfer probabilities for all 11,175 pairs cannot generally be represented or evaluated in linear dimension. Newton–Girard accelerates a structured parameterization. It does not eliminate the information content of an unrestricted pair matrix.

### An additional orthogonality flaw

A DCT of independent uniform coordinates generally produces dependent coordinates.

For centered iid uniform $U,V$, let

$$
Z_\pm=(U\pm V)/\sqrt2.
$$

Then

$$
\operatorname{Cov}(Z_+^2,Z_-^2)
=
\frac{EU^4-3(EU^2)^2}{2}\ne0.
$$

Consequently, the proposed spectral transform can invalidate the product-measure orthogonality argument.

Either generate feasible schedules from independent spectral coefficients or explicitly distinguish the product reference measure from the actual deployment distribution.

## 2.3 P0 — Pillar 4 is conditionally non-redundant

Consider standardized ordered modes and two functions

$$
g_L(z)=bz_1,\qquad g_H(z)=bz_d.
$$

They have identical scalar smoothness. An exchangeable scalar Matérn prior treats them symmetrically.

An ordered spectral prior

$$
\lambda_j\propto(1+\omega_j^2)^{-s}
$$

assigns expected component energy ratio

$$
\frac{E\|g_d\|^2}{E\|g_1\|^2}
=\frac{\lambda_d}{\lambda_1}.
$$

That is genuine additional structure concerning sensitivity to input frequency.

However, if you fit unrestricted coordinate scales

$$
p_j=\lambda_j a_j,\quad a_j>0,
$$

the learned $a_j$ can absorb every spectral weight. Pillar 4 then becomes a reparameterization.

Require fixed spectral ratios or restricted residual scales. Test four controls under equal total prior variance.

1. Raw-coordinate OAK.
2. DCT-coordinate OAK with flat weights.
3. DCT-coordinate OAK with spectral decay.
4. DCT-coordinate OAK with permuted spectral decay.

This separates the benefit of the basis from the benefit of frequency ordering.

## 2.4 P0 — Replace the release switch with blockwise borrowing

I independently inspected [the legacy posterior implementation at 794ddcb4](https://github.com/erzhu419/KG_op/blob/794ddcb4289fc860a12af5b08fa73ffe79007584/SC-OLH-KG/v2_or/models/tempered_hvd_posterior.py).

The historical diagnosis needs qualification.

- Lines 383–396 explicitly return zero shape release for empty data and fewer than four observations.
- Lines 684–718 construct the statistic using fitted observation variances.
- Lines 730–739 allow either head to trigger a target-only variance refit at threshold 0.65.
- Lines 771–807 continue blending source and target mean structures.

The reported 145/172 statistic therefore requires distinguishing **zero subsequent search steps** from **zero target observations**. I have not independently reproduced that historical ledger or established that the November code was identical.

Also, changing $m$ to $m-2$ in

$$
\lambda=\left[1-\frac{m}{Q}\right]_+
$$

actually **increases release** for fixed $Q$. That substitution cannot repair the mechanism.

### Recommended replacement

Use two blocks, $j\in\{M,I\}$, for mains and interactions. Give each three possible source-informed states.

| State | Prior mean | Prior covariance |
| --- | --- | --- |
| Cold | $0$ | $K_j^0$ |
| Structure only | $0$ | $\mathcal N[V_j+m_jm_j^\top]$ |
| Signed transfer | $m_j$ | $V_j$ |

Here $m_j$ is the archive mean function, $V_j$ includes task variability and source-estimation uncertainty, and $\mathcal N$ normalizes prior energy.

There are only nine joint configurations.

For configuration $b$, define

$$
Z_b=\int L(g)\,dN(g;m_b,K_b),
$$

$$
\bar g_b=E_b[g_X\mid D].
$$

The exact source-fitted EB model weights are

$$
\boxed{
w_b=\frac{\pi_bZ_b}{\sum_c\pi_cZ_c}.
}
$$

The corresponding component posterior mean is

$$
\boxed{
\widehat g_j(x)=
\sum_b w_b
\left[
m_{jb}(x)+
K_{jb}(x,X)K_b^{-1}
(\bar g_b-m_b)
\right].
}
$$

All components enter the total covariance, including residual uncertainty.

At genuinely empty target data, $Z_b=1$, so $w_b=\pi_b$ exactly. There is no release statistic to malfunction.

For the initial pilot, I would allocate prior probability $1/2$ to all-cold and $1/16$ to each remaining configuration. This is a conservative experimental choice, subject to ablation.

These posterior probabilities alone do not guarantee adversarial safety. The third theorem below provides a defensible alternative outer weighting rule.

---

# 3. Three theorem candidates worth pursuing

The proposed minimax collapse of generic hetGP, unrestricted James–Stein dominance and certified risk regret should all be withdrawn.

I would replace them with the following results. The accompanying review supplies the derivations and proof arguments. Their mathematical novelty still requires a dedicated prior-art review.

## Theorem 1 — Information threshold for structural variance transfer

**This is the strongest candidate for the paper's central result.**

Let $X$ have independent uniform sign coordinates, with $P$ candidate Walsh components

$$
\phi_u(X)=\prod_{j\in u}X_j.
$$

Suppose each source task shares the unknown active component $u$, with

$$
g_s(x)=\sigma_s b\phi_u(x),
\qquad \sigma_s\in\{-1,+1\},
$$

where task signs are independent and $E\sigma_s=\tau_s$.

Let $n_s$ be source sites and $a_s=(r_s-1)/2$. For the two Gamma observation densities $p_+,p_-$, define

$$
m=\frac{p_++p_-}{2},
\qquad
t_s=E_m\left[
\left(\frac{p_+-p_-}{p_++p_-}\right)^2
\right].
$$

Their exact affinity gives

$$
1-(\cosh b)^{-a_s}
\le t_s\le
2[1-(\cosh b)^{-a_s}].
$$

Define

$$
J_s=\min\left\{
n_st_s,\;
\tau_s^2n_st_s+n_s(n_s-1)t_s^2
\right\},
\qquad J=\sum_s J_s.
$$

For known amplitude, known sign laws, independent tasks and iid designs, the minimax support error satisfies

$$
\boxed{
\left[1-\frac{J+\log2}{\log P}\right]_+
\le
\inf_{\hat u}\sup_u P_u(\hat u\ne u)
\le
\min\{1,(P-1)e^{-J/128}\}.
}
$$

The lower bound follows from the exact second moment of the sign-mixture likelihood ratio and Fano's inequality. The upper bound follows from pairwise Hellinger separation and likelihood comparison.

### Why this result matters

At weak signal with equal source sizes,

| Source structure | Available information order |
| --- | --- |
| Consistent signed effects | $Mnab^2$ |
| Shared support, random signs | $Mn(n-1)a^2b^4$ |
| Random signs, one site per task | **Exactly zero** |

This exposes a crucial variable missing from the pilot. **The number of source tasks is insufficient to describe archive quality.**

For illustration, with 24 sources, 16 sites each, two replications, $b=0.1$, fair independent signs and $P=\binom{150}{2}$, the lower bound on archive-only support error exceeds **91%**.

No horseshoe prior can manufacture the missing information.

### A narrower GP separation is also provable

On the same cube, any target-centered isotropic kernel predictor of degree-$q$ signal $g=\beta\phi_u$ satisfies

$$
E\|\hat g-g\|_{L^2}^2
\ge
\beta^2\left(1-\frac{N}{\binom dq}\right)_+.
$$

The proof uses the rank of the degree-$q$ Walsh projection of the kernel sections.

If an independent archive identifies $u$, the simple estimator

$$
\hat\beta=N^{-1}\sum_i\phi_u(X_i)Z_i
$$

has risk $\psi_1(a)/N$.

This provides a genuine model-class separation under explicit assumptions. It excludes unrestricted ARD, nonconstant transferred means and adaptive designs. Therefore it cannot establish blanket failure of hetGP or every DSP implementation.

## Theorem 2 — Unavoidable cost of negative-transfer protection

Let the entire archive favor $g=b\phi$, while the target is one of

$$
g_+=b\phi,\qquad g_-=-b\phi,
$$

with $\phi(x)\in\{-1,1\}$.

Define root integrated risks

$$
R_\pm=
\left(E_\pm\|\hat g-g_\pm\|_{L^2}^2\right)^{1/2}.
$$

Then even with known mean, known active component, unlimited source accuracy and adaptive target design,

$$
\boxed{
R_++R_-\ge
2b(\cosh b)^{-Nr/2}.
}
$$

For variance-only observations, replace $r$ by $r-1$.

This follows by integrating the triangle inequality against the geometric mean of the two experiment densities.

It immediately rules out the desired universal combination of large clean gains and negligible adversarial harm for sufficiently weak effects.

## Theorem 3 — Protected Gamma-risk aggregation

Let the nine configurations produce predictable log-variance estimates $h_{bi}$. Assume truth and forecasts lie within a known interval of width $L$.

Set

$$
\eta\le
\frac{1}{2e^L\max(1,a_{\max})}
$$

and use

$$
w_{bi}\propto
\pi_b\exp\left(
-\eta\sum_{j<i}\ell_j(h_{bj})
\right),
\qquad
m_i=\sum_bw_{bi}h_{bi}.
$$

Define the exact conditional Gamma KL risk

$$
D_i(h)=a_i[e^{g_i-h}-1-(g_i-h)].
$$

Then, conditional on any archive fixed before the target experiment,

$$
\boxed{
E\sum_i D_i(m_i)
\le
\min_b
\left\{
E\sum_iD_i(h_{bi})
+\frac{\log(1/\pi_b)}{\eta}
\right\}.
}
$$

The proof uses the Gamma moment-generating function to establish a conditional concavity inequality, followed by telescoping the aggregation normalizers.

This holds even when every historical task is adversarial.

The guarantee is for cumulative predictive Gamma risk. It does not extend automatically to a terminal posterior, individual sample paths, VaR regret or a 0.05 SD margin.

Use this protected aggregation rule **instead of** the exact evidence weights when making the sequential protection claim. Do not multiply the two.

---

# 4. Phase-0 falsification pilot

## The single sharpest Day-1 counterexample

**Run the following experiment before implementing the operational simulators.**

| Parameter | Specification |
| --- | --- |
| Dimension | $d=150$ |
| Active component | $\phi=z_1z_2$, first two low-frequency sign modes |
| Mean | $f=0$, known |
| Sources | 24 identical positive variance surfaces |
| Target A | $g_+=b\phi$ |
| Target B | $g_-=-b\phi$ |
| Signal | $b=0.05$ and $0.40$ |
| Budget | $N=16,28$, $r=2,4$ |
| Design | Balanced over $\phi=\pm1$ |

This experiment eliminates representation error, unknown support, high-frequency misspecification and non-Gaussian noise. It also tests pure interactions that strong heredity can destroy.

The target world is hidden. Both worlds receive the identical archive.

### The proposed safety criterion is already mathematically vulnerable

Use the cold constant predictor $g=0$, whose RMSE equals $b=\operatorname{SD}_{\nu}(g)$.

For $b=0.05$, suppose your method achieves the requested 25% clean RMSE improvement.

$$
R_+\le0.75b.
$$

Theorem 2 then implies the following, even granting access to all raw observations.

| Target budget | Minimum adversarial RMSE relative to cold | Minimum deterioration |
| --- | --- | --- |
| $16\times2$ | $1.2104$ | **21.04%** |
| $16\times4$ | $1.1716$ | **17.16%** |
| $28\times2$ | $1.1812$ | **18.12%** |
| $28\times4$ | $1.1148$ | **11.48%** |

Under this explicitly defined cold comparator and SD normalization, the requested 5% tolerance is impossible.

The packet currently leaves the SD denominator undefined, so this is a counterexample to a natural interpretation of the proposed guarantee.

### Exact oracle benchmark

For balanced designs using sample variances alone, the minimax probability of selecting the wrong sign is

$$
P_{\rm err}=F_{k,k}(e^{-2b}),
\qquad
k=\frac{N(r-1)}2,
$$

where $F_{k,k}$ is the F-distribution CDF.

| Signal | $N=16,r=2$ | $N=28,r=4$ |
| --- | --- | --- |
| Weak, $b=0.05$ | **44.55%** | **37.37%** |
| Strong, $b=0.40$ | 13.94% | 0.55% |

These are analytically calculated benchmarks. They are not experimental outcomes.

If the implementation appears to evade the weak-signal information limit, investigate leakage. If it continues borrowing in the wrong direction under strong signal, kill the transfer mechanism.

## The cheapest baseline most likely to destroy Route C

Take the archive's predicted log-variance function $u(x)$. Fit only

$$
g(x)=\alpha+\beta u(x)
$$

on the target, allowing **negative** $\beta$.

Under the exact Gamma likelihood,

$$
\hat\alpha(\beta)=
\log\left[
\frac{\sum_i a_iS_i^2e^{-\beta u_i}}
{\sum_i a_i}
\right].
$$

This leaves a one-dimensional convex optimization problem.

Also implement its two-slope extension,

$$
g(x)=\alpha+\beta_Mu_M(x)+\beta_Iu_I(x).
$$

If this matches the full GP on independent partial-shift experiments, the proposed component-transfer machinery has failed its strongest incremental-value test.

## Remaining pilot corrections

The original comparison set should be retained for later confirmation. Phase 0 should first spend resources on the following controls.

- Pooled constant variance and target-only variance.
- Signed one-slope and two-slope Gamma recalibration.
- Likelihood-matched SKIM-FA, OAK and Gamma ridge.
- Global borrowing versus separate main/interaction borrowing.
- DCT-flat, DCT-decay, permuted-decay and FPCA.
- DSP and the MLE/MSR approach identified by Papenmeier et al. Their study emphasizes initialization and local exploration, and does not establish the claimed heteroscedastic failure. [proceedings.mlr.press](https://proceedings.mlr.press/v235/hvarfner24a.html?utm_source=chatgpt.com)

The original real-simulator proposal also contains a serious validity problem. Heavy-traffic simulations can produce skewness, atoms at zero and heavy tails. In those cases Gamma inference loses its exact interpretation, and the first two moments do not identify VaR or CVaR.

Include direct quantile or exceedance estimation and independently generated high-precision evaluation panels.

---

# 5. Final pre-coding requirements

## P0 — Blocking requirements

| ID | Requirement |
| --- | --- |
| P0-01 | Restart independently. Freeze a variance-first research question. |
| P0-02 | Correct the sample-variance definition and trigamma values. |
| P0-03 | Add SKIM-FA and signed Gamma recalibration controls. |
| P0-04 | Specify the final-coordinate reference measure and interaction factorization. |
| P0-05 | Separate structural borrowing from signed borrowing. Eliminate threshold-based global release. |
| P0-06 | Specify source-site counts, replication counts and archive-generation costs. |
| P0-07 | Replace unconditional negative-transfer dominance with the information limit and a precise oracle inequality. |
| P0-08 | Remove residual-energy certification and unsupported Gaussian tail guarantees. |
| P0-09 | Run the sign-reversal experiment first. |

## P1 — Required before escalation

- Compare equal simulation expenditure, including $16\times2$ versus $8\times4$ and $28\times2$ versus $14\times4$.
- Use independent archive–target blocks as statistical units.
- Separate development, route selection and untouched confirmation.
- Replace the 60% retained-weight requirement with predictive and decision outcomes.
- Predefine the harm scale and test noninferiority using one-sided confidence bounds.
- Require a material incremental gain over the two-slope comparator in a genuinely heterogeneous partial-transfer setting.

---

## Final editorial decision

| Decision | Ruling |
| --- | --- |
| Continue November v2_or | **KILL** |
| Original four-pillar flagship | **KILL** |
| Clean Route C with restricted A covariance | **GO — Phase 0 only** |
| Universal adversarial dominance theorem | **KILL** |
| Structural-transfer information threshold | **Highest research priority** |
| Production implementation | **HOLD** |

The most valuable research question is now considerably sharper.

**Given a fixed budget of historical and target simulation replications, when can we learn shared variance structure, when can we trust its direction, and what is the unavoidable price of protecting against misleading historical evidence?**

I would build Paper 4 around that question. The original four structural priors become candidate mechanisms for answering it.

No repository changes or cluster experiments were performed during this review.

Paper4_Ruling.pdfPDF打开文件Paper4_Ruling.md文档打开文件
