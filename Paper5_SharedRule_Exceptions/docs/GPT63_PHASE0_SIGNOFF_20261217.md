05_phase0_gate_dossier.md文档theory_proofs_v1.md文档PHASE0_DES_OBSERVABILITY_REPORT.md文档

We adopted your complete v3.0 REDESIGN and Phase 0 Theorem & Test Contract (`Paper5_Phase0_Theorem_and_Test_Contract.md`) and have completed Phase 0 with Tier-1 independent read-only Codex `gpt-6.3-astra @ ultra` sign-off (`PASS`, `P0 = 0`, `138/138` `-W error` tests, `$0` live LLM spend) at pushed commit `2c12781512fbaa117dd7d416bd930e8d6141415d` on `github.com/erzhu419/KG_op` branch `paper5/shared-rule-exceptions` (verified durable archive `phase0_2c127815/manifest.json`).

Attached are three concise English artifacts:
1. `05_phase0_gate_dossier.md` — Gate closure matrix (`P0-A` through `P0-G`), Tier-1 closure summary (10/10 prior P0s closed, 1 nonblocking `P1-14` transparently disclosed), numerical separation summary, and our 3 exact decision questions (`Q1–Q3`).
2. `docs/theory_proofs_v1.md` — Complete independent proofs of Proposition 1, Lemma 1, Theorem 1 (both directions + FWER surcharge), Theorem 2 (+ 170-digit 4-row separation table), Theorem 3A (coupled multi-context diagnostic LP + asymptotic matching stopping + correlated-factual counterexample), Theorem 3B (guarded localization with coordinate sparsity + safe misalignment fallback), Proposition 2 (with budget displacement + G1–G3), and Lemma 2.
3. `docs/PHASE0_DES_OBSERVABILITY_REPORT.md` — Complete honest development-only pilot on our independently specified multi-echelon perishable inventory DES (`0` conservation error across 8.44M events, exact Newsvendor & CRN verification, authentic unpadded timing, and transparent mixed structural observability results).

Please respond strictly in English with concrete, referee-grade verdicts on **Q1** (mathematical proof audit of `theory_proofs_v1.md`, especially Theorems 1, 2, 3A, 3B), **Q2** (Phase 0 `P0-D` sign-off & exact Phase 1 Study 1 fractional design + strong baseline matrix), and **Q3** (Phase 2 public rule library $\mathcal{S}$ and DES experimental design informed by our honest Phase 0 pilot). Put your complete structured verdict directly in your main Markdown response (and attach a `.md` specification only if proposing a concrete Phase 1 preregistration contract).

# Paper 5 — Tier-2 Independent Phase 0 Audit and Phase 1 Launch Decision

**Audited revision:** 2c12781512fbaa117dd7d416bd930e8d6141415d
**Primary target:** *Operations Research*, Simulation Area
**Audit date:** 17 December 2026

## Executive verdict

| Decision | Tier-2 ruling |
| --- | --- |
| **Q1 — Mathematical correctness** | **PASS**, subject to several narrowly scoped clarifications |
| **Q2 — P0-D independent sign-off** | **PASS — 0 new mathematical P0 blockers** |
| **Phase 1 implementation and preflight** | **GO** |
| **Phase 1 production cluster campaign** | **CONDITIONAL GO** after the numerical patch and baseline additions specified below |
| **Q3 — Phase 2 DES direction** | **GO for preregistered benchmark development** |
| Phase 2 confirmation-network execution | **HOLD** until the independent evaluation protocol is frozen |
| Live LLM expenditure | **Remain at $0** |

I am satisfied that the v3.0 redesign has resolved the conceptual defects that motivated my previous REDESIGN verdict.

However, this audit uncovered an important new result.

**Your current TwoStageExceptionSolver is theoretically rate-optimal under its stated assumptions, yet it is unnecessarily expensive at your principal finite-sample example. A stronger direct comparator can provably outperform its worst-case economic performance at $M=64$.**

Fortunately, the same mathematical analysis suggests a substantially improved structural inspection procedure. It yields a sharper, genuinely comparative economic result and extends the certified separation to $M=32$.

I recommend incorporating that improvement before the production campaign.

I have prepared a concrete preregistration specification with an executable cell generator, numerical reference values, baseline definitions, statistical acceptance criteria and implementation checks.

**Attachment:** Paper5_Phase1_Study1_Preregistration.md

---

# 1. Independent verification performed

I went beyond reviewing the three supplied documents. I accessed the [pinned GitHub revision](https://github.com/erzhu419/KG_op/tree/2c12781512fbaa117dd7d416bd930e8d6141415d/Paper5_SharedRule_Exceptions) and inspected the relevant theory, solver, numerical certificate and inventory simulation implementations.

I also independently executed selected calculations and development-only simulations.

| Verification item | Independent outcome |
| --- | --- |
| Attached proof document versus pinned GitHub file | Exact match |
| Attached DES report versus pinned GitHub file | Exact match |
| Four-row Theorem 2 separation table | Reproduced at 190-digit working precision |
| Original stochastic solver sanity checks | All four reported mean risks reproduced |
| Coupled-diagnostic numerical example | Reproduced |
| Correlated factual-only infeasibility | Reproduced |
| Development inventory pilot | 1,552 blocks and 3,104 trajectories reproduced |
| Total DES events | 8,439,819 |
| Maximum conservation error | 0 |
| All 96 development cost-difference estimates | Exact agreement |
| Resolution and materiality classifications | Exact agreement |
| Extreme-tail Clopper–Pearson defect | Independently reproduced |
| Confirmation networks simulated during this audit | **0** |

The development replay used Python 3.12.16 and NumPy 2.3.5, compared with the original Python 3.10.12 and NumPy 2.2.6. The largest difference in reported standard errors was approximately $1.14\times10^{-13}$. These differences did not affect classification.

My single-process replay took approximately 8.42 seconds of simulator wall time. This supports the credibility of the reported computational scale.

I did not independently rerun the entire 138-test suite or access your machine-local durable archive. Those remain Tier-1-reported results. No repository files were changed.

---

# 2. Q1 — Formal mathematical proof audit

## 2.1 Summary disposition

| Result | Correctness | Scientific importance | Freeze recommendation |
| --- | --- | --- | --- |
| Proposition 1 — Hidden vertex | PASS | High | Freeze |
| Lemma 1 — Lifetime FWER | PASS | Supporting | Minor clarification |
| Theorem 1 — Finite-exposure minimax risk | **PASS** | **Very high** | Freeze core statement and proof |
| Theorem 2 — Adaptation price | **PASS** | **Very high** | Freeze original and add sharper corollary |
| Theorem 3A — Coupled experiment information | PASS | High | Narrow asymptotic interpretation |
| Theorem 3B — Guarded localization | PASS | Potentially high | Clarify oracle and alignment |
| Proposition 2 — Negative-transfer protection | PASS | Supporting | Clarify selective deployment |
| Lemma 2 — Evidence reuse | PASS | Supporting | Add fail-closed condition |

Theorem 1 and Theorem 2 now form a coherent mathematical center. The remaining results support interpretation, extensions and operational safeguards.

---

## 2.2 Proposition 1 — Hidden vertex

**Verdict: PASS without substantive revision.**

The coupling argument is correct.

In particular, the proof correctly distinguishes

$$
\forall n,\quad \exists v:\quad
P_{f_v}(\text{reject by }n)
\le\alpha+\frac{n}{2^d-1}
$$

from an unjustified simultaneous pointwise assertion.

The optimization lower bound

$$
E_0N_{\mathrm{distinct}}
\ge(1-\delta)(2^d-1)-1
$$

also follows correctly from the requirement that a successful output under $f_v$ must equal $v$.

The treatment of $\epsilon=\Delta$ and single-output information rights closes the natural edge cases.

**Editorial recommendation:** retain this proposition early in the manuscript. It explains why structural falsification can be computationally expensive even without simulation noise.

---

## 2.3 Lemma 1 — Lifetime strong FWER

**Verdict: PASS, with two clarifications.**

The proof has improved considerably.

### What survives scrutiny

The following arguments are correct:

- Predictable registration and conditional validity.
- Lifetime pathwise error allocation.
- Adaptive hypothesis births and mixed truth configurations.
- No inherited e-wealth for newly selected children.
- Nonnegative-supermartingale construction for bounded contrasts.
- Shared simulation blocks across separately registered marginal tests.
- Witness-specific exponential mixtures.
- The expected informative-visit bound.
- The clipping-bias correction.

I particularly appreciate the informative-failure argument in lines 98–117.

The proof recognizes that retaining the displayed wealth after a sign-dependent timeout can destroy the supermartingale property. Coupling to a latent complete-block process and permanently abstaining after the first failed position provides a valid crossing-event argument.

That is mathematically more careful than the usual informal treatment of asynchronous simulation.

### P1-15 — Population-average versus pointwise nulls

Lines 48–60 should explicitly separate two filtration conventions.

For a pointwise witness null, conditioning on the realized witness is appropriate:

$$
E[Z_{w,t}\mid\mathcal F_{t-1},w_t=w]\le0.
$$

For a population-average null, the registered sampling distribution may be predictable while the realized context remains random.

The relevant condition becomes

$$
E[Z_t\mid\mathcal F_{t-1},Q_t]\le0,
$$

where $Q_t$ is the sampling law.

Conditioning additionally on the realized context can impose an unintentionally stronger null.

This distinction will matter when Phase 2 evaluates an entire inventory portfolio.

### P1-16 — Separate the power theorem from the implemented linear process

The expected-visit result in lines 154–187 concerns the specifically calibrated exponential mixture.

Its rate does not automatically transfer to:

- Arbitrary linear betting fractions.
- Interrupted observation streams.
- Finite horizons.
- Witness-selection policies without a positive access floor.
- Procedures whose mixture weights are selected retrospectively.

Your proof largely recognizes this. Make it explicit in the lemma heading and theorem statement.

---

## 2.4 Theorem 1 — Finite-exposure minimax risk

### Verdict: PASS. This is now a credible principal theorem.

The result is

$$
\boxed{
R_r^*
\asymp_\eta
\min\{x,\log K+\log(1+x)\}
+
M\log\left(1+\frac{xr}{M^2}\right).
}
$$

The proof addresses the principal mathematical concerns from the previous review.

### A. Lower-bound audit

| Proof component | Finding |
| --- | --- |
| Binary submodel | Valid restriction for minimax necessity |
| Directed KL identity | Correct, including adaptive stopping |
| Bretagnolle–Huber inequality | Correct derivation |
| Fano argument | Correct treatment of $K\ge4$ |
| Small-$K$ cases | Correctly handled by the two-point bound |
| Grouped exception prior | Supported inside the declared sparse class |
| Conditional clean-group sample counts | Correct factor of two |
| Jensen over groups | Correct |
| Combination of lower bounds | Correct use of maximum dominating half the sum |

In particular, the exception lower bound

$$
z+\frac{xr}{4M}
e^{-4\kappa z/M}
$$

is valid.

The proof correctly switches from a worst-case prototype sampling quantity to a prior-average exception sampling quantity and avoids assuming that their maximizers coincide.

I find no hidden circularity in this argument.

### B. Upper-bound audit

The fitted-prototype separation argument is correct:

$$
E\left[\frac{s_j-s'_j}{2}Y\right]
\ge
\frac{\Delta(d_H(s,s')-2r)}{M}
\ge\frac{\eta\Delta}{2}.
$$

The proposed sufficient sample count follows.

The asymmetric inspection rule also survives scrutiny. The logarithmic chord argument gives the required positive drift, and the expected stopping calculation remains valid when the incorrect direction crosses first.

The treatment of the erroneous fitted prototype through its weighted failure cost is legitimate.

### C. FWER surcharge

The surcharge calculation is sound:

$$
2\left(r+\frac{M}{1+x}\right)
\log\frac{M}{\alpha_F}.
$$

The authors correctly restrict its absorption into the main rate to suitable sparsity and error-level regimes.

I would preserve this qualification verbatim in substance.

### D. Remaining limitations that must appear in the manuscript

The theorem assumes:

- Known common gap $\Delta$.
- Known exception envelope $r$.
- A public finite pattern library.
- A separation parameter bounded away from zero for the favorable interpretation.
- Equal downstream exposure in expectation.
- One scalar contrast per paid block.
- The ability to continue sampling without a hard deadline.

These are meaningful assumptions. Their importance should be explained rather than hidden behind the asymptotic notation.

The assertion

$$
r<\frac{d_{\min}}4
$$

must remain explicit throughout experimental reporting. A materiality-filtered miss count is generally insufficient to establish this condition.

### Editorial assessment

Theorem 1 has reached the level at which I would take it seriously as an OR referee.

Its strongest feature is the separation of prototype learning and exception localization. The theorem's main publication risk now concerns comparative significance and external novelty, rather than the correctness of the supplied proof.

---

# 3. A new result from this audit — the missing optimal direct comparator

This is my most important recommendation before Phase 1.

## 3.1 DirectBinaryMinimax

Consider the binary submodel with

$$
P(Y=1\mid j)=\frac{1+\Delta\theta_j}{2}.
$$

Write

$$
\ell=\log\frac{1+\Delta}{1-\Delta}.
$$

Give the unstructured sign vector an independent uniform prior over the full cube.

For each coordinate define its terminal absolute evidence:

$$
H_j=\left|\sum_{t:j_t=j}Y_t\right|.
$$

Even with adaptive sampling and stopping, the posterior factorizes over coordinates because the sampling and stopping kernels are common across parameter values given the observed history.

The posterior sign-error probability is bounded below by

$$
\frac1{1+\exp(\ell H_j)}.
$$

The stopped-sum identity gives

$$
\Delta E N_j
=
E\left[
H_j\tanh\left(\frac{\ell H_j}{2}\right)
\right].
$$

Combining the two, we obtain the exact economic comparator

$$
\boxed{
V_{\mathrm{loc}}=
\min_{h\in\mathbb Z_{\ge0}}
\left[
M\Delta h\tanh\left(\frac{\ell h}{2}\right)
+
\frac{x}{1+\exp(\ell h)}
\right].
}
$$

The bound is attained by sampling each coordinate until its absolute sign sum reaches the minimizing integer $h$.

For $h=0$, independently randomize the terminal signs.

### Why this comparator is particularly strong

For general bounded observations with the specified conditional mean, privately randomize

$$
P(Z=1\mid Y)=\frac{1+Y}{2}.
$$

The resulting binary observation has the required conditional law. The algorithm can subsequently use only $Z$.

This establishes achievability over the broader bounded equal-gap model.

The result gives:

- Exact full-cube minimax risk.
- An exact lower bound for genuinely coordinatewise policies on any restricted parameter class supporting fair marginal signs.

The latter includes your two opposite prototypes paired with a common fixed exception mask.

For this restricted comparison, the sampling rule and terminal decision for coordinate $j$ must depend only on its own observations, public inputs and independent randomization. Other coordinates cannot transmit information through allocation or stopping behavior.

This qualification prevents an invalid claim against unrestricted contextual pooling.

## 3.2 Verified numerical results

I enumerated the integer thresholds using exact rational arithmetic for $\Delta=1/5$.

| $M$ | Optimal threshold $h$ | Exact local minimax risk | Current protected upper bound |
| --- | --- | --- | --- |
| 16 | 15 | 57.113820 | 168.389036 |
| 32 | 19 | 136.265094 | 350.146195 |
| 64 | 22 | 316.557480 | 754.387988 |
| 128 | 26 | 720.931182 | 1646.480094 |

A loose upper bound alone does not establish inferiority. The following counterexample does.

## 3.3 A genuine finite-sample weakness in the frozen solver

Take your principal case:

$$
M=64,\quad \Delta=0.2,\quad x=64^3,\quad r=1.
$$

Use deterministic observations

$$
Y=\Delta\theta_j.
$$

These observations satisfy every condition of Theorem 1.

The frozen TwoStageExceptionSolver requires 665 fitting blocks. During inspection, even the more easily reached favorable threshold requires

$$
\left\lceil
\frac{\log128}{\log1.04}
\right\rceil
=124
$$

observations per coordinate.

Therefore, its scaled sampling cost alone is at least

$$
0.04(665+64\times124)
=
\boxed{344.04}.
$$

I reproduced this behavior directly using the pinned solver.

| Deterministic world | Observed blocks | Scaled cost |
| --- | --- | --- |
| Clean | 8,601 | 344.04 |
| One flip | 8,707 | 348.28 |

The direct coordinatewise comparator guarantees a worst-case risk of approximately 316.56.

Thus, in this specified finite example, the current solver's worst-case performance is strictly worse than that of a structure-blind comparator.

**This is a substantive algorithmic finding.** It does not invalidate Theorem 1's minimax order.

It does mean that the current implementation should not be your only flagship solver.

---

# 4. Strengthening Theorem 2 and the inspection algorithm

## 4.1 Original Theorem 2 verdict

**PASS.**

The supplied change-of-measure proof and compulsory vector-correctness lower bound are both valid.

I independently reproduced all four original rows.

| $M$ | $n_0$ | $n_1$ | Clean cap | One-flip lower | Protected upper | Uniform lower, blocks |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 416 | 544 | 17.64 | 12.590762 | 168.389036 | 522.855364 |
| 32 | 520 | 592 | 21.80 | 127.983361 | 350.146195 | 1045.710727 |
| 64 | 624 | 665 | 25.96 | 899.495651 | 754.387988 | 2091.421454 |
| 128 | 728 | 752 | 30.12 | 5083.788449 | 1646.480094 | 4182.842908 |

The original statement that the first two rows do not establish strict separation through these bounds is correct.

Preserve this table as the historical certificate.

## 4.2 A sharper adaptation inequality

There is a useful strengthening that requires little additional machinery.

Let $J$ be a uniformly selected coordinate. Compare the joint transcript distributions under:

- A clean prototype $s$.
- The same prototype with coordinate $J$ flipped.

The joint KL divergence is at most

$$
\frac{\kappa R_0}{M}.
$$

Let $p$ be the average clean coordinate error and $q$ the corresponding average flipped-coordinate error.

Data processing implies

$$
\frac{\kappa R_0}{M}
\ge
\operatorname{kl}(p,1-q)
\ge
-h_2(p)-(1-p)\log q,
$$

where $h_2$ is binary entropy in nats.

Since $p\le R_0/x$, put $z=R_0/x\le1/2$. We obtain

$$
\boxed{
R_1\ge
\frac{x}{M}
\exp\left[
-\frac{\kappa R_0/M+h_2(z)}
{1-z}
\right].
}
$$

### Numerical improvement

| $M$ | Original lower bound | Sharper lower bound |
| --- | --- | --- |
| 16 | 12.590762 | 26.377339 |
| 32 | 127.983361 | 255.673527 |
| 64 | 899.495651 | 1797.835310 |
| 128 | 5083.788449 | 10166.203517 |

For $x=M^3$ and $R_0=O(\log M)$, the strengthened exponential term converges to one.

This improves the leading asymptotic constant in your particular adaptation argument.

I recommend adding it as a corollary to Theorem 2.

## 4.3 A stronger inspection procedure

The present linear betting factor is deliberately conservative.

Your theoretical model provides additional exploitable information because the conditional mean has known magnitude $\Delta$.

For a fitted sign, let

$$
U_t=\widehat s_jY_t.
$$

Construct

$$
E_t^+=\exp\left(\ell\sum_{i\le t}U_i\right),
$$

$$
E_t^-=\exp\left(-\ell\sum_{i\le t}U_i\right).
$$

Under the opposite-sign null, the convex chord inequality on $[-1,1]$ gives

$$
E[e^{\ell U_t}\mid\mathcal F_{t-1}]
\le
\cosh\ell-\Delta\sinh\ell
=1.
$$

The favorable log drift is

$$
\ell\Delta=D=\kappa\Delta^2.
$$

Consequently, the scaled inspection cost bounds become

$$
A_{\exp}=
\frac{\log(1/a)+\ell}{\kappa},
$$

$$
B_{\exp}=
\frac{\log(1/b)+\ell}{\kappa}.
$$

Use

$$
a=\min\left\{\frac{r}{x},\frac{\alpha_F}{M}\right\},
\qquad
b=\frac1{2y}
$$

in the inspection region.

Preserve the same prototype fitting algorithm and the same fresh-evidence restriction.

I recommend implementing this as a separate solver:

TwoStageGapTilt

Do not overwrite the frozen TwoStageExceptionSolver.

### Important statistical limitation

This sharper construction depends on the known sign-gap separation. It does not give the same guarantee for a general mean-null hypothesis approaching zero.

It must never be applied directly to heterogeneous inventory DES contrasts without independently establishing its assumptions.

## 4.4 The resulting separation is materially stronger

I recalculated the original risk upper bound using these replacement terms.

| $M$ | Optimal direct local risk | Improved structural upper bound | Original adaptation lower bound | Strict improvement over local class? |
| --- | --- | --- | --- | --- |
| 16 | 57.113820 | 66.631567 | 12.590762 | Unresolved |
| **32** | **136.265094** | **119.058940** | **127.983361** | **Yes** |
| **64** | **316.557480** | **232.928000** | **899.495651** | **Yes** |
| **128** | **720.931182** | **479.168310** | **5083.788449** | **Yes** |

This is potentially a major upgrade to your manuscript.

It establishes two separate results:

1. A finite-exposure separation between the improved shared-rule strategy and genuinely coordinatewise policies.
2. A finite-exposure adaptation tradeoff already visible at $M=32$.

These are comparisons between rigorously defined classes.

The analysis leaves open the performance of unrestricted competing pooled strategies. That is precisely what Study 1 should investigate.

### Additional numerical preflight

I also evaluated the binary stopping processes through a first-exit probability recursion.

For $M=64$, opposite prototypes and the 665-block fit:

| Strategy | Clean expected scaled risk, approximate | One-flip expected scaled risk, approximate |
| --- | --- | --- |
| Frozen linear inspection | 654.19 | 662.45 |
| DirectBinaryMinimax | 316.56 | 316.56 |
| Proposed exponential inspection | 181.10 | 216.39 |

These are numerical evaluations under the specified binary observation model, not additional recorded simulation runs.

They should be independently reproduced with controlled truncation and outward numerical bounds before becoming paper certificates.

The new analytical comparison and procedure are my proposed additions. They have not undergone your original Tier-1 code audit or an independent literature-priority review.

---

# 5. Theorems 3A and 3B

## 5.1 Theorem 3A — Coupled experiments

**Verdict: PASS.**

The following elements are sound:

- Stopped transcript KL under a finite menu.
- The integrability argument for log likelihood.
- Decision-changing alternatives.
- The expected-count LP.
- Dual rescaling and weak-duality certification.
- The correlated factual-only non-identifiability example.
- The fixed-$M$ asymptotic stopping argument.

I independently reproduced:

| Quantity | Result |
| --- | --- |
| Singles-only lower bound | 1045.710727 |
| Joint-experiment lower bound | 49.017690 |
| Constructive joint sample count | 324 |
| Constructive joint cost | 486 |
| Factual-only information LP | Infeasible |

The constructive comparison

$$
486<1045.710727
$$

is particularly valuable. It shows an achievable cost strictly below a competing information menu's lower bound.

### P1-17 — Restrict the asymptotic matching claim

The matching result applies to the specified binary product-law joint experiment with

$$
M,\Delta,p\text{ fixed},\qquad
0<p<M,\qquad
\delta\downarrow0.
$$

It does not establish general asymptotic optimality for arbitrary coupled diagnostic menus.

The general LP remains a necessary information bound.

### P1-18 — Preserve numerical certificate direction

The supplied implementation correctly distinguishes the exact dual certificate from the approximate numerical primal solution.

For an actual DES information certificate, conservative coefficient construction must use:

- Upper bounds on the relevant directed KL coefficients.
- Lower bounds on experiment costs.
- A lower bound on the required binary KL target.

Underestimating an information coefficient can artificially inflate a lower bound on required experimentation.

The supplied LP certificate is valid for its supplied matrix. A physical interpretation requires separately justified inputs.

### Editorial positioning

The general cost-aware information-allocation structure has close relatives in the pure-exploration literature. Wu et al., for example, develop cost-aware pairwise exploration with asymptotically matching guarantees. [proceedings.mlr.press](https://proceedings.mlr.press/v258/wu25c.html?utm_source=chatgpt.com)

Your specific contribution should emphasize the operational value of different observation rights, including the counterexample showing that correlated factual outputs may provide no information about counterfactual decisions.

---

## 5.2 Theorem 3B — Guarded localization

**Verdict: PASS as a conditional algorithmic upper bound.**

The coordinate sparsity correction is essential and has been properly incorporated.

The supplied counterexample with two erroneous coordinates in one occupied cell correctly demonstrates why occupied-cell sparsity alone is insufficient.

I verified the deterministic sweep count:

$$
2(230)+62(124)=8,148.
$$

### The diagnostic assumption is very strong

The theorem effectively grants a paid noisy group-presence oracle.

For every admissible queried set $A$, it distinguishes:

$$
\exists j\in A:\widehat s_j\ne\theta_j
$$

from

$$
\forall j\in A:\widehat s_j=\theta_j
$$

with a conditional signal floor $\gamma$ independent of group size.

This is significantly more informative than observing an average cost or aggregate demand signal.

A single weak defect in a large group can otherwise be diluted to an arbitrarily small average contrast.

### P1-19 — Define alignment more precisely

Let

$$
U=\bigcup_{g=1}^{G}C_g.
$$

Since cells are disjoint and coordinate sparsity is already imposed, alignment is equivalent to requiring every exceptional coordinate to lie in $U$.

If $U=[M]$, alignment is automatic.

Consequently:

- Full coverage cannot test outside misalignment.
- Partial coverage is necessary for the proposed outside-fallback experiment.
- The outside test must possess the same conditional validity as the internal queries.
- The no-sampling decision should be determined before paying for fitting.

The pinned code already implements the precomputation of its sampling plan correctly.

### A useful additional corollary

Take:

- $G=\Theta(M)$.
- Bounded cell sizes.
- $K=2$ opposite prototypes.
- $r=1$.
- Fixed positive $\Delta,\gamma,\alpha_F$.
- $x=M^3$.
- Full coverage.

Then

$$
Q=O(\log M),\qquad n_g=O(\log M).
$$

The supplied aligned upper bound gives

$$
R_{\mathrm{group}}=O(\log^2 M),
$$

compared with Theorem 1's scalar-only minimax risk

$$
R_{\mathrm{scalar}}^*=\Theta(M\log M).
$$

This gives a clean separation between two observation menus.

It does not establish that the specific covariate partition is optimal, nor that the logarithmic-squared rate is minimax for group access.

**Recommendation:** retain Theorem 3B, but make the paid presence signal unmistakable in its title and abstract-level interpretation.

---

# 6. Proposition 2 and Lemma 2

## 6.1 Proposition 2

**Verdict: PASS.**

The bound

$$
E\left[S+\sum_t h_td_t\right]
\le\tau+\Gamma+\beta BH
$$

is correct under the declared simultaneous coverage, exposure and spend assumptions.

The explicit budget displacement

$$
V_D(B_0-b)-V_D(B_0)
$$

is a meaningful improvement over v2.0.

### P1-20 — Prevent selective-deployment misuse

A remaining risk concerns the transition from G2 portfolio validation to context-specific deployment.

Suppose two equally weighted contexts have expected excess losses

$$
-1,\quad +0.5.
$$

The pooled excess is $-0.25$, so portfolio-average noninferiority can pass.

A controller that subsequently switches only in the second context incurs a positive excess of $0.5$.

The pooled certificate does not cover that selected action.

Require either:

- Deployment of the entire validated policy under its registered exposure distribution.
- Simultaneous context-specific bounds covering the actual selection procedure.

For stateful inventory decisions, compare complete policy trajectories if switching alters future states or exposure.

## 6.2 Lemma 2

**Verdict: PASS.**

The revised assumption-independent confidence-region formulation resolves my earlier global-surrogate objection.

The weight-shift fixture is appropriate.

Add two defensive requirements:

1. An empty or inconsistent primitive confidence region must produce abstention or an integrity error. An empty rival set is a different mathematical case.
2. Updated feasibility and primitive-to-cost mappings must remain valid for all considered actions.

The exact signed flat comparator remains mandatory.

---

# 7. Q2 — P0-D sign-off and Phase 1 authorization

## 7.1 Gate disposition

| Gate | Tier-2 disposition |
| --- | --- |
| P0-A | Accepted from dossier and relevant implementation inspection |
| P0-B | Mathematical PASS |
| P0-C | Mathematical PASS |
| **P0-D** | **Independent Tier-2 PASS** |
| P0-E | Tier-1 evidence accepted, selected checks independently reproduced |
| P0-F | Development observability PASS, with scope qualifications |
| P0-G | Prior-art boundary work accepted as a Phase 0 deliverable, subject to additions for the newly proposed results |

**New mathematical P0 count: 0.**

I recommend recording the following disposition.

YAML

`phase0_tier2_mathematical_audit: PASS
phase0_tier2_new_mathematical_p0: 0
p0_d_independent_paper_proof_review: PASS

frozen_theorem_1: PASS
frozen_theorem_2: PASS
frozen_theorem_3a: PASS_WITH_SCOPE
frozen_theorem_3b: PASS_WITH_SCOPE

phase1_implementation: GO
phase1_cpu_preflight: GO
phase1_production: CONDITIONAL_GO
phase2_confirmation_execution: HOLD
live_llm_budget: 0`

The production conditions arise from the newly identified finite-sample comparator issue and numerical cleanup. They do not reopen the original theoretical redesign.

## 7.2 P1-14 must be repaired

I independently reproduced the reported extreme-tail defect.

For

$$
k=127,\quad n=128,\quad
\alpha=1-2^{-60},
$$

the correct one-sided upper endpoint is

$$
U=(1-\alpha)^{1/128}
=2^{-60/128}
\approx0.7225904034885233.
$$

The current conversion to binary floating point rounds the input tail probability to 1, producing an erroneous endpoint of zero.

Recommended correction:

- Preserve the exact rational complement before float conversion.
- Use the numerically appropriate lower-tail or upper-tail formulation.
- Detect underflow explicitly.
- Verify the final endpoint conservatively when claiming certified coverage.

This issue does not affect your ordinary 5% examples. It should nevertheless be closed before the numerical library is reused at scale.

---

# 8. Exact Phase 1 fractional design

I recommend **150 preregistered configurations and 125,952 cell–root combinations before multiplying by applicable algorithms**.

The attachment contains the executable generator. I ran it, checked uniqueness, and verified the model geometry and theoretical branch activation against the pinned implementation.

The configuration digest is:

纯文本

`911ad42d0a54f2649f8c5cc9e8e5ce35866704e505f09069a1e52e29cfc8fc98`

## 8.1 Campaign overview

| Panel | Scientific purpose | Cells | Roots per cell |
| --- | --- | --- | --- |
| A | Main economic crossover and single-exception adaptation | 48 | 512 or 2,048 |
| B | Pattern geometry and exception density | 36 | 512 |
| C | CRN, noise amplitude and heteroscedasticity | 20 | 512 |
| D | Boundary conditions and intentional misspecification | 12 | 512 |
| E | Coupled information experiments | 12 | 1,024 |
| F | Guard localization and misalignment | 18 | 512 |
| G | Lifetime statistical error verification | 4 | 8,192 |
| **Total** |  | **150** | **125,952 combined** |

These counts are a proposed computational allocation. They do not guarantee sufficient power for every rare-loss comparison.

### Panel A — Main economic experiment

$$
M\in\{16,32,64,128\},
\quad K=2,\quad\eta=1,
$$

$$
r_{\mathrm{declared}}=1,
\qquad k_{\mathrm{actual}}\in\{0,1\},
$$

$$
x\in
\left\{
1,32,\frac{M^2}{4},M^2,4M^2,M^3
\right\}.
$$

Use $\Delta=0.2$ and binary observations.

The high-exposure $M^3$ cells receive 2,048 independent roots each. All others receive 512.

**Critical information restriction:** a method must receive the same declared radius and policy configuration in the clean and one-flip worlds.

Giving it the true instance-specific exception count would defeat Theorem 2's research question.

### Panel B — Geometry

Use these six structural skeletons.

| $M$ | $K$ | $\eta$ | Declared $r$ |
| --- | --- | --- | --- |
| 32 | 4 | 0.50 | 1 |
| 64 | 4 | 0.50 | 1 |
| 64 | 16 | 0.50 | 1 |
| 64 | 16 | 0.25 | 1 |
| 64 | 16 | 0.50 | 3 |
| 128 | 16 | 0.50 | 6 |

Cross each with:

$$
y\in\{0.25,1,4\},\qquad
k\in\{0,r\},
\qquad x=yM^2/r.
$$

The attachment supplies exact Walsh sign-pattern constructions with the required separation. These are controlled pattern generators, independent of Paper 4's variance-prior research.

All six skeletons satisfy the strict radius requirement.

### Panel C — CRN and observation laws

At $M=64$, use two exposure levels and both clean and one-flip worlds.

| Observation family | Specification |
| --- | --- |
| Positive CRN | $\rho=0.5$ |
| Independent arms | $\rho=0$ |
| Negative CRN | $\rho=-0.5$ |
| Low-amplitude binary contrast | $Y=\pm0.5$ |
| Heteroscedastic | Alternate amplitudes $0.5,1$ |

The paired binary construction in the attachment preserves marginal means while changing dependence.

This is important because your inventory pilot already exhibits negative CRN correlation.

### Panel D — Adversarial scenarios

Include:

- $y=63/64$ and $65/64$.
- Eight and 32 actual flips under a declared radius of one.
- Alternating true gaps $0.05$ and $0.35$.
- Two patterns separated by only one coordinate.

Withdraw exact-gap guarantees on the unequal-gap cells.

The near-collision cells should explicitly test refusal of an inadmissible positive exception radius.

### Panel E — Theorem 3A

$$
M=32,\quad\Delta=0.2,
$$

$$
p\in\{1.5,32,48\},
$$

$$
\delta\in\{0.05,0.005,10^{-4},10^{-8}\}.
$$

This tests favorable joint pricing, price equality and unfavorable joint pricing.

At $\delta=10^{-8}$, Monte Carlo cannot establish nominal statistical validity with 1,024 roots. Use those cells to evaluate cost scaling, stopping behavior and agreement with analytical bounds.

### Panel F — Theorem 3B

Use full covers at $M=32,64,128$, cells of size four, and

$$
\gamma\in\{0.2,0.5\}.
$$

Add a partial cover at $M=64$ containing:

- 16 cells of size three.
- 48 covered coordinates.
- 16 outside coordinates.
- Clean, inside-flip and outside-flip worlds.

For the partial cover:

$$
Q=13,\qquad M\log(1+y)=267.1608.
$$

| $\gamma$ | Blocks per test | Scaled maximum diagnostic cost | Expected gate |
| --- | --- | --- | --- |
| 0.2 | 753 | 391.56 | BYPASS |
| 0.5 | 121 | 62.92 | ADMIT |

Across the complete F matrix, the pinned planning logic yields 11 admissions and seven bypasses.

A method that never reaches the group mechanism cannot establish its usefulness.

### Panel G — Statistical verification

Use four independent root-level experiments:

1. Exact fair-sign crossing fixture.
2. False parent followed by a true child.
3. Adaptive selection among true claims.
4. Clipping-bias null with proper correction.

With 8,192 roots per configuration and Bonferroni-adjusted one-sided Clopper–Pearson error $0.05/4$, I calculated that the 6% engineering tolerance requires:

$$
\boxed{k\le443\text{ false-rejection roots per cell}.}
$$

The upper bound at 443 is approximately 0.0599435. At 444 it exceeds 0.06.

The analytical FWER guarantee remains 5%. The simulation screen checks implementation consistency.

---

# 9. Mandatory Phase 1 baseline matrix

The most important change is introducing mathematically competitive direct and pooled methods.

Cost-aware best-arm identification already treats observation expenditure and terminal recommendation losses jointly. Contextual ranking-and-selection research also supplies strong competing approaches to information sharing. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b0dfe8236981ba84b4d98a7ed0426f0b-Abstract-Conference.html?utm_source=chatgpt.com)

| Method | Status | Purpose |
| --- | --- | --- |
| ZeroSample | Mandatory | Establish the value of purchasing any information |
| BestDevFixed | Mandatory | Strong unconditional structural rule |
| **DirectBinaryMinimax** | **Mandatory new baseline** | Exact economic benchmark for local strategies |
| DirectAdaptiveRaceCRN | Mandatory | Raw-contrast adaptive racing |
| Contextual R&S | Mandatory | Competing cross-context Bayesian allocation |
| **PooledPlusLocalOverride** | **Mandatory** | Simple, potentially decisive structural competitor |
| TwoStageExceptionSolver-v1 | Mandatory | Preserve frozen theoretical implementation |
| TwoStageGapTilt | Mandatory new candidate | Improved exact-gap structural inspection |
| FitOnly | Mandatory | Isolate the value of exception inspection |
| Tuned-CUSUM | Targeted | Empirical sequential-monitor comparison |
| CovariateGuardLocalizer | Panel F | Paid group diagnostics |
| SingletonPresenceSweep | Panel F | Separate stronger signals from group localization |
| RandomPartitionLocalizer | Panel F | Separate covariate value from generic partitioning |
| ScopeVeto-Only | Mechanism fixture | Zero-exposure admission |
| Flat-FIFO-Margin | Renewal fixture | Matched unsigned reuse |
| Flat-Signed-Exact | Renewal fixture | Strongest exact certificate reuse |

I would explicitly avoid adding globally irrelevant scope, graph and renewal controls to every static one-shot cell. Doing so recreates the inactive-treatment problem from M2c.

## 9.1 The principal empirical competitor

PooledPlusLocalOverride may prove more dangerous to the paper than the direct optimizer.

It should be allowed to:

- Estimate a shared pattern using pooled evidence.
- Retain and reuse fitting observations.
- Override individual signs when evidence is sufficiently strong.
- Select its fitting effort and override thresholds on independent development roots.
- Decline inspection when inspection has poor expected value.

It may perform extremely well despite lacking the formal error guarantees of your proposed procedure.

This is a scientifically valuable comparison.

The paper should separately evaluate the value of formal protection and raw economic performance.

## 9.2 Rare terminal losses must receive special treatment

At $M=64,x=64^3$, one incorrect decision costs

$$
\frac{x}{M}=4,096
$$

scaled units.

Zero terminal mistakes across four traces is therefore weak evidence about total risk.

I recommend combining:

- Independent paired stochastic roots.
- Analytical absorption probabilities for constant-boundary binary tests.
- Numerical survival recursion for linear betting.
- Explicit residual-tail bounds.
- Root-level paired confidence intervals.
- Separate reporting of expenditure and terminal loss.

The attachment specifies the relevant recursion and acceptance tolerance.

## 9.3 Phase 1 production conditions

Before starting the full CPU campaign:

1. Close P1-14.
2. Incorporate the proof-scope clarifications.
3. Independently verify DirectBinaryMinimax and TwoStageGapTilt.
4. Preserve the original solver as a separately scored method.
5. Validate the 150-cell matrix and information rights.
6. Execute eight development-only dry roots per configuration to profile actual CPU costs, particularly contextual Bayesian updates.
7. Freeze solver hashes, tuning outcomes, evaluation seed namespaces and analysis code.

The preflight is authorized immediately.

No additional theoretical redesign cycle is necessary.

---

# 10. Q3 — Independent assessment of the DES pilot

## 10.1 Overall judgment

The inventory pilot is scientifically more informative than an artificially favorable demonstration would have been.

It has already exposed three distinct regimes.

| Intervention | Most important scientific interpretation |
| --- | --- |
| Safety buffer | A strong simple rule with potentially rare but costly departures |
| Disruption expediting | A potentially near-perfect public economic rule that may make discovery uneconomical |
| Priority allocation | A conditional structural relationship with mechanical ties and uncertain threshold generalization |

I recommend retaining all three.

However, I would correct the statement that the pilot has established realistic sparse exception counts of “1–3 out of 16–32”.

It has demonstrated promising exploratory evidence for such regimes. The distinction is important.

## 10.2 Independent rescoring of the development archive

Using the [pinned development JSON](https://github.com/erzhu419/KG_op/blob/2c12781512fbaa117dd7d416bd930e8d6141415d/Paper5_SharedRule_Exceptions/docs/phase0_des_pilot_summary.json), I recomputed simple-policy performance using **all applicable development contexts**, including unresolved ones.

| Intervention | Original guard estimated saving | Strong simple rule estimated saving | Remaining empirical per-context headroom |
| --- | --- | --- | --- |
| Buffer, 32 contexts | 385.94 | 596.17, always raise | 17.00 |
| Expediting, 32 contexts | 691.21 | 950.95, penalty above fee | 0.00 |
| Priority, 16 asymmetric contexts | 97.04 | 424.05, shelf life ≥6 | 27.09 |

All figures are mean estimated operating-cost savings over the incumbent for the 56-day measured horizon. The last column compares the simple rule with the optimistic point-estimate policy that independently selects the observed better action in every context.

These are exploratory, development-fitted values. That optimistic reference is selection-biased.

Nevertheless, the economic implication is important.

### Expediting may already be effectively solved by a simple rule

The fee-only rule agrees with the sign of all 32 point estimates, including both unresolved observations.

A sophisticated optimizer may have almost nothing left to improve.

This should become a deliberate negative-control regime.

### Buffer has a potentially narrow but valuable repair opportunity

Always raising the buffer yields approximately 596.17 mean cost savings. The remaining point-estimated improvement is approximately 17 units per context.

Whether the proposed method is economically worthwhile depends on cumulative exposure and the price of discovering those relatively small residual gains.

That is exactly the research question.

---

## 10.3 Material exceptions and Hamming exceptions must remain separate

For always raising the buffer:

- Three resolved signs disagree with the rule.
- One disagreement is classified as material.
- Six contexts are unresolved.

With the original three-rule library, $d_{\min}=9$, giving

$$
r<\frac94=2.25.
$$

Even treating all resolved signs as correct would already yield three sign exceptions, above the strict structural radius.

The material exception count of one cannot be substituted for the Hamming exception count in Theorem 1.

I recommend reporting three distinct quantities:

$$
r_{\mathrm{sign}}(s)
=
\sum_j\mathbf1\{s_jD_j<0\},
$$

$$
r_{\mathrm{mat}}(s)
=
\sum_j
\mathbf1\{s_jD_j<-\epsilon_j\},
$$

and

$$
L_{\mathrm{exc}}(s)
=
\sum_j w_j[-s_jD_j]_+.
$$

Here $D_j$ is the true expected improvement, $s_j$ is the proposed sign and $\epsilon_j$ is the materiality threshold.

The first supports structural classification. The second measures consequential departures. The third is the directly relevant economic quantity.

Unresolved contexts must remain visible through interval estimates or conservative lower and upper counts.

---

# 11. Recommended Phase 2 public rule library

## 11.1 Freeze four candidates per intervention

I recommend a compact library with explicit, economically interpretable formulas.

Let:

- $\bar p$ denote mean shortage penalty.
- $h$ denote holding cost.
- $s$ denote spoilage cost.
- $L$ denote shelf life.
- $f$ denote rush fee.
- $q$ denote disruption onset probability.
- $\lambda/C$ denote DC load.

### Library B — Safety buffer

| Rule | Recommend change when |
| --- | --- |
| B0 | Never |
| B1 | Always |
| B2 | $\bar p\ge2(h+s)$ |
| B3 | $\bar p\ge2(h+s)$ and $L\ge6$ |

### Library E — Disruption expediting

| Rule | Recommend change when |
| --- | --- |
| E0 | Never |
| E1 | Always |
| E2 | $\bar p>f$ |
| E3 | $\bar p>f$ and $q\ge0.05$ |

### Library P — Priority allocation

First restrict structural investigation to unequal-penalty networks.

| Rule | Recommend change when |
| --- | --- |
| P0 | Never |
| P1 | Always |
| P2 | $\lambda/C>1$ |
| P3 | $L\ge6$ |

Equal-penalty networks receive the incumbent action because the two allocation policies coincide mechanically.

Keep their zero decision difference in full-portfolio economic reporting.

### Development geometry of the proposed libraries

I recomputed the projected Hamming distances.

| Library | Applicable contexts | Distinct candidate patterns | Development $d_{\min}$ | Largest admissible integer $r$ |
| --- | --- | --- | --- | --- |
| Buffer | 32 | 4 | 7 | 1 |
| Expediting | 32 | 4 | 7 | 1 |
| Priority | 16 | 4 | 5 | 1 |

This result reveals an important tension.

Adding plausible rules can decrease minimum pattern separation and thereby weaken the theorem's favorable conditions.

Do not retrospectively prune the candidate library to improve the confirmation theorem fit.

Publish the complete projected library, duplicate mapping, distance matrix and eligibility masks before collecting confirmation outcomes.

---

## 11.2 Distinguish economic logic from pilot-derived discovery

The following statements must be recorded in the preregistration:

- The original conjunction guards were specified before the pilot.
- The fee-only expediting rule was identified as promising after the pilot.
- The shelf-life priority rule was identified after the pilot.
- Always raising the buffer is a simple predefined action whose apparent effectiveness was learned through development observations.

It is perfectly legitimate to use development observations to formulate a confirmation hypothesis.

It would be misleading to describe all four libraries as historically prespecified before development.

I recommend two nested reporting sets:

| Library | Purpose |
| --- | --- |
| $\mathcal S_{\mathrm{original}}$ | Evaluate transfer of the original domain conjectures |
| $\mathcal S_{\mathrm{dev}}$ | Evaluate prospective transfer of the completed development-informed library |

Both must be frozen before confirmation.

## 11.3 A hidden identifiability limitation in the frozen catalog

The pinned [inventory context generator](https://github.com/erzhu419/KG_op/blob/2c12781512fbaa117dd7d416bd930e8d6141415d/Paper5_SharedRule_Exceptions/src/shared_rule_simopt/simulation/inventory_contexts.py) uses shelf lives

$$
L\in\{4,5,8,12\}.
$$

Therefore, thresholds

$$
L\ge6,\qquad L\ge7,\qquad L\ge8
$$

induce exactly the same decisions.

Similarly,

$$
\bar p\in\{1.5,4.5,12,30\}.
$$

The proposed conditions

$$
\bar p>7,\qquad \bar p\ge6
$$

are observationally identical on this support.

The disruption onset probability has only two levels.

A successful same-support confirmation can establish transfer of these decision patterns. It cannot identify an exact six-day shelf-life threshold, establish seven as a unique economic cutoff, or establish a causal mechanism.

If exact threshold interpretation becomes important, create a separately frozen prospective extension containing intermediate values such as:

- Shelf life 5, 6 and 7.
- Mean penalties 6, 7 and 8.
- Disruption onset probabilities around 5%.

That would be a distinct benchmark extension, with all outcomes retained.

Do not replace unfavorable original confirmation networks.

---

# 12. Recommended Phase 2 operational experiment

## 12.1 Portfolio definition

The existing confirmation generator produces two 16-network tranches with independently permuted balanced marginal levels.

Use the complete frozen 32-network catalog as the primary portfolio.

| Experiment | Effective decision portfolio |
| --- | --- |
| Safety buffer | All 32 networks |
| Expediting | All 32 networks |
| Priority | Asymmetric subset, with full 32-network economic accounting |
| Tranche sensitivity | Each original 16-network tranche |
| Fast control | Separate computational boundary |

The three interventions are separate decision problems on shared networks.

Do not report them as 96 independent network instances.

Unless independently sampled network portfolios are subsequently added, inference should distinguish conclusions conditional on this fixed portfolio from conclusions concerning a broader population of operating systems.

## 12.2 Addressing unbounded Poisson demands

There is a useful mathematical bridge between the DES and your bounded-evidence machinery.

The raw inventory cost involves unbounded Poisson demand. Under the frozen lost-sales model and a common exogenous demand path, define

$$
B(\omega)=\sum_{t,i}p_iD_{it}(\omega)
$$

over the measured periods.

For action $a$, define the centered cost

$$
C'_a=C_a-B.
$$

The shortage component then depends on fulfilled sales, which are physically bounded.

Crucially,

$$
C_{\mathrm{keep}}-C_{\mathrm{change}}
=
C'_{\mathrm{keep}}-C'_{\mathrm{change}}.
$$

The unbounded common demand term cancels exactly.

Let $S$ bound cumulative externally introduced units, including initial stock and the 70-day supply and emergency replenishment limits.

For the supplied DES mechanics, a conservative analytical envelope is

$$
-p_{\max}S
\le C'_a
\le
(0.35L+2.65+0.25+7)S.
$$

This follows from bounded unit introduction, finite shelf life, FEFO depletion, single transit and finite emergency costs under the frozen operating law.

The bound may be loose. Its practical confidence widths should be measured.

For a 1% materiality criterion, consider the expected contrast

$$
E[-s_jD_j^{\mathrm{obs}}-0.01C'_{\mathrm{keep}}]
-
0.01E[B].
$$

The expectation of $B$ is available from the known demand parameters.

This allows a bounded-variable treatment of material exceptions without inserting an uncorrected noisy incumbent-cost denominator.

I recommend promoting this into a small DES-specific proof obligation before Phase 2. It would materially strengthen the connection between the abstract inference machinery and the application.

The argument is specific to the frozen lost-sales, bounded-supply, common-path model. It requires reconsideration under backlog accumulation, changed terminal credits or other operating laws.

## 12.3 Independent evaluation

Use three strictly separated evidence streams.

| Stream | Function |
| --- | --- |
| Development | Candidate construction, tuning, profiling and algorithm selection |
| Optimization | Paid evidence available to each competing solver |
| Evaluation | Independent paired performance valuation invisible to solvers |

For the primary evaluation, freeze the recommended actions first. Then assess them using fresh, paired simulation.

Compare the actual policy losses directly.

Avoid estimating performance relative to a supposedly optimal action selected using the same evaluation observations.

For the two-action DES, this separation is straightforward and should become mandatory.

## 12.4 Runtime measurement

The measured paired-block costs are entirely acceptable.

| Network | One paired block | Approximate serial cost of 16 blocks |
| --- | --- | --- |
| Fast control | 0.331 ms | 5.30 ms |
| Six stores | 4.920 ms | 78.72 ms |
| Twelve stores | 7.764 ms | 124.22 ms |

Each paired block already includes two policy trajectories.

Do not reinterpret a 16-block batch as a single expensive replication.

Compare batch sizes

$$
b\in\{1,4,16\}
$$

under identical batching rights for all methods.

Report:

- Physical trajectories.
- Paired blocks.
- Simulation CPU and elapsed time.
- Decision and evidence-update time.
- Batch overshoot.
- Ledger and scheduling time.
- Complete end-to-end runtime.
- Final independently evaluated operating cost.

I would retain the naturally fast control. It tests whether the procedure correctly recognizes that further optimization may be a poor economic investment.

There is no need to artificially enlarge the DES to reach the original 50–5,000 ms target.

## 12.5 Do not force Theorems 3A and 3B into Study 2

The existing DES supplies paired policy contrasts.

It has not yet demonstrated:

- One joint experiment providing valid counterfactual information about multiple contexts.
- A group-presence oracle with uniform conditional separation.
- A reliable outside-of-guard exception signal.

The inventory application can be scientifically valuable without these capabilities.

Study 1 should establish the benefits and limits of enhanced observation rights. Study 2 should use only what its actual simulator provides.

This keeps the operational benchmark independent and prevents synthetic circularity.

---

# 13. Final publication and strategic assessment

## 13.1 Updated evaluation

| Dimension | Current Phase 0 assessment |
| --- | --- |
| Scientific question | 9.2/10 |
| Mathematical correctness of supplied proofs | 9.0 |
| Main theoretical contribution | 8.7 |
| Theoretical cohesion | 8.8 |
| Current finite-sample solver competitiveness | 6.0 |
| Potential after strengthened comparison | 8.8 |
| DES engineering integrity | 9.0 |
| Demonstrated DES economic value | Pending |
| OR submission readiness | Premature |

The scores reflect referee judgment, not acceptance probabilities.

## 13.2 Recommended manuscript hierarchy

I would now organize the eventual paper as follows.

1. **Proposition 1.** The impossibility of unrestricted structural falsification.
2. **Theorem 1.** The economic price of shared patterns and local exceptions.
3. **Theorem 2.** The unavoidable price of adaptation to unknown exceptions.
4. **New comparative result.** Exact local minimax benchmark and finite separation using gap-aware inspection.
5. **Theorem 3A.** The value of genuinely informative coupled experiments.
6. **Theorem 3B.** A conditional localization extension under paid group diagnostics.
7. **Supporting results.** FWER, negative-transfer protection and evidence reuse.
8. **Experiments.** Controlled theoretical verification and one independently specified inventory application.

I would give the new comparative result higher manuscript priority than Theorem 3B.

It answers an especially important OR referee question:

> Can structural sharing strictly improve the economic performance attainable by an optimally calibrated direct simulation procedure under precisely defined information rights?

Your original theorem established an attractive minimax rate. The proposed addition supplies a more concrete affirmative answer for an important finite model.

---

# 14. Final sign-off

**I grant P0-D mathematical sign-off.**

The original Proposition 1, Lemma 1, Theorems 1–2, Theorems 3A–3B, Proposition 2 and Lemma 2 have survived this audit under their stated or narrowly clarified assumptions.

The finite-sample weakness discovered in the frozen solver should be preserved as an honest negative result. It provides a strong scientific reason for introducing and evaluating the improved inspection algorithm.

My final launch decisions are:

- **GO** for Phase 1 implementation, independent verification and CPU preflight.
- **GO following the specified preflight conditions** for the 150-configuration Study 1 production campaign.
- **GO** for freezing the proposed development-informed inventory rule libraries.
- **HOLD** Phase 2 confirmation outcomes until the independent valuation protocol is committed.
- **Maintain zero live LLM expenditure.**
- **Keep *Operations Research* as the primary target.**

The project now has a credible independent mathematical identity. Its next major challenge is demonstrating that structural information produces useful economic gains against strong competing methods, while preserving the cases where the simplest available rule is already the best operational choice.

Paper5_Phase1_Study1_Preregistration.md
