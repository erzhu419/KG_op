# Launch clearance verdict: **HOLD**

**Do not launch the 120-shard scientific Kill-Gate at commit 4e24daab03b48d2df7ce9b45c37575dff529d503 unchanged.** The code executes, and the research hypothesis remains worth testing, but the current implementation can issue an invalid GO.

The decisive findings are reproducible:

- A **complete 120-record test cohort returned GO even though every R3 non-inferiority check failed**.
- Another complete cohort returned GO with **missing budget contracts, an unpinned code identifier, and contradictory oracle-call counts**.
- With every transfer weight forced to zero, **L15 still generates different candidates from SCBO before feasibility**.
- The advertised SCBO and SAAS comparators are materially modified implementations; an additional candidate-screening rule changes when an irrelevant constant is added to the objective.

I independently verified the requested Git revision, reviewed all 13 production Python files under src/ and experiments/, and reran the supplied suite: **14 passed, zero warnings in the isolated test run**. I also ran small diagnostic counterexamples. No cluster jobs were submitted, and no tracked project source was changed.

The complete report and reproducible evidence are here:

- Paper3_R1_Audit_Evidence_4e24daab.zip

The report contains exact source locations, closure requirements, and the distinction between launch blockers and Phase 1 improvements.

## 1. P0 blockers and what can wait

| ID | Classification | Finding | Required closure |
| --- | --- | --- | --- |
| **P3-R1-01** | **P0** | K5 ignores its calculated non-inferiority result. | Make a prespecified non-inferiority bound control the verdict; inconclusive evidence must not pass. |
| **P3-R1-02** | **P0** | An all-null gate does not reproduce the complete baseline policy. | Share the ambient policy implementation and verify candidate/selection equivalence under forced-null transfer. |
| **P3-R1-03** | **P0 for the stated SOTA clearance** | Baseline implementations and candidate screening do not support “faithful SCBO / strong SAAS” claims. | Freeze documented comparator implementations or explicitly narrow the campaign’s conclusion to custom-baseline comparisons. |
| **P3-R1-04** | **P0** | Cohort validation checks internal agreement without validating the approved contract and receipts. | Bind aggregation to an immutable manifest and validate identities, budgets, counts, source, and result schema. |
| **P3-R1-05** | **P0 specification closure** | Several named conclusions exceed what the implemented contrasts and benchmarks establish. | Freeze whole-policy versus causal claims, frozen-SAA versus population feasibility, and assumed prices versus measured costs. |

**P3-R1-05 does not require rebuilding all four benchmarks.** Much of it can be closed by defining the experiment accurately. Additional experiments become necessary only where you retain the stronger claims.

The following can reasonably remain **P1 / Phase 1 work** after those corrections: a new protection theorem, a public application, a more complete corridor ablation, broader fidelity regimes, and comprehensive uncertainty calibration. Phase 0 should test whether the idea merits that investment.

The earlier six Codex repairs are substantive. The Cholesky fix, positive-weight component inputs, fold-specific active-set calculation, and infeasible trust-region initialization are present and pass their regressions. The aggregation and deployment repairs are **partial closures**, rather than sufficient launch certificates.

---

## 2. The remaining decision-function failures

### 2.1 K5 can pass despite failed non-inferiority

The aggregator calculates both:

Python

`no_sig_deg = ci95_high >= 0
ni_ok = ci95_low >= -ni_margin`

But its final K5 predicate requires gate_ok and no_significant_degradation; it **does not require noninferiority_pass**. See the [K5 decision code](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L377-L426).

I constructed a complete synthetic cohort whose R3 paired differences, defined as baseline minus proposed, were eight values of −2 and two values of +5. The mean difference is −0.6. The unmodified aggregator returned:

| Output | Result |
| --- | --- |
| Complete cohort | True |
| Paired 95% interval | [-2.0, 1.5] |
| Non-inferiority margin | 0.175 |
| Non-inferiority pass | **False** |
| K5 pass | **True** |
| Overall verdict | **GO** |

These are **constructed test records**, not optimization results. They demonstrate that the decision function accepts evidence compatible with substantial harm.

For a larger-is-better paired difference $D$, require

$$
\operatorname{LCB}(D)>-\Delta,
$$

where $\Delta$ is a scientifically meaningful, prespecified tolerance. If the interval is too wide, the result is **inconclusive**.

The current margin, $0.35\max(\widehat{\mathrm{SD}}_{\mathrm{SCBO}},0.5)$, is also outcome-dependent and sensitive to the composite score’s units. A fixed per-domain practical margin, or a scale frozen using separate pilot data, is preferable. A positive margin supports **non-inferiority within that tolerance**, not literal zero degradation.

### 2.2 “Unrounded final gate” is not actually unrounded

run_arm rounds final_gate_non_null to four decimals before aggregation. Therefore:

$$
0.150049\longrightarrow 0.1500,
$$

which changes failure into passage at the $0.15$ threshold. Bootstrap interval endpoints are also rounded before decision predicates. Moreover, the stored final gate was fitted **before the last expensive observation**—on 39 observations at the default budget. See the [arm output serialization](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/optimizers/arms.py#L674-L722).

Persist full precision, round only for display, and distinguish “gate at the last decision” from a gate refitted on the final dataset.

Averaging across constraints also hides consequential transfer. For example, if four independently sampled constraint mixtures each have non-null mass $0.15$, the probability that at least one uses a transfer component is

$$
1-0.85^4\approx47.8\%.
$$

The gate threshold is a diagnostic, not a policy-level safety probability. Save weights by constraint and step.

### 2.3 A consistent cohort can still be the wrong cohort

The loader verifies that all shards have one common code identifier and one common budget signature. It does not establish that those values match an approved manifest. Missing budget contracts become a common empty dictionary. Reported oracle counts are not reconciled with snapshots. See the [cohort loader](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L203-L239).

A second fixture omitted all budget contracts, used UNPINNED-NOT-A-SHA as the common code string, and reported one expensive call while snapshots claimed longer prefixes. It still returned COHORT_COMPLETE=True and GO.

Before launch, aggregation should validate against a manifest containing:

- Approved Git revision, production-code digest, specification digest, and environment.
- Exact cell/seed identities and arm configurations.
- Budgets, candidate policy, cost interpretation, and scoring rules.
- Required receipt schema, finite values, and internally consistent counts.

Also save **decision vectors, raw objective values, complete constraint vectors, and gate histories**. The current rounded score curves cannot support independent rescoring or post-selection stochastic validation without rerunning the optimizer.

---

## 3. Baseline and anti-cheating audit

### 3.1 The all-null fallback is a model fallback, not a policy fallback

The ambient constraint model $M_0$ is indeed the same GP configuration used by SCBO. The surrounding policy differs:

- Before feasibility, pure SCBO shapes its trust region using **mean constraint-GP lengthscales**.
- L15 always uses **objective-GP lengthscales**, including when every weight is $(1,0,0)$.

The mismatch is visible in the [pure arm](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/optimizers/arms.py#L363-L387) and the [proposed arm](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/optimizers/arms.py#L596-L655).

In a one-step actual-arm diagnostic with common initial data and random generators:

| Quantity | Observed |
| --- | --- |
| L15 non-null weight | 0.0 |
| Maximum lengthscale difference | 19.7085 |
| Maximum candidate-coordinate difference | 0.6475 |

This matters especially in the intended narrow-feasibility regime, where the initial design will frequently be infeasible.

**Repair:** factor the ambient candidate-generation and selection policy into a shared implementation. Under forced-null transfer, match the anchor, anisotropy, trust-region state, candidate pool, screening, and posterior sampling. Use random streams keyed by purpose for the regression; an unnecessary categorical draw can otherwise desynchronize a same-seed test.

### 3.2 The SCBO label currently overstates baseline fidelity

The implementation uses max(4, ceil(d/8)) as its failure tolerance while adding **one observation per iteration**. At dimensions 50, 56 and 60, it contracts after 7, 7 and 8 consecutive failures.

The original SCBO specification uses $\lceil d/q\rceil$, where $q$ is the actual batch size; with $q=1$, those values are 50, 56 and 60. Other differences include global candidates, prescreening, restart behavior, success tolerance, and response transformations. [proceedings.mlr.press](https://proceedings.mlr.press/v130/eriksson21a/eriksson21a-supp.pdf?utm_source=chatgpt.com)

These changes do **not** prove that your baseline is weaker everywhere. They mean that a win currently establishes superiority over your custom SCBO-like policy, rather than a faithful published implementation.

A shared candidate budget of 800 is defensible as an experimental control. You do not need to insist on every original default. But the departures must be deliberate, documented, and calibrated against a reference.

### 3.3 SAAS is a custom MAP variant

SAASMatern52GP uses two-start joint MAP with point-estimated shrinkage and lengthscales. It differs from both the main SAAS posterior integration and its documented MAP alternative.

There is an important qualification: **the original SAAS paper does include MAP inference**. Its supplement fixes four shrinkage values and selects using LOO predictive likelihood; therefore “MAP is automatically an invalid SAAS baseline” would be an unfair criticism. Your particular two-start joint procedure still needs accurate labeling and validation. [proceedings.mlr.press](https://proceedings.mlr.press/v161/eriksson21a/eriksson21a-supp.pdf?utm_source=chatgpt.com)

### 3.4 Candidate screening has an objective-offset defect

The nominal 800 candidates are reduced to at most 320 for joint TS. Part of the screen uses

$$
s(x)=-(\mu_f(x)-1.5\sigma_f(x))\,p_{\mathrm{feas}}(x).
$$

For positive lower-confidence bounds, reducing feasibility probability can increase this score. Adding an arbitrary constant to the objective changes the shortlist even though it does not change the underlying optimization problem. See the [screen implementation](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/optimizers/arms.py#L240-L265).

My deterministic probe changed **112 of the 320 retained candidates** after adding $+100$ to every objective mean.

Use the full intended TS pool or a clearly defined, translation-invariant shortlist with an exploration component. This affects several arms, so it is a shared algorithmic defect rather than evidence of intentional favoritism.

---

## 4. Corridor refinement and the six-arm comparison

### Is the 16-point gradient corridor cheating?

**No.** Surrogate optimization using already purchased data is legitimate algorithm design. I found no extra oracle queries in this routine, and a direct check confirmed that corridor optimization leaves the shared encoder’s weights unchanged.

However, equal final cardinality does not mean equal candidate-search capability. The proposal receives:

- Sixteen starts with thirty gradient steps.
- Search over the whole box.
- A possible surrogate-generated anchor that affects the remaining local pool.

Thus its influence extends beyond sixteen rows. The pure, Layer0 and MF arms do not receive an analogous capability.

For **whole-policy oracle efficiency**, this advantage is permissible. For **causal attribution to the learned representation or gate**, it is a confound.

I recommend L15-NoCorridorGrad and a common-proposal contrast. A GP-refined high-only competitor is also valuable. Competitors should optimize their own surrogates; they do not need access to your learned source representation.

### What the arms can establish

| Arm | Defensible interpretation | Main limitation |
| --- | --- | --- |
| SCBO | Ambient high-only custom control | Published-method fidelity is not established. |
| SAAS-SCBO | Sparse-prior MAP custom control | Inference differs from documented reference variants. |
| Layer0-Gated-CK | Whole-policy raw-coordinate contrast | Also changes the source model, removes $M_1$, changes validity handling, and removes corridor refinement. |
| HardFilter-L15 | Stress test of hard reliance on biased source feasibility | Eligibility, uncertainty, anchoring and fallback change together. |
| MF-Joint-L15 | Ungated joint-transfer stress baseline | Its expensive objective residual can remain trapped in a decoy-derived subspace. |
| L15-Stalactite-SCBO | Full proposed system | Wins establish the system’s efficacy under that comparison, not each component’s causal contribution. |

Your handoff already acknowledges whole-policy contrasts. Preserve that qualification consistently; the specification still uses “single-factor” language.

### The MF comparator has a deeper problem than a bad slope

MF-Joint-L15 trains its objective representation from $f_{\mathrm{low}}$, then places the **high-fidelity residual GP on that same at-most-eight-dimensional representation**. Even when $\rho=0$, the expensive objective cannot recover variation outside that representation. The arm also changes constraint gating and proposal policy. See the [MF implementation](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/optimizers/arms.py#L341-L441).

Consequently, beating it does not isolate decoy-objective immunity or establish superiority over competent multifidelity BO.

A useful matched comparator would retain your constraint models and proposals while changing only the objective treatment: signed-slope objective co-kriging with an **ambient high-fidelity residual**, preferably including an objective-specific null option.

The literal invariance claim is stronger and cleaner: change only $f_{\mathrm{low}}$, holding other observations and random streams fixed. My small actual-policy test with a $10^6$-scale corruption produced identical proposed trajectories. That is positive evidence. Add it as a permanent regression.

---

## 5. The four benchmarks and equal-cost accounting

### Benchmark credibility

| Benchmark | Suitable Phase 0 role | Necessary qualification |
| --- | --- | --- |
| CoupledTrig50D | Sparse, non-polynomial synthetic stress test | Objective-active coordinates are nested within constraint-active coordinates. |
| RotatedRing50D | Dense rotated-subspace stress test | Objective directions are also nested within the constraint subspace. |
| Rover56D_MF | Custom trajectory and discretization stress test | Control-polygon regularizers and sampled clearance do not constitute exact physical certification. |
| StochNet60D_MF | Custom stochastic inventory/pooling test | The expensive oracle defines a frozen SAA; regional constraints measure expected shortage, not stockout probability. |

I found **no optimizer access to hidden benchmark optima, coordinate sets, or true projection matrices**. These are structural limitations and naming issues, not evidence of hidden-label cheating.

For the synthetic tasks, source constraint geometry also reveals objective-relevant directions by construction. Phase 1 should include objectives with important directions outside the constraint subspace. See the [synthetic construction](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/benchmarks/nonpoly_50d.py).

For Rover, “curvature” is a control-polygon second-difference measure, and “actuator energy” is a squared-edge measure. Both are reasonable regularizers, but neither is a dynamics model. Obstacle clearance is checked at 200 samples, rather than continuously along the path. Its R3 constraints are trigonometric random projections; the wrong-map constraints computed internally are discarded. See the [Rover evaluator](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/benchmarks/rover_56d_mf.py#L250-L374).

StochNet similarly implements static regional pooling rather than intertemporal multiechelon dynamics. Its R3 constraints are synthetic projection functions rather than an actual mismatched-demand simulation. See the [network evaluator](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/benchmarks/stochnet_60d_mf.py#L101-L245).

### Frozen-SAA feasibility is not population feasibility

The StochNet expensive oracle reuses the same 200 demand scenarios. A constructed decision at seed zero produced:

| Evaluation | First constraint | Feasibility |
| --- | --- | --- |
| Frozen 200-scenario oracle | $-0.0010000$ | Feasible |
| Independent 50,000-scenario diagnostic | $+0.0025245$ | Infeasible according to that independent estimate |

The second result is itself an estimate, not a formal population certificate. The diagnostic demonstrates that the two estimands differ.

You can retain the benchmark unchanged for Phase 0 by explicitly targeting **optimization of a frozen 200-scenario instance**. Population-feasibility claims require independent post-selection evaluation, uncertainty assessment, saved decision vectors, and a declared validation budget.

### The price arithmetic is largely correct

For 40 expensive and 600 cheap calls,

$$
B(r)=40+\frac{600}{r},
\qquad r=\frac{c_{\mathrm{hi}}}{c_{\mathrm{low}}}.
$$

| $r$ | Shared cap in expensive-call units | Affordable pure-high calls |
| --- | --- | --- |
| 500 | 41.2 | 41 |
| 100 | 46 | 46 |
| 50 | 52 | 52 |
| 30 | 60 | 60 |
| 15 | 80 | 80 |

Using 41 calls under a cap of 41.2 is correct discrete-budget accounting. equal_nhi_40 is an explicitly different comparison that ignores source cost.

The important distinction is between **assumed oracle prices, primitive work, and wall-clock cost**:

- Rover’s natural_cost_ratio=100 is hardcoded. Its collocation ratio is $200/24\approx8.33$; extra terrain work does not by itself establish a measured 100-fold ratio.
- StochNet’s $200/4=50$ is a replication ratio. K1 at 100 compares against 46 pure-high calls, whereas ratio 50 compares against 52. You already produce the latter snapshot.
- Synthetic low evaluations internally use the high formula before corruption. This is a legitimate synthetic channel with assigned prices, not a measured cheap simulator.
- Shared encoder fitting occurs outside run_arm, so per-arm timing omits it when the encoder is supplied. Include it in end-to-end runtime comparisons.

The [meter implementation](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/benchmarks/base.py) does enforce the optimizer’s declared call budgets. I did not find uncharged high-fidelity labels entering the proposed policy.

---

## 6. Mathematical assessment of the encoder, LOO and stacking gate

### 6.1 The encoder learns a linear active subspace

The architecture learns a nonlinear response of a linear projection,

$$
\widehat g_{\mathrm{low}}(x)
=h_\theta\!\left(W_1(x-\tfrac12)\right),
$$

and the residual GPs use another linear projection $\widehat U^\top x$.

This is a learned ridge/active-subspace model. It is not a general nonlinear manifold representation. Column group sparsity is also coordinate-dependent: representing a dense rotation is possible, but recovery with the same sparsity penalty is not guaranteed.

Two theoretical gaps matter:

1. **Value-prediction $R^2$ does not control gradient error.** Small-amplitude, high-frequency errors can have large derivatives.
2. **Retaining 96% of average Jacobian energy does not guarantee preservation of a narrow feasible corridor.** A low-energy direction can determine feasibility.

Active-subspace theory explicitly separates sampling and approximate-gradient errors; your theorem should do so too. [arxiv.org](https://arxiv.org/abs/1408.0545?utm_source=chatgpt.com)

The implementation also retains consequential thresholds: validation $R^2=0.05$, proposal mass $0.25$, co-kriging mass $0.1$, slope $0.05$, margin $0.02$, and weight snapping $0.001$. “Preregistered hyperparameters” is an accurate description; “zero magic thresholds” is not.

### 6.2 The fold-specific active-set repair is mathematically meaningful

The implemented Schur deletion identity is correct:

$$
K_{-i,-i}^{-1}
=
(K^{-1})_{-i,-i}
-\frac{(K^{-1})_{-i,i}(K^{-1})_{i,-i}}
{(K^{-1})_{ii}}.
$$

The routine then recomputes the constrained slope decision separately in each fold. That fixes the earlier full-data active-set leakage. See the [LOO implementation](https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/models/gp_core.py#L128-L195).

But distinguish four claims:

- Exact deletion algebra at a specified covariance.
- Exact refitting of a constrained point estimator.
- Calibrated predictive distributions.
- A protection guarantee for adaptive optimization.

The tests support the first two, subject to numerical conventions.

Kernel parameters and normalization are estimated using the full dataset before deletion. This is conditional empirical-Bayes LOO, not complete-pipeline LOO. Moreover, later BO locations can depend on the observation retrospectively omitted.

The covariance also treats the selected active set as fixed without accounting for selection. At $\widehat\rho=0$, slope uncertainty disappears. For illustration, a likelihood proportional to $\exp[-\rho^2/(2s^2)]$, with known $s$ and a flat prior on $\rho\ge0$, yields

$$
\mathbb E[\rho\mid D]=s\sqrt{2/\pi},
\qquad
\operatorname{Var}(\rho\mid D)=s^2(1-2/\pi).
$$

A zero constrained MAP therefore does not imply zero posterior slope uncertainty.

For Phase 0, call the method **fixed-hyperparameter, active-set plug-in universal kriging**. Do not present it as an exact constrained Bayesian posterior.

### 6.3 What conservative_null_prior=1.5 actually guarantees

Your stacking objective is

$$
J(w)=
\sum_{i=1}^{n}\log\!\left(\sum_{k=0}^{2}w_kp_{ik}\right)
+\kappa\log w_0.
$$

With $\kappa=1.5$, the added term has the form of a Dirichlet$(2.5,1,1)$ regularizer. It reasonably favors the null. It is not a Bayes-factor safety certificate.

At an exact optimum, its generic null-weight floor is only

$$
w_0\ge\frac{\kappa}{n+\kappa}.
$$

At $n=40$, that is approximately **0.0361**. The regularizer permits more than 96% transfer weight.

The objective is concave in simplex weights, but not universally strictly concave: identical $M_1$ and $M_2$ predictions create a flat redistribution direction. BFGS in softmax coordinates, followed by snapping, should be checked through simplex optimality conditions and comparison with the null vertex.

Finally, stacking weights are predictive-combination weights, not posterior probabilities of model truth. Yao et al. provide the relevant predictive methodology and asymptotic arguments; they do not supply the proposed finite-sample BO no-harm theorem. [sites.stat.columbia.edu](https://sites.stat.columbia.edu/gelman/research/published/stacking.pdf?utm_source=chatgpt.com)

---

## 7. A defensible theorem structure

I recommend replacing the single broad “zero-negative-transfer” promise with four precisely scoped results.

### A. Exact decoy-objective invariance

Condition on unchanged low constraint outputs, high oracle, costs, availability, and random streams. If all decision machinery ignores finite $f_{\mathrm{low}}$ values, changing those values leaves the trajectory distribution unchanged.

Prove this by induction over decisions. This proposition fits the actual architecture and the diagnostic test.

### B. Sequential predictive protection

A prequential gate offers a cleaner finite-sample result than the current retrospective LOO gate.

Let $p_{k,t}$ be each expert’s density **before observing** $Y_t$, at the history-measurable chosen query. Set

$$
\pi_{k,t}\propto
\pi_{k,0}\prod_{s<t}p_{k,s}(Y_s),
\qquad
p_t=\sum_k\pi_{k,t}p_{k,t}.
$$

The mixture-product identity directly yields

$$
\sum_{t=1}^{T}-\log p_t(Y_t)
\le
\sum_{t=1}^{T}-\log p_{0,t}(Y_t)
+\log\frac1{\pi_{0,0}}.
$$

This is a pathwise cumulative log-loss bound, allowing adaptive queries and arbitrarily poor source experts when predictions precede outcomes. Online Bayesian log-loss regret is an established theoretical framework. [proceedings.mlr.press](https://proceedings.mlr.press/v37/hugginsb15.html?utm_source=chatgpt.com)

**Its comparator is the ambient expert on the same observed trajectory—not an independently run SCBO policy.** It does not automatically imply feasibility protection or optimization-regret protection.

### C. Representation error, feasible-boundary preservation and cost advantage

Use a restricted target class such as

$$
g_{\mathrm{hi},j}(x)
=h_j(U_\star^\top x)+r_j(x),
\qquad
\|r_j\|_\infty\le\varepsilon_{\mathrm{miss}}.
$$

Then separately control source-gradient learning, empirical covariance error, eigengap, source–target subspace mismatch, and the margin needed to preserve a useful feasible region.

Only after that should you derive evaluation complexity and economic break-even. If equivalent accuracy requires $N_0$ high calls without transfer and $N_1$ high plus $N_L$ low calls with transfer, then

$$
\frac{c_{\mathrm{hi}}}{c_{\mathrm{low}}}
>
\frac{N_L}{N_0-N_1},
\qquad N_0>N_1.
$$

The accounting is easy. Establishing the claimed reduction in expensive calls is the substantive theorem.

A group-lasso neural network alone does not justify $s\log(d/s)$ sample complexity. Sparse-coordinate and dense-low-rank cases need different assumptions.

### D. An explicit policy safeguard

A universal finite-budget guarantee against a separately run baseline at the **same total cost** is generally unavailable when arbitrary source information consumes budget and changes query locations.

A defensible weaker safeguard reserves an independent baseline stream. Returning the best certified incumbent from both streams cannot be worse than that baseline stream at its allocated budget. The guarantee must expose the budget slowdown.

This points toward **probe-then-commit source acquisition with bounded screening expenditure**. That is a stronger OR research direction than claiming that a fixed purchase of 600 low observations can never hurt.

---

## 8. Revised K1–K5 interpretation

| Criterion | Recommended rule |
| --- | --- |
| **K1** | Retain both prespecified baseline contrasts. Validate the comparators, define the synthetic-family statistic, and distinguish ratio-100 screening from natural-cost evidence. |
| **K2** | Either call the result whole-policy efficacy or add a common-proposal representation contrast. |
| **K3** | Define whether “two domains” means two benchmark functions or two distinct families. Match proposal behavior if attributing the gain specifically to calibration. |
| **K4** | Establish literal immunity through invariance; use a matched objective-transfer comparator for causal attribution. |
| **K5** | Require prespecified non-inferiority, retain full-precision trajectories, and report equal-total-cost harm separately from equal-high-call harm. |

The IUT improvement correctly removes retrospective baseline selection. It does not automatically calibrate all the other selections across benchmarks, regimes and mechanism claims.

For example, the synthetic family currently succeeds if either constituent benchmark succeeds. Freeze how that family is summarized. For confirmation, use a justified simultaneous or partial-conjunction procedure; for Phase 0, an explicitly exploratory investment rule is acceptable.

Ten pairs can reveal a large effect, but insufficient power must yield **inconclusive**, particularly for non-inferiority.

---

## 9. Phase 1 benchmarks and acceptance positioning

### MOPTA08: yes, with an honest source channel

Use the original **124-variable, 68-constraint** problem with all constraints intact. The creator-maintained distribution is now archived at Edinburgh DataShare. It is an appropriate external test of constrained scaling and baseline fidelity. [datashare.ed.ac.uk](https://datashare.ed.ac.uk/items/0e859824-c4b5-464a-81cf-9f9aab77db32?utm_source=chatgpt.com)

It does **not** automatically supply a natural cheap-fidelity channel. If a source emulator is trained using expensive MOPTA labels, charge that construction cost or explicitly formulate an offline/repeated-instance amortization setting.

Include a public-scale budget regime alongside the severe-scarcity regime. A 40-call experiment on a 124D, 68-constraint problem answers a different question from the original larger-budget studies.

### Pair it with public stochastic OR evidence

SimOpt **FACSIZE-1** minimizes deterministic installation cost subject to a joint stockout probability constraint. It is useful for stochastic-feasibility validation, but its deterministic objective cannot alone validate your expensive-objective and decoy-objective claims. A high-dimensional extension must be documented as an extension. [SimOpt 1.2.0 documentation](https://simopt.readthedocs.io/en/latest/models/facilitysizing.html?utm_source=chatgpt.com)

SimOpt **SAN-2** offers an expected-duration objective with stochastic expectation constraints and a configurable network. Its constraints must remain labeled expectation constraints, not chance constraints. [SimOpt 1.2.0 documentation](https://simopt.readthedocs.io/en/latest/models/san.html?utm_source=chatgpt.com)

A persuasive suite would combine:

1. Public deterministic constrained scaling, such as MOPTA08.
2. A public stochastic OR model with independent final validation.
3. A physical model exposing a genuine resolution or reduced-model fidelity hierarchy and measured costs.

### The publishable novelty needs to be precise

AERO-BO already combines learned input/output representations with GPs for constrained BO and studies MOPTA08 and an aeroelastic application. Thus “learned latent constrained BO” alone is not a sufficient novelty claim. [doi.org](https://doi.org/10.1088/2632-2153/ae0efe?utm_source=chatgpt.com)

Your stronger thesis is:

> **When can cheap, unreliable constraint observations reveal useful feasibility geometry, and how should sequential evidence and cost determine whether that geometry is trusted and purchased?**

For **Operations Research**, prioritize the economic sampling decision, stochastic certification, cost break-even, and operational meaning.

For **NeurIPS**, prioritize a new sequential protection or representation result, carefully scoped assumptions, documented competitive baselines, and ablations separating representation, gate and proposal optimization.

Passing Phase 0 would justify pursuing that program. It would not itself establish an acceptance-grade contribution.

## 10. Required next action

Close the four technical P0s and the specification P0 in one revised, frozen commit. Rerun the existing suite plus targeted tests for:

- False-GO rejection and actual non-inferiority enforcement.
- Forced-null policy equivalence.
- Objective-offset-invariant candidate selection.
- Manifest, budget, identity and receipt validation.
- Decoy-objective invariance and full-precision logging.

Then obtain the actual run-scoped scheduler receipt. The wrapper now improves snapshot separation and dry-run behavior, but I could not independently verify live node placement, reservation settings, dispatch scope, or the claimed global_waves=1 from this repository alone.

**The code is ready for focused repair and a short re-clearance review. It is not yet ready to make the proposed 120-shard GO/KILL decision.**

Paper3_R1_PostBuild_Audit_4e24daab.md文档打开文件
