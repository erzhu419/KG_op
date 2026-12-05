# Paper 3 — Round 4 Strategic Diagnosis & Fork Recommendation

**Date:** 2026-12-05 (Asia/Shanghai)  
**Reviewed production commit:** `d119b0918a531c7b2541ba08e9a18cc84e6c19cc`  
**Recommendation:** **Option B(i), limited to one preregistered Phase 0v2 pilot. Phase 1 remains HOLD.**

## Executive judgment

Retire the mandatory Layer-1.5 neural bottleneck as the central scientific commitment. Treat representation learning as one replaceable expert. The question worth testing is: **when does purchasing an unreliable cheap constraint channel improve feasible optimization enough to repay its cost?**

The ledger establishes failure of the current method under its registered criteria. It also contains a useful transfer signal, particularly Layer0 on StochNet R1. That justifies one bounded attempt, not an assumption that a four-part redesign will work. Option A would change evaluation, representation, covariance, and purchasing simultaneously, making a positive result difficult to explain. Increasing dimension until the controls struggle would not resolve the present problem.

The proposed “High-D Empirical-Bayes LOO Trap” is a plausible contributing mechanism, but the evidence does not establish the stated causal story. Several quantitative and code-level claims in the handoff need correction before they become paper claims.

### Evidence boundary

I read the supplied Round 4 handoff, reviewed the relevant production implementations at the frozen commit, and checked arithmetic independently. The local checkout is clean and its HEAD equals the stated commit. The diagnostic script, its output JSON, the completed campaign receipts, and per-seed paired results were not supplied and are not present at that branch head. Therefore the reported ledger and diagnostic scores are supplied evidence, not independently reproduced measurements. The potential predictive-variance mismatch below is an unresolved check, not a confirmed diagnostic bug. No new BO campaign or cluster submission was performed.

## 1. Scientific post-mortem

### 1.1 The four mechanisms: revised findings

| Proposed mechanism | Assessment | What must change in the scientific claim |
|---|---|---|
| High-dimensional empirical-Bayes LOO optimism suppresses transfer | Plausible, with important ranking reversals; causation unproven | Separate hyperparameter reuse, adaptive-design shift, variance calibration, and model misspecification. Low-dimensional M2 is not an honest control merely because it has few lengthscales. |
| Latent-only covariance causes overconfidence | Predictive calibration failure is strongly suggested, conditional on a matched score calculation | Missing ambient residuals are one explanation. Noise conventions, amplitude bounds, and plug-in representation/mean uncertainty are additional explanations. |
| Shared encoder starves relevant constraint directions | Credible representation failure; claimed mechanism overdetermined from available evidence | Outputs are already robustly standardized; per-head trace dominance has not been demonstrated by the supplied table. Several benchmark-function descriptions are inaccurate. |
| Fixed 600-call purchase causes R3 economic harm | Correct opportunity-cost diagnosis | Extra expenditure guarantees fewer available HF calls, not strictly worse realized performance on every run. A 100-call probe reduces the initial bill sixfold, not necessarily regret sixfold. |

### 1.2 The LOO table contradicts “M2 cannot overfit, so its LOO is honest”

The following gaps are direct arithmetic on the rounded handoff values, in nats per point:

| Constraint | M0: LOO − test LPD | M2: LOO − test LPD | M2 − M0 test LPD |
|---|---:|---:|---:|
| CoupledTrig R1 c0 | 0.90 | **12.47** | −12.18 |
| CoupledTrig R1 c2 | 0.96 | **5.23** | −4.79 |
| RotatedRing R1 c2 | **5.00** | 3.07 | +1.34 |
| RotatedRing R1 c3 | 3.16 | −0.11 | +2.21 |
| Rover R1 c1 | 1.88 | −0.21 | +1.27 |
| StochNet R1 c0 | 2.05 | **4.70** | −3.62 |
| StochNet R1 c2 / CVaR | 2.86 | 1.93 | +0.52 |

There are genuine model-ranking reversals on Ring, Rover, and CVaR. There are also rows where rejecting M2 agrees with the supplied held-out log score. The displayed M0 gaps span 0.90–5.00, rather than the stated 1.5–4.7. Calling one family “honest” and the other “hallucinated” is not supported.

Analytic LOO can be exact conditional on fitted covariance hyperparameters while failing to evaluate the entire fitting procedure. Using a held-out response to fit those hyperparameters, then deleting it only from the conditional prediction, leaves target information in the procedure. Full Bayesian LOO instead integrates against the leave-one-out parameter posterior; a frequentist procedural comparison refits all target-dependent parameters and preprocessing in each fold. This distinction is established, not a new discovery [R1, R2].

The setting adds another complication: if the training inputs came from BO, later query locations were chosen using earlier responses. Deleting an earlier response while retaining all later inputs does not reproduce forward prediction. Comparing that score to fresh uniform test points also changes the input distribution. Neither phenomenon determines the sign of the gap by itself. A single instance and 200 test points cannot identify how much comes from each cause.

The parameter-count argument is a risk indicator, not a proof. Marginal likelihood already contains a complexity penalty; low-dimensional kernels, amplitude/noise tuning, estimated transfer means, and learned representations can also be overconfident. Pointwise LOO vectors, not just their averages, determine stacking weights.

Use prediction error rather than ratios of R². If the models share the same test targets, Ring c2 R²=.88 versus .25 implies M2/M0 MSE=.12/.75=.16, or 84% lower MSE. StochNet CVaR .76 versus .18 implies approximately 71% lower MSE. Rover's M2 values −.18 and −.09 remain worse than predicting the test-set mean, despite improving on M0.

### 1.3 Resolve the predictive-density target before diagnosing covariance geometry

In the frozen implementation, both `ExactMatern52GP.predict()` and `UniversalKrigingGP.predict()` return latent-function standard deviation. Their LOO covariance calculations include fitted observation noise. If the unavailable diagnostic script used the returned standard deviation directly for test LPD, the comparison used different predictive targets [C1].

For an observation-predictive comparison in original target units, the usual variance is

\[
v_y(x)=v_f(x)+s_y^2\sigma_{\rm noise}^2.
\]

Numerical jitter should be handled consistently and distinguished from physical noise. If the intention is to score deterministic latent simulator values instead, report that target explicitly and make both sides comparable. This check may change the magnitude or ranking of the reported gaps; it cannot currently be assumed either to explain them or to be harmless.

Decompose Gaussian test LPD as

\[
-\tfrac12\left[\log(2\pi)+\log v(x)+(y-\mu(x))^2/v(x)\right].
\]

Report mean log variance, standardized squared-error quantiles, and 90%/95% coverage, alongside MSE. High R² and bad LPD indicate that mean accuracy and uncertainty quality differ; they do not uniquely identify a missing orthogonal kernel.

There are additional implementation asymmetries: M0's normalized signal-variance lower bound is .05, whereas the universal-kriging models permit .001. Representation and low-mean estimation uncertainty are not fully propagated. Match or ablate these before attributing all asymmetry to 50–60 ARD lengthscales [C1].

### 1.4 Representation failure is real enough to investigate, but the stated explanation is too simple

The encoder already uses per-constraint median/MAD standardization, then weights Jacobian Grams using clipped positive validation R². It does not balance each head's Gram by its trace. A large-gradient head can therefore dominate, but the claim that working capital supplied 96% of energy requires the actual per-head traces and spectra. The 96% truncation threshold is not itself evidence of a 96% contribution from one head. The implemented effective-rank floor is two, so r_eff≈2.1 is also partly an algorithmic boundary [C2].

Two benchmark descriptions in the handoff are incorrect:

- StochNet working capital is deterministic but includes bilinear stock–capacity products. It is not strictly linear [C4].
- Rover curvature is the maximum norm of second differences of the control polygon. It is not a quadratic form. Rover energy is a full-rank quadratic [C5].

A small independent linear-algebra check on the frozen Rover instance found that the exact uniform-input gradient Gram for energy has rank 56, yet its top 12 directions capture approximately 94.9% of its trace; 13 capture 96%. Its top two capture only 27.1%. This supports concern about truncation to two or three directions. It does not prove that a rank-12 bottleneck alone caused the failure. Training, regularization, shared heads, and subsequent truncation remain confounded. Gradient-energy capture also does not guarantee uniform or near-boundary accuracy.

The reported validation R² is computed on residual-filtered low-fidelity validation points. It measures internal source fit, not high-fidelity usefulness or tail-risk calibration. The strong R3 fit on Rover (.891) and StochNet (.576) illustrates precisely that distinction. Residual filtering can also hide difficult tail cases [C2].

Finally, a 200-point uniform test set contains only about .1 expected feasible Rover points and .8 StochNet points at the reported volumes. Global prediction scores cannot resolve the early-feasibility question. Add a common local candidate-distribution test set, selected using training information only, and report it separately from uniform tests.

## 2. Additional confounders and the three puzzling outcomes

### 2.1 Layer0's StochNet result is promising but narrower than the handoff claims

At r=100, Layer0 has 10/10 feasible runs and SAAS has 9/10. The score gap can be driven largely by that one failure. Illustratively, treating the failure score as exactly 120 gives the nine successful SAAS runs a mean of (10×48.69−120)/9≈40.77, close to Layer0's 40.66. The actual failure includes a violation term, so this is a decomposition illustration, not a reconstructed result.

At the natural r=50 tariff, Layer0 40.66±.93 and SAAS 40.68±.90 essentially tie. Paired Layer0-versus-SAAS confidence intervals were not supplied. Ten successes are useful evidence, but even 10/10 has a two-sided exact 95% binomial lower confidence limit of approximately .692. Equal ARD dimension does not imply equal effective flexibility or cancellation of bias.

The complete ledger supports selective transfer, rather than superiority of the L15 package: pure-HF controls dominate much of CoupledTrig/Ring; Rover is largely a feasibility failure; the strongest positive operational signal comes from the simpler ambient transfer arm. K3 validates a benefit over hard filtering under bias, but that comparator's weakness cannot establish overall method competitiveness.

### 2.2 Earlier HF feasibility and lower wall time are not yet economic wins

The production order is ten common HF calls followed by the 600-call low-fidelity purchase. Thus first-feasibility cost in HF units is

\[
C_{\rm FF}=T_{\rm HF}+600/r\,\mathbf1\{T_{\rm HF}>10\}.
\]

For StochNet at r=50, Layer0's quoted HF step 20.3 becomes cost 32.3 if all first successes occur after initialization. That would trail SAAS's 26.4 and SCBO's 29.6. Initial successes reduce the adjustment; actual receipts are required for the exact value [C3].

The aggregator also repeats the full-trace first-feasibility field at each tariff. At an earlier cost prefix, this can describe a success outside that prefix. Its wall-time field is similarly the full arm time: pure arms ran 80 HF calls, whereas the economic comparisons use their 46/52-call prefixes and dual arms ran 40. The reported wall times do not establish equal-cost computation savings. These are interpretation/reporting issues; the validated terminal cost snapshots remain separate [C6].

### 2.3 Why did the corridor lose on CoupledTrig R1?

The supplied means, 2.56 versus 1.92, need a paired interval before being treated as a reproducible effect. Several concrete mechanisms can produce the difference [C3]:

- Corridor descent optimizes the calibrated low-fidelity mean, omitting the high-fidelity residual GP and predictive uncertainty.
- It uses violations in raw units with a fixed .02 offset, giving constraints different effective priorities.
- Constraints with M2 weight at or below .1 receive zero transfer slope in this search, so the gradient can ignore a constraint still active in acquisition.
- Before feasibility, a corridor point can become the anchor of the entire trust-region pool. Its influence is much larger than adding sixteen candidates.
- Generating 584 rather than 600 TR candidates can change later consumption of mutable random streams, confounding a pathwise ablation.

Replay the first changed action and distinguish selection of a corridor point, a changed anchor, and changed random draws. Use purpose-and-iteration-indexed streams in the next pilot. Keep corridor gradients off until the prediction and purchasing questions are answered.

### 2.4 Why can a mean gate of .003 produce a large loss?

The implementation samples a complete expert component for each constraint's joint Thompson draw [C2]. A small mixing probability can occasionally invoke that expert at full strength. If .003 were constant over 30 decisions and four constraints, the probability of at least one non-null draw would be

\[
1-(1-.003)^{120}\approx .303.
\]

Actual weights are adaptive and heterogeneous, so this is an illustration, not an estimate from the logs. An average can also conceal one large spike. The reported W–T–L=2–7–1 already indicates three non-tied terminal outcomes, including one harmful outcome; it does not establish that only one trajectory changed.

A small predictive perturbation can switch an acquisition winner near a tie. The next response changes the GP and TR state, creating lasting path dependence. A final zero gate cannot undo those observations. Record maximum and accumulated non-null weights, component choices, first action divergence, and TR states.

### 2.5 Why did MF-Joint-Matched resist decoy objectives?

Its signed transfer coefficient and high-fidelity residual allow it to attenuate or reverse the low objective [C3]. CoupledTrig's low objective explicitly retains .20 times the true objective; an inferior optimum is not equivalent to zero predictive information [C7]. In Rover, constraint feasibility often limits progress, and when no candidate is jointly feasible in the sampled constraints, SCBO selection uses violation rather than the sampled objective. Observed infeasibility alone does not prove this happened; component/candidate logs would establish it.

Keep the robust MF comparator. Do not strengthen decoys until it fails. Preserve K4=false for v1, and make a narrower v2 claim about useful constraint information under cost, without requiring objective transfer to be catastrophically bad.

## 3. Recommended technical fork

### 3.1 Prequential weighting: the theorem and its limits

Let every predeclared expert algorithm produce a normalized density p_(k,t)(y) using only information available before response Y_t is revealed, including the selected input. With unit-rate likelihood updating,

\[
w_{k,t}\propto\pi_{k,0}\prod_{s<t}p_{k,s}(Y_s),\qquad
q_t(y)=\sum_k w_{k,t}p_{k,t}(y),
\]

the following holds pathwise:

\[
\sum_{t=1}^T-\log q_t(Y_t)
\le\sum_{t=1}^T-\log p_{0,t}(Y_t)+\log(1/\pi_{0,0}).
\]

The proof is the mixture identity: the product of sequential mixture densities equals the prior-weighted sum of expert likelihood products, which includes the null expert's contribution. Adaptive query locations and refitting experts from past observations are allowed. This is established prediction-with-experts machinery [R3].

The comparator is the null predictor on the mixture policy's realized trajectory. It is not independently executed SCBO, optimization regret, calibration, feasibility, or an equal-cost guarantee. Per-constraint bounds add; they do not establish that the real constraints are independent.

Preserve the actual mixture density if claiming this identity. Tempering, forgetting, snapping weights to zero, and arbitrary expert insertion require separate analysis. A source-use or purchase decision may have its own conservative rule, but the prediction bound does not then become an action bound. Future low-data purchases can update a predeclared expert algorithm; new experts must not receive retroactively rescored performance on labels already inspected.

The old stacking regularizer `conservative_null_prior=1.5` is not a prequential probability. Set an explicit prior mass, for example .8 on the null, and fix total source-family mass as the bank grows. Use original constraint units, past-only normalizers, and the agreed observation-density convention.

### 3.2 Cold start without another 10–15 HF validation calls

Buy the 100-call probe before revealing the initial HF responses if those responses will score its experts. Use the first five of the already-budgeted ten common Sobol points for initialization and scaling. Predict points six through ten sequentially, saving densities before each response, then make adaptive decision eleven. The prediction guarantee starts after the five-point burn-in.

This changes purchase order relative to v1 and must be billed explicitly. Alternatively, retain the old order and begin prequential scoring at call eleven; that sacrifices early evidence. Fitting a redesigned bank after seeing all ten responses and retrospectively calling their scores prequential is not acceptable.

Five scores are weak evidence. Use a conservative prior and broad, regularized predictive distributions; do not force a transfer decision by a deadline. Prequential evaluation removes that form of score reuse, not high-dimensional overfitting itself. A 100-call probe already consumes one or two HF cost units at the stated tariffs.

### 3.3 Small adaptive bank and calibrated residuals

Use a small, predeclared bank per constraint: ambient high-only GP; ridge low mean plus ambient residual; nonlinear KRR low mean plus ambient residual; and one trace-balanced active-subspace expert with a hybrid residual. Compare regularized/isotropic ambient fitting in the diagnostic as well. Keep low-only model selection separate from high-data prequential expert scoring.

For per-head gradient Grams C_j, a trace-balanced construction is

\[
\widetilde C=\sum_j a_j\frac{C_j}{\operatorname{tr}(C_j)+\epsilon_j},
\]

where reliability weights a_j and stabilization are chosen from low-only information. Otherwise trace balancing can promote noisy gradients. Inspect per-constraint subspaces or their small union when a shared subspace destroys a binding constraint. Linear ridge is not a cure for quadratic or maximum-of-norms targets; the nonlinear expert is essential.

A strictly orthogonal residual kernel uses P_perp=I−UUᵀ:

\[
k(x,x')=\sigma_z^2 k_z(U^\top x,U^\top x')+
\sigma_\perp^2\kappa(\|P_\perp(x-x')\|/\ell_\perp).
\]

Using k_iso(x,x′) instead is an ambient residual, which may be useful but should be named accurately. An additive latent/orthogonal construction misses interactions; the ambient version is a pragmatic candidate. Neither guarantees zero overconfidence or zero overfitting. Amplitude can shrink to zero, distances can concentrate, and the representation is estimated. With r latent ARD lengthscales, one residual lengthscale, two amplitudes, and noise, there are at least r+4 covariance hyperparameters, plus trend/transfer parameters—not r+2.

### 3.4 Probe-then-commit must distinguish informativeness from additional-data value

The source bill is 600/r HF units for full purchase and 100/r for the probe. The remaining 500 cost five HF calls at r=100 or ten at r=50. They must improve decisions enough to justify that opportunity cost. Strong evidence that the first 100 observations are useful does not establish that buying another 500 is valuable.

Stop buying and stop using are separate decisions. Keep a useful expert trained on 100 observations even when more data are not worth buying. Conversely, if an unhelpful source triggers a full purchase with probability p, its expected purchase is 100+500p, not 100. At p=.1, the saving relative to 600 is fourfold.

Initially use one purchase checkpoint, for example after HF call 15. Build and freeze the controller using only discovery data, including 50-versus-100 learning-curve predictions on already purchased low data and evidence about binding expensive constraints. The controller must declare how it estimates the value of another 500 relative to spending that budget on HF calls. A positive prequential likelihood ratio alone is insufficient. If there is no credible marginal-value estimator yet, run the fixed-100/fixed-600 comparison first and defer the adaptive arm; do not disguise an informativeness threshold as an economic theorem.

There is no distribution-free, equal-budget, zero-harm guarantee for purchasing potentially useless information. An independently maintained baseline stream can provide protection at its reserved HF allocation. A rejected probe with truly unchanged baseline state reproduces the baseline at B−probe_cost, not at B. Once transfer has changed actions, a later rejection cannot restore the old history. A local action-stability result needs a score gap: score perturbations bounded by delta preserve the baseline winner only when its gap exceeds 2delta.

## 4. A bounded, falsifiable Phase 0v2 protocol

This is an investment screen, not a replacement for the complete v1 benchmark table. Preserve every v1 failure and the original verdict.

### Stage D — prediction identification, before a BO rerun

Use three discovery instances per R1 benchmark, fixed now as seeds 0, 1, and 2. On shared exogenous HF designs at n=10,15,40, compare conditional analytic LOO, full fold-refitted LOO including normalization, and chronological forward prediction. Fit M0, M2, and ambient transfer on exactly the same data. Include a regularized ambient control and matched variance/amplitude conventions.

Evaluate on common 200-point uniform and 200-point local candidate-distribution sets; construct local inputs from training information only. Report all constraints, coverage, LPD decomposition, MSE, and feasibility probabilities. Replay existing BO histories separately to expose adaptive-distribution effects. All these are discovery analyses. Diagnostic test labels must not enter any optimizer or source learner.

Compare source sizes 100 and 600 and inspect the early n=10 and 15 prefixes. Require a usable local prediction gain on an expensive StochNet risk/service constraint before funding the optimization pilot. A gain only on working capital is insufficient. If matched predictive targets remove the supposed trap, abandon that causal headline even if a narrower source-use experiment remains worthwhile.

### Stage P — four cells, 20 fresh paired instances, seven arms

Freeze fresh instance seeds **20–39**, four cells, and the primary tariffs before running:

| Cell | Cost ratio r | Total budget B in HF cost units |
|---|---:|---:|
| RotatedRing R1 | 100 | 46 |
| RotatedRing R3 | 100 | 46 |
| StochNet R1 | 50 | 52 |
| StochNet R3 | 50 | 52 |

These are 80 shards and 560 arm runs. Use independent random streams by purpose and iteration, common initial HF inputs, paired instance parameters, and nested low-data prefixes. Across the new bank arms, hold objective model, candidate count, acquisition, and proposal geometry fixed; disable corridor gradients. Keep original policy cores for the controls.

For StochNet v2, expose the deterministic working-capital formula as the same cheap feasibility check to every arm and keep the three stochastic constraints black box. This is an explicit v2 information-contract change, not a reinterpretation of v1. It prevents the operational result from depending on withholding an already cheap budget calculation. Raw v1 numbers are not results under this changed contract.

| Arm | Identification purpose |
|---|---|
| SCBO-q1 control | Ambient pure-HF alternative |
| SAAS-MAP-SCBO control | Sparse pure-HF alternative |
| Layer0-Gated-CK, fixed 600 | Strong existing simple transfer alternative |
| Prequential bank, fixed 100 | Is the probe already sufficient? |
| Same bank, fixed 600 | Does the larger purchase have value? |
| Same 600 bank with latent expert replaced by a matched ambient expert | Does latent structure add value? Preserve prior allocation and source access. |
| Same bank, adaptive 100→600 | Does the purchase decision earn its complexity? Freeze its rule and one checkpoint at HF15. |

The purchase rule must be specified and frozen from discovery work before opening this cohort. If a credible marginal-value rule cannot yet be specified, stop before Stage P. Do not design the adaptive rule on fresh pilot outcomes and count those outcomes as its validation. The proposed budget is one seven-arm cohort, not a series of redesigned attempts.

At full purchase, dual arms receive 40 HF calls. At probe-only purchase they receive 45 on Ring or 50 on StochNet. The pure controls receive 46 or 52. Record purchase timestamps; the initial probe shifts the cost axis before the first HF call in new prequential arms.

### Endpoints and explicit promotion rules

Make normalized cost-integrated feasible utility the primary endpoint:

\[
U(c)=\begin{cases}0,&\text{no feasible point yet},\\
\operatorname{clip}((F_{\rm ceil}-f^*_{\rm feas}(c))/F_{\rm ceil},0,1),&\text{otherwise},\end{cases}
\qquad A=\frac1B\int_0^B U(c)\,dc.
\]

Use the already fixed ceilings 6 for Ring and 120 for StochNet. Report terminal penalized objective, feasibility failures, and cost to first feasibility censored at B for all runs. Do not average only successful runs. Preserve raw per-seed curves and prefix wall times.

The following numerical thresholds are proposed v2 engineering decisions, not conclusions from v1 or guarantees about population risk. Freeze them before fresh results:

1. **Operational value:** the prespecified adaptive candidate on StochNet R1 must improve mean A by at least .02 against each of SCBO, SAAS, and Layer0, with paired 95% lower confidence bounds above zero. Its terminal penalized objective must also be noninferior within 5 units against each. Requiring all comparisons is an intersection criterion, not permission to choose the easiest control afterward.
2. **R3 protection:** at equal total cost, require terminal noninferiority against both pure-HF controls in both R3 cells, retaining fixed margins .45 on Ring and 5 on StochNet. Inspect every feasibility discordance. Twenty instances cannot certify absence of rare catastrophic failures.
3. **Purchase value:** on StochNet R1, adaptive purchasing must improve A over fixed 100 with a paired lower confidence bound above zero, and be noninferior to fixed 600 with A-margin .02. On each R3 cell, require A noninferiority to fixed 100 within .02 and average low calls at most 150, equivalent to at most two full purchases among twenty instances for this binary controller. This directly tests both unnecessary commitment and failure to buy useful data.
4. **Representation attribution:** keep a latent-geometry headline only if the matched latent-versus-ambient expert replacement has a positive paired A contrast on Ring R1. Failure here can remove the geometry claim without proving the whole bank useless.
5. **One analysis at the frozen sample size:** specify the paired confidence-interval algorithm and random seed in the manifest, and inspect its treatment of ties and failures. A paired bootstrap is a pilot estimate, not a distribution-free guarantee. Inconclusive means no Phase 1 promotion; no opportunistic seed extension, tariff selection, or endpoint substitution.

If fixed 100 matches or dominates adaptive acquisition, simplify the algorithm and drop the economic-commitment claim. If the new candidate cannot beat SAAS and Layer0 at natural cost, kill this proposed Paper 3 method before Phase 1. An improved density score alone does not meet the investment gate.

Keep CoupledTrig, Rover, R2, and MF-Joint-Matched in the subsequent full confirmation if the focused screen passes. Their omission from this small screen is a declared narrowing of the investment question, not evidence that those failures have disappeared.

Dynamic purchases and budgets require a new v2 manifest and receipt-reconstruction contract. Do not relabel v2 as another run of the immutable v1 specification. Log predictive densities before labels, expert versions, all source queries, purchase decisions, action random streams, and cost-prefix metrics.

## 5. What could support an OR / NeurIPS paper?

The novelty bar is substantial. Model-selection overfitting is established [R1]. Likelihood aggregation has standard regret identities [R3]. Cost-sensitive multi-information-source optimization already exists [R4]. rMFBO specifically addresses unreliable information sources; its no-harm comparison permits one extra HF query and assumes, among other conditions, a correctly specified GP with known covariance and regularity of the acquisition [R5]. Input-dependent fidelity is also explicit prior art [R6].

The possible contribution is **constraint-critical prediction and source purchasing in the scarce-HF regime**, with an honest connection between statistical evidence and decision value. For OR, prioritize a defensible source-value policy, measurable feasibility/cost benefits, and external operational validation. For NeurIPS, identify the adaptive evaluation failure systematically and provide a genuinely new constrained decision guarantee or method beyond the standard mixture lemma. A new name for a bundle of existing repairs is insufficient.

Build theory in layers: conditional versus procedural LOO identification; a precisely scoped prequential log-loss result; a separate action-stability or reserved-baseline result with explicit assumptions; and a finite-budget purchasing analysis that exposes the opportunity cost. Do not claim that predictive log-loss protection implies equal-budget optimization protection.

For Phase 1, use a public simulator with a defensible cheap channel, such as replication-count fidelities, and independently validate selected chance/CVaR decisions on fresh scenarios. StochNet's frozen 200-scenario oracle is a deterministic sample-average approximation; passing it does not certify population risk [C4].

SimOpt FACSIZE-1 supplies a relevant public chance-constrained setting, but its default is three facilities; any high-dimensional extension is a new instance family that must be published and identified as such [R7]. MOPTA08 is useful as an external high-dimensional constrained benchmark, but its public release does not automatically provide a legitimate cheap source. Historical/surrogate sources need an honest training/acquisition bill [R8, R9]. Move to these only after the bounded pilot earns the investment.

**Decision:** fund one bounded Option B(i) pilot. Retain prequential evaluation, make representation optional, and require the source purchase to repay its cost on decisions. Phase 1 remains HOLD until those tests pass.

## Sources and reproducibility

### Supplied evidence

- Round 4 `01_handoff(5).md`, supplied with this request; SHA-256 is recorded in the accompanying arithmetic evidence.
- Local frozen Git checkout: `KG_op_round3/Latent_Stalactite_BO`; clean at the reviewed commit.
- The accompanying arithmetic file reproduces the LOO/test gaps, R²-to-MSE ratios, and illustrative cost/probability calculations. The Rover script and output document the limited linear-algebra check. Neither is a replacement for raw campaign receipts or the missing diagnostic script.

### Frozen code permalinks

- [C1: GP fitting, LOO, predictive variance](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/src/models/gp_core.py)
- [C2: encoder, stacking, and BMA sampling](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/src/models/l15_stalactite.py)
- [C3: optimizer arms, purchase order, corridor, and MF objective](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/src/optimizers/arms.py)
- [C4: StochNet benchmark](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/src/benchmarks/stochnet_60d_mf.py)
- [C5: Rover benchmark](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/src/benchmarks/rover_56d_mf.py)
- [C6: aggregator and fixed margins](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py)
- [C7: synthetic source construction](https://github.com/erzhu419/KG_op/blob/d119b0918a531c7b2541ba08e9a18cc84e6c19cc/Latent_Stalactite_BO/src/benchmarks/nonpoly_50d.py)

### Primary literature and benchmark sources

- [R1: Cawley & Talbot (2010), On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://jmlr.org/beta/papers/v11/cawley10a.html)
- [R2: Vehtari, Bürkner & Gabry, LOO for non-factorized models](https://mc-stan.org/loo/articles/loo2-non-factorized.html)
- [R3: Huggins & Tenenbaum (2015), Risk and Regret of Hierarchical Bayesian Learners](https://proceedings.mlr.press/v37/hugginsb15.html)
- [R4: Poloczek, Wang & Frazier (2017), Multi-Information Source Optimization](https://proceedings.neurips.cc/paper_files/paper/2017/hash/df1f1d20ee86704251795841e6a9405a-Abstract.html)
- [R5: Mikkola et al. (2023), Multi-Fidelity Bayesian Optimization with Unreliable Information Sources](https://proceedings.mlr.press/v206/mikkola23a.html)
- [R6: Fan et al. (2024), Multi-fidelity Bayesian Optimization with Multiple Information Sources of Input-dependent Fidelity](https://proceedings.mlr.press/v244/fan24a.html)
- [R7: SimOpt Facility Sizing / FACSIZE-1](https://simopt.readthedocs.io/en/latest/models/facilitysizing.html)
- [R8: Official MOPTA08 benchmark release](https://datashare.ed.ac.uk/items/0e859824-c4b5-464a-81cf-9f9aab77db32)
- [R9: Eriksson & Poloczek (2021), Scalable Constrained Bayesian Optimization](https://proceedings.mlr.press/v130/eriksson21a.html)
