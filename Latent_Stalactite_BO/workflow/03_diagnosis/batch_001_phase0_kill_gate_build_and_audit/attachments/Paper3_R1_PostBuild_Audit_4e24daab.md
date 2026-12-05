# Paper 3: Round 1 Post-Build Audit and Phase 0 Launch Clearance

**Project:** Latent_Stalactite_BO  
**Audit date:** 2026-12-05  
**Pinned commit:** 4e24daab03b48d2df7ce9b45c37575dff529d503  
**Launch clearance:** **HOLD**  
**Scope:** The proposed 120-shard scientific Kill-Gate, not merely whether its Python programs execute.

## 1. Executive judgment

The implementation contains a credible research hypothesis and substantial engineering repairs. I found no evidence that the proposed optimizer reads hidden benchmark optima, true active coordinates, or true subspaces. Its objective model excludes low-fidelity objective values; corridor refinement uses learned surrogates and already purchased high-fidelity information. Those are positive findings.

Nevertheless, **the current commit can produce a scientifically invalid GO**. A deterministic complete-cohort fixture generated GO even though every R3 non-inferiority check failed. A separate fixture generated GO with no budget contract, an arbitrary unpinned code identifier, and contradictory oracle-call counts. The advertised all-null fallback also differs from the SCBO policy before feasibility. Finally, the two advertised SOTA baselines are custom variants with substantive acquisition and trust-region changes.

Do not launch the requested decision-making campaign unchanged. Repair the decision logic, establish a complete policy fallback, settle the comparator contract, and freeze what the benchmark outcomes mean. A new finite-sample theorem and a public application are not prerequisites for an honest exploratory Phase 0; accurate claims and a valid decision function are.

### Evidence and limits

The branch HEAD was verified to match the supplied commit. The review covered all 13 production Python files under src/ and experiments/, the supplied test file, the three attachments, and the earlier Codex audit. The uploaded ROADMAP and Kill-Gate specification are byte-identical to their repository counterparts.

The provided suite passed independently: **14 passed in 8.08 seconds**, with external pytest-plugin autoloading disabled and no warnings. An initial run also passed all 14 tests, with one unrelated installed-plugin deprecation warning. The isolated audit runtime was Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.15.0+cpu, pytest 9.2.0. This does not establish equivalence to the cluster's Python 3.10 environment.

Only small deterministic unit-style probes and a one-point stochastic-target diagnostic were run. No cluster job was submitted, no multiseed optimization campaign was run, and no tracked project source was changed. The scheduler implementation and live reservations were not available in this checkout, so live node placement, VRAM reservations, and the claimed global_waves=1 were not independently verified.

The runner's production-code fingerprint at this commit is d989b6136992847a. This is its 16-hex-character truncated fingerprint, not the full Git commit hash.

## 2. P0 closure register

The identifiers below are new Round 1 review items, not replacements for the earlier Codex numbering.

| ID | Severity | Finding | Minimum closure evidence |
|---|---|---|---|
| P3-R1-01 | P0 | K5 accepts absence of significant harm; computed non-inferiority is ignored. | A harmful/inconclusive complete-cohort fixture cannot pass; the prespecified non-inferiority bound controls the verdict. |
| P3-R1-02 | P0 | An all-null L15 gate does not recover the complete SCBO policy. | Same history, trust-region state and random variates produce the same candidates and selection, before and after feasibility. |
| P3-R1-03 | P0 for the stated SOTA clearance | SCBO/SAAS comparators differ materially from documented reference algorithms; the screen is objective-offset dependent. | Freeze an accurate comparator contract and reference implementation/calibration; repair the screen or explicitly limit the campaign to custom-backbone comparisons. |
| P3-R1-04 | P0 | Cohort validation checks consistency without checking the frozen expected contract or validating result receipts. | Reject missing/wrong budgets, unapproved source hashes, wrong counts, malformed/nonfinite results, and mismatched shard identity. |
| P3-R1-05 | P0 specification closure | GO currently carries stronger causal, physical, stochastic and economic meanings than the implemented experiments establish. | Freeze whole-policy versus causal claims, frozen-SAA versus population feasibility, and assigned tariffs versus measured work. Add matched contrasts where causal clearance is retained. |

P3-R1-05 does not require replacing all four benchmarks before Phase 0. Most of its closure can be precise scope correction. If the existing broad claims are retained, additional experiments and validation become necessary.

### Status of the six earlier Codex P0 fixes

| Earlier item | Current assessment |
|---|---|
| Cholesky packed upper triangle | Fixed in the inspected sampler; supplied covariance regression passes. |
| Positive-weight mixture inputs | Fixed; partially closed mixtures receive the required features and the regression passes. |
| Fold-specific slope active set | The relevant deletion algebra is repaired; this does not establish an exact constrained Bayesian posterior. |
| Infeasible trust-region improvement / initialization | The inf-minus-inf and initial-counter bugs are repaired. Reference-policy fidelity remains a separate issue. |
| Complete cohort and baseline IUT | Improved substantially, but incomplete as a launch certificate: K5 and expected-contract verification remain defective. |
| Snapshot, dry-run, skips and atomic writes | Improved substantially; run-directory separation and unique temporary files are present. Manifest binding, enforced immutability, run-scoped dispatch verification, and detailed receipts remain incomplete. |

## 3. Decision-function failures

### 3.1 K5 can pass while every non-inferiority check fails

In [the K5 implementation][S1], the code computes:

    no_sig_deg = ci95_high >= 0
    ni_ok = ci95_low >= -ni_margin

but the final K5 predicate uses gate_ok and no_significant_degradation, not noninferiority_pass.

I passed a synthetic complete 120-record cohort through the unmodified aggregator. In each R3 cell, the paired difference was baseline minus proposed: eight values of -2 and two values of +5. Its mean is -0.6, so the proposed method is worse on average in this fixture. The returned result was:

    COHORT_COMPLETE: true
    paired CI: [-2.0, 1.5]
    noninferiority_margin: 0.175
    noninferiority_pass: false
    K5_PASS: true
    OVERALL_VERDICT: GO

These are fabricated test records demonstrating a software decision error, not reported optimization results.

Failure to establish statistically significant harm is not evidence of acceptable harm. Define D = score_baseline - score_proposed, choose an operationally meaningful margin Delta before the campaign, and require LCB(D) > -Delta. Label a wide interval inconclusive. If Delta is positive, the conclusion is non-inferiority within that tolerance, not literal zero degradation.

The current margin, 0.35 times max(observed baseline SD, 0.5), is generated from the same outcomes and is affected by the arbitrary composite-score scale. A fixed per-domain practical margin, chosen independently of the confirmation results, is easier to interpret. If a standardized margin is desired, freeze the scale using separate pilot data or incorporate its uncertainty.

### 3.2 The supposedly unrounded gate is already rounded

[The arm output][S2] rounds final_gate_non_null to four decimals before aggregation. Thus 0.150049 becomes 0.1500 and passes a <=0.15 check even though the raw value fails. Bootstrap bounds are also rounded before the pass predicate.

Persist full-precision values and round only presentation. The stored final gate is fitted before the last high-fidelity query, on 39 observations at the default budget, not refitted on the final 40. Either name it gate_at_last_decision or fit and save a genuine endpoint diagnostic.

A mean across constraints and seeds can conceal a strongly open gate for one important constraint. Even four independent mixture choices with non-null mass 0.15 each have probability 1-(0.85)^4, approximately 47.8%, of using at least one non-null component in a step. Record per-constraint and per-step weights, maxima, early transfer exposure, and feasibility attainment time.

### 3.3 Complete and consistent are insufficient provenance conditions

[The loader][S3] accepts one common budget signature and one common code string. Missing budget_contract becomes the common empty dictionary; the common code string need not match any approved snapshot. It does not cross-check reported counts against the contract or reconstruct snapshots from raw observations.

The second complete-cohort test fixture omitted every budget contract, used UNPINNED-NOT-A-SHA as the common code identifier, and reported only one expensive call while snapshots claimed much longer prefixes. It still returned COHORT_COMPLETE=true, no cohort issues, and GO.

The manifest must specify the approved Git SHA, production digest, spec digest, cohort identities, arm set and configurations, budgets, cost interpretation, scoring rules, and software environment. Aggregation must validate against that manifest, not against whichever values happen to agree across files.

The skip path also checks code, budget and arm names without checking the complete embedded domain/regime/seed identity or full result schema. Validate these before accepting cached work.

### 3.4 Save audit receipts before paying for the campaign

[The returned arm result][S2] saves rounded anytime scores and feasibility flags, but not decision vectors, the complete per-query constraint vectors, or the full gate history. This prevents straightforward independent scoring, stochastic post-validation, and diagnosis of early negative transfer.

Save per arm: X, f_hi, full G_hi, fidelity, logical cost, step, immutable data/configuration identifiers, full-precision gate weights, fitted slope diagnostics, and timing. Bind the shared low data and encoder to hashes. Persist completed arms atomically so a failure in a later arm does not erase earlier work and its physical fees.

## 4. Policy fallback and baseline audit

### 4.1 Model-level null is correct; policy-level null is not

M0 is genuinely fitted with the same ExactMatern52GP configuration as the ambient baseline. However, [pure SCBO][S4] uses mean constraint-GP lengthscales to shape candidates before feasibility, whereas [L15][S5] always uses objective-GP lengthscales. Layer0 has the same mismatch.

A one-step actual-arm probe supplied identical initial observations and common random generators, forced every L15 gate exactly shut, and captured candidate generation. It found:

| Quantity | Observed |
|---|---:|
| L15 non-null gate | 0 |
| Maximum difference in chosen lengthscales | 19.7085220035 |
| Maximum difference between candidate coordinates | 0.6475274167 |

This is particularly relevant when feasible volume is tiny: the mismatch acts during the pre-feasibility phase.

Factor a shared ambient policy and call it when transfer is off. Match the anchor, anisotropy, trust-region state, pool construction, prescreening and sampling. For pathwise regression, either bypass the degenerate categorical mixture draw or use separate random streams keyed by purpose. Extra RNG consumption alone is not a distributional error, but it prevents a naive same-seed pathwise comparison.

### 4.2 The current baseline is a custom SCBO-like hybrid

[The trust-region implementation][S6] uses failure tolerance max(4,ceil(d/8)) while making one expensive observation per iteration. Its tolerances are 7, 7 and 8 at dimensions 50, 56 and 60. The original SCBO supplement specifies ceil(d/q), where q is the actual batch size; q=1 gives 50, 56 and 60. Other differences include a fixed success tolerance, half-global candidates, shortlisted sampling, length-only restart, and different response transformations. The original algorithm and a simplified tutorial should also not be conflated. [Reference R1]

These changes do not prove that the custom baseline is weaker on every problem. They do prevent calling it a faithful replication without qualification.

Using 800 candidates as a common computational control is legitimate. It need not match the original default 5000 at these dimensions. But disclose that experimental adaptation and compare against a documented reference, rather than combining several substantial changes under the published method's name.

### 4.3 SAAS is a custom MAP implementation

[SAASMatern52GP][S7] uses two-start joint MAP with a point estimate of the shrinkage parameter and lengthscales. The original SAAS work includes both NUTS inference and a MAP alternative; MAP is not automatically an invalid baseline. Its documented MAP alternative fixes four shrinkage values and selects by LOO score, unlike this joint two-start routine. [Reference R2]

Use a documented MAP variant or a fully Bayesian reference, and label it accurately. A sparse-dimension unit test verifies one property of the estimator; it does not establish benchmark competitiveness.

### 4.4 The prescreen changes under an irrelevant objective offset

[The screen][S8] reduces 800 candidates to at most 320 using, in part,

    score = -(mu_f - 1.5 * sd_f) * max(p_feas, 1e-4)

For positive lower-confidence bounds, a smaller feasibility probability can increase this score. Adding a constant to every objective mean changes the ranking although the optimization problem and ordinary Thompson-sampling rankings are unchanged.

The deterministic test changed **112 of 320 retained candidates** after adding +100 to all objective means. This is a genuine policy alteration shared by several arms, not evidence of deliberate favoritism.

Sample over the intended pool or use an explicitly defined translation-invariant screen with an exploration component. Test invariance to an additive objective constant. If preserving any screen, describe the method as screened constrained TS.

## 5. Corridor and ablation fairness

### 5.1 Corridor refinement is allowed, but final cardinality is not matched search

The corridor optimizer uses only the trained network and previously observed calibration. I found no extra oracle access. The probe also verified that its Adam optimizer changes x without changing the shared neural weights.

However, 16 retained points are produced by 16 starts times 30 gradient steps, with search over the whole box and possible replacement of the anchor for the remaining local pool. This capability is absent from SCBO, SAAS, Layer0 and MF-Joint. It can affect many more than 16 candidate rows through the anchor.

For whole-policy oracle efficiency, that is a legitimate algorithmic advantage. For a claim that Layer 1.5 or the gate itself caused the gain, it is a confound.

Recommended minimum attribution: L15-NoCorridorGrad and a common-proposal contrast that changes only the constraint predictor. A competent GP-surrogate-refined high-only baseline is also useful. Competitors should optimize their own surrogates; they need not receive the proposed method's low-fidelity representation.

Per-arm wall_sec omits shared encoder fitting when the runner pre-fits it. Include that cost when comparing end-to-end runtime. Keep oracle-price comparisons distinct from computation comparisons.

### 5.2 What the six arms actually establish

| Arm | Valid role | Interpretation limit |
|---|---|---|
| SCBO | Ambient high-only custom-backbone control | Not presently a faithful published SCBO replication. |
| SAAS-SCBO | Sparse-prior MAP high-only custom control | Not the main SAAS inference scheme or its documented MAP configuration. |
| Layer0-Gated-CK | Whole-policy raw-coordinate contrast | Also changes low model class, removes M1, uses a different validity rule, and lacks corridor refinement. |
| HardFilter-L15 | Stress test for hard use of biased source feasibility | Changes eligibility, uncertainty handling, anchor, and fallback together. |
| MF-Joint-L15 | Ungated joint-transfer stress baseline | Its objective representation can remain wrong even when its slope becomes zero. |
| L15-Stalactite-SCBO | Full proposed bundle | A win establishes bundle efficacy under the frozen comparison, not each ingredient's causal contribution. |

The handoff already describes several contrasts as whole-policy comparisons. Preserve that qualification in the gate and paper rather than reverting to the specification's single-factor wording.

### 5.3 MF-Joint-L15 has a deeper weakness than an unhelpful slope

[The MF objective encoder and GP][S9] learn an at-most-eight-dimensional representation from f_low and put the expensive objective residual GP on that same representation. Thus rho=0 still leaves the expensive objective unable to represent variation outside a potentially decoy-derived subspace. It also lacks the proposed constraint gate and uses a different candidate policy.

A K4 win over this arm cannot isolate decoy-objective protection or establish superiority to competent multifidelity BO. A matched comparator should retain the proposed constraints and proposals and change only the objective treatment: signed-slope co-kriging with an ambient expensive residual, ideally with an objective-specific null option.

The literal invariance claim is cleaner than this comparison: alter only f_low while fixing all other data and random streams. A small actual-policy test with a 1e6-scale corruption produced identical proposed trajectories. Add a permanent metamorphic regression. State its domain: arbitrary finite value corruption with unchanged constraint outputs, cost, availability, and random streams. A NaN or failed oracle call is outside that claim because the shared interface rejects nonfinite outputs.

## 6. Representation and gating design

### 6.1 L15ManifoldEncoder is a learned linear active subspace

The encoder learns a nonlinear function of W1(x-0.5), then uses U-transpose x in the residual GPs. It avoids hand-coded polynomial features and does not access target labels during source training. This is good architectural discipline.

Its mathematical object is a global linear ridge/active-subspace representation, not an unrestricted nonlinear manifold. Column group regularization is coordinate-dependent and not rotationally invariant. A dense rotation can be represented; universal recovery of it is not established.

The internal R-squared diagnostic is evaluated after validation-based early stopping and residual-dependent removal of difficult validation points. It is not an unbiased external estimate. Jacobian weights are floored at 0.05 even for unreliable constraints; they are not strictly zero for negative R-squared.

High value-prediction accuracy does not imply small gradient error: a small-amplitude high-frequency error can have a large derivative. Likewise, 96% average Jacobian energy does not guarantee preservation of a rare feasible corridor. Subspace theory must separately control gradient error, empirical covariance error, an eigengap, and target/source mismatch. [Reference R4]

Consequential thresholds remain: R-squared 0.05, proposal mass 0.25, co-kriging mass 0.1, slope 0.05, corridor margin 0.02, and dust snapping 0.001. Replace “zero magic thresholds” with “preregistered hyperparameters.” Raw-unit corridor penalties and slope thresholds also warrant scaling-sensitivity checks.

### 6.2 Fixed-hyperparameter constrained LOO: the real achievement

The inverse-deletion identity in [gp_core.py][S10] is correct:

    K_minus_inverse = K_inverse_submatrix
                      - outer(K_inverse_column, K_inverse_column) / K_inverse_ii

The implementation recomputes the slope's active set in each deletion fold, fixing the earlier full-data sign leak. The supplied brute-force comparisons are appropriate algebraic tests.

But the covariance, output normalization and kernel parameters were estimated with the full dataset. The result is conditional empirical-Bayes LOO, not a refit of the complete learning pipeline with each observation absent. Adaptive BO locations add another dependence: future locations can encode information from the observation removed retrospectively.

The covariance is computed treating the selected active set as fixed, without accounting for the selection event. When the slope hits zero, its uncertainty is dropped. For example, suppose the scalar slope has likelihood proportional to exp(-rho^2/(2*s^2)), with known s, and a flat prior on rho>=0. Its posterior is half-normal, with mean s*sqrt(2/pi) and variance s^2*(1-2/pi). A zero constrained MAP does not make that uncertainty vanish.

Call this **fixed-hyperparameter, active-set plug-in universal kriging**. Exact deletion algebra, calibrated predictive densities, an exact constrained Bayesian posterior, and an optimization no-harm theorem are separate claims. The present tests establish the first, not all four.

The source neural prediction and learned subspace are also plug-in estimates: their uncertainty is not propagated by a full joint multifidelity probabilistic model.

### 6.3 What kappa=1.5 actually means

The fitted objective is

    J(w) = sum_i log(sum_k w_k p_ik) + kappa log(w_0).

For kappa=1.5, this has the form of a Dirichlet(2.5,1,1) regularizer. It is a reasonable null-favoring design choice, not a Bayes-factor safety certificate.

The objective is concave in simplex weights but not universally strictly concave. If M1 and M2 give identical predictive densities, redistributing their combined weight is a flat direction. Optimization in softmax logits with BFGS, followed by weight snapping, does not provide an exact convex-optimization certificate. Check simplex KKT residuals, solver status, and the objective relative to the null vertex.

My derivation: at an exact optimum, the generic regularizer-induced floor is w0 >= kappa/(n+kappa). At n=40 this is only about 0.0361; the regularizer permits over 96% transfer weight. It does not enforce a strong fallback.

These are stacking weights, not posterior probabilities that a model is true. The stacking reference establishes predictive-combination methodology and asymptotic reasoning, not the proposed finite-sample constrained-optimization guarantee. [Reference R3]

## 7. Benchmark and accounting audit

### 7.1 Four useful engineered tests, with important limits

| Benchmark | What the code supports | Required qualification |
|---|---|---|
| CoupledTrig50D | Non-polynomial sparse-coordinate synthetic constraints with corrupted source observations | Objective coordinates are nested within the constraint coordinates; source prices are assigned. |
| RotatedRing50D | Dense rotated ten-dimensional synthetic constraint structure | Objective directions are nested within that same subspace; success tests this favorable geometry, not arbitrary target/source relations. |
| Rover56D_MF | A custom smoothed B-spline trajectory benchmark with coarse/fine collocation and terrain cost | Control-polygon regularizers are not geometric curvature or dynamics-based energy; sampled clearance is not continuous collision certification. |
| StochNet60D_MF | Static stochastic inventory/pooling model, evaluated against a fixed 200-scenario SAA | Mean-shortage constraints are not stockout probabilities; fixed-SAA feasibility is not population certification. |

The hidden benchmark coordinates, optima and true projection matrices are not consumed by the optimizer. Favorable structure is a design limitation, not evidence of hidden-label cheating.

For the synthetic tasks, [the construction][S11] makes objective-active directions a subset of constraint-active directions. Add objective directions outside that span in Phase 1. Otherwise the benchmark does not challenge the proposition that constraint geometry may be helpful for feasibility while irrelevant to objective improvement.

For Rover, [the physics routine][S12] measures second differences and squared edges of the control polygon. These two constraints do not acquire greater resolution with the high-fidelity collocation grid. Clearance is checked at 200 points. The decisions are smoothed twice before the spline is evaluated. Use “custom trajectory stress test” and publish the exact definitions.

The physical R3 labels also overstate their implementation. Rover computes a wrong-map low objective but discards the wrong-map constraints and substitutes trigonometric random-projection functions. StochNet's R3 does the same kind of synthetic substitution rather than simulating a mismatched demand distribution. Random normalized columns are not orthogonalized against each other or against the target geometry. Low measured correlation is not proof of independence.

For StochNet, [the model][S13] contains regional pooling and capacity-limited mitigation but no intertemporal echelon dynamics. Its regional constraints are expected unmet units per hub, its tail constraint is an empirical upper-tail average, and its capital constraint is deterministic. In R1, the cheap capital constraint is effectively exact. These mixed constraint qualities should be reported separately.

### 7.2 A one-point SAA diagnostic demonstrates the target distinction

At seed 0, a constructed inventory decision gives:

| Evaluation | First constraint | All constraints feasible? |
|---|---:|---|
| Frozen 200-scenario high oracle | -0.0010000000 | Yes |
| Independent 50,000-scenario diagnostic | +0.0025244815 | No, according to this independent estimate |

This is an audit witness using private benchmark state only to construct the point; it is not an optimizer advantage or a campaign result. The second evaluation is itself an estimate, not a formal population certificate.

A valid Phase 0 can explicitly target the frozen SAA. If claiming population feasibility, instead save the recommended decision and certify it using independent, post-selection simulation with uncertainty and a separately declared validation budget. Do not use validation outcomes to select a favorable incumbent retrospectively.

### 7.3 Equal-price arithmetic is mostly correct

For 40 high and 600 low evaluations, a shared total-price cap in high-fidelity units is B(r)=40+600/r.

| Assumed r=c_hi/c_low | Total cap | Affordable pure-high evaluations |
|---:|---:|---:|
| 500 | 41.2 | 41 |
| 100 | 46 | 46 |
| 50 | 52 | 52 |
| 30 | 60 | 60 |
| 15 | 80 | 80 |

Using 41 calls under a cap of 41.2 is correct discrete-budget accounting; inventing a fractional interpolated evaluation would be wrong. equal_nhi_40 is an information-transfer comparison that intentionally ignores source cost.

[OracleMeter][S14] checks budgets before querying and records each expensive evaluation against the accrued low count. Shared low data are replayed and billed for each dual arm. Diagnostic high evaluations do not feed optimizer decisions. The uncorrupted high reference labels used internally to define the synthetic channel are not exposed to the optimizer. I found no free high-fidelity labels entering the proposed policy.

### 7.4 Assigned tariffs, replications and wall time are different quantities

Rover's natural_cost_ratio=100 is hardcoded. Its collocation ratio is 200/24, approximately 8.33; terrain work may increase the ratio, but the code provides no measurement establishing 100. The pure-high budget of 80 covers r>=15 only. If measured deployment cost is lower, a natural-cost comparison requires a longer baseline trajectory.

StochNet's 200/4=50 is a replication-count ratio. K1 at 100 compares to 46 pure-high evaluations, whereas a ratio-50 comparison uses 52. The latter snapshot is already available and should be part of the operational decision. Pregenerated high scenarios, per-query low scenario generation and vectorization also prevent equating replication ratio automatically with wall-clock speedup.

The synthetic constructor internally evaluates the high formula on 512 reference points, and synthetic low calls also use the high formula before corruption. The audit instrumented an eight-point low query and saw eight internal high-formula evaluations while the ledger recorded low=8, high=0. This is a legitimate synthetic channel with exogenous prices, not optimizer leakage. It cannot establish a measured cheap-evaluator advantage.

Report oracle tariffs, primitive work, and end-to-end runtime separately. Include shared encoder training in per-method runtime, and separate diagnostic/benchmark-generation expense from the optimization budget.

### 7.5 Outcome metric and instance semantics

penalized_best_obj is a preregistered scalar, but its magnitude mixes objective values with sums of scaled constraint violations and an infeasibility ceiling. Its mean improvement can be driven by different phenomena across tasks. Report feasibility attainment, time to first feasible point, conditional objective quality, and the composite together.

One seed changes the benchmark instance as well as optimizer randomness. Pairing arms by seed remains sensible, but the statistical population is a mixture of instance and algorithm variation. Separate instance_seed, source_noise_seed and optimizer_seed in Phase 1; use hierarchical analysis if several optimizer seeds share an instance.

## 8. Recommended preregistered decision rules

Freeze these changes before observing the optimization campaign. Do not revise them after seeing which cells win.

| Criterion | Retain | Change before relying on its named conclusion |
|---|---|---|
| Cohort | Exact expected cells and seeds; duplicate rejection | Validate the full approved manifest and arm receipts, rather than common hashes/budgets alone. |
| K1 | Paired contrasts against BOTH pure-high comparators | Use validated comparators; distinguish r=100 screening from natural-cost wins; define a fixed family-level synthetic summary. |
| K2 | Whole-policy comparison with Layer0 | Call it whole-policy efficacy, or add a representation-only common-proposal contrast. |
| K3 | R2 comparison with hard filtering | Predefine whether “domains” means benchmark functions or distinct families; match proposal policy if claiming calibration alone. |
| K4 | Stress comparison to joint transfer | Make literal decoy immunity an invariance proposition/test; use a matched ambient-residual objective-transfer comparator for causal attribution. |
| K5 | R3 monitoring and equal-high-call diagnostic | Require non-inferiority with a fixed meaningful margin; save unrounded trajectories; separately report equal-total-cost harm. |

The baseline IUT is an improvement: both named comparator contrasts must pass, without selecting the best baseline retrospectively. It addresses that selection issue specifically. It does not automatically establish a familywise confidence statement over all benchmark/regime choices and ingredient claims.

For example, NonPoly currently earns a family win if either synthetic benchmark passes. Specify how the family statistic is constructed. A fixed standardized aggregate or requiring both constituent tasks is interpretable; an unadjusted best-of-two rule changes the selection problem. A formal confirmation campaign can use an explicitly derived partial-conjunction or simultaneous-inference procedure. Phase 0 may instead be labeled an exploratory screening rule, without presenting its overall GO as a calibrated 95% theorem.

Ten pairs may be enough to expose a strong failure or promising effect, but a wide non-inferiority interval must remain inconclusive. Choose the confirmation sample size from an independent pilot and a meaningful effect/margin, not from a convention that ten seeds is always adequate.

K2, K3 or K4 failure should also trigger mechanism-specific diagnosis rather than automatic rejection of an otherwise effective algorithm. They concern attribution; K1 concerns efficacy. A conservative portfolio rule may require all of them, but document that this is a research-investment policy rather than a logical proof of scientific invalidity.

K5 needs two named views: information-transfer harm at equal high-call count, and economic harm at equal total cost. Even an exact null policy has spent 600 low evaluations. Arbitrarily bad low information can waste budget before fallback. A probe-then-stop source policy is the natural next step.

## 9. A theorem package that could support the paper

The current roadmap's arbitrary-source finite-sample O(log(1/delta)/N_hi) excess-risk promise is unsupported without specifying the risk, probability space, comparator, design process, and assumptions. Predictive accuracy, feasibility certification and optimization regret are different targets.

### Proposition A: Exact decoy-objective invariance

Condition on the same low constraint outputs, high oracle, prices, availability, and exogenous random streams. If every part of the proposed policy is independent of the finite values of f_low, replacing those values leaves the trajectory distribution unchanged.

Prove this by induction over decision steps. This proposition fits the inspected data flow and the small metamorphic test. It is a valuable design property, although it should not be inflated into a difficult general robustness theorem.

### Theorem B: Prequential predictive log-loss protection

A cleaner protective gate predicts each next observation before seeing it. Let p_(k,t) be the three experts' densities at the selected, history-measurable query, and update

    pi_(k,t) proportional to pi_(k,0) product_(s<t) p_(k,s)(Y_s),
    p_t = sum_k pi_(k,t) p_(k,t).

For positive initial null mass and well-defined densities, the mixture-product identity gives the pathwise bound

    sum_t -log p_t(Y_t)
        <= sum_t -log p_(0,t)(Y_t) + log(1/pi_(0,0)).

The proof lower-bounds the cumulative mixture likelihood by its ambient-expert term. It permits adaptive queries and badly misspecified source experts because predictions are made before each outcome. This is an exact finite-horizon statement about cumulative log loss. Online Bayesian log-loss regret is an established framework; the precise displayed inequality follows directly from the mixture identity. [Reference R5]

The comparator is the ambient expert trained and scored on the same realized trajectory. It is not a separate SCBO optimizer choosing its own locations. The bound is neither a final-step predictive-risk certificate nor a constrained optimization regret bound. Keep those limits explicit.

A comparator against the best convex combination of experts requires a different aggregation bound, typically with additional complexity terms. Do not substitute it silently for the finite-expert result.

### Theorem C: Source geometry, boundary preservation and economic separation

State a restricted target class, for example

    g_hi,j(x) = h_j(U_star^T x) + r_j(x),  ||r_j||_infinity <= epsilon_miss.

A useful proof would establish a chain:

1. Source-gradient estimation error, including robust learning error;
2. Empirical Jacobian covariance concentration;
3. Subspace estimation via a nonzero population eigengap;
4. Source-to-target geometry mismatch;
5. Constraint-function approximation and boundary-margin preservation;
6. A sampling-complexity comparison sufficient for a cost advantage.

The group-lasso network alone does not establish sparse sample complexity s*log(d/s). Sparse-coordinate and dense-low-rank regimes require different assumptions. The source's low-dimensional gradients also need to contain the target's relevant directions; a smooth but saturating transformation can destroy them.

An interior-feasibility or boundary-margin assumption is essential. Small average error can eliminate a thin feasible component. High-dimensional source geometry is useful only if it preserves an economically useful feasible region.

At a common accuracy/confidence target, if a high-only method needs N0 expensive calls while transfer needs N1 expensive and N_L cheap calls, the basic price condition is

    r > N_L / (N0 - N1),  provided N0 > N1.

This algebra is only the final accounting step. The substantive theorem must justify N0 and N1, include source-estimation error and screening overhead, and identify the setting in which the reduction is real.

### Theorem D: An explicit policy safeguard if stronger protection is needed

A universal finite-budget guarantee against an independently run baseline at the same total cost is generally unavailable for a policy that spends money on arbitrary source data and chooses different locations. Without additional structure, two black-box functions can agree on all observed points and place the unique useful feasible region at different next points.

An honest weaker safeguard reserves an independently evolving baseline stream. If it receives N0(B) expensive calls, returning the best certified feasible incumbent from both streams cannot be worse than that baseline stream at N0(B), under exact evaluation. The guarantee includes an explicit budget slowdown.

For stochastic functions, certification itself needs independent uncertainty control. A probe-then-commit policy with bounded source-screening expenditure offers a more meaningful OR contribution than a claim that a fixed 600-query source purchase never hurts.

## 10. Phase 1 public evidence and publication positioning

### 10.1 MOPTA08 is useful, but does not solve the fidelity problem

Use the original 124-variable, 68-constraint vehicle benchmark, with all constraints intact. The official Jones/Anjos package is archived at Edinburgh DataShare, DOI 10.7488/ds/7894. The original SCBO study used a substantially larger budget setting on it; the proposed <=40-high-evaluation regime is a separate scarcity experiment and should be labeled accordingly. [References R1, R6]

MOPTA08 provides an external constrained-optimization check. It does not itself establish an independent cheap channel. A low surrogate trained from expensive MOPTA labels has a construction cost. Charge it, or explicitly define an offline/repeated-instance setting and disclose amortization. Corrupting uncharged high outputs and calling them naturally cheap would recreate the original accounting vulnerability.

### 10.2 Add a public stochastic OR problem and a real fidelity hierarchy

SimOpt's facility-sizing model has a genuine joint stockout indicator and configurable facility count. Its default instance is small, so a 50- or 100-dimensional extension must be published as an extension, with fixed demand parameters and any bounds made explicit. FACSIZE-1 minimizes deterministic installation cost subject to a joint stockout probability constraint; FACSIZE-2 maximizes stochastic service probability subject to a deterministic installation-budget constraint. FACSIZE-1 is the relevant stochastic-constraint benchmark, but its deterministic objective cannot alone validate Paper 3's expensive-objective and decoy-objective claims. SimOpt SAN is another transparent option; its expectation constraints are not chance constraints. [Reference R7]

A persuasive public suite has complementary roles:

| Role | Suitable direction | Essential control |
|---|---|---|
| External deterministic constrained scaling | Official MOPTA08 | Faithful high-only baselines; all 68 constraints; honest source construction. |
| Public stochastic OR validation | SimOpt facility sizing or documented SAN extension | Independent final evaluation; exact constraint semantics; replication and certification costs. |
| Physical multifidelity validation | Public model with mesh/resolution, reduced physics, or tolerances | Actual cheap and expensive evaluators, frozen fidelity hierarchy, measured prices and model-bias diagnostics. |

The existing custom tests can remain as mechanism stress tests. They should not be the only evidence for practical external generalization.

### 10.3 Novelty must address existing latent constrained BO

AERO-BO, “Autoencoder-enhanced joint dimensionality reduction for constrained Bayesian optimisation,” already studies learned input/output representations with GPs and public constrained tasks, including MOPTA08 and an aeroelastic application. It is a relevant comparator and positioning reference, even though its mechanism differs from unreliable low-fidelity constraint transfer. [Reference R8]

The strongest thesis is:

> Cheap, unreliable constraint observations can reveal reusable feasibility geometry; sequential evidence and economic stopping determine when that geometry is worth trusting and purchasing.

For **Operations Research**, prioritize source-purchase decisions, feasible-solution certification, explicit cost break-even, and an operationally meaningful public application. A bound connecting fidelity reliability, feasible-region margins and total evaluation cost is more valuable than an isolated stacking identity.

For **NeurIPS**, prioritize a new sequential protection or representation result with clearly scoped assumptions, competitive documented baselines, and ablations separating representation, gate and proposal optimization. Include useful, partially useful, anticorrelated and irrelevant low objectives, and source constraints that share only some target directions.

A fresh untouched confirmation cohort is necessary after the exploratory gate. Passing Phase 0 justifies that investment; it cannot itself guarantee acceptance at either venue. Formal verification can strengthen a correctly scoped theorem, but it cannot repair an inappropriate comparator or an undefined risk.

## 11. Cluster launch conditions and bounded next work

[The dispatcher][S15] now uses a run-specific snapshot path, validates run IDs, and avoids staging on its dry-run branch. These are real improvements.

The snapshot is still created by an existence check followed by mkdir and rsync, without an atomic ownership claim or enforced read-only state. The local source digest is computed after copying, and no remote digest equality check is shown. The aggregation path does not bind itself to provenance.json or the jobs hash. Dependencies and the scientific specification are not in the production Python fingerprint.

The wrapper invokes an unqualified scheduler dispatch. Without the scheduler source, I cannot establish whether this dispatches only the intended run. The wrapper also does not itself supply proof of the claimed VRAM and wave settings. Require a run-scoped scheduler receipt and verify its exact semantics; do not infer a failure of the scheduler from the wrapper alone.

Before launch:

1. Close P3-R1-01 through P3-R1-04 with focused regressions and an approved immutable manifest.
2. Close P3-R1-05 by freezing benchmark, cost and attribution scope; retain causal claims only where a matched contrast supports them.
3. Save full-precision observation and decision receipts, including independent-validation inputs.
4. Produce one clean revised commit and rerun the existing suite plus the specific new decision/fallback/provenance regressions.
5. Obtain the actual run-scoped dry-run receipt for the six named nodes and the pinned software environment. Recheck remote source/spec hashes before workers start.

There is no need to conduct the 120-shard campaign merely to demonstrate that these issues exist. The small counterexamples already establish them. After focused closure, a new clearance review can be quick and evidence-driven.

## 12. Evidence package

The accompanying archive contains three small reproducible scripts and their recorded outputs:

- aggregator_probe.py: complete-cohort false-GO fixtures, provenance/contract rejection gaps, and gate rounding.
- core_policy_probes.py: actual forced-null candidate mismatch, objective-offset screening, corridor parameter integrity, decoy invariance, and analytical GP derivative check.
- benchmark_probe.py: the one-point frozen-SAA witness and synthetic internal-call accounting.

It also contains the execution receipt, a README, and SHA-256 hashes. These scripts operate on an external checkout of the pinned project and do not contain a duplicate of the repository. They run diagnostics only and do not launch cluster jobs.

## Source index

### Fixed-commit project evidence

All links below identify the exact audited revision. Line numbers in the report refer to this revision.

[S1]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L377-L426
[S2]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/optimizers/arms.py#L674-L722
[S3]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/experiments/run_phase0_kill_gate.py#L203-L239
[S4]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/optimizers/arms.py#L363-L387
[S5]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/optimizers/arms.py#L538-L655
[S6]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/optimizers/arms.py#L59-L157
[S7]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/models/gp_core.py#L389-L515
[S8]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/optimizers/arms.py#L240-L265
[S9]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/optimizers/arms.py#L341-L441
[S10]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/models/gp_core.py#L92-L195
[S11]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/benchmarks/nonpoly_50d.py
[S12]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/benchmarks/rover_56d_mf.py#L232-L374
[S13]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/benchmarks/stochnet_60d_mf.py#L101-L245
[S14]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/src/benchmarks/base.py
[S15]: https://github.com/erzhu419/KG_op/blob/4e24daab03b48d2df7ce9b45c37575dff529d503/Latent_Stalactite_BO/experiments/dispatch_phase0_cluster.py

### Primary research and benchmark references

- **R1:** Eriksson and Poloczek (2021), [SCBO paper](https://proceedings.mlr.press/v130/eriksson21a/eriksson21a.pdf) and [supplement, especially section 3](https://proceedings.mlr.press/v130/eriksson21a/eriksson21a-supp.pdf).
- **R2:** Eriksson and Jankowiak (2021), [SAAS supplementary inference specifications](https://proceedings.mlr.press/v161/eriksson21a/eriksson21a-supp.pdf).
- **R3:** Yao, Vehtari, Simpson and Gelman (2018), [Using stacking to average Bayesian predictive distributions](https://sites.stat.columbia.edu/gelman/research/published/stacking.pdf).
- **R4:** Constantine and Gleich, [Computing active subspaces with Monte Carlo](https://arxiv.org/abs/1408.0545).
- **R5:** Huggins and Tenenbaum (2015), [Risk and Regret of Hierarchical Bayesian Learners](https://proceedings.mlr.press/v37/hugginsb15.html).
- **R6:** Jones and Anjos, [official MOPTA 2008 Jones Benchmark archive](https://datashare.ed.ac.uk/items/0e859824-c4b5-464a-81cf-9f9aab77db32), DOI 10.7488/ds/7894.
- **R7:** SimOpt [Facility Sizing](https://simopt.readthedocs.io/en/latest/models/facilitysizing.html) and [Stochastic Activity Network](https://simopt.readthedocs.io/en/latest/models/san.html) documentation.
- **R8:** Maathuis, De Breuker and Castro (2025), [Autoencoder-enhanced joint dimensionality reduction for constrained Bayesian optimisation](https://doi.org/10.1088/2632-2153/ae0efe), [author-hosted published paper](https://repository.tudelft.nl/file/File_fa8dce64-50a2-4f35-9419-89efb583ec69), and [authors' code](https://github.com/haukemaa/aerobo).

