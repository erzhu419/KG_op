# Paper 3 — Round 5 Stage D Sign-Off & Amended Stage P Freeze

**Date:** 2026-12-05 (Asia/Shanghai)  
**Reviewed commit:** `78aa15ffa1dee65cc02549da841453ab926dafff`  
**Stage D ledger SHA-256:** `6615e07cc42a6a95f662110046324a680f4ef6aac3c95632e5c3adbf497fc7e8`

## Verdict

**`STAGE_D_PASS_FREEZE_STAGE_P` — approve the discovery result and the amended protocol below.**

The strictly c3-isolated results clear the requested early, local, expensive-constraint discovery gate. They justify building one Stage P pilot. They do not yet establish economic superiority, reliable source rejection on fresh instances, or a working adaptive optimizer.

The handoff's proposed Stage P protocol is **not approved unchanged**. Required amendments are: a matched no-source control; SAAS objective parity across the seven primary arms; retention of weights at HF15; utility constants `(6,0)` and `(120,0)`; a single primary adaptive candidate with purchasing-value gates; and fail-closed implementation/receipt validation. These amendments preserve **80 shards and 560 arm runs**.

At the reviewed commit, Stage P, its cheap-g3 helper, and its HF15 purchase implementation do not exist. This is a scientific/design clearance to build the amended protocol. Launch follows successful implementation of the mechanical acceptance checks in Section 6, not a claim that the current commit is already launch-ready. No production code was edited and no cluster campaign was launched during this review.

## 1. What was independently checked

The attached summary is byte-identical to the committed `experiments/stage_d_discovery_summary.json`. It has the six intended cells, seeds `[0,1,2]` in each, schema 4, burn-in 8, df 5, and StochNet expensive indices `[0,1,2]`. No nonfinite numeric entries were found. All stored theorem flags are true; the largest stored replay regret, approximately .223130394, is below `log(1/.8)=.223143551`.

The actual runner slices `G_low_raw[:, exp_cons]` **before** `_fit_lowfi_bundle`, so Ridge, KRR, trace-balanced L15, and the diagnostic archived L15 all receive expensive columns only. HF training/test responses and replay responses are similarly sliced. The earlier latent-versus-observation scoring mismatch is addressed through `predict_obs_moments`, which adds the matched observation variance and numerical conventions [C1, C2].

I reproduced the scoped regression suite: **8 passed in 8.25 seconds under `-W error`**. External pytest plugin autoload was disabled because this review environment's unrelated AnyIO plugin raises a pytest deprecation warning before collection. No repository warning filters were disabled. The exact command and output are retained in the evidence bundle.

The supplied file is an **aggregated ledger**, not the raw eighteen-shard prediction receipt set. It does not contain all per-step score vectors or per-seed held-out metrics needed to independently reconstruct every theorem check or uncertainty interval. Several raw source-correlation values quoted in the handoff are also dropped by the aggregator. Those limits do not erase the observed discovery signal, but the provenance claim should stay at the level actually verified.

## 2. Question 1 — Does Stage D pass?

**Yes, as a discovery gate. The decisive evidence is early StochNet CVaR prediction at the probe size, rather than only HF40/Nlow600 performance.**

### 2.1 Early evidence without c3

StochNet R1, **HF15, Nlow100**, expensive CVaR constraint c2, averaged over discovery seeds 0–2:

| Expert | Local Gaussian LPD | Local R² | Local feasibility Brier |
|---|---:|---:|---:|
| E0 Iso | −0.7337 | .0711 | .1857 |
| E0 SAAS | −2.8832 | −.5091 | .2430 |
| Ridge + Iso residual | **−0.5581** | **.2760** | **.1625** |
| KRR + Iso residual | **−0.5638** | **.2481** | **.1640** |
| L15 Hybrid | −0.6608 | .0808 | .1812 |

Ridge/KRR improve mean prediction, log score, and feasibility probability on an expensive risk constraint within the early window. This is sufficient to justify a forward optimization experiment. The early result comes primarily from the simple source experts; it is not yet evidence that the neural expert is essential.

At HF15/Nlow600, the hybrid's c2 local R² rises to .5428 and Brier falls to .1219. Its c0/c1 also improve materially relative to the Iso null. This gives a plausible predictive reason to investigate a larger source purchase. It still does not price that improvement against the ten HF evaluations displaced on StochNet.

More source data do not dominate everywhere. At HF40, StochNet c0 Ridge/KRR have local R² approximately .216/.211 at Nlow100, but approximately −.072/−.073 at Nlow600. Do not write that 600 is uniformly better.

### 2.2 The purchase-score arithmetic agrees with the ledger

Using the proposed best-source versus **best-null** statistic at Nlow100/HF15:

| Cell | Exogenous S15, seeds 0–2 | Archived SCBO-history replay S15, seeds 0–2 |
|---|---|---|
| StochNet R1 | 8.067, 12.106, 1.386 | 6.208, 4.359, 8.134 |
| Ring R1 | .523, 1.112, 2.577 | 2.438, 1.157, 2.526 |
| CoupledTrig R1 | 9.686, 15.181, 8.322 | 6.024, 8.563, 10.715 |
| StochNet R3 | approximately 0, 0, 0 | .000073, 0, 0 |
| Ring R3 | 0, 0, 0 | .416, 0, 0 |
| Rover R1 | .169, .109, .421 | .000012, .591, .280 |

The threshold-one classifications in the handoff are correct. Keep the **best-null** comparator: using the null-family mixture instead can award a rho-zero source expert an apparent gain merely because the mixture splits prior mass between Iso and SAAS. In the delivered StochNet R3 replay, that alternative statistic would cross one on two seeds despite the proposed best-null statistic staying near zero.

### 2.3 Four limits on the scientific interpretation

First, the runner's “adaptive replay” reads **archived SCBO-q1 histories**. It does not execute PreqBank choices, the shared cheap-g3 contract, an actual HF15 purchase, or a reset/continuation policy. It is a useful prediction diagnostic on adaptive inputs, not a completed adaptive-acquisition trial [C2].

Second, declining the full purchase is not exact null-policy fallback. At HF40/Nlow100, mean non-null replay mass remains approximately `.196/.113/.295` for StochNet R3 and `.148/.089/.285/.080` for Ring R3. Identical source/null predictions can legitimately retain positive posterior mass. Hybrid covariance can also differ even when rho is zero. Report “no full purchases on these discovery R3 examples,” not zero transfer or guaranteed zero harm.

Third, the name “Calibrated Null Family” describes the design, not a demonstrated calibration guarantee for each member. At HF15, StochNet local Gaussian 95% coverage is approximately `.993/.998/.998` for Iso and `.738/.648/.693` for SAAS. Iso is conservative and SAAS remains undercovered. Proper Student-t scoring does not itself prove calibration.

Fourth, `full_cv_lpd` uses five folds at n15 and eight at n40. It is fold-refitted CV, not full refitted LOO at those sizes; training-size differences remain when comparing it with analytic LOO. Ring c2 is a linear directional half-space, while c0/c1 are the shell constraints. Rover is unhelpful to this fitted bank under this diagnostic, not proven intrinsically uninformative [C2, C4]. These are reporting corrections, not reasons to repeat the discovery campaign.

## 3. Question 2 — Exact objective GP parity

### 3.1 Use SAAS for the pure-HF objective in the primary experiment

Use one shared factory for all seven primary arms:

```python
SAASMatern52GP(
    tau_grid=(1e-3, 1e-2, 1e-1, 1.0),
    ls_bounds=(0.05, 50.0),
    noise_bounds=(1e-5, 0.5),
    max_iter=65,
)
```

Fit it only to `f_hi`, with the same normalization, refitting schedule, latent sampling adapter, and objective-related TR arithmetic. Given the same HF history, every arm should produce identical objective fits/predictions. Different optimization histories will naturally produce different fitted objectives. These settings match the existing SAAS baseline objective call [C3].

Apply this factory to all PreqBank variants, the matched null-only control, and the primary Layer0 comparison. Name the latter **`Layer0-Gated-CK-SAASobj`** and disclose the v2 information/cost contract. It is not numerically identical to the archived v1 arm.

One choice cannot simultaneously equal native ARD-SCBO and native SAAS. If native SCBO is retained later, treat it as a secondary whole-algorithm comparison. Choosing SAAS for the primary scaffold removes the objection that source transfer merely compensates for a weaker objective GP.

### 3.2 Add the missing matched no-source control within seven arms

Objective parity alone is insufficient. The proposed bank also changes the high-only constraint model to an Iso/SAAS prequential mixture. Neither existing pure-HF arm is that null-family policy. Gains could come from high-only calibration/ensembling rather than purchased information.

**Replace the SCBO-q1 slot with `PreqBank-NullFamily0`:**

- E0 Iso and E0 SAAS only, normalized priors `(.5,.5)`.
- No low-fidelity calls, features, or learned source representation.
- The same Student-t update, SAAS objective factory, candidate/proposal recipe, TR updates, sampler, and common random-stream scheme as the bank arms.
- Full budget B for HF calls.

This retains native SAAS as the strong external control and Layer0 as the simpler transfer control, while identifying incremental value over the bank's own high-only family. It preserves the 80×7 budget. Keep Fixed100 and Fixed600: removing either would destroy the purchasing comparison.

Across the PreqBank arms and NullFamily0, keep the proposal/TR recipe identical. Preserve and disclose comparator-specific constraint/proposal mechanisms; do not silently weaken Layer0 to manufacture a gain. A claim of universal “100% unconfounded” model comparison is too broad even after objective parity.

## 4. Question 3 — HF15 rule and the exact post-commit state

### 4.1 Freeze S15 >= 1 as a heuristic under test

Retain the stated statistic: cumulative Student-t5 log scores on zero-based indices `[8:15]`, meaning **HF observations 9–15**, seven scores. Sum positive best-Ridge/KRR minus best-Iso/SAAS cumulative differences over expensive constraints only. Commit once iff S15 is at least one, including equality. Do not retune its threshold, burn-in, df, source subset, or null comparator on seeds 20–39.

Its status is **a discovery-selected informativeness heuristic**. It is not a Bayes factor, e-value, controlled false-positive test, or estimator of the marginal value of another 500 observations. It depends on the max operations, the number of constraints, and which source experts enter. It does not directly account for the different five-versus-ten-HF incremental prices.

The new 100-to-600 predictive evidence makes this heuristic worth testing against fixed purchases. It does not validate its economics in advance. Stage P must require Adaptive to earn its place against Fixed100 and Fixed600; otherwise this remains a source-detection rule with an unsupported purchase decision.

Zero full purchases in three R3 instances is discovery separation, not an estimated zero false-commit probability. For illustration, zero of three has a one-sided 95% binomial upper limit about .632 under a common Bernoulli population.

### 4.2 Required modification: do not reset weights

After observing HF15:

1. Update all trackers once using the predictions saved before observing response 15.
2. Compute S15 from the seven saved score vectors.
3. If S15 < 1, retain the 100-point source and all existing state.
4. If S15 >= 1, charge `500/r`, obtain the next nested low prefix, and refit source learners using only the paid 600 points and expensive columns.
5. Retain cumulative scores, normalized expert weights, the null tracker, incumbent, TR state, and random-stream positions.
6. Fit/predict HF16 using the updated source learners and the available fifteen HF observations. Never rescore observations 9–15 with the 600-point source fits.

An expert can be a predeclared learning algorithm whose training prefix changes at a predictable purchase event. The standard sequential mixture identity remains valid. Resetting is not required to prevent retroactive leakage; **not recomputing past scores** is the relevant requirement [C1, R2].

With continuation, the family bound remains

\[
L_{\mathrm{bank},j}-L_{\mathrm{null-family},j}\le \log(1/.8)=.22314355
\]

per constraint j against the uninterrupted null-family predictor on the same realized trajectory. Against each individual null it is `log(1/.4)=.91629073`. If loss is the sum over m constraints, penalties add: the family bound is approximately .66943 for StochNet's three expensive constraints and .89257 for Ring's four. Neither is an optimization or equal-cost guarantee.

The proposed reset is mathematically permissible with a different comparator, but the handoff's statement is incomplete:

| Comparator with a full HF15 reset | Valid bound per constraint |
|---|---:|
| Null-family mixture also reset at HF15 | `2 log(1/.8) = .4462871` |
| Uninterrupted null-family mixture | `2 log(1/.8) + log(2) = 1.1394343` |
| One fixed individual null | `2 log(1/.4) = 1.8325815` |

A two-observation example with normalized Bernoulli expert forecasts gives reset regret 1.10946 against the uninterrupted null family, exceeding .446. Its arithmetic is included in the evidence. Current Stage D flags check uninterrupted per-constraint trackers; they do not validate the proposed post-commit reset experiment.

### 4.3 Retain the Student-t convention, but name its scope accurately

The implemented density `t5(mu, scale=sqrt(v_obs))` is normalized. Its actual variance is `(5/3)*v_obs`; the supplied square root is a scale, not a Student-t standard deviation. Retain that exact scoring convention now rather than introducing another untested rescaling, and report Gaussian and Student-t metrics separately [C1, R1].

Student-t tails mitigate individual-outlier sensitivity; they do not eliminate it. Doubling scale at a residual of 5.5 original standard deviations still gains approximately **2.4021 nats**, enough to cross S15's threshold on one observation. The large-residual limit is `5 log 2 ≈ 3.4657` nats.

The proposed acquisition draws a Gaussian latent GP sample after categorical expert selection. That is a valid Gaussian expert-mixture policy with Student-t score weights. It is not the same distribution as the Student-t observation-score mixture, nor an exact Bayesian posterior under one unified Student-t likelihood model. Theorem B concerns the logged score mixture, not the Gaussian acquisition draws.

## 5. Question 4 — Matrix, cheap g3, utility, and NI

### 5.1 Approve the cell/seed/budget matrix; amend the arm roster

| Cells | Seeds | r | Total B | HF calls: no-source / fixed100 / fixed600 |
|---|---|---:|---:|---|
| Ring R1 and R3 | 20–39 | 100 | 46 | 46 / 45 / 40 |
| StochNet R1 and R3 | 20–39 | 50 | 52 | 52 / 50 / 40 |

Freeze these seven arms:

1. `SAAS-MAP-SCBO`.
2. `PreqBank-NullFamily0`.
3. `Layer0-Gated-CK-SAASobj`.
4. `PreqBank-Fixed100`.
5. `PreqBank-Fixed600`.
6. `PreqBank-AmbientOnly600`.
7. `PreqBank-Adaptive100to600`, the single primary candidate.

Retain 600 candidates, corridor gradients disabled, common ten-point HF initialization, paired instance seeds, purpose/decision-indexed random streams, and nested low prefixes. Source arms pay their initial low bill before HF1. No-source arms pay none.

The proposed AmbientOnly priors `(.4,.4,.1,.1)` are acceptable as a **bank-composition ablation**. Removing E3 also reallocates prior mass to Ridge/KRR. Do not describe its contrast as a pure latent-kernel ablation. A five-slot matched ambient replacement would answer a different, narrower geometry question; it is not required for this source-economics pilot.

### 5.2 Approve the shared cheap exact-g3 contract

All seven StochNet arms receive the same algebraic g3 evaluation on candidate inputs. It replaces the sampled g3 constraint value identically. The helper must not call the expensive simulator or HF oracle. True feasibility still requires all four constraints.

Slice low responses to `[0,1,2]` before any normalization, validation, surrogate fit, shared encoder, Gram construction, or hyperparameter selection. Do not use c3 as an auxiliary feature of the expensive bank or purchasing statistic. Its shared use in feasibility, anchoring, and TR decisions is legitimate under the disclosed cheap-constraint contract.

Stage P must not access, fit, or score with the additional 500 low observations before the purchase event. Stage D's offline evaluation of both fixed source sizes does not implement that access boundary.

**A concrete additional pairing issue needs an adapter:** the frozen low oracle consumes random numbers in a batch-dependent order. A tiny four-point check found that one batch of four and two batches of two produce different constraint values despite identical points and the same initial RNG. Maximum differences in the first two rows were .2214 for StochNet R1, .0810 for StochNet R3, .9348 for Ring R1, and 1.6195 for Ring R3. Low-objective noise is drawn before constraint noise/scenarios, so batch size changes later RNG positions [C4, C5].

Use query-index-keyed per-row RNG in a new oracle adapter, preserving the per-query source distribution. Require Fixed100, Fixed600, and Adaptive to share identical first100 low responses, and an actual100-then500 purchase to equal a600-row purchase on the same scheduled inputs. Future responses must remain inaccessible until paid. This is an implementation requirement for the new experiment, not a reason to rerun Stage D's fixed-prefix diagnostics.

### 5.3 Reject the proposed scales; freeze `(6,0)` and `(120,0)`

Keep the stated utility formula, with:

| Domain | f_ref | f_good |
|---|---:|---:|
| RotatedRing | **6** | **0** |
| StochNet | **120** | **0** |

Ring's objective is nonnegative with a zero optimum. Under the proposed `(3.5,-1.5)`, even a perfect feasible point reaches only .7 utility. StochNet's proposed `f_good=55` clips the previously observed feasible region near 40 to utility one, removing post-feasibility objective distinctions. Those utilities are mathematically valid, but they change the scientific endpoint. The original scale retains the intended joint feasibility-and-objective interpretation. Zero is a nonnegative-cost reference lower bound, not a claim that StochNet has a feasible zero-cost solution [C4, C5].

Integrate the **right-continuous observed-incumbent step curve**. During a low-purchase gap, the previous feasible incumbent remains available and its utility stays constant. Do not set it to zero or interpolate a future improvement backward. Include the initial zero-utility interval and the terminal interval to B.

### 5.4 Approve Delta_NI=.03 on the corrected A scale

Interpret .03 as **three percentage points of normalized integrated utility**, not a 3% relative objective/regret guarantee. At StochNet f≈40, U≈2/3 and B=52, it corresponds approximately to 2.34 HF-cost units of pure first-feasibility delay. At Ring f≈.5, it corresponds approximately to 1.51 units. These are illustrations with a fixed incumbent, not a bound on arbitrary trajectories.

This is a defensible tolerance for a one-/two-HF-equivalent probe. Retain the strict inequality `LCB(Delta A) > -.03`. It does not certify absence of rare feasibility failures.

### 5.5 Replace “Adaptive and/or Fixed600” with one primary candidate

The handoff's “and/or” allows a failed adaptive method to be rescued by another selected arm. Freeze **Adaptive100to600** as the primary candidate. Fixed600 remains a diagnostic comparator and cannot substitute after outcomes are known.

Use the following conjunctive investment gates:

| Gate | Required result |
|---|---|
| Operational gain, StochNet R1 | Adaptive mean Delta A ≥ .02 and paired 95% LCB > 0 against each of SAAS, NullFamily0, and Layer0-SAASobj. |
| Equal-cost R3 protection | Adaptive LCB Delta A > −.03 against both SAAS and NullFamily0 in both R3 cells. |
| Useful-source purchasing value | On StochNet R1, Adaptive LCB over Fixed100 > 0; Adaptive LCB versus Fixed600 > −.02. |
| Rejected-source purchasing exposure | In each R3 cell, Adaptive LCB versus Fixed100 > −.02 and mean low calls ≤150. For binary100/600 purchases, that allows at most two full purchases among twenty instances. |
| Terminal safeguard | Also require terminal penalized-objective NI against SAAS and NullFamily0 on StochNet R1 and both R3 cells, using the existing margins .45 for Ring and5 for StochNet. Report every terminal feasibility discordance. |

The terminal guard prevents a bounded area metric from quietly tolerating a consequential lost feasible solution. It reuses existing raw receipts and the previous practical margins.

For reproducibility, use a paired percentile bootstrap of the twenty seed rows, 100,000 resamples, NumPy `Generator(PCG64(20261205))`, a shared resampling index matrix across arms/contrasts, and central 95% percentile endpoints `.025/.975` with linear quantiles. Preserve ties and all failed-feasibility outcomes. Do not resample individual BO steps as independent observations.

These are conjunctive promotion requirements. They do not invite selection of the easiest comparator or best-performing candidate. The bootstrap is a pilot interval estimator, not a distribution-free guarantee. An inconclusive required contrast means no Phase1 promotion. A malformed/incomplete cohort means INVALID_COHORT, not a scientific pass or a rescued partial-cohort analysis. Do not extend seeds or change tariffs/endpoints after seeing results.

If Adaptive fails but Fixed100 succeeds, the evidence favors a simpler fixed-probe policy, not the claimed adaptive purchasing contribution. If the representation ablation fails, remove the latent-necessity claim. Neither outcome should be rewritten as a full Option B(i) success.

## 6. Build acceptance checks before launch

### P0: required for the Stage P implementation

**P0-1 — Fail-closed aggregation and receipts.** The current Stage D aggregator checks consistency, not the asserted contract. A synthetic one-shard fixture with schema3 and `sliced=False` is accepted; NaN LPD propagates; theorem flags are trusted. The supplied real summary has the intended values, so this is not evidence that its results are corrupted. Stage P must require exact80 unique cell/seed shards, all seven exact arms, fixed metadata/digests/budgets, finite fields, and raw receipt reconstruction of S15, A, terminal scores, and theorem quantities. Do not reuse the permissive Stage D aggregator as a launch safeguard [C2].

**P0-2 — State chronology and no retroactive scores.** Verify that Adaptive equals Fixed100 before HF15 and throughout stopped runs under paired streams. A purchase changes only the paid source prefix and future fits. Retain score/weight/TR/incumbent state, and save each prediction before its response. Verify the per-constraint family bound on a synthetic actual100→600 transition.

**P0-3 — Genuine g3 noninterference.** The current regression checks three output columns and metadata; it does not perturb g3. Add a regression that changes excluded low g3 values while holding expensive data fixed and verifies unchanged fitted source models, subspaces/projections, expensive predictions, and S15. Separately verify the cheap algebraic helper against the full oracle without an expensive call.

**P0-4 — Common latent sampler and invalid-input rejection.** New Iso/Hybrid classes use a zero-jitter PSD routine, but SAAS inherits a sampler that adds `1e-7` covariance jitter. Route all experts/arms through one latent mean/covariance sampling adapter if exact sampler parity is promised. Reject nonfinite inputs and materially indefinite covariance; clip only roundoff negatives under a declared scale-aware tolerance. The current routine silently accepts `diag(1,-1)` by clipping its negative eigenvalue. The weight tracker likewise accepts NaN scores. These must fail explicitly in Stage P [C1, C3].

**P0-5 — Metric and policy parity.** Test the objective factory on identical histories, purchase-gap integration, exact budget endpoints, ties, no-feasible runs, and strict superiority/NI boundaries. Bind the final code and specification digests into a new immutable execution manifest before dispatch. Preserve the v1 verdict and its archived files.

**P0-6 — Low-oracle prefix consistency.** Use the query-index-keyed adapter described above, and test actual batch/chunk invariance without exposing the future500 observations. A shared Sobol input prefix alone does not ensure a shared noisy-response prefix.

### P1: reporting/interpretation corrections that do not require another discovery campaign

- Replace “decisively calibrated” with measured coverage by expert/target convention.
- Replace “single-outlier gaming eliminated” with reduced tail sensitivity.
- Name SCBO-history replay accurately; do not describe it as an adaptive-bank rollout.
- Report retained R3 source mass and distinguish no purchase from exact null policy.
- Call n15/n40 full-refit comparisons five-/eight-fold CV rather than LOO.
- Correct the Ring c2 half-space label and avoid claiming Rover's source is intrinsically uninformative.
- Keep the bank-composition and latent-kernel claims distinct.

## Sources and deliverables

The companion `Paper3_StageP_Review_Freeze_Contract.json` records the amended design, exact arms, objective configuration, score chronology, utility scales, resampling procedure, promotion gates, and launch acceptance checks. It is a **review contract**, not an executable deployment manifest or a claim of implementation completion.

The evidence bundle contains checked ledger extracts, the reproduced pytest receipt, the synthetic aggregator/numerical counterexamples, and arithmetic showing the reset-bound and utility-scale issues. It does not include an independent rerun of the eighteen-shard cluster campaign.

### Frozen code

- [C1 — prequential bank, densities, and sampler](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/src/models/prequential_bank.py)
- [C2 — Stage D execution and aggregation](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/experiments/run_stage_d_discovery.py)
- [C3 — existing objective/optimizer implementations](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/src/optimizers/arms.py)
- [C4 — Ring and CoupledTrig definitions](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/src/benchmarks/nonpoly_50d.py)
- [C5 — StochNet definition](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/src/benchmarks/stochnet_60d_mf.py)
- [Regression suite](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/tests/test_stage_d_and_prequential.py)
- [Committed discovery summary](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/experiments/stage_d_discovery_summary.json)

### Primary references

- [R1 — SciPy Student-t distribution: normalized location/scale convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html)
- [R2 — Huggins & Tenenbaum (2015), Risk and Regret of Hierarchical Bayesian Learners](https://proceedings.mlr.press/v37/hugginsb15.html)
