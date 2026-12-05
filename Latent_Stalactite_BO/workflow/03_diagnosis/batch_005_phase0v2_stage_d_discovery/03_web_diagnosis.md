# Verdict: **STAGE_D_PASS_FREEZE_STAGE_P — with the amended freeze below**

**Stage D passes the discovery gate.** The strictly c3-isolated ledger shows useful prediction improvements on an expensive StochNet constraint **at HF15 with only 100 low-fidelity observations**. That supports proceeding to the Stage P build.

The proposed Stage P protocol needs several amendments before implementation and launch:

| Question | Decision |
| --- | --- |
| **1. Stage D sign-off** | **PASS.** The early expensive-constraint signal survives c3 isolation. |
| **2. Objective GP parity** | Use **SAASMatern52GP for f_hi across all seven primary arms**, with one shared factory. Add a matched source-free bank control. |
| **3. HF15 purchase/reset** | Freeze **S_15 >= 1.0 as an experimental heuristic**, using the **best-null** comparator. **Do not reset weights at commitment.** |
| **4. Matrix, scales, NI** | Keep **80 shards / 560 arm runs**, amend one arm slot, use **Ring (6,0) and StochNet (120,0)**, and accept **Δ_NI=.03** on that corrected utility scale. Make **Adaptive the sole primary candidate**. |

This clears discovery and the amended experimental design. **Commit 78aa15ff contains no Stage P implementation**, so launch still requires the implementation checks described below.

## 1. Stage D passes—but the strongest evidence is earlier and narrower than the headline

### What I verified

I reviewed full commit **78aa15ffa1dee65cc02549da841453ab926dafff** and the attached discovery ledger.

The ledger is byte-identical to the committed summary, with full SHA-256:

纯文本

`6615e07cc42a6a95f662110046324a680f4ef6aac3c95632e5c3adbf497fc7e8`

It contains the intended six cells, each with seeds [0,1,2], schema 4, burn-in 8, df=5, and StochNet expensive indices [0,1,2]. I found no nonfinite numerical entries.

The actual [execution path](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/experiments/run_stage_d_discovery.py) slices G_low_raw[:, exp_cons] **before fitting any of the four low-fidelity learners**. The earlier latent-versus-observation scoring mismatch is also addressed through predict_obs_moments.

The scoped tests reproduced as **8 passed in 8.25 seconds under -W error**, with unrelated external pytest plugins disabled. The exact invocation and receipt are included in the evidence bundle.

### The decisive early result

For **StochNet R1, HF15, Nlow100, expensive CVaR constraint c2**, the ledger reports:

| Expert | Local Gaussian LPD | Local $R^2$ | Local feasibility Brier |
| --- | --- | --- | --- |
| Iso null | −0.7337 | .0711 | .1857 |
| SAAS null | −2.8832 | −.5091 | .2430 |
| **Ridge + Iso residual** | **−0.5581** | **.2760** | **.1625** |
| **KRR + Iso residual** | **−0.5638** | **.2481** | **.1640** |
| L15 Hybrid | −0.6608 | .0808 | .1812 |

This satisfies the requested discovery condition: **useful local information about an expensive stochastic constraint within the early HF window, without c3 entering the source learners.**

The early evidence primarily supports **Ridge/KRR transfer**. It does not yet establish that the neural expert is necessary.

At HF15/Nlow600, the hybrid’s CVaR $R^2$ rises to **.5428**, with Brier **.1219**. That gives a plausible predictive reason to investigate the larger purchase. It does not establish that the improvement compensates for the **ten displaced HF evaluations** on StochNet.

Nor does more source data dominate everywhere: at HF40, StochNet c0 Ridge/KRR local $R^2$ is approximately .216/.211 with 100 low observations but approximately −.072/−.073 with 600. The economic comparison remains necessary.

### What the evidence does not yet establish

Three distinctions should remain explicit:

- **“Adaptive replay” is archived SCBO-history replay.** The runner scores experts along old SCBO-q1 trajectories. It does not execute the new bank’s actions, HF15 purchasing, or post-commit state changes.
- **Declining a purchase is not returning to a null policy.** At HF40/Nlow100, StochNet R3 retains mean non-null masses around .196/.113/.295. Positive mass can persist when source and null predictions coincide; hybrid covariance can also remain different.
- **“Calibrated Null Family” is a design name, not a calibration theorem.** At HF15, StochNet Gaussian 95% local coverage is approximately .993/.998/.998 for Iso but .738/.648/.693 for SAAS.

The delivered summary also omits raw per-step score vectors and per-seed held-out metrics. I checked its structure, arithmetic, stored flags, and implementing code; I did **not** independently reconstruct every cluster theorem check from raw prediction receipts.

These limitations do not require repeating Stage D. They limit the claims attached to its pass.

---

## 2. Objective GP parity: use SAAS, and add the missing no-source control

### Exact objective recommendation

Use one shared pure-HF objective factory:

Python

`SAASMatern52GP(
    tau_grid=(1e-3, 1e-2, 1e-1, 1.0),
    ls_bounds=(0.05, 50.0),
    noise_bounds=(1e-5, 0.5),
    max_iter=65,
)`

These settings match the existing SAAS objective call and class defaults in the frozen implementation. Train only on f_hi, and share normalization, refitting cadence, latent sampling, and objective-related TR arithmetic. Given an identical HF history, the objective fits and predictions should match across arms. Actual trajectories will naturally acquire different histories. [Existing optimizer implementation](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/src/optimizers/arms.py)

Apply this to:

- All PreqBank-* variants.
- The matched null-only control described below.
- The primary Layer0 comparator, renamed **Layer0-Gated-CK-SAASobj**.

One objective model cannot simultaneously match native ARD-SCBO and native SAAS. I recommend matching the stronger SAAS scaffold. Any retained native SCBO comparison should be described as a whole-algorithm comparison.

### Objective parity alone does not isolate source value

This is the most important missing comparator.

Your new method changes the **high-only constraint model** to an Iso/SAAS prequential mixture. Neither SCBO-q1 nor SAAS-MAP-SCBO is that source-free bank. A performance gain could therefore come from improved high-only calibration or ensembling.

**Replace the SCBO-q1 slot with PreqBank-NullFamily0:**

- E0 Iso and E0 SAAS, with normalized priors **(.5,.5)**.
- No low-fidelity calls, source features, or learned source representation.
- The same Student-t updates, SAAS objective, proposal/TR recipe, sampling adapter, and random-stream scheme as the bank arms.
- Full HF budget $B$.

This retains SAAS as the strong external control and Layer0 as the simple transfer control, while adding the comparison needed to assess incremental source value. It preserves **seven arms**.

Across the bank arms and NullFamily0, keep the proposal recipe identical. Preserve and disclose comparator-specific mechanisms rather than silently weakening Layer0.

---

## 3. HF15 purchasing: approve the threshold as a heuristic; retain the weights

### Freeze the stated statistic without further discovery tuning

I approve testing:

$$
S_{15}\ge1.0
$$

with the following precise interpretation:

- [8:15] means **HF observations 9–15**, seven predictions.
- Each prediction is formed before observing its response.
- Source candidates in the statistic are **Ridge and KRR**.
- Compare against the **best cumulative null expert**, not the null-family mixture.
- Sum positive differences over expensive constraints only.
- Make one decision after HF15; equality commits.

The ledger’s threshold classifications are correct. For example:

| Cell | S15 on archived SCBO histories, seeds 0–2 |
| --- | --- |
| StochNet R1 | 6.208, 4.359, 8.134 |
| Ring R1 | 2.438, 1.157, 2.526 |
| StochNet R3 | .000073, 0, 0 |
| Ring R3 | .416, 0, 0 |

**Keep the best-null comparator.** A source expert that duplicates Iso can beat the two-null mixture simply because that mixture allocates prior mass to SAAS. In the StochNet R3 replay, substituting the null-mixture comparator would push the positive-sum statistic above one on two seeds.

However, remove **“canonical”** from the threshold’s description. This is a **discovery-selected informativeness heuristic**, not a Bayes factor, controlled false-positive test, or estimate of the marginal value of another 500 observations.

Its economic validity must be tested through Adaptive-versus-Fixed100/Fixed600 comparisons. The Stage D learning curve makes that experiment worthwhile; it does not validate the purchasing decision in advance.

### Exact post-commit recommendation: **no reset**

After observing HF15:

1. Update weights using the predictions saved before response 15.
2. Compute S15 from the seven saved score vectors.
3. If stopping, retain the 100-point source and all state.
4. If committing, charge 500/r, obtain the additional nested low observations, and refit the source learners on the paid 600-point dataset.
5. **Retain cumulative scores, normalized weights, the null tracker, TR state, incumbent, and random-stream positions.**
6. Predict HF16 using the updated source learners and all fifteen available HF observations.

Refitting the current predictor using past HF labels and newly purchased source features is legitimate. **Recomputing the old forecast scores is not.**

An expert may be a predeclared learning algorithm whose source-data prefix changes predictably. The sequential mixture identity accommodates that change; resetting is unnecessary for avoiding leakage. [proceedings.mlr.press](https://proceedings.mlr.press/v37/hugginsb15.html?utm_source=chatgpt.com)

With continuation:

$$
L_{\mathrm{bank},j}
-
L_{\mathrm{null\ family},j}
\le \log(1/.8)=0.22314355
$$

**per constraint**, against the uninterrupted null-family predictor on the same realized trajectory.

For summed log loss across constraints, the penalties add:

- StochNet’s three expensive constraints: **0.66943 nats**.
- Ring’s four constraints: **0.89257 nats**.

These remain prediction bounds, not optimization or equal-cost guarantees.

### Why the proposed reset statement is incomplete

A reset is permissible, but its comparator matters:

| Comparator after one full reset | Bound per constraint |
| --- | --- |
| Null-family mixture also reset at HF15 | $2\log(1/.8)=0.4462871$ |
| Uninterrupted null-family mixture | $2\log(1/.8)+\log2=1.1394343$ |
| One fixed individual null | $2\log(1/.4)=1.8325815$ |

A small normalized Bernoulli example gives reset regret **1.10946** against the uninterrupted null mixture, exceeding .446. The evidence bundle contains the calculation.

The existing Stage D checks concern uninterrupted trackers; they do not validate a future two-phase reset implementation.

### Keep Student-t scoring, with accurate language

The implemented

$$
t_5\!\left(y;\mu,\sqrt{v_{\mathrm{obs}}}\right)
$$

is normalized. Its variance is **$5v_{\mathrm{obs}}/3$**: the supplied square root is a scale, not the Student-t standard deviation. Retain this convention now and report Gaussian and Student-t metrics separately. [SciPy v1.18.0 Manual](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html?utm_source=chatgpt.com)

Heavy tails **reduce** outlier sensitivity; they do not eliminate it. At a residual of $5.5$ original standard deviations, doubling scale still gains approximately **2.4021 nats**, enough to cross the proposed one-nat threshold on a single observation.

Likewise, categorical expert selection followed by a Gaussian latent GP draw is a valid **Gaussian expert-mixture policy weighted by Student-t scores**. It is not the same predictive law as the Student-t observation mixture to which Theorem B applies. Keep that distinction explicit. [Density, tracker, and sampling implementation](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/src/models/prequential_bank.py)

---

## 4. Freeze the matrix and cheap-g3 contract, but change the scales and promotion rule

### Amended seven-arm roster

Keep the four cells, seeds **20–39**, tariffs, and budgets:

| Cells | Ratio | Total budget | HF calls: no-source / fixed100 / fixed600 |
| --- | --- | --- | --- |
| Ring R1 and R3 | 100 | 46 | 46 / 45 / 40 |
| StochNet R1 and R3 | 50 | 52 | 52 / 50 / 40 |

Freeze:

1. SAAS-MAP-SCBO
2. **PreqBank-NullFamily0**
3. **Layer0-Gated-CK-SAASobj**
4. PreqBank-Fixed100
5. PreqBank-Fixed600
6. PreqBank-AmbientOnly600
7. PreqBank-Adaptive100to600

That remains **80 shards and 560 arm runs**.

The proposed AmbientOnly priors (.4,.4,.1,.1) are acceptable as a **bank-composition ablation**. Removing E3 also redistributes source prior mass. Its contrast therefore measures whether including that expert helps the bank; it is not a pure latent-kernel ablation.

### Approve shared cheap exact g3

All seven StochNet arms should receive the same algebraic g3 evaluation on candidate inputs. The helper must make **no expensive simulation/HF call**. True feasibility still requires all four constraints.

Keep g3 out of every source learner, representation, preprocessing/validation step, and HF15 statistic. Its shared use in feasibility and TR decisions is legitimate under the disclosed cheap-constraint contract.

### Additional required fix: noisy-response prefixes must match

The frozen low oracle is **batch-dependent**. A four-point check comparing one batch of four against two batches of two—with identical points and the same initial RNG—produced different constraint responses in every proposed Stage P cell.

Maximum differences in the first two rows were:

- StochNet R1: **.2214**
- StochNet R3: **.0810**
- Ring R1: **.9348**
- Ring R3: **1.6195**

The implementations draw all batch low-objective noise before constraint noise/scenarios, so changing batch size shifts later random draws. [StochNet oracle](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/src/benchmarks/stochnet_60d_mf.py) · [Synthetic oracle](https://github.com/erzhu419/KG_op/blob/78aa15ffa1dee65cc02549da841453ab926dafff/Latent_Stalactite_BO/src/benchmarks/nonpoly_50d.py)

Use a **query-index-keyed per-row RNG adapter**, preserving the per-query source distribution, so that:

$$
G^{100}_{1:100}
=
G^{600}_{1:100}
=
G^{\mathrm{Adaptive}}_{1:100},
$$

and an actual 100 + 500 purchase yields the same responses as 600 on the same scheduled inputs. Future responses must remain unavailable until paid.

Stage D’s single 600-point evaluation followed by slicing does not test this implementation property.

### Reject the proposed utility constants

Freeze:

| Domain | $f_{\mathrm{ref}}$ | $f_{\mathrm{good}}$ |
| --- | --- | --- |
| **RotatedRing** | **6** | **0** |
| **StochNet** | **120** | **0** |

Reasons:

- Ring’s objective is nonnegative, with optimum zero. Under (3.5,-1.5), even a perfect feasible point has utility only **.7**.
- StochNet’s f_good=55 clips the previously observed feasible objective region near 40 to utility **1**, removing post-feasibility objective distinctions.

Those proposed utilities are mathematically valid, but they change the scientific endpoint. The corrected constants preserve the intended combination of feasibility timing and objective quality. For StochNet, zero is a nonnegative-cost reference lower bound, not a claimed feasible optimum.

Integrate the **right-continuous observed-incumbent step curve**. During the HF15 low-purchase gap, the previous feasible incumbent remains available: its utility stays constant. Do not replace it with zero or interpolate a future improvement backward.

### Approve $\Delta_{\mathrm{NI}}=.03$ on the corrected scale

Interpret .03 as **three percentage points of normalized integrated utility**, not a 3% relative objective/regret guarantee.

For illustration, with a fixed incumbent:

- StochNet $f\approx40$: .03 corresponds to approximately **2.34 HF-cost units** of first-feasibility delay.
- Ring $f\approx.5$: approximately **1.51 HF-cost units**.

That is a defensible disclosed tolerance for the initial probe. Keep the strict condition:

$$
\operatorname{LCB}(\Delta A)>-.03.
$$

It does not certify absence of rare feasibility failures.

### Remove “Adaptive and/or Fixed600”

Make **Adaptive100to600 the sole primary candidate**. Fixed600 cannot rescue a failed adaptive policy after outcomes are observed.

I recommend these conjunctive promotion requirements:

| Gate | Requirement |
| --- | --- |
| **Operational gain: StochNet R1** | Adaptive mean $\Delta A\ge.02$ and paired 95% LCB $>0$ against **each** of SAAS, NullFamily0, and Layer0-SAASobj. |
| **R3 noninferiority** | Adaptive LCB $>-.03$ against **both** SAAS and NullFamily0 in **both** R3 cells. |
| **Value of buying more** | On StochNet R1, Adaptive LCB over Fixed100 $>0$, and versus Fixed600 $>-.02$. |
| **Rejected-source expenditure** | In each R3 cell, Adaptive LCB versus Fixed100 $>-.02$, and mean low calls $\le150$. |
| **Terminal safeguard** | Retain terminal penalized-objective NI against SAAS and NullFamily0 on StochNet R1 and both R3 cells, using the existing margins .45 for Ring and 5 for StochNet. Report every feasibility discordance. |

The terminal safeguard prevents an area metric from quietly tolerating a consequential lost feasible solution.

For reproducibility, the attached contract specifies a paired percentile bootstrap of the twenty seed rows: **100,000 resamples**, PCG64(20261205), shared resampling indices across contrasts, and central 95% endpoints .025/.975. Retain ties and failed-feasibility outcomes.

An inconclusive required contrast means **no Phase 1 promotion**. If Fixed100 succeeds while Adaptive fails, the evidence favors a simpler fixed-probe policy; it does not validate adaptive commitment.

---

## 5. Required implementation checks before Stage P launch

These are Stage P build requirements, not grounds for another discovery campaign.

### P0 — Cohort and receipt validation

The current Stage D aggregator checks metadata consistency, rather than enforcing the claimed contract. A synthetic fixture with **one shard, schema 3, and sliced=False** was accepted; NaN LPD propagated; theorem booleans were trusted.

The actual supplied ledger has the intended structure and finite values, so this finding does not establish corruption of its results. It means **the aggregator cannot serve as the Stage P launch safeguard**.

Stage P must validate exact membership, unique seeds, all seven arms, fixed digests/budgets, finite values, and reconstruct S15, $A$, terminal metrics, and theorem quantities from raw receipts.

### P0 — Chronology and noninterference

Verify that:

- Adaptive matches Fixed100 before HF15 and throughout stopped runs under paired streams.
- Commitment changes the paid source prefix and future fits while preserving weights and score history.
- Predictions are recorded before responses.
- Perturbing excluded low-fidelity g3 leaves fitted source models, subspaces, expensive predictions, and S15 unchanged.
- Actual low-response prefixes are invariant to purchase chunking.

The current c3 regression checks output shape and metadata; it is not yet a perturbation noninterference test.

### P0 — Sampling and invalid numerical states

The new Iso/Hybrid samplers use the PSD routine, while SAAS inherits a sampler adding 1e-7 covariance jitter. Use one shared latent mean/covariance sampling adapter if exact sampler parity is claimed.

Also reject nonfinite inputs and materially indefinite covariance. The current PSD helper silently clips the negative eigenvalue of diag(1,-1), and the weight tracker accepts NaN scores. Clip only numerical-roundoff negatives under a declared tolerance; invalid states must not propagate into a pass.

### P0 — Executable freeze

Pin the remaining proposal/TR details, expert defaults, numerical tolerances, and final code/specification digests before dispatch. Test identical-history objective parity, purchase-gap integration, budget endpoints, ties, no-feasible outcomes, and strict NI/superiority boundaries.

**Proceed with the amended Stage P build.** The current evidence earns that investment; the pilot should now determine whether the source information and the additional purchase produce actual decision value.

## Deliverables

- Paper3_R5_Audit_Evidence_78aa15ff.zip

The JSON is a review/design contract, not an executable deployment manifest. The evidence bundle includes the checked ledger extracts, pytest receipt, reset-bound arithmetic, malformed-aggregator checks, and low-oracle chunking counterexamples.

Paper3_R5_StageD_Signoff_StageP_Freeze_78aa15ff.md文档打开文件Paper3_StageP_Review_Freeze_Contract.json代码打开文件stage_d_discovery_summary.json代码打开文件
