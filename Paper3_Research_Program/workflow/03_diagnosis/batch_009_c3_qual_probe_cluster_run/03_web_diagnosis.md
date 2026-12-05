## Verdict: stop Candidate 3 and the current three-candidate funnel

**I do not recommend a repair-only c3_qual_v2.** I found and independently reproduced a structural artifact more serious than the disclosed baseline-reset problem:

> **Both domains admit a simple, fixed, all-regime-feasible policy obtained by changing only the two RU auxiliary coordinates of an existing static reference. The same fixed auxiliary pair, (0.80, 0.23), works throughout both campaigns.**

These policies pass the **existing implementation’s full-vector feasibility definition**, with simultaneous population confidence bounds. This finding directly undermines the intended anti-artifact conclusion of Gate 4.

The complete review and reproducible evidence are available here:

- [C3_SR_SWO_Referee_Audit_20261206.md](https://chatgpt.com/library?file_id=libfile_fde3_f-59fc2a93ce1c8191bc30d6d55c86bd58_415581ff142481918a805400a8f198a5&account_id=personal)
- [C3_SR_SWO_Audit_Evidence_20261206.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-7a84893b3a0c81918065ebf5c83f6794_415581ff142481918a805400a8f198a5&account_id=personal)

I read all three attachments, inspected the exact repository checkout, and confirmed that the results commit contains no changes to the candidate’s executed source relative to 1d971176…. The attached summary matches the repository’s SHA256. I also recomputed its numerical contrasts, replayed an original campaign exactly, ran all 60 Covariate reset-only counterfactual campaigns, and independently verified the static counterexamples. **The original 60 raw cluster receipts were unavailable, so I do not claim to have independently reverified that entire remote receipt cohort.**

---

## 1. The decisive hidden artifact: Gate 4 rejects bad auxiliary representations of viable static policies

### 1.1 The distinction the benchmark must respect

Let $z$ denote physical operating decisions and $\eta$ the Rockafellar–Uryasev auxiliary quantile. Physical mean–CVaR feasibility concerns

$$
C_j(z)=\inf_{\eta_j}\mathbb E[G_j(z,\eta_j)]\le 0.
$$

Your implementation evaluates a particular augmented vector:

$$
\mathbb E[G_j(z,\eta_j^{\mathrm{stored}})]\le 0.
$$

These statements have a **one-way implication**:

$$
\mathbb E[G_j(z,\eta_j)]\le0
\;\Longrightarrow\;
C_j(z)\le0.
$$

A positive mean at one arbitrarily selected $\eta_j$ does **not** establish that the underlying operational policy violates its physical CVaR constraint. The RU reformulation is lossless after minimizing—or existentially quantifying—over the auxiliary variable. [sites.math.washington.edu](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf?utm_source=chatgpt.com)

The code’s evaluate_ground_truth averages $G$ at the supplied auxiliary coordinates, labels the result is_truly_feasible, and assigns the $-66$ floor when positive. That is coherent as an **augmented-witness feasibility problem**. Its interpretation as physical operational infeasibility requires care. See the inspected [benchmark and scoring source](https://github.com/erzhu419/KG_op/blob/8e2ff8f83703850b8c3c9d8d0e0601c3bb793708/Paper3_Research_Program/candidate3_streaming_recert/src/benchmarks/nonstationary_ops_benchmarks.py).

The counterexample below is stronger than a semantic criticism: **one complete fixed vector, including its auxiliary variables, works in every regime.**

### 1.2 Exact fixed counterexamples

**ServiceNet: keep every operational coordinate of the midpoint unchanged.**

Python

`x_service = np.array([0.50] * 26 + [0.80, 0.23])`

**Inventory: keep every operational coordinate of the existing convex split unchanged.**

Python

`x_inventory = np.array(
    [0.56] * 6 + [0.05] * 3
    + [0.51] * 6 + [0.04] * 3
    + [0.44] * 6 + [0.03] * 3
    + [0.84, 0.80, 0.23]
)`

The Inventory vector’s first 28 coordinates equal the operational part of convex_2A_2B_split. The Service vector’s first 26 coordinates equal the operational midpoint.

There is **no seed-dependent, epoch-dependent, profile-dependent, or regime-dependent adjustment**. Cheap-constraint values are $-0.52$ and $-0.55$, respectively.

### 1.3 Independent population verification

After freezing both vectors, I generated fresh verification scenarios using a new, disjoint RNG namespace. I preserved the simulator equations, bounds, and scoring.

The check used:

- $R_{\mathrm{pop}}=200{,}000$ per domain/regime;
- two policies × five regimes × two constraints = **20 preselected constraint intervals**;
- two-sided Hoeffding intervals with per-interval error $0.001/20$;
- simultaneous coverage of at least **99.9%**, under the same bounded-simulation assumptions as your original verification.

The table reports the larger constraint UCB in each domain/regime:

| Regime | Inventory split: maximum constraint UCB | Service midpoint: maximum constraint UCB |
| --- | --- | --- |
| Regime0 | −0.080963 | −0.071118 |
| Regime1 | −0.081604 | −0.070922 |
| Regime2A | **−0.013649** | **−0.031737** |
| Regime1B | −0.015053 | −0.032428 |
| Regime2B | **−0.012661** | **−0.038650** |

**All 20 upper bounds are negative. Both fixed policies are verified feasible throughout both campaigns.** Complete vectors, interval calculations, provenance, and reproduction code are in the evidence packet.

This is not a borderline sign classification. It does not require changing the scoring definition or optimizing a different auxiliary pair after every shock.

### 1.4 Their utility is consequential

Using the original frozen $R_{\mathrm{test}}=20{,}000$ scorer, with each reference deployed from epoch 1 and no switches:

| Cell | Fixed-reference utility | SR-SWO mean | Reference minus SR-SWO | Reference wins |
| --- | --- | --- | --- | --- |
| Inventory / DriftA | 1,815.85 | 892.29 | **+923.56** | 15/15 |
| Inventory / DriftB | 1,669.57 | −39.56 | **+1,709.13** | 15/15 |
| ServiceNet / DriftA | 1,901.95 | 1,864.15 | +37.79 | 10/15 |
| ServiceNet / DriftB | 1,806.83 | 1,180.16 | **+626.67** | 15/15 |

**Interpretation matters:** these are retrospective structural references under the Gate 4 convention. They are not information-, initialization-, or simulation-budget-matched online algorithms. Their auxiliary coordinates were identified during this audit, and the original arms start from a different incumbent. I am therefore **not claiming that a fair online baseline has already achieved these numbers**. Nor does the small ServiceNet/DriftA mean difference establish significant dominance.

Their role is to test Gate 4’s anti-artifact argument. They establish that:

1. Simple static feasible operating solutions exist.
2. Your encoded static references missed them through auxiliary-coordinate choices.
3. Their offline utilities are competitive or substantially higher.

**The original 160 intervals can all be correct while the structural interpretation drawn from them is false.** They certify facts about six selected augmented vectors; they do not exclude these simple robust static policies.

A robust static policy does not generally make adaptive optimization pointless—adaptation might earn more profit. But recovering that different thesis requires demonstrating the value of adaptation against strong static controls. The current qualification does not establish it.

---

## 2. What survives of the four-gate scoreboard?

The numerical ledger is internally consistent. Its interpretation is overstated.

| Gate | Recorded result | Referee ruling |
| --- | --- | --- |
| **1. Utility dominance** | FAIL | Correct. The Inventory domain fails against both adaptive baselines; Inventory/DriftB versus Covariate also has paired median zero. |
| **2. Safety/certification** | PASS | The conditional certification argument is largely defensible. The empirical zero counts do not independently establish a 5% per-domain error probability, and physical feasibility must be distinguished from witness feasibility. |
| **3. Alarm/delay discipline** | PASS | Materially confounded by baseline lifecycle, audit-induced switching, unmatched monitoring calibration, and some metric definitions. |
| **4. Anti-artifact/static references** | PASS | Correct for the encoded reference list. **Its intended structural justification fails under the fixed-vector counterexamples.** |

The original Inventory domain contrasts are:

- Versus Covariate: **+96.67**, CI **[−317.95, +489.69]**.
- Versus Naive: **+252.76**, CI **[−11.80, +501.85]**.
- Inventory/DriftB versus Covariate: **+69.06**, median **0**, with **7 wins, 1 tie, 7 losses**.

These are the values in the [frozen summary](https://github.com/erzhu419/KG_op/blob/8e2ff8f83703850b8c3c9d8d0e0601c3bb793708/Paper3_Research_Program/candidate3_streaming_recert/experiments/c3_qual_probe_summary.json), and my recomputation agrees.

The paired inference has **15 seed blocks**. Sixty shards, 300 arm runs, and 100,000 bootstrap resamples do not create additional independent seed blocks. The within-seed balancing is appropriate; the executive language about a settled breakthrough is not.

---

## 3. Explicit rulings on your three disclosures

### 3.1 Incumbent-audit failure: legitimate conservatism, but not evidence of infeasibility

**Failure to certify safety is an unresolved statistical outcome. It is not proof that the incumbent is unsafe.**

Your shared gate treats an incumbent failing Cert C as permission to deploy any distinct certified alternative without passing the profit hurdle. That can be a deliberately conservative operating rule. However, it selectively imposes churn on methods that audit more frequently. Sharing the same function across arms does not remove that interaction.

A principled gate distinguishes:

| Incumbent status | Interpretation |
| --- | --- |
| Certified safe | Positive evidence supporting safety |
| Positively evidenced unsafe | Positive evidence supporting a constraint breach |
| Unresolved | Neither conclusion established |

A raw g_hat > 0 check is not, by itself, a calibrated infeasibility test. For the unresolved state, retaining, auditing further, or conservatively switching must be an explicit operational choice.

**Do not widen the initial policy’s slack after observing this failure and call that a fairness correction.** That changes the benchmark.

There is also a separate cost-model defect: the implementation identifies a physical switch by comparing the **entire vector**, including $\eta$. An auxiliary-only update would therefore incur $c_{\mathrm{sw}}=18$, even though the simulator’s physical operations and profit are unchanged. Physical-switch accounting should compare operational coordinates. I cannot quantify the realized contribution of auxiliary-only switches from the supplied aggregate, so I do not attribute a numerical fraction of the observed gain to them. These behaviors are visible in the [switching and campaign-accounting source](https://github.com/erzhu419/KG_op/blob/8e2ff8f83703850b8c3c9d8d0e0601c3bb793708/Paper3_Research_Program/candidate3_streaming_recert/src/optimizers/sr_swo_arms.py).

### 3.2 Covariate-Drift: the reset defect is real, and its correction materially changes the results

**Yes: reset-on-`switched_for_next` is an inadequate baseline convention.**

The covariate reference represents the environment’s distribution. Its lifecycle should not depend solely on whether the operating policy changes. Servicing a detected shift and deciding to hold should not leave the detector repeatedly charging for that same shift against an obsolete reference.

I reran all 60 Covariate campaigns with only the post-episode hook changed to call the existing reset method after every completed episode:

| Cell | Original Covariate mean | Reset-on-episode mean | Frozen SR-SWO minus reset Covariate |
| --- | --- | --- | --- |
| Inventory / DriftA | 768.01 | **1,037.68** | **−145.39** |
| Inventory / DriftB | −108.62 | −160.32 | +120.76 |
| ServiceNet / DriftA | 757.55 | **1,360.34** | +503.81 |
| ServiceNet / DriftB | 688.30 | 622.67 | +557.49 |

The balanced Inventory contrast becomes:

$$
\boxed{-12.32,\qquad 95\%\text{ exploratory CI }[-386.07,\;326.97].}
$$

ServiceNet retains a positive balanced contrast, **+530.65**, CI **[339.23, 735.78]**. Thus the reset defect does not explain every ServiceNet gain, but it materially inflates the original evidence.

These are **discovery-seed counterfactual diagnostics**, not confirmatory v2 results.

Moreover, simply clearing the reference after a failed repair can absorb the dangerous shifted distribution into a new reference and suppress further attempts. A fully steelmanned baseline needs both a reference-update rule and an explicit unresolved-repair/retry state. The rerun above establishes sensitivity; it is not claimed to be the strongest possible Covariate controller.

**A further fairness issue is mandatory full spending.** The engine always spends its allocated episode. A harmless covariate alarm therefore costs $18R$, even when a sufficiently powerful incumbent audit might establish safety after $R$. An audit-first early-return option, granted identically to every arm, is a legitimate stronger design.

Finally, a KS rejection under an actual covariate shift is a correct statistical detection. Its downstream intervention may be operationally unnecessary. Calling that a KS Type-I error would be incorrect.

### 3.3 Naive-PValue: the sign is correct; the comparator is too weak for the intended claim

I verified the implementation:

$$
\text{trigger when }\max_j(\bar G_j-1.645\,SE_j)>0.
$$

There is **no reversed-sign bug**.

But this is an uncorrected, small-sample Studentized z test, applied repeatedly to two constraints. The observed failure is not attributable solely to sequential peeking. The benchmark also contains strong skew: its off-peak clearing probability is $0.044$, so

$$
P(\text{no clearing observation in 48 draws})=0.956^{48}\approx0.11534.
$$

That construction can impair the normal approximation and empirical standard error. The relevant implementation is in the [detector source](https://github.com/erzhu419/KG_op/blob/8e2ff8f83703850b8c3c9d8d0e0601c3bb793708/Paper3_Research_Program/candidate3_streaming_recert/src/models/betting_edetector.py).

A clean, stronger comparator can use the repository’s existing bounded-mean betting test. At each epoch, test each constraint’s feasible-mean null using the same bounds and 48 live observations, at level

$$
\delta_{\mathrm{epoch},j}
=\frac{48}{mA}
=\frac{48}{2\cdot6000}
=0.004.
$$

Trigger if either test crosses its threshold. Ville’s inequality and a union bound give

$$
P(\text{any alarm over 12 feasible epochs})
\le12\cdot2\cdot0.004
=0.096,
$$

matching SR’s stated finite-horizon false-alarm bound without a Gaussian approximation.

This comparator needs no additional simulator calls or privileged information. It has not been run here as a qualification arm, so I make no performance claim about it. It demonstrates that **beating Naive-PValue is insufficient to establish superiority over calibrated risk monitoring**. A standard mixture e-CUSUM also belongs in a serious comparison.

---

## 4. Does fixing Covariate and improving repair make SR’s advantage inevitable?

**No. Your suggested implication can run in the opposite direction.**

Consider the simplified DriftA structure:

- One harmless shift consumes one Covariate episode.
- One real shock follows.
- The budget permits two episodes.
- Each episode independently succeeds with probability $q$.

Correctly reset Covariate has one repair attempt remaining:

$$
P(\text{repair})=q.
$$

SR has two:

$$
P(\text{repair})=1-(1-q)^2.
$$

Its reliability advantage is

$$
q(1-q),
$$

which tends to **zero** as the repair engine becomes reliable.

This is an illustrative calculation, not a fitted model of the existing runs. It is enough to refute “better shared repair necessarily makes the dominance clearer.” Unspent simulation budget receives no direct reward in the registered utility.

For DriftB, conserving repair capacity can matter when separate shocks require different operating policies and nuisance detections consume the required budget. But:

- the verified static policies show that different physical policies are not required for feasibility across these five regimes;
- audit-first early exit weakens the assumption that every harmless alert consumes a full episode;
- calibrated risk-monitoring alternatives share SR’s ability to ignore some harmless covariate changes.

Adding more irrelevant shifts or increasing switching/audit penalties after seeing these results would demonstrate performance in a newly selected scenario. It would not establish a mathematically inevitable advantage from the current evidence.

---

## 5. Inventory diagnosis: a real repair problem, but the claimed complete explanation is not confirmed

### What the source confirms

The shared engine has several concrete weaknesses:

- An 18-slot episode contains one incumbent audit, six initializer evaluations, and only eleven BO evaluations.
- Retries discard previous candidate locations and observations.
- Concentrated proposals restrict auxiliary coordinates to $[0.15,0.85]$.
- Before obtaining a certificate, acquisition still mixes profit with a hand-scaled safety bonus.
- Constraint deficits are hand weighted and unnormalized.
- The trust region contracts after uncertified steps even when feasibility improves.
- Later attempts face stricter certification thresholds.

These behaviors are in the inspected [repair implementation](https://github.com/erzhu419/KG_op/blob/8e2ff8f83703850b8c3c9d8d0e0601c3bb793708/Paper3_Research_Program/candidate3_streaming_recert/src/optimizers/sr_swo_arms.py).

### What the forensic associations do not establish

High u_eta2 can introduce avoidable variational slack. Its association with failures is meaningful. It does **not** prove that changing that coordinate alone would certify every failed operational vector, or fully explain the 33% versus 71–83% difference.

Those episode rates condition on different incumbents, regimes, histories, slot significance levels, and surviving budgets. They are not isolated randomized tests of the proposed cause.

### The surge explanation contains a numerical error

The handoff uses

$$
\mathbb E[U^{2.2}]=0.3125
$$

to characterize the evaluated surge proposals. But the actual function subsequently scales operational coordinates toward the cheap-feasible boundary.

A check of the **actual final proposal generator**, using 8,192 cheap-only proposals, gives:

| Final surge statistic | Value |
| --- | --- |
| Mean | **0.518852** |
| Median | 0.490504 |
| Fraction above 0.8 | **0.349121** |
| Fraction equal to 1 | **0.259033** |

Thus “the evaluated surge coordinate has mean 0.31” is false. Poor joint geometry remains possible, but the explanation must account for the radial projection.

### The certificate explanation also contains a numerical error

The handoff states delta_1 = 0.0304. The implemented schedule gives:

$$
\delta_1=0.0008196721,\quad
\delta_{18}=0.0003680683,\quad
\delta_{36}=0.0002180632.
$$

The first wealth threshold is $1220$, and

$$
\sum_{t=1}^{36}\delta_t=0.0148130353.
$$

Only **29.63% of the allowed campaign error budget** can ever be spent. This is conservative, not statistically invalid. But it is an additional power bottleneck, and early unnecessary audits consume both simulation capacity and the easier significance levels.

---

## 6. The cleanest fair repair upgrade—useful engineering, insufficient strategic rescue

Here is my direct answer to the software question. **These changes do not justify another qualification run under the current scientific argument.**

1. **Use the known finite certificate horizon.**
With at most 36 evaluations, set
  $$
\delta_t=0.05/36
$$
  for every active slot. Give each constraint the full slot level through the same IUT. The campaign union bound remains at most $0.05$. Keep the counter global across episodes.
2. **Prioritize feasibility restoration until a certificate exists.**
Rank candidates first by a normalized predicted deficit, such as
  $$
V(x)=\max_j
\frac{[\widetilde g_j(x)+b_{j,t}]_+}{U_j(x)-L_j(x)},
$$
  using only observed current-episode information for predictions and acquisition margins. Use profit as a tie-breaker until a certified candidate exists. Count improvement in feasibility as trust-region progress. This remains a search heuristic; fresh Cert C remains the authorization for certification.
3. **Archive candidate locations and pay to revalidate them.**
Carry a bounded list of promising vectors between episodes. Reevaluate reused vectors on fresh, billed current-epoch scenarios. Do not silently pool stale constraint observations across unknown regime changes.
4. **Use coordinate-symmetric, full-support proposals.**
Remove the hard auxiliary interval and ad hoc operational power prior. Mix cheap-feasible global proposals with local and sparse-coordinate perturbations. Do not identify Inventory’s surge coordinate, hardcode the favorable auxiliary range, or access witness policies.
5. **Separate unresolved audits from detected danger.**
Use the three incumbent states described above. If adopting audit-only early exit, apply the same predeclared rule and actual-call accounting to every reoptimizing arm.
6. **Separate physical controls from certificate variables.**
Charge physical switching costs only when operational decisions change. Log auxiliary updates separately.
7. **Preserve the declared oracle contract.**
evaluate_sim_slot returns $F,G,g_{\mathrm{cheap}}$. It does not generally reveal enough information to reconstruct the separate base-loss and tail-loss arrays. Free profiling over hidden L1/L2_tail is therefore an oracle-contract change. If a new public interface exposes losses to every arm, select $\eta$ on fitting data and certify the selected value on fresh independent billed data, or establish an appropriate uniform guarantee. Optimizing $\eta$ on a sample and reusing an ordinary fixed-proposal certificate on that sample is not automatically valid.

These changes can make the optimizer better. **They may simply make it better at discovering the robust static solutions already present.**

---

## 7. Theory, novelty, and remaining qualifications

I do not find a central failure in the stated supermartingale, positive-log-drift delay, or fresh-simulator IUT arguments under their assumptions. In particular, **the IUT does not require dividing the slot alpha by the number of constraints**, because certification requires rejection of every constraint null.

Their scope is narrower than the operational narrative:

- Invariance requires the **current fixed RU witness** to preserve nonpositive conditional means.
- The delay theorem requires positive log drift for a grid bet.
- Certification applies to the triggering regime; deployment validity requires regime persistence or additional assumptions.
- Detection delay is not time to successful safe deployment.
- Exact current-law digital-twin simulation is an assumption, not something cluster execution validates.

The novelty gap is substantial. Shin, Ramdas and Rinaldo already provide e-SR/e-CUSUM constructions, mixtures, nonparametric ARL control, delay analysis, and the corresponding bounded-mean betting increment. [nejsds.nestat.org](https://nejsds.nestat.org/journal/NEJSDS/article/59/read?utm_source=chatgpt.com) Podkopaev and Ramdas already formulate monitoring harmful risk changes while ignoring benign distribution shifts. [arxiv.org](https://arxiv.org/abs/2110.06177?utm_source=chatgpt.com)

A top-venue contribution therefore needs a substantive new coupled allocation/control result or convincing operational evidence beyond composing those components with a shared optimizer. The present qualification does not provide that after the structural audit.

Three additional reporting qualifications matter:

- **Zero certification failures are reassuring, not a per-domain confidence proof.** Even under independent Bernoulli sampling, $0/30$ gives a one-sided 95% upper bound of approximately **9.5%**, not 5%. The theorem must carry the guarantee.
- **Pre-breach alarms are calendar-labeled.** The scorer counts alarms before the scheduled onset as false without checking whether earlier endogenous switching has already made the deployed policy unsafe.
- **Periodic has a different search depth.** Its six slots produce one audit, three initializer evaluations, and two BO evaluations; adaptive episodes produce one audit, six initializers, and eleven BO evaluations. This comparison combines scheduling, budget allocation, and optimization depth.

---

## Final ruling

**C3 is not free of the structural artifacts that the qualification was intended to exclude.** The newly verified static policies are decisive because they survive all five regimes with one fixed auxiliary pair and pass fresh simultaneous confidence bounds.

**The Inventory repair diagnosis is partly correct but materially incomplete.** Its surge explanation is numerically inaccurate after projection, its certificate-level explanation uses the wrong delta, and the auxiliary-variable problem affects the benchmark interpretation as well as search efficiency.

**There is no mathematically inevitable advantage over steelmanned Covariate-Drift or calibrated risk-monitoring baselines.** Correcting Covariate already removes the Inventory domain’s positive mean contrast in the reset-only diagnostic.

I would reject the current qualification argument at Operations Research, Management Science, or NeurIPS. Stop this three-candidate funnel, preserve the negative result, and retain useful implementation components. A future study of adaptation’s profit advantage over robust static control would require a new hypothesis and new evidence. It is not the requested repair-only continuation of C3.

STRATEGIC_VERDICT: KILL_C3_STOP_ALL_3_CANDIDATES
