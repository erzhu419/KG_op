## Decision: terminate Candidate 1 and advance Candidate 3

**Candidate 1 does not survive this strategic qualification review.** The decisive problems extend beyond Gate 1b: the strongest claimed throughput mechanism is driven by a failed-run outlier, most of its showcased pruning concerns analytically impossible proposals, and an independent check contradicts the “zero midpoint artifact” premise.

Certificate C remains useful infrastructure. The current evidence does not establish a distinctive allocation mechanism worth another OR/MS/NeurIPS rescue cycle.

Full review: C1_Qualification_Diagnosis.md. Reproduction script, raw receipts, diagnostic results, and hashes: C1_Qualification_Evidence.zip.

### What I verified

The attached summary is byte-identical to the summary at c0976fff, with SHA-256:

c5681d43e82803cb89e29378988c544b059f3cb31785f6fce9d3f88d1a9f51cb

The optimizer, benchmark, and model sources are unchanged from audited run commit 41e73a86. I independently reproduced all **15 ECPF runs in ServiceNet/Regime B**, matching the published aggregate results exactly, and conducted a separate fixed-sample midpoint diagnostic. I did not independently rerun all 300 original arm runs.

---

## 1. The empirical findings that change the verdict

### 1.1 The “all references are infeasible” premise fails an independent check

For **ServiceNet/Regime A**, the frozen 10,000-scenario evaluation reports the midpoint’s first constraint as

$$
\widehat g_1(0.5\mathbf 1)=+0.00459697.
$$

Its standard error is approximately **0.00760958**. That estimate is only **0.60 standard errors above zero**, yet the scorer declares the midpoint infeasible and replaces its estimated profit of **16.756** with **−66**. This produces the reported ECPF advantage of **+68.56** in that cell. These values are in the [frozen summary and benchmark implementation](https://github.com/erzhu419/KG_op/blob/c0976fffcf5a24461d98ef17868008afd33b312e/Paper3_Research_Program/candidate1_progressive_fidelity/experiments/c1_qual_probe_summary.json).

I checked that exact midpoint using the unchanged simulator, a fresh random stream, and a fixed **10,000,000 scenarios**:

| Quantity | Independent estimate |
| --- | --- |
| Objective | **16.68746967** |
| Constraint 1 | **−0.00262646** |
| Constraint 2 | **−0.14034565** |
| Cheap constraint | **−0.375** |

The exact constraint supports at this point are

$$
G_1\in[-0.23,2.97],\qquad G_2\in[-0.235,0.57].
$$

Even the conservative fixed-sample Hoeffding bound suffices. Assigning error probability $0.005$ to each constraint,

$$
U_j=\bar G_j+(b_j-a_j)
\sqrt{\frac{\log(1/0.005)}{2n}},
$$

gives

$$
U_1=-0.00097942,\qquad U_2=-0.13993132.
$$

Both are negative, giving **simultaneous coverage of at least 99%** by a union bound. A valid empirical-Bernstein calculation also gives negative upper bounds. Neither calculation assumes Gaussian observations. [learningtheory.org](https://www.learningtheory.org/colt2009/papers/012.pdf?utm_source=chatgpt.com)

**The handoff’s population claim that every reference is strictly infeasible is contradicted by strong independent evidence.**

The reported ECPF terminal mean in this cell is **2.56125**. Against the independently estimated feasible midpoint profit, the point comparison becomes

$$
2.56125-16.68747=-14.12622.
$$

Two qualifications matter:

- This is an **evaluation diagnostic**, not a free 10-million-sample operational certificate granted to a baseline under the 40,960 budget.
- It does not establish statistically significant midpoint superiority over ECPF’s uncertain 15-run mean. It does invalidate the claimed exclusion of this trivial-policy artifact and the population interpretation of the reference gate.

The frozen score remains reproducible. Its finite-pool feasibility label is not population truth. Redefining the target as that particular 10,000-scenario pool would change the population-expectation problem stated in the theoretical brief.

### 1.2 The 88.8-candidate headline is dominated by one unsuccessful run

The independently reproduced ServiceNet/Regime B candidate counts, for seeds 0–14, are:

649, 49, 48, 58, 52, 43, 46, 47, 47, 46, 52, 47, 53, 47, 48

| Statistic | Reproduced result |
| --- | --- |
| Mean candidate count | **88.8** |
| Median candidate count | **48** |
| Seed 0 candidate count | **649** |
| Seed 0 certified incumbents | **0** |
| Seed 0 terminal utility | **−66** |
| Seed 0 anytime AUC | **−66** |
| Other 14 runs’ mean candidate count | **48.7857** |

**The run responsible for the apparent throughput breakthrough failed completely.**

Keep seed 0 in every efficacy comparison. The other-14 calculation is solely a diagnostic explaining the mean; it is not permission to discard a failed run.

The successful runs generally evaluated around 49 candidates versus Full-R’s 40—a roughly **22%** increase. They did not typically double useful exploration.

The pooled replication statistic also hides this concentration:

$$
\frac{40960}{88.8}=461.26,
$$

whereas the mean of the actual run-level costs,

$$
\frac1{15}\sum_s\frac{40960}{N_s},
$$

is **791.97**. Candidate-pooled telemetry heavily weights the failed run with 649 candidates. The complete reproduced receipts are included in the evidence bundle.

### 1.3 Most of the showcased Certificate A pruning requires no statistical inference

The same replay gives:

| Certificate A decomposition | Count |
| --- | --- |
| All A prunes | **810** |
| Already infeasible from an exact analytical lower bound | **696** |
| Fraction analytically infeasible | **85.93%** |
| Remaining statistical A prunes | **114** |
| A prunes contributed by failed seed 0 | **635** |

All 696 deterministic exclusions stopped at the first 32-sample rung.

The reason follows directly from the RU observable:

$$
G_j(x,\eta_j,\omega)\ge w_j\eta_j-\tau_j.
$$

Therefore,

$$
w_j\eta_j>\tau_j
$$

establishes infeasibility **before simulating anything**. For the first constraint, this is simply $\eta_1>\tau_1$. The [benchmark source](https://github.com/erzhu419/KG_op/blob/41e73a86123175f40b37b13702806df77d541ec1/Paper3_Research_Program/candidate1_progressive_fidelity/src/benchmarks/stochastic_ops_benchmarks.py) already exposes these bounds.

Every arm should receive the same free analytical prefilter or an equivalent restriction of the auxiliary-threshold domain. The current candidate generator checks the resource constraint but omits this condition. ECPF can consequently spend 32 samples discovering a fact that Full-R spends 1,024 samples rediscovering.

**That comparison overstates statistical pruning value.** No intentional cheating is needed for this to be a serious fairness defect.

The handoff’s central causal interpretation—“when pruning fires at scale, ECPF dominates”—does not survive these receipts. Most apparent throughput comes from a failed run; most showcased pruning comes from analytically impossible proposals.

### 1.4 full_R does not mean “never certified”

In the reproduced cell, **65 of the 410 full_R stops already have certified_feasible=True**.

The [progressive optimizer](https://github.com/erzhu419/KG_op/blob/41e73a86123175f40b37b13702806df77d541ec1/Paper3_Research_Program/candidate1_progressive_fidelity/src/optimizers/ecpf_arms.py) contains a concrete allocation defect:

1. Incumbent pairing stops at 128 samples.
2. Every promotion requires a strictly positive paired mean.
3. That paired mean never changes after the cap.

Thus,

$$
r_{\rm pair}=128,\quad \bar D_{128}\le0
\quad\Longrightarrow\quad
\text{later candidate-only samples cannot enable promotion}.
$$

The candidate can nevertheless continue to 1,024 samples.

I reproduced this state with a minimal deterministic input to the unchanged engine: the candidate consumed **1,024 candidate samples plus 128 incumbent samples**, was certified feasible, was not promoted, and stopped with full_R.

Additional samples may inform the GP or trigger A. They cannot resolve the frozen promotion veto. This is repairable engineering, but it also means the handoff has misdiagnosed some promotion stalls as certification stalls.

---

## 2. Question 1: fixable mechanism bottleneck or fundamental theoretical ceiling?

**There are fixable implementation defects and a genuine local information barrier. There is no demonstrated universal impossibility theorem for distribution-free certification in 30D BO. Nevertheless, Candidate 1 should be killed as the current research candidate.**

### What the positive results actually establish

Under the frozen scoring protocol:

| ECPF comparison | Inventory | ServiceNet |
| --- | --- | --- |
| AUC gain over Certified-Full-R | +7.56 [0.21, 15.37] | +17.36 [8.90, 27.11] |
| Terminal gain over Certified-Full-R | +1.08 [−7.52, 10.36] | +0.73 [−13.09, 17.31] |
| AUC gain over Certified-Fixed | +30.75 [21.74, 39.87] | +41.49 [31.48, 51.16] |

These are positive anytime results under that protocol. They do not establish terminal superiority or isolate the proposed pruning mechanism. The [gate implementation](https://github.com/erzhu419/KG_op/blob/41e73a86123175f40b37b13702806df77d541ec1/Paper3_Research_Program/candidate1_progressive_fidelity/experiments/run_c1_qual_probe.py) introduces another qualification: its terminal “not worse” condition is merely

Python

`terminal_difference["mean"] >= 0.0`

combined with a positive AUC confidence bound.

**A nonnegative point estimate is not a noninferiority test.** The terminal intervals permit substantial losses.

Two comparator choices further weaken the causal interpretation:

- **Certified-Fixed verifies only after spending 75% of the budget.** Its early certified-incumbent AUC is suppressed by construction.
- **Certified-Full-R records incumbent events after completing the full evaluation.** A baseline that still commits 1,024 samples per design but releases valid certificates along the same rung schedule would distinguish earlier reporting from saved-and-reallocated simulation.

An interleaved certified screening baseline, an early-reporting Full-R baseline, and shared analytical prefilters are needed to identify allocation value. I am not asserting those controls would erase every gain; the existing experiment does not resolve their contribution.

### Why this is below the top-venue qualification bar

The current scientific case combines established ingredients without demonstrating a sufficiently distinctive allocation result.

Constrained-system **dormancy** already suspends sampling to avoid unnecessary computation. Finite-budget feasibility allocation is an established research problem. Replication-versus-exploration decisions with heteroscedastic GPs and CRN-aware BO also have direct predecessors. [sciencedirect.com](https://www.sciencedirect.com/science/article/abs/pii/S0377221712006352?utm_source=chatgpt.com)

These papers do not implement your exact combination. They do mean that adding “exact C plus suspension” cannot carry the novelty claim by itself.

The 1,533 naive suboptimality prunes do not establish safely recoverable headroom: they come from different adaptive trajectories and may include erroneous eliminations. Likewise, a 30D input space does not prove a statistical ceiling. Single-candidate testing difficulty depends on gaps, variance, support, error allocation, and replication limits.

### The theoretical brief requires substantive corrections

| Result | Defensible content | Unsupported extension |
| --- | --- | --- |
| **Theorem 1** | Conditional fresh streams, predictable betting, IUT, and valid alpha spending can control run-wide false certification. | “0.0%” observed failures does not imply zero population error. |
| **Theorem 2** | Fixed-$\eta$ RU lifting gives the stated expectation representation and projection equivalence. | It does not make selectively stopped means or $s_\tau^2/\tau$ unbiased. All five arms already use RU coordinates. |
| **Theorem 3** | A conditional per-test stopping bound can describe replication requirements. | It does not prove algorithmic dominance, terminal improvement, or rejection at 32–64 samples. |

The CRN speedup expression also needs correction. For equal marginal variances,

$$
\operatorname{Var}(D_{\rm independent})=2\sigma^2,\qquad
\operatorname{Var}(D_{\rm CRN})=2\sigma^2(1-\rho).
$$

The variance ratio is

$$
\frac{1}{1-\rho},
$$

not $4/(1-\rho)$. Additional cost factors require an explicitly defined comparator and derivation.

Finally, the summary’s zero-failure statistic audits **incumbent trajectories**, whereas Theorem 1 covers every candidate certified by C. These are different events. Both are judged empirically using a finite holdout whose boundary-classification weakness is now demonstrated.

---

## 3. Question 2(i): can tighter CRN, empirical-Bernstein, or Studentized tests rescue B?

### The range/cap obstacle is real

Here is a concrete information bound, independent of the ONS implementation.

Suppose $D\in[-210,210]$. Consider an apparently easy suboptimal candidate:

$$
P_1(D=-5)=1.
$$

An admissible mean-zero null is

$$
P_0(D=-5)=\frac{210}{215},\qquad
P_0(D=210)=\frac5{215}.
$$

Under that null, the probability of observing 128 consecutive values of $-5$ is

$$
\left(\frac{210}{215}\right)^{128}=0.049197933.
$$

The actual first-slot B threshold is **3,660**, so its level is $\delta=1/3660$. If an exact test rejects by 128 with probability $q$ on the deterministic alternative, it must satisfy

$$
0.049197933\,q\le\frac1{3660},
$$

hence

$$
q\le0.00555357.
$$

**Even an optimal randomized test has at most about 0.56% power on this alternative by 128 observations if it must remain valid over the whole bounded class.**

An always-rejecting rule on this constant negative path requires at least **349 observations**. With the current $c=0.75$ factor clamp, even ideal maximum-factor growth requires at least **464**. Later proposal thresholds are more demanding.

This does not prove the actual simulator cannot admit stronger model-specific bounds. It proves that a distribution-free method cannot remove the range penalty merely by changing the test’s name.

### Assessment of the proposed replacements

**Tighter exact CRN envelopes: legitimate, but must remain exact.** A tighter bound must cover every possible scenario for the fixed candidate and comparator. Observed extrema, empirical quantiles, and fitted local Lipschitz constants are not exact support bounds. Clipping paired differences changes the target mean unless the resulting bias is handled.

**Empirical-Bernstein CS: legitimate, but no automatic rescue.** The existing betting approach is already variance adaptive. Waudby-Smith–Ramdas explicitly develops variance-adaptive bounded-mean inference with and without replacement; the brief’s characterization of that literature as essentially fixed-population sampling is incorrect. [arxiv.org](https://arxiv.org/abs/2010.09686?utm_source=chatgpt.com)

Switching between several tests after seeing which crosses first also needs a valid mixture or error allocation.

**Sequential-$t$, Studentized, or scale-invariant methods: no assumption-free substitution.** Wang–Ramdas’ exact setting concerns Gaussian means with unknown variance. Shared randomness does not make your skewed, capped, rare-shock paired differences Gaussian or conditionally symmetric. [arxiv.org](https://arxiv.org/abs/2310.03722?utm_source=chatgpt.com)

Pérez-Ortiz and colleagues’ constructions likewise have model and invariance conditions, with filtration details relevant to optional composition. They are not distribution-free permission to discard the support envelope. [ris.utwente.nl](https://ris.utwente.nl/ws/portalfiles/portal/484552585/Heide_AOS2394.pdf?utm_source=chatgpt.com#page=1)

**Separate pruning and feasibility alpha: mathematically permissible.** Increasing alpha_prune can leave C’s soundness intact, but weakens the elimination guarantee. GP-based pruning can also coexist with valid C, provided it is described as heuristic allocation rather than an exact A/B certificate.

**Direct answer:** tighter exact tests may help particular candidate pairs. The proposed substitutions do not currently identify a principled mechanism that defeats the demonstrated range/cap obstacle or restores a top-venue contribution.

---

## 4. Question 2(ii): does futility preserve C, and does it preserve safe elimination?

### Yes: C can remain exact

Fix each proposed design—including its RU thresholds—before observing its fresh stream. Allocate its feasibility level predictably, with

$$
\sum_t\delta_{t,C}\le0.05.
$$

Keep the valid one-sided processes and certify only when every constraint test has crossed its assigned threshold.

For any truly infeasible candidate, at least one true null must be rejected before C can certify it. The conditional IUT argument bounds that candidate’s error by $\delta_{t,C}$; summing across candidates gives

$$
\Pr(\text{any false feasibility certification during the run})\le0.05.
$$

Observed-data futility, GP-based suspension, and budget reallocation can coexist with this guarantee.

However, **“futility can only reduce false certification” is incomplete for the whole optimizer**. Reinvesting saved samples creates additional or different candidates. The new run’s error event need not be a subset of the original run’s error event. The alpha ledger preserves the bound.

Do not retrospectively enlarge alpha after observing wealth, refund alpha automatically when a candidate is abandoned, or restart tests for free. Changing $\eta$ after examining its stream likewise requires a valid new testing construction.

### No: heuristic futility does not retain the original elimination interpretation

Theorem 1(3) protects desirable contenders eliminated by **A or B**. It does not protect candidates retired because

$$
\widehat g_j>0
$$

at 256 or 512 samples.

A truly feasible, superior candidate can satisfy that empirical condition. Near $g_j=0$, a strong uniform finite-horizon retention guarantee requires separation assumptions or substantially more sampling.

Use distinct statuses:

| Status | What it establishes |
| --- | --- |
| CERTIFIED_INFEASIBLE | Valid A rejection |
| CERTIFIED_SUBOPTIMAL | Valid B rejection |
| RETIRED_FOR_ALLOCATION | A resource decision; no inferential conclusion about desirability |

Calling the third status “safe elimination” would be an overclaim.

### Two precise futility rules are defensible engineering

**1. Frozen-comparison retirement.**

Once

$$
r_{\rm pair}=128,\qquad\bar D_{128}\le0,
$$

the existing promotion rule cannot promote later under the fixed incumbent. Retirement then preserves that candidate’s eventual promotion decision under the old rule.

It changes information available to the GP and therefore can change future search. It does not prove true suboptimality.

**2. Deterministic certificate-reachability retirement.**

For a C process with support $[L_j,U_j]$, $L_j<0<U_j$, and clamp $c$, each future observation can multiply wealth by at most

$$
q_j=1+c\frac{-L_j}{U_j}.
$$

If the constraint has not already crossed its threshold and

$$
\log M_{j,r}+(R-r)\log q_j
<
\log(1/\delta_{t,C}),
$$

then **no possible continuation can make that test certify by $R$**.

This is an exact statement about the existing test and horizon. It uses current wealth while separately checking whether the running maximum already crossed. It still does not establish population infeasibility.

These rules are mathematically cleaner than treating a positive empirical constraint as proof of futility. Neither supplies a new research principle; more aggressive predictive conditional-power rules remain heuristic unless their predictive assumptions and error claim are proved.

### The promised 120–200 candidates is unsupported

At $C_{\rm tot}=40,960$:

| Target throughput | Maximum average charged cost per candidate |
| --- | --- |
| 120 candidates | 341.33 |
| 160 candidates | 256 |
| 200 candidates | 204.8 |

Stopping every candidate at 512 permits at most 80 candidates before pairing. A pattern of 256 candidate samples plus 128 incumbent samples costs 384 and supports only about 106.7 candidates.

The actual result depends on how many candidates stop earlier, how much pairing remains, and which valuable contenders are sacrificed. Candidate count is not a success criterion: **the 649-candidate failed run demonstrates why.**

**Direct answer:** exact C plus heuristic futility is valid with the appropriate theorem scope. It is neither “unassailable” nor a sufficient rescue of this paper.

---

## 5. Question 2(iii): should Gate 1b require beating uncertified Full-R?

**An exact-safety method need not dominate every uncertified method on early utility.** Equal-safety competitors should be the primary efficacy comparisons. Uncertified Full-R can remain a transparent risk–utility contrast.

But three restrictions are essential.

**First, the uncertified arm is not cheating merely because it is uncertified.** It is an explicitly labeled method with a different error exposure. Its failures should be reported accurately.

**Second, the current AUC already penalizes infeasibility.** The scorer uses the held-out objective for a feasible incumbent and **−66 otherwise**, including abstention. “Switch to safety-penalized AUC” therefore offers no remedy unless you actually change the loss function. Choosing a harsher penalty after observing results would be outcome-driven metric selection.

**Third, a prospective comparator revision cannot turn v1 into a pass.** The frozen gate failed. Removing mandatory dominance over uncertified Full-R in a future protocol would still leave:

- The contradicted midpoint premise.
- The deterministic-prefilter advantage.
- The failed-run throughput artifact.
- Certificate-reporting and verification-timing confounds.
- No established terminal superiority.
- No demonstrated distinctive allocation contribution.

Gate 1b is therefore **not the decisive reason to kill C1**.

---

## 6. Final strategic disposition

I would preserve the exact-C implementation, fresh-stream design, budget accounting, deterministic replay, and corrected negative findings. Those are reusable assets.

I would **not launch another c1_qual_v2 rescue cycle under the current thesis**. Such a cycle would need to repair analytical prefiltering, incumbent replacement, certificate reporting, verification timing, population-feasibility evaluation, noninferiority testing, and contribution attribution together. Adding established dormancy or predictive futility afterward would begin a substantially new mechanism search.

There is no proven universal ceiling preventing future certification-aware BO from working. The evidence does establish that this candidate’s principal empirical explanations and artifact-exclusion claims have failed adversarial scrutiny. In the stated sequential funnel, that is sufficient to stop investing in C1 and advance C3 under its own qualification protocol.

STRATEGIC_VERDICT: KILL_C1_ADVANCE_C3

C1_Qualification_Diagnosis.md文档打开文件
