# Verdict: needs_targeted_fix — do not launch confirmation on 8b4e8b00

**Option C remains worth pursuing, but this snapshot is not ready for the ≤60 core-hour confirmation campaign.** I found **three independent P0 defects in the new Clarke–Stellato calibration/execution pipeline**, plus six P1 groups that must be closed before freezing confirmation.

The central mathematical construction in Theorem 2(b) is sound, subject to specific qualifications. The discovery-floor inequalities in Theorem 4 are also sound for a **fixed solver trajectory**. However:

- The current CS stopping rule is invalid at threshold ties.
- Calibration and deployment do not use the same causal trajectory-to-score map.
- The online code can report certification before the triggering incumbent existed, then use a later incumbent to assess that earlier certificate.
- The “three-regime partition” and “shattering Theorem 4” claims are not justified.
- The strongest MMCN evidence currently supports **coordinate localization with an empirical-Bayes scorer**. It does not yet establish an important incremental contribution from the LR row.

These findings concern the **new Study 2 code and protocol**. They require no changes to the sealed Study 1 or Round-9 results.

## Evidence and scope

I checked the three attachments against the Git blobs at [8b4e8b00b3b3f1e57acff188e904f8461fafa9f1](https://github.com/erzhu419/KG_op/tree/8b4e8b00b3b3f1e57acff188e904f8461fafa9f1/Bidirectional_Meta_Pruner): **all three match byte for byte**. I inspected the relevant baseline, benchmark, localization, development-runner, and test code.

The two JSON files contain aggregate development results, not the underlying per-instance trajectories. Across their **345 arm × split × checkpoint cells**, the reported proportions and delivery identities are internally consistent. That does **not** establish that the event timestamps or certificate labels used to produce them are correct.

The audit included a solver-free fault-injection test of the callback/reporting functions. **No scientific solver experiment or cluster campaign was run.**

All source locations below are relative to Bidirectional_Meta_Pruner/ at that fixed commit.

---

# 1. Theory audit

## 1.1 Theorem 2(b): accept the algebra; narrow the claims and align the exported domain

Let

$$
Q_C(y)=\prod_{j=1}^{d_b}p_j(C)^{y_j}(1-p_j(C))^{1-y_j},
\qquad
\widehat y_j=\mathbf 1\{p_j\ge 1/2\}.
$$

For $0<p_j<1$,

$$
\log\frac{Q_C(\widehat y)}{Q_C(y)}
=
\sum_j
\left|\log\frac{p_j}{1-p_j}\right|
|y_j-\widehat y_j|.
$$

Thus your score is exactly the log-likelihood ratio under a **product-Bernoulli surrogate**. It does not require the true binary coordinates to be independent.

Because $\widehat y_j\in\{0,1\}$, each absolute-value term is affine on $y_j\in[0,1]$. The single-row representation is therefore correct.

### Hypotheses and edge cases that must appear explicitly

| Issue | Correct statement |
| --- | --- |
| $p_j=0$ or $1$ | Excluded mathematically, or handled by a frozen clipping rule used identically in scoring, calibration, and export. Your code clips at PROB_CLAMP = 1e-3. |
| $p_j=1/2$ | $w_j=0$; either binary value has zero contribution. The convention for $\widehat y_j$ does not change the score. |
| $\tau=0$ | Positive-weight coordinates are fixed; zero-weight coordinates remain free. The binary count is $2^{\#\{j:w_j=0\}}$. |
| $\tau=+\infty$ | Return the full cube and cardinality $2^{d_b}$; do not evaluate $0\cdot\infty$. |
| Nonemptiness | The score sublevel set contains $\widehat y$. Its intersection with an arbitrary original MILP feasible set need not be nonempty. Complete outsourcing recourse supplies that additional property for these particular families. |
| Conformal validity | The predictor, clipping, block scales, geometry choice, and witness procedure must be frozen before calibration. Task-level exchangeability remains necessary for the statistical guarantee. |
| Joint coordinate/LR localization | Calibrate the **joint score on one common witness**. Intersecting two independently calibrated 95% regions would not automatically retain 95% coverage. The current joint max-score approach is the appropriate construction. |

### The floating-point padding must be included in the mathematical object being counted

The exported row permits

$$
S_{\mathrm{LR}}(C,y)\le \tau_{\mathrm{eff}},
\qquad
\tau_{\mathrm{eff}}=\tau+\varepsilon_{\mathrm{fp}}.
$$

Consequently, the valid implied-fixing condition is

$$
w_j>\tau_{\mathrm{eff}}
\quad\Longrightarrow\quad
y_j=\widehat y_j.
$$

The implementation already uses this padded condition for fixing. However, its cardinality diagnostic uses the **unpadded** threshold:

- src/stalactite/mcnf_localization.py:775–783: threshold/export/fixing;
- src/stalactite/mcnf_localization.py:835: cardinality call.

**Minimal fix:** use the same effective threshold in the exported row, implied-fixing test, and cardinality diagnostic. Distinguish an exact-arithmetic theorem from its floating-point implementation; 150 successful brute-force tests are useful regression evidence, not a proof of universal numerical safety.

### The Chernoff bound is valid; it is not an exact cardinality

For every $\lambda\ge0$,

$$
|R_{\mathrm{LR}}|
\le
e^{\lambda\tau_{\mathrm{eff}}}
\prod_j(1+e^{-\lambda w_j}).
$$

This follows by summing an exponential upper bound over the binary cube. It does not use a distributional assumption about the actual optimizer.

But:

1. An optimized Chernoff bound need not equal the true count. For $d_b=2$, $w_1=w_2=1$, and $\tau=1$, the true count is $3$, while the optimized bound is $4$.
2. Your numerical routine searches only $\lambda\in[0,20]$, at mcnf_localization.py:699. That produces a **selected-$\lambda$ upper bound**, not necessarily the infimum over $[0,\infty)$.
3. Flooring a floating-point approximation is unsafe without an outward-error guarantee.
4. The reported 28.85 is a mean of computed $\log_2$-cardinality **upper bounds**. It is not a measurement of the exact realized $\log_2|R|$.
5. A smaller binary count does not, by itself, imply a proportional reduction in branch-and-bound time.

**Recommended theorem title:**

> **Single-row log-odds localization and a deterministic Chernoff cardinality upper bound.**

The contribution lies in its calibrated use and integration with the certificate argument. Weighted local-branching geometry itself has an established literature, so it cannot carry the novelty claim alone. [Springer Nature Link](https://link.springer.com/article/10.1007/s10732-022-09496-2?utm_source=chatgpt.com)

---

## 1.2 Theorem 4: the discovery floor is correct, but “shattering” it is mathematically wrong

For a fixed solver, initialization policy, training information, and randomization law, define

$$
T^\star=\inf\{t:g(t)\le\epsilon\},
\qquad
g(t)=\frac{U(t)-z^\star}{z^\star},
\qquad
0<z^\star<\infty.
$$

Then

$$
g(\widehat\tau)\le\epsilon
\quad\Longrightarrow\quad
\widehat\tau\ge T^\star.
$$

This implication follows from the definition of first discovery. Monotonicity and right-continuity are useful for interpreting the threshold crossing and its attainment, but are stronger than what this one-way implication needs.

For a finite-budget implementation, I recommend stating the error contract as

$$
\Pr\{\widehat\tau<\infty,\ g(\widehat\tau)>\epsilon
\mid\mathcal H_{\mathrm{trn}}\}\le\alpha,
$$

where $\widehat\tau=\infty$ means **abstention**, not a finite-time delivery. This avoids an undefined $g(\infty)$ and does not confuse validity with delivery probability.

The tail argument is correct:

$$
\Pr\{\widehat\tau>t\mid\mathcal H_{\mathrm{trn}}\}
\ge
\left[
\Pr\{T^\star>t\mid\mathcal H_{\mathrm{trn}}\}-\alpha
\right]_+.
$$

For the actual capped service, its directly relevant form is

$$
\boxed{
\mathbb E[\min(\widehat\tau,B)\mid\mathcal H_{\mathrm{trn}}]
\ge
\int_0^B
\left[
\Pr\{T^\star>t\mid\mathcal H_{\mathrm{trn}}\}-\alpha
\right]_+dt.
}
$$

### What this theorem does not establish

Localization changes the incumbent trajectory. Therefore, it does not violate this theorem. Its certificate time remains bounded by **its own** discovery time.

Replace every “breaks/shatters Theorem 4’s floor” statement in preregistration §2.2, §3.2, and H_III_2 with:

> Localization changes the primal search trajectory and may discover target-quality solutions earlier than the specified full-domain baselines.

Also, comparing mean localized discovery time with mean CS discovery time does not prove a lower bound against **every** risk-$\alpha$ stopping rule. Such a claim would require comparison with the risk-adjusted integral above, for the specified full-domain trajectory.

This is a useful methodological distinction between changing search and changing stopping. **It is not a solver-independent complexity separation.**

---

## 1.3 P0-1: the CS non-strict threshold fails on discrete ties

**Source:** [src/baselines/conformal_early_stopping.py](https://github.com/erzhu419/KG_op/blob/8b4e8b00b3b3f1e57acff188e904f8461fafa9f1/Bidirectional_Meta_Pruner/src/baselines/conformal_early_stopping.py), especially :484–508 and :649.

Calibration uses the rolling minimum through the first conservatively good timestamp, then deployment uses:

Python

`if g_hat <= kappa + 1e-12:`

This is not tie-safe.

### Explicit counterexample

Let every task in the population be identical, so exchangeability holds trivially:

$$
z^\star=L_{\mathrm{ref}}=100,\qquad \epsilon=.02.
$$

| Time | $U(t)$ | $L(t)$ | True relative gap | Predicted gap |
| --- | --- | --- | --- | --- |
| $0$ | 110 | 90 | 10% | .01 |
| $1$ | 101 | 90 | 1% | .01 |
| $2$ | 100 | 100 | 0% | 0 |

Use right-continuous, piecewise-constant trajectories. The prediction lies within the algorithmic-gap envelope and converges to zero.

Every calibration score is $Z_i=.01$. With $c=60$,

$$
n=\lceil61(0.95)\rceil=58,
\qquad
\kappa=Z_{(3)}=.01.
$$

The implemented rule stops at $t=0$, producing a false certificate with probability **one**.

Right-continuity does not repair the plateau.

I also checked the cited CS paper itself: the proof of Theorem 4.1 uses a non-strict inverse equivalence that fails on such plateaus and treats a supremum as an attained admissible threshold. Consequently, citing that theorem verbatim does not resolve this implementation boundary. This criticism is specifically about the stated threshold/tie handling, not a claim that the paper’s empirical findings are false. [arxiv.org](https://arxiv.org/html/2602.01476v2?utm_source=chatgpt.com)

### Required repair

Python

`if kappa > 0.0 and math.isfinite(g_hat) and g_hat < kappa:
    ...`

Use **strict crossing**, with no positive tolerance that enlarges the stopping region. Define $\kappa=0$ as statistical stopping disabled; deterministic global-gap stopping remains available.

### Conservative-reference proof after that repair

Require

$$
0<L_{\mathrm{ref},i}\le z_i^\star.
$$

Let $T_i^\star$ be ideal discovery and $T_i^{\mathrm{cons}}$ conservative discovery. Then

$$
T_i^{\mathrm{cons}}\ge T_i^\star.
$$

For the same frozen causal prediction process,

$$
Z_i^{\mathrm{cons}}
=
\inf_{s\le T_i^{\mathrm{cons}}}\widehat g_i(s)
\le
\inf_{s\le T_i^\star}\widehat g_i(s)
=
Z_i^\star.
$$

Set $Z_i^{\mathrm{cons}}=0$ if conservative discovery fails within the fixed horizon. Order-statistic monotonicity gives

$$
\kappa_{\mathrm{cons}}\le\kappa_\star.
$$

Under exchangeability of the ideal augmented task trajectories,

$$
\Pr\{Z_{\mathrm{new}}^\star\ge\kappa_\star
\mid\mathcal H_{\mathrm{trn}}\}
\ge \frac{58}{61}.
$$

On this event, every observation before true discovery satisfies

$$
\widehat g_{\mathrm{new}}(t)
\ge Z_{\mathrm{new}}^\star
\ge\kappa_\star
\ge\kappa_{\mathrm{cons}},
$$

so strict crossing cannot occur prematurely.

That is the corrected proof. It permits abstention. It does not promise that 150-second calibration produces positive $\kappa$, or that the error rate **conditional on issuance** is at most 5%.

Describe the implementation as a **tie-safe, conservative-reference, relative-gap adaptation of Clarke–Stellato**.

---

## 1.4 The three-regime taxonomy must become a set of hypotheses

The proposed taxonomy is not an exhaustive partition and does not imply the stated winners.

### The Regime I condition is insufficient

Write

$$
g_U=\frac{U-z^\star}{z^\star},
\qquad
g_L=\frac{z^\star-L}{z^\star}.
$$

A deterministic $r$-certificate requires

$$
U\le(1+r)L
\iff
g_U\le r-(1+r)g_L.
$$

Even a perfect incumbent requires

$$
g_L\le \frac{r}{1+r}.
$$

For $r=.02$, $U=z^\star$, $L=.98z^\star$, the certificate gap is $2.0408\%$, not $2\%$. Thus “post-root LP gap ≤2%, therefore retrieval certifies” is false without the incumbent margin and timely availability of the bounds.

### The Regime II/III distinction is not established by the current descriptors

- Per-arc classification accuracy is not joint conditional entropy.
- High marginal uncertainty can coexist with strong aggregate structure.
- A loose-relaxation family with slow discovery and no predictable backbone fits neither stated category.
- “Slow” and “moderate” are not quantitatively defined.
- The MMCN full-domain discovery means, approximately 5–7 seconds, do not show discovery stalling at the 30-second deadline.
- Theorem 2(b) gives an upper bound on a particular region’s size; it does not prove an unavoidable dimensional curse for every localization method.

**Use “three operational profiles and preregistered crossover hypotheses.”** Keep the empirical map; remove the claim that two elementary results mathematically partition recurring MILPs.

---

# 2. Execution defects that invalidate confirmation on the present code

## 2.1 P0-2: calibration and deployment use different score-generating procedures

A frozen neural network is not sufficient. The **whole trajectory-to-score procedure** must match.

Concrete differences include:

| Component | Calibration | Deployment |
| --- | --- | --- |
| Cold feature extraction | Precedes the trace clock | Included in the CS time offset |
| Warm preprocessing | Trace includes NN overhead, omits feature overhead | Includes both |
| Predictor monitoring | Offline replay of an unmonitored trace | Live recurrent inference during solver callbacks |
| Missed grid timestamps | Uses historical state available at each timestamp | Backfills with newly received state |

Locations:

- experiments/run_optionc_mmcn_dev_micro.py:158–160;
- same file :236–243, :601, :620;
- conformal_early_stopping.py:96–106, :625–626, :664–675.

Because elapsed time is an explicit covariate, these are substantive changes in the scoring map.

**Required repair:** use one shared causal recorder/encoder. After fitting the predictor, collect calibration trajectories with the same frozen monitored procedure, with statistical interruption disabled but its observations, timing, and decision logic retained. Alternatively, give a precise common solver-progress clock and justify why calibration and deployment implement the same process; maintain actual wall time separately for performance and budgets.

Longer calibration traces alone do not close this defect.

---

## 2.2 P0-3: backdated certification and final-incumbent substitution

### Backdating

At conformal_early_stopping.py:664–670, the callback incorporates the newly received incumbent and bound. At :672–675, it uses those values to fill all missed earlier grid points. At :645/:651, it records that earlier grid timestamp as certification time.

A solver-free test of the extracted function used:

- 4 seconds of preprocessing;
- first callback 2 seconds after solver start;
- first incumbent $U=120$, bound $L=100$;
- $\kappa=.11$, predicted gap $.10$, so no tie is involved.

It returned:

纯文本

`stop_time_sec: 0.0
total_wall_sec: 7.0
incumbent_events: [(6.0, 120.0)]`

**A certificate is recorded six seconds before the triggering incumbent exists.**

### Substitution of a later solution

The development runners then pass res_cs["u_final"] into the earlier stopping-time snapshot:

- [run_optionc_mmcn_dev_micro.py](https://github.com/erzhu419/KG_op/blob/8b4e8b00b3b3f1e57acff188e904f8461fafa9f1/Bidirectional_Meta_Pruner/experiments/run_optionc_mmcn_dev_micro.py): :504–506, :605, :624;
- [run_optionc_study2_dev_micro.py](https://github.com/erzhu419/KG_op/blob/8b4e8b00b3b3f1e57acff188e904f8461fafa9f1/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_dev_micro.py): :544–546, :658, :689.

In the same mock, allowing the solver to return a later $U_{\mathrm{final}}=100$ made the 3-second snapshot report a correct certified solution—even though no incumbent had arrived by then.

This can affect both reported speed and false-certificate counts. The aggregate JSONs cannot quantify how frequently it occurred.

### Required repair

Freeze an immutable certificate receipt containing at least

$$
(\text{actual decision time},\ \text{incumbent identity/vector},\
U,\ L,\ \text{bound scope},\ \text{certificate type}).
$$

The decision timestamp must follow the computation needed to issue the certificate. Later improvements cannot modify an earlier receipt. A post-deadline return cannot create a pre-deadline delivery.

If a service permits multiple successive certificates, keep all receipts and distinguish:

- quality of the latest delivered solution;
- whether **any false certificate was previously issued**.

A later improvement cannot erase an earlier error.

---

## 2.3 P1-1: close the remaining clock and solver-tolerance asymmetries

### Some actual work is outside the advertised budget

Examples:

- Model construction precedes the timer in conformal_early_stopping.py:123–142 and :566–592.
- The localized MMCN arm solves an additional restricted LP at run_optionc_mmcn_dev_micro.py:639–643; the charged overhead at :637/:648 excludes it.
- LP completion calls lack a shared residual deadline.
- max(0.01, remaining_time) permits additional execution after preprocessing has already exhausted the budget.

Use an absolute deadline starting before the first online operation. Pass residual time to every LP/MIP service, and refuse new work when no budget remains. Move purely diagnostic LP solves after the service if they are genuinely unused by the algorithm, and charge them separately to total experimental cost.

### Full-domain HiGHS stopping tolerances use the wrong denominator

Your global certificate predicate is

$$
\frac{U-L}{L}\le .02,
$$

but the full-domain solver receives mip_rel_gap=.02. HiGHS defines this option using $|U-L|/|U|$. [HiGHS Documentation](https://ergo-code.github.io/HiGHS/dev/options/definitions/?utm_source=chatgpt.com)

Therefore, it can terminate normally before satisfying your certificate predicate.

Use

$$
\boxed{
\texttt{mip\_rel\_gap}
\le
\frac{.02}{1.02}
=
0.019607843137\ldots
}
$$

with a small, explicitly documented numerical margin, and retain the independent certificate check.

Locations include:

- run_optionc_mmcn_dev_micro.py:560/:572;
- conformal_early_stopping.py:573.

The localized tolerance

$$
1-\frac{1.01}{1.02}=0.009803921568\ldots
$$

has a different, valid composition argument. Do not replace every tolerance indiscriminately.

---

# 3. Fairness and hostile-referee audit of Studies 2A and 2B

## 3.1 P1-2: freeze one quality endpoint and separate reference uncertainty from truth

Preregistration §4.3 currently gives conflicting definitions: primary $Y$ supposedly requires correct 2% quality, while penalizing false certificates is described as a secondary $Y_{\mathrm{pen}}$.

The current summaries use raw capped certification times. For example, MCNF CS-EarlyStop-WarmNN reports:

$$
\overline T_{\mathrm{cert}}=18.6146\text{ s},
\quad
23/24\text{ claims},
\quad
22/24\text{ good claims},
\quad
1/24\text{ false claim}.
$$

The 18.6146-second mean is not already a false-certificate-penalized endpoint.

Also, $U_{\mathrm{ref}}$ is an upper bound, not necessarily the optimum.

### Recommended frozen definition

For each task, require

$$
0<L_{\mathrm{ref}}\le z^\star\le U_{\mathrm{ref}}.
$$

For the solution $u_\tau$ actually delivered at the audited receipt, define

$$
\underline g(u_\tau)
=
\max\{0,u_\tau/U_{\mathrm{ref}}-1\},
\qquad
\overline g(u_\tau)
=
u_\tau/L_{\mathrm{ref}}-1.
$$

Classify it as:

$$
\begin{aligned}
\mathrm{GOOD}:&\quad \overline g(u_\tau)\le .02,\\
\mathrm{BAD}:&\quad \underline g(u_\tau)>.02,\\
\mathrm{AMBIGUOUS}:&\quad
\underline g(u_\tau)\le .02<\overline g(u_\tau).
\end{aligned}
$$

For the first issued delivery/claim, freeze

$$
\boxed{
Y_{\mathrm{primary}}=
\begin{cases}
\tau,&\tau\le30\text{ and GOOD},\\
30,&\text{otherwise}.
\end{cases}
}
$$

Report raw claim time and an optimistic sensitivity endpoint that penalizes only definite BAD separately.

For the uncalibrated LP heuristic, call its restricted-gap termination an **uncalibrated claim**, and evaluate delivered quality using the same rule. Do not award it a formal global guarantee; do not exclude it from empirical quality comparisons merely because it lacks one.

Report both bounds on the true false-certificate count:

$$
N_{\mathrm{BAD}}
\le
N_{\mathrm{true\ false}}
\le
N_{\mathrm{BAD}}+N_{\mathrm{AMBIGUOUS}}.
$$

The MMCN aggregate JSON currently omits the corresponding $L_{\mathrm{ref}}$-based summaries, although the underlying metric function computes them.

Discovery times likewise satisfy

$$
T_{\mathrm{disc}}^{U_{\mathrm{ref}}}
\le
T_{\mathrm{disc}}^{z^\star}
\le
T_{\mathrm{disc}}^{L_{\mathrm{ref}}}.
$$

A particularly defensible separation would be

$$
T_{\mathrm{loc}}^{L_{\mathrm{ref}}}
<
T_{\mathrm{full}}^{U_{\mathrm{ref}}},
$$

which compares a conservative localized discovery time with an optimistic full-domain one.

---

## 3.2 B₀ protects an incumbent outcome, not arbitrary OOD statistical validity

The guard $L_R>U_{B_0}$ detects a useful contradiction. Its failure to trigger proves neither retention nor OOD coverage.

Consider

$$
z^\star=100,\quad U_{B_0}=105,\quad L_{B_0}=90,\quad
L_R=103,\quad U_R=104.
$$

The guard does not trigger because $103\le105$. Yet

$$
\frac{104-103}{104}=0.009615\ldots
<
0.00980392\ldots,
$$

so the localized restricted-gap criterion passes while the true gap is 4%.

The B₀ incumbent floor still holds: $104\le105$.

Your own MCNF development JSON contains this distinction empirically:

纯文本

`test_ood_dem / Agg-LR-Loc+B0 / B30:
    cert_rate       = 4/12
    deliv_2pct_uref  = 3/12
    false_cert_uref  = 1/12
    false_cert_lref  = 1/12`

Therefore:

- Keep the pathwise baseline-performance protection.
- Report OOD error observations for **both** CS and localization.
- Do not present CS’s OOD failures as violations of its ID theorem.
- Do not present B₀’s absence of observed MMCN errors as a distribution-free OOD theorem.
- Apply guards at actual issuance time; a final bound cannot retroactively suppress earlier certificates. The present final-bound branch at MMCN :687–691 needs this correction.

### Freeze the executable OOD definitions

There is a documentation mismatch in the dense-network generator. Its docstring describes different shock magnitudes from its executable values.

The actual settings in optionc_loose_lp_families.py are:

| Family/shift | Executable definition |
| --- | --- |
| Dense demand | Spatial demand multipliers $1.50/0.65$, lognormal scale .36 |
| Dense cost | Fixed-charge multipliers $1.55/0.65$ |
| MMCN surge | Low-demand corridors ×2.40, high-demand corridors ×0.70, lognormal scale .28 |
| MMCN cost | Direct-lane fixed charges ×0.60 |

Capacity normalization and the recomputed outsourcing penalty are also part of the generated instance distribution. Describe these as the actual compound shifts; do not attribute outcomes to a single changed economic primitive unless that primitive is truly isolated.

---

## 3.3 P1-3: the current arm set does not identify the LR contribution

### The reported Coord-Loc performance is empirical-Bayes, not pure Equiv

The MMCN development result

$$
T_{\mathrm{cert}}=5.464338\text{ s}
$$

belongs to the EB-backed coordinate scorer.

The pure-equivariant model has calibration diagnostics—93.80% OOF accuracy and about 68.2 fixed coordinates—but no corresponding online development arm. The saved bundle at run_optionc_mmcn_dev_micro.py:426–435 contains the main model, not a separate deployed pure-equivariant model.

Adding Coord-Loc (Equiv) to confirmation is appropriate. Assigning the existing 5.46-second result to it is not.

Furthermore, comparing

- Coord-Loc-Equiv, and
- Coord+LR-Loc-EB

changes **both predictor and geometry**.

The indispensable matched control is:

$$
\boxed{\texttt{Coord-Loc-EB}}
$$

against Coord+LR-Loc-EB.

The development contrast is small:

$$
5.464338-5.382778=0.081561\text{ s},
$$

approximately **1.49%**, and their mean LP lifts are numerically identical. This does not prove that LR is useless; it does show that the large headline improvement cannot presently be attributed to the LR row.

**Budget-neutral recommendation:** replace the confirmation LR-only arm with Coord-Loc-EB; retain LR-only as a development diagnostic. If you need a confirmatory standalone-LR claim, retain it only after explicitly funding the extra arm.

A further qualification: zero arc IDs and a shared MLP establish an architectural property, not automatically end-to-end permutation equivariance. mcnf_localization.py:74–79 uses a solver-selected LP optimum, which can depend on row/column ordering under degeneracy. Either qualify the equivariance claim conditional on the supplied LP features, or establish an equivariant solution-selection convention.

---

## 3.4 Yes: a stronger single-instance LP heuristic is needed

Naive-LPZero is already competitive:

$$
T_{\mathrm{cert}}^{\mathrm{raw}}=4.8129\text{ s}
<
5.3828\text{ s}
$$

for joint localization.

Its 13/24 reference-witness retention does **not** mean it loses every near-optimal solution on the other 11 instances. Multiple optima and near-optima make that inference invalid.

Its one observed ID false certificate also does not establish that its population error exceeds 5%.

A referee asking about $y_j^{LP}\le .05$ would have a legitimate point because your learned model explicitly uses LP values and LP-derived features.

### Bounded repair

On the existing development data only, examine a small fixed set such as

$$
\theta\in\{10^{-4},.01,.05,.10\},
\qquad
y_j^{LP}\le\theta\Rightarrow y_j=0.
$$

Select one frozen LP-Heuristic policy using quality-penalized performance, then confirm it. It may replace Naive-LPZero rather than enlarging the entire campaign.

Reduced-cost fixing is another credible candidate. Under a valid LP dual certificate, a lower-bound binary variable with reduced cost $\bar c_j\ge0$ can be excluded from improving solutions when

$$
L_{LP}+\bar c_j>U_{\mathrm{inc}}.
$$

That is a different, deterministic justification from thresholding a small LP value. Handle upper-bound variables and numerical tolerances correctly if you implement it.

The requirement is **one serious, frozen, zero-archive LP-based control**, not an unlimited heuristic tournament.

---

## 3.5 Warm-start fairness: cold already exists; LP/model warm starts deserve a bounded check

“Zero-NN cold warm-start” is already represented by CS-EarlyStop-Cold; another identically configured arm adds nothing.

An LP-rounded or same-predictor warm start is more important. It tests whether localization wins because it improves the primal proposal, rather than because restricting the domain adds value.

A bounded development comparison can select among:

- the current 3-NN completion;
- LP rounding plus metered completion;
- the localization predictor’s binary proposal plus metered completion.

Freeze one strong warm policy before confirmation. If it replaces WarmNN, rename the arm and update the hypotheses. **Recalibrate CS for that actual warm-start policy**; its threshold cannot be inherited from a different trajectory generator.

### A 150-second cap does not guarantee positive $\kappa$

Delete the promise in preregistration §4.1 that the longer cap ensures 60/60 completed discoveries and $\kappa_{\mathrm{warm}}>0$.

With $c=60$, $\kappa$ is the third smallest score. Three unresolved calibration discoveries force $\kappa=0$. Even complete discoveries can yield zero scores.

Freeze the 150-second cap, retain all zero scores, and allow deterministic-only fallback. Do not replace difficult seeds or extend individual traces until the desired positive threshold appears.

---

# 4. Statistical protocol and compute admission

## 4.1 P1-4: freeze margins, IUT components, and one study-wide Holm family

A “25% speedup” needs an exact estimand. I recommend **25% reduction in mean capped time**.

For target $t$, average over the four realized archives:

$$
\overline Y_{t,a}=\frac14\sum_{r=1}^{4}Y_{t,r,a}.
$$

For a 25% reduction against baseline $b$, test

$$
D_{t,a:b}=.75\,\overline Y_{t,b}-\overline Y_{t,a},
\qquad
H_0:\mathbb E[D_{t,a:b}]\le0.
$$

Use .85 for the 15% claim.

Testing merely $\mathbb E[Y_a-Y_b]<0$ and then observing a point estimate above 25% does not confirm the 25% margin.

For each IUT, use the maximum of the required component $p$-values. For H_III_2, explicitly specify:

- both CS comparators;
- certification-time margin;
- both discovery-time comparisons;
- whether discovery requires strict superiority or a positive percentage margin.

### Multiplicity

Use **one Holm adjustment across the four IUT $p$-values**:

$$
H_{\mathrm{III},1},\ H_{\mathrm{III},2},\
H_{\mathrm{III},3},\ H_{\mathrm{II},1}.
$$

Separate III-family Holm at .05 and II-family testing at .05 does not give whole-study FWER .05.

For each single-family contrast, there are 48 paired target differences. An ordinary paired $t$-analysis has 47 degrees of freedom; “paired Welch–Satterthwaite” needs an explicit different variance construction to justify that label. With heavy 30-second censoring, present the $t$-based inference as an approximation and prespecify a target-level resampling sensitivity analysis.

### Do not treat four archives as 192 independent Bernoulli observations

The same targets are reused across archives.

Report false-certificate counts and CP intervals per archive. For pooled summaries, retain each target’s four-result vector and use target-cluster inference. The conformal guarantee is marginal over calibration and the new task; it is not a 5% conditional-risk guarantee for every realized archive.

The small development samples deserve precise wording:

| Observation | Two-sided 95% CP interval |
| --- | --- |
| $0/24$ errors | approximately $[0,14.25\%]$ |
| $1/24$ errors | approximately $[0.105\%,21.12\%]$ |
| $4/12$ errors | approximately $[9.92\%,65.11\%]$ |
| $0/48$ errors | approximately $[0,7.40\%]$ |

Thus:

- 22/24 witness retention is compatible with a high-retention procedure; it does not validate 95% coverage.
- 0/24 false certificates does not demonstrate population error ≤5%.
- 1/24 errors does not demonstrate that Naive-LPZero violates a 5% target.
- Excluding a single reference witness does not prove exclusion of the whole near-optimal set.

---

## 4.2 P1-5: the 60-hour budget needs a reservation plan, not an expected total

The proposed nine-arm online campaign alone has nominal maximum service time

$$
2\times288\times9\times30/3600
=
\boxed{43.2\text{ core-hours}}.
$$

Under the current pipeline structure, illustrative cap totals are:

| Work | Count × cap | Nominal maximum |
| --- | --- | --- |
| Source solves | $960\times150$ s | 40 h |
| Warm source traces, if all 120/archive are run | $960\times150$ s | 40 h |
| Target references, reused across archives | $144\times150$ s | 6 h |
| Nine-arm online cohort | $5,184\times30$ s | 43.2 h |

This **does not mean 60 hours is impossible**: many jobs terminate early, and the repaired pipeline can avoid redundant collection. It means “49 hours expected” is not an enforceable completion guarantee.

The development ledgers themselves show why the accounting basis matters:

$$
\text{allocation-style total}=23.7901\text{ h},
\qquad
\text{item-wall sum}=12.3780\text{ h}.
$$

The ratio is approximately **1.92**.

Before launch, freeze:

1. Stage counts, per-job caps, and which calibration traces are collected with the repaired monitored procedure.
2. The paid accounting basis, including idle allocation, teardown, retries, and aborted work.
3. A complete balanced-cohort reservation before dispatching confirmation targets.
4. A hard-stop outcome if that reservation cannot fit; do not selectively drop expensive targets or losing arms.

With nine arms, reserving the full nominal online cap already requires offline settlement to leave at least 43.2 hours, plus execution buffers. A tenth arm raises the nominal online reservation to 48 hours.

Use exact seed lists rather than ambiguous ranges such as 41000000..41003119: four blocks of 120 seeds are not the same as every integer in that interval.

---

# 5. Does Option C neutralize the OR originality kill-argument?

**Not yet. Current risk remains high.**

It improves the research direction materially. Testing a setting where CS wins is valuable, and the MMCN mechanism is more informative than trying indefinitely to make the sealed CFLP family favor a complicated architecture.

But the present claim is vulnerable on three fronts.

### First, the added theory is useful but modest

The log-odds row is a weighted binary-neighborhood construction with a standard exponential counting argument. The discovery floor follows from first discovery and gives a valid risk-adjusted timing bound. Neither result establishes that your localization will improve solver complexity or dominate full-domain methods.

### Second, the strongest empirical gain has not been attributed to the new ingredient

The large MMCN gain appears in coordinate localization already. The LR addition improves the development mean by about 0.082 seconds, while Naive-LPZero has a faster raw stopping mean.

The important question is therefore:

> Does calibrated learned localization provide a reproducible quality–time advantage over strong instance-only LP heuristics and equally well-initialized full-domain stopping, after all services are charged?

That question can sustain a worthwhile confirmation study. The current arm set does not yet answer it cleanly.

### Third, new seeds confirm these selected families, not a universal classification

Both new families were developed and selected before this preregistration. Fresh-seed confirmation can establish reproducibility on their frozen distributions. It cannot retrospectively make the three operating profiles an exhaustive theorem or establish broad cross-topology generalization.

**My recommendation is to keep Option C and the OR target, repair the finite list below, and run one bounded confirmation.** Do not add more problem families in response to this review. A valid negative or mixed confirmation must remain an admissible outcome.

## What already holds up

The following should be preserved:

- The sealed Study 1 and Round-9 evidence.
- Strong-forcing formulations rather than deliberately weakened big-$M$ models.
- Training-only retrieval pools and exclusion of self-retrieval in training warm traces.
- Training-only OOF scale and temperature construction.
- Conservative treatment of failed localization witnesses and failed CS calibration discoveries.
- The willingness to include a regime favorable to CS.
- Target-level pairing across four independent archives.
- Full and sunk archive break-even accounting.
- The explicit distinction between deterministic global certificates and distributional localization guarantees.

The remaining repairs should make these strengths usable as evidence.

---

# 6. Finite prelaunch closure list

I count **three P0 defects** and **six P1 groups**. The P1 groups below also block this confirmation launch.

| ID | Required closure |
| --- | --- |
| **P0-1** | Tie-safe strict CS crossing; zero threshold disables statistical stopping; corrected conservative-reference proof. |
| **P0-2** | One frozen causal score-generation procedure for calibration and deployment, including clock and monitoring conventions. |
| **P0-3** | Actual decision timestamps and immutable incumbent/certificate receipts; no historical substitution of u_final; no retrospective deletion of errors. |
| **P1-1** | One absolute online deadline, complete service charging, and correct conversion of HiGHS gap tolerances. |
| **P1-2** | Unambiguous primary endpoint, GOOD/BAD/AMBIGUOUS reference labels, and correct B₀/OOD claim scope. |
| **P1-3** | Correct arm identities, matched EB coordinate control, one strong LP heuristic, and a bounded check of stronger CS warm initialization. |
| **P1-4** | Frozen percentage margins, complete IUT definitions, one four-hypothesis Holm family, and target-cluster safety reporting. |
| **P1-5** | Executable ≤60-hour stage reservations and a balanced-cohort completion/abort policy. |
| **P1-6** | Padding-consistent cardinality diagnostics; qualified equivariance/nonemptiness claims; replace “partition” and “shattering” with testable profile hypotheses. |

Closure evidence should consist of a revised immutable protocol and code snapshot, plus focused engineering checks for ties, zero thresholds, delayed callbacks, post-stop improvements, exhausted preprocessing budgets, and the gap-denominator boundary. These tests can be performed without a new scientific campaign.

YAML

`verdict: needs_targeted_fix
audited_commit: 8b4e8b00b3b3f1e57acff188e904f8461fafa9f1

study2_confirmation_go: false
p0_count: 3
execution_blocking_p1_groups: 6

sealed_study1_and_round9:
  preserve_untouched: true
  rerun_required: false

attachment_verification:
  all_three_match_fixed_commit: true
  aggregate_checkpoint_cells_checked: 345
  aggregate_internal_consistency_violations: 0
  raw_trajectory_recomputation_available: false

theory:
  theorem_2b: valid_with_domain_and_numerical_qualifications
  theorem_4_discovery_floor: valid_for_a_fixed_solver_trajectory
  conservative_reference_cs: requires_tie_safe_rule_and_matched_causal_pipeline
  three_regime_taxonomy: operational_hypotheses_not_mathematical_partition
  localization_shatters_theorem_4: false

or_originality_kill_risk_after_optionc: high

required_prelaunch_fixes:
  - "P0-1: Use strict CS threshold crossing; disable statistical stopping at kappa=0."
  - "P0-2: Match calibration and deployment causal encoding, monitoring, and clocks."
  - "P0-3: Freeze actual-time certificate receipts; prohibit backdating and final-incumbent substitution."
  - "P1-1: Enforce absolute deadlines, charge all online services, and correct HiGHS gap tolerances."
  - "P1-2: Freeze one primary quality endpoint with GOOD/BAD/AMBIGUOUS labels; correct B0 and OOD claims."
  - "P1-3: Include a matched EB coordinate control and a strong frozen LP heuristic; resolve CS warm-start fairness."
  - "P1-4: Freeze effect margins, IUT components, global Holm correction, and target-cluster reporting."
  - "P1-5: Bind stage reservations and a balanced-cohort policy to the 60.0 core-hour cap."
  - "P1-6: Align padded domains and cardinality bounds; qualify equivariance and remove partition/floor-breaking claims."

optional_improvements:
  - "Compare localized service time with the risk-adjusted capped discovery-floor bound."
  - "Use conservative-localized versus optimistic-full-domain discovery times for a reference-robust separation."
  - "Retain standalone LR results as diagnostic evidence if its confirmation arm is replaced."
  - "Report thresholded LP and reduced-cost heuristic diagnostics without expanding the problem-family search."

next_action: >
  Repair and bind the finite prelaunch list, verify it with focused engineering
  counterexamples, and submit the immutable confirmation specification for
  sign-off. Do not dispatch the confirmation cohort on the current snapshot.`
