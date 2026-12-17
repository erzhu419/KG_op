STUDY1_PRODUCTION_RESULTS_20261217.md文档study1_eval_report.md文档PHASE2_DES_PREREGISTRATION_DRAFT.md文档

[Repository Context: Repo: [https://github.com/erzhu419/KG_op](https://github.com/erzhu419/KG_op) | branch: paper5/shared-rule-exceptions | commit: 7a8e4fd7011b58c5a8ab577f25e823e315ac5407 | verified: https://github.com/erzhu419/KG_op/commit/7a8e4fd7011b58c5a8ab577f25e823e315ac5407]

Continuing Paper 5 (`Paper5_SharedRule_Exceptions`, target: Operations Research, Simulation Area) on `github.com/erzhu419/KG_op` branch `paper5/shared-rule-exceptions`.

**Phase 1 (Study 1) is 100% COMPLETE and Tier-1 independently audited (`P0 = 0`, 0 numerical discrepancies, 266/266 `-W error` tests, `$0` live LLM spend):**
- Production evaluation commit: `1712dd6c00b45414da0c87d97a1f4be4673fbe2c` (results dossier, supplementary report SHA-256 checksum manifest `docs/study1_report_checksums_1712dd6c.json`, and Phase 2 DES preregistration draft pushed at `7a8e4fd7011b58c5a8ab577f25e823e315ac5407`).
- Executed on `node001-node005` (`scheduleurm`, CPU-only, 1 thread/worker): all 43 disjoint `--mode dev` owners frozen (`freeze_digest = 7ea6bec4...`, 64 roots/stratum, `8.21B` offline blocks) and all 150/150 evaluation cells (`125,952/125,952` roots, `0` failures, `59m53s` wall clock) independently stream-verified on NFS (`ledgers_verified = true`).
- Pre-evaluation Protocol Amendment v1.1 (`docs/PHASE1_STUDY1_PREREGISTRATION_AMENDMENT_V1_1.md`) & Proposition 3B (`docs/theory_proofs_v1.md`) emerged from the 150-cell dry preflight BEFORE drawing any evaluation seed: fixed-bet linear e-processes (`TwoStageExceptionSolver-v1`) have strictly negative log-drift on BOTH stopping barriers whenever `|Delta_j| < Delta_crit(1/5) = 0.100679...`, making `v1` analytically non-terminating (`E[R] = inf`) on Panel D `unequal` (`P5-113`, `P5-115`), whereas `TwoStageGapTilt` terminates almost surely. Frozen `v1` was preserved byte-identical with zero silent truncation.
- Confirmation networks for Phase 2 remain strictly **HOLD (`0` confirmation networks simulated)**.

Attached are three concise English documents:
1. `STUDY1_PRODUCTION_RESULTS_20261217.md` — Complete Phase 1 production summary, verified digests, `C1-C4` primary contrasts, factorized ablation, and ALL mandatory honest negative calibrations (`M=16,32` reversals, Panel B conservative-fit blowup, Panel D 32-flip reversal, Panel F scalar Tilt beating group localizers, and failed full-vector empirical tail checks).
2. `study1_eval_report.md` — Exact auto-generated 125,952-root evaluation report from `1712dd6c` (SHA-256 `9a3b30d931...`).
3. `PHASE2_DES_PREREGISTRATION_DRAFT.md` — Pre-confirmation Phase 2 Multi-Echelon Perishable Inventory DES protocol incorporating your Phase 0 Sections 11-12 recommendations (4-rule libraries `B0..B3`, `E0..E3`, `P0..P3`; nested `S_original subset S_dev`; direct per-period centered-cost accumulation fixing Tier-1's Lemma 3 floating-cancellation finding; 3 strictly separated streams `dev/opt/eval`; `b in {1,4,16}` batching; deliberate `expediting` & `fast_control` negative controls; zero exact-gap cheat and zero forced Theorems 3A/3B).

Please respond strictly in English with referee-grade verdicts on **Q1–Q3**:
- **Q1 (Phase 1 / Study 1 Tier-2 Sign-Off):** Do you grant **Tier-2 `PASS`** on Phase 1 / Study 1 (`1712dd6c` / `7a8e4fd7`), and are our claim boundaries (model-qualified large-anchor advantage + transparent negative calibrations + Proposition 3B) calibrated properly for *Operations Research*?
- **Q2 (Phase 2 DES Protocol & Lemma 3 Envelope Practicality):** Should Study 2 run BOTH the strictly analytical Lemma-3-envelope `SharedRule-Inspect-Certified` (even if worst-case envelope width triggers the economic decline gate!) AND a clearly separated empirical-Bernstein / variance-adaptive `SharedRule-Inspect-EB`, and/or can Lemma 3's finite-path coupled envelope be tightened analytically without breaking validity?
- **Q3 (Phase 2 Confirmation Readiness & Scope):** Any blockers, missing comparators, or evaluation-budget / horizon-scaling refinements needed in `PHASE2_DES_PREREGISTRATION_DRAFT.md` before we freeze Phase 2 code, run dev calibration, and unlock confirmation DES execution? (Attach a clean `.md` spec only if proposing concrete additions to the Phase 2 preregistration contract.)

# Paper 5 — Tier-2 Referee Report

**Review date:** 18 December 2026
**Target:** *Operations Research*, Simulation Area
**Production revision:** [1712dd6c](https://github.com/erzhu419/KG_op/commit/1712dd6c00b45414da0c87d97a1f4be4673fbe2c)
**Dossier revision:** [7a8e4fd7](https://github.com/erzhu419/KG_op/commit/7a8e4fd7011b58c5a8ab577f25e823e315ac5407)

## Executive verdict

| Decision | Tier-2 ruling |
| --- | --- |
| **Q1 — Phase 1 execution and scientific integrity** | **PASS** |
| Proposition 3B | **PASS** |
| Preregistered empirical superiority claim | **FAIL under the registered sensitivity requirement** |
| Analytical separation from local minimax | **PASS — retain as a central contribution** |
| Q2 — Analytical Certified and variance-adaptive methods | **Run both, with a revised three-way distinction** |
| Q3 — Phase 2 implementation | **CONDITIONAL GO** |
| Phase 2 development calibration | **GO after the engineering and protocol amendments** |
| Phase 2 confirmation execution | **HOLD** |

I would close Phase 1 without rerunning its production matrix. However, I would require a substantive revision of the scientific interpretation before treating the dossier as submission-ready.

Two new analytical findings materially affect my assessment.

- An **existing member of your registered pooled-comparator grid beats TwoStageGapTilt analytically at both large anchors**, including both clean and one-flip strata.
- The anticipated conservatism of Lemma 3 is substantially underestimated. On the archived development networks, the median analytical envelope is approximately **1,776 empirical standard deviations for safety-buffer decisions**, considerably beyond the anticipated 20–100.

Neither finding destroys Paper 5. Both sharpen its most defensible contribution.

> **The paper should establish the economic price of protecting shared decisions against sparse exceptions, including the circumstances under which stronger protection becomes economically or statistically impractical.**

I have prepared a concrete amendment to the Phase 2 contract.

---

# Q1. Phase 1 / Study 1 Tier-2 sign-off

## 1.1. Evidence and reproducibility audit

I examined the attached reports, the pinned repository documents, the original and amended preregistrations, the updated proofs, the comparator implementation, the inventory simulator, and the archived Phase 0 development summaries.

I independently verified the following.

| Audit item | Finding |
| --- | --- |
| Relationship between the two supplied commits | One subsequent commit, containing documentation, checksum and roadmap changes |
| Attached production dossier | Byte-identical to the repository file |
| Attached Phase 2 draft | Byte-identical to the repository file |
| Attached evaluation report | SHA-256 matches the supplementary manifest |
| Report size | 12,872 bytes, matching the manifest |
| Amendment v1.1 and updated proofs | Present at the production revision |
| Frozen original solver | Original implementation preserved as a prefix, with additions following it |
| Analytical Tilt risks | Independently reproduced |
| Proposition 3B drift and completion calculation | Independently reproduced |
| Development inventory simulator and catalog | Matched against the pinned source |

The scope of this Tier-2 review is scientific, mathematical and repository-based. I did not independently stream the cluster's raw NFS ledgers or rerun all 266 tests. Consequently, my execution verdict relies partly on the reported Tier-1 audit for those specific checks.

**I find no scientific justification for reopening the 150-cell production campaign.**

The amendment was also handled correctly. Discovering genuine analytical nontermination during a separate preflight, proving it, retaining the original implementation and declaring an analytical result before evaluation is entirely defensible.

## 1.2. The primary claim does not pass its preregistered gate

This is the first mandatory correction.

[Section 6 of the original preregistration](https://github.com/erzhu419/KG_op/blob/1712dd6c00b45414da0c87d97a1f4be4673fbe2c/Paper5_SharedRule_Exceptions/docs/PHASE1_STUDY1_PREREGISTRATION.md) and [Amendment v1.1](https://github.com/erzhu419/KG_op/blob/1712dd6c00b45414da0c87d97a1f4be4673fbe2c/Paper5_SharedRule_Exceptions/docs/PHASE1_STUDY1_PREREGISTRATION_AMENDMENT_V1_1.md) jointly establish two requirements for a positive empirical claim.

1. The adjusted paired bootstrap upper endpoint must be negative.
2. The full-vector rare-event sensitivity must preserve that sign.

Your results are unambiguous.

| Contrast | Mean difference | 98.75% upper endpoint | Exact-Tilt upper endpoint | Full-vector sensitivity | Registered pass |
| --- | --- | --- | --- | --- | --- |
| C1 | −24.832 | −2.967 | −0.515 | +1,239.33 | **No** |
| C2 | −139.220 | −125.949 | −127.918 | +1,116.35 | **No** |
| C3 | −109.368 | −45.324 | −52.480 | +9,734.18 | **No** |
| C4 | −267.840 | −224.045 | −263.000 | +9,555.46 | **No** |

The exact-Wald comparison is valuable. It eliminates Monte Carlo uncertainty about Tilt's own expected risk under the specified binary law. It does not retrospectively satisfy the separately preregistered full-vector sensitivity requirement.

I would require the manuscript to say explicitly that **zero of four primary comparisons passed the complete preregistered robustness criterion**.

A defensible statement would be:

> All four prespecified large-exposure comparisons favored TwoStageGapTilt in their estimated mean risks and nominal multiplicity-adjusted bootstrap intervals. Analytical evaluation of Tilt produced consistent directional evidence against the frozen development-selected comparators. However, none passed the prespecified full-vector rare-loss sensitivity analysis.

This preserves every positive observation without overstating confirmatory evidence.

Also distinguish a sensitivity failure from evidence that the actual ordering is reversed. The full-vector stress calculation is deliberately conservative.

---

## 1.3. A consequential new counterexample inside your own comparator grid

**This is my most important new Q1 finding.**

I examined the actual [PooledPlusLocalOverride implementation](https://github.com/erzhu419/KG_op/blob/1712dd6c00b45414da0c87d97a1f4be4673fbe2c/Paper5_SharedRule_Exceptions/src/shared_rule_simopt/baselines/study1_baselines.py#L187-L292).

The following fixed configuration already belongs to your registered tuning grid.

Python

`PooledPlusLocalOverride(
    fit_frac=1,
    upper_mult=2,
    lower_mult=0.5,
    skip_override=False,
)`

It uses the full fitting sample, reuses local fitting evidence, and employs asymmetric retention and override boundaries.

I independently evaluated its expected binary-model risk by finite summation, retaining the dependence between the fitted prototype and each coordinate's initial evidence.

### Analytical results

| $M$ | Pooled clean | Pooled one-flip | Pooled equal-weight | Tilt equal-weight | Frozen tuned pooled empirical |
| --- | --- | --- | --- | --- | --- |
| 16 | 29.541 | 42.979 | **36.260** | 55.769 | 32.098 |
| 32 | 59.092 | 89.311 | **74.202** | 102.293 | 73.269 |
| 64 | 140.862 | 194.242 | **167.552** | 198.747 | 220.782 |
| 128 | 307.208 | 440.592 | **373.900** | 419.677 | 544.329 |

The fixed pooled candidate beats Tilt in **all eight conditional model comparisons**.

At the two primary anchors its equal-weight risk is approximately 15.7% and 10.9% lower than Tilt's.

### Why the calculation works

Let $n$ be the registered fit size, $k\in\{0,1\}$ the actual exception count and $z\in\{0,1\}$ indicate whether a tagged coordinate is exceptional.

For that coordinate, define

$$
V\sim\operatorname{Bin}(n,1/M),\qquad
A\mid V\sim\operatorname{Bin}(V,0.6).
$$

The truth-oriented initial score is

$$
S=2A-V.
$$

The number of prototype-aligned votes from other coordinates has conditional distribution

$$
B\mid V
\sim
\operatorname{Bin}\left(
n-V,\,
0.6-0.2\frac{k-z}{M-1}
\right).
$$

Consequently, the prototype-selection event is determined by comparing

$$
B+(1-z)A+z(V-A)
$$

with $n/2$, retaining the original tie convention.

Conditional on the fitted orientation, the remaining evidence follows a binary random walk starting from $S$, with integer retention/override barriers

$$
(7,28),\ (9,35),\ (11,42),\ (12,48)
$$

at the four respective anchor sizes.

For truth-oriented barriers $u,-l$, let $s$ be the initial score clipped to that interval. The standard absorption calculation gives

$$
e(s)=
\frac{(2/3)^{s+l}-(2/3)^{u+l}}
{1-(2/3)^{u+l}},
$$

$$
E[T\mid s]
=
\frac{u-(u+l)e(s)-s}{0.2}.
$$

Averaging over the joint fitting distribution and summing across coordinates produces the table above.

### Referee interpretation

This exposes the cost of selecting a rare-event-sensitive configuration using 64 development roots per stratum.

Your frozen results remain legitimate comparisons against the **specified development-selection procedure**. They cannot establish superiority over the pooled algorithm family itself.

There is also an important distinction in statistical rights. The pooled comparator reuses fitting evidence, whereas Tilt provides its stronger false-change guarantee conditional on the fit. This distinction deserves explicit treatment. A suitably funded simultaneous test can sometimes justify evidence reuse, but that requires a separate proof.

### Required action

**Preserve C1–C4 unchanged.** Add this calculation as a clearly identified post-evaluation analytical sensitivity.

I would make it a small supplementary proposition or an analytical comparator subsection. It materially increases the credibility of the paper.

It is also potentially interesting in its own right. Under rare but expensive mistakes, the cost of **selecting a good protection policy** can remain substantial even when a good policy already exists inside a small public grid.

---

## 1.4. The $M=16$ open existence question can be closed

The updated Theorem 1B discussion leaves open whether another pooled strategy can improve over the local minimax benchmark at $M=16$.

The preceding comparator already provides an answer under the economic decision formulation. There is an even cleaner construction preserving fresh post-fit inspection.

Keep the original Tilt policy at $M=16$, with the following single modification.

$$
n_{\mathrm{fit}}=272
$$

instead of 544.

Retain the original integer inspection barriers $9$ and $21$. Use Proposition 3's private binary randomization when observations are bounded and possess the requisite conditional mean.

Under the worst prototype tie orientation, the fitting error is

$$
q_k=
P\!\left[
\operatorname{Bin}
\left(272,0.6-\frac{0.2k}{16}\right)
\le136
\right].
$$

Substitution into your existing Wald risk formula yields the following independently calculated bounds.

| Actual flips | Worst-orientation scaled risk |
| --- | --- |
| 0 | 40.536066 |
| 1 | 49.584535 |
| Local minimax benchmark | 57.113820 |

Thus,

$$
\boxed{
49.584535<57.113820.
}
$$

Fresh inspection retains conditional false-change protection, with the elementary bound

$$
16(2/3)^{21}<0.05.
$$

The shortened fit relinquishes the original conservative fit-failure bound. Its actual contribution is integrated into the economic risk calculation.

**This closes the stated existence question for the specified opposite-prototype class.**

It also reinforces the interpretation of the original negative calibration. Frozen Tilt loses at $M=16$ because its particular allocation is conservative. The economics of pooling itself remain favorable for another admissible policy.

No production rerun is necessary for this analytical corollary.

---

## 1.5. Proposition 3B passes mathematical scrutiny

I reviewed the updated [theory proofs](https://github.com/erzhu419/KG_op/blob/1712dd6c00b45414da0c87d97a1f4be4673fbe2c/Paper5_SharedRule_Exceptions/docs/theory_proofs_v1.md).

The drift calculation is correct for fresh i.i.d. binary signs.

$$
g_\pm=
\frac12\left[
\log(1-\Delta^2)
\pm\mu\log\frac{1+\Delta}{1-\Delta}
\right].
$$

At $\Delta=0.2$,

$$
\Delta_{\mathrm{crit}}
=0.1006794264264169\ldots
$$

At $\mu=0.05$,

$$
g_+=-0.0102743695574235\ldots,
$$

$$
g_-=-0.0305476249628317\ldots.
$$

The important mathematical point is that negative drift alone would leave open the possibility of compulsory early crossing. Your alternating-prefix construction correctly closes this gap.

I also independently verified the square-root supermartingale argument in Amendment v1.1.

The largest conditional multiplier is approximately

$$
0.9999616011<1.
$$

Consequently,

$$
P(\text{complete all 32 weak sites})
\le
\left(
\sqrt{\frac1{8192}}+
\sqrt{\frac1{128}}
\right)^{32}
=
8.347\times10^{-33}.
$$

The positive probability of infinite sampling establishes infinite expected risk for the uncapped solver.

**Verdict — mathematically sound and worth retaining.**

### One stronger negative calibration

On P5-113, conditional on a correct fit, a weak coordinate under Tilt has truth-oriented integer barriers $+12,-31$.

Its wrong-change probability is

$$
e=
\frac{(19/21)^{31}-(19/21)^{43}}
{1-(19/21)^{43}}
\approx0.0318434.
$$

For 32 independent weak sites,

$$
P(\text{at least one false change})
=
1-(1-e)^{32}
\approx0.64497.
$$

This is an excellent illustration of the distinction between **finite expected termination and valid error protection**.

I would include this number alongside the 499 and 561 empirical mistakes. It supplies a compelling mathematical reason to withdraw exact-gap Tilt from Study 2.

Keep the following limitations explicit.

- The critical drift formula assumes unit-amplitude binary signs.
- The nontermination result concerns the uncapped two-barrier policy with the stipulated barriers.
- The equality case $|\mu|=\Delta_{\mathrm{crit}}$ remains outside the stated proposition.
- Tilt's finite expected stopping time under a positive true gap does not preserve the nominal exact-gap error guarantee under misspecification.

## 1.6. Remaining dossier corrections

These are documentation and interpretation amendments. They do not require regenerating the production evidence.

| Item | Required correction |
| --- | --- |
| Proposition 3B numerical interval | Replace the rounded singleton negative-drift interval with the outward endpoints in the generated report. The displayed singleton excludes the actual value. |
| P5-113 and P5-115 | The numbers 1,340.65 and 1,464.26 are empirical mean scaled risks, not expected stopping times. |
| Factorized ablation | At $M=128$, the exponential change accounts for 95.45% of the displayed total reduction. The subsequent level change accounts for 4.55%, or 9.76% relative to its immediate predecessor. |
| Local minimax comparison | Distinguish equal-weight reductions from worst-case separation. The corresponding binary one-flip reductions at $M=32,64,128$ are approximately 19.5%, 31.6% and 37.6%. |
| Panel B | Replace “exact geometric price” with the observed cost of conservative nonadaptive fitting under the tested geometries. |
| Panel E | At price 48, the first two error counts are 60/1,024 and 2/1,024. The 50 and 5 counts apply to the other prices. |
| Panel F | Retain scalar Tilt's advantage and the random-partition equality prominently. No positive claim about covariate localization follows from uniformly random masks. |
| Panel G | Describe the 6% empirical threshold as an implementation screen. The analytical FWER target remains 5%. |

### Q1 final ruling

**Tier-2 PASS for Phase 1 closure.**

**No unconditional sign-off on the current superiority narrative.**

The best theoretical contribution remains the combination of Theorems 1, 1B and 2, Proposition 3, and the misspecification result in Proposition 3B.

---

# Q2. Phase 2 DES protocol and Lemma 3 practicality

## 2.1. Run both methods, but correct the statistical taxonomy

I recommend three distinct implementations.

| Method | Statistical status | Scientific purpose |
| --- | --- | --- |
| SharedRule-Inspect-Certified | Finite-sample anytime validity | Economic cost of rigorous protection |
| SharedRule-Inspect-EB-CS | Finite-sample anytime validity with proved support | Benefit of empirical variance adaptation under the same statistical contract |
| SharedRule-Inspect-VA | Practical variance-adaptive decision heuristic | Economic performance when conservative validity requirements are relaxed |

The current draft conflates the last two categories.

An empirical-Bernstein confidence sequence can provide genuine time-uniform validity under bounded observations. It can exploit observed variance while retaining dependence on proved support. Predictable plug-in empirical-Bernstein confidence sequences are an established construction. [arxiv.org](https://arxiv.org/pdf/2010.09686?utm_source=chatgpt.com)

Replacing the analytical range with a development standard deviation, empirical maximum or ordinary studentized stopping boundary requires additional justification. Without it, the method belongs in the practical heuristic category.

**Never let an empirical calibration inherit a formal FWER guarantee through naming.**

## 2.2. The actual analytical envelope is much wider than expected

I reconstructed the original Lemma 3 bound from the frozen inventory parameters and the archived [development pilot summary](https://github.com/erzhu419/KG_op/blob/1712dd6c00b45414da0c87d97a1f4be4673fbe2c/Paper5_SharedRule_Exceptions/docs/phase0_des_pilot_summary.json).

Since the pilot uses 16 paired replications, the archived standard error gives

$$
\widehat\sigma_D=4\,\mathrm{SE}.
$$

Using the draft's original

$$
W=(p_{\max}+0.35L+9.9)S,
$$

I obtain:

| Intervention | Eligible dev networks | Minimum $W/\widehat\sigma_D$ | Median | Maximum |
| --- | --- | --- | --- | --- |
| B — Safety buffer | 32 | 534 | **1,776** | 22,000 |
| E — Expediting | 32 | 107 | **313** | 1,897 |
| P — Priority | 16 | 235 | **608** | 4,876 |

These are development planning estimates based on a small pilot. Their exact numerical magnitudes will fluctuate with additional development sampling. Their order of magnitude is already sufficiently clear.

The central statistical problem in Study 2 is therefore substantial.

The simulator generates highly correlated paired trajectories, while the analytical interval permits adversarial combinations of stock, shipments, sales, expiry and emergency supply that are extremely unlikely under the actual operating law.

This is a legitimate and potentially publishable discrepancy between **formal observability and economical observability**.

---

## 2.3. Lemma 3 can be tightened analytically

The original proof is correct under the frozen lost-sales law. Its bound is conservative because it charges all units for several mutually incompatible events and counts warm-up inflows that could no longer be available.

I recommend adding a short **Lemma 3A — arm-specific finite-horizon inventory bounds**.

For the ordinary 56-period networks, define:

- $T_i$, the retail target under the relevant arm.
- $\theta_i$, the emergency threshold, zero when emergency replenishment is unavailable.
- $e_i=\min(\theta_i,\text{emergency capacity})$.
- $E=\sum_i e_i$.
- $c_N,c_D$, normal and disrupted external supplier capacities.
- $c_{\mathrm{out}}$, the outbound DC capacity.
- $h=56$, the measured horizon.

Set

$$
m=\max(c_N,c_D+E),
\qquad
A=(L+h-1)m.
$$

A valid arm-specific interval is

$$
\boxed{-R_a\le C'_a\le U_a}
$$

with

$$
U_a
=
0.35hLm
+2.65A
+0.25h c_{\mathrm{out}}
+7hE,
$$

and

$$
R_a=
\min\left\{
p_{\max}A,\,
\frac{h}{2}
\sum_i p_i(T_i+\theta_i+e_i)
\right\}.
$$

### Why this is valid

The current [perishable_inventory_des.py](https://github.com/erzhu419/KG_op/blob/1712dd6c00b45414da0c87d97a1f4be4673fbe2c/Paper5_SharedRule_Exceptions/src/shared_rule_simopt/simulation/perishable_inventory_des.py) supports four useful invariants.

1. Emergency replenishment occurs only under disruption. The daily external inflow is bounded by $m$.
2. The 14-period warm-up exceeds every ordinary network's shelf life. Initial units have disappeared before measurement begins, and aging continues through transit.
3. Retail regular orders cannot raise the regular pipeline above the target. Emergency resupply raises on-hand inventory at most to its threshold. This bounds opening inventory position by $T_i+\theta_i$.
4. A regular retail dispatch cannot reach another demand event until at least one full intervening period has elapsed. During two consecutive demand periods, first-opening position plus first-close emergency supplies bound total available service.

The exact argument and its implementation restrictions are in the attachment.

The paired contrast consequently belongs to

$$
D\in[-R_k-U_c,\ U_k+R_c].
$$

For the materiality variable, use signed interval arithmetic directly on

$$
Z_s=(-s-0.01)C'_k+sC'_c-0.01E[B].
$$

Do not apply the warm-up argument unchanged to the eight-period fast_control.

### Numerical effect

I evaluated these tighter formulas using the same archived development metadata.

| Intervention | Original median $W/\widehat\sigma_D$ | Tightened median | Reduction |
| --- | --- | --- | --- |
| B | 1,776 | 633 | 64.4% |
| E | 313 | 122 | 61.1% |
| P | 608 | 160 | 73.7% |

This is a meaningful analytical improvement. The remaining ratios are still large enough to make certified inspection expensive.

### Further coupled tightening

A stronger optional construction follows from the lost-sales mechanism.

For the purpose of calculating extrema of centered costs, replace each common store-demand realization by

$$
\widetilde d_{it}
=
\min\left\{
d_{it},
\max_a(T_{ai}+\theta_{ai})
\right\}.
$$

Demand above this limit cannot alter either arm's sales, subsequent inventory state or centered charges. Unfilled excess disappears under lost sales.

This reduces the joint centered-path support to a finite space, permitting a coupled dynamic optimization or verified outer relaxation.

The important restrictions are:

- Preserve the common demand and disruption paths across arms.
- Retain the exact untruncated $E[B]$.
- Require a mathematically certified outer bound.
- Validate against exhaustive small instances.
- Never use the largest sampled difference as the support certificate.

I would implement the simple analytical interval first. Treat the coupled optimization as an optional strengthening if the certified method remains economically inactive.

---

## 2.4. A sharper power obstruction than envelope-to-SD ratios

I recommend adding the following result to the theory appendix.

### Proposed Lemma 3B — power ceiling for support-based inspection

Suppose a fresh post-fit materiality contrast satisfies

$$
Z\in[-B,U],\qquad B>0.
$$

Consider a level-$\alpha$ sequential test valid for every i.i.d. distribution on this interval having mean at most zero.

For any alternative distribution $P$ with mean $g>0$,

$$
\boxed{
P_P(\tau\le n)
\le
\min\left\{1,\alpha(1+g/B)^n\right\}.
}
$$

**Proof.** Construct the admissible null

$$
Q=\frac{B}{B+g}P+
\frac{g}{B+g}\delta_{-B}.
$$

It has mean zero. Under $Q$, the first $n$ observations all originate from $P$ with probability $(1+g/B)^{-n}$.

Hence,

$$
\alpha
\ge Q(\tau\le n)
\ge (1+g/B)^{-n}P(\tau\le n).
$$

Rearrangement completes the proof. $\square$

The limit applies to methods whose validity covers the entire bounded mean-null class. A procedure exploiting additional verified information about the inventory distribution can escape this particular obstruction.

### Application to the genuine development exception

For dev_network_12 under always raising the buffer, the archived data give

$$
\widehat D=-121.93125,\qquad
\widehat C_k=2534.8625.
$$

The estimated material signal is

$$
\widehat g=121.93125-0.01(2534.8625)
=96.582625.
$$

Using $\alpha_j=0.05/32$:

| Quantity | Original Lemma 3 | Tightened interval |
| --- | --- | --- |
| Negative support magnitude $B$ for $Z$ | 68,464.46 | 15,734.81 |
| Power ceiling at 512 paid inspection blocks | 0.32% | 3.59% |
| Minimum blocks compatible with 50% power, approximately | 4,092 | 943 |

These are planning sensitivities evaluated at an estimated development signal. They do not establish the unknown true power on confirmation, and these 512 blocks refer to **optimization**, independently of the proposed evaluation budget.

This calculation explains why even an excellent distribution-free empirical-Bernstein method may remain ineffective.

**My strongest Q2 recommendation is to retain this obstruction.** It connects the paper's information-theoretic perspective directly to the economics of the application.

---

# Q3. Phase 2 confirmation readiness

## 3.1. Mandatory blockers

| ID | Severity | Required resolution |
| --- | --- | --- |
| S2-01 | P0 | Implement direct centered accumulation and exact materiality arithmetic, including extreme-demand regression tests. |
| S2-02 | P0 | Separate certified bounded betting, valid EB confidence sequences and practical studentized decisions. |
| S2-03 | P0 | Freeze the economic gate, fitting budget, inspection cap, timeout semantics and fallback action. |
| S2-04 | P0 | Correct the uncertainty calculation to include optimization randomness and shared evaluation uncertainty. |
| S2-05 | P0 | Define primary contrasts, multiplicity handling and the positive-claim criterion before confirmation. |
| S2-06 | P0 | Introduce the matched no-fit transfer-plus-inspection comparator. |
| S2-07 | P0 | Establish a reproducible price normalization or externally supported cost conversion. |
| S2-08 | P1 | Assess the tighter inventory bounds and validate their implementation. |
| S2-09 | P1 | Correct the heavy-tail and fast-control interpretations. |

The current draft is a strong design document, but it is still too underspecified to serve as the final preregistration.

## 3.2. The public rule libraries are appropriate

**Approve the four-rule libraries and nested reporting sets without expansion.**

| Intervention | Primary scientific role | Ruling |
| --- | --- | --- |
| B | Value of identifying economically consequential departures | Primary application |
| E | Avoidance of unnecessary exceptions and unnecessary paid work | Mandatory anticipated negative control |
| P | Transfer of a context-dependent rule under operational asymmetry | Secondary application |
| Fast control | Computational boundary and price sensitivity | Supplementary |

Retain the projected vectors, distance matrices, duplicate disclosure, structural ties and original-versus-development comparison.

I particularly approve the decision to disclose that several thresholds coincide on the available support.

One qualification is essential. The expediting rule matched all 32 development point estimates, but two signs were unresolved under the original development screen. Confirmation may contain genuine exceptions. Its designation as a negative control should express an anticipated low-headroom regime, without requiring zero exceptions.

## 3.3. The missing comparator that matters most

The strongest additional arm is:

### BestDevRule-Inspect

It should:

1. Transfer the development-selected rule at zero confirmation fitting cost.
2. Use exactly the same inspection engine as the proposed method.
3. Receive the same inspection observations, budgets and batching rights.
4. Pay every confirmation inspection block.

This yields three clean comparisons.

| Comparison | Quantity identified |
| --- | --- |
| SharedRule-Inspect vs. BestDevRule | Total economic value of paid adaptation |
| SharedRule-Inspect vs. SharedRule-FitOnly | Incremental value of local inspection |
| SharedRule-Inspect vs. BestDevRule-Inspect | Incremental value of refitting the shared rule on the new portfolio |

Without the third comparison, a referee can reasonably argue that the application establishes the usefulness of local testing around an existing public prior while leaving the value of confirmation-time structural learning unidentified.

I would also retain the following strong controls.

- Local sequential betting and practical local racing.
- The complete frozen-rule set at zero confirmation cost.
- PooledPlusLocalOverride-DES with asymmetric retention and override thresholds, including fitting-evidence reuse.
- Contextual Bayesian R&S.
- The identical-prefix FitOnly ablation.

The new Study 1 counterexample makes the asymmetric pooled control particularly important.

### Optional high-value comparator

Open both directional materiality processes for every eligible network before the first fitting observation, allocating

$$
\alpha_{j,s}=\frac{0.05}{2M_{\mathrm{eligible}}}.
$$

Use the paid fitting observations in both processes and continue later with fresh observations. Permit a patch only if the selected direction has crossed.

Simultaneous validity can justify this form of adaptive selection under the stated conditional observation law. Its protection is unconditional over fitting and inspection. It does not automatically provide the stronger guarantee conditional on the realized fit.

This would be an informative comparison of the economic price of fresh sample splitting.

---

## 3.4. Is $N_{\text{eval}}=512$ sufficient?

**My recommendation is to increase it to 4,096 shared evaluation pairs per network and intervention.**

Using the archived 16-block development estimates, I calculated the approximate normal-theory half-width for a paired difference at $N_{\mathrm{eval}}=512$, expressed as a percentage of incumbent cost.

| Intervention | Median half-width | Maximum half-width | Networks exceeding 1% |
| --- | --- | --- | --- |
| B | 0.102% | 0.472% | 0/32 |
| E | 0.567% | 2.593% | 8/32 |
| P | 0.329% | 0.806% | 0/16 |

These are preliminary planning estimates for $D$. They exclude multiplicity adjustment and the additional uncertainty associated with materiality classification.

At 4,096 pairs, the corresponding maximum projected half-widths decrease approximately to:

- B — 0.167%.
- E — 0.917%.
- P — 0.285%.

The cost is sufficiently small when the evaluation bank is shared correctly.

Using the observed ordinary-network mean of approximately 6.341 ms per pair:

| Evaluation design | Total paired blocks | Approximate CPU-hours |
| --- | --- | --- |
| 512 × 96 | 49,152 | 0.087 |
| 4,096 × 96 | 393,216 | 0.693 |
| 8,192 × 96 | 786,432 | 1.385 |

These estimates exclude scheduling and ledger overhead.

I see little justification for economizing on independent evaluation at the expense of a potentially ambiguous application result.

### Optimization replications

I recommend **64 independent paired optimization roots per complete portfolio** as the default.

Twenty roots are weak for identifying occasional costly failures. With zero observed instances of an event, the one-sided 95% binomial upper endpoint is approximately:

| Independent roots | Upper endpoint |
| --- | --- |
| 20 | 13.91% |
| 64 | 4.57% |
| 128 | 2.31% |
| 256 | 1.16% |

Use development-only precision calculations to choose among 64, 128 and 256 roots.

The proposed 10–30 CPU-hour budget appears plausible **only with disciplined sharing of identical simulation prefixes**. A large independent execution for every method, library, price and batch combination can exceed it substantially.

Count cached physical execution separately from each solver's counterfactual economic charge.

---

## 3.5. The proposed evaluation bootstrap requires a fundamental correction

A bootstrap across evaluation blocks alone misses the randomness of the optimization procedure.

Suppose two methods $A,C$ use independent optimization roots, paired across methods, and share one independent evaluation bank.

Let

$$
q_{rj}=a_{C,rj}-a_{A,rj}
$$

and

$$
d_r=\sum_j c_j(N_{A,rj}-N_{C,rj}).
$$

Then the paired economic difference is

$$
\widehat\Delta_{AC}
=
\bar d+
\frac{H_{\mathrm{deploy}}}{h}
\sum_j\bar q_j\bar D_j.
$$

There are two distinct uncertainty sources.

- Randomness in paid optimization, fitting, stopping and recommendations.
- Randomness in the independent evaluation of those recommendations.

### Required inference procedure

Use a crossed paired bootstrap.

1. Resample complete optimization roots, retaining every method's matched decisions and charges.
2. Independently resample evaluation blocks within each fixed network, preserving CRN pairs.
3. Reuse the same resampled evaluation table across all methods and optimization roots.
4. Recompute the economic difference.
5. Repeat 50,000 times using a frozen bootstrap namespace.

Do not manufacture independent replications by multiplying the number of optimization roots by the evaluation sample size.

The 32 networks constitute a fixed confirmation portfolio. Resampling them would address a different inferential population.

### False-patch adjudication

The current phrase “false-patch rate relative to eval confidence intervals” needs refinement.

An unresolved evaluation interval cannot establish a false patch.

Use three categories based on independent materiality intervals.

| Evaluation result | Classification |
| --- | --- |
| Lower endpoint $>0$ | Supported material patch |
| Upper endpoint $\le0$ | Contradicted material patch |
| Interval spans zero | Unresolved |

For a formal simultaneous audit, fund both directions over the 80 eligible network–intervention pairs. Report practical approximate intervals separately from the conservative finite-sample audit.

No policy should receive a favorable economic adjustment merely because its patch classification is unresolved.

---

## 3.6. Economic gate and horizon scaling

The proposed horizons are acceptable provided their interpretation is corrected.

$$
F=\frac{H_{\mathrm{deploy}}}{H_{\mathrm{meas}}}
$$

represents repeated economic exposure to the same measured-window operating law.

It does not establish the behavior of one continuously operated inventory system over 36,500 periods.

Also, for a common price and a fixed measured-window law, the fundamental economic trade-off is governed by

$$
\frac{c_{\mathrm{sim}}H_{\mathrm{meas}}}{H_{\mathrm{deploy}}}.
$$

Multiplying the price by ten and dividing exposure by ten can produce equivalent decision problems. Deduplicate such scenarios where the solver indeed depends only on that ratio.

The attachment provides a concrete proposed normalization using observed network-size timing and reference deployment exposure. It is an illustrative economic convention, not an externally calibrated market price.

### A warning about deterministic decline

I tested the proposed support-based feasibility screen in the amendment against the archived development metadata.

Under its reference spending convention, the number of eligible sites passing the screen is:

| Exposure | Buffer | Expediting | Priority |
| --- | --- | --- | --- |
| 365 | 0 | 0 | 0 |
| 3,650 | 0 | 0 | 0 |
| 36,500 | 4–5 | 3–4 | 4 |

The ranges reflect the two possible fitted orientations.

This is a deterministic planning calculation. No confirmation outcomes were generated.

It has two implications.

First, the certified decline result should be preserved. A rigorous method that declines because its evidence purchase is uneconomical is an informative outcome.

Second, include a capped, ungated certified diagnostic at the primary reference cell. Otherwise, certified inactivity could be entirely attributable to the chosen screening convention.

### fast_control

The current interpretation has the economic direction partly reversed.

Holding operating value fixed, faster simulation reduces the cost of information and can make additional sampling more attractive.

The fast control simultaneously changes network size and measurement horizon. Retain it as a computational boundary, use its actual eight-period denominator, and identify price sensitivity by varying the charge on otherwise identical ordinary networks.

---

## 3.7. Recommended primary analysis

I would avoid declaring the entire factorial matrix confirmatory.

My proposed primary cell is:

| Factor | Selection |
| --- | --- |
| Intervention | Safety buffer |
| Library | Full development-informed four-rule set |
| Batch size | 4 |
| Deployment exposure | 3,650 |
| Simulation price | Frozen reference normalization |
| Optimization roots | 64 minimum, subject to dev-only precision sizing |
| Evaluation bank | 4,096 paired blocks per network minimum |

Given the observed analytical power obstruction, I recommend making the practical VA policy the primary **economic** application analysis.

The three primary comparisons should be against BestDevRule, FitOnly, and the matched BestDevRule-Inspect-VA.

Apply multiplicity adjustment across those three comparisons. Require all three corresponding upper endpoints to be negative before claiming that both paid refitting and inspection add value.

Certified and EB-CS remain mandatory paired analyses of feasibility and protection cost.

This is a deliberate proposed change to the current draft's emphasis. A positive practical result would establish economic performance under the tested conditions. The certified analyses would determine the additional cost of rigorous protection.

If the practical method also fails to beat transfer, the paper should report the limited operational headroom honestly.

---

# 4. What I would retain for *Operations Research*

Your strongest paper is now substantially clearer.

| Contribution | Editorial priority |
| --- | --- |
| Theorem 1 — price of shared-rule learning and exception finding | Central |
| Proposition 3 — exact local minimax benchmark | Central |
| Theorem 1B — protected inspection and finite separation | Central |
| Theorem 2 — adaptation lower bound | Central |
| Proposition 3B — misspecification and nontermination | Main-text negative result |
| Analytical pooled-comparator sensitivity | Strong supplementary result |
| Lemma 3 and proposed support-based power ceiling | Application bridge |
| Theorems 3A and 3B | Separate extensions or appendix |
| LLM involvement | Unnecessary for this paper |

The new comparator finding actually strengthens the intellectual case for an OR-oriented paper, provided you accept the narrower algorithmic claim.

A paper arguing that one named solver defeats tuned alternatives is vulnerable to another tuning grid, another budget or another clever pooling procedure.

A paper establishing **when sharing reduces economic risk, why protection requires additional information, and when the statistical cost of that protection destroys its practical value** has considerably greater durability.

---

# 5. Final release instructions

### Phase 1

**CLOSE — Tier-2 PASS.**

- Preserve all 150 cells and 125,952 roots.
- Preserve Amendment v1.1.
- Correct the dossier's numerical and interpretive statements.
- Add the pooled-grid analytical sensitivity.
- Close the $M=16$ existence question through the shorter-fit corollary.
- Explicitly report that the complete preregistered superiority criterion passed in 0/4 primary comparisons.

### Phase 2

**GO for implementation and protocol repair.**

**HOLD for confirmation execution.**

The release sequence should be:

1. Implement direct centered-cost accumulation and deterministic numerical tests.
2. Prove and validate the tightened inventory interval.
3. Freeze the evidence methods, reference prices, comparators and stopping policies.
4. Conduct development-only calibration and precision planning.
5. Freeze the final methods, manifests, sample sizes and analysis code.
6. Obtain independent read-only release review.
7. Unlock optimization, freeze recommendations, then unlock independent evaluation.

The concrete amendment is available here.

No confirmation networks were simulated during this review, and no repository files were modified.

**My final editorial judgment is that Paper 5 remains a credible *Operations Research* Simulation Area project. Its strongest path now runs through economic theory, exact comparator analysis, explicit negative results and an honest quantification of the cost of statistical protection.**

Paper5_Phase2_DES_Amendment.md
