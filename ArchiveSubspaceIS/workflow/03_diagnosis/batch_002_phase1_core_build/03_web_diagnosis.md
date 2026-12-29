05_plan_fidelity_and_integrity_audit(20261229-111015).md文档

Please respond strictly in **English**.

This is a **concise delta update on our existing `ArchiveSubspaceIS` thread** (`https://github.com/erzhu419/KG_op`, branch `paper8/archive-subspace-is`, pushed `HEAD` `27ffed306318db99304eb7fcb34a9c5ec90af407`; code run SHA `343f1f58`, batch `50d1912e`).

### What We Completed Since Round 1
1. Built the full modular v2.0 Phase 1 codebase (`subspace.py`, `gates_and_estimators.py`, `baselines.py`, `ieee_corrective_opf.py`, `kf49_nonlinear.py`, `supply_recourse.py`, `run_phase1_dev_study.py`) implementing ALL Round 1 upgrades (Real-Time Ramp-Constrained Corrective DC-OPF on official PGLib `case118` + PD heat kernel, unpermuted parity-disjoint `KF49`, `Supply-80` recourse, `M1`/`M1b`/`M2` + Wishart interlacing + antipodal ray k-means++, `Broad×Focused × G-A/G-B/G-C`, exact white-box `omc_structural_trigger_is`, `archive_projected_ce_is`, full 15-arm R&S + near-tie + physical call ledger).
2. Ran two sequential independent `read-only` Codex `gpt-6.3-astra @ ultra` forensic audits: closed all 6 P0 blockers + 7 high-impact P1s -> verified **`P0_COUNT: 0`** (`02_codex_reaudit.md`), fixed 14-line Python 3.10 SHA-256 portability (`91/91` pytest passed), verified `0` bytes diff in frozen Paper 4 (`MetaPrior_FourPillars/`), and kept sealed `IEEE-300` & KF49 `>= 2011-01-01` **strictly untouched**.
3. Executed the **full-scale 3-domain Phase 1 dev study** on our Linux cluster (96 shards, `dev_replays=80`, `null_replays=200`, all 23–24 arms, 36 aligned targets, 27 powered exact-null cells, 30 empirical shift tasks, 16 IEEE-118 $\rho$-curve tasks). Complete verified tables and forensic root-cause diagnostics are in the attached `05_plan_fidelity_and_integrity_audit.md`.

### Key Headline Findings & Three Open Questions for Round 2
- **Strong Core Wins**: `G1` (9/9 unbiasedness PASS) and `G3` (rotation vs axis-aligned PASS: `6.79×/15.19×` on IEEE-118, `3.72×/6.29×` on KF49, `1.57×/3.90×` on Supply-80). Across all 36 aligned tasks at `B=256`, `focused_G_C` achieves **#1 equal-task harmonic `CVaR_99` VRF (`5.71×` vs `4.49×` best single baseline)**; on `IEEE-118`, it beats white-box `OMC` by **`3.40×` (`p_cv`), `8.71×` (`CVaR_99`), and `4.23×` lower R&S regret (`+27.8pp` PCS)** while retaining `3.7×/10.0×` VRF under N-2 topology shifts; on `Supply-80`, it wins **#1/15 in R&S (`97.4%` PCS, `6.27×` lower regret than `OMC`)** and beats `OMC` `1.56×` on `CVaR_99`; on `KF49`, it beats all black-box/archive baselines `3.7×–7.4×` and statistically ties white-box `OMC` in R&S (`0.135` vs `0.131`), while ungated `rot_static` & `as_dis_sym0` blow up **`4.3×–5.6×`** on orthogonal shifts and **`13×–16×`** on exact-null `CVaR_99`!
- **Three Concrete Diagnostic Gaps (Sealed Confirmation Properly HELD)**:
  1. **Gap 1 — `CVaR_99` Exact-Null Tail-Weight Amplification**: All 27/27 exact-null cells pass `CP LCL >= 0.95` (`98.0%–100.0%` abstention) and all 9/9 `p=0.005` cells pass strict `v2` G5, but 12/27 cells fail `U95 <= 1.25`: **7/12 failed at literal `200/200` (`100.0%`) abstention** because `B/(B-n0) = 1.143` (`B=128`) or `1.103` (`B=256`) plus `R=200` bootstrap SE exceeds `1.25`, while **5/12 failed on `1..4/200` false activations** — most strikingly `ieee118-null-0.020 B=512` (`3/200` false activations, `p_raw = 1.131` PASS, yet **`cvar_99 = 2.041`, `U95 = 3.279`** because a single nominal draw with weight $W_i \approx 1/\alpha = 10$ carries `10/488 = 2.05% > 1 - \beta = 1%` of mass!).
  2. **Gap 2 — Secondary-Mode Starvation in `focused_G_C` on `IEEE-118`**: `focused_G_A` (`6.54×` / `6.31×`) beat `focused_G_C` (`5.92×` / `5.62×`) on `IEEE-118` `p_cv` and N-2 shift; on `ieee118-target-5` and `cost_sd=0.18 target-3`, `focused_G_C` won `CVaR_99` (`11.90×` vs `rot_static` `8.28×`) while dropping to `0.76×` on `p_cv` due to starving a low-hit secondary mode.
  3. **Gap 3 — Scorecard / Comparator Positioning & Minor Caveats (`P1-04` IEEE off-trigger balance, `P1-05` SSIS quadratic variant)**.

Please analyze the attached `05_plan_fidelity_and_integrity_audit.md` and give us:
1. **≥2 concrete, principled mathematical/algorithmic remedies** for **Gap 1** (e.g., $h_{\min}=4$ at $n_0=24$, pilot-evidence-adaptive defensive floor $\alpha(h)$ preserving exact Theorem 1 unbiasedness, and a formal theoretical characterization of the `(1-\beta)` vs `\alpha` CVaR weight-saturation threshold!) and **Gap 2** (principled prior-preserving shrinkage floor inside `G-C` without per-domain tuning).
2. **Honest strategic assessment** of whether this 3-domain phase diagram (`IEEE-118` beats OMC `3.4×/8.7×`, `KF49` OMC wins exact linear-trigger `p` while `AS-DIS-GC` wins all black-box/archive baselines & ties OMC in R&S, `Supply-80` Theorem 3 explains the `~2×` `p` ceiling while `AS-DIS-GC` wins `CVaR` & #1/15 R&S) makes the *Operations Research* paper **stronger** under our title *"When Should a Simulation Archive Guide Rare-Event Sampling?"*
3. **Exact statistically valid Dev-to-Confirmation promotion criteria** (replacing the infeasible `B=128, R=200, U95<=1.25` artifact without lowering rigor) and a clear checklist of what MUST be fixed in Phase 2 dev before unlocking sealed `IEEE-300` & KF49 `2018–2025` confirmation!

# Round 2 — Independent OR Referee Verdict

**GO_PHASE2_DEV | HOLD_SEALED_CONFIRMATION**

The scientific direction has strengthened substantially. I would retain the title *When Should a Simulation Archive Guide Rare-Event Sampling?*

However, independent execution of the pinned code reveals that **both proposed root-cause diagnoses need correction**. I also derived a finite-sample CVaR safety bound that numerically clears all 27 exact-null cells under a revised threshold schedule.

I verified the attached dossier against [HEAD 27ffed30](https://github.com/erzhu419/KG_op/commit/27ffed306318db99304eb7fcb34a9c5ec90af407), reconstructed the IEEE archive from [run SHA 343f1f58](https://github.com/erzhu419/KG_op/commit/343f1f58b407a5af2ae3838728d718c8a821e12e), and independently replayed the three problematic IEEE cases.

**Deliverables**

- ArchiveSubspaceIS_R2_delta.md — Full mathematical derivations, diagnostics and promotion protocol.
- ArchiveSubspaceIS_R2_bounds.py — Reproducible 27-cell analytical safety calculations.
- ArchiveSubspaceIS_R2_replay.py — Independent IEEE replay and counterfactual diagnostics.

No sealed data were accessed.

---

# 1. Gap 1 — CVaR exact-null amplification

## 1.1 The actual failure mechanism

I reproduced the worst IEEE exact-null result precisely.

| Metric | Independent replay |
| --- | --- |
| Probability MSE/MC | 1.13080 |
| CVaR MSE/MC | **2.04126** |
| CVaR bootstrap U95 | **3.27932** |
| False activations | 3/200 |

All three activations had exactly $H=3$.

The true CVaR was 133.863.

| Replay | Positive-loss weight sum | Largest positive-loss weight | Estimated CVaR | Squared error |
| --- | --- | --- | --- | --- |
| 25 | 10.225 | 9.017 | 125.08 | 77 |
| 73 | **0.182** | 0.163 | **3.88** | **16,895** |
| 127 | **1.660** | 1.110 | **40.51** | **8,714** |

**The two underfilled tails account for 99.70% of activated squared error.**

The replay containing the weight-9 observation actually produced the smallest error.

Your proposed saturation mechanism exists mathematically, but the observed failure is predominantly caused by **insufficient importance-weighted positive-loss mass**, driving the fitted RU threshold to zero.

This distinction changes the recommended remedy.

## 1.2 Formal characterization

Let $t=1-\beta=.01$, $n=B-n_0$, and $m=nt$.

Two separate failure regimes exist:

- **Single-observation saturation:** $W_{\max}\ge m$ can allow one observation to fill the entire empirical tail.
- **Tail underfill:** $\sum_{L_i>0}W_i<m$ forces $\hat\eta=0$ and

$$
\widehat C=\frac{\sum_i W_iL_i}{nt}.
$$

Because $W_i\le1/\alpha$, a sufficient condition excluding single-observation saturation is

$$
\boxed{\alpha>\frac{1}{n(1-\beta)}}.
$$

| Budget | Final draws | Required defensive floor |
| --- | --- | --- |
| 128 | 112 | 0.8929 |
| 256 | 232 | 0.4310 |
| 512 | 488 | 0.2049 |

Consequently, $\alpha=.25$ excludes saturation only at $B=512$. It does not independently guarantee adequate tail coverage.

## 1.3 Ranked remedies

**First choice — change the activation threshold.**

| Budget | Pilot | Recommended $h_{\min}$ | Worst-case false activation at $p=.02$ |
| --- | --- | --- | --- |
| 128 | 16 | 3 | 0.3685% |
| 256 | 24 | **4** | 0.1234% |
| 512 | 24 | **4** | 0.1234% |

At 24 probes, moving from three to four hits reduces false activation by **9.58×**.

Importantly, both problematic aligned IEEE cases retained activation in all 160 independently replayed trials under this revised rule.

**Second choice — evidence-adaptive defensive sampling.**

Test the following challenger:

$$
\alpha(H)=
\begin{cases}
1 & H<h_{\min},\\
0.25 & h_{\min}\le H\le5,\\
0.10 & H\ge6.
\end{cases}
$$

This preserves exact probability unbiasedness because the proposal remains pilot-measurable and integration draws remain independent.

Evaluate both underfill and saturation frequencies. Do not claim a $6.25\times$ CVaR MSE guarantee from the squared weight cap.

---

# 2. A stronger replacement theorem for G5

This is the most valuable theoretical development from Round 2.

For nonnegative losses, the empirical weighted RU minimum can be represented as

$$
\widehat C=\sum_i a_iL_i,
\qquad
0\le a_i\le\frac{W_i}{nt},
\quad \sum_i a_i\le1.
$$

Any unfilled mass is allocated to zero.

By convexity,

$$
(\widehat C-C)^2
\le
C^2+\frac1{nt}\sum_iW_i(L_i^2-2CL_i)_+.
$$

Therefore, every correctly weighted active proposal satisfies

$$
\boxed{
\operatorname{MSE}_{\rm active}
\le A=C^2+\frac{E_P[(L^2-2CL)_+]}{t}
}
$$

regardless of its sign allocation or defensive fraction.

Let $M_k$ denote the actual finite-sample nominal RU MSE with $k$ observations, and $a=P(H\ge h_{\min})$.

Then

$$
\boxed{
\frac{\operatorname{MSE}_{\rm gated}}{M_B}
\le
\frac{(1-a)M_{B-n_0}+aA}{M_B}
}
$$

This covers saturation, underfill and fitted-threshold bias simultaneously.

### Independent numerical evaluation

Using the implemented exact-null distributions and $h=(3,4,4)$, I obtained the following worst bounds across the three registered probabilities.

| Domain | B=128 | B=256 | B=512 |
| --- | --- | --- | --- |
| IEEE-118 CVaR | **1.230** | 1.202 | 1.184 |
| KF49 CVaR | 1.152 | 1.112 | 1.068 |
| Supply-80 CVaR | 1.209 | 1.160 | 1.110 |

| Safety metric | Worst calculated bound |
| --- | --- |
| p_raw | 1.18154 |
| p_cv | 1.18231 |
| cvar_99 | **1.22971** |
| Minimum theoretical abstention | 99.6315% |

**All 27 cells numerically clear 1.25 under the revised schedule.**

IEEE uses finite analytical sums. KF49 and Supply-80 involve numerical quadrature, whose integration errors still require rigorous enclosure before claiming a formal certificate.

These calculations do not retroactively change the original empirical 15/27 result.

---

# 3. Gap 2 — Secondary-mode starvation

## 3.1 The current diagnosis is inconsistent with the implementation

The [actual G-C implementation](https://github.com/erzhu419/KG_op/blob/343f1f58b407a5af2ae3838728d718c8a821e12e/ArchiveSubspaceIS/src/archive_subspace_is/gates_and_estimators.py#L133-L176) returns

$$
\pi_{j+}=b_ju_j,\qquad
\pi_{j-}=b_j(1-u_j).
$$

Consequently,

$$
\boxed{\pi_{j+}+\pi_{j-}=b_j}
$$

for every pair, regardless of pilot evidence.

The fitted IEEE pair masses are

$$
b=(0.13875,\ 0.25180,\ 0.60946).
$$

Shrinking these totals toward the archive prior again would have no effect.

### Independent replay evidence

| Case | Reproduced p_cv | Reproduced CVaR | Zero-hit pair trials | Their share of probability SSE |
| --- | --- | --- | --- | --- |
| cost_sd=.18, target 3 | 0.757× | 11.900× | 2/80 | **0.011%** |
| IEEE target 5 | 1.533× | 17.844× | 5/80 | **2.85%** |

On target 3, the two largest probability errors contributed 56.3% of total squared error. Every pair received pilot hits in both trials.

The more credible explanation is **misallocation of fixed archive pair masses under target-specific changes in mode importance**.

## 3.2 Counterfactual density experiment

I evaluated the proposal densities against the same independent 40,000-row nominal bank for each task, averaging over the 80 realized pilot decisions.

These figures measure raw per-draw VRF, excluding the pilot tax and fitted control.

| Allocation strategy | Target 3 | Target 5 |
| --- | --- | --- |
| Original G-C | 1.759× | 2.436× |
| G-C pair totals + G-A signs | 1.766× | 2.450× |
| **G-A pair totals + G-C signs** | **2.225×** | 2.584× |
| 50% blended pair totals + G-C signs | 2.034× | 2.551× |
| **Square-root archive masses + G-C signs** | 2.111× | **2.632×** |
| 25% symmetric proposal mixture | 1.664× | 2.321× |

The intervention on pair totals is substantially more promising than changing sign floors.

## 3.3 Recommended Phase 2 candidates

### Candidate C1 — Square-root archive weighting

$$
\boxed{
b'_j=\frac{\sqrt{b_j}}{\sum_k\sqrt{b_k}}
}
$$

Keep the G-C sign probabilities unchanged.

This has no domain-specific hyperparameters and corresponds to the midpoint between archive and uniform allocation in log-weight space.

### Candidate C2 — Hierarchical mass adaptation with G-C orientation

Let $a_j=\pi^A_{j+}+\pi^A_{j-}$. Set

$$
b'_j=\frac12b_j+\frac12a_j,
$$

$$
\pi'_{j+}=b'_ju_j,\qquad
\pi'_{j-}=b'_j(1-u_j).
$$

This retains at least half the original pair mass while adapting to target evidence.

**My preference is C2 as the primary challenger and C1 as the parameter-free alternative.** Keep original G-C as the frozen reference. Validate all three jointly across domains.

---

# 4. Does the three-domain phase diagram strengthen the OR paper?

**Yes. Substantially.**

The observed results support a more interesting paper than universal algorithmic dominance.

| Regime | Scientific interpretation |
| --- | --- |
| IEEE corrective OPF | Initial overloads provide incomplete information about downstream corrective severity. Archive learning has substantial incremental value. |
| KF49 | Known structural triggers provide strong competing information. Archive transfer remains competitive for nonlinear severity and decisions. |
| Supply-80 | Probability estimation and decision-relevant severity estimation favor different proposals. |
| Orthogonal shifts | The value of gating emerges through avoidance of negative transfer. |

However, four headline corrections are mandatory.

1. **The 1.99× Supply ceiling is currently misattributed.** The [diagnostic routine](https://github.com/erzhu419/KG_op/blob/343f1f58b407a5af2ae3838728d718c8a821e12e/ArchiveSubspaceIS/scripts/run_phase1_dev_study.py#L231-L247) evaluates the static archive proposal. It cannot directly bound gated, cross-fitted p_cv.
2. **KF49 OMC is a covering-union sampler.** Its current trigger sum is approximately $4\bar\Phi(1.7)=0.1783$, compared with an actual mean event probability around 0.0089. Liquidation requires two calls and nonlinear excess. Add a stronger pair-intersection OMC comparator.
3. **Reconcile the 4.49× best-baseline claim.** The rounded domain tables reconstruct the following equal-task harmonic scores.
  | Method | CVaR VRF |
| --- | --- |
| G-C | 5.709× |
| G-B | 5.631× |
| Sym0 | **4.679×** |
  G-C's descriptive first place survives. The advantage over G-B is only approximately 1.4%.
4. **A confidence interval containing zero does not establish equivalence.** The KF49 R&S result supports an inconclusive difference. Introduce a prespecified operational equivalence margin before claiming a statistical tie.

The decisive additional experiment should predict **when archive transfer is beneficial using information available before target outcomes**, then validate that prediction on independent tasks.

---

# 5. Exact Dev-to-Confirmation promotion criteria

## G5 — Preserve the 1.25 threshold

I would reject both automatic relaxation to $B/(B-n_0)+\delta$ and simply increasing the replay count to 500.

At $h=4,n_0=24,p=.02$, even 500 replays have a **53.9% probability of observing zero false activations**.

Instead, preregister the following protocol.

| Requirement | Acceptance condition |
| --- | --- |
| Exact-null independence | Verified against the realized fitted subspace |
| Abstention | One-sided 95% CP lower bound ≥95% in every cell |
| Probability safety | Analytical raw and clipped-CV bounds ≤1.25 |
| CVaR safety | Validated finite-sample model upper bound ≤1.25 |
| Implementation verification | Independent activation-stratified simulations |
| Empirical shifts | Separately reported with uncertainty |

For stratified simulation, condition on $H=k$. Under the exact null, the $k$ hit positions form a uniformly distributed subset of the pilot positions. Generate these conditional histories, run the actual gate and fresh integration, then recombine using exact binomial probabilities.

This directly investigates rare activation states without spending nearly the entire experiment on fallback.

## Phase 2 mandatory checklist

- Freeze a prospective v2.1 manifest while preserving original G2/G4/G5 failures.
- Implement $h=(3,4,4)$ and the adaptive-$\alpha$ challenger.
- Compare G-C, C1 and C2 on fresh development tasks and archive draws.
- Validate numerical error bounds for all 27 safety cells.
- Correct the static-versus-gated leakage attribution.
- Include G-A and G-B in the R&S comparison.
- Fix P1-04 and P1-05 before confirmation.
- Establish one frozen winner using independent paired evaluation.

### P1-04 — IEEE balance

I additionally checked 480,000 nominal IEEE observations across the 12 development tasks.

All 145,610 off-trigger rows violated at least one generator bound under the initial proportional AGC allocation. Corrective optimization found **zero additional severe overloads** in these rows.

The observed impact is reassuring, but the shortcut lacks a general feasibility certificate. Require a feasible redispatch witness or execute recourse. Expand the OMC support accordingly.

### P1-05 — SSIS

Implement the published componentwise transformation and exact Jacobian before confirmation. Retain the quadratic variant under its own name. The published CVaR method also specifies tail-risk-specific calibration. [arxiv.org](https://arxiv.org/pdf/2106.10236?utm_source=chatgpt.com)

---

# 6. Final convergence block

YAML

```
round: 2
reviewed_head: 27ffed306318db99304eb7fcb34a9c5ec90af407
run_sha: 343f1f58
batch: 50d1912e

P0:
  - Correct CVaR underfill versus saturation diagnosis.
  - Correct G-C fixed-pair-mass starvation diagnosis.
  - Validate revised finite-sample G5 safety bounds.
  - Correct Supply leakage attribution and comparator claims.
  - Freeze prospective v2.1 promotion criteria.

P1:
  - Evaluate square-root and adaptive pair allocation.
  - Implement stratified activation verification.
  - Repair IEEE off-trigger feasibility.
  - Implement faithful published SSIS.
  - Strengthen KF49 structural comparator.
  - Extend R&S comparisons to G-A and G-B.

P2:
  - Report tail-fill and per-mode second-moment diagnostics.
  - Quantify archive amortization and task-level uncertainty.
  - Validate a prospective transfer-benefit predictor.

new_direction_proposed: false
substantial_methodological_refinement: true
disagreement_status: OPEN_ON_CAUSAL_DIAGNOSES_AND_PROMOTION
research_direction: STRONGLY_SUPPORTED
phase_2_dev: GO
sealed_confirmation: HOLD
goal_achieved: no
verdict: GO_PHASE2_DEV_FIX_FIRST
```

ArchiveSubspaceIS_R2_delta.mdArchiveSubspaceIS_R2_bounds.pyArchiveSubspaceIS_R2_replay.py

ChatGPT 可能会出错。请核查重要信息。
