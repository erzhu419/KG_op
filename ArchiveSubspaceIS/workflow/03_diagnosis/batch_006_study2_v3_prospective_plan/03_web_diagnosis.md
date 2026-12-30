01_handoff(20261230-034751).md文档

Please respond strictly in **English**.

This is our **Round 6 Pre-Build Design Review on our existing `ArchiveSubspaceIS` thread** (`https://github.com/erzhu419/KG_op`, branch `paper8/archive-subspace-is`, pushed at `HEAD`).

### Strict Custody Guarantee (Study 1 Remains Permanently Frozen)
- Study 1 (`confirm_v1.1b`, release `14ac04dc8908cfb9348d144880ae72bc534d6a69`, `IEEE-300` + `KF49 2018–2025`, `C1/C5 PASS, C2–C4 FAIL`, completed receipt `5487ed5c...`) is **permanently closed and will NEVER be re-run, re-tuned, or altered** (`0 bytes diff` to `src/archive_subspace_is/*`, `scripts/run_sealed_confirmation.py`, all `protocol_manifest_confirm_v1*.json`, and `MetaPrior_FourPillars/` tree `4c433236...`).
- We first executed your standalone read-only script `ArchiveSubspaceIS_R5_geometry.py` (`python -B -`) on the untouched cluster `confirm_v11b_live` banks; all SHA-256 digests matched (`prepared.json = c045b801...`, `code_sha = ba6e4ccf...`, both `.npz`), revealing a stark archive geometry contrast (`batch_005/07_exploratory_archive_geometry_table.md`):
  - `ieee300` ($d=191, k=3$): effective coordinate count **`6.11` (`3.20%` of $d$)**, $C_3 = 0.5081$, $C_8 = 0.8287$ ($C_{\max} = 0.8478$), score share **`0.9412`**.
  - `kf49_2018_2025` ($d=49, k=3$): effective coordinate count **`22.12` (`45.13%` of $d$)**, $C_3 = 0.1709$ ($C_{\max} = 0.2293$), $C_7 = 0.4616$, score share **`0.7312`**.

### Why We Propose ONE Final Prospectively Pre-Registered Study 2 (`v3`: `B1 + B2 + B3`) Before Writing
Before entering *Operations Research* manuscript drafting, the user authorized **one final strictly prospective Study 2** (strictly in NEW additive modules, on **brand-new, never-touched external domains**, ZERO reuse of `IEEE-300`, `KF49 2018–2025`, or forbidden `KF49 2011–2017`) that turns Study 1's three diagnostic discoveries into an actionable methodology derived directly from your Round 5 Exposition Lemma identity $\mathbb{E}_Q[(W_q g)^2] = \mathbb{E}_P[W_q g^2]$ on stored nominal archive draws (**zero target simulations, zero arbitrary leverage thresholds**):
1. **`B2` (`v3_auto` — Archive-LOAO Geometry-Adaptive Basis Selection)**: Leave-One-Archive-Task-Out evaluation of $\widehat{R}_{\mathrm{cvar}}$ comparing `{Rotated Wishart R, Archive-Selected Coordinate Axes A}` strictly on the 12 offline archive tasks (10% parsimony hysteresis defaulting ties to `R`; zero target calls; exact-null invariance preserved).
2. **`B1` (Objective-Decoupled Probability Gate + Adaptive Unbiased CV Bound + Safe Shared-Budget $\alpha^\star$)**:
   - Adaptive unbiased other-fold cross-fitted CV slope $\hat\beta_{\mathrm{fold}} = \mathrm{clip}(\hat\beta_{\mathrm{OLS}}, 0, \min(1, \hat p_{\mathrm{other}}))$ (lifting the `0.01` hard cap safely).
   - `v3_decoupled`: archive LOAO break-even gate $\overline{R}_{p,\mathrm{cv}}(U^\star, 0.10; B) < 1.0$ abstains to nominal MC (`1.00×`, zero pilot waste) for `p` on common-loss regimes while keeping full `CVaR_99` IS.
   - `v3_joint`: for simultaneous single-sample `(p, CVaR_99)` estimation, picks the smallest offline $\alpha^\star \in \{0.10, 0.25, 0.50, 0.75, 1.00\}$ satisfying $\overline{R}_{p,\mathrm{cv}}(U^\star, \alpha^\star; B) \le 1.15$, automatically preserving $\alpha^\star = 0.10$ on rare domains and tightening $\alpha^\star$ on common-loss domains while strictly tightening Theorem 1 & Theorem 5 exact-null certificates.
3. **`B3` (Three Brand-New Unseen Prospective Testbeds on HPC `node001–node006`)**:
   - **Domain 2A**: Official `PGLib-OPF v23.07` `pglib_opf_case200_activ.m` (200-bus synthetic Illinois grid, NOT yet downloaded or inspected!), with archive-only volatility calibration yielding **`2A-Rare`** ($p_{\mathrm{arch}} \in [0.015, 0.035]$ + 6 non-tie-saturated reserve policies for R&S + N-2 shift + exact nulls) and **`2A-Common`** ($p_{\mathrm{arch}} \in [0.25, 0.35]$).
   - **Domain 2B**: **`Supply-120-NL`** (`d = 120`, unseen oblique coupled multi-echelon network recourse LP with piecewise-convex emergency expediting — NO analytical white-box `OMC` exists; 48-task black-box R&S + coast-reversal shift + exact nulls).
   - **Study 2C**: **Continuous Subspace-Rotation Angle Sweep** ($\theta \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ, 60^\circ, 75^\circ, 90^\circ\}$ via orthogonal $Q(\theta) \in O(120)$ on `Supply-120-NL`, directly testing genuine within-regime predictor discrimination across intermediate angles $15^\circ\text{--}75^\circ$ where benchmark-membership rules fail).

### Requested Round 6 Pre-Build Audit (Attached: `01_handoff.md`)
Please answer the 5 technical vetting questions in Section 5 of the attached blueprint BEFORE we write any code or download `case200_activ`:
1. **`B2` Archive LOAO**: Symmetric `q_sym` vs half-split sign-focused `q_signed`, and any finite-sample `W * g^2` variance traps when comparing rank $k \approx 2\text{--}5$ vs $m \approx 6\text{--}8$?
2. **`B1` Adaptive CV & Safe $\alpha^\star$**: Any exact-null variance failure mode in $\hat\beta_{\mathrm{fold}} \in [0, \min(1, \hat p_{\mathrm{other}})]$ at $p = 0.005$ (should we cap/shrink differently?), and is $\overline{R}_{p,\mathrm{cv}}(\alpha) \le 1.15$ sound?
3. **`2A` Archive-Only Calibration & Policy Separation**: Any leakage or operational edge cases in calibrating `rel_sigma` and verifying non-saturated policy separation strictly on archive tasks?
4. **`2B` `Supply-120-NL` & `2C` Continuous-Angle $Q(\theta)$**: Any math bugs in orthogonal principal-angle rotation or missing black-box comparators / gate tightening for `S2-1..S2-5`?
5. **Pre-Build Verdict & Any P0 Fixes Before Codex Implementation**: Give us concrete, surgical fixes so we build Study 2 once, pass `read-only` Codex audit + rehearsal, run single-shot prospective HPC confirmation cleanly, and immediately move to *Operations Research* manuscript drafting.

# Round 6 — Pre-build design verdict

**CONDITIONAL GO for Study 2. Revise the blueprint before implementation.**

I support the additional prospective study. It addresses three genuine weaknesses identified by Study 1 and offers an opportunity to advance the paper from empirical diagnosis to an actionable sampling methodology.

However, I identified **six P0 design corrections**, including two implementation traps, a replacement exact-null variance proof, and a substantially stronger construction for the continuous-angle experiment.

I verified the [Round 6 blueprint at HEAD 10cc1013](https://github.com/erzhu419/KG_op/commit/10cc1013763ccf0311aaa0f68ad0dd709f6bf57c), which matches the attachment, and reviewed the relevant frozen source. No new dataset was accessed, no simulation was executed, and no repository files were modified.

**Full mathematical review and proposed preregistration wording:** ArchiveSubspaceIS_R6_prebuild.md

---

## 1. B2 — Approve archive LOAO with corrected risk estimation

### Choose symmetric square-root-mass proposals

Use q_sym_sqrt as the primary archive selector. Retain half-split signed proposals as sensitivity diagnostics.

The symmetric proposal provides a common reference for comparing representations without introducing a second noisy sign-learning problem. However, its risk remains a **surrogate for deployed performance** because the actual focused pilot produces random signed proposals.

In particular,

$$
\mathbb E_\Pi[1/q_\Pi(y)]
\geq
1/\mathbb E_\Pi[q_\Pi(y)].
$$

Averaging proposal densities can underestimate the second moment associated with random pilot histories.

### Correct the finite-sample variance estimator

Your proposed subtraction of $\hat\mu_g^2$ introduces finite-sample bias. Preserve antithetic pairs and use an independent-pair U-statistic.

For evaluation-pair means $z_j$ of $g-b$, define

$$
D=\frac{(\sum_jz_j)^2-\sum_jz_j^2}{G(G-1)}.
$$

Estimate the two variance components by

$$
N_Q=\overline{W(g-b)^2}-D,\qquad
N_P=\overline{(g-b)^2}-D.
$$

Pool the two split directions before dividing within each task.

**Freeze these additional rules:**

- Retain the 10% switching margin and require at least seven of twelve archive-task wins.
- Use identical evaluation rows across candidates.
- Record pair-level contribution concentration and effective sample size.
- Never trim adverse observations or silently discard difficult folds.
- Treat unresolved comparisons as explicit fallbacks.

With six mode pairs, you can additionally evaluate all $2^6=64$ extreme sign configurations to obtain a worst-case empirical second-moment sensitivity envelope at zero additional simulation cost.

## 2. B1 — Keep the adaptive CV cap, replace its proof

Your weighted adaptive cap is conditionally unbiased with proper opposite-fold fitting.

The proposed justification for exact-null safety is incorrect. At $B=128$, one weight-10 event among 56 training observations permits a cap of

$$
10/56=0.1786.
$$

Fortunately, **you do not need to introduce additional shrinkage.**

### New adaptive-CV variance identity

Let $X=W1_E$, $V=W-1$, $v=\operatorname{Var}(V)$, and let $b$ be the random training-fold slope. With two independent integration halves of size $\ell=n/2$,

$$
\begin{aligned}
n\operatorname{Var}(\hat p_{\rm cv}\mid\Pi)
={}&\operatorname{Var}(X-\mathbb E[b]V)\\
&+v\operatorname{Var}(b)\\
&+\ell\operatorname{Cov}(b,\bar V)^2.
\end{aligned}
$$

The final two terms are precisely the slope-training penalties omitted by the blueprint's fixed-coefficient risk calculation.

Using $0\le b\le\bar X$, I derived the following replacement exact-null bound:

$$
F=
1+\frac{v}{1-p}
\left(1+2p+\frac{2(1+v-p)}{\ell}\right).
$$

After accounting for binomial activation and pilot expenditure,

$$
\boxed{
R_{\rm cv}\le
\frac{B}{B-n_0}
\left[1+\Pr(H\ge h)(F-1)\right]
}
$$

For the original schedule, $\alpha\ge0.10$ and $p\le0.02$, this gives **$R_{\rm cv}<1.209$** under the structural-null assumptions.

| Budget | Original $h$ | Bound at $p=.020$ | Bound at $p=.035$ | At $p=.035,\ h=4$ |
| --- | --- | --- | --- | --- |
| 128 | 3 | 1.197 | 1.403 | 1.173 |
| 256 | 4 | 1.119 | 1.220 | 1.220 |
| 512 | 4 | 1.063 | 1.152 | 1.152 |

Keep the existing schedule for the registered exact-null controls. If extending probability certification through $p=.035$ is essential, preregister h=(4,4,4) for v3.

The fitted-CVaR certificate remains loss-law-specific. Increasing $\alpha$ does not automatically tighten its existing analytical bound.

### Change the joint defensive-weight rule

I recommend

$$
\boxed{
\alpha^\star=
\arg\min_{\alpha\in\mathcal A}
\overline R_{\rm hinge}(\alpha)
\quad\text{subject to}\quad
\overline R_{p,\rm cv}(\alpha)\le1.15
}
$$

Include full-budget, zero-pilot MC as the $(1,1)$ risk option.

The 1.15 criterion is an archive screening margin. I constructed a counterexample respecting your actual integration radius cap of 3 and scale of 1.15. At $p=.30,\ B=256,\ \alpha=.75$, even the oracle CV slope can have relative MSE **at least 1.316** under an unrelated target.

Therefore, avoid claiming unconditional safety under distribution shift.

Also distinguish the separate-request and joint-request budgets. Two independent $B$-call services cost $2B$ when both are requested.

## 3. Domain 2A — Calibration and policy separation

Three mandatory corrections are needed.

**Independent calibration bank.** Use separate archive calibration days and shocks, disjoint from the twelve LOAO tasks. Calibrating volatility on all twelve and subsequently holding individual tasks out introduces indirect dependence.

**Bisection validity.** Under affine demand perturbations, fixed dispatch constraints and a feasible nominal operating point, the zero-loss region is convex. Each outward ray therefore has a monotone exceedance indicator. Use identical shocks throughout bisection and freeze an explicit unreachable-band failure policy.

**Critical policy-evaluation bug risk.** The [inherited OPF evaluator](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/ieee_corrective_opf.py#L414-L440) evaluates additional policies only on scenarios where the base policy incurs positive blackout loss.

Regional reserve reallocations can violate that assumption and silently bias even MC and oracle policy values.

Either prove every policy expands the base feasible region or evaluate every policy on every scenario. Recheck OMC support accordingly.

For R&S, require calibration evidence of different best policies across operating days. Large gaps alone can produce a trivial, universally dominant winner.

## 4. Supply-120-NL and the continuous-angle experiment

### Supply-120-NL

Approve the new domain with these specifications:

- Use convex piecewise-linear epigraph costs for an LP. A quadratic optimization objective creates a QP.
- Guarantee complete recourse and a genuine zero-loss region.
- Register an independent rare-rate calibration procedure.
- Add a fixed 50/50 defensive R/A mixture, coordinate-projected CE and an archive-only policy-selection baseline.
- Describe the setting as having no supplied tractable exact trigger. Avoid asserting that analytical structural proxies cannot exist.

### The most promising advancement — an exact continuous information-loss experiment

Your square orthogonal rotation preserves the nominal distribution. It does **not** guarantee independence at $90^\circ$ for a general full-dimensional recourse simulator.

I recommend an augmented rotation.

Let $S$ span the union of the frozen rotated and coordinate candidate bases. Generate independent auxiliary Gaussian coordinates $\xi\sim N(0,I_r)$, where $r=\dim S$, and feed the unchanged simulator

$$
\boxed{
X_\theta=(I-SS^\top)Z+
S\left(\cos\theta\,S^\top Z+\sin\theta\,\xi\right).
}
$$

This construction guarantees:

- Exact nominal $N(0,I_{120})$ inputs at every angle.
- Identical nominal loss distributions across angles.
- Exact baseline recovery at $0^\circ$.
- Genuine independence from both candidate sampling frames at $90^\circ$.
- Zero additional simulator calls.

### New potential OR theorem

Using Gaussian conditioning and Jensen's inequality, I establish in the attached review that the best attainable projected variance increases weakly as the angle grows:

$$
\theta_1\le\theta_2
\implies
J_{\theta_1}^2-\mu^2
\le
J_{\theta_2}^2-\mu^2.
$$

The result also extends to the optimal defensive proposal.

**This is potentially the strongest new theoretical contribution of Study 2.** It gives a controlled information-loss mechanism connecting the Round 5 exposition lemma to an experimentally testable transfer boundary.

It does not require the realized learned estimator's VRF to be monotone.

## 5. Revised S2-1 through S2-5 scorecard

| Gate | Recommended binding specification |
| --- | --- |
| **S2-1** | Holm-adjusted integrity, RU ordering and expectation checks, weight identities, adaptive-CV proof and all routing branches. |
| **S2-2** | Paired lower bounds on efficiency relative to both R and A ≥0.90, and CVaR LCL95 >1.5 versus MC in every regime. Make aggregate ranking descriptive. |
| **S2-3** | Preserve the proposed joint performance floors with confidence bounds. Treat selection of $\alpha=.10$ as a diagnostic prediction. |
| **S2-4** | Significant paired regret improvement versus MC on both decision panels. Require adjusted evidence for stronger all-comparator dominance claims. |
| **S2-5** | Named exact-null certification, empirical shift protection, intermediate-angle AUC ≥0.80 and evidence of discrimination within individual angles. |

Two statistical traps deserve emphasis.

**Selector replication.** Twelve archive tasks produce one final representation choice per archive. Three regimes therefore provide at most three selector decisions unless independent archive blocks are generated. Restrict claims accordingly or preregister additional independent archive blocks.

**Predictor confounding.** Eight matched base tasks across seven angles produce eight independent task clusters. Furthermore, angle membership alone may predict transfer success. For a strong inference claim, increase the independent task count prospectively and require within-angle concordance above chance, using task-clustered uncertainty.

## 6. Final custody and release ruling

One especially important repository issue must be resolved before implementation.

The [frozen Study 1 source-digest function](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py#L182-L189) recursively hashes Python files under ArchiveSubspaceIS/src/.

**Adding new v3 modules at the proposed paths would change the recomputed Study 1 digest**, despite zero modifications to existing files.

Place the entire new implementation under an isolated ArchiveSubspaceIS/study2/ tree, with separate source enumeration, tests, manifests and reservation registry.

---

## Structured convergence block

YAML

`verdict: CONDITIONAL_GO_STUDY2_V3
study1_status: PERMANENTLY_CLOSED
study1_reruns: 0
study2_scientific_direction: APPROVED
study2_blueprint_as_written: REVISE_REQUIRED
implementation: GO_AFTER_P0_DESIGN_LOCK
case200_download: HOLD
live_execution: HOLD_PENDING_AUDIT_AND_REHEARSAL
additional_post_study2_tuning: REJECTED
new_direction_proposed: true
new_direction: Gaussian_information_loss_rotation
disagreement_status: RESOLVED_SUBJECT_TO_P0_AMENDMENTS
goal_achieved: no`

**My strategic recommendation:** build Study 2 once after these corrections, freeze it, execute it prospectively, and move to manuscript drafting regardless of whether every performance gate passes.

Study 1 establishes the empirical boundary. Study 2 should establish whether an archive can identify that boundary before target simulation and whether the resulting decision improves resource allocation. That is a substantially stronger *Operations Research* contribution than another round of estimator optimization.

ArchiveSubspaceIS_R6_prebuild.md

ChatGPT 可能会出错。请核查重要信息。
