05_plan_fidelity_and_integrity_audit(20261229-152804).md文档

Please respond strictly in **English**.

This is a **concise delta update (Round 3) on our existing `ArchiveSubspaceIS` thread** (`https://github.com/erzhu419/KG_op`, branch `paper8/archive-subspace-is`, executed Phase 2 `v2.1` code SHA `e4e410bdacdde3bc27279b340cf004e4ef458a64`, dossier commit pushed at `HEAD`; cluster batch `phase2_dev_v21`, fresh `suite_seed=2027`, `stream_seed=20261230`).

### What We Completed Since Round 2
1. Implemented every Round 2 / `v2.1` deliverable cleanly (`152/152` tests pass on Python 3.10.14 & 3.12; independent `read-only` Codex `gpt-6.3-astra @ ultra` re-audit verified `P0_COUNT: 0`), including Theorem 5 exact-null certification (`h=(3,4,4)`), 250-replay/stratum verification, pair-mass upgrades (`G_C_sqrt`, `G_C_adapt`, `G_C_adapt_alpha`), literal published Deo & Murthy (2021, `arXiv:2106.10236`) Algorithm 1 SSIS (`deo_murthy_ssis_published`), white-box `omc_kf49_pair_intersection`, full 20-arm R&S with tie-aware metrics, and replay-disjoint prospective transfer-benefit predictor.
2. Completed the full 96-shard Phase 2 (`v2.1`) fresh dev sweep (`suite_seed=2027`) on cluster (`node001–node006`). Sealed confirmation (`pglib_opf_case300_ieee.m`, KF49 `>= 2011`) remains **100% locked** (`MetaPrior_FourPillars/` bit-exact `4c433236`).

### Headline Results & Exact Forensic Root Causes (Full Tables in Attached Dossier)
- **What succeeded decisively**:
  - **Theorem 5 Exact-Null Certificate + Stratified Verification**: **27/27 PASS** (`max cvar_99_upper = 1.2297 < 1.25`), and **108/108** stratified verifications (27 cells × 4 candidates, 250 replays/stratum, orthogonality error `6.58e-17`) sit strictly within Theorem 5 bounds (`max = 1.2102 < 1.2297`).
  - **Pair-mass upgrades worked**: `focused_G_C_sqrt` (`5.52× / 11.81×`) and `focused_G_C_adapt` (`5.51× / 11.82×`) gained `+1.0×` CVaR VRF over `focused_G_C_h344` (`10.82×`) on fresh IEEE-118, cleared `LCL95 > 1.0` vs `archive_projected_ce_is` (`1.111 / 1.107`), crushed white-box `OMC` (`2.13×`) and literal Deo–Murthy Algorithm 1 (`0.13× / 0.38×`), and placed #1/20 on IEEE-118 near-tie R&S (`tie_reg=0.000, PCS_tol=100%`).
  - **Replay-disjoint transfer predictor (`n=75`, `0` undefined)**: `B=256` **AUC = 0.9796, Accuracy = 98.7% (74/75), Positive-VRF Precision = 100.0%**.
  - **Adversarial shifts (`kf49`, `supply80`)**: Ungated `rot_static` / `as_dis_sym0` exploded to `2.74×–5.00×` MC MSE, while gated DIS abstained `100%` (`1.01×–1.16×` MC MSE).
- **Exact root cause of all remaining promotion-gate failures (3 clean, distinct causes — zero bugs)**:
  1. **Substantive method cause (causes `G2 cross_domain/lcl95_vs_sym0`, `G3 kf49/vs_axis`, `G4 kf49/tost_vs_omc`)**: **Pilot centroid radial shrinkage under Euclidean k-means angular averaging + `h=4`**. On `seed=2027`, `KF49` selected `J=4` pairs to cover $\binom{4}{2}=6$ two-book corners, shrinking centroid norms to `2.76–2.84` so `1.20 * mode` put 2 of 4 pilot rays strictly below the `1.70` two-book trigger (`abst = 33.1%` at `B=256, 512`, `37.8%` at `B=128`). Same geometric shrinkage appears on `Supply-80` (centroid norms `2.96–3.00` vs archive tail projected median `3.71`, `q75 = 4.12`). Because any in-subspace pilot radial placement leaves $Z_\perp \sim \mathcal{N}(0, I - UU^\top)$ identically distributed, fixing the **pilot-only** radius preserves Theorem 5 (`27/27 <= 1.2297`) **bit-for-bit**. A quick read-only probe on `seed=2027` (`h=4`) showed `radius_mult = 1.20 → 1.35 / 1.45` dropped `KF49` abstention `34.7% → 1.9% / 0.0%`, lifted `KF49` VRF `1.74×/2.35× → 3.65×/5.62×` (`rm=1.35`) and `4.11×/6.31×` (`rm=1.45`), and simultaneously boosted `Supply-80` `CVaR` VRF `3.95× → 5.29×/5.35×` (`abst 3.3% → 0.0%`).
  2. **`G1 ieee118/512/ru_bracket` (35/36 passed)**: Point-check noise artifact (`mean=187.51` vs `true=186.20`, `bias_zscore=+0.55`, `upper=195.81`) because downward RU bias shrunk below `0.6 SE`.
  3. **`G5 empirical_shift` on `ieee118`**: On `ieee118` empirical shift, the subspace still transfers (`rot_static = 0.096`, `focused_G_C_sqrt = 0.100`, `0%` abstention, beating `as_dis_sym0 = 0.165` on 9/9 checks); `G5` failed only because the script required `VRF > 1.0` vs unbroken zero-pilot `rot_static` even when `rot_static` did NOT degrade (`< 1.0`).

### Requested Round 3 Decisions & Solutions
Please provide your constructive Round 3 verdict and concrete guidance on:
1. **Best principled, domain-agnostic pilot radial fix** (e.g., Option P1: parameter-free cluster upper-radial quantile $r_j = \min(q_{0.75}(\|Y_i\| : i \in C_j), 4.0)$ along $\hat\mu_j / \|\hat\mu_j\|$; Option P2: universal `radius_mult = 1.40` or `1.45` capped at `4.0`; or Option P3: an even cleaner geometric remedy you prefer) that preserves exact-null invariance and requires zero domain tuning.
2. **Single frozen primary winner** between `focused_G_C_sqrt` and `focused_G_C_adapt` (and confirming pruning of `focused_G_C_adapt_alpha`).
3. **Exact `v2.2` scorecard wording** for `G1 ru_bracket` (`bias_zscore <= 2.0` and `upper_bias_zscore >= -2.0`) and `G5 empirical_shift` (harmful vs benign shift separation), and whether a clean `v2.2` dev pass clears us directly to unlock the single-shot **sealed confirmation** (`IEEE-300` & KF49 `2018–2025`).

# Round 3 verdict — GO for v2.2, HOLD sealed confirmation

**Freeze focused_G_C_sqrt with a pilot-only radius multiplier of 1.45, capped at 4.0.** Retain adapt as an ablation and prune adapt_alpha from contention.

I verified the uploaded dossier against [HEAD 579fc59d](https://github.com/erzhu419/KG_op/commit/579fc59da0a485388aca8d5e2b29df913b66772b), inspected the executed code, and independently replayed selected IEEE-118 and Supply-80 experiments.

Your diagnosis is substantially correct. **One additional statistical blocker remains in G4.**

- ArchiveSubspaceIS_R3_delta.md — Full referee report and proposed scorecard amendment.
- ArchiveSubspaceIS_R3_checks.py — Reproducible numerical checks.

## 1. Pilot geometry — approve P2

Freeze

$$
c_j=\frac{1.45\,m_j}{\max(1,1.45\|m_j\|/4)}.
$$

Keep pilot width 0.35, $h=(3,4,4)$, $n_0=(16,24,24)$, fixed $\alpha=0.10$, and the existing integration centers.

P1 remains a useful sensitivity analysis. Its radial quantile incorporates transverse variation that need not advance the probe along its intended direction. P2 also has direct development evidence and requires fewer implementation changes.

### Independent replay findings

On **all 12 Supply-80 targets × 80 replays**, at $B=256$:

| Method | $p_{\rm cv}$ VRF | CVaR VRF | Abstention |
| --- | --- | --- | --- |
| sqrt, 1.20 | 1.368× | 3.593× | 1.46% |
| sqrt, P1 | 1.416× | 3.824× | 0% |
| **sqrt, P2** | **1.416×** | **3.824×** | **0%** |
| adapt, P2 | 1.330× | 3.783× | 0% |

All five Supply cluster Q75 radii exceeded 4.0, making P1 and P2 effectively identical. All 1,200 shifted Supply replays continued to abstain.

On IEEE-118, P2 increased mean aligned pilot hits from 10.06 to 11.72. The mean change in signed component probabilities, measured by total variation distance, was **0.00048 for sqrt versus 0.03760 for adapt**.

This strengthens the case for freezing sqrt.

### Theorem 5

I independently reproduced all 27 analytical certificates.

| Maximum bound | Reproduced |
| --- | --- |
| Raw probability | 1.181581 |
| Controlled probability | 1.182356 |
| CVaR | **1.229715** |

All 1,800 paired IEEE exact-null replays matched under the old and new radii. Three separately targeted activating histories also matched.

The invariance argument is valid under the fitted-complement assumptions. However, partial overlap remains an empirical risk. The existing stratified verifier injects pilot hits directly and therefore cannot independently validate the radial implementation.

## 2. Exact v2.2 scorecard

### G1 — approve the statistical bracket

I reproduced the disputed IEEE-118 $B=512$ adapt result across all 960 replays.

| Statistic | Reproduced |
| --- | --- |
| Reference CVaR | 186.1999 |
| Fitted mean | 187.5146 |
| Upper mean | 195.8085 |
| Fitted bias z-score | **+0.5451** |
| Upper bias z-score | **+3.8693** |

All 960 replay-level fitted-versus-upper inequalities held.

**Adopt**

$$
z_{\mathrm{fitted}}\le2.0,\qquad
z_{\mathrm{upper}}\ge-2.0.
$$

Calculate separate standard errors for both statistics, accounting for shared oracle uncertainty. Additionally require the deterministic replay-level inequality $L\le U$ within numerical tolerance.

The full report gives a stronger independent-block reference procedure that also passed this replay and handles fitted-oracle bias.

### G5 — approve harmful/benign separation with a unified rule

For each domain, budget and metric, define

$$
x_a=\frac1T\sum_t
\frac{\mathrm{MSE}_{a,t}}{\mathrm{MSE}_{MC,t}}.
$$

Let $G,S,Y$ denote gated, static and symmetric sampling.

Require

$$
\boxed{
x_G\le1.25,\quad
x_G<\min\{\max(1,x_S),\max(1,x_Y)\}.
}
$$

- If either ungated comparator benefits from transfer, gated sampling must beat MC.
- If both suffer negative transfer, gated sampling must beat both and respect the safety cap.

For statistical promotion, require $U_{95}(x_G)\le1.25$, plus either:

- $U_{97.5}(x_G-1)<0$, or
- Both $U_{97.5}(x_G-x_S)<0$ and $U_{97.5}(x_G-x_Y)<0$.

This avoids selecting a statistical test after observing baseline performance. Preserve all analytical exact-null requirements.

**Increase empirical-shift replay counts prospectively.** Even ideal deterministic fallback suggests approximately 204 replays per KF49 shift task at $B=128$ for 90% power on the probability cap alone.

## 3. Additional blocker — G4 equivalence is underpowered

The radius improvement does not establish R&S equivalence.

From your reported adapt interval, I reconstructed the approximate TOST power under a fixed 0.0273 margin, independent Gaussian task differences and zero true regret gap.

| Independent tasks | Illustrative power |
| --- | --- |
| 12 | **17.4%** |
| 24 | 65.7% |
| 32 | 83.0% |
| 48 | 96.2% |

The current implementation also treats the estimated MC-relative margin as fixed.

Retain the 15% operational margin. For paired task regret differences $D_t=R_{G,t}-R_{\mathrm{OMC},t}$ and MC regret $M_t$, require both

$$
U_{95}(D-0.15M)<0,\qquad
U_{95}(-D-0.15M)<0.
$$

Start planning a **48-task balanced KF49 R&S panel**, then finalize its size through prospective power analysis using the historical development data. Keep the original scalar panel unchanged.

## 4. Sealed-confirmation authorization

**Yes, conditionally.** A clean fresh v2.2 pass can authorize the single-shot confirmation without another methodology review, provided these requirements are frozen beforehand.

| Priority | Required action |
| --- | --- |
| P0 | Freeze sqrt + P2 globally. Remove automatic challenger promotion. |
| P0 | Implement revised G1, G4 and G5 with prospectively powered samples. |
| P0 | Give matched-axis baselines identical pilot geometry and mass rules. |
| P0 | Freeze and dry-run the separate two-domain confirmation protocol. |
| P0 | Execute one genuinely fresh development sweep, preferably seed 2028 and an independent stream. |
| P1 | Validate predictor improvement over the simple $H\ge h$ classifier and freeze its coefficients. |
| P1 | Report partial-overlap sensitivity and retain the KF49 pair-intersection OMC result prominently. |
| P2 | Retain P1 radial quantiles and adaptive pair masses as explanatory ablations. |

I did not access sealed inputs, independently reproduce the KF49 data probe, or complete a full IEEE scalar sweep with the new radius. Those performance claims remain subject to v2.2 verification.

## Structured convergence block

YAML

`primary_method: focused_G_C_sqrt
pilot_radius_mult: 1.45
pilot_radius_cap: 4.0
adaptive_alpha: PRUNE
theorem_5: PASS_REPRODUCED_27_OF_27
new_direction_proposed: false
disagreement_status: G4_POWER_AND_MARGIN_REPAIR_REQUIRED
phase_2_v21: FAIL_PRESERVED
phase_2_v22: APPROVE_CONDITIONAL_EXECUTION
sealed_confirmation: HOLD_PENDING_FROZEN_V22_PASS
goal_achieved: no
verdict: REVISE_THEN_RUN_FRESH_DEV`

**Strategic judgment:** The research direction remains strong for *Operations Research*. The remaining challenge is establishing a credible decision boundary for archive transfer under small budgets. Freeze the method now and let the next independent experiment decide.

ArchiveSubspaceIS_R3_delta.mdArchiveSubspaceIS_R3_checks.py
