05_plan_fidelity_and_integrity_audit(20261229-180441).md文档

Please respond strictly in **English**.

This is a **concise Round 4 delta update on our existing `ArchiveSubspaceIS` thread** (`https://github.com/erzhu419/KG_op`, branch `paper8/archive-subspace-is`, executed `v2.2` code SHA `b7c90df1c9daf305202fa7dbd33f0c991160a746`, dossier pushed at `HEAD`; fresh cluster sweep `phase2_dev_v22`, `suite_seed=2028`, `stream_seed=20261231`, 96/96 shards 0 failures).

### What We Completed Since Round 3
1. Implemented every Round 3 P0/P1/P2 deliverable cleanly (`223/223` tests pass on Python 3.10.12; independent `read-only` Codex `gpt-6.3-astra @ ultra` audits certified `run_phase2_v22_study.py` 0 P0 / 0 P1 / 0 P2; `MetaPrior_FourPillars/` bit-exact `4c433236`; sealed `IEEE-300` & `KF49 2018–2025` strictly unopened).
2. Executed the single frozen `v2.2` dev sweep (`suite_seed=2028`, single primary `focused_G_C_sqrt` + `radius_mult=1.45` cap `4.0`, zero auto-challenger promotion, matched-geometry `axis_aligned`, balanced 48-task KF49 R&S, `R_shift={ieee118:80, kf49:320, supply80:320}` with 20,000 paired bootstraps).

### Headline Fresh `suite_seed=2028` Results (Full Tables & Spectral Diagnostics in Attached Dossier)
- **Major Wins Across All Three Domains (`focused_G_C_sqrt`, `radius_mult=1.45`)**:
  - **`ALL_36` (`B=256`)**: `p_cv = 2.28×` / **`CVaR_99 = 5.61×`** (`abst = 0.6%`), **beating EVERY baseline** — `as_dis_sym0` (`4.32×`, **`LCL95 = 1.145 > 1.0` PASS** — and beating `sym0` on all 3 domains individually!), `focused_G_C_adapt` (`5.55×`), P1 Q75 (`5.02×`), legacy `r120` (`3.80×`), `OMC` (`2.74×`), `rot_static` (`2.03×`), `archive_ce` (`1.32×`, `LCL95 = 2.018`), matched `axis_aligned` (`0.93×`), and literal Deo–Murthy Algorithm 1 (`0.48×`).
  - **`G3` Rotation (matched `sqrt + 1.45` axis)**: **7/7 PASS (`100%`)** (`IEEE-118: 8.76× vs 0.92×`, `KF49: 6.41× vs 0.93×`).
  - **`G4` R&S Decisions**: **10/10 PASS (`100%`)** — on the balanced **48-task KF49 panel**, `focused_G_C_sqrt` **strictly beat white-box `OMC`** (`0.1098 vs 0.1247`, 95% CI `[-0.0243, -0.0055]`) and cleared both relative 15% TOST bounds (`u95_X1=-0.0292, u95_X2=-0.0045`), while crushing `OMC` by `2.9×` on `IEEE-118` (`4.33 vs 12.59`) and `7.7×` on `Supply-80` (`0.033 vs 0.256`, `PCS=97.4%`).
  - **`G5` Exact-Null & Adversarial Shifts**: **27/27 Theorem 5 PASS**, **27/27 stratified PASS**, **27/27 common-noise `1.20` vs `1.45` invariance PASS**, **9/9 targeted active PASS**, **18/18 `KF49` & `Supply-80` shift cells PASS**, and **3/3 `IEEE-118` `CVaR_99` shift cells PASS (`x_G = 0.121 / 0.191 / 0.123` = `5.2×–8.3×` VRF)**.
  - **Transfer Predictor (`n=225`, Replay 0 -> Replays `1..R-1`)**: Simple **`H >= h_min`** achieved **`AUC = 0.9904, Accuracy = 99.11% (223/225), Precision = 99.31%`** (`99.49%` excl. exact null), slightly beating ridge (`98.67%`).
- **The 4 Specific Gate Misses (`ALL_PASSED = False`, Sealed Confirmation Strictly Held)**:
  1. **`G5` `ieee118` `p_raw/p_cv` shift (6/27) & `G2` `ieee118/p_cv/vs_omc` (`1.66×` vs `>2.0×`) — Textbook Theorem 3 Partial-Overlap Small-Loss Leakage**: On `seed=2028` (`k=2`), operating day 9 under N-2 outage (`ieee118-n2-9`, `p=0.0306`) opens a localized off-subspace contingency corridor (`rho(v1)=0.615`, `47%` of small-loss hits outside `U2`, vs only `21%` of extreme hits!). The pilot activates (`0%` abstention) and wins **`5.2×–8.3×` on `CVaR_99`**, while `47%` off-subspace small-loss hits hit defensive weight `10` -> `x_G(p) = 2.80–5.44` (even `rot_static` `x_S=1.14` and `sym0` `x_Y=1.22` degrade at `B=256`). Even `k=4` still leaves `25%–36%` small-loss leakage. Similarly, aligned `target-9` (`28%` small-loss leakage) gave `p_cv=0.94×` vs `CVaR=9.16×`, pulling harmonic `p_cv` vs OMC to `1.66×` while `CVaR` vs OMC stayed `4.50×`.
  2. **`G2` `ieee118/lcl95_vs_archive_projected_ce_is = 0.936`**: `focused_G_C_sqrt` beat `archive_ce` (`8.76× vs 7.58×`, ratio `1.189×`; All-36 `LCL95 = 2.018`), with `LCL95 = 0.936` on `T=12` unimodal-like `k=2`.
  3. **`G1` `ieee118/256/target_zero_mass` (54/55 PASS)**: `z = +2.627` vs `2.58` across 27 simultaneous unadjusted z-tests (Holm $p = 0.23$; `B=128` `+0.467`, `B=512` `-0.597`, `p_cv_z = -0.903`, `0` RU violations).

### Requested Round 4 Release Verdict
Please decide cleanly between:
- **Path A (Freeze `focused_G_C_sqrt` + `1.45` As-Is With ZERO Further Dev Tuning & Authorize Single-Shot Sealed Confirmation `IEEE-300` + `KF49 2018–2025`)**: Preserve `v2.2` transparently, treat `ieee118-n2-9`'s partial-overlap `p`-vs-`CVaR` split as an empirical confirmation of Theorem 3, lock clean `C1–C5` confirmation endpoints (Holm/familywise `C1`, `CVaR`-centered `C2`/`C5` on topology shifts + full `p` leakage reporting + zero-shot evaluation of both frozen ridge & `H >= h_min`), run the registered `case57 + KF49 1999–2010` rehearsal, and execute single-shot sealed confirmation (`IEEE-300` & `KF49 2018–2025`).
- **Path B (Targeted `v2.3` Dev Fix First)**: Only if you believe there is a genuinely general, non-overfitting algorithmic remedy for partial-overlap `p` leakage (without hurting `CVaR` or Theorem 5) worth testing before confirmation.

# Round 4 verdict — Choose Path A

**Freeze focused_G_C_sqrt with radius_mult=1.45. End algorithmic development. No v2.3.**

I conditionally authorize a single-shot sealed confirmation under a prospectively amended protocol. **Live execution remains on HOLD until that amendment and the qualifying rehearsal are complete.**

The paper now has a compelling answer to its title, *When Should a Simulation Archive Guide Rare-Event Sampling?* The answer depends on which aspect of the loss distribution the decision-maker needs to estimate.

## 1. Independent replication strengthens the scientific argument

I independently reconstructed the IEEE-118 archive from the executed code and reproduced all 80 paired integration replays at each budget for ieee118-n2-9.

| Budget | p_raw MSE/MC | p_cv MSE/MC | CVaR VRF |
| --- | --- | --- | --- |
| 128 | 5.434 | 5.435 | **5.64×** |
| 256 | 2.876 | 2.897 | **7.62×** |
| 512 | 2.822 | 2.804 | **4.66×** |

The reported 5.2–8.3× CVaR improvement describes the overall shift panel. The individual-day results independently establish the same qualitative separation.

Two important corrections emerged.

- **The leakage mechanism is genuine.** At B=256, low-projection hits contributed 89.46% of the raw probability second moment. Moderate losses contributed 79.43% while contributing exactly zero to the fixed-threshold CVaR hinge.
- **The weight-10 explanation is overstated.** Low-projection hits had mean weight 3.862, with only 2.17% exceeding 9. Small projected norm does not establish negligible proposal density.

Describe this as **empirical evidence consistent with Theorem 3's leakage mechanism**. Replace the geometric proxy with actual pilot-conditioned likelihood-ratio diagnostics.

### A new theoretical result worth including

For your implemented cross-fitted probability control variate with slopes clipped to $[0,0.01]$, I derived

$$
\boxed{
\operatorname{MSE}(\hat p_{\rm cv})
\geq 0.9801\operatorname{MSE}(\hat p_{\rm raw})
}
$$

under the existing conditional IID integration design.

Consequently, this correction can reduce population probability MSE by at most **1.99%**.

My additional retrospective, family-adjusted lower-bound calculation places day-9 population p_cv MSE/MC above **1.375, 1.328 and 1.262**, respectively, subject to the independence assumptions detailed in the report.

This materially strengthens the case for stopping development. The probability failure represents a genuine sampling limitation. I see no established domain-independent modification that guarantees its removal at unchanged budget, CVaR performance and null certification.

## 2. Adjudication of the four misses

| Miss | Ruling |
| --- | --- |
| G1 zero-mass $z=2.627$ | Compatible with multiplicity noise. Adopt prospective Holm correction. Preserve the original failure. |
| G2 IEEE probability versus OMC | Substantive performance boundary. Retain prominently. |
| G2 IEEE archive-CE LCL 0.936 | Genuine unresolved superiority claim. Preserve per-domain confirmation requirements. |
| G5 IEEE probability shifts | Substantive limitation under partial overlap. Make it a central scientific finding. |

The strongest remaining competitive threat is **archive-projected CE on IEEE**, because the pooled comparison benefits substantially from CE abstaining completely in the other two domains.

Also qualify the headline ranking. Your 5.61× CVaR result leads the common-arm pooled comparison. Structural OMC still leads pooled probability estimation, and KF49 pair-intersection OMC remains exceptionally strong.

## 3. Freeze confirm_v1.1 prospectively

| Endpoint | Binding confirmation requirement |
| --- | --- |
| **C1** | Holm at familywise 0.05 across 18 probability/zero-mass tests. Preserve all RU checks exactly. |
| **C2** | CVaR paired LCL95 > 1 versus MC and archive CE **separately in both domains**, and versus Sym0 jointly. IEEE CVaR ≥2× versus structural OMC. |
| **C3** | Preserve all six matched-axis rotation thresholds. |
| **C4** | Preserve IEEE paired regret superiority and KF49 balanced 15% TOST. Report pair-intersection OMC prominently. |
| **C5** | Preserve all 18 exact-null controls. Require all nine KF49 shift checks and three IEEE CVaR shift checks. Publish all six IEEE probability checks and their original pass flags. Evaluate both frozen predictors. |

The predictor's 99.11% accuracy concerns **CVaR transfer benefit** across 225 task-budget observations. It provides no corresponding probability-safety guarantee.

## 4. Mandatory release sequence

The [current confirmation manifest](https://github.com/erzhu419/KG_op/blob/b7c90df1c9daf305202fa7dbd33f0c991160a746/ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1.json) explicitly requires a successful v2.2 promotion. The implementation independently recomputes that scorecard.

Therefore:

1. **P0:** Preserve v2.2 all_passed=false and register the separately versioned, narrower confirmation hypothesis.
2. **P0:** Freeze the amended scorer, provenance, predictor and single-run reservation. Retain the original C1–C5 scorecard for parallel reporting on identical outputs.
3. **P0:** Complete the authenticated case57 + KF49 1999–2010 rehearsal, preferably with disjoint rehearsal random streams.
4. **P1:** Record actual proposal-weight leakage and task-level results.
5. **GO:** Execute exactly one sealed confirmation after these conditions pass.

No additional development sweep is warranted.

## Deliverables

- ArchiveSubspaceIS_R4_delta.md — Full referee ruling, mathematical proofs, confidence-bound derivation and exact confirmation requirements.
- ArchiveSubspaceIS_R4_probe.py — Executed, reproducible IEEE-118 independent verification.

I did not access sealed assets, modify the repository or execute the rehearsal.

YAML

`verdict: PATH_A_CONDITIONAL_GO
algorithm_freeze: APPROVED
v2_3_algorithmic_development: REJECTED
v2_2_original_promotion: FAILED_PRESERVED
confirmation_protocol: AMEND_TO_V1_1
live_sealed_execution: HOLD_PENDING_AMENDMENT_AND_REHEARSAL
new_direction_proposed: false
disagreement_status: RESOLVED_WITH_CLAIM_NARROWING
goal_achieved: no`

**The next milestone is confirmation, not another optimization cycle.**

ArchiveSubspaceIS_R4_delta.mdArchiveSubspaceIS_R4_probe.py
