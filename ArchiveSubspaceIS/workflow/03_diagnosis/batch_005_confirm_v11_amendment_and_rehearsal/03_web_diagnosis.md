05_plan_fidelity_and_integrity_audit(20261230-015056).md文档

Please respond strictly in **English**.

This is our **Round 5 Final Sealed Confirmation Report on our existing `ArchiveSubspaceIS` thread** (`https://github.com/erzhu419/KG_op`, branch `paper8/archive-subspace-is`, executed frozen release SHA `14ac04dc8908cfb9348d144880ae72bc534d6a69`, completed live reservation receipt `5487ed5c...`, `confirmation_summary.json` SHA-256 `44c864fe...`, dossier pushed at `HEAD`).

### Execution & Custody Summary (100% Honest, Zero Post-Hoc Re-Run)
1. Implemented every Round 4 `confirm_v1.1` P0/P1 requirement (`330/330` tests pass; `v2.2` `source_code_sha = 1b7fd67c...` untouched; `MetaPrior_FourPillars/` tree `4c433236` untouched). Two transparent pre-completion technical addenda were registered before any results were ever produced or viewed (both failed receipts preserved verbatim in Git):
   - `confirm_v1.1a`: exact MATPOWER `makeBdc` DC phase-shift support for `case300`'s single `-11.4°` phase-shifter (`prepare` crashed before any simulation or KF49 read; `finished: {}`; audited `0 P0 / 0 P1`).
   - `confirm_v1.1b`: mathematically equivalent unit-box rescaled HiGHS fallback for 3 extreme IS LP rows (`shard_0045/0086/0088`) that hit `HiGHS Status 15` (`reduce` never ran; zero scientific results viewed; audited `0 P0`).
2. Qualifying cluster rehearsal (`case57 + KF49 1999–2010`, disjoint rehearsal seeds `20290199`) passed `7/7` checks (`rehearsal_eligible_for_live_unlock == True`).
3. Single-shot live sealed confirmation (`IEEE-300` + `KF49 2018–2025`, registered live seeds `202901 / 20290101 / 20290102`) completed **242/242 stages (`prepare` + `240` shards + `reduce`) with 0 failures and `incidents: []`** (`state: "completed"`).

### Honest Dual-Scorecard Headline (Full Tables & Leakage Diagnostics in Attached Dossier)
- **`confirm_v1.1b` (Binding)**: **`C1: PASS`, `C5: PASS`, `C2: FAIL`, `C3: FAIL`, `C4: FAIL` (`all_passed = False`)**.
- **`confirm_v1.0` (Parallel Original)**: **`C1: PASS`, `C2–C5: FAIL` (`all_passed = False`)**.
- **What Held Decisively Out-of-Sample**:
  - **#1 Overall 2-Domain Harmonic `CVaR_99` VRF at `B=256`**: `focused_G_C_sqrt` = **`6.90×`** (`IEEE-300: 7.22×`, `KF49 2018–2025: 6.61×`), beating EVERY comparator (`as_dis_sym0 5.34×`, white-box `OMC 3.41×`, `unimodal 2.26×`, `axis_aligned_tuned_rank 1.87×`, `archive_ce 1.67×`, `axis_aligned_matched_rank 1.64×`, `rot_static 1.23×`, `cold_ce 0.30–0.46×`, literal Deo–Murthy Algorithm 1 `0.20×`)!
  - **`C1` Integrity (PASS on BOTH v1.1b & v1.0)**: `18/18` normal tests pass even unadjusted (`max |z| = 2.163 < 2.58`, `min_holm_p = 0.5504`), `0` RU violations, max weight-identity residual **`6.66e-16`** across all 18 groups.
  - **`C5` Controls, Shifts & Zero-Shot Predictors (PASS on v1.1b)**: `18/18` exact nulls PASS (`max_cert = 1.2297`, `max_strat = 1.2084`, `min CP-LCL95 = 0.9765`, `18/18` invariance); `12/12` binding shift cells PASS (`9/9 KF49` abstained `100%` -> `1.05–1.13` blocking `5.45×` `rot_static` & `3.57×` `sym0` blowups; `3/3 IEEE-300 CVaR_99` N-2 shift won `3.3×–6.5×`); zero-shot CVaR predictors (`n=135`, zero refitting) achieved **`100.0%` accuracy (`45/45`, `AUC=1.000`) at BOTH `B=128` and `B=256`**, **`97.78%` pooled (`99.15%` excl. exact null, `0/36` partial-overlap CVaR errors, paired-day 95% CI `[95.0%, 100%]`)**, with simple `H >= h_min` matching/beating frozen ridge (`AUC 0.9716 vs 0.9591`).
  - **`KF49 2018–2025` External Regime**: Passed **3/3 `C3` rotation checks (`2.19× / 2.14× / 6.98×`)**, passed **both `C2` `LCL95` bounds (`4.99` vs MC, `5.26` vs `archive_ce`)**, and cut 48-task R&S regret **`3.77×`** vs MC (`0.1102 vs 0.4156`, 95% CI `[-0.315, -0.295]`).
- **The Exact Honest Reasons `C2`, `C3`, and `C4` Failed (Directly Answering Our Paper's Title)**:
  1. **Blind `IEEE-300` (`rel_sigma=0.20`) is NOT a rare-event exceedance regime**: true `p` is **`17.2%–41.9%` (median `34.1%`)** with `98%–100%` moderate hits below VaR_99 (`share_small = 0.98–1.00`). Every archive IS arm degraded `p_cv` (`0.37×–0.48×`), while `focused_G_C_sqrt` still won `9.68×` (`B=128`) / `7.22×` (`B=256`, `3.27×` vs OMC) / `2.35×` (`B=512`) on `CVaR_99` — stark out-of-sample proof of our Round 4 Objective-Split Corollary!
  2. **Sparse Axis-Aligned Bus Bottlenecks & Rank Under-Selection on `IEEE-300`**: `axis_aligned_matched_rank` had `0%` abstention (`6.33×` vs `7.22×` -> `C3` `0.94×`) and `axis_aligned_tuned_rank` (`k_ax=8` vs `k_wishart=3, n_modes=2`) hit **`22.20×` CVaR** and **`0.583` R&S regret**, while `archive_ce` edged out `focused_G_C_sqrt` (`7.86× vs 7.22×`, `LCL95 = 0.542`) and `equal_weight/sym0` missed `1.0` narrowly (`LCL95 = 0.961`, point `6.90× vs 5.34×`).
  3. **`C4` R&S Boundaries**: `IEEE-300` policies were near-tie saturated (`median top-2 gap = 2.04 < tol = 15.27`, `pcs_tol = 100%` for MC, `1.47 vs 1.43`), while `KF49 2018–2025` (`k_wishart = 3, n_modes = 2`) cut MC regret `73.5%` (`0.1102 vs 0.4156`) yet sat slightly above white-box `OMC` (`0.0787`, `D = +0.0315`, missing tight 15% TOST).

### Requested Round 5 Final Sign-Off
1. Do you approve closing the Code Loop (**`code_stage_complete`**) with ZERO post-hoc confirmation re-runs and handing off cleanly to *Operations Research* manuscript drafting (`paper-writing-relay`)?
2. What exact manuscript framing & claim hierarchy best turns these honest sealed confirmation boundaries (`C1 & C5 PASS`, `#1` 2-domain CVaR `6.90×`, `KF49 2018–2025` rotation/CE wins, vs `IEEE-300` `p=34%` & sparse-bus `k_ax=8` findings) into a compelling *Operations Research* contribution answering *When Should a Simulation Archive Guide Rare-Event Sampling?*?
3. Should we compute one strictly read-only exploratory structural diagnostic (zero new simulations, zero tuning) on the saved `ieee300` archive basis (`k_wishart=3` vs `k_ax=8` bus sparsity/leverage) to explain `axis_aligned_tuned_rank = 22.20×` in a Remark/Appendix, or keep the code ledger completely frozen right here?

# Round 5 — Final sign-off

**APPROVE code_stage_complete. Proceed directly to paper-writing-relay. Permanently close sealed confirmation.**

I recommend zero further simulations, zero algorithmic changes, zero challenger promotion and one optional read-only structural diagnostic.

The scientific confirmation failed overall. The research program nevertheless has a credible *Operations Research* contribution, provided the manuscript makes its objective-dependent transfer result central.

## 1. Independent verification and closure

I checked the [executed release](https://github.com/erzhu419/KG_op/commit/14ac04dc8908cfb9348d144880ae72bc534d6a69), the attached dossier and the GitHub custody records.

| Verification | Finding |
| --- | --- |
| Attached dossier versus GitHub HEAD | Byte-identical |
| Frozen v2.2 source digest 1b7fd67c… | Independently reproduced |
| Confirmation code digest ba6e4ccf… | Independently reproduced |
| Three amended manifests | Scientific endpoints, estimator and seeds unchanged |
| Completed receipt 5487ed5c… | 242 distinct completed stages, zero pending |
| Binding confirmation | **C1, C5 PASS. C2–C4 FAIL** |
| Original confirmation | **C1 PASS. C2–C5 FAIL** |

The full cluster summary and archive banks were unavailable for independent rehashing. The numerical results below therefore rely on the dossier, checked against the frozen scoring implementation.

Two custody disclosures remain important.

- Describe **three live launches, two terminal technical failures before reduction, and one completed reduction**. Attribute the absence of prior scientific outcome inspection to the authors.
- The [solver audit](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/05d_codex_highs_fallback_audit.md) recorded a P1 numerical threshold concern. The executed release tightened the first four fallback checks to $10^{-8}$, while retaining a final $10^{-6}$ fallback. Disclose this accurately. I found no demonstrated effect on completed confirmation outcomes that warrants reopening the experiment.

## 2. The strongest OR manuscript framing

Retain your title:

**When Should a Simulation Archive Guide Rare-Event Sampling?**

*Projection, Tail Severity, and the Cost of Transfer under Small Budgets*

Organize the paper around three distinct questions.

| Research question | Sealed evidence | Scientific conclusion |
| --- | --- | --- |
| When does archive guidance help? | CVaR gains of 7.22× and 6.61× | Archive information can transfer across new simulation environments. |
| When does rotation help? | KF49 matched-axis advantage 6.98×, IEEE-300 advantage 0.94× | Representation choice depends on the underlying geometry. |
| When does estimation translate into better decisions? | KF49 regret −73.5% versus MC, +40.0% versus structural OMC | Scalar tail-risk efficiency does not guarantee decision efficiency. |

### Make objective-dependent transfer the central theorem

For an integrand $g$, define

$$
J_g=\mathbb E\sqrt{\mathbb E[g^2\mid U^\top Z]}.
$$

The proposed exposition lemma in my report establishes

$$
(B-n_0)\operatorname{MSE}(\hat\mu_g)
=
\underbrace{J_g^2-\mu_g^2}_{\text{projected variance floor}}
+
\underbrace{J_g^2\mathbb E_\Pi
\chi^2(q_g^\star\Vert q_\Pi)}_{\text{proposal mismatch}}.
$$

This gives a unified explanation of projection quality, proposal learning and pilot expenditure.

For raw probability estimation, the exact break-even criterion simplifies to

$$
\boxed{
m<1-\frac{n_0}{B}(1-p),
\qquad m=\mathbb E_\Pi\mathbb E_P[W_\Pi\mid E].
}
$$

At the IEEE-300 median reference probability of 0.3406 and $B=256$, break-even requires **$m<0.9382$**. Your reported $m=1.47–2.03$ explains the deterioration directly.

That is considerably more convincing than attributing failure to non-rarity alone.

### Three manuscript corrections are essential

**First, correct share_small.** The [frozen implementation](https://github.com/erzhu419/KG_op/blob/14ac04dc8908cfb9348d144880ae72bc534d6a69/ArchiveSubspaceIS/scripts/run_sealed_confirmation.py#L868-L911) measures the weighted contribution to the raw probability second moment.

Your stronger, mathematically accurate statement is:

> Moderate losses accounted for 98.0–99.7% of the estimated probability second moment while contributing zero to the fixed-threshold CVaR hinge.

**Second, qualify the pooled ranking.** I independently calculated $H(7.22,6.61)=6.9015$. This is the highest point estimate among the 16 common arms, narrowly ahead of 6.86× for adapt. The failed symmetric-DIS lower bound of 0.961 precludes claiming statistically established overall superiority.

**Third, temper the predictor headline.** The reported confusion matrix implies 107 TP, 25 TN, 1 FP and 2 FN. A retrospective benchmark-membership rule reproduces the same 132/135 accuracy. The frozen gate demonstrates excellent prospective agreement with CVaR-benefit labels, while incremental within-regime discrimination remains unestablished. A sophisticated referee will notice this.

## 3. Optional structural diagnostic — YES

Compute **one exploratory appendix table across both domains**, using only authenticated saved archives.

For leverage scores $\ell_j=\|U_{j,:}\|^2$, report:

| Diagnostic | Purpose |
| --- | --- |
| $k^2/\sum_j\ell_j^2$ | Effective coordinate count |
| $\sum_{j\in S_m}\ell_j/k$ | Overlap with selected axes |
| $m/d$ | Uniform-subset reference |
| Top-$m$ leverage share | Maximum possible coordinate overlap |
| Selected marginal-score share | Concentration of archive distortions |

Use the existing ranks $m=3,8$ for IEEE and $m=3,7$ for KF49.

**One critical distinction:** these are standardized Gaussian coordinates transformed through Cholesky factors. Concentration does not independently establish physical single-bus bottlenecks. Likewise, the tuned-axis victory does not establish causal Wishart rank under-selection.

I prepared a standalone reader that verifies the frozen preparation and archive digests, performs no simulation or tuning, and leaves the original ledger untouched. It passed deterministic fixture tests. The real archive table remains uncomputed because the cluster NPZ files were unavailable here.

## 4. Deliverables

- ArchiveSubspaceIS_R5_handoff.md — Complete manuscript handoff, proposed abstract, mathematical lemma, claim hierarchy, custody disclosures and referee objections.
- ArchiveSubspaceIS_R5_geometry.py — Standalone read-only exploratory diagnostic.

## 5. Final convergence block

YAML

`verdict: APPROVE_CODE_STAGE_COMPLETE
code_stage_complete: true
paper_writing_relay: APPROVED
sealed_confirmation: PERMANENTLY_CLOSED
post_hoc_confirmation_reruns: 0
additional_algorithm_development: REJECTED
optional_archive_diagnostic: APPROVED_READ_ONLY
binding_confirmation_all_passed: false
original_confirmation_all_passed: false
new_direction_proposed: false
disagreement_status: RESOLVED_WITH_CLAIM_CORRECTIONS
code_stage_goal_achieved: yes
scientific_confirmation_goal_achieved: no`

**My final judgment:** the mixed confirmation makes the paper more scientifically interesting, while narrowing its defensible claims. The strongest contribution is explaining why the same archive can substantially improve extreme-loss estimation, damage event-frequency estimation, and produce mixed decision benefits. That is a genuine methodological question worthy of an *Operations Research* manuscript.

ArchiveSubspaceIS_R5_handoff.mdArchiveSubspaceIS_R5_geometry.py

ChatGPT 可能会出错。请核查重要信息。
