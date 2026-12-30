05_plan_fidelity_and_integrity_audit(20261230-060118).md文档

Please respond in **English** only.

**Pre-send decision (REUSE Canonical Thread)**: Reusing our existing healthy canonical `ArchiveSubspaceIS-code-gpt` (`6.3 Astra Pro` max) thread with a concise delta update closing **Round 7: Single-Shot Prospective Study 2 (`study2_v3.0a`)** following your Round 6 `CONDITIONAL_GO_STUDY2_V3` ruling.

**Repository & Immutable Provenance Anchor**:
- **GitHub Repository**: `https://github.com/erzhu419/KG_op` | **Branch**: `paper8/archive-subspace-is` | **Pushed HEAD SHA**: `592327268ac94196df75292740f77dfee57e632f` (code release `03932e8154f5affd16dafa36a0627bbf00ff9432`, `study2_code_sha = 91e78e3539b12cb42a00c0deaf7ddf53648933f3acccaec07b565f47b46314f5`)
- **Zero-Diff Frozen Isolation**: Frozen Paper 4 v1 (`MetaPrior_FourPillars/`, tree `4c433236`), frozen `v2.2` (`1b7fd67c`), and frozen Study 1 (`confirm_v1.1b`, commit `14ac04dc`, `confirm_code_sha = ba6e4ccf`) all remain at **0 bytes diff** (`0` post-hoc reruns). All Study 2 code lives strictly inside `ArchiveSubspaceIS/study2/` (`64/64` Study 2 tests + `330/330` Study 1 tests PASS; 3 independent `read-only` Codex `gpt-6.3-astra @ ultra` audits cleared at `0 P0, 0 P1`).
- **Transparent Pre-Target Technical Addendum (`v3.0 -> v3.0a`)**: Official `PGLib-OPF v23.07` `pglib_opf_case200_activ.m` (`676e6f54...`) was downloaded once after qualifying `v3.0` cluster rehearsal. Live `v3.0` `prepare` passed both unseen `case200_activ` regimes (`2A_rare`, `2A_common`) and halted fail-closed before any shard or target call on `2B_supply120_nl` calibration (`4,096` draws gave only `resolved_winners=[1]`; failed receipts `938e6eaa...` / `8c499d80...` preserved verbatim). Addendum `study2_v3.0a` (`protocol_manifest_study2_v3_0a.json`, SHA-256 `00266f33...`) increased ONLY `2B` `calibration_draws_per_day` (`4096 -> 16384`), passed qualifying `v3.0a` cluster rehearsal (`48/48` shards, `rehearsal_eligible_for_live_unlock = true`, receipt `74882765...`), and completed single-shot prospective live Study 2 (`192/192` shards, `0` failures, `0` solver fallbacks across `179,797` corrective + `100` dispatch LPs + `66.6M` witnesses, max residual `5.46e-12`, `summary.json` SHA-256 `e36da275...`, receipts `e5ebc918...` / `4954cfc0...`, `0` post-hoc reruns).

**Executive Summary of Attached Dossier (`05_plan_fidelity_and_integrity_audit.md`)**:
- **Binding Scorecard (`173` tasks)**: **`S2-1 PASS` (`1,215/1,215` Holm prob tests, `243/243` RU brackets, `6.66e-16` weight err), `S2-2 PASS` (`35.13×` family CVaR VRF, `23.04×` over `A`), `S2-3 PASS`, `S2-4 PASS`, `S2-5 FAIL` (`all_passed = False`)**.
- **Major Breakthroughs Verified Out-of-Sample**:
  1. **`S2-3` Objective Decoupling & Shared-Budget Safe $\alpha^\star$**: On non-rare `2A_common` (`p=25%`), offline LOAO selects `v3_decoupled_p = mc_full` (`1.000×` exact nominal MC + `33.24×` decoupled `CVaR_99`) AND selects `v3_joint` $\alpha^\star = 0.75$, which **simultaneously beats crude MC on `p` (`1.014×` at `B=128`, `1.044×` at `B=256`, `1.186× [LCL 1.062]` at `B=512`) AND achieves `10.7×–11.2×` `CVaR_99` VRF on the SAME calls** (while `v22`, `rot_static`, `archive_ce`, `as_dis_sym0`, `A` all degrade `p` to `0.56×–0.85×`). On rare regimes (`2A_rare`, `2B`), `v3_joint` selects $\alpha^\star=0.10$ and delivers `45.02× / 32.49×` `CVaR_99` and `14.43× / 6.04×` `p_cv`.
  2. **`S2-4` Black-Box R&S (`B=256`, binding dual-component CIs)**: `v3_auto` cuts R&S regret vs `crude_mc` by **`390×`** on `2A_rare` (`0.0448` vs `17.458`, `PCS_tol = 100.0%`) and **`97×`** on `2B` (`0.3136` vs `30.502`, `PCS_tol = 99.3%`), strictly beating (`UCL95 < 0`) `12/14` non-identical comparators including `fixed_50_50_ra_mixture`, `as_dis_sym0`, `coord_ce`, `axis_tuned_A`, `antithetic_mc`, `cold_ce`, `deo_murthy`, and `archive_only`.
- **Four Explicit Honest Caveats (Verified Directly from `summary.json`, Zero Overclaiming)**:
  1. All 3 unseen Study 2 archives had moderate-to-high leverage (`13.2%–40.1%`) and selected `R` (`0/12` wins for `A`), so Study 2 verifies conditional near-best performance (not an unseen `R -> A` switch inside Study 2 itself).
  2. Ungated `archive_projected_ce_is` (`38.94×`) and `rot_static_dis_nopilot` (`36.91×`) slightly edge gated `v3_auto` (`35.13×`) at `0°` alignment, at the exact price of `2.0×–5.26×` shift/`90°` blowups where `v3_auto` abstains (`90%–99%`).
  3. `slope_diagnostics` shows `2A_common` gains come strictly from Theorem 3 decoupling / elevated $\alpha^\star = 0.75$ (`1920/1920` slopes = `0`), NOT from adaptive CV slope clipping (which retains New Theorem 1's exact-null bound `< 1.209` while slightly trailing `p_raw` at aggressive `alpha=0.10`).
  4. **`S2-5 FAIL` Exact Root Causes** (`63/63` exact nulls `<= 1.230` & `2A_rare` N-2 shift `37×–40×` & `2B` `90°` `B=512` `1.118/1.245` ALL PASS): (a) `2B` task base rates reach `6.63%` (shift) and `8.93%` (angle), exceeding `h=(3,4,4)`'s `p <= 2.0%` certification ceiling (still cutting `4.58×–5.26×` ungated `90°` blowups down to `1.12×–1.28×`); (b) pooled intermediate-angle AUC = `0.8929` (`0.9082` excl. near-unit) & `45°` within-angle AUC = `0.9516`, while `15°/30°` had `32/32` (`100%`) positive tasks (`status: "inconclusive"`) and `75°` inverted (`0.2556`) because all `5` positive tasks had `H in {0,1}` (safe abstention) whereas `H >= 2` falsely activated into a weak `cos(75°)` subspace!

**Please provide your concise final Round 7 sign-off addressing the 3 questions in Section 5 of the attached dossier**:
1. Do you issue final **`APPROVE_CODE_STAGE_COMPLETE`** permanently closing BOTH Study 1 and Study 2 (`0` post-hoc reruns) for immediate transition to *Operations Research* `paper-writing-relay`?
2. Are all four honesty caveats and our forensic attribution of `S2-5` mathematically airtight and referee-proof for *Operations Research*?
3. Any concise structural recommendations for sequencing the **6 Theorems** and **Study 1 + Study 2** tables/figures across the 32-page *Operations Research* main body vs Electronic Companion?

# Round 7 — Final ruling

**APPROVE_CODE_STAGE_COMPLETE**

Permanently close both studies. Proceed immediately to paper-writing-relay. **Zero additional simulations, tuning, or confirmation reruns.**

| Study | Passed | Failed | Disposition |
| --- | --- | --- | --- |
| Study 1 | C1, C5 | C2–C4 | Permanently frozen |
| Study 2 | S2-1–S2-4 | S2-5 | Permanently frozen |

Both overall scorecards remain failed. The accumulated evidence nevertheless supports a compelling *Operations Research* manuscript.

I independently verified the release source digest, manifest, archived receipts, 192 shard entries and frozen-source isolation. The complete cluster summary.json was unavailable for independent row-level verification.

## 1. Four honesty caveats — three corrections required

| Caveat | Ruling |
| --- | --- |
| **B2 geometry selection** | **Accept.** The 23.04× advantage over A is conditional on three archives selecting R. Incremental benefit over always choosing R remains unestablished. |
| **Ungated comparator trade-off** | **Correct.** The [released implementation](https://github.com/erzhu419/KG_op/blob/03932e8154f5affd16dafa36a0627bbf00ff9432/ArchiveSubspaceIS/study2/src/study2_is/adaptive_cv.py#L148-L162) gives archive CE a pilot gate. CE was excluded from the shift panel. Remove its alleged shift blowup. The static comparator supports that trade-off. |
| **Objective decoupling** | **Accept with qualification.** At B=256, joint probability VRF 1.044× has LCL 0.931. It clears the registered 0.80 floor. Statistically supported superiority over MC occurs at B=512. Always disclose separate 2B versus joint B accounting. |
| **S2-5 attribution** | **Revise.** The proposed explanation is plausible, but causal attribution remains unproven. |

### Two particularly important S2-5 findings

**Safety.** At exact independence, both B=256 and B=512 use the same activation probability

$$
a(p)=\Pr\{\operatorname{Bin}(24,p)\ge4\}.
$$

This rises from **0.123% at $p=2\%$** to **16.15% at $p=8.93\%$**. The reported 1.5–2.0% is an aggregate. The 2% certificate gives a sufficient operating envelope. Exceeding it does not establish the exact cause of failure.

**Prediction.** Fully **91.5% of pooled positive-negative pairs cross angles**. The pooled AUC of 0.8929 trails the angle-only benchmark of 0.9394. Within-angle discrimination remains unestablished.

Moreover, the reported 75° hit counts mathematically cannot reproduce AUC 0.2556 under the [released midrank scoring rule](https://github.com/erzhu419/KG_op/blob/03932e8154f5affd16dafa36a0627bbf00ff9432/ArchiveSubspaceIS/study2/src/study2_is/angle_sweep.py#L60-L120). Only three of the nine $H\ge2$ observations actually activated. Reconcile the frozen rows or omit this mechanism. The registered failure stands either way.

One additional custody correction is necessary. The archived final audit 02i records one remaining P0. The release contains a subsequent denominator-floor fix and regression test. Describe that chronology accurately instead of claiming three clean audit reports.

## 2. Recommended manuscript architecture

**Central thesis**

> An archive can reveal where severe losses occur while missing much of the probability of any loss. The value of transfer depends jointly on the estimand, the information retained by the projection, and the cost of learning whether to trust it.

| Pages | Main-body content |
| --- | --- |
| 1–3 | Motivation, objective split, both prospective verdicts |
| 4–7 | Model and T1 estimator validity |
| 8–12 | **T3 centerpiece**, followed by T6 information-loss monotonicity |
| 13–16 | T2 geometry, algorithm, T4–T5 safety boundaries |
| 17–20 | Study 1 discoveries and failures |
| 21–27 | Study 2 shared-budget frontier, paired regret, angle sweep |
| 28–29 | Operational implications and limitations |
| 30–32 | References and layout margin |

Put full proofs, bootstrap construction, exhaustive comparator tables, controls and custody records in the Electronic Companion.

Make the **45° objective split** the signature figure. CVaR achieves 2.47× efficiency while probability MSE reaches 1.068× MC. That observation connects T3, T6 and the practical decision problem exceptionally well.

## 3. Final handoff

ArchiveSubspaceIS_R7_signoff.md contains the detailed corrections, arithmetic checks, source links and manuscript allocation.

YAML

`verdict: APPROVE_CODE_STAGE_COMPLETE
study1_closed: true
study2_closed: true
post_hoc_reruns_authorized: 0
scientific_all_gates_passed: false
manuscript_reporting_corrections_required: true
new_direction_proposed: false
next_stage: paper-writing-relay`

**My recommendation is unequivocal. Stop experimenting and start writing.** The strongest contribution is the characterization of when archive guidance works, when objectives diverge, and where finite-budget protection fails.

ArchiveSubspaceIS_R7_signoff.md

ChatGPT 可能会出错。请核查重要信息。
