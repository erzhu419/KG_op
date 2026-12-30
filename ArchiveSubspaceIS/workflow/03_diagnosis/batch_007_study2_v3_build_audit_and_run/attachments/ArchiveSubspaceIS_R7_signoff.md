# ArchiveSubspaceIS · Round 7 manuscript handoff

**APPROVE_CODE_STAGE_COMPLETE** · Both studies permanently closed. Proceed to `paper-writing-relay`. No further simulation, tuning, scorecard revision or target evaluation.

| Frozen study | Passed | Failed | Overall |
|---|---|---|---|
| Study 1, binding confirm_v1.1b | C1, C5 | C2–C4 | Failed |
| Study 2, study2_v3.0a | S2-1–S2-4 | S2-5 | Failed |

**Suggested lead.** An archive can identify where severe losses occur while missing much of the probability of any loss. We characterize that distinction through the conditional second moment of the chosen objective. Two prospective studies show where archive guidance improves tail estimation and policy choice, and where a short pilot fails to identify harmful transfer.

## Corrections before publication

1. **Basis choice.** All three Study 2 archives selected R. The 35.133× family CVaR gain over MC and 23.039× over A apply to those fitted archives. Always choosing R reproduced the same outcomes. The sparse IEEE-300 result motivated the selector retrospectively. It cannot serve as a prospective switch. Label effective count divided by dimension as coordinate spread.
2. **Comparators.** The [released estimator](https://github.com/erzhu419/KG_op/blob/03932e8154f5affd16dafa36a0627bbf00ff9432/ArchiveSubspaceIS/study2/src/study2_is/adaptive_cv.py#L148-L162) gives both projected CE arms a paid focused pilot and an MC fallback. The [safety panel](https://github.com/erzhu419/KG_op/blob/03932e8154f5affd16dafa36a0627bbf00ff9432/ArchiveSubspaceIS/study2/src/study2_is/scoring_v3.py#L17-L29) excludes both. Delete all CE shift claims. The aligned family CVaR values for archive CE, static and auto are 38.944×, 36.906× and 35.133×. In the separate Supply angle panel, auto achieved 25.63× at 0°. At 90° and B = 256, static versus deployed MSE/MC was 2.169 versus 1.188 for CVaR and 5.262 versus 1.278 for probability. These are different objectives.
3. **Shared budget.** For the common regime at B = 256, the joint route selected 0.75 and delivered 11.165× CVaR efficiency (lower bound 8.269) and 1.044× probability efficiency (lower bound 0.931). The latter clears the 0.80 floor. Only B = 512 has a probability lower bound above one. The decoupled results cost 2B for both services. The 1.000× probability result is MC by construction. At B = 256 the reported equality of raw and adaptive estimates supports no incremental gain from slope clipping. Count 1,920 fold coefficients from 960 runs. The `v22_R` arm label describes the proposal. The [scorecard](https://github.com/erzhu419/KG_op/blob/03932e8154f5affd16dafa36a0627bbf00ff9432/ArchiveSubspaceIS/study2/src/study2_is/scoring_v3.py#L14-L30) uses `p_cv_adaptive` for its primary probability column and stores `p_cv_v22` separately for integrity.
4. **Decision performance.** Lead with paired regret differences versus MC, −17.41 [−20.22, −14.74] and −30.19 [−35.28, −25.13]. Large ratios depend on near-zero denominators. [S2-4](https://github.com/erzhu419/KG_op/blob/03932e8154f5affd16dafa36a0627bbf00ff9432/ArchiveSubspaceIS/study2/src/study2_is/scoring_v3.py#L294-L307) binds against MC. The 12/14 normalized contrasts use individual intervals. Archive CE had a small advantage, and the static contrast includes zero. The six policies share B shocks, with B evaluations per policy. State the reference-bank basis of regret and tolerance PCS.
5. **Integrity.** Report no Holm rejections and no bracket violations. Probability unbiasedness follows from the assumptions of Theorem 1. Fitted RU CVaR has an expectation bracket. Define reported CVaR VRF as an inverse relative MSE, including bias.

## Why S2-5 stays failed

**Safety.** At 90° with fresh independent innovations and true task probability $p$, the activation probability is $a(p)=\Pr\{\mathrm{Bin}(24,p)\ge4\}$ for both 256 and 512. It is 0.1234% at 2% and 16.1545% at 8.93%. The latter is an illustration using the largest estimated reference rate. A panel mean cannot describe that individual task.

For the raw probability estimate at this independent endpoint, let $\bar v$ be the mean conditional variance of the importance weight on activation. Conditional integration variance is $p(1-p)+p\,\mathrm{Var}(W)$ per draw. Hence

$$
R_{\rm raw}=\frac{B}{B-n_0}\left(1+\frac{a(p)\bar v}{1-p}\right).
$$

This diagnostic separates pilot overhead, activation and proposal variability. The overhead falls from 1.1034 to 1.0492. Adaptive CV and fitted RU require their own analyses. The 2% range is sufficient for the specified probability bound. The RU certificate additionally depends on the stipulated loss law. Coast reversal does not impose independence. At 90° and B = 256, CVaR missed certification despite a point estimate below 1.25 (1.188, upper 1.291). Probability exceeded it even at the point estimate (1.278, upper 1.469). Higher rates plausibly contribute. They do not identify the cause.

**Prediction.** The [released scoring rule](https://github.com/erzhu419/KG_op/blob/03932e8154f5affd16dafa36a0627bbf00ff9432/ArchiveSubspaceIS/study2/src/study2_is/angle_sweep.py#L60-L120) uses replay 0 for the score and replays 1–39 for labels. The near-unit sensitivity subset uses $|\mathrm{VRF}-1|>0.10$. Two all-positive strata make the equal-angle endpoint undefined. At 45° there was one negative. Of $119\times41=4,879$ positive-negative pairs, only $31\times1+19\times13+5\times27=413$ share an angle. Thus 91.5% cross angles. Pooled AUC 0.8929 trails the angle-only diagnostic 0.9394. The 160 observations represent 32 matched tasks.

**75° arithmetic check.** The [dossier](https://github.com/erzhu419/KG_op/blob/592327268ac94196df75292740f77dfee57e632f/ArchiveSubspaceIS/workflow/03_diagnosis/batch_007_study2_v3_build_audit_and_run/05_plan_fidelity_and_integrity_audit.md) gives positive scores proportional to $(0,0,0,0,1)$ and nine of 27 negatives at $H\ge2$. If $a$ negatives have zero hits, $18-a$ have one. Midrank AUC must be

$$
\frac{4(a/2)+a+(18-a)/2}{5\cdot27}=\frac{9+2.5a}{135}.
$$

No integer $a$ yields 0.2556 to four decimals. Only three reported cases met $H\ge4$. Reconcile the counts from the frozen `gates.S2-5.prediction_rows` or omit this breakdown. Even a reconciled inversion is descriptive. Replay-zero decisions cannot directly cause later-replay labels.

## Main paper and Electronic Companion

| Pages | Material |
|---|---|
| 1–3 | Open with the decision problem and the 45° objective split. Show both overall verdicts. |
| 4–7 | Model, budgets and T1. Separate the legacy 0.01 clipping bound from the adaptive identity. |
| 8–12 | T3 projection and proposal errors, then T6 Gaussian loss of information. Monotonicity concerns optimal projected variance for a fixed integrand. |
| 13–16 | T2 rank assumptions, algorithm, then T4–T5 safety conditions and limits. |
| 17–20 | Study 1 results and the boundary that motivated Study 2. Mark exploratory geometry explicitly. |
| 21–27 | Study 2 shared-budget frontier, paired regret table and angle plot with separate probability and CVaR panels, uncertainty and class counts. |
| 28–29 | Practitioner decision rule and failures of prediction. |
| 30–32 | References and layout margin. |

Put full proofs, rank calibration, bootstrap details, per-arm tables, both original and binding scorecards, negative controls, amendments and audit chronology in the Electronic Companion.

## Evidence boundary

The supplied dossier matched the pinned copy. The [release](https://github.com/erzhu419/KG_op/blob/03932e8154f5affd16dafa36a0627bbf00ff9432/ArchiveSubspaceIS/study2/manifests/protocol_manifest_study2_v3_0a.json) source digest `91e78e35…` and manifest digest `00266f33…` matched the [completed receipt](https://github.com/erzhu419/KG_op/blob/592327268ac94196df75292740f77dfee57e632f/ArchiveSubspaceIS/workflow/03_diagnosis/batch_007_study2_v3_build_audit_and_run/04a_completed_live_receipt_study2_v3_0a.json), which lists 192 shard digests and summary digest `e36da275…`. The [failed preparation](https://github.com/erzhu419/KG_op/blob/592327268ac94196df75292740f77dfee57e632f/ArchiveSubspaceIS/workflow/03_diagnosis/batch_007_study2_v3_build_audit_and_run/03b_failed_terminal_prepare_receipt_study2_v3_0.json) recorded one resolved Supply winner and no completed target items. The amendment increased Supply calibration from 4,096 to 16,384 draws/day and pinned acquisition metadata. The binding thresholds and seeds were unchanged.

The archived [first review](https://github.com/erzhu419/KG_op/blob/592327268ac94196df75292740f77dfee57e632f/ArchiveSubspaceIS/workflow/03_diagnosis/batch_007_study2_v3_build_audit_and_run/02_codex_audit.md), [recheck](https://github.com/erzhu419/KG_op/blob/592327268ac94196df75292740f77dfee57e632f/ArchiveSubspaceIS/workflow/03_diagnosis/batch_007_study2_v3_build_audit_and_run/02e_codex_recheck_audit.md) and [last review](https://github.com/erzhu419/KG_op/blob/592327268ac94196df75292740f77dfee57e632f/ArchiveSubspaceIS/workflow/03_diagnosis/batch_007_study2_v3_build_audit_and_run/02i_codex_final_audit.md) each requested fixes. The release uses a $10^{-20}$ denominator floor and includes the [reported regression case](https://github.com/erzhu419/KG_op/blob/03932e8154f5affd16dafa36a0627bbf00ff9432/ArchiveSubspaceIS/study2/tests/test_study2_v3.py#L1043-L1064). Describe remediation in sequence. No independent clean re-audit is evidenced by those three files. The cluster summary and raw shards were unavailable for independent row validation. No study, reduction or test suite was rerun.
