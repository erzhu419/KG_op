# Phase 1B Track A truth audit — PASS_WITH_MINOR_NOTES

**GPT-6 Pro Round-7 non-blocking P2 is closed.** All 23 receipts reconcile, the completed cohort passes its health gates, and none of the three confirmatory hypotheses reached rejection.

## Receipts and ledger

| Stage | Receipts | Exact disjoint coverage | Billable core-hours |
|---|---:|---|---:|
| Stage 1 archive | 6 | `[0,960)` | 7.29533558 |
| Stage 1 target reference | 6 | `[0,288)` | 2.78301053 |
| Stage 2 fit/calibration | 5 | `[0,8)` | 0.05027896 |
| Stage 3 evaluation | 6 | `[0,1152)` | 92.13010114 |

Every shard completed with zero failures and zero `budget_contract_failed`. Sequential binary64 addition reproduced every stage settlement. The 23 receipts sum to **102.25872621** in exact decimal arithmetic. Binary64 `math.fsum` gives `102.25872620999999`, one ULP below the summary field. The Stage 1 target-reference subtotal also differs by one ULP between `math.fsum` and the ledger’s sequential sum.

**`10.12862507 + 9.10104525 + 92.13010114 = 111.35977146 ≤ 130.0` core-hours.** The campaign difference is **`0.000000000000`** in exact decimal and correctly rounded binary64 arithmetic. The exact sum of the stored binary64 inputs is `5.591881124811238e-15` core-hours below the binary64 ledger value before final rounding. Headroom is **18.64022854** with zero active reservations. The aborted ledger retains its 10 budget failures and the **9.10104525** effective-worker charge. Substituting the disclosed Attempt-1 declared-slot upper bound alone gives **123.19220738**. [Settled ledger](experiments/phase1b_tracka_v2_settled_ledger.json), [aborted ledger](experiments/phase1b_tracka_v1_attempt1_aborted_ledger.json)

## Confirmatory statistics

Recomputed from the stored regime means and sample variances. Positive \(\hat\Delta\) favors `Dynamic-RstarQ`. The largest absolute discrepancy was **`1.603e-7`** in \(\nu\) for `EpochMatched-Static-RstarQ`. No requested statistic differed by more than `1e-6`.

| Comparator | \(v_P\) | \(v_M\) | \(\hat\Delta\) | SE | \(T\) | \(\nu\) | One-sided \(p\) |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullDom-Q120-LPComp | .08773517 | .08039819 | .56550117 | .41004068 | 1.37913429 | 141.73010915 | .0850128979 |
| NearestContext-LPComp | .09802833 | .09486389 | −1.19478011 | .43919497 | −2.72038659 | 141.96179370 | .9963320077 |
| Rstar-Cut-Only | .05411916 | .04772805 | −1.46508489 | .31913508 | −4.59079857 | 141.44302460 | .9999951691 |
| Monolithic-Static-RstarQ | .03437091 | .03341322 | 1.81969693 | .26035387 | 6.98932167 | 141.97166038 | \(4.9548293\times10^{-11}\) |
| EpochMatched-Static-RstarQ | .00627636 | .00370712 | .09198033 | .09991740 | .92056363 | 133.17971418 | .1794713849 |
| CutGen-Portfolio | .06371135 | .03967843 | −.82749566 | .32154282 | −2.57351622 | 134.72066317 | .9944257179 |

IUT \(p\)-values for H1, H2, and H3 were **0.9963320077, 0.9999951691, and 0.9944257179**. Holm tested H3 first and stopped. All adjusted \(p\)-values were **1.0**, all three failed the family-level practical criterion, and `all_three_hypotheses_confirmed = false`. Use “none rejected” in place of “falsified.” The displayed Monolithic comparison \(p=0.0\) reflects rounding. [Confirmation summary](experiments/phase1b_tracka_confirmation_summary.json), [launch binding](experiments/phase1b_tracka_launch_binding.json)

## Health and interpretation

- **Health verified.** `all_health_gates_ok = true`, with **11,520/11,520** loaded, zero missing, zero budget-failed, and zero invalid service results. Diagnostics report **11,520** execution audits, **4,608/4,608** pathwise protections, and **6,912 = 6 × 1,152** immutable-scorer checks. The maximum \(B_0\) start was **23.294351 s**, displayed as **23.2944 s**, below **24.0 s**. Spatial OOD statistical delivery and \(N_{\rm BE}\) are `not_applicable` in both regimes. Observed elapsed wall time reached **31.46033 s**, so the valid-service count does not establish a strict 30-second wall-clock maximum. The single verification script exited nonzero because I compared the health map’s shard-stage labels with the ledger’s reservation-stage labels. Direct inspection verified all four health coverage flags are `true`. [Confirmation summary](experiments/phase1b_tracka_confirmation_summary.json), [diagnostics](experiments/phase1b_tracka_v2_diagnostics.json)
- **YA-Cut-Only.** The binding maps `Rstar-Cut-Only` to `YA-Cut-Only`. Its pooled ID capped mean was **5.143955 s**, versus **11.726903 s** for Y-Cut-Only (**56.1354%** lower, exploratory one-sided \(p=9.824\times10^{-32}\)) and **12.153967 s** for Online-Cold (**57.6767%** lower, \(p=7.525\times10^{-32}\)). Against NearestContext-LPComp (**5.414260 s**), YA’s pooled mean was **0.270305 s** lower (**4.9925%**), with the ordering reversing across regimes. The supplied artifacts contain no direct paired variance for that comparison, so they support the descriptive difference only. Both arms delivered statistical 2% quality on **100%** of ID runs. Their ID global 2% delivery rates were **0% for YA** and **100% for retrieval**. [Launch binding](experiments/phase1b_tracka_launch_binding.json), [confirmation summary](experiments/phase1b_tracka_confirmation_summary.json), [diagnostics](experiments/phase1b_tracka_v2_diagnostics.json)
- **ID statistical-service break-even versus Online-Cold.** Recomputed primary/mixed counts were **334/639** for NearestContext-LPComp, **346/548** for YA-Cut-Only, and **3,758/31,622** for Y-Cut-Only-Baseline. All six other comparison arms were `Not dom.` because their delivery rates fell below Online-Cold’s in both regimes despite lower capped means. These counts apply to the ID statistical service under the recorded offline-cost convention. [Diagnostics](experiments/phase1b_tracka_v2_diagnostics.json)