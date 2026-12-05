# Paper 3 — Round 7 Empirical Verdict and Strategic Fork

**Review date:** 2026-12-05, Asia/Shanghai  
**Reviewed commit:** `30d8871eadb7e56756b43745e9dc38ecfaeb8a4f`  
**Run:** `stage_p_pilot_v1`  
**Official review disposition:** **`STAGE_P_KILL_DO_NOT_PROMOTE_PHASE1`**  
**Research recommendation:** Retire/archive the current `Latent_Stalactite_BO` v1/v2 project and start a fresh Paper 3 question.

## 1. Empirical sign-off and verification boundary

The frozen pilot failed its promotion contract. Keep the authoritative JSON's machine verdict `STAGE_P_KILL_OR_INCONCLUSIVE` unchanged, and record this review's human research decision separately as `STAGE_P_KILL_DO_NOT_PROMOTE_PHASE1`. No Phase 1 promotion, optional confirmation-seed extension, or retrospective threshold/prior/cost adjustment is warranted.

Independently verified:

- The committed summary, workflow copy and attachment are byte-identical. SHA-256: `0324d375bafdf9e55bf0734351ddd6a45ee24bc50428e81842ccbcdc57009d0a`.
- All 17 production modules and the Stage P specification are byte-identical to cleared commit `f3547964aa7a0cb9d211678b7d75db3e26dc05a3`.
- All three code/spec/jobs digests equal their cleared values.
- The attached handoff is byte-identical to its committed version.
- All 28 arm-table rows and 260 displayed numeric fields match the JSON at the printed precision. The quoted contrasts, confidence intervals and win/tie/loss counts match.
- 160 programmatic arithmetic/transcription checks passed. Every gate and subcheck was independently re-evaluated from the reported contrasts.
- The summary records 80/80 complete, the correct 20 paired seeds per cell, the frozen bootstrap specification, and all Theorem B inequalities holding.

The supplied file is an aggregated result, not the 80 raw shard receipts. This review independently verifies provenance, summary consistency and gate arithmetic. It does not re-run raw-receipt validation or regenerate the confidence intervals from per-seed A/terminal arrays, which are absent. The successful result contains no `violations` field; the reported zero-violation status rests on the previously audited aggregator's successful completion and the execution handoff. No cluster calls or new benchmark evaluations were performed.

The reported collection workaround is consistent with the source: `find` at `experiments/dispatch_stage_p_cluster.py:254` precedes the exclusive claim at line 256 and aggregation at line 260; `set -euo pipefail` exits on the reported failure before the claim or analysis. Moving `cd snapshot` before `find` does not change the cohort or statistical method. Preserve the actual command/task receipts in the archive. The approximate 85-second cluster wall-time statement cannot be independently authenticated from the supplied summary.

## 2. Frozen gate decisions

All A contrasts below use Adaptive minus the named control. Brackets denote the stored paired 95% bootstrap interval.

| Gate | Verified result | Decisive evidence |
|---|---|---|
| G1: StochNet R1 operational gain | FAIL | Versus SAAS: −0.1006894 [−0.1659093, −0.0358643]. Versus NullFamily0: −0.0925881 [−0.1467075, −0.0396786]. The Layer0 comparison passes. |
| G2: R3 non-inferiority | FAIL; 0/4 checks pass | Ring LCBs against SAAS/NullFamily0: −0.0791916/−0.0570963. StochNet: −0.0899972/−0.0901067. All fail the required LCB >−0.03. |
| G3: value of expansion | FAIL | StochNet R1 versus Fixed100: −0.0385560 [−0.0746330, −0.0079864]. The Fixed600 comparison passes its −0.02 NI margin. |
| G4: rejected-source expenditure | FAIL | Ring R3 commits 4/20, mean low calls 200 > 150. Both A-NI subchecks pass. StochNet R3 commits 0/20 and uses 100 low calls. |
| G5: terminal safeguard | PASS; 6/6 checks pass | Every registered terminal NI margin is met. This permits losses within the margin; it does not establish equality or superiority. |

The primary aligned StochNet cell supplies affirmative evidence against the candidate under the frozen intervals, beyond simply missing a superiority threshold. Mean A is 0.2836131 for Adaptive versus 0.3843025 for SAAS, a 26.2% relative reduction. The expansion policy also loses to Fixed100 on Ring R1: −0.0213698 [−0.0392709, −0.0049619]. The Ring contrast is corroborating secondary evidence; it does not alter the registered primary gate definitions.

Because Adaptive and Fixed100 have the same pre-commit trajectories and identical stopped runs, their contrast evaluates the implemented expansion policy, including its source-model change, purchase cost and shorter HF horizon. It does not isolate the monetary cost alone.

The central conclusion is that source prediction-loss protection did not deliver economic value for the optimization policy. Theorem B compares predictive densities along the visited trajectory; A compares policies with different observations, decisions and cost histories.

## 3. Correct the post-mortem before archiving

1. **Replace the universal strict-monotonicity claim.** Fixed100 beats NullFamily0 in both Ring cells: R1 A 0.5237978 > 0.5142816; R3 A 0.5219636 > 0.5142816. StochNet R3 Adaptive equals Fixed100 exactly. The supported observation is that SAAS has the highest mean A in each cell, and the implemented expansion policy fails to add value over Fixed100 in both aligned cells.

2. **Describe G2 as failure to establish NI.** Each of its four intervals includes both −0.03 and zero. The pilot does not statistically establish material harm in every R3 comparison. Conversely, G5 passing is compatible with terminal inferiority: StochNet R1 SAAS-minus-Adaptive terminal score is −1.2975833 [−2.5029020, −0.0977292], inside the allowed 5-unit NI margin.

3. **Remove the claim that transfer activates only after HF15.** Source experts are fitted before the initial HF observations; scores and weights update after HF9/HF10, and bank-based BO begins at HF11. HF15 controls the additional 500-source-call purchase. Source: `src/optimizers/stage_p_arms.py:673–688, 731–823, 917–965, 1037–1062` at the reviewed commit.

4. **Remove the “17× negative ROI” interpretation.** Fixed600's StochNet R1 first-feasibility cost 32.80 includes one failure censored at B = 52. Subtracting the initial source cost 12 produces a restricted/censored HF index, not an uncensored average success time or a causal ROI estimate. The defensible direct observation is an 11.30-unit increase in mean censored cost to first feasibility versus SAAS, with 19/20 versus 20/20 terminal feasibility and lower A.

5. **Do not uniquely blame L15 or declare feasibility solved.** Both aligned-cell Fixed600-minus-AmbientOnly600 intervals cross zero, and the ablation redistributes source prior mass. No incremental geometry value has been established; intrinsic harm from the encoder has not been isolated. Likewise, 20/20 terminal feasibility does not eliminate early-feasibility opportunity: SAAS still uses mean 21.50 of 52 cost units before first feasibility on StochNet. This transfer policy failed to exploit that opportunity.

Minor numerical errata:

| Quantity | Correct value |
|---|---:|
| StochNet R1 S15 median | 1.0917108895653187 |
| StochNet R3 S15 median | 0.0014612429745857192 |
| Ring R3 S15 median | 0.023836850374857832 |
| Ring R1 S15 median, not quoted in handoff | 1.8794674925970452 |
| Maximum reported theorem regret | 0.22314355128506236 |
| Exact log(1/.8) bound | 0.22314355131420976 |

The slash-separated median entries are the two middle order statistics. The maximum regret is below the exact theorem bound, but the handoff's literal `max_regret <= 0.2231435` is false. These corrections do not change any gate or the retirement recommendation.

## 4. Strategic fork

**Choose Option A now.** Close the current v1/v2 empirical thesis. Preserve the code, all 80 raw shards, execution manifest, scheduler/collection receipts, tests and negative result. Retain the integrity harness and source-cost accounting as reusable infrastructure. Seeds 20–39 are now used evidence; any successor must receive a new preregistration and fresh independent instances/seeds.

The result rejects this frozen method under this problem and cost regime. It does not prove that every possible asymmetric-channel transfer method fails. A successor would need an independently justified application, not a harder synthetic benchmark or a retrospectively cheaper tariff.

The most defensible new direction would be **cost-aware acquisition of reliable constraint information** with three substantive changes:

- **Useful structure at the feasibility boundary.** The source supplies information about the expensive constraints where HF decisions are made. An especially clear case is a defensible one-sided approximation or certified discrepancy envelope. For constraints g_H <= 0, a valid bound |g_H−g_L| <= epsilon implies g_L−epsilon > 0 certifies infeasibility, while g_L+epsilon <= 0 certifies feasibility. With noisy estimates, noise and adaptation-valid uncertainty must also enter the bounds. This permits a decision-oriented theory instead of relying on global source correlation or LPD.
- **Real economics.** Source data are already available from independent prior operations, their cost is legitimately amortized across repeated target tasks, or their measured query price is sufficiently small. Neither r >= 1000 nor a zero marginal acquisition fee alone guarantees a useful transfer policy. All source-aware competitors must receive the same archive, and preprocessing costs must be reported.
- **Selective acquisition tied to the target decision.** Buy local source information when it can change feasibility screening or an HF action, with explicit purchase limits and abstention. A new theorem must address erroneous screening, decision value or cost—not extend a prediction-mixture identity into an unsupported optimization guarantee.

These are established multi-fidelity themes, so the new contribution must be a real application-specific structural result or a substantive decision/cost guarantee. MF-GP-UCB explicitly assumes fidelity approximation bounds; knowledge-gradient methods explicitly value information per unit cost [1,2]. A new expert bank alone would not supply the missing thesis.

Before funding a successor, require a short problem-and-data qualification study: fix the real task family and measured costs in advance; establish that its source contains useful early, local constraint information; and test a simple source-aware policy against strong HF-only and matched source-aware controls on fresh tasks at equal cost. Only improvements in early feasibility or cost-adjusted utility justify algorithmic expansion. “SAAS has <20% feasibility” or better LPD alone is insufficient.

## References and source artifacts

- Frozen empirical summary: https://github.com/erzhu419/KG_op/blob/30d8871eadb7e56756b43745e9dc38ecfaeb8a4f/Latent_Stalactite_BO/experiments/stage_p_pilot_summary.json
- Frozen source: https://github.com/erzhu419/KG_op/tree/30d8871eadb7e56756b43745e9dc38ecfaeb8a4f/Latent_Stalactite_BO
- [1] Kandasamy et al. (2016), *Gaussian Process Bandit Optimisation with Multi-fidelity Evaluations*, NeurIPS: https://proceedings.neurips.cc/paper/2016/file/605ff764c617d3cd28dbbdd72be8f9a2-Paper.pdf
- [2] Wu and Frazier (2017), *Continuous-Fidelity Bayesian Optimization with Knowledge Gradient*, BayesOpt workshop: https://bayesopt.github.io/papers/2017/20.pdf

**Disposition: archive Latent_Stalactite_BO v1/v2; do not promote Phase 1.**
