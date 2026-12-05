# Paper 3 — Round 6 Stage P Pre-Launch Clearance

**Review date:** 2026-12-05 (Asia/Shanghai)  
**Reviewed commit:** `f3547964aa7a0cb9d211678b7d75db3e26dc05a3`  
**Branch:** `paper3/latent-stalactite-bo`  
**Run:** `stage_p_pilot_v1`  
**Cohort:** seeds 20–39 × four cells = 80 shards, seven arms per shard = 560 arm runs.

## Verdict

**GO_LAUNCH_STAGE_P.** No concrete scientific, statistical, accounting, or execution blocker was found in the reviewed frozen release. No protocol amendment or production-code change is required by this review.

This is clearance to execute the frozen pilot. Scientific promotion remains governed by the complete-cohort, conjunctive five-gate decision already implemented in the contract.

## Release identity

The code digest was independently reconstructed from the sorted list of 17 module paths and file bytes, with the specified NUL separators. The specification and canonical jobs digests were independently checked. All three match the user's frozen values exactly.

| Item | Independently verified value |
|---|---|
| Code SHA-256 | `27717ff0f95afd0fecf635fdec9fd7781ca61154b8ae6f5e5b1e42b364b04caa` |
| Specification SHA-256 | `6eb7e842ae82d24d1693374517097caab2b395f5e4164e94f6c90d7682b62057` |
| Jobs SHA-256 | `38660e5f0fb6da976822f51321ba37b0e3a50c9a1c8ab5b158da1a2b3f7f6f10` |
| Manifest validation | No violations |
| Archived Phase 0 files | 10/10 byte-identical to `78aa15ffa1dee65cc02549da841453ab926dafff` |
| Attached Stage P specification | Byte-identical to `docs/02_stage_p_contract.md` in the reviewed commit |

## Independent verification

**Full regression result:** **32 passed in 436.11 seconds, zero warnings under `-W error`.**

The local command used `pytest -v -W error tests/test_stage_p_contracts.py tests/test_stage_d_and_prequential.py`, with OMP/OpenBLAS/MKL/NumExpr threads set to one. `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` isolated the repository tests from unrelated installed pytest plugins; the repository's warning policy and tests were unchanged.

Additional independent numerical checks used synthetic inputs, with zero benchmark calls:

- 500 utility trajectories were compared with an independent formula based on intervals between HF completion costs. Maximum absolute difference in A: `6.661338147750939e-16`.
- 1,000 normalized Student-t5 log densities were compared with SciPy's Student-t implementation using scale `sqrt(var_obs)`. Maximum absolute difference: `3.552713678800501e-15`.
- A nonconstant, mixed-sign paired contrast was checked against independently computed bootstrap means and interpolated order statistics, using the frozen 100,000-resample index matrix.

No real benchmark evaluation on confirmation seeds 20–39 was performed. Regression runs use discovery seed 0 or synthetic fixtures. No production files were edited and no cluster jobs were submitted.

## Scientific and policy clearance

All file references below are relative to `Latent_Stalactite_BO/` at the exact reviewed commit.

| Requirement | Audit conclusion | Implementation evidence |
|---|---|---|
| Pure-HF objective parity | All seven arms use the same SAAS objective factory, fit only to `f_hi`, and use the shared latent sampler. | `src/optimizers/stage_p_arms.py:159–166`, `837–845`, `899`, `944` |
| Source-free matched control | NullFamily0 has no source calls/features and uses normalized .5/.5 null priors and the same bank proposal/TR recipe. | `stage_p_arms.py:630–646`, `700–729`, `917–965` |
| Strict expensive-only low-fi information | Expensive constraint columns are selected before validation, storage, low-fi surrogate fitting, or representation fitting. StochNet c3 is excluded from the source bank and HF15 statistic. | `stage_p_arms.py:265–289`, `342–356`, `434–459` |
| Shared cheap exact g3 | The algebra matches the oracle, invokes no simulator, and is used by every arm when evaluating StochNet candidates. | `stage_p_arms.py:169–179`, `585–599`, `852`, `882–885`, `913`, `963`; `src/benchmarks/stochnet_60d_mf.py:189–195` |
| Paid nested prefixes | Query-index-keyed low-fi responses preserve 100+500 versus 600 equality. Future responses are evaluated only when the corresponding slice is purchased. | `stage_p_arms.py:254–311`, `673–688`, `1049–1061` |
| Causal prequential forecasts | HF9/HF10 are forecast from the first eight/nine observations before querying the next response; the subsequent BO loop also saves forecasts before the HF call. | `stage_p_arms.py:731–823`, `967–1035` |
| Exact HF15 rule, no reset | Uses scores t=8..14, the best Ridge/KRR versus best Iso/SAAS cumulative score, expensive constraints only, positive parts, threshold >=1. Purchase follows HF15; the source fit changes for HF16 while weights, scores, null tracker, TR and incumbent persist. | `stage_p_arms.py:434–459`, `1037–1062` |
| Shared full-pool sampling | All latent draws use the same mean/covariance adapter. Nonfinite or materially indefinite inputs fail closed; only the declared numerical tolerance permits clipping. | `stage_p_arms.py:182–207`, `413–431`; `src/models/prequential_bank.py:554–609` |
| Uninterrupted family bound | The tracker retains normalized expert/null-family likelihood histories. The implementation supports the stated pathwise prediction-loss identity; the pilot's economic safeguards remain separate empirical gates. | `prequential_bank.py:1188–1301`; `stage_p_arms.py:1071–1089` |

## Accounting and statistical clearance

The endpoint is reconstructed from raw observations and canonical source tariffs. Initial source cost accrues before HF1. During an evaluation or HF15 purchase gap the preceding feasible incumbent remains in force. A new incumbent starts contributing at its observation cost, and an improvement at exactly B changes the terminal endpoint but adds no area. The terminal infeasibility penalty is `f_ref + min_sum_positive_violation`.

Evidence: `src/optimizers/stage_p_arms.py:462–581`; `experiments/run_stage_p_pilot.py:450–516`, `542–553`, `762–785`.

The aggregator reconstructs Student-t scores, weight trajectories, HF15 purchase decisions and Theorem B. It checks pre-observation timing, model/source versions, exact shared initial observations, and bitwise Adaptive/Fixed100 correspondence through HF15 and throughout stopped runs. Freshly recomputed scores determine the threshold side; tolerated cache discrepancies cannot flip the purchase decision.

Evidence: `run_stage_p_pilot.py:598–785`, `812–896`.

The 20 seed rows remain paired in each cell. A single `PCG64(20261205)` index matrix supplies all 100,000 bootstrap replicates; central .025/.975 quantiles use linear interpolation. Contrast signs, strict inequalities, the sole primary candidate and all conjunctions match the frozen contract:

1. StochNet R1 mean Adaptive gain >=.02 and LCB >0 against SAAS, NullFamily0 and Layer0-SAASobj.
2. Both R3 cells: Adaptive LCB >−.03 against both SAAS and NullFamily0.
3. StochNet R1: Adaptive LCB >0 against Fixed100 and >−.02 against Fixed600.
4. Each R3 cell: Adaptive LCB >−.02 against Fixed100 and mean low calls <=150.
5. StochNet R1 and both R3 cells: terminal baseline-minus-Adaptive LCB exceeds the corresponding negative margin, .45 for Ring or 5 for StochNet, against both source-free controls.

Evidence: `run_stage_p_pilot.py:902–925`, `1067–1085`, `1130–1154`, `1171–1224`.

Missing, duplicate, malformed, nonfinite or inconsistent cohorts return `INVALID_COHORT`; disabling live digest verification or changing the bootstrap count cannot produce promotion. Evidence: `run_stage_p_pilot.py:142–162`, `929–1065`, `1253–1262`.

## Execution clearance and trust boundary

The dispatcher claims the run directory exclusively, stages the snapshot/jobs/manifest, removes write permissions, moves them to their final paths, seals the parent, and compares the remote bytes with pre-copy local expected hashes before submission. Workers validate the manifest and jobs digest before running. The submit command selects the six named nodes and single-threaded CPU execution, and dispatch is restricted to task IDs returned by that submission.

Evidence: `experiments/dispatch_stage_p_cluster.py:72–83`, `123–169`, `178–230`; `experiments/run_stage_p_pilot.py:1309–1324`.

Shard publication is atomic and exclusive. Collection requires exactly 80 JSON shards and exclusively claims `.collect_claimed`, performs aggregation with a 300-second timeout, seals the outputs, and requires a matching remote SHA-256 before exclusive local publication.

Evidence: `run_stage_p_pilot.py:165–182`, `1266–1282`; `dispatch_stage_p_cluster.py:249–309`.

I accept the documented triage of post-HF15 raw-g3 tampering. The agreed aggregator authenticates consistency between supplied raw receipts and derived results; it does not re-execute the benchmark to authenticate every raw oracle response. I found no live implementation defect that turns the excluded c3 channel into bank information. An additional oracle-replay requirement is not a launch condition.

The Stage P dispatcher derives its initial expected digests from its local release tree rather than an independent hard-coded Git pin. This clearance applies specifically to the clean reviewed tree and the three exact digests above. No mismatch was observed, so that design choice does not create a HOLD for this release.

The external scheduleurm installation and current cluster capacity were not independently exercised from this workspace. The submitted dry-run receipt supplies that live-environment evidence; local tests exercise the actual staging/verification/collection command construction with mocked transport and scheduling. This review did not launch the pilot.

## Final disposition

**Open launch blockers: none. Required fixes before this frozen pilot: none. Verdict: GO_LAUNCH_STAGE_P.**

The scope remains the frozen 80-shard pilot and the existing complete-cohort decision rule. A failing or inconclusive gate does not promote Phase 1, and a malformed cohort is an integrity failure rather than a scientific pass.
