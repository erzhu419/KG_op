# OR upgrade v2 preregistration

This protocol freezes the design before any formal target is generated. The question is whether a planner on a recurring network should purchase localization evidence. A successful dry run or local smoke is a wiring check. Formal launch requires the separate review decision.

## Population and streams

The sampling units are ten distinct directed public graphs. The families are **public-topology-derived recurring FC-MCNF families** with strong forcing and outsourcing. The graph list was informed by earlier smoke runs. We assess new realizations within each graph with a separate fit per graph. Canad retains native economics with perturbations, SNDlib uses a bidirected, rescaled single-module adaptation with at most 36 OD pairs, and Sioux Falls uses simulated OD pairs and hop-scaled capacity. No cross-graph transfer claim is planned.

| Frozen stratum | Graphs in registration order |
| --- | --- |
| Easy | `canad_r02.1`, `sndlib_abilene`, `sndlib_polska` |
| Medium | `canad_r05.5`, `canad_r07.5`, `sndlib_pdh`, `sndlib_geant`, `sndlib_france` |
| Hard | `canad_r08.9`, `siouxfalls_hop_scaled` |

Use `src/benchmarks/public_or_topologies.py` and its SHA256-pinned raw manifest. Save ordered arc endpoints and instance hashes. With zero-based graph position g, stream position s in (train, cal, target, cv, eb, cs, order) and zero-based index i below 100, use seed `20270000 + 10000*g + 100*s + i`. Seeds 0 and 1000 are excluded. Use the instance seed for each paired MIP. Preserve arm order, library versions, node and clocks in the release records.

Each graph has 60 training, 59 primary calibration and 48 target instances, subject only to the pre-target budget gate. The four cross-solver graphs also have 40 calibration extensions. Compute offline Grid diagnostics at prefixes 58, 59, 60, 78, 79, 80, 98, 99 on these four. Tabulate rank, pinned rows, fallback and cutoff around the jumps in floor((n+1)/20). No prefix selection, refit or repeated online service is permitted.

## First delivery and independent audit

Use a one-thread HiGHS reference with 60 s and native gap 0.0001 for each archive or grading instance. Keep its verified in-budget primal upper bound and full-domain dual independent of competing arms. The online clock starts before retrieval, features and inference. Charge LP completion, model construction, callback inference, primal verification and any repair within 30 s. Keep the actual return clock and failures even after the cap.

At incumbent discovery copy the original columns (binary y, arc-major commodity flows x, outsourcing v). Check finiteness, integrality, mask, nonnegativity, balances, aggregate capacities and strong forcing. Integrality and maximum residual each have limit 1e-6. Recompute the objective conservatively using exact binary64 values and upward rounding. For nonzero tolerable residuals, repair in commodity order using breadth-first paths with arc-order ties. Truncate each path to demand, flow and remaining capacity in exact dyadic units. Drop circulations, outsource the remainder and save the sparse repair. Charge the larger of the repaired cost and the nonnegative original flow cost, including fixed costs. Preserve the vector, repair evidence, instance and mask digests, bound source, status, prediction, issue time and return time. Numerical dual validity remains a solver assumption. Reject nonpositive, inverted, missing or wrong-domain evidence. Use exact integer ratios on the recorded numbers with zero gap tolerance.

| Domain | External predicate with 0 < L ≤ U | HiGHS gap g | SCIP gap g/(1−g) |
| --- | --- | --- | --- |
| Full, including no-fixing fallback | 100U ≤ 102L | 2/102 | 2/100 |
| Restricted, same mask | 101U ≤ 102L_R | 1/102 | 1/101 |

Both engines use zero absolute gap. Test the deterministic predicate first at every eligible event. Freeze the first qualifying verified snapshot after the checks and interrupt immediately. A terminal vector is eligible only at its own verification time. Native termination without external qualification is unissued. Never substitute a later solution for the first receipt.

Grade unissued as UNCERTIFIED. For issued U and a valid independent reference, grade GOOD when 100U ≤ 102L_ref and BAD when 100U > 102U_ref. Every incumbent must satisfy U ≥ L_ref. Full-domain evidence also requires L_verified ≤ U_ref, including on unfixed fallback. A restricted lower bound may exceed U_ref. Contradictory or invalid evidence and unresolved grades are AMBIGUOUS. Service Y is first issue seconds if GOOD and 30 otherwise. Also report ambiguity endpoints, delivery and failure denominators, late returns, and first and terminal severity. For z ranging from U_ref to L_ref report both endpoints of max(0, U/z − 102/100). For the separate expected-loss scoreboard divide this excess by (102/101)(1/10), clip at one and multiply by the issue indicator. Unissued loss is zero. The upper endpoint uses L_ref, with [0,1] for an unresolved issued bracket. Terminal diagnostics cannot revise Y. A missing verified terminal vector leaves its loss in [0,1]. Count missing terminal vectors, solver failures and rejected solver hints separately. Preserve effective incumbent and lower-bound changes through first issue, with event and decision times, prediction, certification and the source of each lower bound (initial full LP, native full dual or native restricted dual).

## Service arms and calibration

Use the frozen EB ensemble with backbone prior, hidden size 64, 160 epochs and offsets 11, 48, 85 from the fit seed. Use verified training witnesses only. Round arc probabilities at 0.5 for the common warm hint and complete its continuous columns by HiGHS LP. Use the existing nested log-odds exporter at gamma (0.4, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.9, 3.3, 3.8, 4.4, 5.0, 5.8, 6.8, infinity). Full index F is 15.

Interleave eight paired HiGHS paths per target. Permute the following list once with the graph's order seed, rotate right by target index and retain the induced order for SCIP. Distribute complete targets round-robin by graph in the scheduler's live pool. Cold has no hint. Retrieval uses standardized training contexts and the cheapest LP completion among the three nearest Euclidean neighbors, breaking ties by archive order. WarmFullDomain uses the common EB hint and no fixing or statistical stopping. CS-Warm-Fixed adds only the causal monitor. Grid and Screened-Whole use binary calibration. UB-CRC-Grid and UB-CRC-Probed use the expected-loss calibration. No fixing leaves the EB hint in place. All unfixed EB paths use the optimal unfixed feature LP objective as an additional full-domain lower bound starting with the first native callback. This includes the warm control and both CS phases. The fixed-y LP supplies primal evidence only.

Fit the Clarke–Stellato LSTM and scaler on training traces alone, hidden size 128, 80 epochs, dt 0.25, 60 s training horizon. Train on the first observation in each quarter-second bucket plus the final state, retaining raw callbacks. During monitoring, update the recurrent state at every observed verified event, including the warm start and any eligible terminal observation. Use the baseline's 4, 12 and 20 observation trailing windows and actual elapsed time. Use an independent 30 s full-domain EB warm run on each primary calibration instance, with statistical interruption disabled. Replay the same causal event features online. Record predictions at verified positive-dual ticks. The score is the minimum nonnegative finite prediction through the first proven safe tick inclusive. A genuinely safe pre-dual prefix without a deployable prediction scores positive infinity. Broken or incomplete evidence and never-proven safety score zero. Use the third smallest score of 59. Rank zero or threshold zero disables statistical stopping. Require full scope, 0 < L ≤ U and finite 0 ≤ predicted gap < threshold, excluding ties. Report threshold, missing predictions, triggers and grades against the independently run warm control.

### Binary marginal contract

Use `binary_marginal`, cut 1/100, target 1/50 and delta 1/20. For n = 59, h = floor((n+1)/20) = 3 and k = n+1−h = 57. Use the kth upper index. Grid maps verified 1% witnesses to the smallest compatible mask, pins all others to F and buys no probes. Record invalid references, valid wide brackets, verified full mappings and final full rows separately.

Run the following orders against the same references. Each probe gets one second including mask setup. A hit requires an in-budget verified incumbent with 100U ≤ 101L_ref. Search the midpoint floor((lo+hi−1)/2), lowering hi on hit and advancing the search cursor on miss. A miss makes no infeasibility claim. In every acquisition, an independently verified probe below its reference lower bound voids that schedule. Return F and retain the contradictory raw witness, time and charges. Start at lo = 0 for eligible rows and pin invalid references to F. Resolve the rank when lower and upper ranks agree.

- Whole completes rows in descending initial hi, then ascending archive index.
- Partial chooses a row straddling the upper rank by least depth, largest hi, then archive index.
- Screened-Whole additionally pins wide brackets. Short-circuit at h pinned rows.
- DeferDF descends a full row until first hit or exhaustion. Stop once h rows exhaust. When fallback becomes impossible, sort the paused upper endpoints once in descending order, breaking ties by archive index. Resume cached intervals depth-first and check rank resolution after every probe in both phases.

### Expected-loss contract

Use `ub_crc_expected`, severity scale 1/10 and alpha 1/20. This contract controls expected clipped loss only. For every valid reference witness at j, bound all columns from j onward by min(1, 10 max(0, U/L_ref − 101/100)). Start unknown cells at one and set F to zero. Choose the first column satisfying (1 + sum of row losses)/(n+1) ≤ 1/20, defaulting to F.

UB-CRC-Grid uses witnesses alone. UB-CRC-Probed buys at most three one-second probes. At each step take the column immediately before the current cutoff. Select the largest positive loss among valid, untried row-column pairs there, breaking ties by archive order. Register **every** verified consistent in-budget best incumbent, including binary misses. Tighten its column and all larger columns by pointwise minimum and recompute. Stop at zero cutoff, exhausted eligibility, h = 0 or the cap. Each schedule pays its own requests and overhead.

## Training-only purchase decision

Permute 60 training indices once using NumPy default_rng with the cv seed. Rotate left by 10f for f from 0 through 5. Use the first ten for V, next twenty for A and last thirty for P. Only P fits the predictor, scaling and retrieval library. Use default_rng([cv seed, f, 1]) for the fit seed, then one 59-draw bootstrap with replacement from A per held-out task and paired service order. A and V share the same fold model. A repeated row incurs a repeated purchase even if identical replies are physically cached within the fit. Each held-out V appears once. Grade after running Cold, Retrieval, Grid, Screened-Whole and both CRC variants. Never load formal calibration or target data for these estimates.

Average Y by arm, retain signed paired witness-minus-probed gains and mean acquisition seconds per simulated archive. Report the held-out fixed fraction, valid mean (U_ref − LP)/U_ref as a proxy and the measured total simulation wall. Overlapping folds and bootstrap reuse limit extrapolation to a fresh archive. Seal the decision before calibration and again before probing. Retain all sunk expenses even when declining further purchases.

### Expense checkpoints

1. Before training, both adaptive rules commit to buying the training archive if absent. This decision is frozen in the release hash. Ownership waives only previously purchased reference records. The selector pays the entire six-fold simulation and final EB fit including the retrieval index. The executable outside rule pays for the fold retrieval indices, paired Cold and Retrieval service trials, grading and final retrieval setup. These expenses remain incurred whichever action wins.
2. Before calibration, choose the cheaper predicted outside action, ties to Cold. At this checkpoint no additional training fees remain for Retrieval. Require a valid mean LP proxy above 0.02 and predicted fixing of at least 0.15. For each contract, predict probe net saving as its signed paired gain less its simulated schedule cost divided by N. Credit it only when strictly above 0.25. Buy calibration only if predicted outside service minus predicted Grid service plus credited net saving minus unpaid predicted calibration reference cost per job strictly exceeds 0.25. Use the mean of the bootstrap archive bills for that prediction. Missing training evidence leads to the outside rule.
3. Before probes, expose only the primary Grid indices and pin count. Binary pin count at least h sends a buyer back outside with all incurred expenses retained. The expected-loss contract has no binary pin override. Otherwise buy the probed schedule exactly when its predicted net saving exceeds 0.25. Seal both checkpoints before exposing further evidence. Both the suite and the standalone entry point use the exact V2 selector.

For the realized bill, replace estimated calibration charges by actual primary reference costs when unowned, plus calibration model loads, mapping, Grid scheduling and any purchased schedule including duplicate requests. A deployed model pays one representative load, the mean measured load time. Charge all setup seconds divided by N plus mean Y. Charge fixed competitors only for components they use. Exclude retrieval index construction from fixed EB arms. Include LSTM fit, calibration model loads and monitored calibration for CS. Report the three decision increments plus the deployment model load as a fourth setup increment. Keep economic costs separate from physical worker-seconds. The compact selector can be replayed with target files absent. Recompute paired forecasts from saved Stage 1 observations with their original timings, never by timing the experiment again.

## Primary comparison and solver slice

Freeze `ExAntePolicySelectorV2` versus the executable training-only outside rule choosing the lower forecast service plus incremental purchase cost/N among Cold and Retrieval, ties to Cold. Primary settings are **binary_marginal, n = 59, N = 200, train_only**. For each graph subtract the selector's mean service plus incurred unowned expenses/N from the outside rule's counterpart. The primary practical threshold is a ten-graph equal-weight mean **strictly above 0.25 s/job**. Report graph differences, worst graph loss, ten leave-one-graph-out means, fixed-arm regret and sensitivity to ambiguous grades. Report both contracts separately for every N in {48, 200, 500, 1000} crossed with {none, train_only, train_and_cal}. Reuse observed service means. These are descriptive scenarios on fixed graphs, with a single calibration archive per graph. No confirmatory p-values, independent-replication interpretation or empirical validation of a 5% marginal bound is planned.

Use **canad_r05.5, sndlib_geant, sndlib_france, canad_r08.9** for the cross-solver slice, including the hard Canad graph. Pair Cold, Retrieval, Screened-Whole and UB-CRC-Grid on the identical 48 targets per graph or the gated 32. Require PySCIPOpt 6.2.1, `require_pyscipopt=True`, fixed randomseedshift, lpseed and permutationseed. Reuse Stage 3 masks and binary hints, recharge the common preprocessing clock and recompute LP completion. Report paired differences in differences relative to Cold for the MIP engine change. Keep the two contracts distinct.

Stage 3 uses `bmp-py310-20261129` with HiGHS 1.16.0. Stage 4 uses `p3-scip-py310` with HiGHS 1.15.1 for LP completion before SCIP. Both stages record the exact library versions per target and each arm's warm-start LP objective, when available. A common binary hint can yield different completed LP solutions and objectives across versions. Interpret the paired differences with this additional source of variation in mind. The local smoke records its own installed versions separately.

## Allocation, execution and failure policy

Cap the entire new cohort at **28.0 allocated core-hours** (100800 core-seconds) within 31.624 remaining. After Stage 2 seal, project total cost including both target stages from training and calibration telemetry. For one additional paired target on every graph, sum the mean primary reference seconds, mean model load and mapping, all six held-out service return means and twice the CS calibration mean for WarmFullDomain and CS on each graph. On the four paired graphs add one more load and mapping plus twice the four matched HiGHS means as the SCIP proxy. For n targets use cumulative allocated seconds plus 600 seconds of reserve plus 1.2 times n times this sum. These telemetry proxies do not replace the allocation watchdog. If 48 exceeds the cap, uniformly reduce to 32 before any target opens. If 32 exceeds it, stop. Never change target count, graphs, arms or seeds after opening targets.

The offline check is `python3 -B experiments/dispatch_or_upgrade_cluster.py --dry-run`. Following separate launch approval, deploy the committed archive once with `--sync` to `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/or_upgrade_v2/`. For each row in order, invoke the dispatcher with `--submit --stage NAME`, reconcile scheduler exits, then `--finish --stage NAME` before submitting the next row.

| Stage | Items |
| --- | ---: |
| stage1-train | 600 |
| stage1-fit | 10 |
| stage2-cal | 750 |
| stage2-seal | 10 |
| stage3-target-highs | 480 or 320 |
| stage4-target-scip | 192 or 128 |
| aggregate | 1 |

Use scheduleurm submit-cpu-batch, node001 through node006, live physical cores, vram=0 and one thread per worker for OMP, MKL, OpenBLAS and each MIP. Use bmp-py310-20261129 except p3-scip-py310 for Stage 4. Before admission, price every shard in the complete live CPU plan against its item-proportional share of remaining worker-seconds. Each worker must have more than 10 seconds. Reject and charge any startup that differs from the admitted partition.

Charge allocated wall times workers including idle workers. Reserve and charge 10 seconds per worker for shutdown and publication. Stop the worker process group at the reserved deadline even if settlement reads block. Extend the deadline only with a refund read before that deadline. Keep the parent kernel timer armed through exit, with one second of slack inside its charged reservation.

Supply scheduler results for every shard keyed by start with `--finish --stage NAME --observed-wall-sec '{"0":{"observed_wall_sec":123.5,"exit_code":0}}'`. Release unused reservations and advance only after verifying the start, completion and settlement records and confirming a zero parent exit code within the shard cap. Charge the larger of the local wall time and the highest scheduler observation. Retries retain failures and higher wall times. Verify release and predecessor SHA256 pins and exclusive item claims. Preserve partial records, failed jobs and charges. A missing, interrupted or failed shard blocks advancement. No automatic requeue, replacement, resampling or local fallback. Keep raw traces and models on the server.

The disjoint non-formal smoke uses only canad_r02.1, seed base 999000, 12 training, 6 calibration, 4 targets and three reduced folds with P/A/V = 6/4/2. Use two training epochs and both bindings. At this size h = 0. Separate callback controls use the trained LSTM and an all-open LP warm hint on seed 999200 with threshold 1 on each engine. These controls supply no formal evidence. Smoke receipts store the original columns in little-endian binary64, compressed with zlib then base64-encoded, with a SHA256 of the uncompressed bytes.
