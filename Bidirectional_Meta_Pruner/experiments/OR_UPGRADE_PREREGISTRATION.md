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

### Scope of the risk guarantees

Theorems C and D assume conditional exchangeability of the **entire true loss curve** across calibration and test tasks given training history. Freeze sample size, predictor, nested grid and contract. Every candidate must pathwise dominate the same ideal benchmark by returning a cutoff at least as large as the ideal binary rank cutoff or, for expected loss, the ideal CRC column. Selecting across sample sizes or contracts falls outside this guarantee.

CS-Warm requires conditional exchangeability of the monitored paths given training history, including machine load, solver randomness and real clocks. Identical monitoring code alone cannot establish this condition.

### Binary marginal contract

Use `binary_marginal`, cut 1/100, target 1/50 and delta 1/20. For n = 59, h = floor((n+1)/20) = 3 and k = n+1−h = 57. Use the kth upper index. Grid maps verified 1% witnesses to the smallest compatible mask, pins all others to F and buys no probes. Record invalid references, valid wide brackets, verified full mappings and final full rows separately.

Run the following orders against the same references. Each probe gets one second including mask setup. A hit requires an in-budget verified incumbent with 100U ≤ 101L_ref. Search the midpoint floor((lo+hi−1)/2), lowering hi on hit and advancing the search cursor on miss. A miss makes no infeasibility claim. In every acquisition, an independently verified probe below its reference lower bound voids that schedule. Return F and retain the contradictory raw witness, time and charges. Start at lo = 0 for eligible rows and pin invalid references to F. Resolve the rank when lower and upper ranks agree.

- Whole completes rows in descending initial hi, then ascending archive index.
- Partial chooses a row straddling the upper rank by least depth, largest hi, then archive index.
- Screened-Whole additionally pins wide brackets. Short-circuit at h pinned rows.
- DeferDF descends a full row until first hit or exhaustion. Stop once h rows exhaust. When fallback becomes impossible, sort the paused upper endpoints once in descending order, breaking ties by archive index. Resume cached intervals depth-first and check rank resolution after every probe in both phases.

Theorem B gives DeferDF pathwise weak dominance over Whole and Partial only on collapse paths ($f \ge r$ failures) in its common-depth first-hit search model. It requires the same tie order, common fixed replies, equal nonnegative costs for corresponding steps and free cache restoration. For $f < r$ the second phase can reverse the cost ordering. With $n=59$, $k=57$, all intervals $[0,15]$, the first 57 rows always hitting and the last two always missing, $f=2<3$. DeferDF buys 236 probes, Whole 228 and Partial 230, all returning zero.

### Expected-loss contract

Use `ub_crc_expected`, severity scale 1/10 and alpha 1/20. This contract controls expected clipped loss only. For every valid reference witness at j, bound all columns from j onward by min(1, 10 max(0, U/L_ref − 101/100)). Start unknown cells at one and set F to zero. Choose the first column satisfying (1 + sum of row losses)/(n+1) ≤ 1/20, defaulting to F.

UB-CRC-Grid uses witnesses alone. UB-CRC-Probed buys at most three one-second probes. At each step take the column immediately before the current cutoff. Select the largest positive loss among valid, untried row-column pairs there, breaking ties by archive order. Register **every** verified consistent in-budget best incumbent, including binary misses. Tighten its column and all larger columns by pointwise minimum and recompute. Stop at zero cutoff, exhausted eligibility, h = 0 or the cap. Each schedule pays its own requests and overhead.

The sharp tail bound applies to the restricted optimum event $\{z_R^\star/z^\star > 1.01+s\}$ for excess $s>0$. Since issued $U \le (102/101)L_R \le (102/101)z_R^\star$, it also bounds the joint online event $\{\mathrm{issued},\ U/z^\star > 1.02+(102/101)s\}$. This probability includes all tasks in its denominator.

| Excess $s$ | Restricted optimum gap above | Issued delivery gap above (approx.) | Bound at $n=59$ |
| --- | ---: | ---: | ---: |
| 0.01 | 2% | 3.0099% | 1/3 |
| 0.05 | 6% | 7.0495% | 1/15 |
| 0.10 | 11% | 12.0990% | 1/20 |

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

Cap the entire new cohort at **28.0 allocated core-hours** (100800 core-seconds) within 31.624 remaining. After Stage 2 seal, project total cost including both target stages from training and calibration telemetry. For one additional paired target on every graph, sum the mean primary reference seconds, mean model load and mapping, all six held-out service return means and twice the CS calibration mean for WarmFullDomain and CS on each graph. On the four paired graphs add one more load and mapping plus twice the four matched HiGHS means as the SCIP proxy. Call this sum `round_sec`. For each target count n, the projected compute charge is `600 + 1.2 * n * round_sec`. The seal records cumulative spend plus that charge in `projected_sec` before adding shutdown costs.

### Joint target gate

Before opening targets, try 48 and then 32. For each n, scan `WORKER_CAP_LADDER = (96, 64, 48, 32, 24, 16, 12, 8, 4, 2, 1)` in order up to the preregistered ceiling of 96. For width W set `W3 = min(W, 10*n)`, `W4 = min(W, 4*n)`, `Wagg = 1` and `P = W3 + W4 + Wagg`. Take the first pair of n and W satisfying all three conditions.

1. Cumulative spent seconds plus projected compute plus `15 * P` fit within 100800. Each worker needs ten seconds for shutdown and five for scheduler bookkeeping.
2. Cumulative spent seconds plus `16 * P` fit within 100800.
3. For each of Stage 3, Stage 4 and aggregate, charge earlier target pools their 16-second floor, reserve 16 seconds per worker in all later pools and check that the current pool's whole-second cap is at least 16.

Freeze n and the three stage-specific ceilings in `stage2-seal.json` as `n_target` and `max_workers`. If neither count fits even at W = 1, seal zero targets and an empty worker map and stop. Keep graphs, arms, seeds and the selected count fixed thereafter. At 98800 spent and 20 seconds per round, 48 targets with pools (4, 4, 1) pass at 100687 projected core-seconds including overhead. Width 8 would require 100807. With full predecessor spending the successive reserves are 80, 16 and 0 seconds, the caps are 480, 16 and 16 per worker and the cumulative upper bounds are 100720, 100784 and 100800.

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

Use scheduleurm submit-cpu-batch, node001 through node006, live physical cores, vram=0 and one thread per worker for OMP, MKL, OpenBLAS and each MIP. Use bmp-py310-20261129 except p3-scip-py310 for Stage 4. Use the same item count for scheduleurm `cpu-plan` and `submit-cpu-batch`. For the first four stages each scheduler item is a scientific item. For the last three stages schedule exactly the sealed number of logical slots S, allowing live availability to reduce actual workers. Assign each slot interval [a,b) the scientific interval [floor(aT/S), floor(bT/S)) for T registered items, in unchanged order. This partitions the entire stage even when S is smaller than the node count. Check both the live partition and the sum of reserved workers against the seal. Reject a replan that changes a triple before scientific startup.

### Two-phase batch release

First freeze the complete scientific partition and integer caps in `ledger/<stage>/admission.json` under the ledger lock. Leave `release.ok` absent. Queue the entire batch behind `--wait-for-file-template <ledger>/<stage>/release.ok`. The installed scheduler checks for a nonempty file on the controller. If the compute ledger is unmounted there, use the controller's admission-specific mirror under `~/.local/state/kg-op/or_upgrade_v2/<admission SHA256>/ledger/` and publish that copy last.

Read the submitted JSON plan and the following task ID and CPU receipts. Require one distinct ID per shard, the full transaction acknowledgement and an exact match of every expanded (start, end, workers) triple. Under the lock, revalidate the admission and atomically publish `release.ok` with the admission SHA256, complete geometry and task IDs. The shard and pool each check the compute-side release before scientific startup. A matching first shard cannot open a changed batch.

On divergence or an incomplete receipt, withhold release, cancel all identified tasks together using the installed `scheduler.py cancel-batch` and preserve `aborted-submit.json`. A failed cancellation or an incomplete task list requires reconciliation. Keep the gate closed. Never resubmit the cohort.

### Fixed reservations and process deadlines

At every admission, shard check and settlement enforce `C_final + C_pending^upper + C_new^upper <= 100800` in allocated core-seconds. Hold the full batch reservation until the stage settles. For the first four stages, divide the remaining budget in proportion to shard item counts, then by allocated workers and round down. At each gated stage, first subtract `downstream_reserve_sec`, 16 seconds times the sum of all **later** sealed worker ceilings. Divide the remainder equally among the current allocated workers and round down. This preserves every later minimum even if the current stage spends its entire cap and slot widths round unevenly. It guarantees minimum admission time, subject to successful predecessors and live capacity. Work completion still depends on actual runtimes.

Every cap must be at least `MIN_CAP_SEC = 16`. Include idle workers and all startup, exit and failure costs. No sibling receives a refund or deadline extension during a batch.

- The shell validates the triple before invoking the clock helper. Both the helper and shard use the earliest known allocation start, including any epoch timestamp in `OR_ALLOCATION_STARTED_AT` and the Linux session leader's start from field 22 of `/proc/<sid>/stat`, `SC_CLK_TCK` and `/proc/uptime`. Convert elapsed time to a monotonic deadline. Reserve `LAUNCH_BOOKKEEPING_SLACK_SEC = 5` for pre-launch log open, shell startup, signal escalation and the completion wrapper's status write and rename. If `cap_sec - 5 - pre_launch_elapsed` is at most one second, exit 124 before work. Otherwise use that remaining time for `/usr/bin/timeout --kill-after=1 -s TERM` with process-group signalling.
- The scheduler records its start before the session leader exists. Without an earlier epoch timestamp, pre-session delay is covered only by the five-second allowance. The allowance assumes unobserved startup, escalation and epilogue fit within it. Unbounded external delays cannot be guaranteed by an in-job timer. Require final scheduler wall time within the cap.
- The shard, watchdog, pool, spawn workers and ordinary descendants share the timeout process group. In standalone mode a new GNU timeout owns this group and arms Linux parent-death TERM before exec. Under the batch timeout the watchdog inherits its group directly. The watchdog checks its parent, adopts orphan descendants, waits for them on success and kills the group on TERM or expiry. This covers delayed initializers and descendants that lack inherited timers. GNU timeout 8.32 alone can exit before escalating when its direct child dies first.
- The pool and initialized workers set `PR_SET_PDEATHSIG(SIGKILL)`, recheck their parent and arm `ITIMER_REAL` to the same allocation start plus `cap_sec - 15`. The shard keeps its kernel timer through publication and exit. Charge elapsed time from the allocation start through reaping plus `SHUTDOWN_MARGIN_SEC = 10` and the five-second bookkeeping allowance.

### Terminal accounting

The deployed `scheduler.py show ID` reads the queue or archive under the scheduler lock. Use the matching task ID, slot range, worker count and release. Require terminal `status=done`, no deferred transition, an explicit zero `exit_code` and definitive `started_at` and `finished_at`. The scheduler sets `finished_at` from the backend finish timestamp when available and otherwise uses its own observation time. Use the full difference in seconds, retaining fractions. The `history` command shows editable per-signature resource estimates. The runtime history helper truncates durations to integer seconds. Neither supplies final per-task billing. The scheduler exposes no immutable billing flag. Here `final=true` is the operator's attestation that the terminal accounting is complete and irrevocable. If that cannot be established, leave it provisional.

Supply scheduler observations keyed by **scientific** shard start, for example `--finish --stage NAME --observed-wall-sec '{"0":{"observed_wall_sec":123.5,"exit_code":0,"final":true}}'`. Require a boolean flag for finality. Missing or false flags are provisional and hold `cap_sec * workers` per shard. Release no budget and block the successor until every start, completion, settlement and process exit is verified. A final wall above its cap or a nonzero exit blocks settlement. Bill each worker `ceil(max(ledger_wall_sec, observed_wall_sec))` using the scheduler high-water mark. Preserve the first final value separately as `attested_final_wall_sec`. Any different final wall in either direction, changed exit status or withdrawal of finality permanently blocks the chain, even when an earlier provisional wall exceeds both final values.

For rejected startup outside the admitted partition, include `"unadmitted_failures":[{"start":180,"end":300,"workers":2,"observed_wall_sec":1.01,"exit_code":125,"final":true}]` in the same observation object. Retain each rejected triple in `observed-wall.json` and charge `workers * ceil(observed_wall_sec)` at its high-water mark in addition to the outstanding reservation. This example consumes four core-seconds. Any such record permanently blocks settlement, including when received after an aborted submission.

Verify release and predecessor SHA256 pins and exclusive item claims. Preserve partial records, failed jobs and charges. A missing, interrupted or failed shard blocks advancement. No automatic requeue, replacement, resampling or local fallback. Keep raw traces and models on the server.

### Local controls

The disjoint non-formal smoke uses only canad_r02.1, seed base 999000, 12 training, 6 calibration, 4 targets and three reduced folds with P/A/V = 6/4/2. Use two training epochs and both bindings. At this size h = 0. Separate callback controls use the trained LSTM and an all-open LP warm hint on seed 999200 with threshold 1 on each engine. Both extra CS monitors run in the training process using the original LSTM. The paired SCIP stage and restricted solve use the separate p3 environment. For the restricted control only, cycle the six calibration rows into 19 slots to exercise h = 1. Buy real one-second UB-CRC probes, caching repeated identical requests while charging every slot. Use the resulting non-full cutoff on seed 999200, then verify both engines' `deterministic_restricted` receipts against the same mask. Repeated rows supply no independent calibration evidence. Keep these controls outside the stage results.

Replay the Stage 1 selector before any Stage 2 or later files exist. For both contracts, four horizons and three ownership settings, record and verify `sum(setup_increments) == setup_sec` and `policy_total == service_sec + setup_sec / N` with zero residual. Smoke receipts store the original columns in little-endian binary64, compressed with zlib then base64-encoded, with a SHA256 of the uncompressed bytes.

## Amendment v2.1-Single (2026-12-13)

**Formal execution remains paused.** This amendment supersedes the v2 launch path, authorizes one cross-version termination settlement under the conditions below and revises only infrastructure and worker limits. Keep the 28.0 allocated core-hour ceiling across both roots. Before launch, require a fixed child commit, release manifest, matching code-hash micro receipt, mutation tests, complete offline plan and both levels of review. The original v2 approval cannot authorize the child.

### Halt and one-time accounting

The post-halt, pre-edit witness is `04_remote_v2_forensic_snapshot.json` (SHA256 `997c7f2c0946910d8f86ed963ed184bbaae682c374744b5d954e0e5b2ba6ba9b`). It covers the controller mirrors, eight scheduler records, ledger, output inventory, Stage 1 diagnostics and failed task log tail. No formal calibration or target jobs, generation or access occurred in this cohort. The recorded ledger and output tree contain only Stage 1 evidence, with all downstream paths absent. This statement is limited to the audited cohort and available records. Training-only simulations use training indices.

| v2 tasks | Basis in allocated core-seconds | Charge |
| --- | --- | ---: |
| t231565–t231568 | Training settlement, 38 × (102 + 105 + 100 + 104) | 15,618 |
| t231569–t231571 | Successful fits, 3 × 398 + 3 × 1,091 + 2 × 809 | 6,085 |
| t231572 | Failed fit [8,10), both workers at full cap, 2 × 8,518 | 17,036 |

Task t231572 recorded `exit_code=137` after 8,502.995276927948 s, within the 8,518 s cap and about 5 ms from the expected 8,503 s cutoff. The stopping fold and exact cause remain unverified. Retain the log, watchdog and available memory evidence. Neither the exit code nor the absent completion markers establish process cleanup. Record `done-8.json`, `settled-8.json` and the v2 fit settlement as absent. Never create them. The full failed charge includes idle time, the completed Canad work and any lost Sioux computation.

Recompute successful charges using full-precision `workers * ceil(max(settled.wall_sec, observed_wall_sec))` with the supervisor allowance already included. Until termination passes, 100,798 core-seconds remain committed. Only the validated transfer retires v2, carries **38,739** spent, releases **62,059** of unconsumed reservation and leaves **62,061** available out of 100,800. Preserve failures and count every subsequent allocation against this balance.

Under `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/` keep `or_upgrade_v2` permanently read-only. After approval, deploy the committed archive once to `or_upgrade_v2_1` with `--sync`. Use `--terminate-v2-and-import --attestation PATH` to send the following operator evidence to `--init-v2-1` with the child release pin.

The attestation has six top-level fields. Supply empty arrays for `active_v2_tasks`, `active_v2_claims` and `active_slurm_jobs`. Supply `mirror_release_ok_sha256` keyed by `stage1-train` and `stage1-fit` with the raw SHA256 of each controller release file, matching its remote counterpart. The remaining fields are `tasks` and `process_clearance`.

Key `tasks` by exactly t231565 through t231572. For each task use the original scheduler record from `scheduler.py show ID`. Pin the SHA256 of each complete record encoded by `dispatch.encode` against `V2_SCHEDULER_RECORD_SHA256`. Retain the record and its `record_sha256` in the voucher. At inheritance, verify all eight pins and reconstruct the summary from those records.

- Require `id` equal to its key, the admitted `node` in node001–node006, and integer `cpu_cores`, `cpu_parallel_start` and `cpu_parallel_end` equal to the admitted workers and bounds. Require `cwd` equal to the absolute v2 code directory and `signature` equal to `KG_op/BMP/or_upgrade_v2/<stage>/<start>-<end>`.
- Require `cmd` with exactly one each of `--stage <stage>`, `--release <v2 release SHA256>` and `--admission <admission SHA256>`. Require `wait_for_files` to contain the remote v2 release file or a mirror ending in `/<admission SHA256>/ledger/<stage>/release.ok`.
- Require `status=done` and integer `exit_code=0` except t231572, which requires `status=failed` and `exit_code=137`. Require `dispatch_attempt_count=1`, `retry_count=0`, and zero or null `current_pcpu` and `current_ram_mb`. Both `terminal_transition_deferred` and `deferred` must be absent, null or false. Require `terminal_transition_deferred_at` absent or null.
- For this frozen cohort require finite epoch times with `0 < started_at <= finished_at == backend_finished_at`. Independently compare each finish time minus `started_at` to both `observed_wall_sec` and `attested_final_wall_sec` in the immutable ledger within one microsecond. Require equal wall fields, final observations and no elapsed time or wall above the admitted cap.

At termination and on every voucher check, require exact agreement with `V2_SCHEDULER_WITNESS` for all eight task IDs, shard assignments, signatures, statuses, exit codes, absolute timestamps and historical `alive_pids` lists. The last witnessed finish was `1797162287.71992` on t231572. Establish cleanup independently by verifying that all shard start locks are free and providing the following `process_clearance` fields in both the attestation and the voucher.

| Field | Required evidence |
| --- | --- |
| `checked_at` | Finite positive epoch time at or after the latest pinned `finished_at` value |
| `scheduler_status_sha256` | 64 hexadecimal digits hashing raw `scheduler.py status --json` output |
| `scheduler_claims_sha256` | 64 hexadecimal digits hashing raw `scheduler.py claims` output |
| `squeue_sha256` | 64 hexadecimal digits hashing raw `squeue` output |
| `active_v2_tasks`, `active_v2_claims`, `active_slurm_jobs` | Each an empty array, matching the top-level checks |
| `historical_alive_pids_attested_inactive` | Boolean true, attesting that the recorded processes are inactive |

First verify the complete input without writing to the registry or child. Hold read-only parent locks through publication. Check both releases, the 29 witnessed ledger files, admissions, observations, training settlement, scheduler evidence, termination arithmetic, and the full inventory of 600 training references and nine fits described below. Reject partial parent records, additional charges, contradictions and downstream evidence. Keep the ledger records and their hashes in the voucher. Reconstruct the eight task outcomes and charges from those records on every inheritance check. In `fit_shard_charges`, starts 0, 3 and 6 have `mode=succeeded_exact`, exit 0 and `charge_sec` of 1,194, 3,273 and 1,618 respectively. Start 8 has `mode=failed_full_cap`, exit 137 and `charge_sec=17036`.

Only after verification, take exclusive registry and child ledger locks. Bind one child root, release and code hash to `or_upgrade_budget_registry/transfer_<first 16 hex digits of SHA256(parent root path)>.json`, then publish identical bytes at `ledger/v2-termination-voucher.json`. Recheck each source digest on the bytes copied. Publish `out/v2_import_manifest.json` and finally the logical `out/stage1-train.json`. All four control records and all 1,236 copied payloads use a flushed, synchronized exclusive partial file and a hard link. Append `.partial` to the full payload filename. An identical retry can remove a leftover partial only when both names contain the intended bytes. Preserve and block on conflicts and partials without a destination.

### Prior disclosure and interpretation

We saw the following training diagnostics before this amendment. For `binary_marginal/200/train_only` the policy and outside rule chose the same service arm on all nine graphs. Neither calibration nor probes were purchased in that scenario. Fees below are seconds, rounded only for display.

| Graph | Common action | Policy fee | Outside fee | $D_g$ |
| --- | --- | ---: | ---: | ---: |
| canad_r02.1 | Cold | 374.376 | 7.643 | 366.733 |
| sndlib_abilene | Cold | 276.612 | 7.357 | 269.255 |
| sndlib_polska | Retrieval | 309.845 | 15.176 | 294.669 |
| canad_r05.5 | Cold | 1,059.059 | 200.161 | 858.898 |
| canad_r07.5 | Cold | 428.155 | 36.089 | 392.067 |
| sndlib_pdh | Cold | 405.301 | 42.027 | 363.274 |
| sndlib_geant | Retrieval | 410.936 | 35.638 | 375.298 |
| sndlib_france | Retrieval | 775.920 | 239.144 | 536.776 |
| canad_r08.9 | Cold | 6,552.310 | 2,012.728 | 4,539.582 |

France's eight purchase decisions out of 24 all occurred under `train_and_cal`. The witness retains six-arm means, grades and paired gains. For Polska, Grid minus Screened-Whole averaged +0.024 s by return wall and −2.471 s by graded service $Y$. The latter reflects 55 GOOD, one BAD and four UNCERTIFIED screened jobs. Use return walls for resources and $Y$ for the purchase comparison.

Define $D_g$ as policy fee minus outside fee, equal to `fit_sec + oof_sim_wall_sec − retrieval_sec − oof_outside_wall_sec`. If verification confirms these choices, each of the nine savings equals $-D_g/200$. With $Y$ between 0 and 30 s, nonnegative additional charges and $D_{\rm Sioux}\ge 0$, even the largest possible Sioux service gain gives

$$
\sum_{g\in 9} D_g = 7{,}996.552\ \mathrm{s}\ \text{(rounded)},\qquad
\overline{\Delta} \le 3-\frac{\sum_{g\in 9}D_g}{2{,}000}
\approx -0.9983\ \mathrm{s/job}.
$$

This conditional bound cannot trigger a change of plan. Retain all ten graphs in order, the four paired graphs, all seeds and arms, contracts, `ExAntePolicySelectorV2`, $N=200$, the strict 0.25 s/job threshold, all 24 scenarios and the original scoring barriers. Without ten-graph results, report the halt and conditional bound only.

### Sole recovery route and downstream resources

Verify the original training seal's raw and internal digests separately. Check the 600 references against sealed payloads, telemetry, regenerated instance hashes and solver seeds. Verify the nine completed fits against the independent witness, including `canad_r08.9` from the failed shard. Check claims, model and fold hashes, both required artifacts, recomputed forecasts and all 24 decisions. Verify bytes before deserializing those same bytes. Preserve original item parents in the child and bind both versions, the SHA256 of the raw voucher bytes and the copied artifacts in `v2_import_manifest.json`. Require exactly the ten registered fit directories and only the pinned `000.claim` in the old Sioux directory. Preserve it as evidence. Validate the old host against its admitted node and the new host against its item metadata. Both claims require a positive finite timestamp and their respective parent training seal digest. Any completed or contradictory Sioux artifact or formal downstream evidence blocks import.

Choose **v2.1-Single** exclusively. Allow one `stage1-fit-sioux` invocation of the unchanged serial `_train()` for `siouxfalls_hop_scaled` at global graph index 9. It may repeat work lost before publication. One worker gets at most 18,000 s including the 15 s supervisor allowance, leaving at least 44,061 core-seconds even at full charge. Keep the original six folds in sequence, measured simulation wall from shared validation through summarization, 246 ordered outside increments, final EB fit and separate CS fit. Preserve single threading and real deadlines. Disclose recovery costs separately in the physical account. No parallel fold route, selection among folds, retry or route switch. Any failure halts execution.

Formal execution binds the child output and ledger roots, stage, action and raw admission and release hashes. Recheck the worker's item assignment and the supervisor's start lock immediately before computation and each item publication. Sealing requires a successful final observation for every admitted shard. Verify the dispatcher's cumulative charge against the live shard receipts and final observations before accepting or publishing the logical seal. The suite CLI runs only the isolated smoke. Retire the original training and fit admissions permanently. Require the identical registry transfer, local voucher, bound import manifest and 38,739 core-seconds of inherited spending for all six physical stages.

Seal exactly nine imported keys and one new key as logical `stage1-fit`. For each imported key bind the raw model, metadata, folds and before-calibration decision hashes to the independent witness. Also pin `telemetry_sha256` from the parsed metadata in canonical JSON. Audit all nine imported fits at import, sealing and successor validation. Each training replay verifies its graph's complete artifacts. Require all ten isolated replays before publishing `ledger/stage1-fit-sioux/settlement.json`. This physical settlement must bind the logical fit seal before calibration or any later stage can run.

Every formal model load and training replay requires the bound import manifest. Validate seal and manifest metadata before starting the economic `load_sec` clock. Charge only reading, verifying and deserializing the requested graph's `000.pkl`. Check those same bytes against the logical seal and, for an imported graph, the manifest and independent fit witness. Cross-graph checks stay in physical accounting.

Retain two-phase release with independent `~/.local/state/kg-op/or_upgrade_v2_1/` mirrors and `KG_op/BMP/or_upgrade_v2_1/` signatures. Preserve the submission transaction and pair each task ID with its submitted slot range and worker count before sorting by start and expanding to scientific ranges. For new v2.1 shards, both supervisor and pool require `SCHEDULEURM_TASK_ID` to match the released task for that range. The supervisor records the SHA256 of the raw `release.ok` bytes as `release_ok_sha256` and the matched `task_id` in `start-*.json`. Carry both unchanged into `done-*.json` and `settled-*.json`. The pool and item workers recheck both against the startup record. Leave the eight v2 task records unchanged.

At first settlement, direct sealing and every retry, validate the admission pin, complete geometry and task IDs in `release.ok` against the shard receipts and record its raw `release_ok_sha256`. Preserve scheduler observations on any mismatch and block settlement and successors. For every successor, reconstruct each predecessor admission from the prior verified balance, decision, worker ceilings, settlement pin and stored geometry. Require byte-identical admission, verify the release digest and task ID against each unlocked start record and complete successful receipts, and recompute the charge from the final observations and ledger high-water marks. Both logical and physical cumulative spends must equal the reconstructed total.

Use the original slot-to-item mapping and live CPU pool. Each scientific boundary must equal `floor(k*T/S)` for an integer slot boundary k. Require at least one worker per shard and at most its slot span. Cap `stage2-cal` at 16 workers for 750 items and `stage2-seal` at four workers for ten items. Before deserializing each of the ten calibration products, verify the digest of those same bytes. Recompute the graph's unrounded `round_sec` and require a finite positive contribution exactly matching its metadata. Use their sum for `target_gate(..., max_pool_workers=16)`. Keep the 48 → 32 → 0 order, width ladder up to the ceiling, floors and downstream reserves. No manual narrowing or skipping SCIP. Neither a particular target count nor completion is guaranteed.

At `stage2-seal` archive cumulative spend and balance, ten graph contributions and total round time, both projections and thresholds, chosen target count and worker ceilings, and net worker time with later-stage reserves. On every successor admission, reconcile each product with its `000.json`, calibration parent, decision artifact and sealed telemetry. Reconstruct the gate from the ten verified contributions and independently settled spending. Require exact agreement with the seal and settlement before opening a positive gate. Include a digest-bound `reconciliation` object in each physical `admission.json` as soon as live geometry is fixed.

| Fields | Meaning |
| --- | --- |
| `stage`, `spent_sec`, `remaining_before_sec` | Physical stage, verified cumulative spending, and 100,800 less that spending |
| `downstream_reserve_sec` | Later-stage minimum reservation under the sealed ceilings, zero before the target stages |
| `sealed_max_workers`, `admitted_total_workers` | Registered ceiling of 1, 16 or 4 for the first three physical stages or the seal's ceiling thereafter, and the actual worker sum |
| `shards` | One row per admitted shard with `start`, `end`, `workers`, `cap_sec`, `net_worker_sec = cap_sec - 15` and `reservation_sec = workers * cap_sec` |

A zero gate or later failure closes the cohort.
