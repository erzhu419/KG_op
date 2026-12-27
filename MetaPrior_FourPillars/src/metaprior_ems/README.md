# EMS Phase 0

Run the commands from `MetaPrior_FourPillars`. Use Python 3.10 or later, NumPy,
SciPy and threadpoolctl. CAD ingestion also uses pandas. A POSIX worker with
GCC builds the single-thread C99 engine under its private temporary directory.
The Python reference is available through `EMSEvaluator(backend="python")`.
Development uses the compiled engine.

## Offline check

```bash
python3 scripts/run_ems_g0.py --synthetic
python3 scripts/run_ems_phase0.py --synthetic --stage smoke --output-dir /tmp/ems-smoke
```

The fixture uses a rectangular road grid, simulated marks and an assumed fleet.
Its G0 report covers all 92 Q4 dates with reduced draws and shorter canary and
headroom runs. `checks_passed` reports the numerical checks. The fixture always
sets `passed` to false. For an orchestration test, add `--synthetic` to each
phase command and omit `--data-dir`. Fixture development uses one development
origin, delayed and H64 access and 16 paths per truth panel. The fixture can
exercise both checkpoint boundaries regardless of the simulated futility result.

## Source inputs and workers

The module docstring in [data_custodian.py](data_custodian.py) shows how to
prepare `roads.json` using GeoPandas, vehicular LION roadbeds and ZIP polygons
available by September 3, 2021. Supply the data and run directories in
`EMS_DATA` and `EMS_RUN`. The optional `--download` stages missing months and
resumes committed pages. Use a new directory for a new vintage.

```bash
python3 scripts/run_ems_phase0.py --stage g0 --download --data-dir "$EMS_DATA" --output-dir "$EMS_RUN"
python3 scripts/run_ems_phase0.py --stage futility16 --download --data-dir "$EMS_DATA" --output-dir "$EMS_RUN" --num-shards 16 --shard-index 0
python3 scripts/run_ems_phase0.py --stage dev80 --data-dir "$EMS_DATA" --output-dir "$EMS_RUN" --num-shards 16 --shard-index 0
```

For the two sharded stages launch one worker for each index 0 through 15.
Use the same shard count and run directory throughout. Each replay belongs
to its index modulo the shard count. Rerunning a worker verifies its inputs
and skips completed replays. The last worker publishes a summary. Real
development requires the matching G0 pass. Dev80 reuses all 16 initial replays
and requires a completed futility look that permits continuation. G0 reads
through 2022, development through 2023. All development entry points reject
years from 2024 onwards. R1 is a separate experiment and these commands
never open its Gate.

For the optional source-depth comparisons, pass `--source-depths 2 4 16 32`
consistently throughout development. Each depth buys an independent 6,144-call
archive per replay and a 256-call screen per origin. The research ledger
reports these costs separately. The replay manifest fixes the scheduled
origins, contrast and timeout records and secondary family. Individual
secondary claims use Holm adjustment. Synthetic fixtures use a separate
reduced manifest.

## Interpretation

* The Q4 check freezes roads, geometry, service inputs, workload, fleet and
  feature reference through September 3, 2021. The prefix check rebuilds
  these inputs from the history released by October 1. Day libraries impose
  a 28-day release lag and exclude the entire validation quarter during validation.
  Historical dispatch delays are subtracted before fitting the combined
  post-assignment response. All generated demand remains in the queue.
* LION travel times use an assumed 20 mph, plus a fitted local post-assignment
  delay. The first physical corridor on a route shares an hourly shock.
  Reassignment at 08:00 preserves active legs. A diverted relocation can
  reach either endpoint with travel charged. Road-clock extensions resume at
  the first unfinished policy and count retries separately.
  Staffing, receiving nodes, recovery, offload service and the cancellation
  proxy are explicit modeling assumptions. The source manifest records them.
* A paid path includes warm-up and drain. Screening uses the uniform tag on a
  size-biased day. Duels and the independent A/B panels integrate over that
  day's high-priority patients. Ordinary delay uses separate uniform days.
  The paired gains are computed in seconds. Replay means are the inference units.
* G0 reports fleet changes of ±10%, 15- and 40-minute offload service,
  unlimited servers, held-out ranking with a degree-matched feature graph,
  disabled mutual aid and headroom in a restricted proxy neighborhood.
  It also locks the G3 support permutation against the feature IDs.
* The source canary runs the registered `IncumbentNeighborDuel` on the C99
  engine, including menu setup, two policies on B/2 shared shifts and both
  weighted RU scores. The real cap uses the 95th percentile of 200 trials
  following 20 warm-ups per budget. Each development replay measures its
  own origin setup. The same online cap applies to buyer and direct methods
  under delayed access, with priced archive CPU time added for advance access.
* G0 resource projections give exact scheduled counts conditional on the stated
  numbers of distinct decisions and stress cases. The clock allowance is priced
  separately because those calls have no fixed upper count. Kernel hours and
  float64 payloads exclude fitting, filesystem overhead and checkpoint JSON.
  The source headroom check is a partial search and cannot certify impossibility.
  A positive development screen alone supplies no confirmation evidence.
