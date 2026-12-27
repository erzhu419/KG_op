# EMS Phase 0

Run the commands from `MetaPrior_FourPillars`. Use Python 3.10 or later, NumPy,
SciPy and threadpoolctl. CAD ingestion also uses pandas. A POSIX worker with
GCC builds the single-thread C99 engine under its private temporary directory.
The Python reference is available through `EMSEvaluator(backend="python")`.
Development uses the compiled engine.

## Offline check

```bash
python3 scripts/run_ems_g0.py --synthetic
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
available by September 2021. Supply the data and run directories in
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
through 2022, development through 2023. Neither script offers a confirmation
switch. R1 is a separate experiment and these commands never open its Gate.

## Interpretation

* The Q4 check uses a fixed Q1–Q3 batch fit. Day libraries impose a 28-day
  release lag and exclude the entire validation quarter during validation.
  Historical dispatch delays are subtracted before fitting the combined
  post-assignment response. All generated demand remains in the queue.
* LION travel times use an assumed 20 mph, plus a fitted local post-assignment
  delay. The first physical corridor on a route shares an hourly shock.
  A diverted relocation can reach either endpoint with travel charged.
  Staffing, receiving nodes, recovery, offload service and the cancellation
  proxy are explicit modeling assumptions. The source manifest records them.
* A paid path includes warm-up and drain. Screening uses the uniform tag on a
  size-biased day. Duels and the independent A/B panels integrate over that
  day's high-priority patients. Ordinary delay uses separate uniform days.
  The paired gains are computed in seconds. Replay means are the inference units.
* G0 resource projections give exact scheduled counts conditional on the stated
  numbers of distinct decisions and stress cases. The clock allowance is priced
  separately because those calls have no fixed upper count. Kernel hours and
  float64 payloads exclude fitting, filesystem overhead and checkpoint JSON.
  The source headroom check is a partial search and cannot certify impossibility.
  A positive development screen alone supplies no confirmation evidence.
