# Track 2 hedging

## Source screen

**G0 failed on the 8 December 2026 French vintage. Development is blocked.**
The parser aligned 5,295 complete daily vectors from 1990 through 2010.
The four 1998 windows started on January 2, March 31, June 25 and September 21.
Each book starts with 49 equal weights and holds the resulting positions for
60 sessions. The validation pools daily returns across those four books.
The base forecast uses 1,024 stationary bootstrap paths per origin.

| Held-forward 1998 measure | Realized | Simulated, mean block 10 | Absolute relative error |
| --- | ---: | ---: | ---: |
| Annualized volatility | 17.90% | 10.27% | 74.33% |
| Mean absolute daily return | 0.796% | 0.461% | 72.61% |

Both errors exceed the 25% tolerance using the simulated quantity as
denominator. The 5- and 20-session sensitivities also miss the tolerance.
The accounting, midpoint, trigger and diversity checks passed. The largest
deterministic ledger discrepancy was below 6.0e-15 initial NAV. The 24 source
menus retained 78 named columns after removing the last share and gross
target identities while preserving the two mean anchors.

The source diagnostic selects among 64 proxy leaders, 16 fixed positions per
stratum and the static reference, deduplicated by menu ID. It uses 160 common
selection paths and two fresh 4,096-path scoring panels. The mean conservative
proxy-minus-challenger gain was 127.17 bp. This diagnostic tests available
headroom under the generator. It cannot establish a transfer benefit or
override a failed calibration screen.

## Reproduction

Run from the repository root with Python 3.10+, NumPy, SciPy, pytest and GCC on
Linux. The first official run fetches the ZIPs via HTTPS from the French library.
Keep the entire cache private and outside Git. Reuse its `pins.json` together
with the two unmodified files. Later releases can revise historical observations.

```sh
pytest -q MetaPrior_FourPillars/tests/test_hedging_g0.py
python3 MetaPrior_FourPillars/scripts/run_hedging_g0.py --data-dir ~/.cache/metaprior_hedging_data
python3 MetaPrior_FourPillars/scripts/run_hedging_phase0.py --stage g0 --synthetic
```

The first two archive pins for the reported run were as follows.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| 49_Industry_Portfolios_daily_CSV.zip | 4180758 | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| F-F_Research_Data_5_Factors_2x3_daily_CSV.zip | 150745 | `29ab4cd571e8bf181e2ec4146223f086bd335a74c42890bfdef51b966fa7e69e` |

G0 writes `reports/g0.json` under the cache and exits 1 for a failed screen.
The report includes basket membership, input and code hashes, calibration
tails, separate trigger ablations, full-menu timing, and resource arithmetic.
Synthetic results use a separate filename and cannot qualify development.
Use `--num-shards N --shard-index I` with zero-based indices and the same
output directory on equivalent hosts. Rerunning a shard reuses its completed
checkpoints. A fresh `--output-dir` starts a new timing measurement.

## Execution conventions

* The first swap settlement uses RF from the final embargo-eligible row.
  Subsequent settlements use the preceding path row. The collateral loan
  principal stays at 0.15 NAV and interest is debited to collateral.
* Signals fix dollar orders at one close for the next close. Mandatory
  closeout cancels pending orders. A stop resets toward 0.40 of signal-date
  wealth, then keeps the reduced target. The no-discretion reference uses
  equal 0.50 gross targets, maximum bands and stop, and minimum reset.
* The illustrative 0.025 band in the ruling exceeds the trading limit.
  G0 checks its fixed-fee algebra and separately tests an admissible
  0.005 / 0.010 / 0.015 triple through the compiled simulator.
* CPU projections use measured local rates. Fixed-call estimates assume
  11 charged direct variants at both budgets under delayed and four-use
  advance access. The report shows 20 distinct outputs and the 47-output
  upper case. Storage counts float64 losses. Timed races, extra archives,
  G2/G3, fitting, metadata and I/O need separate budgets.

## Shared runner

The adapter exposes `TrackEvaluator.context(origin)`, `window(context)` and
`eval_batch(context, policy_indices, scenario_keys)`. The five auxiliary
summaries are per-policy averages, with mandate shortfall also reported.
Full rollouts always cost one path per policy and key.

The optional `futility16` and `dev80` stages require an eligible G0 report.
The default shared callback is `metaprior_sivar.phase0:run_replay`.
Use `--sivar-runner` for another shared entry point implementing the contract
in `phase0.py`. One call represents one whole replay. The first 16 checkpoints
are reused in the 80 after the one-sided futility check. The shared package
owns method execution and truth scoring for development. Confirmation has
no release path in this build.
