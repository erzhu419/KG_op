# Track 2 hedging

## Source screen

**The Hull–White screen passed on the 8 December 2026 French vintage.**
The parser aligned 5,295 complete daily vectors from 1990 through 2010.
The four 1998 windows started on January 2, March 31, June 25 and September 21.
Each book starts with 49 equal weights and holds the resulting positions for
60 sessions. The validation pools daily returns across those four books.
Each forecast uses 1,024 stationary bootstrap paths per origin.

The Hull–White generator (`vol_filter="hw_ewma94"`) uses 1,260 complete joint
rows ending at session s−6. The equal-weight industry return drives an EWMA
with decay 0.94. A fixed daily volatility of 1% initializes the first row.
Each opening variance uses only earlier rows, including during initialization.
After each observation, variance updates as 0.94 times its old value plus
0.06 times the squared equal-weight return.

Divide industry returns and FF5 factors by their common opening volatility,
keeping RF in its original units. Divide these shocks by the population
standard deviation of the standardized equal-weight returns across the
embargoed window. This gives the standardized book residuals unit variance.
Rescale by the origin forecast once, floor adjusted shocks just above −0.99,
then sample joint rows with circular stationary blocks. The forecast stays
fixed for all 60 sessions. The `none` diagnostic uses identical row indices.

The observed annualized volatility was 17.905% and the mean absolute daily
return was 0.796%. Absolute relative errors use the simulated denominator.

| Filter | Mean block | Simulated volatility | Volatility error | Simulated mean absolute return | Mean absolute return error |
| --- | ---: | ---: | ---: | ---: | ---: |
| hw_ewma94 | 10 | 20.346% | 12.00% | 0.843% | 5.53% |
| hw_ewma94 | 5 | 20.409% | 12.27% | 0.845% | 5.83% |
| hw_ewma94 | 20 | 20.373% | 12.12% | 0.842% | 5.42% |
| none | 10 | 10.270% | 74.33% | 0.461% | 72.61% |

All three filtered block means pass the 25% limits. The report records all
six combinations, including per-origin diagnostics, under
`validation.by_vol_filter`. The source screen measures generator plausibility.
The 1998 windows were previously inspected during generator development.

The accounting, midpoint, trigger and diversity checks passed. The largest
deterministic ledger discrepancy was below 6.0e-15 initial NAV. The 24 source
menus retained 78 named columns after removing the last share and gross
target identities while preserving the two mean anchors.

The source diagnostic selects among 64 proxy leaders, 16 fixed positions per
stratum and the static reference, deduplicated by menu ID. It uses 160 common
selection paths and two fresh 4,096-path scoring panels. The mean conservative
proxy-minus-challenger gain was 124.70 bp. This diagnostic tests available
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
python3 MetaPrior_FourPillars/scripts/run_hedging_phase0.py --stage smoke --synthetic --output-dir /tmp/hedge-smoke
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
* The source clock uses the incumbent-versus-nearest-neighbor direct duel.
  After 20 warmups, the 95th percentile of 200 wall-time measurements sets
  each budget's cap. Each trial includes the common setup, neighbor search,
  batched C99 evaluation and scoring. Timed evaluations check deadlines
  while drawing scenarios and between policy paths.
* CPU projections use measured local rates. Fixed-call estimates assume
  11 paid direct variants at both budgets across six horizons, plus the
  persistent entrant at H=4. The report shows 20 distinct outputs and
  the 137-output upper case. Storage counts float64 losses. Timed races, extra archives,
  G2/G3, fitting, metadata and I/O need separate budgets.

## Shared runner

The adapter exposes `TrackEvaluator.context(origin)`, `window(context)` and
`eval_batch(context, policy_indices, scenario_keys)`. The five auxiliary
summaries are per-policy averages, with mandate shortfall also reported.
Full rollouts always cost one path per policy and key.

The default callback `metaprior_sivar.phase0:run_replay` buys one 6,144-call
archive per replay. Its two primary decisions at each budget use fixed calls
and the source canary clock, respectively. The direct controls receive the
same online resources in delayed access. Advance adds 6,144/H calls or the
measured archive CPU time divided by H. G1 tests delayed, H=4 and H=64 in
both modes. The persistent learner starts fresh every four origins at H=4.
Timed direct controls include uncapped batched SAA. Timeouts return the
incumbent and remain in the averages.

The full call curve includes H=1, 4, 16, 64, 256 and infinity. Checkpoints
record within-panel risks in archive, direct order and conservative and
ordinary gains. G2 includes both nominated challengers before their duels and a matched
variance-only cold fit. The full-feature cold fit and optimal-design linear
elimination also enter G1. Secondary mechanism controls use Holm adjustment.
Use `--source-depths 2 4 16 32` to include all four extra archives at 6,144
research calls each.
High-volatility and permuted-support comparisons reuse the base truth cache.
Each changed ledger (fees or maintenance) evaluates the same scenario keys
separately. The two panels contain 4,096 rows each per distinct policy.

The offline smoke run builds all 24 synthetic source menus and the first
synthetic development menu above the source volatility cutoff. It exercises
the full roster with 16 rows per truth panel. Rerun the same command to
resume its isolated checkpoint. Smoke results cannot qualify development.

The `futility16` and `dev80` stages require an eligible official G0 report
and all 28 development origins. The first 16 checkpoints are reused in the
80 after the one-sided G1 futility check. Final development inference uses
whole-replay variation, paired bootstrap limits, calendar deletions and
G2/G3 checks. Empty stress strata and constant contrasts remain unresolved.
Confirmation has no release path in this build.
