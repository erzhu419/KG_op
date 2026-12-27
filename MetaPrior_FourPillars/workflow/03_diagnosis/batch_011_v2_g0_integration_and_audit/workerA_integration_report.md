Implemented all three tasks within the whitelist. **All 52 tests passed. Official Track 2 G0 remains blocked by volatility calibration.**

### Official G0 results

The exact EWMA-FHS recursion was independently reproduced using the pinned French archives, without tuning.

| Block mean | Volatility error | MAD error | Passed |
|---:|---:|---:|:---:|
| 5 | 31.919522% | 19.696567% | No |
| 10 | 31.524897% | 18.938499% | No |
| 20 | 30.393134% | 18.066570% | No |

The primary forecast produced 26.147819% annualized volatility against 17.904746% realized. The September 1998 window drives the overshoot.

- Conservative headroom **+83.809951 bp**
- Accounting error **5.995204332975845e−15**
- CRN order difference **0.0**
- `passed = False`
- `eligible_for_dev = False`

The 25% threshold remains intact. All other G0 checks passed. [Official report](/home/erzhu419/.cache/metaprior_hedging_data/reports/g0.json)

### Shared replay bridge

The synthetic end-to-end replay completed with 6,144 archive calls, 142 G1 comparisons, 11 G2 comparisons, eight G3 cells and the full horizon curve. Checkpoint resume succeeded.

Both timed primary decisions exceeded the measured canary allowance in the final synthetic smoke and correctly returned the incumbent. Real development remains blocked.

### NYC EMS roads

The helper successfully staged both official GIS downloads with SHA-256 verification and resume support.

- 169,015 vehicle arcs
- 177 populated MODZCTAs
- Six cross-borough ZIPs resolved deterministically
- All 24 zones mutually reachable

The unpopulated `99999` geometry was excluded to prevent artificial connections.

[Roads output](/tmp/worker-a-roads.Ha0i0LmN/stage/roads.json) · [Manifest](/tmp/worker-a-roads.Ha0i0LmN/stage/roads_manifest.json)

**Final custody checks passed.** The frozen v1 diff is empty, EMS source files remain unchanged, confirmation origins stayed sealed, and raw data stayed outside Git.