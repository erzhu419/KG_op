Implemented Track 2 in `work/p4v2-hedging`, including the data custodian, C99 simulator, Python reference, 2,048-policy menu, adapter, white-box controls, and checkpointed Phase-0 runners.

**The official G0 audit failed calibration. Development remains blocked.**

| 1998 validation | Realized | Simulated | Relative error |
|---|---:|---:|---:|
| Annualized volatility | 17.90% | 10.27% | 74.33% |
| Mean absolute daily return | 0.796% | 0.461% | 72.61% |

Both errors exceed the prescribed 25% tolerance.

**Verification**
- 20 offline tests passed in 1.55 seconds.
- Synthetic G0 passed all five checks.
- Maximum accounting error was \(6.0\times10^{-15}\) NAV.
- C99 throughput reached approximately 641,000 paths per CPU-second.
- Checkpoint resume reproduced the official report byte-for-byte.
- Git status verified all 15 files are whitelisted.
- All 32 confirmation origins remain sealed. Raw archives stayed outside Git.

The shared SIVAR runner remains unverified pending Builder 1’s merge. Both development stages correctly refused execution after G0 failed.

[Implementation and reproduction notes](MetaPrior_FourPillars/src/metaprior_hedging/README.md) · [Full official G0 report](/tmp/metaprior-hedging-data.110mIdGN/reports/g0.json)