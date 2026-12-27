Implemented the shared SIVAR-Race library, baseline competitors, R1 grammar, EMS data custodian, C99 simulator, policy menu, G0 audit, and sharded Phase-0 runner.

**Verification passed**

| Check | Result |
|---|---|
| Offline pytest suite | 24 passed in 1.37 s |
| SIVAR-Race, residual-risk race, R1 smoke | Exact 64/128/256 calls for all three |
| CRN maximum absolute difference | 0.0 |
| C99/Python parity | Exact |
| Pinned analytical checks | Passed |
| Checkpoint and resume | Passed |
| Git whitelist | All 22 new files authorized |
| 2024 confirmation custody | Sealed throughout |

The synthetic G0 audit passed its numerical validation checks across all 92 Q4 dates. Its headroom diagnostic recommended futility on the fixture.

**Real-data G0 remains unverified.** No live EMS records were retrieved, and the full 16/80-replay experiments and R1 Gate were not executed. Real validation requires the dated LION and ZIP geometry inputs. Staffing and receiving capacity remain modeled assumptions.

Setup and execution instructions are in [README.md](MetaPrior_FourPillars/src/metaprior_ems/README.md).