Implemented all six fixes, **P0-A, P0-B, and P1-A through P1-D**, with deterministic regression coverage.

### Verification

| Check | Result |
|---|---|
| Four pytest suites | **132 passed** |
| Official Hedging G0 | **PASS** |
| EMS synthetic smoke and resume | **PASS** |
| Hedging synthetic smoke and resume | **PASS** |
| Both fabricated-checkpoint attacks | **Rejected on both tracks** |
| Checkpoint gain reconstruction | **PASS** |
| Frozen v1 diff | **EMPTY** |

### Official Hedging calibration

| Block mean | 1998 vol error | 1998 MAD error | 1999–2000 vol error | 1999–2000 MAD error |
|---:|---:|---:|---:|---:|
| 5 | 12.270% | 5.833% | 2.440% | 5.850% |
| 10 | 11.997% | 5.526% | 2.143% | 5.997% |
| 20 | 12.117% | 5.423% | 2.042% | 6.071% |

All errors satisfy the 25% threshold. The eight held-forward quarterly origins passed with the frozen generator.

**`passed=True` · `eligible_for_dev=True`**

### Timed competitor verification

All six mandatory `hist_enum` cells are present in the 160-cell Hedging G1 roster. Both H4 executions completed all 43,008 calls. Delayed and H64 executions reached their locked deadlines, retained partial charges, and returned the incumbent.

The synthetic Hedging smoke also recorded a `maint_25` catastrophe at B=256. Its accounting and reconstruction passed. No real development run was launched.

The [official G0 report](file:///tmp/p4-closure-zm7BNN/official/g0.json) and smoke checkpoints are under `/tmp/p4-closure-zm7BNN/`.

All edits stayed within the whitelist. Both confirmation splits remain sealed.