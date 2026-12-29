## Audit result — NEEDS_FIX

Read-only audit completed. No `case300` or KF49 data accessed.

### P1 — Fallback can flip the blackout decision

`confirmation_domains.py:834–838,905`

The original-unit feasibility tolerances permit numerically incorrect objectives near `sev_thresh=0.05`.

I reproduced two synthetic counterexamples using SciPy 1.15.3 and the fallback extracted from the diff.

| Scenario | Exact LP objective | Accepted fallback | Correct loss | Returned loss |
|---|---:|---:|---:|---:|
| Thermal residual | 0.04999833 | 0.05000167 | 0 | 150.00167 |
| Generator bound violation | 0.05000500 | 0.04999667 | 150.005 | 0 |

The first uses `G=I₂`, bounds `[0,1000]`, total `1000`, ratings `(6,6)` and flows `(-6.29997,993.69999)`.

Both failures are conditional on entering fallback. Tightening solver tolerances to `1e-10` recovered both correct objectives.

**Required fix:** Strengthen original-unit feasibility checks, retry ambiguous threshold decisions with tighter tolerances, and add both regression cases.

### P2 — Registered fallback chain is incomplete

`protocol_manifest_confirm_v1_1b.json:215` omits the final `highs-ds` attempt with disabled presolve and relaxed `1e-6` tolerances implemented at `confirmation_domains.py:763–766`. The day-ahead retry chain is also undocumented.

### Remaining checks

| Check | Result |
|---|---|
| LP transformation, scaling, balanced witness and upper bound | PASS algebraically |
| Fixed-span and zero-overload cases | PASS under caller feasibility guarantees |
| 288 synthetic extreme-shock LP comparisons | PASS at `1e-10` absolute tolerance |
| Successful default LP objective returned unchanged | PASS |
| Day-ahead status 4/15 retries and status 2 redraw | PASS |
| Four manifest pins and both receipt pins | Consistent |
| New manifest and `03b` receipt SHA-256 | Independently verified |
| `.sealed_confirmation_v1_1b_reservation.json` | PASS |
| Frozen v2.2 source pin `1b7fd67c...` | Unchanged |
| `MetaPrior_FourPillars/` | Zero changes |

**Scope limitation:** Historical file hashes, the frozen source digest, and full bitwise equivalence against the inherited implementation cannot be independently recomputed from the permitted diff alone.

```text
P0_COUNT: 0
P1_COUNT: 1
P2_COUNT: 1
VERDICT: NEEDS_FIX
```