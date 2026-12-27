**Wave 3 complete.** All 14 scoped audit findings are addressed, including the Hull–White FHS generator and vectorized Stage-1 selection.

### Verification

| Check | Result |
|---|---|
| Combined four-suite pytest | **94 passed** |
| Official Hedging G0 | **Passed, eligible for development** |
| EMS synthetic TimedPrimary | **0/2 timeouts** |
| Hedging synthetic TimedPrimary | **0/2 timeouts** |
| Call conservation and manifest validation | **Passed on both tracks** |
| Frozen v1 diff | **Empty** |

Both C99 and Python reproduced the required 3-second diversion response and exactly two completed shifts plus one retry in either policy order.

### Official 1998 FHS calibration

| Block mean | Volatility error | MAD error |
|---:|---:|---:|
| 5 | 12.269861% | 5.833212% |
| 10 | 11.996693% | 5.525900% |
| 20 | 12.117333% | 5.423101% |

All three passed the 25% gate. The measured errors differ slightly from the prompt’s reference figures. I used a fixed 1% initial daily volatility prior to preserve causality without tuning to 1998.

- Conservative headroom **124.703833 bp**
- Ordinary headroom **125.823078 bp**
- Official C99 canary P95 **29.587 ms / 27.906 ms** at 128/256 calls
- Stage-1 greedy selection at K=2,048 **0.302 ms median, 0.359 ms P95**

Both tracks use the registered incumbent-neighbor duel for canary calibration, including setup and RU scoring.

### Remaining qualifications

The four optional source depths were exercised, charging 24,576 additional research calls per track. Some timed direct competitors expired, and the synthetic Hedging fixture triggered G3 harm flags. These remain recorded. The smoke results establish execution correctness without establishing promotion eligibility.

[Official G0 report]( /tmp/p4-wave3-official/g0.json) · [EMS smoke report](/tmp/p4-wave3-e3.log) · [Hedging smoke report](/tmp/p4-wave3-h3.log)

Confirmation remains sealed. No raw data were committed. Existing workflow changes were left untouched.