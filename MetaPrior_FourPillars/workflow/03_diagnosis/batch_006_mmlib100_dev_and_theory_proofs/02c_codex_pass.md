**HEAD `76b08d27` — one new P0 regression found.** All five requested fixes otherwise verified.

| Check | Result |
|---|---|
| P0-04 | ✅ Fresh setup charged inside both timing paths. All 69 deadline probes passed with correct paid calls. |
| P0-05 | ✅ All three original defects independently returned `eligible=False`, `passed=False`. |
| P1-04 | ✅ Explicit power gating verified. The 78-class model controls release, with 25-component sensitivity reported separately. |
| P2-03 & P2-04 | ✅ Returned `3`, `3`, and finite error `0.0`. |
| Hard safety | ✅ Frozen diff empty, digest exact, 390/390 confirmation templates refused. |

**New P0 — false clearance at the exact deadline.** `summarize_mmlib_dev.py:132` accepts successful results at `elapsed_ms == cap_ms`, while `dev_gate.py:241` mandates fallback at equality.

Independently reproduced with one boundary decision among 1,350 synthetic comparisons.

| Treatment | Gate 14 upper bound | Passed | Release ready |
|---|---:|---|---|
| Accepted at exact cap | −0.010039 | True | True |
| Required nominal fallback | −0.009962 | False | False |

The validator must enforce `valid_elapsed_ms < cap_ms`.

84 targeted pytest tests passed. No files modified or confirmation outcomes accessed.

VERDICT: FAIL (P0=1)