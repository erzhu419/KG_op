**HEAD `2f98ed8c` — one new P0 regression.**

| Check | Result |
|---|---|
| Strict deadline rejection for both policies | PASS |
| TimedRace fallback at 6,344 calls | PASS |
| TimedPrimary fallback limit of 4,096 | PASS |
| Manifest dirty/stale protection | **FAIL** |
| Summary tests | 9/9 passed |
| Frozen diff and source digest | PASS |
| Confirmation templates refused | 390/390 |

**P0 — false clearance through manifest precedence.** `dev_gate.py:74–82` allows a digest-matching manifest to override live Git provenance, concealing dirty edits.

Independently reproduced with 150 synthetic development shards.

| Simulated dirty checkout | Eligible | Passed | Release ready |
|---|---|---|---|
| Without manifest | False | False | False |
| Matching clean manifest | True | True | True |

Restrict manifest fallback to source-only deployments where Git metadata is unavailable.

No files modified or confirmation outcomes accessed.

VERDICT: FAIL (P0=1)