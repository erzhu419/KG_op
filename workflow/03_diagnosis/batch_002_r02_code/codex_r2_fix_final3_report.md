# Round 2 final three fixes

**All three findings passed offline verification** on `paper2/or-flagship-upgrade` against base `a247f42a`.

| Finding | Regression result |
| --- | --- |
| P0 · Settlement | A stage lock covers observation reconciliation through publication. Charges and SHA256 use the same bytes. Overlapping updates blocked 100,799 → 100,801 at aggregate and 100,768 → 100,816 at Stage 4. Both Stage 4 shards stayed within their individual caps. A retry at 100,768 retained the rejected 100,808 total. No over-budget settlement or aggregate admission succeeded. |
| P1 · Parent exit | A real SIGALRM interrupted the unlink acknowledgement with exit 142. Both success records survived and the guard was gone. The reservation stayed held, settlement failed and aggregate admission remained blocked even after a clean retry. |
| P1 · Witness evidence | With 59 rows and three at index 15, saved and formal DeferDF both charged 12 probes, recorded zero hits and retained cutoff 15 for all six negative statuses, including `unresolved` and `proven_excluded`. Contradictory positive claims were rejected. |

For `--finish`, supply each shard's scheduler record by start index, for example `--observed-wall-sec '{"0":{"observed_wall_sec":123.5,"exit_code":0}}'`. Wall-only records count toward cost but cannot confirm exit. Retries retain the highest wall time and any failed exit.

| Verification | Result |
| --- | --- |
| Full unittest discovery, Python `-B` and `-BO` | 264/264 passed in each run |
| Requested three suites, `p3-scip-py310 -B` | 138/138 passed |
| Offline dispatcher dry runs | 7/7 templates each for 48 and 32 targets |
| Regenerated micro-smoke | HiGHS 32/32, SCIP 16/16, all seven seals linked, V2 selector active and invariant |
| R12 replay | 8/8 cutoffs matched and all 244,623 bytes identical to the base |

The receipt matches `_code_hash()` at `095f3c0b1c89db1c9a5c398954a59f906d4e08d678f3ba2a51d0f4b213d173f9`. The replay SHA256 remains `a4b977d1240476261fd2eabb3aa1920290bcad37428dc7a0f4c240615f6c069f`.

No sealed R13 or `SC-OLH-KG` files changed. No network or cluster calls occurred. Scheduler results were supplied by local fixtures. Live cluster behavior remains untested.
