# Round 3 launch closure verification

**All four P1 and four P2 items passed offline verification.** The implementation and regenerated evidence are in `5a0b39ae` on `paper2/or-flagship-upgrade`, based on `5a270ff8`. Formal launch still requires separate approval.

| Item | Evidence |
| --- | --- |
| P1-1A | DeferDF weak dominance is limited to Theorem B collapse paths. With two failures below the threshold of three, Whole, Partial and DeferDF used 228, 230 and 236 probes. The protocol states the common benchmark and conditional exchangeability requirements, including load, solver randomness and clocks for CS. At excess 0.01 the 1/3 bound covers the restricted optimum above 2% and joint issuance with delivery gap above about 3.0099%. |
| P1-4A | Linux tests killed or stopped the shard parent after worker startup. The pool and spawned sleeper died immediately on parent death or at their own one-second deadline while the parent was stopped. Neither wrote the late marker. GNU timeout 8.32 on WSL enforced exact outer caps with a one-second early cutoff for scheduler bookkeeping. |
| P1-4B | The 2 × 4 × 600 review fixture held all 4,800 pending core-seconds against 96,000 spent. A final revision to 598.5 seconds billed 599 and produced 100,788. A further 15 was denied in both cases. Post-final increases, failures and revocations permanently blocked advancement. At the same spend the new planner reserves 11 seconds for aggregate and caps each shard at 598 seconds. |
| P1-4C | At 98,800 core-seconds spent and 20 per round, the gate rejected 96 workers. The gate kept 48 targets and sealed pools of 8, 8 and 1. Full-cap predecessor spending still allowed caps of 237, 11 and 16 seconds respectively. Tighter budgets exercised 32 and stop. |
| P2-1 and P2-2 | Both B5 and B6 report witness index 12 → 15. Nonmonotone service prices made 38 strictly better than jump edges 19 and 39. Exact enumeration selected 38. |
| P2-3 | The non-formal control cycled six calibration rows into 19 slots for h = 1. One real one-second probe on seed 999101 served three separately charged requests. Cutoff 10 fixed 30 arcs on seed 999200. HiGHS 1.16.1 and PySCIPOpt 6.2.1 both issued independently verified `deterministic_restricted` receipts on the same restricted mask. |
| P2-4 | Stage 1 replay matched the saved V2 decision before later files existed. Both setup and amortized cost residuals were exactly zero in all 24 scenarios. |

## Verification

| Check | Result |
| --- | --- |
| Full discovery with `python3 -B` and `python3 -BO` | 288/288 in each run |
| Four requested modules with `p3-scip-py310 -B` | 166/166 |
| Frozen replay | 9/9 input hashes unchanged, 8/8 Whole cutoffs matched |
| Micro-smoke | 34.37 s, 32/32 HiGHS and 16/16 SCIP deliveries, two live CS triggers, seven linked seals, V2 active and invariant |
| Offline dispatcher | 14/14 stage and target-count combinations passed shell syntax checks. The installed scheduler planner passed 264 checks with synthetic capacity. |
| `release_archive()` | 58/58 tracked files byte-identical, 1,573,129 bytes |
| Git | `git diff --check 5a270ff8..HEAD` passed. The tracked tree was clean after commit. |

The receipt matches `_code_hash()` at `fa0b6cd39ae0a050516a211724f63ed75349df58844a8faa3d7ae3511e299e95`. The frozen replay SHA256 is `5b056bd1aa946db963252e1e59d4e613ea38852ff22e91a01d8a1d50e0231d0d`.

The first regeneration timed out during SCIP. The successful retry used a lightly loaded local CPU with unchanged inputs, clocks and limits. The extra CS controls used separate monitors in the training process. The SCIP stage and restricted solve used the p3 environment.

The installed scheduler's `show ID` reads a task from the queue or archive. Its editable `history` supplies no final billing flag. Only attest `final=true` for irrevocable terminal accounting. No network access, cluster submissions or live node probes occurred. Each selected node must pass the executable check for `/usr/bin/timeout` before startup. Sealed R13, `SC-OLH-KG` and unrelated untracked work were left untouched.
