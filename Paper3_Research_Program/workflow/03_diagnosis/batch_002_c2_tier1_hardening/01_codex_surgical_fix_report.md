Implemented all eight Round 2 fixes. Pre-edit and post-edit checksums confirm that only the five whitelisted files changed. The frozen benchmark, optimizer, and qualification pass bar were unchanged.

- **C2-P0-1** — Production aggregation enforces the exact 60-shard contract and independently recomputes the jobs digest. Valid opt-in mini-cohorts return `TEST_COHORT_NON_QUALIFYING`.
- **C2-P0-2** — Receipt verification rejects nonnumeric and nonfinite values, checks bounds and cheap feasibility, and compares all four simulator outputs and Φ at strict `< 1e-12`.
- **C2-P0-3** — Student-\(t_5\) scoring rejects invalid inputs. Receipt replay checks exact shapes and causal indices, positive variances, densities, weights, cached slacks, and the Theorem B flag.
- **C2-P0-4** — Worktree and committed-tree digests cover all eligible Python files, including tests. Staging uses only the pinned Git archive. Tree and archive digest parity passed locally.
- **C2-P1-1** — Invalid CLI aggregation exits `2` without publishing a summary. Collection aborts on failed `cd`, cleans up failed claims, and can retry checksum-verified downloads without reaggregating.
- **C2-P1-2** — JSON publication uses exclusive creation without an overwrite fallback. The total-core override was removed.
- **C2-P1-3** — Bank and replay use `-1e-10`. The brief now counts `60/60 Safe-CB-FNSCBO runs`.
- **C2-P1-4** — The brief states the exact hybrid-advantage bound and distinguishes local-expert insulation from normalized-weight invariance.

Both requested commands exited `0`.

- `PYTHONPATH=. pytest -v -W error` — `80 passed in 15.97s`. [Exact pytest output](sandbox:/tmp/c2_round2_baseline.f8EOCI/pytest.log)
- `PYTHONPATH=. python3 -m experiments.dispatch_c2_cluster submit --run-id c2_qual_v1 --dry-run` — `cpu-plan: total_items=60 free_physical=576/576 global_waves=1`. The plan assigned 10 items and 10 workers to each of node001–node006. [Exact dry-run output](sandbox:/tmp/c2_round2_baseline.f8EOCI/dry-run.log)

No live submission, remote staging, or multi-seed sweep was run. The edits remain uncommitted.