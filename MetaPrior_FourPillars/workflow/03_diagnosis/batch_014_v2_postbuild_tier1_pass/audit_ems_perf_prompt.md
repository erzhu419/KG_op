# Fast Tier-L Read-Only Audit — EMS Performance Optimization (`shift.c`, `simulator.py`, `data_custodian.py`, `test_ems_g0.py`)

You are performing a focused `read-only` forensic audit (`gpt-6.3-astra @ ultra`) on branch `paper4/v2-sivar-race` in `/home/erzhu419/.local/state/kg-op/paper4-v2-sivar-race`. Respond strictly in **English**.

Inspect `git diff HEAD` (uncommitted working-tree optimization in ONLY the 4 EMS files) and verify:
1. **Strict Equivalence & Zero Scientific Drift**: Confirm `shift.c` (stationary heaps, moving list, nearest-zone pruning, pre-shift sharing, `no_mutual_aid` per-zone queues + `reserve_ptr`) preserves bit-for-bit identical dispatch ordering, rounded ETA ties, `stats[HASH]`, `wait`, `retry_count`, and `deadline_ns` behavior relative to Python `_reference` and prior `shift.c`. Check for any C99 UB, out-of-bounds access, memory leak, or stale heap/index state across `rebase()` / `pending_home` / diversions / relocations.
2. **Custody & Cache Integrity**: Confirm `data_custodian.py` binary staging cache ALWAYS runs `guard_year` + `roads.json` SHA-256 + every monthly `_check()` SHA-256 BEFORE reading cache, safely handles read-only directories, never caches or unlocks `>= 2024`, and rejects any tampered file. Confirm `simulator.py` validation cache cannot be bypassed by mutating writable arrays or `replace(model, ...)`.
3. **Zero Unintended Edits**: Confirm frozen v1 (`metaprior_var`, `metaprior_mmlib`, `metaprior_study3`, `paper/`), `metaprior_sivar`, and `metaprior_hedging` have 0 changed lines.

Output ONLY `VERDICT: PASS (P0=0, P1=0)` (or list any concrete P0/P1 with exact `file:line`) in a concise table. Keep strictly read-only.
