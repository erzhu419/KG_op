**NEEDS_FIX**

A real reduced-budget Rover shard passed validation across all seven arms. Both Round 2b cases (`hi_used=46.9` and the missing-arm manifest) were rejected cleanly.

- `experiments/run_phase0_kill_gate.py:304` — A JSON integer as large as `10**309` in a manifest threshold, NI margin, or shard receipt raises `OverflowError` instead of returning an invalid-cohort verdict.
- `experiments/run_phase0_kill_gate.py:1180` — Malformed manifest JSON raises an unhandled `JSONDecodeError` (`ValueError`) before the CLI can emit an invalid-cohort verdict.