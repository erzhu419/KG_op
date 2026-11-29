# Round 7 — Tier-1 Codex Three-Pass Adversarial Audit Summary

- **Batch**: `03_diagnosis/batch_007_round7_r6_p1_receipt_settlement_wiring`
- **Model**: Codex (`gpt-6.2-sol`, `read-only`)
- **Scope**: GPT-6 Pro Round-6's 3 execution-wiring P1s (`R6-P1-1`, `R6-P1-2`, `R6-P1-3`) in `experiments/run_phase1b_tracka_cluster.py` & `experiments/dispatch_phase1b_tracka.py`, plus byte-for-byte invariance of all 10 other core modules and historic `experiments/phase1b_tracka_frozen_manifest.json`.

---

## Pass 1 — Caught 5 Deep Cross-Module Loopholes
1. `epoch_summaries` emitted `milp_primal_U`, `milp_dual_L`, `milp_actual_gap`, `milp_bound_scope` in `tracka_dynamic_protocol.py:2045`, which `_compact_epoch_summaries` dropped; `_select_earliest_cert_from_audit` also fell back from `historical_stat_certificates` to `global_certificates`.
2. `_run_one_stage3_target_block` waited until `finally:` to write the failure latch, and `_ingest_work_dir_failures_unlocked` scanned `stage3_block_receipts` instead of canonical `stage3_blocks/`.
3. `_sync_remote_receipts_for_gate` ignored rsync exit codes 23/24 unconditionally and skipped remote sync on `--dry-run`.
4. `settle_reservation_from_receipts` did not enforce stage match, full item coverage, or anti-reuse across reservations, and CLI `settle-stage` allowed zero-cost manual settlement without receipts.
5. `aggregate_phase1b_results` accepted unsettled active reservations and absent ledgers/missing shard coverage on confirmatory runs.

## Pass 2 — Verified 3 Resolved, Caught Final 2 Micro-Loopholes
- Confirmed Fixes 1, 2, 3 & 10-module + historic manifest invariance **RESOLVED**.
- Caught 2 remaining micro-loopholes:
  - Item 4: rangeless receipts fell back to `fallback_item_count` instead of requiring explicit `[start, end)` bounds.
  - Item 5: stage coverage checked `len(covered) >= exp_n` without verifying `set(range(exp_n)).issubset(covered)`.

## Pass 3 — Final Clearance (`0 P0, 0 P1`)
1. **RESOLVED** — Missing or invalid `[start, end)` ranges raise `ValueError` before settlement; no item-count fallback.
2. **RESOLVED** — Stage coverage requires every index in `range(exp_n)` (`set(range(exp_n)).issubset(...)`).
3. **RESOLVED** — All 12 live core module SHA-256s match `experiments/phase1b_tracka_launch_binding.json`, all 10 untouched modules match `Commit 6A = 89cc1797` byte-for-byte, and historic `experiments/phase1b_tracka_frozen_manifest.json` (`c4967481...` / `3099742f...`) is 100% unmodified.
- **Verdict**: `remaining_P0: 0, remaining_P1: 0`.
