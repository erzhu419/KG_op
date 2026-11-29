# Round 7 Handoff — Final `R5-3` Receipt, Latch & Settlement Wiring Closure (`R6-P1-1`, `R6-P1-2`, `R6-P1-3`) & `phase1b_go` Sign-Off Request

> **Project**: Paper 2 — `Bidirectional_Meta_Pruner` (*Operations Research*)  
> **GitHub Branch**: `https://github.com/erzhu419/KG_op/tree/paper2/bidirectional-meta-pruner`  
> **Finalized Code Snapshot (`Commit 7A`)**: `c97c89aec9c8b219f75b972a8cdf49ff79d8e689` (`working_tree_has_round6_patches = false` at binding generation)  
> **Launch Binding Receipt (`Commit 7B`)**: `Bidirectional_Meta_Pruner/experiments/phase1b_tracka_launch_binding.json` (`25,152` B, strict RFC-8259, file SHA-256 `a95a73bd9255d31ef5e875297964174ea94c132ea47bf354dab04bdff67fb5b9`, body SHA-256 `0812275cc13c95adbc5be9bb6850974bb7ce5fe06f4bd6a43e4d1f579cda1537`, combined 12-module SHA-256 `3908f661ab952253ea63a2ec996382a60b46898a3e8874dde98fc669870be5de`)  
> **Historic Scientific Manifest (100% UNMODIFIED)**: `Bidirectional_Meta_Pruner/experiments/phase1b_tracka_frozen_manifest.json` (`57,548` B, file SHA-256 `c49674814f8ad2e92b50853395a8c69ca39b4f9da96a24ea83158d44514348f5`, content SHA-256 `3099742f03a57b91e173b2ccaf549b50599cfe582874fc1cf15227c229723b7b`)  
> **Prior Signed-Off Modules (10/12 Core Modules 100% Byte-for-Byte IDENTICAL to `Commit 6A = 89cc1797`)**: Including `R5-1` (`src/benchmarks/track_a_phase1a_adapter.py`, `f310891c...`) and `R5-2` (`src/rendezvous/tracka_dynamic_protocol.py`, `5ff44160...`). **ONLY** `experiments/run_phase1b_tracka_cluster.py` (`51dc8bdc...`) and `experiments/dispatch_phase1b_tracka.py` (`bcce01c6...`) were modified.  
> **Cluster Compute Spent in Round 7**: **0.000 core-hours** (zero scientific re-runs, zero screening, zero Track B/C spend).  
> **Local & Tier-1 Verification**: `verify-binding` PASS (`12/12` live modules); full `pytest -q tests/` **118/118 PASSED** (`142.55s`); Tier-1 Codex (`gpt-6.2-sol`, `read-only`) three-pass adversarial audit **`remaining_P0: 0, remaining_P1: 0`** (`workflow/03_diagnosis/batch_007_round7_r6_p1_receipt_settlement_wiring/02_codex_audit.md`).

---

## 0. Scope Discipline (Strictly the 4 Items in Round-6 §4)

Per GPT-6 Pro Round-6 Review (`reviews/20261129_1143_round6_phase1b_go_gpt6pro_review.md`):
- **`R5-1` (`RESOLVED`)**, **`R5-2` (`RESOLVED`)**, 10-arm mapping, `train60/cal60/Q120` isolation, `11,520`-key dry-run (`0985b824...` / `49977948...`), `1,152` randomized orders incl. `Online-Cold`, explicit ID/OOD contract, frozen Welch–Satterthwaite -> IUT -> Holm test, and `130.0h` cap & `flock` primitives remain **untouched and locked**.
- Round 7 closes **strictly the 3 remaining `R5-3` execution-wiring P1s (`R6-P1-1`, `R6-P1-2`, `R6-P1-3`)** plus **7 additional edge-case loopholes caught by Tier-1 Codex adversarial auditing** during Pass 1 & Pass 2, and rebinds `phase1b_tracka_launch_binding.json` to `Commit 7A = c97c89ae`.

---

## 1. `R6-P1-1` — Compact Post-Hoc Certificate & Execution Audit Persisted on Disk

- **Implementation**: [`_compact_epoch_summaries` (`L1931`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L1931-L1992) & [`_build_compact_execution_audit` (`L2012`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L2012-L2164), attached as `"execution_audit"` in `execute_single_phase1b_arm` and atomically written by `_run_one_stage3_target_block`.
- **Saved Fields (Strictly JSON-Serializable, ZERO Live Python Objects)**:
  - `bound_ledger_audit` (complete dict: `historical_stat_certificates`, `global_certificates`, `recorded_bounds`, `invalidated_restricted_epochs`, `expansion_events`, `current_epoch`)
  - `epoch_summaries` (compact projection preserving all real `tracka_dynamic_protocol.py:2025-2060` fields including `milp_primal_U`, `milp_dual_L`, `milp_actual_gap`, `milp_bound_scope`, `domain_signature` normalized to `domain_signature_hash`, `q_hat`, `is_full_domain`, `generator_state_hash`, `milp_status`, `milp_nodes`, timings)
  - `domain_signature_hash`, `achieved_primal_U`, `achieved_dual_L`, `actual_gap`, `bound_scope` (also emitted by `_run_arm_online_cold`, `_run_arm_fulldom_lpcomp`, `_run_arm_cut_only`)
  - **Strictly separated certificate provenance** (zero global-to-stat misattribution):
    - Statistical: `stat_cert_epoch`, `stat_cert_bound_scope`, `stat_cert_t_rel_sec` (strictly from `historical_stat_certificates` or delivered statistical arm fields; `None`/`"+inf"` when global-only or `budget_contract_failed`)
    - Global: `global_cert_epoch`, `global_cert_bound_scope`, `global_cert_t_rel_sec` (strictly from `global_certificates` or delivered global arm fields)
  - `output_t_available_rel_sec`, `incumbent_events`, `cert_revoked_by_budget_contract_failure`
- **Acceptance Tests (`tests/test_round7_r6_p1_receipt_and_settlement.py`)**:
  - [`test_r6_p1_1_certificate_audit_persisted_through_wrapper_and_block_writer` (`L112`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/tests/test_round7_r6_p1_receipt_and_settlement.py#L112-L341): Injects GPT-6 Pro's exact `(epoch=1, domain="R_E1", U=100.0, L=99.5, scope="restricted_epoch", t_cert=12.0)` plus `bound_ledger=object()` through real `execute_single_phase1b_arm` -> real `_run_one_stage3_target_block` -> strict RFC-8259 disk readback; verifies all evidence survives on disk for `Dynamic-RstarQ`, `Online-Cold`, and `Rstar-Cut-Only`.
  - [`test_codex_round7_five_hardening_guards` (`L731`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/tests/test_round7_r6_p1_receipt_and_settlement.py#L731-L810): Verifies `milp_primal_U/L/gap/bound_scope` survive projection AND global-only certificates never bleed into `stat_cert_*`.

---

## 2. `R6-P1-2` — Worker Failure Receipt & Persistent Latch Wired Directly Into Admission Gate

- **Worker Side (`run_phase1b_tracka_cluster.py`)**:
  - [`record_budget_contract_failure_latch` (`L2557`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L2557-L2618): Exclusive `fcntl.flock` + atomic write to `work_dir/shard_receipts/budget_contract_failure_latch.json`.
  - [`_run_one_stage3_target_block` (`L3114`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L3114-L3231): Writes the failure latch **immediately inside the arm loop** the instant any arm returns `budget_contract_failed=True` (without waiting for the remaining arms of the block), and persists canonical `stage3_blocks/.../block_receipt.json` in `finally:`. `cmd_stage3_eval_shard` (`L3234`) also writes `status="failed_health_gate"` + updates the latch whenever `n_budget_contract_failed > 0`.
- **Dispatcher / Gate Side (`dispatch_phase1b_tracka.py`)**:
  - [`_ingest_work_dir_failures_unlocked` (`L345`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L345-L443): Automatically invoked inside `_ledger_lock()` during `check_and_reserve`, `can_admit`, and `_submit_batch_with_admission_gate` (`L986`) **BEFORE `scheduler.py` is ever touched**. Scans: (1) `shard_receipts/budget_contract_failure_latch.json`, (2) all `shard_receipts/*.json`, and (3) canonical `stage3_blocks/**/*.json`. Any budget-contract failure or `failed_health_gate` status sets `health_gate_halted=True`, updates `budget_contract_failures_seen`, persists to ledger, and raises `AdmissionGateRejectedError`.
  - [`_sync_remote_receipts_for_gate` (`L932`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L932-L983): Explicitly probes remote `shard_receipts/` AND `stage3_blocks/` via SSH (`EXISTS`/`MISSING`), skips rsync **only** when verified `MISSING`, and **fails closed** on any non-zero `rsync` exit code (including `23`/`24`) when `EXISTS`. `cmd_submit_stage` (`L1160`) validates `--hard-cap <= 130.0` first and invokes remote sync whenever `--work-dir` is omitted (unless explicit `--skip-remote-sync` is passed).
  - [`settle_reservation` (`L551`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L551-L597): Settling with `status in {"failed_health_gate", "budget_contract_failed"}` automatically enforces `eff_n_bf = max(n_bf, 1)` and `health_gate_halted = True` even when no explicit failure count is passed (closing GPT-6 Pro's exact step-4 counterexample).
- **Acceptance Tests**:
  - [`test_r6_p1_2_worker_failure_receipt_and_latch_reject_submit_before_scheduler` (`L345`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/tests/test_round7_r6_p1_receipt_and_settlement.py#L345-L500): Real `cmd_stage3_eval_shard` generates worker receipt + latch -> real `dispatch_main(["submit-stage3", ...])` raises `AdmissionGateRejectedError` BEFORE `subprocess.run` (`scheduler.py`) is called, without manual failure injection; also tests `status="failed_health_gate"` halt and missing-receipt retention of active reservations.
  - [`test_codex_round7_five_hardening_guards` (`L811-L865`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/tests/test_round7_r6_p1_receipt_and_settlement.py#L811-L865): Verifies canonical `stage3_blocks/` receipt halts admission even with no latch/shard receipt, and `_sync_remote_receipts_for_gate` fails closed on rsync exit `23`.

---

## 3. `R6-P1-3` — Complete Exception Wall-Time Billing & Strict Ledger-Reconciled 130h Cap

- **Unified Non-Double-Counting Billing Basis Across All 4 Stages**:
  - `SHARD_BILLING_ACCOUNTING_BASIS = "max(worker_busy_core_sec, allocated_workers_x_shard_wall_sec)"`, where `worker_busy_core_sec = completed_wall_sec + failed_worker_wall_sec` captures actual `time.perf_counter() - t_entry` for every worker call (completed OR raised-exception), and `allocated_workers * shard_wall_sec` captures startup, teardown, and tail allocation without double-counting completed arms.
  - Implemented uniformly across [`cmd_stage1_archive_shard` (`L2630`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L2630-L2706), [`cmd_stage1_target_ref_shard` (`L2709`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L2709-L2786), [`cmd_stage2_fit_cal` (`L3048`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L3048-L3111), [`_run_one_stage3_target_block` (`L3114`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L3114-L3231), and [`cmd_stage3_eval_shard` (`L3234`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L3234-L3365).
  - Mid-block Stage-3 exceptions preserve BOTH actual elapsed wall time AND any `n_budget_contract_failed` observed in earlier arms via `_Stage3BlockExecutionError` + `finally:` receipt write.
  - Ordinary Stage-3 worker crashes (`n_failures > 0, n_budget_contract_failed == 0`) emit `status="failed"` (preserving full `>= 12/3600h` cost and failure records so subsequent admission checks the updated remaining balance), while any `n_budget_contract_failed > 0` emits `status="failed_health_gate"` and trips the persistent latch.
- **Strict Receipt-Driven Settlement & Ownership (`settle_reservation_from_receipts`, `dispatch_phase1b_tracka.py:L599-L775`)**:
  - Enforces: (1) receipt existence, (2) exact stage match (`STAGE_WORKER_NAME_BY_GATE_STAGE`), (3) mandatory integer `[start, end)` bounds (`0 <= start < end`, NO rangeless item-count fallback), (4) disjoint range coverage `>= ticket["n_items"]` (unless explicit `allow_partial_failure_settlement=True` on failed shards), and (5) ledger-persisted `consumed_receipt_files` preventing cross-reservation receipt reuse/double-billing.
  - Any failure keeps the reservation **ACTIVE** (NEVER releases budget at `0.0`). CLI `cmd_settle_stage` (`L1242`) forbids receipt-free or zero-cost manual settlement.
- **Strict Reconciled 130h Cap in [`aggregate_phase1b_results` (`L3368-L3685`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L3368-L3685)**:
  - Clearly separates `completed_items_subtotal_core_hours` (labeled subtotal), `shard_receipts_billable_core_hours` (incl. `shard_receipts_failed_worker_core_hours`), `admission_ledger_spent_core_hours`, and `authoritative_total_core_hours`.
  - Verifies exact stage index coverage via `set(range(exp_n)).issubset(stage_covered_indices[st_name])` across all 4 stages (blocking out-of-range shard receipts).
  - When an admission ledger is provided, requires `active_reservations == {}` (complete settlement), `spent_core_hours + 1e-9 >= shard_billable_ch`, `spent_core_hours <= 130.0`, and zero health-gate halts; for confirmatory runs (`smoke=False`), a missing ledger or incomplete 4-stage shard coverage strictly fails `within_130_core_hour_cap` and `all_health_gates_ok`.
- **Acceptance Tests**:
  - [`test_r6_p1_3_worker_exception_after_12s_preserves_cost_and_reconciles_ledger` (`L504`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/tests/test_round7_r6_p1_receipt_and_settlement.py#L504-L728): 12.0s simulated crashes across Stage 3, Stage 1A, Stage 1B, plus mid-block crash after arm-0 budget failure -> verifies `>= 12/3600` core-hours preserved, settled via `settle_reservation_from_receipts`, updated balance enforced on next admission (`129.999h` rejected vs `129.99h` admitted), and reconciled in `aggregate_phase1b_results`.
  - [`test_codex_round7_five_hardening_guards` (`L866-L990`)](https://github.com/erzhu419/KG_op/blob/c97c89aec9c8b219f75b972a8cdf49ff79d8e689/Bidirectional_Meta_Pruner/tests/test_round7_r6_p1_receipt_and_settlement.py#L866-L990): Verifies stage mismatch, partial coverage (`5/10`), rangeless receipt rejection, anti-reuse, CLI zero-cost ban, unsettled active reservation rejection, and out-of-range shard coverage rejection.

---

## 4. Updated Launch Binding & 12-Module SHA-256 Invariance Table

| # | Core Module Path | SHA-256 (`Commit 7A = c97c89ae`) | vs `Commit 6A = 89cc1797` |
| ---: | --- | --- | --- |
| 1 | `src/stalactite/explicit_cuts.py` | `32f0b330dbfe1eedf707568ea5d18d8d8a3f893473e77add7457dd56590a0bc8` | UNCHANGED |
| 2 | `src/stalactite/calibration.py` | `55d16616dd06a94208c69ce5ccbf20757fb07344fd3612bdec647cdef11774f8` | UNCHANGED |
| 3 | `src/stalactite/monotone_relaxation.py` | `0f642d60085a82f9e5ac807419c64a052602a324a1215fe6f83e2b88703551af` | UNCHANGED |
| 4 | `src/benchmarks/track_a_2sp_cflp.py` | `7038e130513d8c12858cef4bd9a170e481f56e316f61fc434c7c7b5de4ce0c5c` | UNCHANGED |
| 5 | `src/benchmarks/track_a_phase1a_adapter.py` | `f310891c807a6b336c3178bc2b71a33468fd30e086185870839ab97dc9da43bf` | UNCHANGED (`R5-1 RESOLVED`) |
| 6 | `src/rendezvous/tracka_dynamic_protocol.py` | `5ff441604b264212c52e423734628017f292cd4abd5696a76b68bcdfb2f3973c` | UNCHANGED (`R5-2 RESOLVED`) |
| 7 | `experiments/run_phase1b_tracka_cluster.py` | `51dc8bdcbe8165f719af80075243d66bb0b6a2aa2046f152f99b52e6b97e8b5e` | **UPDATED (`R6-P1-1..3`)** |
| 8 | `experiments/dispatch_phase1b_tracka.py` | `bcce01c6aae79ee31b460743ac0443321f1c1b01438e1aa210ee79637a940bb5` | **UPDATED (`R6-P1-2..3`)** |
| 9 | `src/stalagmite/l1_parametric_law.py` | `8991861d6879de2b2dfc5d9f1758838ee89d734784b3f3c601a8a4b85857f5cb` | UNCHANGED |
| 10 | `src/stalagmite/l2_neural_cfm.py` | `e7139bd8a1f306f648f07aa25dd1ab67055eb83d2aa7d99cfb4bdf496a9daf40` | UNCHANGED |
| 11 | `experiments/phase1b_tracka_manifest_spec.py` | `b2a059fe9f6a502c333c7fea819a5418239d49ca121f2fefd34355bfbeff8dbe` | UNCHANGED |
| 12 | `experiments/run_phase1a_tracka_cluster.py` | `6606ac5c7b142dea66f78e3d453374890c6b64ad7c2687028d5c6b2dfab0f943` | UNCHANGED |

---

## 5. Final `phase1b_go` Sign-Off Request to GPT-6 Pro Max

Please audit `Commit 7A` (`c97c89aec9c8b219f75b972a8cdf49ff79d8e689`) and the updated `experiments/phase1b_tracka_launch_binding.json` against your Round-6 §4 table and state clearly:
1. Status of **`R6-P1-1`**, **`R6-P1-2`**, **`R6-P1-3`**, and overall **`R5-3`** (`RESOLVED` / `PARTIAL` / `UNRESOLVED`);
2. Confirmation of `remaining_P0: 0` and `remaining_execution_blocking_P1: 0` (or exact file:line citations if any remain);
3. Explicit final launch clearance: **`phase1b_go`** (`phase1b_launch_authorized: true`) authorizing immediate dispatch of the `<= 130.0 core-hours` Track A Phase 1B confirmation cohort on `node001–node006` using `Commit 7A` + `phase1b_tracka_launch_binding.json`, plus the Dual-Model Convergence fields.
