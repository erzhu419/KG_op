Please respond strictly in **English**.

# Neon Surgical Fix Harness (Cycle 1) — Close All Independent Audit P0/P1/P2 Findings on `confirm_v1.1`

Read `ArchiveSubspaceIS/workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/02_codex_audit.md` carefully. Your mission is to cleanly close EVERY accepted P0, P1, and P2 defect while staying strictly inside the **exact same 3 whitelisted files**:
1. `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`
2. `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py`
3. `ArchiveSubspaceIS/tests/test_confirmation_protocol.py`

**STRICT ZERO-TOUCH INVARIANTS**:
- ZERO edits to ANY file hashed by `run_phase2_v22_study.source_provenance()` — `source_code_sha` MUST remain `1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360` bit-for-bit!
- ZERO edits to `protocol_manifest_confirm_v1.json`, `protocol_manifest_confirm_v1_1.json`, `protocol_manifest_v2_2.json`, `MetaPrior_FourPillars/`, or any sealed asset (`case300`, KF49 `>= 2011`).

---

## Exact Required Fixes (Every Single One Mandatory)

### 1. Close P0-1 — Rehearsal 8-Block RU Bracket Integrity (`run_sealed_confirmation.py`)
- In `reduce_results(...)`, update `rehearsal["replay_bracket"]` so it requires BOTH:
  - `replay_violations == 0` AND
  - finite passing 8-block bracket bounds `z_L is not None and z_U is not None and z_L <= 2.0 and z_U >= -2.0`
  on ALL 6 domain-budget cells (note: keep `--smoke` ineligible anyway; in `--smoke` only, if `n_oracle=800` ever triggers tiny-sample bracket noise in synthetic unit tests, do NOT relax `--rehearsal` (`smoke=False`) — in fact check all 6 cells strictly for `replay_violations == 0 and z_L is not None and z_U is not None and z_L <= 2.0 and z_U >= -2.0` on non-smoke rehearsal!).
- Add a unit test reproducing the audit's exact counterexample (all 6 `z_L = 27.5`, `replay_violations = 0`) and asserting `dry_run_dev_passed is False` AND `rehearsal_eligible_for_live_unlock is False`!

### 2. Close P0-2 — Recompute & Authenticate Actual Evidence Inside `rehearsal_eligible()` (`confirmation_domains.py`)
- Do NOT trust bare boolean flags or stub `{"passed": False}` endpoint dicts!
- Update `rehearsal_eligible(summary, *, manifest=None)` to independently verify the actual rehearsal evidence inside `summary`:
  1. `cfg["protocol_version"] == summary["protocol_version"] == spec["protocol_version"] == "confirm_v1.1"`, `cfg["seeds"] == spec["rehearsal_seeds"] == REHEARSAL_SEEDS`, `cfg["seeds"] != spec["confirmation_seeds"]`, exact rehearsal flags (`dry_run_dev=True, smoke=False, use_kf49_fixture=False, rehearsal=True`), exact rehearsal replay counts (`8/16/16`), exact rehearsal design task counts matching `manifest["sealed_domains"][domain]["target_panels"]`, exact `case57` & `KF49` SHA-256 + `1999-01-01..2010-12-31` window, non-null valid `predictor` & `frozen_predictor_sha256`.
  2. Valid `batch` (64-hex), valid `prepared_archives` domain `sha256` (64-hex for both `ieee300` and `kf49_2018_2025`), and complete `shard_sha256` map of length `cfg["num_shards"]` with valid 64-hex digests (`shard_0000.json` .. `shard_{num_shards-1:04d}.json`).
  3. Actual `C1` cells: exact 6 `CELL_KEYS` present, every cell has `replay_violations == 0`, finite `z_L <= 2.0`, finite `z_U >= -2.0`, `weight_identity_passed is True`, `max_abs_err <= 1e-10`, and all 3 `z` metrics finite.
  4. Actual `weight_identity_diagnostics`: present for every `(domain, group, budget)` across `aligned`, `shift`, `exact_null` and all `passed is True` with `max_abs_err <= 1e-10`.
  5. Actual `C5["exact_null"]`: exact 18 expected keys (`{domain}/{B}/{task_id}` matching `prepared_archives[domain]["truths"]["exact_null"]`), every entry has `rehearsal_controls_passed is True`, `orthogonality_frob <= 1e-10`, `certificate["passed"] is True`, `pilot_invariance["passed"] is True`.
  6. Actual `C5["empirical_shift"]`: exact 6 `CELL_KEYS` present, each containing all 3 metrics (`p_raw, p_cv, cvar_99`).
  7. Actual `C5["transfer_predictor"]`: `"128", "256", "512", "pooled"` all present with `evaluated is True`, `refit is False`, `n_undefined == 0`, exact expected task counts (`45` per budget, `135` pooled — computed dynamically from `cfg["design"]`!) and `len(predictions) == n_tasks`.
  8. Actual `ieee_leakage_diagnostics`: `"aligned"` and `"shift"` across `"128", "256", "512"` with exact 12 aligned & 12 shift task IDs matching `prepared_archives["ieee300"]["truths"]`.
  9. Actual dual scorecards (`confirm_v1_1_scorecard` & `confirm_v1_0_original_scorecard`): both have exact `C1..C5` keys, `endpoints == confirm_v1_1_scorecard["endpoints"]`, `all_passed == all(e["passed"] for e in endpoints.values())` on each card, and `confirm_v1_1_scorecard["binding"] is True`, `confirm_v1_0_original_scorecard["binding"] is False`.
- Update the synthetic fixture in `test_confirmation_protocol.py` (which previously used bare `{"passed": False}` stubs!) to construct realistic complete rehearsal evidence AND add negative tests proving bare stubs, missing cells, bad `z_L`, missing leakage, or incomplete predictor observations are rejected by `rehearsal_eligible()`!

### 3. Close P0-3 — Weight Identity Check Across ALL `gamma == 0` Scalar Replays (`aligned`, `shift`, `exact_null`) (`run_sealed_confirmation.py`)
- Validate `|p_raw + target_frac_zero_is - mean_weight| <= 1e-10` on EVERY `gamma == 0` scalar replay of EVERY full-support arm (specifically all arms EXCEPT undefended IEEE `omc_structural_trigger_is` when `domain == OPF` — note `PRIMARY`, `MC`, `STATIC`, `SYM`, `DEFENSIVE_OMC`, etc. are all full-support!) across ALL 3 scalar groups: `aligned`, `shift`, AND `exact_null`!
- Enforce this inside `read_shard(...)` (rejecting corrupted shift/null/aligned replays immediately during shard validation!) AND compute & publish `weight_identity_diagnostics` in `reduce_results(...)` indexed by `f"{domain}/{group}/{B}"` (`max_abs_err`, `mean_weight_mean`, `mean_weight_drift`, `mean_weight_z`, `passed`) for `PRIMARY` (plus `all_full_support_max_abs_err`).
- Require ALL `weight_identity_diagnostics` entries to pass for `rehearsal_checks["mean_weight_identity"]` and `C1` `weight_identity_passed`!
- Add a unit test reproducing the audit's exact counterexample (shift replay with residual `0.20`) and verifying `read_shard` rejects it AND `reduce_results` fails `mean_weight_identity`!

### 4. Close P0-6 & P0-5 (Durability + Safe Reduce Recovery) (`run_sealed_confirmation.py`)
- Add a small local `_atomic_write_json(path, obj)` helper in `run_sealed_confirmation.py` that flushes + `os.fsync(handle.fileno())` before atomic rename AND `os.fsync`s the parent directory fd (best-effort POSIX dir fsync) for BOTH reservation writes and shard/summary outputs!
- Fix `read_shard(...)` to read file bytes ONCE, compute `sha256` from those exact bytes, and `json.loads` those exact same bytes (eliminating the double-read TOCTOU window), returning `(parsed_items, sha256_hex)`!
- Fix `reduce` retry recovery (`main()`): if `output.exists()` on a live `--infrastructure-retry` of `reduce`, NEVER trust the pre-existing `output` file without verifying its scientific contents — simply recompute `summary = reduce_results(...)` deterministically from the authenticated shards & verified banks, verify it matches or atomically overwrite `output` with the deterministically computed result, then record the digest of the exact written bytes in the reservation! (If an existing live `output` disagrees on `batch` or `shard_sha256`, still raise `ValueError`.)

### 5. Close P0-7 — Tighten Infrastructure Retry Validation (`run_sealed_confirmation.py`)
- Tighten `_validate_incident(incident)` to align closely with the registered policy (`"Permitted ONLY for documented scheduler/node crash with identical seeds, code SHA, and zero result-dependent edits"`):
  - Require explicit compute/scheduler infrastructure noun (`scheduler`, `scheduleurm`, `slurm`, `pbs`, `cluster`, `node\d*`, `host\d*`, `worker\d*`) AND crash/interruption event (`crash`, `crashed`, `oom`, `out of memory`, `sigkill`, `sigterm`, `killed`, `preempted`, `preemption`, `evicted`, `eviction`, `reboot`, `rebooted`, `power outage`, `node down`, `node failure`, `hardware failure`, `disk failure`, `interrupted`). Reject vague strings like `"network timeout"`!
- In `_stage(...)` exception handling: treat `(OSError, MemoryError, KeyboardInterrupt)` EXCEPT `(PermissionError, FileNotFoundError)` as `interrupted_infra` (so missing files or custody violations are terminal, while OS/disk/OOM/signal crashes remain retryable), and record `exception_type` in the reservation when `interrupted_infra` is entered.

### 6. Close P1-1 — Fail Closed Immediately if `--rehearsal` Omits `--frozen-predictor` (`run_sealed_confirmation.py`)
- In `parse_args(...)`, if `args.rehearsal` and not `args.smoke` and not `args.frozen_predictor`: raise `PermissionError("--rehearsal requires --frozen-predictor for live-unlock eligibility")` IMMEDIATELY before any prepare/shard work begins!

### 7. Close P1-3 — Exact Signed Pilot Reconstruction Validation (`run_sealed_confirmation.py`)
- In `_check_pilots(row, nr, B, model)` (pass `model` or `(n_modes, masses)` from `meta[domain]` — store `archive_mode_weights` in `meta[domain]` during `prepare_domain`!):
  - Using `gates._probe_arms(masses, N0[B], None)` (note `N0[B]` is even `16`/`24`, so probe exposures `np_`, `nm` are 100% deterministic!), verify for EVERY replay `r`:
    - `0 <= hp[j] <= np_[j]` and `0 <= hm[j] <= nm[j]` for every mode `j`,
    - reconstruct `(abstained_exp, info_exp)` via `gates._pilot_proposal(arms, ..., masses, "G_C_sqrt", H_MIN[B], 0.10, "fixed")` (or directly `gates.pilot_arm_weights(hp, hm, np_, nm, masses, "G_C_sqrt")`), and verify `abstained == abstained_exp`, `alpha_eff == info_exp["alpha_eff"]`, `np.allclose(proposal_weights, expected_weights, atol=1e-12, rtol=0)`,
    - cross-check `pilot_hit_rate[r] == H / N0[B]` (within `1e-12`) and `max_sign_margin[r]` matches the exact rate-gap formula from `(hp, hm, np_, nm)` (within `1e-12`)!
  - Add a unit test reproducing the audit's exact counterexample (`hp=[16]` on a 1-mode 16-probe pilot where `np_=[8]`) and asserting `_check_pilots` raises `ValueError`!

### 8. Close P1-4 — Graceful Malformed-Evidence Handling & Exact Completeness Checks (`run_sealed_confirmation.py`)
- In `_integrity_cards(cells)`: safely use `.get("replay_violations")` and `.get("weight_identity_passed")` (never raising `KeyError`; treat missing/non-int/non-bool as failing cleanly!).
- In `_scorecards(...)`: verify `C5["exact_null"]` has the exact 18 expected `{domain}/{B}/{task_id}` keys (from `meta[domain]["truths"]["exact_null"]`, falling back gracefully if `meta` not supplied in isolated unit tests), AND in `_predictors_complete(predictor, cfg=None)` verify exact expected task counts per budget (`sum(counts[g] for g in ("aligned", "shift", "exact_null"))` across both domains = `45` on full design, `135` pooled) AND `len(report["predictions"]) == report["n_tasks"]`!

### 9. Close P1-5 — Paired Operating-Day Clustered Bootstrap & Explicit Partial-Overlap Errors (`run_sealed_confirmation.py`)
- In `pooled_transfer_predictor(cfg, reports)`:
  - Keep `task_clustered_bootstrap_ci95` (grouping the 3 budgets per task), AND ADD `paired_day_clustered_bootstrap_ci95` which additionally groups corresponding IEEE aligned & N-2 shift tasks sharing the same operating-day index (`day_idx` parsed from `task_id` trailing `-<int>` so e.g. `ieee300-target-9` and `ieee300-n2-9` share cluster `("ieee300", "day", 9)`) into one paired-day cluster!
  - Explicitly add `partial_overlap_errors` listing `ieee300/shift` (and `ieee57_dryrun`/`ieee300` OPF shift) false positives and false negatives with `task_id`, `budget`, `vrf`, `score`, `H`, `ridge_positive`, `baseline_positive`!

### 10. Close P1-6 & P1-7 — Replay-Block Sharding for OPF + Domain-Scoped Bank Verification (`run_sealed_confirmation.py`)
- **Domain-Scoped Bank Hashing (P1-6)**:
  - During `--stage shard`, `_checked_preparation(info, cfg, domains_needed=...)` MUST verify `prepared.json` config AND hash ONLY the domain `.npz` file(s) actually assigned to this shard (instead of every worker hashing the 200 MB KF49 bank when it only runs OPF)! During `prepare`, `reduce`, and single-process runs, hash BOTH domain banks!
- **Deterministic Replay-Block Sharding for OPF (P1-7)**:
  - Add `--opf-replay-block-size` CLI argument (default `10`, integer `>= 1`, stored in `cfg["opf_replay_block_size"]` — pure partition parameter like `num_shards`!).
  - In `plan(cfg)`:
    - Split `OPF` `aligned`, `shift`, and `near_tie` tasks into contiguous replay blocks `(OPF, group, i, r_start, r_stop)` of size `cfg["opf_replay_block_size"]` (with `r_stop = min(nr, r_start + block_size)`).
    - Keep `OPF` `exact_null` and all `KF` tasks as full-task blocks `(domain, group, i, 0, nr)` (they are fast pure NumPy or 2-arm null tasks).
    - Sort work items deterministically heaviest-first (`OPF aligned` -> `OPF shift` -> `OPF near_tie` -> `OPF exact_null` -> `KF rs` -> `KF aligned` -> `KF shift` -> `KF near_tie` -> `KF exact_null`) so round-robin `work[index::num_shards]` distributes heavy `IEEE-300` blocks evenly across all 96 cluster shards!
  - In `run_item(...)`: run ONLY replay indices `r in range(r_start, r_stop)` using the EXACT SAME per-replay seed `seed(cfg, domain, 3, GROUPS.index(group), i, B, r)` and policy tie seed `seed(cfg, domain, 5, GROUPS.index(group), i, r)` (and compute `null_verification` + `pilot_invariance` only when `r_start == 0` for `exact_null`)!
  - In `read_shard(...)` + `reduce`: validate each block's exact length `r_stop - r_start`, concatenate blocks in exact ascending `r_start` order verifying contiguous non-overlapping coverage `[0, nr)` with ZERO gaps and ZERO duplicates, and reassemble identical per-task `items[domain, group, i]` structures before reduction!
  - Add a **bit-for-bit invariance unit test** proving that running the exact same smoke confirmation with `(num_shards=1, opf_replay_block_size=100)` vs `(num_shards=5, opf_replay_block_size=1)` produces **100% identical** scalar estimates, R&S regrets, leakage diagnostics, predictor scores, and dual scorecards!

### 11. Close P2-1 — Inclusive Holm Rejection Boundary (`run_sealed_confirmation.py`)
- In `_holm(cells)`: use `rejected = adjusted <= report["alpha"]` (inclusive standard convention) and update the corresponding boundary unit test (`p_holm == 0.05` is rejected; `0.05 + 1e-9` passes)!

---

## Verification Before Finishing
1. Run FULL test suite:
   ```bash
   pytest -q ArchiveSubspaceIS/tests/
   ```
2. Run a read-only check verifying `verify_confirmation_unlock("ArchiveSubspaceIS/results/phase2_dev_v22/phase2_v22_summary.json", "ArchiveSubspaceIS/results/phase2_dev_v22/frozen_transfer_predictor_v22.json", require_live_release=False)` still returns `verified=True, v22_original_all_passed=False`.
3. Verify `run_phase2_v22_study.source_provenance()["source_code_sha"] == "1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360"`, `MetaPrior_FourPillars/` diff is empty, and ONLY the 3 whitelisted files changed (besides pre-existing `loop_active.json`/`loop_state_code.json`).
