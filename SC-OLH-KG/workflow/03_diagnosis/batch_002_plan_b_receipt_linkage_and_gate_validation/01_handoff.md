# Code Hub Round 2 — Pre-Confirmation Closure Handoff for ChatGPT Web 6 Pro Max

- **Project**: `SC-OLH-KG` — *Operations Research* (INFORMS Simulation Area) Plan B Pre-Confirmation Audit
- **GitHub Pushed Branch / Frozen Commit**: `auto/sc-olh-kg-plan-b` @ `7d4cc284168b2551e7d3bd4bb88bcadbb224b5ea`
  - Repo URL: `https://github.com/erzhu419/KG_op/tree/7d4cc284168b2551e7d3bd4bb88bcadbb224b5ea`
  - Cumulative diff from Round 1 (`deb83c54..7d4cc284`): ONLY `scripts/run_plan_b_fair_single_slot.py`, `scripts/run_plan_b_facsize_diagnostics.py`, `SC-OLH-KG/workflow/03_diagnosis/plan_b_latent_nei_forensics.md`, and `05_nfs_sealed_selftest_receipt.txt`. Zero changes to `SC-OLH-KG/v2_or` or any archived `paper_artifacts/*`.
- **Tier-1 Codex (`gpt-6.2-sol ultra`, `read-only`) Verdict on `7d4cc284168b2551e7d3bd4bb88bcadbb224b5ea`**: **`P0_COUNT: 0, P1_COUNT: 0, P2_COUNT: 0, OVERALL_AUDIT_VERDICT: PASS`**
- **Sealed Cluster Execution Snapshot (`node002`, untouched)**: `SC-OLH-KG/v2_or` SHA-256 = `fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b`

---

## 1. Exact Closure of Every Round-1 Finding from ChatGPT 6 Pro Max (Plus Additional Codex Hardening)

| Round-1 Item | Status | Exact Implementation & Verification in `7d4cc284168b2551e7d3bd4bb88bcadbb224b5ea` |
| :--- | :---: | :--- |
| **`P0-1`: B1 upstream SHA-256 receipt linkage across B1a & B1b (barrier, cache reuse, reducer, TOCTOU)** | **CLOSED** | `scripts/run_plan_b_fair_single_slot.py` (`SHA256 b12390919ab0fe04202349ce19940a7a12416d9f5a14e8310c4156008a97c6e1`, 151,037 B):<br>• Added single-read `_read_json_with_sha` / `_read_cell_with_sha` so parsed dict and SHA-256 always come from the exact same `read_bytes()` call (eliminating mid-verify/mid-audit TOCTOU).<br>• Recorded `search_receipt_sha256` in `b1a_verify`, `b1a_audit`, `b1b_verify`, and `b1b_audit`, plus `verify_receipt_sha256` in `b1a_audit` and `b1b_audit`.<br>• Unified `check_barrier(stage)` onto `_load_validated_chain(_stage_chain(stage))`: validates every ancestor bottom-to-top into one in-memory `cache`, derives `prereq_complete_sha` strictly from validated in-memory `seal` JSON bytes (zero disk reread of marker), re-checks all ancestor content-hash snapshots at chain end, and passes the validated `(doc, sha)` entries directly into `run_b1a_verify_cell`, `run_b1a_audit_cell`, `run_b1b_verify_cell`, `run_b1b_audit_cell`, `run_worker_item` (both cache reuse and post-execution check), and `reduce_all` (zero file reopens after validation).<br>• Also enforces shared-stream consistency when `same_nominee_253_and_260=True` (identical `coupled_violation_positions260` and `sample_mean_112` across `K=253` and `K=260`) and matches historical campaign descriptor `manifest_sha256` (`249842ac...` DES, `5e08ec24...` OPSD) verified live across **all 172/172** real archived `sv_*.json` files on `node002`. |
| **`P0-2`: B2 complete `gated_verifier_v2.py:527-554` verification path + Stage 2 full `stage1_receipt_sha256` linkage** | **CLOSED** | `scripts/run_plan_b_facsize_diagnostics.py` (`SHA256 386d5b8b4a57becbabb514712c5a1b3868f5dfe531cce263c85988f16ddaa6e4`, 110,748 B):<br>• `_validate_run` replays the exact incumbent-guard (`roles[1] in {"empirical_feasible_incumbent", "safe_initial_incumbent"}`) & sequential stopping automaton from `gated_verifier_v2.py:527-554`, plus exact slot budgets `(112, 128, 140)`, exact `delta_allocated` (`(0.05,)`, `(0.03125, 0.01875)`, `(0.025, 0.015, 0.010)`), exact `exact_binomial_critical_k`, exact `observed_violation_rate`, and dual-pass `sample_mean_obj` winner (ties to Slot 0). Independently fuzz-tested by Codex across **724** valid reference cases and **2,896** corrupted certificate variants (100% pass/reject parity).<br>• Added single-read `_read_receipt_with_sha` / `_validate_full_stage_with_shas`; every Stage 2 receipt records `"stage1_receipt_sha256": s1_sha` from the exact validated Stage 1 bytes, aborts pre-write if Stage 1 changes during Stage 2 audit, and enforces `stage1_receipt_sha256` across cache reuse, `_validate_full_stage_with_shas`, `_validate_stage2_source`, and `reduce_all`.<br>• Also validates Stage 2 probability bounds `[0, 1]`, abstention/certified semantics, exact Clopper–Pearson `safety_audit_class` across all 2,001 representable `k/2000` risks, exact policy-reuse `audit_calls_used`, and exact effective-vector cross-arm metric parity (`np.array_equal` after within-arm `atol=1e-10` reuse rules). |
| **`P1-1`: Zero-SE paired t-test bug (`p=1.0` for constant nonzero diffs)** | **CLOSED** | Fixed in BOTH `_paired_vec_stats` (`run_plan_b_fair_single_slot.py:1637`) and `_paired_stats` (`run_plan_b_facsize_diagnostics.py:1228`): when `se <= 1e-15`, return `p = 0.0` if `abs(mean) > 1e-15`, and `p = 1.0` only if `abs(mean) <= 1e-15`. Unit-tested for positive, negative, zero, and threshold-adjacent vectors. |
| **`P2-1`: B1a docstring wording (`bit-for-bit` vs `archive-checked`)** | **CLOSED** | Updated `run_plan_b_fair_single_slot.py` module docstring, `_assert_eval_records_match_mechanism`, and `selftest` docstring to state `"archive-checked deterministic reconstruction of primary nominee, shortlist, and sufficient statistics"`. |
| **`P2-2`: `Latent NEI` forensics outer Sobol fantasy count** | **CLOSED** | Updated `SC-OLH-KG/workflow/03_diagnosis/plan_b_latent_nei_forensics.md:26` from `32` to **`16` antithetic outer Sobol fantasies** (`2 * 2^3 = 16`, `_ECKG_OUTER_32` in `verification_kg.py:76-94`) $\times$ `128` inner draws. |

---

## 2. Independent Verification Evidence

### A. Live Sealed `node002` NFS Selftest Receipt (`05_nfs_sealed_selftest_receipt.txt`)
- Remote NFS scripts match local Git `HEAD` (`7d4cc284`) byte-for-byte:
  - `b12390919ab0fe04202349ce19940a7a12416d9f5a14e8310c4156008a97c6e1  scripts/run_plan_b_fair_single_slot.py`
  - `386d5b8b4a57becbabb514712c5a1b3868f5dfe531cce263c85988f16ddaa6e4  scripts/run_plan_b_facsize_diagnostics.py`
- Untouched sealed `SC-OLH-KG/v2_or` digest verified on `node002`: `fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b`.
- `B1 selftest` PASSED on `node002` (including live `_load_sv_receipt` provenance check on all **172/172** real archived `sv_*.json` files across DES + OPSD, all 5 nomination branches, TOCTOU swap, 344-cell upstream mutation, shared-stream invariant, zero-SE t-test, path containment, SHA enforcement).
- `B2 selftest` PASSED on `node002` (including 48/48 `FACSIZE-Ext` fingerprints, `verifier_cascade_guard_and_stopping_checked=true`, `stage2_full_stage1_sha_linkage_checked=true`, `stage2_audit_semantics_and_toctou_checked=true`, `zero_se_paired_stats_checked=true`).

### B. Tier-1 Codex (`gpt-6.2-sol ultra`, `read-only`) Final Audit Verdict (`02_codex_audit.md`)
- Audited `7d4cc284168b2551e7d3bd4bb88bcadbb224b5ea` directly against local worktree + sealed `fe8df9098424...` staging copy + `05_nfs_sealed_selftest_receipt.txt`.
- Confirmed closure of all counterexamples (including 344-cell marker-swap race, 724 valid + 2,896 corrupted gate-replay variants, all 2,001 Clopper-Pearson safety classes, 48-cell near-equal `8e-11` non-anchor primaries, mid-audit Stage 1 swap, shared-stream impossible counts, and 172/172 historical manifest hashes).
- Exact Codex verdict: **`P0_COUNT: 0`, `P1_COUNT: 0`, `P2_COUNT: 0`, `OVERALL_AUDIT_VERDICT: PASS`**.

---

## 3. Cluster Execution Plan Ready on `node001–node006` (`scheduleurm`, `vram=0`, `OMP/MKL/OpenBLAS=1`)
Once you sign off (`approve_cluster_launch: yes`), we will execute strictly stage-by-stage with hard inter-stage barriers against sealed `fe8df9098424...` on ~330 free physical CPU cores across `node002–node006`:
1. **Wave 1 (`truth_used=False`, parallel)**: `B1a b1a_search` (172) + `B1b b1b_search` (344) + `B2 stage1` (48) -> barrier.
2. **Wave 2 (`truth_used=False` for B1; `truth_used=True` post-barrier for B2)**: `B1a b1a_verify` (172) + `B1b b1b_verify` (344) + `B2 stage2` (48) -> barrier.
3. **Wave 3 (`truth_used=True`, post-verify barrier)**: `B1a b1a_audit` (172) + `B1b b1b_audit` (344) + `B2 reduce` (1) -> barrier.
4. **Wave 4**: `B1 reduce` (1) -> pull ONLY compact `summary.json` and paired/ledger CSVs back locally (raw `stages/` stay on NFS).

## 4. Requested Sign-Off Questions
1. Do you confirm that `P0-1`, `P0-2`, `P1-1`, `P2-1`, and `P2-2` from Round 1 are cleanly closed on commit `7d4cc284168b2551e7d3bd4bb88bcadbb224b5ea` with zero new `P0`/`P1` regressions?
2. Are we cleared to launch the Plan B cluster confirmation run on `node001–node006`?

Please conclude with explicit structured fields:
- `P0_COUNT: <N>`, `P1_COUNT: <M>`, `P2_COUNT: <K>`
- `approve_cluster_launch`: `yes` / `no`
- `disagreement_status`: `aligned` / `minor` / `ping_pong`
- `new_direction_proposed`: `yes` / `no`
- `goal_achieved`: `no` (pre-experiment milestone; empirical run next)
- `verdict`: `milestone_passed` | `needs_fix`
