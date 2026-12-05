# Neon Surgical Fix Contract — Round 5 (`batch_005_c1_tier1_hardening`)

You are acting as a tightly scoped surgical fixer (`workspace-write`) executing Neon's approved remediation plan for the 4 P0 and 7 P1 items identified in `workflow/03_diagnosis/batch_004_c1_ecpf_qual_probe_build/02_codex_audit.md` and accepted in `04_triage_decision.md`.

## Hard Scope & Safety Rules
1. **Allowed File Whitelist ONLY** (relative to `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate1_progressive_fidelity/`):
   - `src/benchmarks/stochastic_ops_benchmarks.py`
   - `src/optimizers/ecpf_arms.py`
   - `experiments/run_c1_qual_probe.py`
   - `experiments/dispatch_c1_cluster.py`
   - `docs/01_literature_and_theory_brief.md`
   - `tests/test_c1_wiring_and_contracts.py`
2. **Hard Prohibitions**:
   - Do NOT edit ANY file outside the 6 files above (do NOT touch `SC-OLH-KG/`, `Bidirectional_Meta_Pruner/`, `Latent_Stalactite_BO/`, `candidate2_causal_blanket/`, `workflow/ROADMAP.md`, or any git branch/commit state).
   - Do NOT alter the core scientific thesis, benchmark domains/regimes, 5-arm design, or `C_tot = 40,960 / R = 1,024 / R_test = 10,000` frozen qualification budget.
   - Do NOT contact remote SSH hosts or launch multi-seed cluster sweeps.

---

## Exact Approved Defect Fixes (`11` items)

### 1. `C1-P0-1` — Clip-Safe CRN Envelope & Exact ServiceNet Quotient Bound
- Files: `src/benchmarks/stochastic_ops_benchmarks.py`, `docs/01_literature_and_theory_brief.md`
- Fix in `StochasticServiceNetwork28D.crn_diff_bounds`:
  - Fix the algebraic quotient bound `d_util` (currently `d_load / np.maximum(cmin_a, cmin_b) + (np.minimum(load_max_a, load_max_b) / (cmin_a * cmin_b)) * d_cap`) to the exact identity:
    ```python
    d_util = np.minimum(
        d_load / cmin_a + (load_max_b / (cmin_a * cmin_b)) * d_cap,
        d_load / cmin_b + (load_max_a / (cmin_a * cmin_b)) * d_cap,
    )
    ```
- Fix in BOTH `MultiEchelonInventory30D.crn_diff_bounds` and `StochasticServiceNetwork28D.crn_diff_bounds`:
  - Because per-scenario payoff is `clip(F_raw, L_F, U_F)` and `clip` is non-decreasing and 1-Lipschitz, for any `(a, b)` with `a - b in [raw_lo, raw_hi]`, `clip(a) - clip(b)` always lies in `[min(raw_lo, 0.0), max(raw_hi, 0.0)]` intersected with `[-span, span]`.
  - If `bv == 0.0 and delta_fc == 0.0`, return `(0.0, 0.0)`.
  - Otherwise set `raw_lo = -delta_fc - bv`, `raw_hi = -delta_fc + bv`, and return:
    `lo = max(-span, min(raw_lo, 0.0) - 1e-12)`
    `hi = min(span, max(raw_hi, 0.0) + 1e-12)`
  - Verify against held-out Inventory A scenario 9679 and extreme clipped pairs across both domains that `lo <= F(x, w) - F(x_inc, w) <= hi` holds strictly everywhere and never triggers `ValueError` in `HedgedBettingOneSidedTest`.

### 2. `C1-P0-2` — Same-Stream CRN Paired Promotion Rule
- Files: `src/optimizers/ecpf_arms.py`, `docs/01_literature_and_theory_brief.md`
- In `_run_progressive_arm` (`certified_mode=True`):
  - Remove BOTH historical-mean comparisons (`float(np.mean(F_cat)) > float(f_m_list[active_inc_idx])`).
  - When `active_inc_x is not None` and `inc_r > 0` and `is_cert_feas` holds:
    - Promote if `test_win.rejects(delta_feas)` OR if `cur_r >= 256` (which also covers `cur_r >= R`) AND `float(np.mean(F_cat[:inc_r] - np.concatenate(F_inc_buf))) > 0.0`.
    - Never promote if `inc_r == 0` (when `active_inc_x is not None`) or if the same-stream paired mean is `<= 0.0`.
- Update `docs/01_literature_and_theory_brief.md` (Section 2.1 and Section 4) so the described rule matches verbatim: unconditional post-Cert-A CRN pairing up to deterministic cap `r_pair = min(cur_r, 128)`, and certified promotion when `is_cert_feas` holds and either `test_win.rejects(delta_feas)` or `cur_r >= 256` with strictly positive same-stream paired mean `mean(D_{t, 1:r_pair}) > 0`.

### 3. `C1-P0-3` — Complete Deterministic State-Machine Replay in Receipt Verification
- Files: `experiments/run_c1_qual_probe.py` (and shared helper export if helpful in `src/optimizers/ecpf_arms.py`)
- In `_reconstruct_and_verify_shard`:
  - Bind shard `alpha_feas` and `alpha_prune` strictly to `manifest["alpha_feas"]` and `manifest["alpha_prune"]` (`_is_strict_finite_num` and `abs(val - expected) <= 1e-15`).
  - Pass `alpha_feas`, `alpha_prune` into `_verify_arm_receipt`.
- In `_verify_arm_receipt`:
  - Enforce full budget accounting (`cum_reps == C_tot`, rejecting truncated partial receipts).
  - Deterministically replay EVERY arm's evaluation, fidelity schedule, incumbent pairing, Cert A/B/C stopping, promotion, `verify_records`, and `incumbent_events` directly from `X_obs` streams:
    - `Full-R-SAAS-SCBO` & `Certified-Full-R-SAAS-SCBO`: replay `rx = min(R, C_tot - cum_reps)`, `rinc = 0`, `paired_inc_idx = None`, `verify_records = []`, exact Cert C / empirical feasibility, promotion, `stop_reason`, and exact `incumbent_events`.
    - `Certified-Fixed-Low-r-Verify`: replay Phase 1 (`screen_budget = C_tot - min(DEFAULT_VERIFY_TOPK * R, C_tot // 4)`, `rx = min(DEFAULT_FIXED_R0, screen_budget - cum_reps)`, `rinc = 0`, `certified_feasible = False`, `incumbent_events` emitting `(cum_reps, None, False)` during Phase 1) AND Phase 2 (recompute the exact analytical-margin finalist ranking `ranked_pool` from Phase 1 observations, verify `len(verify_records)` and each `source_cand_idx`, `reps_audit == min(R, C_tot - cum_reps)`, `f_audit_mean`, `g_exp_audit_mean`, `bet_cert`, and exact Phase-2 `incumbent_events`).
    - `ECPF-SCBO` & `Uncertified-Progressive-SCBO`: replay the exact rung schedule (`PROGRESSIVE_RUNGS`), Cert A / Cert C / `min(cur_r, 128)` CRN pairing (or `inc_r < cur_r` for uncertified), Cert B / `test_win` / same-stream paired promotion (or naive z-tests for uncertified), verifying exact `reps_x`, `reps_inc_paired`, `paired_inc_idx`, `cum_reps_after`, `stop_reason`, `certified_feasible`, `promoted_to_incumbent`, and exact `incumbent_events` (length, `compute_reps`, `claimed_certified`, and `x` matching to `1e-12` or both `None`).
  - Any mismatch raises `ValueError` so aggregation returns `INVALID_COHORT` / CLI exit `2`.

### 4. `C1-P0-4` — Strict `ROADMAP.md` Qualification Gate Predicates
- File: `experiments/run_c1_qual_probe.py`
- Update qualification gate logic to match `workflow/ROADMAP.md` and `docs/01_literature_and_theory_brief.md` strictly:
  - **Gate 1 (`Beat Certified-Full-R-SAAS-SCBO & Full-R-SAAS-SCBO`)**: For BOTH domains and BOTH controls, strictly require `c_auc["ci95_low"] > 0.0` (NO `or c_final["ci95_low"] > 0.0` fallback!) AND `c_final["mean"] >= 0.0`.
  - **Gate 2 (`Beat Certified-Fixed-Low-r-Verify`)**: For BOTH domains, strictly require `c_fix_a["ci95_low"] > 0.0` (NO `or c_fix_f["ci95_low"] > 0.0` fallback!) AND `c_fix_f["mean"] >= 0.0`, AND `dom__safer_or_equal_feasibility` comparing **trajectory** false-certification rate (`ecpf_any_fc_mean <= fix_any_fc_mean + 1e-12 and ecpf_feas_mean >= fix_feas_mean`).
  - **Gate 3 (`Strict Safety vs Uncertified-Progressive-SCBO`)**: Use **trajectory** false-certification rate (`any_false_certification_in_trajectory`) for BOTH per-domain AND overall `ECPF-SCBO` safety (`<= alpha_f + 1e-12`), AND require `Uncertified-Progressive-SCBO` to strictly violate safety (`unc_any_fc_mean > alpha_f and ecpf_any_fc_mean < unc_any_fc_mean`, with NO objective-superiority substitution!). Record both `overall_ecpf_false_certification_rate` and `overall_ecpf_trajectory_false_certification_rate` (and per-domain `ecpf_trajectory_false_certification_rate`).
  - **Gate 4 (`Midpoint & Nominal Sanity Gate`)**: Require 95% LCB > 0 against BOTH `midpoint_0p5` AND `nominal_policy` on **all 4 cells individually** (`C1_CELLS`) AND on both pooled domains!

### 5. `C1-P1-1` — Strict Acquisition Margin & Batch-Size Parity
- Files: `src/optimizers/ecpf_arms.py`, `docs/01_literature_and_theory_brief.md`
- Unify `_analytical_cert_margins` across ALL 3 certified arms (`Certified-Full-R-SAAS-SCBO`, `Certified-Fixed-Low-r-Verify`, `ECPF-SCBO`) to use the identical nominal reference delta `hurwitz_alpha_spending_delta(1, alpha_feas)` (so identical variance inputs produce bit-for-bit identical acquisition margins; actual betting certificates keep their exact slot/audit Hurwitz `delta_t`).
- Replace arm-specific batch sizes (`1`, `4`, `_progressive_batch_size`) with ONE shared deterministic function `_shared_batch_size(n_obs)` used across all 5 arms (`1` for `n_obs < 40`, `2` for `< 96`, `4` for `< 180`, `8` for `< 320`, `16` otherwise; note `Full-R` arms stay `n_obs <= 40` -> `q=1`).
- Document transparently in `docs/01_literature_and_theory_brief.md` the shared `_shared_batch_size(n_obs)`, unified margin reference `delta_1(alpha_feas)`, pre- vs post-certification TR success rules, and Phase-2 audit-rank Hurwitz alpha spending (`1..top_k`) of `Certified-Fixed-Low-r-Verify`.

### 6. `C1-P1-2` — Truthful Alignment on GP Variance Safeguards & Training Window
- File: `docs/01_literature_and_theory_brief.md`
- Document explicitly the exact variance floor (`1e-10` in `sample_mean_and_mean_var`), standardized observation variance cap (`25.0` in `HetSAASMatern52GP.fit`), and deterministic `256`-point precision-plus-locality training window (`MAX_GP_TRAIN_POINTS = 256` when `len(X_obs) > 256`), matching `workflow/ROADMAP.md`.

### 7. `C1-P1-3` — Strict `f_infeas_floor = L_F - 1.0` & Contract-Capped Payoff Alignment
- Files: `src/benchmarks/stochastic_ops_benchmarks.py`, `docs/01_literature_and_theory_brief.md`, `tests/test_c1_wiring_and_contracts.py`
- Set `self.f_infeas_floor = float(self.F_bounds[0]) - 1.0` (`-66.0 < -65.0 = L_F`) in both `MultiEchelonInventory30D` and `StochasticServiceNetwork28D`.
- Document clearly in `docs/01_literature_and_theory_brief.md` that the operational objective is the contract-capped scenario payoff `F(x, w) = clip(F_raw(x, w), L_F, U_F) in [-65, 145]`, evaluated via unclipped empirical expectation on `R_test = 10,000` with `f_infeas_floor = L_F - 1.0 = -66.0` strictly below every attainable scenario payoff and expected objective.

### 8. `C1-P1-4` — Strict Checkpoint Validation & Clean Exit `2`
- File: `experiments/run_c1_qual_probe.py`
- In `_verify_arm_receipt`, validate every cached checkpoint dict strictly:
  - `_is_strict_int(c_got.get("compute_reps"))` and equals `c_exp["compute_reps"]`
  - `_is_strict_finite_num(c_got.get("true_feas_obj"))` and within `1e-9` of `c_exp["true_feas_obj"]`
  - `_is_strict_finite_num(c_got.get("feas_margin_over_floor"))` and within `1e-9` of `c_exp["feas_margin_over_floor"]`
  - exact boolean checks (`is`) for `claimed_certified` and `true_feasible`
  - Reject string `"nan"`, `None`, lists, dicts, or extra type mismatches via `ValueError` so CLI `aggregate` exits cleanly with code `2`.

### 9. `C1-P1-5` — Scheduled Pool Collection, Fast Reference Sanity Check & Retryable Atomic Publication
- Files: `experiments/run_c1_qual_probe.py`, `experiments/dispatch_c1_cluster.py`
- In `aggregate_c1_qual_probe`, use `evaluate_reference_sanity_gate(bench, n_sobol_probe=256, seed=BOOTSTRAP_SEED)` (eliminating 80M Sobol design-scenario recomputation while keeping all 16 reference evaluations on `R_test = 10,000` and Sobol feasibility density diagnostics).
- In `dispatch_c1_cluster.py.collect_c1`:
  - First perform a fast check (via `sched.run_on("node001", ...)`) whether `rem_summary` already exists; if not, verify `n_sh == expected_n` (exiting cleanly with error on `INCOMPLETE_COHORT`).
  - If `rem_summary` does not exist yet, run aggregation THROUGH **`scheduler.py submit`** onto the explicit `node001..node006` CPU pool (`--vram 0 --cpu 1 --ram-mb 8192 --allowed-node node001 ... --allowed-node node006 --project Paper3_Research_Program --env-spec none --skip-launch-staging --allow-no-ckpt --allow-no-resume --signature P3_C1Qual/{clean}/collect`), dispatch it (`scheduler.py dispatch --task-id <tid>`), and wait via `scheduler.py wait-for --task-id <tid> --poll 5 --timeout 1800` (with `--allow-duplicate` or unique attempt signature suffix if retried cleanly after a failure!).
  - Inside the scheduled aggregation command, write to a unique per-attempt temp file `pending="${collect_dir}/.pending_summary.$$.$(date +%s).json"` with `trap 'rm -f "$pending"' EXIT`, `chmod a-w "$pending"`, publish atomically & exclusively via POSIX **`ln "$pending" "$rem_summary"`** (eliminating BOTH stale `.collect_claimed` SIGKILL deadlocks AND `mv -T` overwrite races!), remove `$pending`, and freeze `shards_dir` + `collect_dir` (`chmod -R a-w`).
  - Finally verify `sha256sum` of `rem_summary` and `rsync` to `local_out_json` via atomic `_write_json_exclusive`.

### 10. `C1-P1-6` — Strict Atomic Exclusive Publication & Canonical 4-Root Disjointness
- Files: `experiments/run_c1_qual_probe.py`, `experiments/dispatch_c1_cluster.py`
- In `run_c1_qual_probe.py._write_json_exclusive`: remove the non-atomic `EPERM`/`EXDEV` direct-write fallback to `out_p`; ONLY use temp file + `fsync` + `os.link(tmp, out_p)` (fail closed on any `OSError`, unlinking `tmp` in `finally`).
- In `dispatch_c1_cluster.py`:
  - Add a remote canonical disjointness check (`_verify_remote_root_disjointness(sched, run_dir)`) using `realpath -m` verifying that neither `REMOTE_C1_ROOT` nor `run_dir` equals, is an ancestor of, or is a descendant of any canonical `FROZEN_REMOTE_ROOTS` path (call it during staging before creating directories!).
  - Upgrade `_frozen_roots_stat` to include full nanosecond mtime + inode (`stat -c '%Y %z %i %n'`, plus canonical `realpath -m`).

### 11. `C1-P1-7` — Balanced Seed-Block Paired Bootstrap for Pooled Domains
- File: `experiments/run_c1_qual_probe.py`
- Replace independent 30-row domain bootstrap (`boot_idx_dom`) with **paired seed-block bootstrap**:
  - For each domain `dom` and each contrast (`prim - ctrl`, `prim - midpoint_0p5`, `prim - nominal_policy`), compute the `n_seeds`-length seed-block mean contrast `0.5 * (delta_RegimeA + delta_RegimeB)` (which has the exact same pooled mean across the 30 runs!) and pass it to `_paired_bootstrap_ci(..., boot_idx_cell)`, preserving the exact `15+15` regime mix and cross-regime seed pairing in every bootstrap replicate.
  - Record `"bootstrap_scheme": "seed_block_paired_balanced_regimes"` in each `domains_summary[dom]` entry.

---

## Mandatory Verification & Regression Tests
1. Add concise, deterministic regression tests in `tests/test_c1_wiring_and_contracts.py` directly covering every single P0 and P1 above (clip-safe CRN envelope including Inventory A scenario 9679 & ServiceNet quotient edge cases; ECPF never promoting a paired-stream loser; receipt replay rejecting 12-rep stub / fabricated event at compute 0 / alpha mismatch / malformed checkpoint `"nan"` and list with CLI exit `2`; strict Gates 1–4 counterexamples; certified margin parity; `f_infeas_floor = L_F - 1.0 < L_F`; seed-block pooled bootstrap balance; atomic `_write_json_exclusive` fail-closed behavior; mocked `collect_c1` scheduled submission + `ln` publication + canonical 4-root disjointness).
2. Run inside `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate1_progressive_fidelity`:
   - `PYTHONPATH=. pytest -v -W error` (must pass 100% with 0 warnings)
   - `PYTHONPATH=. python3 -m experiments.dispatch_c1_cluster submit --run-id c1_qual_v1 --dry-run` (must exit 0)
3. Return a concise completion report listing:
   - Exact files modified (`git diff --stat` scope check)
   - Brief 1-line verification summary for each of the 11 defect IDs (`C1-P0-1..4`, `C1-P1-1..7`)
   - Exact pytest pass count & runtime.
