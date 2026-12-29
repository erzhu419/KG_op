Please respond strictly in **English**.

# Neon Surgical Harness Contract — `confirm_v1.1` Prospective Amendment, Dual Scorecard & P1 Leakage/Predictor Diagnostics

You are implementing Round 4's approved `PATH_A_CONDITIONAL_GO` release requirements (`confirm_v1.1`) for `ArchiveSubspaceIS` (`https://github.com/erzhu419/KG_op`, branch `paper8/archive-subspace-is`).

## 1. Strict File Whitelist & Zero-Touch Invariants (CRITICAL)

- **YOU MAY EDIT ONLY THESE 3 FILES**:
  1. `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`
  2. `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py`
  3. `ArchiveSubspaceIS/tests/test_confirmation_protocol.py`
- **STRICTLY FORBIDDEN TO TOUCH** (zero bytes diff):
  - Any file hashed by `run_phase2_v22_study.source_provenance()` (`scripts/run_phase2_v22_study.py`, `scripts/run_phase2_dev_study.py`, `src/archive_subspace_is/{__init__,baselines,gates_and_estimators,subspace,safety_certificates}.py`, `src/archive_subspace_is/benchmarks/{__init__,ieee_corrective_opf,kf49_nonlinear,supply_recourse}.py`) — `v2.2` `source_code_sha` MUST remain `1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360` bit-for-bit!
  - `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1.json` (SHA-256 `3173c7f2b582980a9d47524a4a7f14f4537ad743cb3d0e9402c1ea1d7f603098`)
  - `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1_1.json` (SHA-256 `21838f9ef7257299807c5097f93df7d032ad1dee6dd76bc9a75bd6c6f8df7b72`)
  - `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2_2.json`
  - `MetaPrior_FourPillars/` or any file outside `ArchiveSubspaceIS/`
  - NEVER open, parse, or touch `pglib_opf_case300_ieee.m` or Kenneth French data `>= 2011-01-01`.

Read `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1_1.json` and `ArchiveSubspaceIS/workflow/03_diagnosis/batch_004_phase2_dev_v22_and_confirm_prep/attachments/ArchiveSubspaceIS_R4_delta.md` first so every single rule matches verbatim.

---

## 2. Exact Deliverables (All 5 Round 4 Checklist Items)

### P0-1. Prospective `confirm_v1.1` Manifest Binding & Pinned `v2.2` Provenance (`confirmation_domains.py`)
1. Point `CONFIRM_MANIFEST` to `PLAN / "protocol_manifest_confirm_v1_1.json"` with exact `CONFIRM_MANIFEST_SHA256 = "21838f9ef7257299807c5097f93df7d032ad1dee6dd76bc9a75bd6c6f8df7b72"`.
2. Also pin and verify `CONFIRM_V1_0_MANIFEST = PLAN / "protocol_manifest_confirm_v1.json"` (`CONFIRM_V1_0_MANIFEST_SHA256 = "3173c7f2b582980a9d47524a4a7f14f4537ad743cb3d0e9402c1ea1d7f603098"`), keeping it unmodified.
3. Keep ONE shared canonical reservation registry across v1.0 and v1.1: `RESERVATION_REGISTRY = PLAN / ".sealed_confirmation_v1_reservation.json"`.
4. Update `_promotion_evidence(summary_path, predictor_path)` for `confirm_v1.1`:
   - Read and verify BOTH `protocol_manifest_confirm_v1_1.json` (matching `CONFIRM_MANIFEST_SHA256`) and `protocol_manifest_confirm_v1.json` (matching `CONFIRM_V1_0_MANIFEST_SHA256`).
   - Verify the three Round 4 review artifacts exist on disk inside `PROJECT / "workflow/03_diagnosis/batch_004_phase2_dev_v22_and_confirm_prep"` and match the exact SHA-256 digests pinned in `manifest["amendment_provenance"]`:
     - `05_plan_fidelity_and_integrity_audit.md` (`round4_dossier_sha256`)
     - `03_web_diagnosis.md` (`round4_web_diagnosis_sha256`)
     - `attachments/ArchiveSubspaceIS_R4_delta.md` (`round4_ruling_delta_sha256`)
   - Keep ALL existing `v2.2` integrity checks: `study.full_design(cfg)`, exact JSON equality between `summary["v2_2_promotion_scorecard"]` and `study.v2_2_promotion_scorecard(summary)`, `recomputed["primary_arm"] == _PRIMARY`, full `prepared_archives` / `provenance` / `batch` / `V22_MANIFEST_SHA256` / `input_sha256` / `release_digests.shard_sha256` / `frozen_predictor` checks.
   - Because `confirm_v1.1` explicitly preserves `v2.2`'s honest `all_passed == False` rather than forging a pass:
     - Require `recomputed["all_passed"] is False` (reject if tampered to `True` or inconsistent!).
     - Require exact cryptographic match to `manifest["amendment_provenance"]`:
       - `summary_sha == prov["v2_2_summary_sha256"]`
       - `summary["batch"] == prov["v2_2_batch_id"]`
       - `provenance["source_code_sha"] == prov["v2_2_source_code_sha"]`
       - `predictor_sha == prov["frozen_predictor_v22_sha256"]`
     - Return `model, evidence` where `evidence` includes `v22_summary_sha256`, `frozen_predictor_sha256`, `confirm_v1_0_manifest_sha256`, `round4_ruling_delta_sha256`, and `v22_original_all_passed: False`.
   - Maintain a clean helper or module constant for the amendment provenance check so synthetic unit tests can test failure modes cleanly via monkeypatch while **also** testing (without monkeypatch!) that any unpinned/altered `v2.2` summary, altered predictor, or altered Round 4 ruling file raises `PermissionError`.

### P0-2. Disjoint Rehearsal Random Streams vs Live Confirmation Seeds (`confirmation_domains.py` + `run_sealed_confirmation.py`)
1. Read BOTH `confirmation_seeds` (`{suite_seed: 202901, stream_seed: 20290101, bootstrap_seed: 20290102}`) and `rehearsal_seeds` (`{suite_seed: 20290199, stream_seed: 2029019901, bootstrap_seed: 2029019902}`) from `protocol_manifest_confirm_v1_1.json` and assert they match `LIVE_SEEDS` / `REHEARSAL_SEEDS` and are strictly disjoint (`set(LIVE_SEEDS.values()).isdisjoint(REHEARSAL_SEEDS.values())`).
2. In `run_sealed_confirmation.py`:
   - `configuration(...)` validates `manifest["protocol_version"] == "confirm_v1.1"`, `manifest["confirmation_seeds"] == LIVE_SEEDS`, `manifest["rehearsal_seeds"] == REHEARSAL_SEEDS`, and `frozen["cv_clip_bounds"] == [0.0, 0.01]`.
   - Set `active_seeds = REHEARSAL_SEEDS if args.dry_run_dev else LIVE_SEEDS` and store `seeds=active_seeds` in `cfg`.
   - Thread `cfg["seeds"]` into `make_panels(...)` (`seed=cfg["seeds"]["suite_seed"]`) and `seed(cfg, domain, *indices, bootstrap=False)` (`root = cfg["seeds"]["bootstrap_seed" if bootstrap else "stream_seed"]`) so rehearsal runs use strictly disjoint streams while live runs preserve the exact registered `202901 / 20290101 / 20290102` streams!
3. Update `rehearsal_eligible(summary, manifest=...)` in `confirmation_domains.py`:
   - Require `cfg["protocol_version"] == "confirm_v1.1"`, `summary["protocol_version"] == "confirm_v1.1"`, `cfg["seeds"] == spec["rehearsal_seeds"]`, `cfg["seeds"] != spec["confirmation_seeds"]`.
   - Keep all existing rehearsal asset/window/replay/predictor checks (`case57` SHA-256, real `KF49` SHA-256, `1999-01-01..2010-12-31`, `8/16/16` replays, `smoke is False`, `use_kf49_fixture is False`, `rehearsal is True`, non-null predictor + digest).
   - Require ALL `rehearsal_checks` to be `True`: `complete_panels`, `replay_bracket`, `exact_controls`, `predictor_applied`, `mean_weight_identity`, `ieee_leakage_diagnostics`, `dual_scorecards_present`.
   - Require `set(summary["confirm_v1_1_scorecard"]["endpoints"]) == {"C1", "C2", "C3", "C4", "C5"}`, `set(summary["confirm_v1_0_original_scorecard"]["endpoints"]) == {"C1", "C2", "C3", "C4", "C5"}`, and `summary["endpoints"] == summary["confirm_v1_1_scorecard"]["endpoints"]`.
4. Update `_live_evidence(...)` and `_binding(...)`:
   - Live evidence binds `seeds=manifest["confirmation_seeds"]`, `rehearsal_seeds=manifest["rehearsal_seeds"]`, `confirm_manifest_sha256=CONFIRM_MANIFEST_SHA256`, `confirm_v1_0_manifest_sha256=CONFIRM_V1_0_MANIFEST_SHA256`, `round4_ruling_delta_sha256`, `v22_summary_sha256`, `frozen_predictor_sha256`, `dry_run_summary_sha256`, and `code_sha`.

### P0-3. Exact `confirm_v1.1` Binding Endpoints & Parallel Unamended `confirm_v1.0` Scorecard (`run_sealed_confirmation.py`)
Compute BOTH scorecards deterministically from the **identical immutable confirmation outputs**:

1. **`C1` (Integrity)**:
   - For all 6 `(domain, budget)` aligned cells, keep exact `z = {p_raw, p_cv, target_zero_mass}`, `replay_violations` of $L \le U + 10^{-10}\max(1, |L|, |U|)$, and 8-block `z_L <= 2.0, z_U >= -2.0`.
   - Add per-replay nonnegative-loss weight identity check on all `gamma == 0` aligned tasks (`max_abs_err = max(|p_raw + target_frac_zero_is - mean_weight|)` across all replays, required `<= 1e-10`), plus report `mean_weight_mean`, `mean_weight_drift = mean_weight_mean - 1.0`, `mean_weight_z = _z(mean_weight_arr, np.ones(n_tasks), np.zeros(n_tasks))`.
   - **`confirm_v1.1` `C1` rule**:
     - Collect all `18` `z` values (`6 cells × {p_raw, p_cv, target_zero_mass}`). Fail closed if any is `None` or non-finite or `len != 18`.
     - Compute exact two-sided normal p-values `p_i = float(2.0 * norm.sf(abs(z_i)))`.
     - Apply step-down Holm–Bonferroni at familywise `alpha = 0.05`: sort by ascending `p_i`; for rank `k = 0..17`, `p_holm_sorted[k] = min(1.0, max_{j<=k} (18 - j) * p_sorted[j])`; map back to each `(cell, metric)` key. Require **zero rejections** (`all(p_holm >= 0.05)` — note first cutoff `0.05/18` corresponds to `|z| ~= 2.991316`).
     - Also require `0` replay RU violations, every cell's `z_L is not None and z_U is not None and z_L <= 2.0 and z_U >= -2.0`, and `weight_identity_passed` (`max_abs_err <= 1e-10` on `gamma == 0` tasks).
     - Record `holm = dict(alpha=0.05, n_tests=18, min_raw_p=..., min_holm_p=..., n_rejected=..., passed=..., tests={...})`.
   - **`confirm_v1.0` `C1` rule**: original unadjusted `|z| <= 2.58` on all 18 tests + `0` RU violations + `z_L <= 2.0, z_U >= -2.0`.

2. **`C2` (Aligned CVaR at `B=256`)**:
   - Preserve exact paired bootstrap `LCL95` (`_lcl` on taskwise primary-to-comparator MSE ratios).
   - **`confirm_v1.1` `C2` rule**: require ALL 5 `LCL95 > 1.0` (`ieee300/crude_mc`, `ieee300/archive_projected_ce_is`, `kf49_2018_2025/crude_mc`, `kf49_2018_2025/archive_projected_ce_is`, `equal_weight/as_dis_sym0_nopilot`) AND `opf_vs_omc["cvar_99"] >= 2.0`! Also store `opf_vs_omc["p_cv"]` and `secondary_opf_p_cv_vs_omc_ge_2 = (opf_vs_omc["p_cv"] is not None and opf_vs_omc["p_cv"] >= 2.0)` explicitly!
   - **`confirm_v1.0` `C2` rule**: additionally requires `opf_vs_omc["p_cv"] >= 2.0`.

3. **`C3` (Rotation at `B=256`)**: Identical in `confirm_v1.1` and `confirm_v1.0` (all 6 matched-axis harmonic VRF checks `>= 2.0`).

4. **`C4` (Decisions at `B=256`)**: Identical in `confirm_v1.1` and `confirm_v1.0` (IEEE paired 95% regret CI upper `< 0` vs `crude_mc` & `omc_structural_trigger_is`; KF49 48-task relative 15% TOST `upper_plus < 0` & `upper_minus < 0`; `omc_kf49_pair_intersection` reported prominently).

5. **`C5` (Exact-Null Controls, Empirical Shifts & Frozen Predictors)**:
   - Keep ALL 18 exact-null cells and every original control identical in both `confirm_v1.1` and `confirm_v1.0`.
   - Keep the exact 20,000-bootstrap unified shift conjunction for every `(domain, budget, metric)` cell (`18` metric-budget cells across `6` domain-budget shift objects), AND inside each `shift_result` metric object also store `task_ratios` (`{task_id: {focused_G_C_sqrt: ..., rot_static_dis_nopilot: ..., as_dis_sym0_nopilot: ...}}`) so every task-level shift ratio and worst day is preserved!
   - **`confirm_v1.1` `C5` rule**:
     - Require ALL 18 exact-null cells to pass,
     - Require ALL **12 prespecified binding shift cells** to pass: all 9 `kf49_2018_2025` cells (`128/256/512 × {p_raw, p_cv, cvar_99}`) PLUS all 3 `ieee300` `cvar_99` cells (`128/256/512 × cvar_99`),
     - Publish all **6 `ieee300` `p_raw`/`p_cv` shift cells** explicitly under `secondary_opf_prob_shift` with their original `passed` flags, `x`, `u95_g`, `u975_*`, `task_ratios`, and `worst_task` / `worst_ratio`,
     - Require complete zero-shot evaluation of BOTH frozen predictors (`ridge` AND `H >= h_min`) across all 3 budgets with `evaluated is True`, `refit is False`, and `n_undefined == 0`.
   - **`confirm_v1.0` `C5` rule**: requires ALL 18 exact-null cells + ALL 18/18 shift metric-budget cells (including the 6 `ieee300` `p_raw`/`p_cv` cells) + zero-shot predictors.

6. **Top-Level Dual Scorecard Serialization**:
   - Store in `confirmation_summary.json`:
     - `protocol_version`: `"confirm_v1.1"`
     - `endpoints`: `v11_endpoints` (binding)
     - `confirm_v1_1_scorecard`: `dict(protocol_version="confirm_v1.1", binding=True, all_passed=all(e["passed"] for e in v11_endpoints.values()), endpoints=v11_endpoints)`
     - `confirm_v1_0_original_scorecard`: `dict(protocol_version="confirm_v1.0", binding=False, all_passed=all(e["passed"] for e in v10_endpoints.values()), endpoints=v10_endpoints)`
     - `all_passed`: `not cfg["dry_run_dev"] and confirm_v1_1_scorecard["all_passed"]`

### P1-1. Actual Pilot-Conditioned Likelihood-Ratio Leakage & Task-Level Breakdown (ZERO Extra Simulator Calls)
1. In `oracle(...)` inside `run_sealed_confirmation.py`:
   - Always record `eta_99=float(eta)` in `truth` for oracle tasks.
   - For `domain == OPF` and `group in ("aligned", "shift")`: store compact hit-only arrays in `arrays`:
     - `arrays[key + "_hit_Y"] = (Z[loss > task.gamma] @ U).astype(np.float64)`
     - `arrays[key + "_hit_loss"] = loss[loss > task.gamma].astype(np.float64)`
     (Compact! Only hits, never storing the full `Z` matrix!)
2. Add a self-contained `_replay_confirmation(...)` helper inside `run_sealed_confirmation.py` (do NOT edit `run_phase2_dev_study.py`!) that mirrors `dev.replay(...)` with identical RNG consumption and call accounting while ALSO recording:
   - `mean_weight` (per replay, `float(W.mean())`) for every arm;
   - For `arm == PRIMARY` on `domain == OPF` and `group in ("aligned", "shift")`: compact per-replay pilot metadata: `proposal_weights` (list of floats, empty list if abstained), `alpha_eff` (float), `pilot_H` (int), `pilot_hp` (list of ints), `pilot_hm` (list of ints).
   - Validate these extra fields cleanly in `read_shard(...)` (strict finite checks, exact length `nr`).
3. During `reduce_results(...)`:
   - Compute `ieee_leakage_diagnostics` for EVERY `ieee300` `aligned` and `shift` task at every budget (`128, 256, 512`) using **ZERO extra simulator calls** (reusing saved `hit_Y`, `hit_loss`, `eta_99`, fitted `(U, modes, weights)`, and the recorded per-replay `(abstained, proposal_weights, alpha_eff)` + `gates._centers`, `gates._scale`, `gates._log_tilt_ratio`, `gates._defensive_weights`):
     - Compute `W` matrix of shape `(nr, n_hits)` across all `nr` pilot histories (`W[r] = 1.0` if abstained, else `gates._defensive_weights(log_r, alpha_eff)` with `log_r = gates._log_tilt_ratio(hit_Y, centers, pi, scale)`).
     - Record exact quantities matching `ArchiveSubspaceIS_R4_probe.py`: `n_oracle`, `n_hits`, `p_oracle`, `eta_99`, `abstention_rate`, `m = E[W|E]`, `raw_plugin = (B/(B-n0)) * (m - p) / (1 - p)` (when `0 < p < 1`), `low_frac` (`||Y|| < 2`), `W_low`, `share_low`, `frac_W_gt_9`, `frac_W_gt_9_low`, `share_small` (`0 < L <= eta_99`), `hinge_second_moment_ratio = mean(W @ hinge2) / sum(hinge2)` (where `hinge2 = max(hit_loss - eta_99, 0)^2`, `None` if `sum(hinge2)==0`), `eps_grid = [0.001, 0.01, 0.05, 0.1, 0.25]`, `delta_eps`, `empirical_mse_ratio_vs_mc` (`p_raw`, `p_cv`, `cvar_99`), and `empirical_vrf_vs_mc` (`p_raw`, `p_cv`, `cvar_99`). Handle `n_hits == 0` or `k == 0` gracefully without division-by-zero or NaN JSON errors!
   - Also store `aligned_task_breakdown` (`{domain: {str(B): {task_id: {p_raw_vrf, p_cv_vrf, cvar_99_vrf, p_raw_mse_ratio, p_cv_mse_ratio, cvar_99_mse_ratio, abstention_rate}}}}`) and `worst_tasks` summaries so every adverse task is recorded cleanly.

### P1-2. Rich Zero-Shot Transfer Predictor Breakdown (`run_sealed_confirmation.py`)
1. Enhance `transfer_predictor(...)` (preserving all existing top-level keys `evaluated, refit, threshold, predictions, excluding_exact_null, n_tasks, n_undefined, accuracy, baseline_accuracy, auc, baseline_auc`) to add:
   - `label_target = "cvar_99_vrf_gt_1_replays_1_to_R_minus_1"` and `label_scope_note = "CVaR_99 transfer benefit only; does not certify probability safety."`
   - Confusion counts (`tp, fp, tn, fn`, `precision`, `recall`, `balanced_accuracy`) for BOTH `ridge` (`frozen_transfer_predictor_v22`) and `baseline` (`H >= h_min`, noting `baseline_auc == baseline_balanced_accuracy` for a binary rule when both classes exist).
   - Breakdowns `by_domain`, `by_group`, and `by_domain_and_group` (e.g., `ieee300/shift`, `kf49_2018_2025/shift`, etc., explicitly exposing partial-overlap errors!).
2. Add a `"pooled"` entry alongside `"128"`, `"256"`, `"512"` inside `C5["transfer_predictor"]` pooling all task-budget observations across the 3 budgets, with identical confusion counts / breakdowns PLUS **task-clustered bootstrap 95% CIs** (`task_clustered_bootstrap_ci95`: resample unique `(domain, group, task_id)` clusters with replacement, keeping all 3 budgets of a sampled task together, `cfg["aligned_bootstraps"]` draws, deterministic seed from `seed(cfg, OPF, 9, bootstrap=True)`) for both `ridge` and `baseline` accuracy & AUC! (Note: ensure `C5` predictor completeness check checks budgets `("128", "256", "512")` cleanly.)

---

## 3. Comprehensive Unit Tests (`tests/test_confirmation_protocol.py`)

Update and expand `tests/test_confirmation_protocol.py` (keeping all existing security/physics/custody/reservation tests intact and passing!) to explicitly cover:
1. `confirm_v1.1` manifest SHA-256 verification, unmodified `confirm_v1.0` manifest verification, and Round 4 ruling SHA-256 verification — including a **non-monkeypatched** test proving an unpinned/altered `v2.2` summary or altered Round 4 ruling raises `PermissionError`!
2. Verification that `v2.2` `all_passed == False` is strictly preserved (tampering `all_passed` to `True` fails with `PermissionError` under `confirm_v1.1`).
3. Disjoint `rehearsal_seeds` vs `confirmation_seeds`: verifying `--rehearsal` uses `REHEARSAL_SEEDS`, `--execute-sealed` binds `LIVE_SEEDS`, and `rehearsal_eligible` rejects mismatched seeds.
4. Dual scorecard serialization on **BOTH pass and fail paths**:
   - Case A: `confirm_v1.1` PASSES while `confirm_v1.0` FAILS (e.g. `C1` unadjusted `|z| = 2.70` passes Holm `2.9913` but fails `2.58`; `C2` IEEE `p_cv` vs OMC `= 1.7 < 2.0` while `cvar_99 >= 2.0`; `C5` IEEE `p_raw/p_cv` shift fails while all 9 KF49 + 3 IEEE `cvar_99` shift cells pass).
   - Case B: `confirm_v1.1` FAILS (e.g. Holm rejection `|z| = 3.2`, or `ieee300/archive_projected_ce_is` `LCL95 = 0.95 <= 1.0`, or missing `C1` z-statistic, or KF49 shift failure, or IEEE `cvar_99` shift failure).
5. `C1` nonnegative-loss `p_raw + target_frac_zero_is == mean_weight` identity check (both passing and failing on drift).
6. P1 `ieee_leakage_diagnostics` end-to-end verification in a smoke run: verifying zero NaN/inf JSON errors, finite `m`, `raw_plugin`, `W_low`, `share_small`, `hinge_second_moment_ratio`, `delta_eps`, and exact numerical consistency against direct manual calculation from `hit_Y`, `hit_loss`, and `proposal_weights`!
7. P1 `transfer_predictor` breakdown & `pooled` task-clustered bootstrap CI verification (all subgroups present, `refit is False`, `n_undefined == 0` when defined).
8. Verification that `run_phase2_v22_study.source_provenance()["source_code_sha"] == "1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360"` remains bit-for-bit unchanged!

## 4. Verification Before Finishing

Run the FULL test suite in `ArchiveSubspaceIS/`:
```bash
pytest -q ArchiveSubspaceIS/tests/
```
AND verify `git diff --name-only` contains ONLY the 3 whitelisted files, `v2.2` `source_code_sha` is unchanged (`1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360`), and `MetaPrior_FourPillars/` has 0 diff.
Report exact test counts, file diffs, and every edge case verified.
