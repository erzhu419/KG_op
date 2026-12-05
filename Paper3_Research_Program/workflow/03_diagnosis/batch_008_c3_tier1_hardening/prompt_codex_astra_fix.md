# Neon Surgical Fix Contract — Round 8 (`batch_008_c3_tier1_hardening`, `Codex gpt-6.2-astra @ ultra`)

You are acting as a tightly scoped surgical fixer (`workspace-write`) executing Neon's approved remediation plan for the 4 P0 and 4 P1 items from `workflow/03_diagnosis/batch_007_c3_streaming_recert_build/02_codex_audit.md` and `04_triage_decision.md`.

## Hard Scope & Safety Rules
1. **Allowed File Whitelist ONLY** (relative to `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/`):
   - `src/benchmarks/nonstationary_ops_benchmarks.py`
   - `src/models/betting_edetector.py`
   - `src/optimizers/sr_swo_arms.py`
   - `experiments/run_c3_qual_probe.py`
   - `experiments/dispatch_c3_cluster.py`
   - `docs/01_literature_and_theory_brief.md`
   - `tests/test_c3_wiring_and_contracts.py`
2. **Hard Prohibitions**:
   - Do NOT edit ANY file outside the 7 files above (do NOT touch `SC-OLH-KG/`, `Bidirectional_Meta_Pruner/`, `Latent_Stalactite_BO/`, `candidate2_causal_blanket/`, `candidate1_progressive_fidelity/`, `workflow/ROADMAP.md`, external `scheduleurm/` files, or git branch/commit state).
   - Do NOT contact remote SSH hosts or launch multi-seed cluster sweeps.

---

## Exact Approved Defect Fixes (`8` items)

### 1. `C3-P0-1` — Full Proposal-Provenance Verification in Replay
- Files: `src/optimizers/sr_swo_arms.py`, `experiments/run_c3_qual_probe.py`
- Upgrade `replay_c3_arm` (and pass `n_cand` from manifest into `_verify_arm_receipt` -> `replay_c3_arm`) so that for EVERY triggered episode, replay deterministically regenerates the exact optimizer proposals (`X_seed` AND every sequential `SAASMatern52GP` Thompson Sampling proposal `X_pool[pick]` using the exact same `_make_acq_rng`, `_generate_episode_candidate_pool`, `_concentrated_cheap_boundary_points`, `SAASMatern52GP`, `sample_gp_joint`, and `_analytical_cert_margins`) and verifies that `X_sim_obs` matches the regenerated episode proposals to `atol=1e-11, rtol=0.0`!
- Any injected, swapped, or altered proposal row (including the `0.5 * x_init` counterexample on `Periodic` at `B_sim=12, R_eval=1`) MUST raise `ValueError` and fail closed!

### 2. `C3-P0-2` — Pre-Optimization Gate 4 Barrier + Strict `R_pop=200,000` + Per-Regime Static Verification (`+ C3-P1-3` Familywise Hoeffding Radius)
- Files: `src/benchmarks/nonstationary_ops_benchmarks.py`, `experiments/run_c3_qual_probe.py`, `experiments/dispatch_c3_cluster.py`
- In `nonstationary_ops_benchmarks.py`:
  - Upgrade `verify_c3_population_regime_separation` so its Hoeffding radius uses a **Bonferroni simultaneous familywise level** (`alpha_per_bound = 0.001 / total_checked_bounds`, guaranteeing simultaneous familywise coverage `>= 99.9%` across ALL checked constraints and regimes — explicitly report `hoeffding_familywise_alpha`, `n_simultaneous_bounds`, and `hoeffding_per_bound_alpha`!).
  - Require EVERY static reference policy (`x_init_deployed`, `midpoint_0p5`, `corner_0p2`, `corner_0p8`, `nominal_policy`, `convex_2A_2B_split`) to have simultaneous Hoeffding LCB `> +0.05` on **`Regime2A_PrimaryBreach` itself** (directly population-certifying `DriftA`, which never visits `Regime2B`!), AND verify `x_init_deployed`, `witness_2A`, `convex_2A_2B_split` have simultaneous Hoeffding LCB `> +0.05` on `Regime2B_SecondaryBreach`!
  - Verify `verify_c3_population_regime_separation(R_pop=200_000)` passes `all_gates_pass == True` (`failures == []`) for BOTH domains (`MultiEchelonInventory30D_Drift`, `StochasticServiceNetwork28D_Drift`) with the simultaneous familywise radius!
- In `dispatch_c3_cluster.py submit`:
  - BEFORE staging/submitting live optimization jobs (when `not dry_run`), execute `verify_c3_population_regime_separation(R_pop=DEFAULT_R_POP)` on both domains and fail closed (`RuntimeError`) if `not all_gates_pass`, making Gate 4 a true pre-optimization barrier!
- In `run_c3_qual_probe.py`:
  - Disallow overriding `--r-pop` away from `DEFAULT_R_POP = 200_000` when `allow_custom_cohort=False` (return `INVALID_COHORT` / CLI exit `2` if `r_pop != DEFAULT_R_POP` in frozen qualification mode!).

### 3. `C3-P0-3` — Eliminate Stale SR Alarm Latch & Require Actionable Post-Onset Detection for Delay
- Files: `src/models/betting_edetector.py`, `src/optimizers/sr_swo_arms.py`, `docs/01_literature_and_theory_brief.md`
- In `MixtureSRBettingEDetector.update_epoch`:
  - Track `crossed_this_epoch = False` freshly per epoch (do NOT latch `self.triggered = True` across future epochs when no crossing occurs!).
  - If `self._sr_stat >= self.arl_threshold` occurs during the epoch, set `crossed_this_epoch = True`, record `sr_stat_epoch_max`, AND reset the internal SR tracks cleanly (keeping `self._sr_stat` ready for fresh post-crossing monitoring even if budget is exhausted!). Thus feeding 48 negative observations in a subsequent epoch reports `triggered = False`!
- In `score_campaign_on_ground_truth` (`sr_swo_arms.py`):
  - Compute `first_breach_detection_delay_epochs` strictly as the delay from `first_breach_onset` to the **first post-onset epoch `k >= first_breach_onset` (`k < K`) where BOTH `rec["triggered"] == True` AND `rec["episode_ran"] == True`** (an actionable trigger that actually invokes certified re-optimization; if never triggered with budget remaining, set delay to `K - first_breach_onset + 1`!). Thus `B_sim = 0` or exhausted-budget stale flags can NEVER earn `delay = 0`!

### 4. `C3-P0-4` — Fail-Closed Manifest & Strict JSON Validation on `SUMMARY_EXISTS` in `collect_c3`
- File: `experiments/dispatch_c3_cluster.py`
- In `collect_c3`:
  - Fetch the remote manifest bytes (or verify against the expected approved run manifest built/checked from `paths["manifest_file"]`) AND parse the pulled summary bytes with `_load_strict_json_object` (rejecting truncated `{`, duplicate keys, NaN/Inf, non-dict).
  - Verify BEFORE `_write_json_exclusive(local_p, ...)`:
    - `summary["schema_version"] == C3_SCHEMA_VERSION`
    - `summary["run_id"] == paths["run_id"]`
    - `summary["cohort_complete"] is True`
    - `summary["n_shards_loaded"] == expected_n` and `summary["expected_total_shards"] == expected_n`
    - `summary["code_sha256"] == rem_manifest["code_sha256"]`
    - `summary["spec_sha256"] == rem_manifest["spec_sha256"]`
    - `summary["jobs_sha256"] == rem_manifest["jobs_sha256"]`
    - `summary["verdict"] in ("C3_QUAL_PASS_PROMOTE_FULL_PAPER", "C3_QUAL_FAIL_EXHAUSTED_CANDIDATES")`
  - Reject corrupt/truncated/mismatched `SUMMARY_EXISTS` files by raising `ValueError` without writing `local_out_json`!

### 5. `C3-P1-1` — Complete Per-Arm & Manifest Bootstrap Binding
- Files: `src/optimizers/sr_swo_arms.py`, `experiments/run_c3_qual_probe.py`
- Emit `R_test`, `n_epochs`, and `n_obs_live` in every arm receipt returned by `run_c3_arm`.
- In `_verify_arm_receipt`, strictly bind `R_test`, `n_epochs`, and `n_obs_live` (in addition to `B_sim`, `R_eval`, `c_sw`, `alpha_cert`, `arl_threshold`) to manifest via `_require_replay_match` (failing closed if missing, non-integer/bool, string `"nan"`, or mismatched!).
- In `aggregate_c3_qual_probe`, strictly validate `manifest["bootstrap_seed"] == BOOTSTRAP_SEED` and `manifest["bootstrap_n_resamples"] == BOOTSTRAP_N_RESAMPLES` (returning `INVALID_COHORT` on mismatch).

### 6. `C3-P1-2` — Align Statistical Claims, Reset Behavior & Conditional Cert C Filtration in Theory Brief
- File: `docs/01_literature_and_theory_brief.md`
- State accurately (matching updated `workflow/ROADMAP.md` & code verbatim):
  - `MixtureSRBettingEDetector` resets after every completed recertification episode (both switch and hysteresis hold) and after any threshold crossing, reporting a trigger strictly on a fresh in-epoch crossing;
  - Policy-irrelevant shifts preserve the exact supermartingale $\mathrm{ARL}_0 \ge A$ and $\mathbb{P}(\tau \le N) \le N / A$ bound (not literal zero alarms);
  - Switching gate uses the empirical mean-profit hurdle $\hat{f}(x^{\mathrm{new}}) - \hat{f}(x^{\mathrm{cur}}) > c_{\mathrm{sw}}$ among Cert-C certified designs when the incumbent remains certified-feasible;
  - Theorem 3 proof states explicitly that fresh simulator draws at slot $t$ are **conditionally i.i.d. given $\mathcal{H}_{t-1}$ under the history-selected epoch regime $\mathbb{P}_{k_t}$** (not unconditionally independent of history), and clarifies causal deployment commits $x^{(k)}$ before live telemetry while held-out evaluation scores committed vectors post-hoc.

### 7. `C3-P1-3` — Explicit Gate Thresholds & Simultaneous Familywise Hoeffding Coverage
- Handled jointly in `nonstationary_ops_benchmarks.py`, `run_c3_qual_probe.py`, and `docs/01_literature_and_theory_brief.md` (matching updated `workflow/ROADMAP.md` verbatim: Gate 1 domain + cell medians, Gates 2 & 3 bootstrap LCBs, simultaneous familywise `>= 99.9%` Hoeffding bounds, and clear distinction between `R_pop = 200,000` regime separation vs `R_test = 20,000` policy evaluation).

### 8. `C3-P1-4` — 5-Root Isolation Recheck in `collect_c3` & Diagnostic Preservation
- File: `experiments/dispatch_c3_cluster.py`
- Inside `collect_c3`, call `_verify_remote_root_disjointness(sched, paths["run_dir"])` AND record `pre_stat = _frozen_roots_stat(sched)` BEFORE submitting/running `chmod -R a-w`, and verify `post_stat == pre_stat` after collection!
- When remote scheduled `aggregate` fails (e.g., exits `2` on `INVALID_COHORT`), surface the scheduler task log / stderr diagnostics clearly in the raised `RuntimeError` instead of silently deleting diagnostics!

---

## Mandatory Verification & Regression Tests
1. Add concise, deterministic regression tests in `tests/test_c3_wiring_and_contracts.py` directly covering EVERY single P0 and P1 fix:
   - `C3-P0-1`: Reject tampered `X_sim_obs` proposal (`0.5 * x_init` on `Periodic` with `B_sim=12, R_eval=1`) inside `_verify_arm_receipt` / `replay_c3_arm`.
   - `C3-P0-2` & `C3-P1-3`: Verify simultaneous familywise `>= 99.9%` Hoeffding bounds across all static references on `Regime2A` itself, pre-optimization Gate 4 enforcement in mocked `submit`, and rejection of custom `--r-pop` in frozen `aggregate` mode (exit `2`).
   - `C3-P0-3`: Reproduce the 18-ones + 30-negatives followed by 48-negatives SR detector test confirming epoch 2 reports `triggered == False`, and verify `B_sim = 0` does NOT get `first_breach_detection_delay_epochs == 0`.
   - `C3-P0-4` & `C3-P1-4`: Mocked `collect_c3` rejects preexisting `{` corrupt `SUMMARY_EXISTS` without writing local file, rechecks 5-root isolation before `chmod`, and preserves failure diagnostics.
   - `C3-P1-1`: Reject per-arm tampered/missing `R_test`, `n_epochs`, `n_obs_live` (including `"nan"`, `[]`, `False`) and mismatched manifest `bootstrap_seed` / `bootstrap_n_resamples`.
2. Run inside `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert`:
   - `PYTHONPATH=. pytest -v -W error` (must pass 100% with 0 warnings)
   - `PYTHONPATH=. python3 -m experiments.dispatch_c3_cluster submit --run-id c3_qual_v1 --dry-run` (must exit 0)
3. Return a concise completion report listing exact modified files (whitelist check), 1-line verification for all 8 defect IDs (`C3-P0-1..4`, `C3-P1-1..4`), and exact pytest pass count & runtime.
