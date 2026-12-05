# Batch 007 Triage Decision — Candidate 3 (`SR-SWO`) Post-Build Tier-1 Audit

- **Round**: 7 (`batch_007_c3_streaming_recert_build`)
- **Audited Branch & Commit**: `paper3/streaming-recert-swo` @ `0843e4be82b9a4c9a8318553cc298ac0cef6767c`
- **Tier-1 Audit Source**: `02_codex_audit.md` (`Codex gpt-6.2-sol @ ultra`, `read-only`)
- **Audit Verdict**: `NEEDS_FIX` (`4` P0 blockers, `4` P1 material hardening items)
- **Triage Authority**: Gemini Neon (Coordinator)

## Triage Disposition (All 4 P0 + All 4 P1 Accepted Within Repo Scope)

All 4 P0 blockers and all in-repo P1 hardening items are genuine and accepted for a single surgical Round 8 hardening pass (`batch_008_c3_tier1_hardening`) delegated to `Codex gpt-6.2-sol @ ultra` (`workspace-write`), followed by independent `pytest -v -W error`, push to `paper3/streaming-recert-swo`, and a fresh `read-only` Codex confirmation pass before launching the 60-shard cluster probe.

### Accepted P0 Blockers (`4`)
1. **`C3-P0-1` (Proposal-Provenance Replay)**: Upgrade `replay_c3_arm` to deterministically regenerate all episode initial & `SAASMatern52GP` Thompson Sampling proposals (`X_seed` and `X_pool[pick]`) using the exact shared PRNG stream and verify `X_sim_obs` matches regenerated proposals to `1e-11`, ruling out injected or future-leaked proposals.
2. **`C3-P0-2` (Pre-Optimization Gate 4 Barrier + Strict `R_pop=200,000` + Per-Regime Static Check)**: Enforce `verify_c3_population_regime_separation(R_pop=200_000)` inside `dispatch_c3_cluster.py submit` BEFORE launching optimization jobs; disallow arbitrary `--r-pop` override in frozen qualification mode; require every static reference policy to fail `Regime2A` itself (`LCB > +0.05`, ensuring `DriftA` is population-certified without relying on `Regime2B`) plus `Regime2B` failure for `x_init`/`witness_2A`/`convex_2A_2B_split`, using simultaneous familywise `>= 99.9%` Hoeffding bounds; align `ROADMAP.md` thresholds verbatim.
3. **`C3-P0-3` (Eliminate Stale Alarm Latch & Require Actionable Breach Detection for Delay)**: Make `MixtureSRBettingEDetector.update_epoch` report `triggered` strictly for a fresh threshold crossing inside the current epoch (clearing stale latch / resetting on crossing), and count `first_breach_detection_delay_epochs` strictly at the first post-onset epoch `k >= first_breach_onset` with an actionable trigger (`triggered and episode_ran`) so exhausted-budget / `B_sim=0` no-ops never earn `delay=0`.
4. **`C3-P0-4` (Fail-Closed Manifest & Strict JSON Verification on `SUMMARY_EXISTS`)**: In `collect_c3`, strictly parse and validate any pulled summary (including preexisting `SUMMARY_EXISTS`) with `_load_strict_json_object` against manifest (`schema_version`, `run_id`, `cohort_complete==True`, `n_shards_loaded`, `code_sha256`, `spec_sha256`, `jobs_sha256`, valid qualification `verdict`) before local atomic publication.

### Accepted P1 Material Hardening Items (`4`)
5. **`C3-P1-1` (Complete Per-Arm & Bootstrap Manifest Binding)**: Emit and bind `R_test`, `n_epochs`, and `n_obs_live` per arm in `_verify_arm_receipt`, and validate `bootstrap_seed` & `bootstrap_n_resamples` from manifest in `aggregate_c3_qual_probe`.
6. **`C3-P1-2` (Exact Statistical & Reset Alignment in Docs & `ROADMAP.md`)**: Align `ROADMAP.md` and `docs/01_literature_and_theory_brief.md` verbatim with the finite-grid mixture Shiryaev–Roberts E-Detector, empirical mean-profit switching hurdle `f_hat(x_new) - f_hat(x_cur) > c_sw` among Cert-C certified designs, `ARL_0 >= A` / `P(tau <= N) <= N/A` invariance under policy-irrelevant shifts, SR reset after every completed episode (switch or hold), and conditional i.i.d. fresh simulator draws given `H_{t-1}` under the history-selected regime.
7. **`C3-P1-3` (Explicit Qualification Thresholds & Simultaneous Familywise Hoeffding Radius)**: Use Bonferroni-adjusted simultaneous familywise `>= 99.9%` Hoeffding confidence level across all checked constraints/regimes in `verify_c3_population_regime_separation`, and align `ROADMAP.md` Gate 1–4 wording verbatim with exact domain/cell median and bootstrap LCB predicates and `R_test = 20,000` held-out vs `R_pop = 200,000` population roles.
8. **`C3-P1-4` (5-Root Isolation Recheck in `collect_c3` & Diagnostic Preservation)**: Run `_verify_remote_root_disjointness` + pre/post `_frozen_roots_stat` inside `collect_c3` before `chmod -R a-w`, and surface remote aggregation stderr diagnostics on exit `2` (note: external `scheduleurm/skill/scheduler_cpu/` is outside our Candidate 3 repo scope; we continue verifying `scheduler.py doctor --json` and live free physical cores before launch).

## Routing Decision for Round 8
- **Fixer**: `Codex gpt-6.2-sol @ ultra` (`sandbox = workspace-write`) across 6 whitelisted files under `candidate3_streaming_recert/` (+ `workflow/ROADMAP.md` updated directly by Neon).
