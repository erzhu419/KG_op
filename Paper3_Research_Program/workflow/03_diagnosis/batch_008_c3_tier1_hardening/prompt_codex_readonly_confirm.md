# Round 8 Read-Only Tier-1 Confirmation Audit — Candidate 3 (`SR-SWO`, `batch_008_c3_tier1_hardening`)

Please perform an independent, strictly `read-only` verification of Candidate 3 (`SR-SWO`) at pushed branch `paper3/streaming-recert-swo` commit `552506369c2da8312a7d8e8bf59ad728de64c3ff` (matching local `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/` and `workflow/ROADMAP.md`).

Do NOT modify any file, do NOT contact remote SSH hosts, and do NOT launch multi-seed cluster sweeps. Note that external `scheduleurm/skill/scheduler_cpu/` files outside `KG_op` are out of scope.

## Verification Scope (8/8 Items from Round 7 Audit)
1. **`C3-P0-1`**: Verify `replay_c3_arm` regenerates exact episode seed and sequential Thompson Sampling proposals using manifest `n_cand` and rejects injected/swapped rows (including the Periodic `0.5 * x_init` counterexample) to `atol=1e-11, rtol=0`.
2. **`C3-P0-2` & `C3-P1-3`**: Verify `dispatch_c3_cluster.py submit` executes `verify_c3_population_regime_separation(R_pop=200_000)` BEFORE staging/submitting live optimization jobs; frozen `aggregate` rejects custom `--r-pop` (exit `2`); simultaneous familywise `>= 99.9%` Hoeffding bounds cover all checked intervals; all 6 required static references fail `Regime2A` itself (`LCB > +0.05`) and required references fail `Regime2B` (`LCB > +0.05`); `ROADMAP.md` Gate 1–4 thresholds match code verbatim.
3. **`C3-P0-3`**: Verify `MixtureSRBettingEDetector.update_epoch` has no stale alarm latch across epochs (18 ones + 30 negatives followed by 48 negatives reports `triggered=False`), and `score_campaign_on_ground_truth` counts `first_breach_detection_delay_epochs` strictly on actionable post-onset triggers (`triggered and episode_ran`), so `B_sim=0` scores full horizon delay (`12`), never `0`.
4. **`C3-P0-4`**: Verify `collect_c3` strictly parses and binds any preexisting `SUMMARY_EXISTS` payload (and fresh summary) against manifest & schema (`_load_strict_json_object`, `schema_version`, `run_id`, `cohort_complete`, `n_shards_loaded`, digests, valid qualification `verdict`) before local publication.
5. **`C3-P1-1`**: Verify per-arm `R_test`, `n_epochs`, and `n_obs_live` are emitted and strictly bound to manifest in `_verify_arm_receipt`, and `aggregate_c3_qual_probe` binds `bootstrap_seed` & `bootstrap_n_resamples`.
6. **`C3-P1-2`**: Verify `workflow/ROADMAP.md` and `docs/01_literature_and_theory_brief.md` accurately match mixture SR, fresh-crossing/post-episode reset, `ARL_0 >= A` / `N/A` shift invariance, empirical mean-profit switching hurdle, conditional i.i.d. Cert C draws, and causal timeline.
7. **`C3-P1-4`**: Verify `collect_c3` rechecks 5-root canonical disjointness + pre/post `stat` before recursive `chmod` and surfaces remote `INVALID_COHORT` diagnostics on failure.

Confirm byte parity across all tracked Candidate 3 files + `workflow/ROADMAP.md` with `552506369c2da8312a7d8e8bf59ad728de64c3ff`.

## Output Format
Provide a concise report with:
- `## P0 — Blocking` (or `None.`)
- `## P1 — Material hardening` (or `None.`)
- `## Verification Checklist (8/8)`
- Final line: `TIER1_VERDICT: PASS` or `TIER1_VERDICT: NEEDS_FIX`.
