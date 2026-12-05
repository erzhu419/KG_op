Please verify the 4 remaining doc/label alignment items (plus per-arm alpha metadata binding) on pushed branch `paper3/ecpf-progressive-bo` commit `305ea9879725c40b67f8ef0721f9eb7de218e6d8` (matching local working files):

1. `docs/01_literature_and_theory_brief.md` lines 66–67, 163 (and `workflow/ROADMAP.md` line 36): explicitly state that Cert B takes precedence over promotion.
2. `docs/01_literature_and_theory_brief.md` lines 16, 151, 159–163 & `workflow/ROADMAP.md` lines 37–41: accurately state shared certified-arm acquisition margin `delta_1(alpha_feas)` vs `0.0` for uncertified controls, shared `_shared_batch_size`, and arm-specific empirical vs certified-promotion TR update rules (removing stale `feas_backoff = 0.0` / "unconfounded" overclaims).
3. `docs/01_literature_and_theory_brief.md` line 38 (comparison table): accurately states floored/capped sample-variance diagonal and 256-point window (removing exact-diagonal contradiction).
4. `workflow/ROADMAP.md` lines 13, 44–45 & `experiments/run_c1_qual_probe.py` lines 410–413, 749, 775: replaces "Unclipped" / `final_f_true_raw_mean` with expected contract-capped payoff / `final_f_true_unpenalized_mean`, and binds per-arm `alpha_feas`/`alpha_prune` labels in `_verify_arm_receipt`.

Confirm byte parity with `305ea9879725c40b67f8ef0721f9eb7de218e6d8` and emit a concise final confirmation ending with `TIER1_VERDICT: PASS` (if 0 P0 / 0 P1 remain) or `TIER1_VERDICT: NEEDS_FIX`.
