# Final Read-Only Confirmation — `docs/code_stage_release_manifest.md` (`P0-01..P0-26` Clearance)

You are performing a fast, scoped `read-only` confirmation audit verifying that ALL 26 release-manifest discrepancies (`P0-01` through `P0-26`) from `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/02f_codex_replay_audit.md` have been accurately corrected in `docs/code_stage_release_manifest.md`.

## Mandatory Scoped Checks
1. Verify that ZERO code, data, proof, preregistration, or Study 3 result files changed (`git diff fceb0cc1 -- src/ scripts/ tests/ docs/theory_proofs_v1.md docs/study3_preregistration.md` is empty; `study3_summary.json`, `study3_report.md`, `code_check.json` SHA-256 unchanged).
2. Check EVERY ONE of `P0-01` through `P0-26` from `02f_codex_replay_audit.md` against the updated `docs/code_stage_release_manifest.md` (including outward interval rounding, upward crossing points, scheduler wall-clock intervals, exact digest coverage, `92847d38...39ce`, gitignore/tracking accuracy, `scripts/run_phase05_study.py`, exact MMLIB100 DAG/component counts & 0.9992478..1.0 sign range & `+0.079406` & `14.868s` mean vs `14.879s` cap & `17` Student upper limits & `3328/2560/1024` online target budgets, Study 1 Gaussian/VaR/spectral-diagnostic/post-hoc exploratory separation, Theorem 2 lower bound & nonzero independent direction, Prior-Art rows 1–8 vs 9–14, Round 2 & Round 4 audit records, and Round 6's 3 distinct follow-up P0 regressions).
3. Verify no new factual or rounding discrepancy was introduced in `docs/code_stage_release_manifest.md`.

End with an explicit verdict line:
- `VERDICT: PASS (P0=0)` if all 26 items are accurately resolved and the manifest is ready for final `6.3 Astra Pro` sign-off, OR
- `VERDICT: FAIL (P0=<count>)` listing any remaining discrepancy.
