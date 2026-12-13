# Final Pre-Run Read-Only Confirmation — Study 3 `P0-6` Clearance (`fceb0cc1`)

You are confirming ONLY the single remaining `P0-6` defect from `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/02d_codex_confirm_study3.md` on commit `fceb0cc16f372409a094aada56deffe818d939b8` and the regenerated `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/study3_freeze_manifest.json`. Do NOT evaluate any official draws.

## Mandatory Scoped Checks
1. Inspect `git diff 92410a71..fceb0cc1 -- src/ tests/` and confirm ONLY the 1-line fix `(Decimal(L) / 2) * f_cdf_dec(df)` in `src/metaprior_study3/summary.py` and its regression test in `tests/test_study3.py` changed.
2. Independently verify ALL 60 delayed $L=2$ rows (including all 10 infinite-horizon rows: `G[1] == 0.0`, `price_ceiling[1] == 0.0`, `net_value[1] == -1.0`, `sunk_net[1] == 0.0`, `payback_weak == ["inf", "inf"]`, `payback_strict == ["inf", "inf"]`).
3. Validate `study3_freeze_manifest.json` via `read_record` and verify exact match to commit `fceb0cc16f372409a094aada56deffe818d939b8`, `git_dirty=False`, `protocol_sha256`, `study3_producer_digest`, `3.10.14 / 2.2.6 / 1.15.3`, `num_shards=32`, `approved_hosts=node001..node006`.
4. Run `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src PYTEST_ADDOPTS=--capture=sys pytest -p no:cacheprovider -q tests/test_study3.py` (must be `138 passed`) and verify BOTH frozen digests (`320e4ad9...c972` and `92847d38...43ce`) match verbatim.

End with `VERDICT: PASS (P0=0)` if cleared to launch the single official Study 3 cluster execution, or `VERDICT: FAIL (P0=<n>)` otherwise.
