# Targeted Independent Read-Only Final Verification (`P0-01`, `P0-02`, `P2-01` Closure)

Please respond strictly in **English**.

You are a fresh, independent **`read-only` forensic auditor** (`gpt-6.3-astra @ ultra`). Do NOT edit any files and do NOT open `pglib_opf_case300_ieee.m` or any real KF49 row `>= 2011-01-01`.

Prior re-audit `ArchiveSubspaceIS/workflow/03_diagnosis/batch_004_phase2_dev_v22_and_confirm_prep/02_codex_reaudit.md` already certified **0 P1s** and full PASS on `run_phase2_v22_study.py`. Only 3 items remained in `confirmation_domains.py`, `run_sealed_confirmation.py`, and `test_confirmation_protocol.py`:
- `P0-01`: recompute `v2_2_promotion_scorecard(summary)` + full-design & provenance verification inside `_promotion_evidence()`.
- `P0-02`: transition terminal non-infrastructure errors to `failed_terminal` and permanently block `--infrastructure-retry` after `failed_terminal` or `completed`.
- `P2-01`: reject interleaved historical dates after `20180101` and require `"Average Value Weighted Returns"` block header in `_sealed_returns`.

Inspect the commit diff (`git show HEAD`) and verify these 3 items are completely closed with zero regressions, `MetaPrior_FourPillars/` bit-exact `4c433236fa766b60d63370aa56afa02a8ca8219b`, and `run_phase2_v22_study.py` untouched since `79d3f862`.

End with:
```
P0_COUNT: <integer>
P1_COUNT: <integer>
VERDICT: <PASS_ZERO_P0 | NEEDS_FIX>
```
