# Independent Read-Only Confirmation Audit — Round 8 Part B (Verify Clearance of ALL 6 P0 + 5 P1 from `02b_codex_audit_study3.md` & Frozen Manifest)

You are a hostile, independent `read-only` confirmation auditor checking commit `92410a71f594647be72bc62bdd25d703ef2e1ec1` and `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/study3_freeze_manifest.json` against `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/02b_codex_audit_study3.md` BEFORE authorizing the single official cluster execution of Study 3.

## Mandatory Checks (Zero Official Draws Evaluated!)
1. Verify EVERY prior P0 (`P0-1` through `P0-6`) and P1 (`P1-1` through `P1-5`) from `02b_codex_audit_study3.md` is genuinely resolved:
   - **P0-1**: Verify 5-element mode-separated Philox addressing `[STUDY_ID, mode, cell, draw, stream]`, zero overlap between `"smoke"`, `"official"`, and old 4-element draft; verify `tests/test_study3.py` evaluates ZERO official draws; verify `docs/study3_preregistration.md` discloses the pre-audit draft cleanly.
   - **P0-2 & P0-3**: Verify `study3_freeze_manifest.json` passes `read_record` & schema validation, binds `git_commit == 92410a71f594647be72bc62bdd25d703ef2e1ec1`, `git_dirty == False`, `python_version == 3.10.14`, `numpy_version == 2.2.6`, `scipy_version == 1.15.3`, `num_shards == 32`, `approved_hosts == node001..node006`, exact `protocol_sha256` & `study3_producer_digest`. Verify official production rejects missing/mismatched manifest, dirty git, wrong versions, or unapproved host BEFORE opening a single draw. Verify official replay rejects missing manifest, synthetic `git_commit="abcd"`, or wrong versions!
   - **P0-4 & P0-5**: Verify atomic pre-reservation (`status="in_progress"`) and failure retention on exception in BOTH `run_shard` and `run_code_check`. Verify adding `{"failed_draws": 256, "failure": "test error"}` (even with refreshed checksum) to `code_check.json` is rejected by `replay_shards` and `--verify-only`!
   - **P0-6 & P1-4**: Verify 60+-digit `Decimal` precision and conservative outward rounding — specifically reproduce `(L=32, M=48, H=64, C=224, errors=7860/16384, rho=0.06843509085574635)` -> MUST return `unresolved` with gain cutoff strictly above `0.06843509085574635`, and reproduce `0.3` vs `0.2` payback -> weak `10`, strict `11`!
   - **P1-1**: Reproduce `(L=8, C=224, natural order, all responses = 3.0)` -> BOTH scalar and batched MUST return group `0` with `0.0` posterior difference!
   - **P1-2, P1-3, P1-5**: Verify disclosure qualification, explicit `--smoke` required in `scripts/summarize_study3.py`, and documented 0-based `archive_scales` (`e^{0.5}, e^{-0.5}, ...`).
2. Run `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src PYTEST_ADDOPTS=--capture=sys pytest -p no:cacheprovider -q tests/test_study3.py` (must be 100% PASS) and verify zero frozen-package imports and both frozen digests (`320e4ad9...c972` and `92847d38...43ce`) match verbatim.

End with an explicit verdict line:
- `VERDICT: PASS (P0=0)` if zero P0 defects remain and Study 3 is cleared for its single official cluster run, OR
- `VERDICT: FAIL (P0=<count>)` listing exact remaining defects.
