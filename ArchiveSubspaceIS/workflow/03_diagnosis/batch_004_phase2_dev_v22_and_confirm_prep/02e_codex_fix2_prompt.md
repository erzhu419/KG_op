# Neon Surgical Harness Prompt (Cycle 2) — Close Final 2 Confirmation P0s & P2-01

Please respond strictly in **English**.

Read `ArchiveSubspaceIS/workflow/03_diagnosis/batch_004_phase2_dev_v22_and_confirm_prep/02_codex_reaudit.md` first. All 7 P1s, P0-03, P2-03, and P2-04 are already PASS. Close ONLY the remaining 3 surgical items cleanly with ZERO drift:

## Allowed File Whitelist (STRICT)
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`
- `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py`
- `ArchiveSubspaceIS/tests/test_confirmation_protocol.py`

**HARD BANS**:
- Do NOT touch `run_phase2_v22_study.py` (already 100% PASS!), any core module (`subspace.py`, `gates_and_estimators.py`, `baselines.py`), any dev benchmark (`ieee_corrective_opf.py`, `kf49_nonlinear.py`, `supply_recourse.py`), any manifest JSON, `MetaPrior_FourPillars/`, or any other test file.
- NEVER open `pglib_opf_case300_ieee.m` or any real KF49 row `>= 2011-01-01`.

## Exact 3 Surgical Fixes
1. **P0-01 (`confirmation_domains.py` `_promotion_evidence`)**:
   - Recompute the full promotion scorecard directly from the underlying `summary` data via `run_phase2_v22_study.v2_2_promotion_scorecard(summary)` inside `_promotion_evidence()` (and verify `summary["config"]` satisfies `run_phase2_v22_study.full_design(summary["config"])`, `recomputed["all_passed"] is True`, every gate `G1..G5` matches `summary["v2_2_promotion_scorecard"]`, and complete batch/prepared/shard provenance keys exist and match `release_digests`!).
   - Reject ANY summary whose stored scorecard disagrees with the recomputed scorecard (e.g., contradictory G2 IEEE `== 2.0`, missing/incomplete shard digests, or non-full dev design!).
   - Update `tests/test_confirmation_protocol.py` so the synthetic unlock fixture builds a genuinely consistent full-design evidence dict that passes `v2_2_promotion_scorecard(summary)` AND add an explicit negative test confirming that mutating IEEE G2 to `2.0` (while keeping `all_passed=True` in the stored scorecard) is REJECTED by `verify_confirmation_unlock`!
2. **P0-02 (`run_sealed_confirmation.py` retry classification)**:
   - Distinguish **terminal scientific/validation failures** (`ValueError`, `PermissionError`, `AssertionError`, `KeyError`, `TypeError`, `RuntimeError`, etc.) from **recoverable infrastructure interruptions** (`OSError`, `MemoryError`, `TimeoutError`, `KeyboardInterrupt`, or externally killed process where stage state is `interrupted_infra` or `running_*` with an explicit incident log).
   - When a stage raises a non-infrastructure exception inside `--execute-sealed`, transition the canonical reservation registry immediately to `state = "failed_terminal"` (recording the exception class & message) BEFORE re-raising!
   - Refuse `--infrastructure-retry` unconditionally whenever `state in ("completed", "failed_terminal")`!
   - Also validate `--infrastructure-retry` incident text (must be a structured/meaningful incident record >= 12 non-whitespace chars referencing an infrastructure event, and NEVER allowed after `failed_terminal` or `completed`). Add explicit unit tests verifying a `ValueError` during `prepare` transitions the registry to `failed_terminal` and blocks subsequent `--infrastructure-retry`!
3. **P2-01 (`confirmation_domains.py` `_sealed_returns`)**:
   - Check chronology BEFORE skipping `< b"20180101"` once any in-window date has been seen (`if last_day is not None and day <= last_day: raise ValueError("Non-increasing date order in KF49 stream")`), so an interleaved historical date after `20180101` is immediately rejected!
   - Verify the preceding block header contains `"Average Value Weighted Returns"` (case-insensitive) before accepting the column header row, rejecting wrong blocks like `"Number of Firms in Portfolios"` or missing block title!
   - Add synthetic compressed-stream unit tests covering both cases (interleaved historical date rejected, wrong/missing block title rejected, valid `"Average Value Weighted Returns -- Daily"` accepted).

## Verification
Run full `pytest -q` (must pass 100% on Python 3.10+), verify ONLY the 3 whitelisted files changed, and report concise English summary.
