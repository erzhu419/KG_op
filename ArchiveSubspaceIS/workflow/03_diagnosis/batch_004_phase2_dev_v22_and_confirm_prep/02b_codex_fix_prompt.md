# Neon Surgical Harness Prompt — Close All Audit P0s (3), P1s (7) & P2 Cluster I/O Optimization

Please respond strictly in **English**.

Read the independent forensic audit report completely first:
- `ArchiveSubspaceIS/workflow/03_diagnosis/batch_004_phase2_dev_v22_and_confirm_prep/02_codex_audit.md`
And read both updated frozen manifests:
- `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2_2.json`
- `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1.json`

## Allowed File Whitelist (STRICT)
You may ONLY edit these files:
- `ArchiveSubspaceIS/scripts/run_phase2_v22_study.py`
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`
- `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py`
- `ArchiveSubspaceIS/tests/test_v22_protocol.py`
- `ArchiveSubspaceIS/tests/test_confirmation_protocol.py`

**HARD BANS**:
- Do NOT touch `MetaPrior_FourPillars/`, `scripts/run_phase1_dev_study.py`, `scripts/run_phase2_dev_study.py`, `subspace.py`, `gates_and_estimators.py`, `baselines.py`, `ieee_corrective_opf.py`, `kf49_nonlinear.py`, `supply_recourse.py`, or any protocol manifest JSON.
- NEVER open, read, parse, or hash `pglib_opf_case300_ieee.m` or any KF49 row `>= 2011-01-01`.
- Maintain Python 3.10.14+ compatibility (`chunked hashlib.sha256`, no `hashlib.file_digest`).

## Exact Required Fixes (Close EVERY P0, P1 & Key P2)

### 1. Development Runner `scripts/run_phase2_v22_study.py` & `tests/test_v22_protocol.py`
- **P1-01**: Change IEEE-118 vs OMC G2 check from `2.0 <= value < np.inf` to **strict `2.0 < value < np.inf`** (matching `ieee118_vs_omc_p_cv_and_cvar_gt: 2.0` and `run_phase2_dev_study.py`). Add boundary unit test rejecting `value == 2.0`.
- **P1-02**: Extend `source_provenance()` to hash ALL development benchmark modules (`src/archive_subspace_is/benchmarks/{__init__.py,ieee_corrective_opf.py,kf49_nonlinear.py,supply_recourse.py}`) PLUS authenticated dev input digests (`CASE118_SHA256`, and `KF49_SHA256` when `not use_kf49_fixture`), and validate `source_provenance` identically on `shard` and `reduce`!
- **P1-03**: Record `shard_sha256` (every shard output file digest) and `frozen_predictor_sha256` inside `phase2_v22_summary.json` (`release_digests`). In `reduce`, if `phase2_v22_summary.json` and `frozen_transfer_predictor_v22.json` already exist: verify batch ID + `shard_sha256` + `frozen_predictor_sha256` — if all match, return idempotently without overwriting; if any shard changed under the same batch ID, raise `ValueError`!
- **P1-07**: Add pre-open symlink/filename allowlist guard for KF49 ZIP path in `run_phase2_v22_study.py` (rejecting symlinks, unexpected filenames, or any path containing `case300` before opening!).
- **P2-03**: Update pinned `MANIFEST_SHA256` in `run_phase2_v22_study.py` to the new SHA-256 of `protocol_manifest_v2_2.json` (which now includes `"bootstrap_percentile_convention": {"lower": "lower", "upper": "higher"}`) and assert `design["bootstrap_percentile_convention"] == {"lower": "lower", "upper": "higher"}`.
- **P2-04 (Major Cluster Efficiency Fix!)**: Inspect why `prepared/*.npz` was `4.46 GB`! Eliminate storing raw `n_oracle x d` Gaussian draw matrices `Z` in `prepared/*.npz` if shards do NOT need them (shards only need `U`, `modes`, `weights`, `cluster_radii`, `tail` arrays, and `reduce` only needs `*_bootstrap` 1D/2D oracle loss summary arrays, NOT `40000 x 99` or `80000 x 80` `Z` matrices!). Verify `prepared/*.npz` total size is compact (`< 200 MB` total across all 3 domains) and fast to hash across 96 workers, while keeping 100% identical numerical results (1-shard vs 4-shard smoke byte-identical!).

### 2. Confirmation Modules `confirmation_domains.py`, `run_sealed_confirmation.py` & `tests/test_confirmation_protocol.py`
- **P0-01 (Complete Authorized Release Receipt)**: Harden `verify_confirmation_unlock(v22_summary_path, frozen_predictor_path, *, dry_run_summary_path=None, reservation_path=None, require_live_release=True)`:
  - Always verify: `protocol_version == "2.2"`, `config.get("smoke") is False`, `v2_2_promotion_scorecard["all_passed"] is True`, `v2_2_promotion_scorecard["full_dev_design"] is True`, `v2_2_promotion_scorecard["primary_arm"] == "focused_G_C_sqrt"`, every gate `G1, G2, G3, G4, G5` has `passed is True`, `frozen_predictor` digest matches `v22_summary["release_digests"]["frozen_predictor_sha256"]`, `frozen_predictor["source_code_sha"]` matches `v22_summary` code SHA, and `set(frozen_predictor["feature_names"]) == set(FEATURES)`.
  - When `require_live_release=True` (default in `--execute-sealed` and loaders!), ALSO require verified `dry_run_summary_path` (`rehearsal_eligible_for_live_unlock is True`, matching `frozen_predictor_sha256` and `confirm_manifest_sha256`)!
- **P0-02 (Canonical Persistent Single-Shot Reservation Registry)**:
  - Default reservation registry path: `PROJECT / "workflow/02_plan/.sealed_confirmation_v1_reservation.json"` (overridable via `--reservation-registry` ONLY for isolated unit tests!).
  - Bind `v22_summary_sha256`, `frozen_predictor_sha256`, `dry_run_summary_sha256`, `confirm_manifest_sha256`, `output_dir`, `seeds`, `code_sha`, and explicit lifecycle state (`preparing`, `sharding`, `reducing`, `completed`, `interrupted_infra`).
  - Once `state == "completed"`, unconditionally refuse ANY further `--execute-sealed` run (even with `--infrastructure-retry` or from a relocated directory!).
  - `--infrastructure-retry INCIDENT` is ONLY permitted when an existing reservation is in an incomplete state (`preparing`/`sharding`/`reducing`/`interrupted_infra`) with identical `v22_summary_sha256`, `frozen_predictor_sha256`, `output_dir`, `seeds`, and `code_sha`!
- **P0-03 & P2-01 (Clean Gap-Skipping CSV Reader + Manifest Alignment)**:
  - In `_sealed_returns`, read line-by-line cleanly (handling BOTH `\r\n` and `\n`, no fragile fixed-width `seek` assumption!): immediately stop on blank line or non-digit date header before the equal-weighted block, immediately discard any row with `day < b"20180101"` WITHOUT parsing floats (`np.fromstring` is NEVER called for any row `< 20180101` or `> 20251231`), verify strictly increasing chronological dates within `20180101..20251231`, verify `len(rows) > 49` (and check minimum expected trading-day coverage for full 2018–2025 unless synthetic small-window test explicitly overrides), and reject any date in `2011–2017` unconditionally via `_validate_confirmation_dates`. Add synthetic compressed-stream unit tests covering CRLF, LF, chronological order, equal-weighted block stop, and premature EOF!
- **P1-04 (Distinguish CI Smoke vs Release-Eligible Rehearsal)**:
  - Add `--rehearsal` flag (alongside `--dry-run-dev`) implementing the exact `release_eligible_rehearsal_requirements` from `protocol_manifest_confirm_v1.json` (`case57` SHA-256 + real `KF49 1999–2010` ZIP, `rehearsal_replays_per_task=8`, `rehearsal_shift_replays=16`, `rehearsal_null_replays=16`, `smoke=False`, `use_kf49_fixture=False`).
  - Set `rehearsal_eligible_for_live_unlock = True` in `confirmation_summary.json` ONLY when all `release_eligible_rehearsal_requirements` are satisfied (so `--smoke` or `--use-kf49-fixture` ALWAYS sets `rehearsal_eligible_for_live_unlock = False` and can NEVER unlock sealed confirmation!).
- **P1-05 (Align OPF Generator Sensitivity Ranking with Frozen Manifest)**:
  - In `GeneralOPFTask._reinforcements`, rank active generators by **PTDF-weighted volatility** `np.max(np.abs(self._G) * np.linalg.norm(self.flow_slope, axis=1)[:, None], axis=0)` (with deterministic generator-index tie-break), matching `protocol_manifest_confirm_v1.json` literally! Add a unit test verifying a case where volatility weighting changes generator ranking relative to unweighted `max(|_G|)`.
- **P1-06 (Harden MATPOWER Schema & Post-Outage Connectivity Checks)**:
  - In `load_pglib_confirmation_case`: handle optional reactive-power rows in `gencost` (`len(cost) == 2 * len(gen)` -> take first `len(gen)` active-power rows; else assert `len(cost) == len(gen)`), verify polynomial model `cost[:, 0] == 2` and extract linear cost column dynamically via `n_coeff = int(cost[i, 3])` (validating `n_coeff >= 2`), verify all in-service branch reactances are nonzero and finite, and verify exactly one reference bus (`(bus[:, 1] == 3).sum() == 1`).
  - In `topology_agnostic_maintenance`: check full graph connectivity (`BFS` from bus 0 reaches all `len(bus)` buses) for each candidate disjoint pair BEFORE picking max combined `rateA`, skipping any cut-set pair that islands the grid! Add a synthetic unit test verifying a cut-set pair is skipped in favor of a connectivity-preserving pair.
- **P1-07**: Ensure pre-open symlink/allowlist validation applies consistently to both `load_pglib_confirmation_case` and `load_kf49_confirmation`.

## Verification Required
1. Run full `pytest -q` (all existing 152 + updated `test_v22_protocol.py` + updated `test_confirmation_protocol.py`) and verify **100% pass** on Python 3.10+.
2. Verify `git diff` touches ONLY the 5 whitelisted files (zero changes to `MetaPrior_FourPillars/`, `run_phase1_dev_study.py`, `run_phase2_dev_study.py`, or manifests).
3. Summarize every fixed ID (`P0-01..03`, `P1-01..07`, `P2-01/03/04`) and test counts concisely in English.
