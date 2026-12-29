Please respond strictly in **English**.

# Focused Independent Read-Only Audit — `confirm_v1.1a` Phase-Shift Parser Addendum

Inspect ONLY the diff between `63947574` and `HEAD` (`git diff 63947574..HEAD`) in `ArchiveSubspaceIS`:
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`
- `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py`
- `ArchiveSubspaceIS/tests/test_confirmation_protocol.py`
- `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1_1a.json`
- `ArchiveSubspaceIS/workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/03_failed_terminal_prepare_receipt_confirm_v1_1.json`

Verify strictly (read-only, NEVER access `case300` or KF49 `>= 2011`):
1. Exact MATPOWER `makeBdc` DC phase-shift physics (`f_shift = PTDF @ (incidence.T @ pf_shift) - pf_shift`, sign conventions, `base_mva` scaling, `GeneralOPFTask._load = PTDF @ Pd - f_shift`, `flow0`, `_day_ahead_shifted`, `_evaluate`, `omc_halfspaces()`, `topology_agnostic_maintenance`, and `prepare_domain`/`restore` roundtrip).
2. Cryptographic pinning of `confirm_v1.0`, `confirm_v1.1`, `confirm_v1.1a` manifests, preserved `03_failed_terminal_prepare_receipt_confirm_v1_1.json` (`state == "failed_terminal"`, `finished == {}`), `.sealed_confirmation_v1_1a_reservation.json`, unchanged `v2.2` `source_code_sha` (`1b7fd67c...`), unchanged `MetaPrior_FourPillars/`, and real `verify_confirmation_unlock` against `results/phase2_dev_v22/`.
3. Any P0/P1 bug that could break the upcoming cluster rehearsal or live `IEEE-300` + `KF49 2018–2025` confirmation!

Keep the report crisp and end with:
```
P0_COUNT: <int>
P1_COUNT: <int>
P2_COUNT: <int>
VERDICT: <CLEAR_FOR_REHEARSAL|NEEDS_FIX>
```
