# Independent Forensic Code & Protocol Integrity Audit (`v2.2` Frozen Dev + Two-Domain Confirmation Prep)

Please respond strictly in **English**.

You are an **independent `read-only` forensic auditor** (`gpt-6.3-astra @ ultra`). Do NOT edit any files. Inspect the merged repository at `/home/erzhu419/.local/state/kg-op/paper8-archive-subspace-is` (`paper8/archive-subspace-is`).

## Scope of Audit
Inspect ALL newly added/modified files against `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2_2.json`, `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1.json`, and `ArchiveSubspaceIS/workflow/03_diagnosis/batch_003_phase2_dev_v21/attachments/ArchiveSubspaceIS_R3_delta.md`:
1. `ArchiveSubspaceIS/src/archive_subspace_is/{subspace.py,gates_and_estimators.py,baselines.py,__init__.py}`
2. `ArchiveSubspaceIS/scripts/run_phase2_v22_study.py`
3. `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`
4. `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py`
5. `ArchiveSubspaceIS/tests/{test_v22_protocol.py,test_confirmation_protocol.py}`

## Specific Forensic Checks (Classify findings strictly into `P0` blockers vs `P1` high-impact vs `P2` minor)
1. **Protocol & Anti-Cheating Fidelity (`v2.2`)**:
   - Is `focused_G_C_sqrt` (`radius_mult=1.45`, cap `4.0`, `pilot_width=0.35`, `n0=(16,24,24)`, `h=(3,4,4)`, `alpha=0.10`, `clip_cv=True`) the SOLE primary method evaluated by `v2_2_promotion_scorecard`, with ZERO automatic challenger promotion?
   - Do `axis_aligned_matched_rank` and `axis_aligned_tuned_rank` receive the EXACT SAME `G_C_sqrt` + `1.45` pilot geometry, cap, width, schedule, defense, and CV code?
   - Is `focused_G_C_adapt_alpha` pruned? Are `G1` (replay-level $L \le U$, 8-block independent oracle reference, separate SEs for $L$ and $U$, `z_L <= 2.0, z_U >= -2.0`), `G2` (direct paired resampling, `LCL95 > 1.0`), `G3`, `G4` (48-task balanced KF49 R&S panel, exact paired relative 15% TOST $U_{0.95}(D - 0.15M) < 0$ & $U_{0.95}(-D - 0.15M) < 0$), and `G5` (all 27 exact-null checks + common-noise `1.20` vs `1.45` invariance + unified 20,000-bootstrap empirical-shift conjunction on equal-task MC scale `x_G, x_S, x_Y`) mathematically exact and leak-free?
   - Check shardability & cluster runtime safety for `run_phase2_v22_study.py` on 96 CPU shards (`node001–node006`, Python 3.10.14): are there any sharding bugs, missing tasks, duplicate replay indices, O(N^2) memory spikes in the 20,000-draw bootstrap, or Python 3.11+-only APIs?
2. **Cross-Track Compatibility (`v2.2` -> `run_sealed_confirmation.py`)**:
   - Does `run_phase2_v22_study.py`'s emitted `phase2_v22_summary.json` + `frozen_transfer_predictor_v22.json` satisfy `confirmation_domains.verify_confirmation_unlock` and `run_sealed_confirmation.py`'s zero-shot predictor loader cleanly without KeyError or PermissionError when `all_passed == True`?
   - Check `--dry-run-summary` and all CLI arguments between `run_sealed_confirmation.py` and `confirmation_domains.py`.
   - Check `GeneralOPFTask` and `load_pglib_confirmation_case`: could IEEE-300 (`pglib_opf_case300_ieee.m`) trigger any unexpected failure in `_grid` or `_day_ahead` or `topology_agnostic_maintenance` or `omc_halfspaces` (DO NOT OPEN OR READ `pglib_opf_case300_ieee.m`! Reason strictly from code inspection and MATPOWER format invariants!)?
   - Check `load_kf49_confirmation`: verify that `2011-01-01..2017-12-31` is unconditionally forbidden in ALL modes, that `case300` and `2018–2025` cannot be accessed without a valid unlock receipt, and that `_value_weighted_sealed` parses `20180101..20251231` cleanly (check whether the CSV reader stops at the end of the value-weighted block cleanly before the equal-weighted block!).
3. **Isolation & Preservation**:
   - Verify `MetaPrior_FourPillars/` tree SHA is untouched (`4c433236fa766b60d63370aa56afa02a8ca8219b`), `run_phase1_dev_study.py` and `run_phase2_dev_study.py` are untouched, and zero sealed assets were opened.

## Output Format
End your report with an explicit machine-readable block:
```
P0_COUNT: <integer>
P1_COUNT: <integer>
VERDICT: <PASS_ZERO_P0 | NEEDS_FIX>
```
List every P0 and P1 with exact file path, line numbers, concrete failure mode, and minimal fix.
