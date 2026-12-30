# Independent Read-Only Recheck Audit — Study 2 (`v3`) After Fix Cycle 1

Please respond strictly in **English**.

You are an **independent, fresh-session forensic auditor** (`sandbox: read-only`) verifying that ALL 14 items from `ArchiveSubspaceIS/workflow/03_diagnosis/batch_007_study2_v3_build_audit_and_run/02_codex_audit.md` (`P0-01`, `P0-02`, `P1-01`..`P1-09`, and the 3 HPC threading/N-2-cache/replay-block-sharding items) have been completely and accurately fixed in committed `ArchiveSubspaceIS/study2/` with **ZERO regressions and ZERO new P0/P1 defects**.

## Verification Checklist
1. **Git Custody & Isolation**:
   - Confirm `git diff 14ac04dc8908cfb9348d144880ae72bc534d6a69 -- ArchiveSubspaceIS/src ArchiveSubspaceIS/scripts ArchiveSubspaceIS/tests` is `0 bytes` and `MetaPrior_FourPillars` tree equals `4c433236fa766b60d63370aa56afa02a8ca8219b`.
   - Confirm `study2/` executable files and `protocol_manifest_study2_v3.json` are tracked in Git HEAD and verify `study2_source_provenance()` + both frozen Study 1 / `v2.2` digests.
2. **Verify Every Fix Line-by-Line**:
   - `P0-01` & `P1-05`: Calibration requires `>= 2` distinct *statistically resolved* winners (`resolved = gap > radius`), regional OPF penalty/reserve redistribution is genuinely implemented, and rehearsal calibration passes honestly on seed `20309901`.
   - `P0-02`: `S2-4` binding paired regret CI and normalized comparator contrasts propagate shared reference-bank uncertainty (fixing the `[-1, +2]` fixture to FAIL).
   - `P1-01`: Intact paired task-cluster bootstrap matches analytical variance (no `2.81×` double-counting).
   - `P1-02`: Complete `S2-1` integrity family covers all deployed scalar arms + shift & `90°` joint probability outputs before Holm adjustment.
   - `P1-03`: Angle-sweep inference propagates shared reference-bank draws into CVaR-vs-MC label recomputation inside the clustered bootstrap.
   - `P1-04`: Manifest wording and `evaluate_policies` coverage match verbatim.
   - `P1-06`: `ANGMIN`/`ANGMAX` enforced consistently across dispatch, corrective LP, and fast zero-loss witnesses (70 MW ±10° counterexample produces positive corrective loss).
   - `P1-07`: Live mode enforces external `--acquisition-receipt` SHA-256 & byte-size authentication before reservation and parsing.
   - `P1-08`: Clean fresh-process import boundary (`kf49_nonlinear`, `confirmation_domains`, `safety_certificates` absent from `sys.modules`).
   - `P1-09` + HPC: Incremental atomic per-item completion/failure records survive mid-shard failure; HiGHS `threads=1` everywhere; cached deterministic N-2 selection; OPF replay-block sharding bit-identical across shard counts (`1` vs `4`).
3. **Hunt for ANY newly introduced P0/P1 bugs** (including edge cases in OPF replay-block reduction, angle-sweep bootstrap speed/memory, or calibration failure handling).

Return a concise severity-tagged verdict (`PASS_ZERO_P0_P1` or `FIX_REQUIRED`) with exact `file:line` citations for any remaining P0/P1.
