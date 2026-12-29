Please respond strictly in **English**.

# Independent Read-Only Forensic Audit — `ArchiveSubspaceIS` `confirm_v1.1` Amendment & Release Runner

You are an **independent read-only forensic auditor** (`sandbox=read-only`). Inspect the newly amended `confirm_v1.1` confirmation system line-by-line before we launch the cluster rehearsal (`--dry-run-dev --rehearsal` on `node001–node006`) and single-shot sealed confirmation (`IEEE-300` + `KF49 2018–2025`).

## Files to Audit (Strictly Read-Only — Do NOT Edit Any File; Do NOT Touch `case300` or KF49 `>= 2011`)
1. `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1_1.json`
2. `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1.json` (verify untouched)
3. `ArchiveSubspaceIS/workflow/03_diagnosis/batch_004_phase2_dev_v22_and_confirm_prep/attachments/ArchiveSubspaceIS_R4_delta.md` (authoritative Round 4 ruling)
4. `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`
5. `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py`
6. `ArchiveSubspaceIS/tests/test_confirmation_protocol.py`

## Concrete Audit Checklist
1. **Cryptographic & Custody Integrity**:
   - Does `confirmation_domains.py` enforce exact SHA-256 verification of `protocol_manifest_confirm_v1_1.json`, unmodified `protocol_manifest_confirm_v1.json`, all 3 Round 4 review artifacts, pinned `phase2_v22_summary.json` (`all_passed is False` verified via recomputation!), `frozen_transfer_predictor_v22.json`, and `v2.2` `source_code_sha` (`1b7fd67c...`)?
   - Does `run_phase2_v22_study.source_provenance()` remain 100% unchanged? Does `MetaPrior_FourPillars/` have 0 diff?
   - Is the single shared reservation `.sealed_confirmation_v1_reservation.json` tamper-proof across `prepare` / parallel multi-shard `shard` / `reduce` / `--infrastructure-retry` / `failed_terminal` / `completed`?
   - Can `--dry-run-dev --rehearsal` EVER touch `case300` or KF49 `>= 2011-01-01`? Are rehearsal seeds (`20290199...`) strictly disjoint from live confirmation seeds (`202901...`) across archive, oracle, replay, policy tie-break, and bootstrap streams?
   - Will `verify_confirmation_unlock(...)` actually SUCCEED against the real on-disk `ArchiveSubspaceIS/results/phase2_dev_v22/{phase2_v22_summary.json,frozen_transfer_predictor_v22.json}` (with `require_live_release=False`)? **Please run a read-only Python check against the real `phase2_v22_summary.json` and `frozen_transfer_predictor_v22.json` to verify!**
2. **Mathematical & Statistical Exactness (`confirm_v1.1` vs `confirm_v1.0` Dual Scorecards)**:
   - `C1`: Is Holm step-down at familywise `alpha=0.05` across all 18 tests (`6 cells × {p_raw, p_cv, target_zero_mass}`) mathematically exact (including ties, non-finite/None handling, fail-closed on missing cells/metrics, `0` RU replay violations, 8-block `z_L <= 2.0, z_U >= -2.0`, and per-replay `p_raw + target_frac_zero_is == mean_weight` identity check on `gamma == 0` tasks)? Does `confirm_v1.0` `C1` preserve original unadjusted `|z| <= 2.58`?
   - `C2`: Does `confirm_v1.1` require `LCL95 > 1.0` vs `MC` and `archive_ce` separately in BOTH domains, `LCL95 > 1.0` vs `sym0` on equal-domain aggregate, and IEEE `cvar_99 >= 2.0×` vs `OMC`, while `confirm_v1.0` additionally requires `p_cv >= 2.0×` vs `OMC`?
   - `C3` & `C4`: Exact match to Round 4 ruling (6 matched-axis rotation checks `>= 2.0×`; IEEE paired regret 95% CI `< 0` vs MC & OMC; KF49 balanced 48-task relative 15% TOST using `M = OMC regret`)?
   - `C5`: Exact 18/18 exact-null checks + 12/12 binding shift checks (`9 KF49 + 3 IEEE cvar_99`) in `confirm_v1.1` vs 18/18 shift checks in `confirm_v1.0`, plus `secondary_opf_prob_shift` publishing all 6 IEEE `p_raw`/`p_cv` shift cells with original pass flags and task-level ratios?
3. **P1 Likelihood-Ratio Leakage & Predictor Breakdown**:
   - In `_replay_confirmation` + `_hit_leakage`: are RNG streams, simulator call counts, and estimator outputs **bit-for-bit identical** to `dev.replay`? Does `_hit_leakage` reproduce `ArchiveSubspaceIS_R4_probe.py`'s exact formulas (`m`, `raw_plugin`, `W_low`, `share_low`, `frac_W_gt_9`, `share_small`, `hinge_second_moment_ratio`, `delta_eps`) with ZERO extra simulator calls and ZERO NaN/Inf JSON serialization hazards?
   - Watch closely for subtle bugs: e.g., what if a cluster shard runs with `num_shards = 64` or `96` where some shards have 0 OPF tasks or 0 KF tasks? What if `n_hits == 0`, `k == 0`, or `low.any() == False`? What if `task_clustered_bootstrap_ci95` hits an undefined `beats_mc` or single-class draw? What about JSON serialization (`allow_nan=False`) of NumPy scalars or `None`?
   - Check multi-shard cluster I/O & performance: how big will `ieee300.npz` and `kf49_2018_2025.npz` be in live confirmation (with `hit_Y`, `hit_loss`, `loss`, `costs`)? Are there any OOM / NFS I/O / wall-time bottlenecks on 48–96 shards?

## Output Format
Report strictly factual, line-referenced findings classified strictly into:
- **P0** (must-fix correctness, custody, statistical, or crash bugs blocking rehearsal/live confirmation)
- **P1** (important improvements / edge-case hardening)
- **P2** (minor nitpicks)
End with an explicit verdict summary block:
```
P0_COUNT: <int>
P1_COUNT: <int>
P2_COUNT: <int>
REAL_V22_UNLOCK_CHECK: <PASS|FAIL>
VERDICT: <CLEAR_FOR_REHEARSAL|NEEDS_FIX>
```
