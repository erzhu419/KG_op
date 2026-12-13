# Independent Post-Run Read-Only Replay & Release Manifest Audit (Round 8 Final Code-Stage Closure)

You are a hostile, independent `read-only` forensic auditor performing the mandatory post-run replay verification required by `Paper4_R7_Ruling.md` §15 item 5–6 before setting `code_stage_complete = true`.

## Inputs to Verify (Read-Only — Do NOT Modify Any Repo File!)
1. Staged official Study 3 cluster directory (32 shards + `code_check.json` + `study3_summary.json` + `study3_report.md`): `/tmp/study3_official_v1_replay_verify/`
2. Local freeze manifest & pulled compact reports:
   - `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/study3_freeze_manifest.json`
   - `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/study3_results/{study3_summary.json,study3_report.md,code_check.json}`
3. Release manifest: `docs/code_stage_release_manifest.md`

## Mandatory Independent Checks
1. **Official Read-Only Replay (`--verify-only`)**:
   - Run `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 scripts/summarize_study3.py --in-dir /tmp/study3_official_v1_replay_verify --manifest workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/study3_freeze_manifest.json --verify-only` (must exit 0).
   - Verify byte-for-byte SHA-256 identity between `/tmp/study3_official_v1_replay_verify/{study3_summary.json,study3_report.md,code_check.json}` and `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/study3_results/{study3_summary.json,study3_report.md,code_check.json}`.
2. **Independent From-Scratch Recomputation from Raw 32 Shards** (do NOT trust `study3_summary.json` blindly):
   - Parse all 32 `shard_*.json` and `code_check.json` independently: verify `status == "completed"`, `mode == "official"`, `smoke == False`, `git_dirty == False`, `git_commit == fceb0cc16f372409a094aada56deffe818d939b8`, `failed_draws == 0`, exact non-overlapping coverage `[0, 16384)`, total calls `== 163,053,568`, exact 29 stochastic risks.
   - Recompute error counts, simultaneous Hoeffding CI (`h = sqrt(log(58/0.05)/(2*16384))`), best named endpoints, primary menu-only (`L=128, H=64, rho=0.9` -> `material_gain`) and primary unrestricted (`material_loss`) decisions, `rho_star` crossings, delayed $L=2$ zero-gain bounds, `code_check` (`0/256` at `M=48` and `M=12`, `code_verification_only=True`), and exact rational Lemma 4 table (`Gaussian: 8,8,16`; `Laplace: 4,8,8`).
   - Independently re-execute the scalar reference policy on a spot-check sample of draws (e.g., draw `0` of shard `0`, draw `8192` of shard `16`, draw `16383` of shard `31`, across `L=128, C=224` menu + cube controls) and verify the saved hex choices and regret bits match the freshly computed policy outputs **bit-for-bit**!
3. **Release Manifest Accuracy Check (`docs/code_stage_release_manifest.md`)**:
   - Independently cross-check EVERY SHA-256 digest, commit hash, file line count, test count, MMLIB100 gate receipt field, Study 3 numerical claim, and frozen digest (`metaprior_var.shards.source_digest()`, `metaprior_mmlib.dev_gate.producer_digest()`, `metaprior_study3.protocol.study3_producer_digest()`, `protocol_sha256()`) cited in `docs/code_stage_release_manifest.md` against the actual files/functions on disk! Flag ANY mismatch, typo, or unverified claim as `P0`.
   - Note: Only check `docs/code_stage_release_manifest.md` and the saved Study 3 replay evidence; do NOT re-audit out-of-scope extreme `10^310` float inputs in `theory_ext.py` already dispositioned in §7.2.

End with an explicit verdict line:
- `VERDICT: PASS (P0=0)` if replay & manifest are 100% verified with zero factual/statistical discrepancies, OR
- `VERDICT: FAIL (P0=<count>)` listing exact discrepancies to fix.
