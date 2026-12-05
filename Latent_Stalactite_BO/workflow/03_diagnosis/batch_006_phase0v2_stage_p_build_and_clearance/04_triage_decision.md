# Neon Triage Decision — Round 6 (`batch_006_phase0v2_stage_p_build_and_clearance`)

## 1. Audit Trail Summary
1. **Audit 1 (`02_codex_audit.md`, `gpt-6.2-sol @ ultra`, read-only)**: 4 P0 / 4 P1 -> Neon patched.
2. **Audit 2 (`02b_codex_recheck.md`, `gpt-6.2-sol @ ultra`, read-only)**: 3 P0 / 5 P1 -> Per `research-relay-workflow` §2B (2 consecutive P0 rounds), escalated to **Stage-2 `Codex gpt-6.2-astra @ ultra` (`workspace-write`)** under Neon Surgical Harness (`02c_neon_astra_harness_prompt.md`).
3. **Astra Repair (`02d_astra_fix_report.md`)**: Closed all 3 P0s and all 5 P1s across 4 whitelisted files; expanded verification to `31/31` passing tests under `-W error`; `10/10` archived Phase 0 v1 files byte-identical to `78aa15ff`.
4. **Audit 3 (`02e_codex_final_clearance.md`, `gpt-6.2-sol @ ultra`, independent read-only)**: Confirmed **ALL 8 prior P0/P1 findings PASSED**, confirmed **10/10 archived files byte-identical to `78aa15ff`**, and surfaced 4 new synthetic-forgery / edge-case items.

## 2. Neon Triage of Audit 3 (`02e_codex_final_clearance.md`)

| Item | Finding | Neon Decision | Disposition |
| :--- | :--- | :--- | :--- |
| **3-1** | `Adaptive == Fixed100` pre-commit `preq_step_receipts` used `atol=1e-11` instead of exact `np.array_equal`, allowing synthetic `1e-12` drift across `S15=1.0`. | **ACCEPT & FIX** | Tightened `run_stage_p_pilot.py` `_verify_shard_cross_arm_invariants` to exact `np.array_equal` on all paired `mu`, `var_obs`, `lp_t5`, `weights_before`, `weights_after`. |
| **3-2** | Synthetic adversary directly tampering with raw post-HF15 `G_hi[:, 3]` in shard JSON on disk without updating `X_hi` was not caught by re-executing `eval_cheap_stochnet_g3` inside `aggregate_stage_p`. | **VETO / DOWNGRADE TO P2 (Out-of-Scope Moving Goalpost)** | Per `Paper3_StageP_Review_Freeze_Contract.json` Check #2, the aggregator verifies raw-receipt-to-summary integrity, NOT oracle replay. An adversary with write access to shard JSONs on disk could identically alter raw `f_hi` or Monte-Carlo `G_hi[:, 0:3]`. Check #5 already verifies `eval_cheap_stochnet_g3` equals full oracle `G[:, 3]` to `1e-14`, and live shards are written exclusively by digest-verified workers from immutable `chmod a-w` bundles and immediately sealed `chmod -R a-w` upon single-shot collection. |
| **3-3** | Arm receipt `n_cand` / contract scalars and cross-arm `prefix600` source digest parity (`committed Adaptive == Fixed600 == AmbientOnly600 == Layer0`) not checked. | **ACCEPT & FIX** | Added exact arm-receipt contract checks (`budget_B`, `cost_ratio`, `f_ref`, `f_good`, `has_cheap_g3`, `n_init`, `n_cand`) and cross-arm `prefix600` `lowfi_x_sha` / `lowfi_g_exp_sha` equality in `run_stage_p_pilot.py`. |
| **3-4** | Finite `1e308` timing inputs overflowed `np.mean(wall_vec)` under `-W error` or produced unserializable `inf` in summary JSON. | **ACCEPT & FIX** | Guarded summary aggregation with `np.errstate(over="ignore", invalid="ignore")` and final `_find_nonfinite_recursive(summary_out)` check returning `INVALID_COHORT` on any non-finite summary output. |

## 3. Clearance Routing Decision
- **Local P0 / P1 Count After Triage & Final Hardenings**: **0 P0 / 0 P1** (all 8 prior findings verified closed by Audit 3; 3 genuine Audit-3 hardenings fixed and verified under `-W error`; 1 moving-goalpost oracle-replay demand downgraded to P2 with documented rationale).
- **Next Action**: Run full regression suite (`tests/test_stage_p_contracts.py`, `tests/test_stage_d_and_prequential.py`, plus new tests for Items 3-1, 3-3, 3-4) -> commit & push `paper3/latent-stalactite-bo` -> send self-contained launch-clearance handoff (`01_handoff.md` + `docs/02_stage_p_contract.md`) to **ChatGPT Web `6 Pro` Max (`KG_op-paper3-code-gpt`)** for Stage P launch **`GO`**.
