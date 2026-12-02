# Code Hub Round 3 — Context Carryover & Final Pre-Confirmation Sign-Off Handoff (ChatGPT Web 6 Pro Max)

> **Thread Rollover Carryover Note**: This is a fresh thread for alias `SC-OLH-KG-kill-gpt` rolled over cleanly after the previous thread reached the 10-file attachment cap. Below is the exact carryover state from Rounds 1–2 and the focused Round 3 diff for final cluster launch sign-off.

- **Project**: `SC-OLH-KG` — *Operations Research* (INFORMS Simulation Area) Plan B Pre-Confirmation Audit
- **Frozen Pushed Branch / Commit (`HEAD`)**: `auto/sc-olh-kg-plan-b` @ `b7366a074ddffc96f24aed8635de08f19ac1b34c`
  - Repo URL: `https://github.com/erzhu419/KG_op/tree/b7366a074ddffc96f24aed8635de08f19ac1b34c`
  - Round 3 code diff (`7d4cc284..b7366a07`): ONLY `scripts/run_plan_b_fair_single_slot.py` and `scripts/run_plan_b_facsize_diagnostics.py` (+ committed Round 2 audit docs and Round 3 `node002` receipt). Zero modifications to `SC-OLH-KG/v2_or` or any archived `paper_artifacts/*`.
- **Untouched Sealed Cluster Snapshot (`node002`)**: `SC-OLH-KG/v2_or` SHA-256 = `fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b`
- **Tier-1 Codex (`gpt-6.2-sol ultra`, `read-only`) Verdict on `b7366a074ddffc96f24aed8635de08f19ac1b34c`** (full verbatim report attached as `02_codex_audit.md`): **`P0_COUNT: 0, P1_COUNT: 0, P2_COUNT: 0, OVERALL_AUDIT_VERDICT: PASS`**.

---

## 1. Carryover Summary of Rounds 1 & 2 (All P0s Already Closed)

- **Scientific Scope (Approved in Round 1)**:
  - **Experiment B1** (`scripts/run_plan_b_fair_single_slot.py` -> `v2_or_plan_b_fair_single_slot_v1`):
    - **B1a** (`172` streams $\times \{K=253, 260\}$): Archive-checked deterministic reconstruction of sealed `GP-FTA-ECKG` terminal state, safeguarded single-slot re-nomination (`a_0 >= 0.55` against status-quo reference `j_ref`, NO backup `J_1` discounting), coupled CRN verification (`split="verification"`), and exact `audit_seed` truth audit.
    - **B1b** (`344` cells): Closed-loop co-designed single-slot KG restoring `a_0 >= 0.55` safeguarded nomination under strict `b1b_search -> b1b_verify -> b1b_audit` barriers.
  - **Experiment B2** (`scripts/run_plan_b_facsize_diagnostics.py` -> `v2_or_plan_b_facsize_diagnostics_v1`): `48` exact paired `FACSIZE-Ext` streams $\times$ `5` arms (`Tightened-MarginalKG-p50`, `SingleSlotKG-Trace`, `CascadeKG-Trace`, `SingleSlotKG-ColdTarget`, `CascadeKG-ColdTarget`) isolating stall telemetry, tightened-$\alpha'$, and warm-vs-cold attribution under strict `stage1 -> stage2 -> reduce` barriers.
  - **Read-only `Latent NEI` forensics** (`SC-OLH-KG/workflow/03_diagnosis/plan_b_latent_nei_forensics.md`): Closed in Round 2 (including `16 outer × 128 inner` Sobol draws).
- **Round 2 (`7d4cc284`) Prior Verification Result**: Both Codex (`0/0/0 PASS`) and ChatGPT Web `6 Pro` (`P0_COUNT: 0`, committed in `batch_002.../03_web_diagnosis.md`) confirmed **both Round 1 P0 blockers closed** (B1 full-chain in-memory SHA-256 receipt linkage & TOCTOU closure; B2 762/762 valid + 2,754/2,754 corrupted `gated_verifier_v2.py:527-554` paths + all 2,001 Clopper–Pearson safety classes + Stage 2 full `stage1_receipt_sha256` linkage; 172/172 real archived `sv_*.json` descriptor `manifest_sha256` matches on `node002`).
- ChatGPT `6 Pro` withheld full 4-wave sign-off strictly on **2 bounded P1s + 1 docstring P2**, all closed in `b7366a07` below.

---

## 2. Exact Round 3 Closures in Commit `b7366a074ddffc96f24aed8635de08f19ac1b34c`

| Round-2 Remaining Item | Status | Exact Fix & Verification in `b7366a074ddffc96f24aed8635de08f19ac1b34c` |
| :--- | :---: | :--- |
| **`P1-A`: B1a accepts contradictory losses (`0.900` vs `0.910`) for one shared audit** | **CLOSED** | `scripts/run_plan_b_fair_single_slot.py` (`SHA256 b212ec785e9708f8740e1de568868a24393057a6438e2c8075b469039648c9df`, 154,487 B):<br>• `_validate_audit_fields` (`L700-725`): for certified audits, also enforces `status_quo_loss == deployed_mc_obj` (`abs_tol=1e-12`) and `[0, 1]` bounds on `deployed_mc_viol_prob` and optional `verif_law_viol_prob`.<br>• `_validate_cell("b1a_audit")` (`L848-866`): when both `K=253` and `K=260` certify the exact same deployed policy (`_same_policy`), enforces exact equality across `("status_quo_loss", "deployed_mc_obj", "deployed_mc_viol_prob", "safety_audit_class", "verif_law_viol_prob")`; when both abstain, enforces equal anchor `status_quo_loss` and `audit_calls_executed == verif_law_audit_calls_executed == 0`.<br>• Regression test (`Tamper 0`) and Codex independent reducer test both verified rejection of `0.900` vs `0.910` across `check_barrier`, `run_worker_item` cache reuse, and `reduce_all` before CSV emission. |
| **`P1-B`: Paired $t$-test $p$-value changes with units (21 zeros + 3 values of $10^{-14}$ gave $p=0$ instead of $0.0829599$)** | **CLOSED** | Fixed in BOTH `_paired_vec_stats` (`run_plan_b_fair_single_slot.py:L1737-1750`) and `_paired_stats` (`run_plan_b_facsize_diagnostics.py:L1366-1381`, `SHA256 c2f062bf24a59c276eda29469d6e1a641214bd60f8bd0da51d8690974a1c01c0`, 111,452 B):<br>• Replaced absolute `se <= 1e-15` cutoff with scale-invariant constant-vector check: `scale = float(np.max(np.abs(d)))`, `is_const = (n <= 1) or (scale == 0.0) or (float(np.ptp(d)) <= 1e-12 * scale)`.<br>• Nonconstant vectors with `se > 0.0` compute exact Student-$t$ $p$-value and 95% CI regardless of scale; genuinely constant vectors return `p = 0.0` if nonzero (`scale > 0 and abs(m) > 0`), else `p = 1.0`, with point CI.<br>• Verified in both selftests and independently by Codex: 21 zeros + 3 $\times 10^{-14}$ (as well as $10\times$ and $10^{-50}\times$ rescalings) return exact $p \approx 0.0829598794$ and CIs crossing zero; constant positive/negative/zero vectors return `0.0 / 0.0 / 1.0`. |
| **`P2-1`: Remaining B1a worker docstring (`Reconstruct exact...`)** | **CLOSED** | Qualified `run_b1a_search_cell` docstring (`run_plan_b_fair_single_slot.py:L1114`) to `"Reconstruct archive-checked GP-FTA-ECKG terminal state (D_N, F_N) and compute fair single-slot nominees."`. |

---

## 3. Live `node002` Sealed Selftest Parity (`05_nfs_sealed_selftest_receipt.txt`)
- Remote NFS scripts match frozen `HEAD` (`b7366a07`) byte-for-byte (`b212ec785e97...` and `c2f062bf24a5...`), `v2_or` untouched at `fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b`, all `172/172` real archived `sv_*.json` files verified live, and BOTH `B1 selftest` and `B2 selftest` PASSED on `node002`.

## 4. Requested Sign-Off
Please inspect `git diff 7d4cc284..b7366a07` on GitHub and the attached Codex `02_codex_audit.md`, confirm whether all `P0`/`P1`/`P2` items are closed with zero regressions, and emit final launch sign-off fields:
- `P0_COUNT: <N>`, `P1_COUNT: <M>`, `P2_COUNT: <K>`
- `approve_cluster_launch`: `yes` / `no`
- `disagreement_status`: `aligned` / `minor` / `ping_pong`
- `new_direction_proposed`: `yes` / `no`
- `goal_achieved`: `no` (pre-experiment gate; cluster execution follows immediately)
- `verdict`: `milestone_passed` | `needs_fix`
