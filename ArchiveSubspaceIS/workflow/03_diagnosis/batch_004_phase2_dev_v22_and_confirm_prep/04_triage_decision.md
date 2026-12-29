# Round 4 Triage Decision — `ArchiveSubspaceIS` (`PATH_A_CONDITIONAL_GO`: Freeze Algorithm, Register `confirm_v1.1`, Rehearse, Execute Single-Shot Confirmation)

- **Batch**: `batch_004_phase2_dev_v22_and_confirm_prep`
- **Executed Dev Code SHA**: `b7c90df1c9daf305202fa7dbd33f0c991160a746` (`223/223` tests pass on Python 3.10.12; `run_phase2_v22_study.py` certified **0 P0 / 0 P1 / 0 P2** by independent `read-only` Codex re-audits)
- **Round 4 Dossier Push SHA**: `a3a73cc8b00a2e35c51bc5777376b4387dd43d7e`
- **Review Sources**:
  - Local `read-only` Codex `gpt-6.3-astra @ ultra` audits (`02_codex_reaudit.md`, `02_codex_reaudit_final.md`): `0 P0 / 0 P1 / 0 P2` on `v2.2` runner.
  - ChatGPT Web `6.3 Astra Pro` (max) on reused canonical tab `ArchiveSubspaceIS-code-gpt` (`03_web_diagnosis.md`, `attachments/ArchiveSubspaceIS_R4_delta.md`, `attachments/ArchiveSubspaceIS_R4_probe.py`, 12m8s, `model_downgrade_suspected: false`, `attachment_download_failed: false`): **`PATH_A_CONDITIONAL_GO`**.

---

## 1. Independent Local Verification of `6.3 Astra Pro` Claims

Before accepting any recommendation, Neon executed `attachments/ArchiveSubspaceIS_R4_probe.py --moments-only` locally against `ArchiveSubspaceIS` (11s, exit code 0). Every reported diagnostic replicated to 12 decimal places:

| Quantity (`ieee118`, `seed=2028`, `B=256`, `focused_G_C_sqrt + 1.45`) | `6.3 Astra Pro` Report | Local Verification | Status |
| :--- | :---: | :---: | :---: |
| `ieee118-target-1`: `(m, raw_plugin)` | `(0.157, 0.162)` | `(0.15732, 0.16230)` | **VERIFIED** |
| `ieee118-target-9`: `(m, raw_plugin)` | `(0.952, 1.049)` | `(0.95156, 1.04901)` | **VERIFIED** |
| `ieee118-n2-9`: `(m, raw_plugin)` | `(1.787, 1.999)` | `(1.78671, 1.99897)` | **VERIFIED** |
| `ieee118-n2-9`: `W_low`, `frac(W > 9 | low)`, `share_low` | `3.862`, `2.17%`, `89.46%` | `3.86179`, `2.170%`, `89.455%` | **VERIFIED** |
| `ieee118-n2-9`: `share_small`, `hinge_second_moment_ratio` | `79.43%`, `0.124` | `79.427%`, `0.12415` | **VERIFIED** |
| `ieee118-n2-9`: retrospective family-adjusted lower bound on pop. `p_cv` MSE/MC (`B=128/256/512`) | `1.375 / 1.328 / 1.262` | `1.3749 / 1.3276 / 1.2623` | **VERIFIED** |
| `z = 2.627` two-sided $p$, 27-fold adjusted $p$, 18-test Bonferroni $z$ | `0.00861`, `0.233`, `2.9913` | `0.008614`, `0.23258`, `2.99132` | **VERIFIED** |

Both new theoretical derivations in `ArchiveSubspaceIS_R4_delta.md` were also verified analytically:
1. **Clipped Cross-Fitted Probability CV Lower Bound**: Under conditional IID draws with opposite-fold slope clipped to $[0, 0.01]$, $\operatorname{Cov}_Q(X, C) = V - p(1-p)$ and $n\operatorname{Cov}(\hat p_{\rm cv}, \hat p_{\rm raw}\mid\Pi) \ge 0.99 V$, hence by Cauchy–Schwarz and integration over $\Pi$,
   $$\operatorname{MSE}(\hat p_{\rm cv}) \ge 0.9801\,\operatorname{MSE}(\hat p_{\rm raw}).$$
   The clipped probability CV can reduce population probability MSE by at most `1.99%` — a clean, publishable proposition for the *Operations Research* manuscript explaining why CV cannot rescue partial-overlap probability leakage.
2. **Optimal Projected Density Dichotomy**: Under defensive floor $q \ge \alpha \phi$, minimizing projected second moment yields $q_f^* \propto \phi \max\{\alpha, c\sqrt{\mathbb{E}[f^2 \mid y]}\}$, which genuinely differs between $f = \mathbf{1}_E$ and $f = (L - \eta)_+$. On `ieee118-n2-9`, moderate losses ($0 < L \le \hat\eta$) supplied `79.43%` of raw probability second moment and `0.00%` of the squared fixed-threshold CVaR hinge (`hinge_second_moment_ratio = 0.124`).
3. **Manuscript Precision Correction Adopted**: Drop the loose claim that "47% of hits received weight 10"; report actual pilot-conditioned likelihood-ratio weights (`W_low = 3.862`, `2.17% > 9`, `share_small = 79.43%`, `hinge_second_moment_ratio = 0.124`) as empirical evidence consistent with Theorem 3's leakage mechanism. Also qualify headline claims cleanly (`5.61×` leads common-arm pooled CVaR; structural OMC leads pooled probability `2.68×` vs `2.28×`; pair-intersection OMC attains `0.0521` regret / `71.67×` CVaR on KF49).

---

## 2. Neon Triage Ruling & Release Checklist (`confirm_v1.1` -> Qualifying Rehearsal -> Single-Shot Confirmation)

**Decision**: **ACCEPT `PATH_A_CONDITIONAL_GO` IN FULL.**
- **Freeze algorithmic development permanently**: `focused_G_C_sqrt` (`radius_mult=1.45`, cap `4.0`, `pilot_width=0.35`, `comp_scale=1.15`, `alpha=0.10`, `n0=(16,24,24)`, `h=(3,4,4)`, CV clip `[0, 0.01]`). **NO `v2.3` dev sweep.**
- **Preserve `v2.2` `all_passed = False` and `protocol_manifest_confirm_v1.json` untouched** (and keep `v2.2` `source_provenance()` 100% bit-identical — ZERO edits to any file hashed by `run_phase2_v22_study.source_provenance()`!).
- **Execute the 5 Mandatory Pre-Live Checklist Items in Round 5 (`batch_005_confirm_v11_amendment_and_rehearsal`)**:
  1. **P0-1 (Prospective Amendment Manifest)**: Register `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1_1.json` BEFORE any live access, pinning exact SHA-256 digests of `phase2_v22_summary.json` (`a0b8b530...`), `frozen_transfer_predictor_v22.json` (`3f00c15a...`), `protocol_manifest_v2_2.json` (`bb457d5a...`), `protocol_manifest_confirm_v1.json` (`3173c7f2...`), `05_plan_fidelity_and_integrity_audit.md` (`2cd60bad...`), `03_web_diagnosis.md` (`120e9bef...`), and `ArchiveSubspaceIS_R4_delta.md` (`5217c8bb...`). Bind live unlock strictly to those exact hashes + shared single-run `.sealed_confirmation_v1_reservation.json`.
  2. **P0-2 (Dual Scorecard & Exact `confirm_v1.1` Rules in `confirmation_domains.py` + `run_sealed_confirmation.py`)**:
     - `C1`: Holm at family level `0.05` across the 18 normal two-sided p-values (`6 domain-budget cells × {p_raw, p_cv, target_zero_mass}`), `0` replay RU violations, all 8-block `z_L <= 2.0, z_U >= -2.0`, fail closed on missing statistics; also verify per-replay `p_raw + target_frac_zero_is == mean_weight` on nonnegative `gamma=0` tasks and report `mean_weight` drift from `1.0`.
     - `C2`: At `B=256`, paired `LCL95 > 1.0` for `cvar_99` vs `crude_mc` **and** `archive_projected_ce_is` separately on BOTH domains, vs `as_dis_sym0_nopilot` on equal-domain aggregate, and IEEE `cvar_99 >= 2.0×` vs `omc_structural_trigger_is` (reporting `p_cv` vs `omc` alongside).
     - `C3`: Preserve all 6 matched-axis rotation thresholds (`>= 2.0×` on `p_raw, p_cv, cvar_99` in both domains).
     - `C4`: Preserve IEEE paired 95% regret CI `< 0` vs `crude_mc` & `omc_structural_trigger_is`, and KF49 balanced 48-task relative 15% TOST (`upper_plus < 0, upper_minus < 0`), reporting `omc_kf49_pair_intersection` alongside.
     - `C5`: Preserve all 18 exact-null cells + all controls; require the 20,000-bootstrap unified shift conjunction on **12 cells** (9 KF49 cells + 3 IEEE `cvar_99` cells) while publishing all 6 IEEE `p_raw`/`p_cv` shift cells with original v1.0 pass flags, task-level ratios, and worst days; require complete zero-shot evaluation of both frozen predictors (`ridge` & `H >= h_min`, no undefined labels, no refits).
     - Serialize **BOTH** `confirm_v1_1_scorecard` (binding) AND `confirm_v1_0_original_scorecard` (unamended v1.0 parallel report) from identical immutable outputs, verified on both pass and fail paths in unit tests.
  3. **P0-3 (Disjoint Rehearsal Streams & Qualifying Cluster Rehearsal)**: Separate `--rehearsal` seeds (`20290199 / 2029019901 / 2029019902`) from registered live seeds (`202901 / 20290101 / 20290102`), pass independent `read-only` Codex `P0=0` audit, sync to cluster (still WITHOUT `case300`!), and complete full `--dry-run-dev --rehearsal` (`case57` + authenticated `KF49 1999–2010`, `8/16/16` replays, bound to `frozen_transfer_predictor_v22.json`) verifying `rehearsal_eligible_for_live_unlock == True`.
  4. **P1-1 (Actual Pilot-Conditioned Likelihood-Ratio Leakage & Task-Level Outputs — ZERO Extra Simulator Calls)**: Save compact hit-only `(Y_hits = Z[hit] @ U, loss_hits = loss[hit])` in prepared OPF oracle NPZ plus pilot signed proposal weights & `alpha_eff` per replay, and compute exact `m = E[W|E]`, `W_low`, `share_low`, `frac_W_gt_9`, `share_small`, `hinge_second_moment_ratio`, `delta_eps`, and per-task MSE/VRF breakdown for every IEEE aligned & shift task during `reduce`.
  5. **P1-2 (Rich Zero-Shot Transfer Predictor Reporting)**: Report confusion matrices by domain & shift class (`aligned`, `shift`, `exact_null`), metrics excluding exact nulls, partial-overlap errors, and task-clustered bootstrap uncertainty (grouping the 3 budgets within task), clearly stating the label is CVaR transfer benefit (not probability safety).
- **GO Condition**: ONLY after P0-1..P1-2 pass independent `read-only` Codex `P0=0` audit AND cluster rehearsal returns `rehearsal_eligible_for_live_unlock == True`, stage verified `pglib_opf_case300_ieee.m` (`7ecf056d...`) onto cluster and execute the **single-shot sealed confirmation (`--execute-sealed`)**.
