# Neon Surgical Harness Prompt — Track 1: Phase 2 `v2.2` Frozen Dev Protocol & Core Upgrades

Please respond strictly in **English**.

You are implementing **Track 1 (`v2.2` frozen dev protocol & core upgrades)** inside the isolated worktree `/home/erzhu419/.local/state/kg-op/paper8-wt-v22-core` (branch `work/p8-v22-core`).

## 1. Authoritative Specification (Read First)
Read these two files completely before editing any code:
1. `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2_2.json`
2. `ArchiveSubspaceIS/workflow/03_diagnosis/batch_003_phase2_dev_v21/attachments/ArchiveSubspaceIS_R3_delta.md`

Also inspect `ArchiveSubspaceIS/scripts/run_phase2_dev_study.py` (READ-ONLY reference — do NOT modify it!) and `ArchiveSubspaceIS/src/archive_subspace_is/{subspace.py,gates_and_estimators.py,baselines.py}`.

## 2. Strict File Whitelist & Isolation Bans
You may ONLY create or edit these files:
- `ArchiveSubspaceIS/src/archive_subspace_is/subspace.py`
- `ArchiveSubspaceIS/src/archive_subspace_is/gates_and_estimators.py`
- `ArchiveSubspaceIS/src/archive_subspace_is/baselines.py`
- `ArchiveSubspaceIS/src/archive_subspace_is/__init__.py`
- `ArchiveSubspaceIS/scripts/run_phase2_v22_study.py` (NEW file)
- `ArchiveSubspaceIS/tests/test_v22_protocol.py` (NEW file)

**HARD BANS**:
- **DO NOT** touch `MetaPrior_FourPillars/`, `scripts/run_phase1_dev_study.py`, `scripts/run_phase2_dev_study.py`, any existing test file, or `benchmarks/`.
- **DO NOT** open, read, or access `pglib_opf_case300_ieee.m` or any Kenneth French date `>= 2011-01-01`.
- **DO NOT** touch `confirmation_domains.py` or `run_sealed_confirmation.py` (owned by parallel Track 2).
- **Python 3.10.14+ compatibility REQUIRED** (do NOT use `hashlib.file_digest` or `datetime.fromisoformat("YYYYMMDD")`; use chunked `hashlib.sha256()`).
- **ALL existing 152 unit tests MUST remain 100% green without modification!**

## 3. Exact Technical Requirements

### A. Core Library Upgrades (`subspace.py`, `gates_and_estimators.py`, `baselines.py`, `__init__.py`)
1. **`subspace.py`**:
   - Keep `fit_archive_modes(Z_tail, U, max_modes=6)` return signature and behavior **100% bit-exact**.
   - Add `fit_archive_modes_with_cluster_radii(Z_tail, U, max_modes=6, quantile=0.75)` returning `(modes, weights, cluster_q_radii)` where `cluster_q_radii` computes the `quantile` projected radial norm `||Y_i||` using the **original pre-shrinkage, pre-orientation, pre-3.0-cap cluster labels from `_fit_rays`** (exact Round 3 R3_delta requirement for the P1 sensitivity ablation). Re-export in `__init__.py`.
2. **`gates_and_estimators.py`**:
   - Define module constants `V22_PILOT_RADIUS_MULT = 1.45` and `V22_PILOT_RADIUS_CAP = 4.0`. Keep `run_as_dis_estimator(..., radius_mult=1.20)` default backward-compatible so all 152 existing tests pass unchanged, while `v2.2` always passes `radius_mult=1.45` explicitly!
   - Support an optional keyword `pilot_radii: np.ndarray | None = None` in `run_as_dis_estimator` / `_draw_pilot`: when `pilot == "focused"` and `pilot_radii` is provided (shape `(J,)`), rescale each non-zero mode center `m_j` to radius `min(pilot_radii[j], 4.0)` (keeping zero centers at zero, preserving exact-null complement invariance and fresh noise!).
   - Add clean reusable helpers (re-exported in `__init__.py`):
     - `check_replay_ru_inequality(cvar_fitted, cvar_upper, rtol=1e-10)` checking `cvar_fitted <= cvar_upper + rtol * max(1.0, abs(cvar_fitted), abs(cvar_upper))`.
     - `eight_block_ru_reference(losses, n_blocks=8)` splitting an oracle loss vector into 8 disjoint equal blocks and returning `dict(block_lower_mean, block_lower_var, block_upper_mean, block_upper_var, full_cvar, full_se, n_blocks)` (using `weighted_ru_cvar` and `cvar_upper_bracket` on each block).
     - `gaussian_tv_overlap_bound(V_target, U_hat, centers_old, centers_new, pilot_width=0.35)` implementing the exact Round 3 partial-overlap bound: for orthonormal $V, U$, $R = V^\top U$, $S = I - (1 - \sigma^2) R R^\top$, $D^2 = \sum_i \|S^{-1/2} R (c'_i - c_i)\|^2$, returning $2\Phi(D/2) - 1$.
3. **`baselines.py`**:
   - Allow `axis_aligned_archive_dis` to accept explicit `sign_rule` (default backward-compatible) and `radius_mult` (default backward-compatible) kwargs and forward them to `run_as_dis_estimator`!
   - Allow `archive_projected_ce_is` to accept explicit `radius_mult` kwarg (default backward-compatible `1.20`) and forward it to `_draw_pilot` so `v2.2` can run both registered `archive_projected_ce_is` (`1.20`) and radius-matched sensitivity `archive_projected_ce_is_r145` (`1.45`)!

### B. Prospective Frozen `v2.2` Dev Study Runner (`scripts/run_phase2_v22_study.py`)
Model on `run_phase2_dev_study.py` (preserving its atomic JSON writes, cluster `prepare / shard / reduce` CLI, `--smoke`, `--num-shards 96`, `OMP=MKL=OPENBLAS=1`, HiGHS `threads=1`), while implementing **every single requirement** in `protocol_manifest_v2_2.json`:
1. **Seeds & Manifest Lock**:
   - Load and verify `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2_2.json` (`protocol_version == "2.2"`).
   - `SUITE_SEED = 2028`, `SEED = 20261231`, `BOOTSTRAP_SEED = 2026123101`.
2. **Single Frozen Primary & Zero Auto-Challenger Promotion**:
   - `PRIMARY = "focused_G_C_sqrt"` with `sign_rule="G_C_sqrt"`, `pilot="focused"`, `radius_mult=1.45`, `pilot_width=0.35`, `n0=(16,24,24)`, `h_min=(3,4,4)`, `alpha=0.10`, `alpha_rule="fixed"`, `clip_cv=True`.
   - **Prune `focused_G_C_adapt_alpha` completely**.
   - **REMOVE multi-candidate promotion selection**: `v2_2_promotion_scorecard` evaluates `G1–G5` **SOLELY** on `focused_G_C_sqrt`. If `focused_G_C_sqrt` fails any check, `all_passed` MUST be `False` even if an ablation passes.
   - Include clearly labeled ablations (`focused_G_C_adapt` at `1.45`, `focused_G_C_sqrt_p1_q75` using `fit_archive_modes_with_cluster_radii`, `focused_G_C_h344_r120` legacy reference, `M1b_focused_G_C_sqrt`, `focused_G_A_h344`, `focused_G_B_h344`, `archive_projected_ce_is_r145`).
   - **Matched-Axis Fairness (P0-3)**: Both `axis_aligned_matched_rank` and `axis_aligned_tuned_rank` MUST run with `sign_rule="G_C_sqrt"`, `radius_mult=1.45`, `pilot_width=0.35`, `n0=N0_SCHEDULE[B]`, `h_min=H_SCHEDULE[B]`, `alpha=0.10`, `clip_cv=True`!
3. **G1 (Probability & RU Integrity)**:
   - Every aligned cell (9 cells = 3 domains × 3 budgets): `|z| <= 2.58` for `p_raw`, `p_cv`, `target_zero_mass`.
   - Every single replay across all 9 cells: deterministic `check_replay_ru_inequality(L, U)` MUST pass (zero violations).
   - Primary RU bracket via 8-block independent oracle reference (`eight_block_ru_reference` saved in `prepare`): compute separate SEs for `L` and `U` across tasks combining replay variance `s_{X,t}^2 / R_t` and block oracle variance `block_var / 8`, test `z_L <= 2.0` (vs `block_upper_mean`) AND `z_U >= -2.0` (vs `block_lower_mean`). Also store naive full-bank `z_L_full` and `z_U_full` as sensitivity diagnostics.
4. **G2 & G3 (`B=256`, `focused_G_C_sqrt`)**:
   - Direct paired bootstrap (`aligned_bootstrap_draws=2000`, seeded by `BOOTSTRAP_SEED`, resampling whole task/replay structures jointly across arms — never dividing two separate harmonic ratios!):
     - Per-domain `cvar_99` harmonic VRF `LCL95 > 1.0` vs `crude_mc` and vs registered `archive_projected_ce_is` (`1.20`).
     - Cross-domain equal-weight 36-task `cvar_99` harmonic VRF `LCL95 > 1.0` vs `as_dis_sym0_nopilot`.
     - `ieee118` vs `omc_structural_trigger_is` `>= 2.0x` on `p_cv` and `cvar_99`; `kf49` directional interaction vs `omc_structural_trigger_is` and `omc_kf49_pair_intersection` reported prominently.
   - `G3`: `ieee118` and `kf49` harmonic VRF `>= 2.0x` vs matched-geometry `axis_aligned_matched_rank` on `p_raw`, `p_cv`, and `cvar_99` at `B=256`.
5. **G4 (R&S Decisions — Balanced 48-Task KF49 Panel!)**:
   - `ieee118` (12 aligned + 2 near-tie) and `supply80` (12 aligned + 2 near-tie): paired 95% regret diff CI upper `< 0` vs `crude_mc` and `omc_structural_trigger_is` on aligned; near-tie diagnostic only.
   - **`kf49` separate balanced 48-task aligned R&S panel** (6 tasks per each of 8 odd 4-book sign patterns, verified programmatically in `prepare`! Keep the 12-task KF49 scalar panel completely unchanged; shard the 48 KF49 R&S tasks evenly across shards!).
   - **Exact Paired Relative 15% TOST on KF49 48-task panel**: for task $t = 1..48$, $D_t = \bar R_{G,t} - \bar R_{\mathrm{OMC},t}$, $M_t = \bar R_{\mathrm{MC},t}$, $X_{1,t} = D_t - 0.15 M_t$, $X_{2,t} = -D_t - 0.15 M_t$. Require BOTH one-sided paired $t_{0.95, 47}$ upper limits $U_{0.95}(X_1) < 0$ AND $U_{0.95}(X_2) < 0$. Retain `omc_kf49_pair_intersection` prominently in KF49 R&S!
6. **G5 (Exact-Null Safety + Unified Empirical-Shift Conjunction + Partial-Overlap Sensitivity)**:
   - **Exact-Null**: All 27 Theorem 5 analytical certificates `< 1.25`, orthogonality `< 1e-10`, unconditional 200-replay CP-LCL95 `>= 0.95`, 250-replay/stratum `H=k` verification within Theorem 5 & `< 1.25`, **PLUS common-noise pilot-invariance check (`1.20` vs `1.45`)** verifying identical hit vectors & stage-2 estimates over all unconditional null trials AND 1 targeted activating trial per budget from a separate validation stream (never pooled into unconditional counts!).
   - **Empirical Shift (`shift_replays = {"ieee118": 80, "kf49": 320, "supply80": 320}`)**:
     - Split the 320 replays into replay chunks across shards so cluster shards stay well-balanced!
     - On every domain × budget × metric cell (9 × 3 = 27 cells), compute equal-task MC scale $x_a = \frac{1}{T}\sum_t \mathrm{MSE}_{a,t}/\mathrm{MSE}_{\mathrm{MC},t}$ for $a \in \{G, S, Y\}$ (`focused_G_C_sqrt`, `rot_static_dis_nopilot`, `as_dis_sym0_nopilot`), and run **`20,000` paired whole-replay-vector bootstraps** (vectorized NumPy, fixed `BOOTSTRAP_SEED`).
     - Pass iff **$U_{0.95}(x_G) \le 1.25$** AND **either** $U_{0.975}(x_G - 1) < 0$ **or** (both $U_{0.975}(x_G - x_S) < 0$ AND $U_{0.975}(x_G - x_Y) < 0$). Report `x_G`, `x_S`, `x_Y`, worst task, abstention rate, and all UCBs!
   - **Partial-Overlap Sensitivity (P1)**: Sweep angles $\theta \in \{0, 15, 30, 45, 60, 75, 90\}$ degrees on `kf49` and `supply80` (mixing $V_{\mathrm{true}}$ / aligned shift with orthogonal complement), comparing empirical activation probability shift (`1.20` vs `1.45`) against `gaussian_tv_overlap_bound`.
7. **Frozen Transfer-Benefit Predictor (P1)**:
   - Fit ridge logistic regression on `focused_G_C_sqrt` Replay 0 features -> Replays `1..(R-1)` labels (`beats_mc_cvar`), compare directly against simple `H >= h_min` classifier (`auc`, `accuracy`, `positive_vrf_precision`), report sensitivity excluding exact-null controls, and write frozen `feature_names`, `means`, `stds`, `coef`, `intercept`, `threshold=0.5`, `source_code_sha` to `<output_dir>/frozen_transfer_predictor_v22.json`!
   - Also record per-task decomposition of scalar MSE and R&S regret into activated vs abstained contributions for `focused_G_C_sqrt`.

## 4. Verification & Required Tests (`tests/test_v22_protocol.py`)
Write thorough unit/integration tests covering:
1. `fit_archive_modes_with_cluster_radii` (pre-shrinkage labels + bit-exact `fit_archive_modes`).
2. `axis_aligned_matched_rank` / `tuned_rank` receive identical `G_C_sqrt` + `1.45` pilot geometry.
3. `G1` deterministic $L \le U$ check & 8-block reference `z_L, z_U` calculation.
4. `G4` paired relative 15% TOST logic (both pass and fail cases) & 48-task KF49 balance (6 per each of 8 odd sign patterns).
5. `G5` unified empirical-shift conjunction (benign route passes, harmful route passes, `U_95 > 1.25` fails, bad shift failing `U_975` fails) + common-noise exact-null pilot invariance (`1.20` vs `1.45`).
6. **Mandatory Failure-Path Test**: Construct a scorecard input where `focused_G_C_sqrt` fails one gate while `focused_G_C_adapt` passes every gate -> assert `v2_2_promotion_scorecard["all_passed"] is False`!
7. End-to-end `--smoke` run (`prepare -> shard -> reduce`) of `scripts/run_phase2_v22_study.py` writing both `phase2_v22_summary.json` and `frozen_transfer_predictor_v22.json`.

Run full pytest (`pytest -q`) before committing in your worktree (`work/p8-v22-core`) and summarize all files changed and test results concisely in English.
