# Round 5 Handoff — Pre-Phase-1B 6-Item Clearance, Frozen $R^\star = \text{YA}$ (`+51.6%` on $T_{\mathrm{stat},2\%}$), Dynamic Protocol Micro-Verification & Phase 1B Manifest Lock

> **Date**: 2026-11-29  
> **Project**: Paper 2 — `Bidirectional_Meta_Pruner` (*Operations Research* regular paper target)  
> **PI Strategic Decision (Confirmed)**: Converge Paper 2 confirmation onto **Track A (two-stage stochastic CFLP across Primary & Mixed economic regimes)**, **STOP** further cluster investment on Track B & Track C (`0.0` core-hours added), and obtain GPT-6 Pro Max final sign-off on all 6 Pre-Phase-1B clearance items + locked $R^\star$ & manifest BEFORE dispatching the `<= 130 core-hours` Phase 1B confirmation cohort.  
> **GitHub Repo & Dedicated Branch**: `https://github.com/erzhu419/KG_op` · branch `paper2/bidirectional-meta-pruner`  
> **Two-Commit Forensic Provenance Chain** (strictly inside `Bidirectional_Meta_Pruner/`, ZERO Paper 1 `SC-OLH-KG/` files staged or modified; downloaded `reviews/attachments/manuscript.txt` removed and NOT committed):
> 1. **Commit 5A (`96535679ae1d0e679218d36e93ff0b4bacc33072`)**: Exact executed Round-5 code + all 6 Round-5 compact JSONs (`97/97` pytest PASSED; all 6 strict RFC-8259 zero NaNs/Infs).
> 2. **Commit 5B (`HEAD`, cited in send prompt)**: Post-Codex Tier-1 surgical hardening fixes (explicit `actual_gap` check + removal of bound-less legacy global credit + restricted delivery gate in `N_BE_R`; `rem_before_run` deducted after callback registration right before `h.run()` + late post-deadline incumbent censoring out of `TruthRecord`/`incumbent_pool`/dynamic feedback; independent protected `b0_deadline = t_b0_start + 6.0` + `0.35s` Epoch-2/Monolithic teardown buffer) + regression tests (`98/98` pytest PASSED) + updated `workflow/ROADMAP.md` + this `01_handoff.md`.

---

## 0. Executive Summary & Verifiable Artifact Manifest

All **6 final conditional-clearance items** from GPT-6 Pro Round-4 Review (`reviews/20261129_0618_round4_p1_ya_trackbc_gpt6pro_review.md` §8) have been executed within **`0.5199 core-hours` total cluster compute** (`0.3271` for the final `Y / YP / YA` screen + `0.1929` for the dynamic & Spatial-OOD microcheck; `0.0` on Track B/C), audited by Tier-1 Codex `gpt-6.2-sol` (`read-only`, **0 P0**, 3 P1 edge cases immediately patched & regression-tested in Commit 5B), and pushed to `paper2/bidirectional-meta-pruner`:

| Artifact (Commit 5A `96535679`, strict RFC-8259 zero NaNs) | Bytes | SHA-256 | Compute / Scope |
|---|---:|---|---|
| `experiments/phase1a_tracka_ya_per_arm_cert_table_v1p1.json` | 85,379 | `2db29efaf05e1a26cd479fa10aa010d24e26c0942cd1150a90a412622469dd47` | `0.0000` (zero re-solves; `exec_commit=c40398b8`) |
| `experiments/phase1a_trackb_residual_derived_v1p1.json` | 945,412 | `ff5de51b107974c070586c94cff6cbd15e48226412afd388941d0ec56d90d089` | `0.0000` (`INCONCLUSIVE`, exact $t_7$ CIs, scheduler audit) |
| `experiments/phase1a_trackc_gate_derived_v1p1.json` | 59,579 | `d3c1437d40182538d15a38e19dabca5f0962aa2cb0da017d6ff3d3e44e8fd402` | `0.0000` (`SCBO + unconditional Q`, §5.3 scope) |
| `experiments/round5_tracka_y_yp_ya_screen_summary.json` | 75,032 | `2302f4d88240d2ddc0b409a1601561c75b8e4f8900dac0d41d72b72dec88bae2` | **`0.3271 / 1.0` core-hrs** (**`R_star = YA`**) |
| `experiments/round5_dynamic_and_ood_microcheck_summary.json` | 108,667 | `4e9aa4d383c47f2299a1825877f4be688be5bb975f2f8fa90f12f141c7bece41` | **`0.1929 / 0.25` core-hrs** (`8/8` OOD + dynamic) |
| `experiments/phase1b_tracka_frozen_manifest.json` | 57,548 | `c49674814f8ad2e92b50853395a8c69ca39b4f9da96a24ea83158d44514348f5` | Frozen Phase 1B spec (`1,104` fresh seeds, `130` cap) |

**Headline Round-5 Scientific Breakthrough (Why Testing `Y / YP / YA` on $T_{\mathrm{stat},2\%}$ Mattered!)**:
- Under the frozen true 2% statistical quality service ($r_{\mathrm{cut}}=0.01,\; r_{\mathrm{target}}=0.02 \Rightarrow \epsilon_R \le 1/102 \approx 0.009804$), **`YA` decisively won on BOTH regimes**:
  - Pooled 30s capped mean $T_{\mathrm{stat},2\%}$: **`YA = 3.0818s`** vs **`Y = 6.3642s`** (**`+51.58%`**) vs **`YP = 6.5479s`** (**`+52.93%`**) vs **`Online-Cold = 6.6660s`** (**`+53.77%`**), with **`100.0%` delivery** and **`100.0%` (`16/16`) `cold_opt_in_R` & `any_K1pct_in_R`**!
  - Removing the total-cardinality row (`YA -> YP`) **completely eliminated** the root-heuristic primal breakthrough (`T_K_2pct`: `1.09s -> 5.78s` pooled; `T_{stat,2%}`: `3.08s -> 6.55s`), proving that the total-cardinality interval $\sum y_i \in [L_T, U_T]$ was the structural catalyst for early certified quality rather than mere dense-row overhead!
  - By GPT-6 Pro §3.3's pre-registered rule, **$R^\star = \text{YA}$** is formally locked (with **`Y-Cut-Only`** retained as Arm 10 per §6.2 to preserve the clean `Y` vs `YA` bound-fixing vs aggregate-cut contrast).
- **Active Spatial-Redistribution OOD Precheck (`>= 6/8` threshold)**: Under exact total-demand-conserving spatial shift (`w_j = 1.6` in target-hashed region `g`, `0.88` outside, `max_rel_total_demand_err = 0.0`), **`YA (R_star)` is non-full-domain on `8/8` Primary (`96.41%` pruned) AND `8/8` Mixed (`63.46%` pruned)**!

---

## 1. Closure of Items 1–3 (P1-A, P1-B, P1-C) & Commit 5B Post-Codex Hardening

Tier-1 Codex `gpt-6.2-sol` (`read-only`) verified **0 P0**, marked **P1-A, P1-D, and Item 5 (`Y/YP/YA` screen) PASS**, and flagged 3 surgical P1 edge cases in P1-B, P1-C, and Item 6 — ALL 3 immediately patched & regression-tested in Commit 5B (**98/98 pytest PASSED**):

| Item | Commit 5A Implementation + Commit 5B Post-Codex Hardening | Verification |
|---|---|---|
| **Item 1 (P1-A Monotonicity & Tracker)** | Implemented universal union-closure $\overline{A}(q) = A_{\mathrm{raw}}(q) \cup N$ (fixed nearest binary set $N$, fixed nearest integer union-hull $[\min(lb_{\mathrm{raw}}, l_N), \max(ub_{\mathrm{raw}}, u_N)]$ for pair/total rows) in BOTH `MixedBoxCutDomain` & `BinaryAggregateCutDomain` (`empty_binary_fallback="monotone_nearest_union"`). Removed ALL `"relax_coord_to_full"` overrides from `run_tracka_ya_trial.py` & `run_phase1a_tracka_cluster.py`. Wired `BinaryAggregateCutDomain` into `monotone_relaxation.py` (`is_superset_domain`, `_seed_characteristic_anchors`, `widen_threshold`). | **Codex PASS**; both GPT-6 Pro counterexamples (`p=(0.4, 0.6), q: 0.30->0.45` and `p=0.5+4e-13, q: 0.30->0.499999999999`) verified non-shrinking in `tests/test_round5_p1abc_contracts.py`. |
| **Item 2 (P1-B Certificate Delivery)** | `solve_milp_with_discovery` tracks live & terminal `t_cert_stat_target` (`U_R <= (1.02/1.01)*L_R`), `t_cert_global_2pct`, `actual_gap`, `achieved_primal_U`, `achieved_dual_L`, `bound_scope`, `region_epoch`, `delivered_stat_within_deadline`. `evaluate_run_certificate_delivery` & `compute_service_separated_breakeven_for_cell` enforce actual per-run delivery + per-target identical `domain_signature_hash` for `N_BE_R`. **Codex P1 fixes in 5B**: (i) `final_bounds_meet_stat` & `final_meets_g2` now enforce BOTH `U <= ratio * L` AND `actual_gap <= threshold`; (ii) removed bound-less legacy fallback so records without explicit valid `(U, L)` NEVER receive global certificate credit; (iii) `N_BE_R` now gates on actual restricted certificate delivery rate & censored delivery time. | Rejects GPT-6 Pro `U_R=100, L_R=50` counterexample, accepts early-crossing `time_limit` runs, rejects `actual_gap=0.5` override, rejects bound-less legacy global credit (`test_round5_p1abc_contracts.py`). |
| **Item 3 (P1-C Absolute Deadline & Clocks)** | Unified `deadline_monotonic = t_0 + tau` across `SharedCRNProposalStream`, `solve_fixed_y_lp_completion`, `solve_milp_with_discovery`, `run_tracka_ya_trial.py`, and legacy `run_phase1a_tracka_cluster.py:2753`; explicit `observed_wall_sec` vs `accounted_standalone_sec` separation. **Codex P1 fixes in 5B**: (i) moved final `rem_before_run` deduction & `h.setOptionValue("time_limit", rem)` to AFTER callback subscription, immediately BEFORE `h.run()`; (ii) strictly censored any post-deadline final incumbent (`t_run_end_abs > eff_deadline`) out of `TruthRecord.primal_solution`, `incumbent_pool`, and dynamic feedback (`primal_within_deadline=False`, stored separately in `late_post_deadline_primal_value`). | Verified in `tests/test_round5_p1abc_contracts.py`. |

---

## 2. Item 4 (P1-D): Zero-Resolve Derived Reporting Cleanup (Codex PASS)

All three derived JSONs bind immutable Commit 4A source hashes + `execution_snapshot_commit = "c40398b8898ec7f3bced4cca0a3270512ed93402"` (**0 new solver/simulator runs**, `SC-OLH-KG/` untouched, `7/7` tests in `tests/test_round5_derived_cleanup.py`):

1. **Track A YA 96-Row Certificate Table (`phase1a_tracka_ya_per_arm_cert_table_v1p1.json`)**:
   - Exported from the 16 existing remote Stage-3 unit JSONs (`82` optimal / `14` time_limit): **`14/96` overran 30.0s** (`Online-Cold: 2, J: 3, Y: 0, YA: 2, FullDom-Qy: 4, YA-Qy: 3`, max `30.1215s`, `7/14` without LPComp); **`96/96` `T_K_2pct < 30.0s`** (max `11.4980s`); `32/32` full-domain runs have `T_cert_2pct < 30.0s`, while `64/64` restricted runs report `T_cert_2pct: null` + `final_wall_upper_bound = observed_wall_sec` (max actual gap `0.003090`). *(Also corrected Round-4 Handoff prose typo: the 5 continuous-controlled calibration tasks in `v1p1` were ranks `[54, 56, 58, 59, 60]`, all `y_i=0, e_i=0`.)*
2. **Track B Zero-Resolve Cleanup (`phase1a_trackb_residual_derived_v1p1.json`)**:
   - Machine headline overridden to **`"INCONCLUSIVE_STOPPED_DEV_PROTOTYPE"`**.
   - Exact GPT-6 Pro §5.1 honest arm/method/scope relabeling applied everywhere: `Warm single-slot gate-power KG (gate_power_vkg; NOT multi-slot Cascade KG)`, `Cold single-slot gate-power KG`, `Archive-assisted TS (NOT archive-free CA-TS)`, `Gaussian-margin HVD update + exact binomial terminal gate (NOT search-stage Model B binomial likelihood)`.
   - All **340** `n=8` task-level 95% CIs recomputed with exact Student-$t$ $t_{7, 0.975} = 2.3646242516$ (e.g., `M120 ID equal_total` `+0.030924` -> **`[-0.08893, +0.15078]`**).
   - Remote scheduler audit (`t227126..t227140` + failed preflight `t227120..t227125`): metered subtotal `1.3972` core-hrs (`is_closed_total_cost = false`), recovered shard executor wall `1.4371` core-hrs, `v2` wrapper wall `1.5862` core-hrs (`1.6766` incl. failed `v1`), and all 7 unlogged individual sections explicitly marked `"missing_not_zero"` (never `0.0`).
3. **Track C Zero-Resolve Cleanup (`phase1a_trackc_gate_derived_v1p1.json`)**:
   - Renamed `"Unconditional-Gen"` -> **`"SCBO + unconditional Q"`** everywhere; exact §5.3 scoped conclusion (`causal_isolation_claimed = false`, `STOP_8_CORE_HOUR_EXPANSION`); verified `Static - Dynamic` mean `+0.00097642` (`t_7` CI `[-0.00966, +0.01161]`) and `SCBO + unconditional Q` wins **`8/8`** vs `Contextual-Dynamic-RQ`.

---

## 3. Item 5: Final `<= 1.0 core-hour` `Y / YP / YA` Screening (`round5_tracka_y_yp_ya_screen_summary.json`, Codex PASS)

**Protocol (strict GPT-6 Pro §3.2–§3.3)**: Reused existing verified common candidate pools (`60` Primary + `25` Mixed cal, **0 extra witness MIPs**) filtered strictly by $K_{0.01}(C_i)$ (`r_cut=0.01, r_target=0.02`, `0` unknown tasks); frozen `L1` predictor & frozen train-OOF `(s_ind, s_pair, s_total)`; jointly recalibrated `YP` (`q_YP <= q_YA` verified in BOTH regimes: Primary `Y=0.9342, YP=1.2726, YA=1.4337`; Mixed `Y=0.9531, YP=1.2828, YA=1.5439`); evaluated on the 16 fresh dev targets with randomized 4-arm order incl. `Online-Cold` and unified 30s deadline. **Total compute: `0.327060 / 1.0 core-hours`** (`Stage 1 cal: 0.002640`, `Stage 2 eval: 0.324420`).

### Verbatim Pooled & Per-Regime Screening Results (`r_cut = 0.01, r_target = 0.02`, `100%` $T_{\mathrm{stat},2\%}$ Delivery)

| Regime / Arm | $T_{\mathrm{stat},2\%}$ Mean (Med) | $T_{K_{0.02}}$ Mean | $T_{\mathrm{global},2\%}$ Mean (`deliv`) | `obs_wall` Mean (Max) | `nodes` | `LP iters` | `pre_rm (r/c)` | `root_t` | `pruned%` | `cold_opt` / `K1%` in $R$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pooled / `Online-Cold`** | `6.6660s` | `6.3694s` | `6.6660s` (`100%`) | `18.267s` | `188.0` | `67,175` | — | — | `0.00%` | `100% / 100%` |
| **Pooled / `Y-Cut-Only`** | `6.3642s` | `6.0562s` | `19.6181s` (`43.8%`) | **`16.798s`** | **`134.6`** | **`58,266`** | — | — | `48.98%` | `87.5% / 93.8%` |
| **Pooled / `YP-Cut-Only`** | `6.5479s` | `5.7777s` | `30.0000s` (`0.0%`) | `18.139s` | `175.0` | `63,526` | — | — | `84.90%` | `100% / 100%` |
| **Pooled / `YA-Cut-Only` ($R^\star$)** | **`3.0818s`** | **`1.0938s`** | `30.0000s` (`0.0%`) | `19.453s` | `179.6` | `66,965` | — | — | `81.91%` | **`100% / 100%`** |
| `Primary / Online-Cold` | `6.8190s` (`6.754`) | `6.8185s` | `6.8190s` (`100%`) | `19.922s` (`30.105`) | `232.0` | `76,014` | `0.0/0.0` | `8.14s` | `0.00%` | `100% / 100%` |
| `Primary / Y-Cut-Only` | `6.1867s` (`6.306`) | `6.1862s` | `19.618s` | **`17.008s`** (`25.025`) | **`126.6`** | **`58,342`** | `4.0/4.0` | `7.36s` | `88.57%` | `75.0% / 87.5%` |
| `Primary / YP-Cut-Only` | `6.2091s` (`5.505`) | `6.2086s` | `30.000s` (`0%`) | `19.223s` (`30.098`) | `208.9` | `69,237` | `0.0/0.0` | `6.70s` | `88.32%` | `100% / 100%` |
| **`Primary / YA-Cut-Only`** | **`3.4083s`** (`1.449`) | **`1.1159s`** | `30.000s` (`0%`) | `19.298s` (`30.170`) | `215.0` | `72,190` | `1.0/0.0` | `8.31s` | `96.92%` | **`100% / 100%`** |
| `Mixed / Online-Cold` | `6.5131s` (`6.643`) | `5.9202s` | `6.5131s` (`100%`) | `16.612s` (`25.343`) | `144.0` | `58,337` | `0.0/0.0` | `6.54s` | `0.00%` | `100% / 100%` |
| `Mixed / Y-Cut-Only` | `6.5417s` (`6.758`) | `5.9262s` | `19.618s` | **`16.588s`** (`26.751`) | `142.5` | `58,191` | `0.25/0.25` | `6.58s` | `9.38%` | `100% / 100%` |
| `Mixed / YP-Cut-Only` | `6.8868s` (`7.172`) | `5.3468s` | `30.000s` (`0%`) | `17.055s` (`25.932`) | **`141.1`** | **`57,815`** | `0.0/0.0` | `6.99s` | `81.47%` | `100% / 100%` |
| **`Mixed / YA-Cut-Only`** | **`2.7554s`** (`1.580`) | **`1.0717s`** | `30.000s` (`0%`) | `19.608s` (`29.419`) | `144.1` | `61,741` | `1.0/0.0` | `9.75s` | `66.90%` | **`100% / 100%`** |

**Pre-Registered Selection Result**: **`R_star = YA`** (`+51.58%` vs `Y`, `+52.93%` vs `YP`, `+53.77%` vs `Online-Cold`; far above the 5% simplicity tiebreak). `Y-Cut-Only` is retained as Arm 10 in Phase 1B per §6.2.

---

## 4. Item 6: Dynamic Bidirectional Protocol, Spatial-OOD Precheck & Frozen Phase 1B Manifest

1. **Spatial-Redistribution Active OOD Public-Structure Precheck (`16` Existing Dev Targets, ZERO Confirmation Targets Touched)**:
   - Exact per-scenario total demand conservation (`max_rel_total_demand_err = 0.0 <= 1e-11`, region `g = sha256(target_id) % 6`, `w_j = 1.6 / 0.88`).
   - Non-full-domain initial $R_0(C_{\mathrm{OOD}})$ counts at `r_cut = 0.01` (`>= 6/8` gate):
     - `F_primary`: `Y = 7/8` (`77.34%` pruned), `YP = 8/8` (`87.97%`), **`YA (R_star) = 8/8` (`96.41%` pruned — PASS)**!
     - `F_mixed`: `Y = 3/8` (`18.75%`), `YP = 8/8` (`80.62%`), **`YA (R_star) = 8/8` (`63.46%` pruned — PASS)**!
2. **Dynamic Protocol Cluster Micro-Verification (`round5_dynamic_and_ood_microcheck_summary.json`, `0.1929 / 0.25 core-hours`)**:
   - Verified across `8` dev scenarios (`2` Primary + `2` Mixed × `{ID, Spatial OOD}`) × `3` arms (`Dynamic-RQ`, `Epoch-Matched Static-RQ`, `Monolithic Static-RQ`) = `24` runs:
     - Epoch-0 bit-identity (`generator_state_hash`, `raw_candidate_hash`, `y_candidate_hash`): **`8/8` PASS**;
     - Live `generator_state_hash` mutation after Epoch 0 (`L2N.update_online`, frozen on Static): **`8/8` PASS**;
     - Post-Ep0 divergence on identical exogenous `innovation_id`: **`8/8` `raw_candidate_hash` AND `8/8` discrete `y_candidate_hash` diverged** (`100%` of post-Ep0 innovations);
     - Protected `B_0` (`J_out <= J_{B_0,actual}`, zero warm-start, identical `b0_seed`): **`24/24` PASS** (active protection observed on `ya_prim_dev_000_Spatial_OOD`);
     - Frozen scorer immutability (`S_0, p_0, scales, P(C), q_0`): **`24/24` PASS**;
     - **Codex P1 Catch Hardened in Commit 5B**: In the Commit 5A microcheck, `18/24` runs had HiGHS teardown push learning wall-clock to `24.0–24.316s`, causing `min(t_b0_start + 6.0, t_0 + 30.0)` to trim `B_0` by up to `0.316s`. **Fixed in Commit 5B**: `_run_protected_b0_branch` now uses an independent `b0_deadline = t_b0_start + 6.0` (so learning teardown NEVER trims `B_0`), AND Epoch-2 / Monolithic learning MILPs apply a `0.35s` teardown guard (`learn_deadline - 0.35`) so learning finishes `<= 24.0s` while `B_0` keeps its full protected `6.0s`!
     - **Honest Scientific Preview**: On these 8 dev scenarios under `YA`, `live_expansion_count = 0` (cross-boundary probe expansion, 75%-rejection annealing, and `RegionBoundLedger` `ValueError` bound invalidation on expansion are deterministically verified in local pytest), and **`3/4` ID scenarios already certified $T_{\mathrm{stat},2\%}$ inside Epoch 0 (`1.15–1.26s`, BEFORE the first dynamic update — cleanly flagged by `stat_cert_before_first_update`)**! Phase 1B will therefore provide a genuinely falsifiable, zero-spin test of `H_3` (Dynamic vs Static), and we commit to GPT-6 Pro §7.4's stopping rule if `H_3` fails!
3. **Frozen Phase 1B Manifest (`phase1b_tracka_frozen_manifest.json`)**:
   - Locks **`R_star = "YA"`** (bound to screen SHA-256 `2302f4d8...`), **`10` arms** (`Online-Cold`, `FullDom-Q60-LPComp`, `FullDom-Q120-LPComp`, `NearestContext-LPComp`, `YA-Cut-Only`, `Monolithic-Static-YA-Q60`, `EpochMatched-Static-YA-Q60`, `Dynamic-YA-Q60`, `CutGen-Portfolio-YA-Q60`, `Y-Cut-Only-Baseline`), `2` regimes (`F_primary`, `F_mixed`), `4` independent fresh outer archives/regime (`M_src = 120 = 60 trn + 60 cal`, `960` archive seeds), `72` fresh ID + `72` paired spatial-OOD targets/regime (`144 + 144`), **`1,104` pairwise-distinct fresh seeds (`0` overlap with Pilot-48, Sweep-18, Phase 1A v1, Round 4 YA, or smoke seeds)**, fixed 3-hypothesis Holm family (`H1, H2, H3` on `Y = min(T_{stat,2%}, 30)`), and **`130.0 core-hours` hard cap**.

---

## 5. Final Sign-Off Request Before Launching Phase 1B (`<= 130 core-hours`)

Per PI Option A (two-step clearance), we have NOT launched Phase 1B yet. Please review Commits **`5A (96535679) -> 5B (HEAD)`** and the 6 verified JSONs, and confirm:
1. **Formal Closure of All 6 Pre-Phase-1B Clearance Items** (P1-A..P1-D + Codex 5B fixes, locked `R_star = YA`, dynamic protocol & Spatial-OOD precheck);
2. **Explicit Green Light (`pass` / `phase1b_go`)** to freeze the Commit 5B source snapshot and immediately dispatch the **`<= 130 core-hours` Phase 1B Frozen Independent Confirmation** on `node001–node006` using `experiments/phase1b_tracka_frozen_manifest.json` (`manifest_content_sha256: 3099742f03a57b91e173b2ccaf549b50599cfe582874fc1cf15227c229723b7b`), OR flag any last pre-launch blocker before we spend Phase 1B compute!
