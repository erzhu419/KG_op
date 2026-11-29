# Round-8 Phase 1B Track A Confirmatory Results, Ledger Audit & Strategic OR Fork Handoff

> **Audit Scope**: Full `11,520`-arm-run Phase 1B Track A confirmatory execution (`phase1b_tracka_v2`), full IEEE-754 budget/receipt reconciliation (`111.35977146 / 130.0 core-hours`), exact Welch–Satterthwaite -> IUT -> Holm confirmatory verdicts (**none of `H_1`, `H_2`, `H_3` rejected for `Dynamic-RstarQ`**), deep mechanism diagnosis, and strategic *Operations Research* (OR) manuscript direction decision.  
> **GitHub Branch**: `https://github.com/erzhu419/KG_op/tree/paper2/bidirectional-meta-pruner`  
> **Executed Frozen Code Snapshot**: `23d74a8057858202526b7c5e568592ad88d28add` (Round-7A signed `phase1b_stage3_go`; `0` core modules modified since launch!).  
> **Launch Binding Receipt**: `e6fb86103bc7ab548e0f7a3260b59ca261a3f933` (`phase1b_tracka_launch_binding.json`, file SHA-256 `0c6a7de0d168da75c2380da2e850fe6b73b1c5e504fe271faf015b69f12e32ed`).  
> **Historic Scientific Manifest**: `experiments/phase1b_tracka_frozen_manifest.json` (`c4967481...`, content `3099742f...`, **100% untouched**).  
> **Key Committed Artifacts in This Round**:
> - `experiments/phase1b_tracka_confirmation_summary.json` (`33,623 B`, authoritative cluster-side `aggregate` output)
> - `experiments/phase1b_tracka_v2_diagnostics.json` (`127,810 B`, full mechanism, quantile, per-archive, `N_BE`, and secondary Welch–Satterthwaite diagnostics)
> - `experiments/phase1b_tracka_v2_settled_ledger.json` (final settled admission ledger)
> - `experiments/phase1b_tracka_v1_attempt1_aborted_ledger.json` & `phase1b_tracka_v1_attempt1_failure_latch.json` (preserved Attempt-1 forensic archive)
> - `reviews/20261129_1330_round7a_teardown_buffer_amendment_gpt6pro_review.md` (Round-7A `phase1b_stage3_go` sign-off)
> - `workflow/03_diagnosis/batch_009_round8_phase1b_tracka_confirmation/02_codex_audit.md` (Tier-1 Codex read-only numerical/ledger truth audit)

---

## 1. Executive Summary: Clean Execution, Complete Health Pass & Brutally Honest Confirmatory Verdict

1. **Execution & Health Gate (`100% PASS`)**:
   - All **`11,520 / 11,520`** arm-runs (`1,152 / 1,152` target blocks = `2` regimes $\times$ `4` outer archives $\times$ `72` fresh targets $\times$ `2` ID/Spatial-OOD slices $\times$ `10` arms) executed cleanly on `node001–node006` (`CPU-only`, `vram=0`, single-threaded HiGHS & PyTorch) under the single uniform Round-7A execution snapshot (`23d74a80`, `LEARNING_TEARDOWN_BUFFER_SEC = 2.00s`, `learning_work_cutoff = 22.00s`, full `6.0s` protected $B_0$, `30.0s` total service horizon).
   - **`all_health_gates_ok = true`**: `0` missing keys, `0` `budget_contract_failed`, `0` invalid 30s results, `0` shard failures, `failure_latch_tripped = false`, `23 / 23` shard receipts covering exact disjoint ranges (`[0,960)`, `[0,288)`, `[0,8)`, `[0,1152)`), `execution_audit` persisted in **`11,520 / 11,520`** arm JSONs, `original_model_feasible` in **`11,520 / 11,520`**, `b0_pathwise_protected` in **`4,608 / 4,608`**, `scorer_immutable_ok` in **`6,912 / 6,912`** (`6` scorer-bearing arms $\times$ `1,152` blocks), `q_YP <= q_YA` and `q120_distinct_from_q60` verified on **`8 / 8`** archives, and Paper 1 cluster paths untouched (`stat` timestamps unchanged: `1792191582`, `1793019320`).
   - **Pre-$B_0$ Boundary & Service-Horizon Timing**:
     - `b0_start_rel_sec` across all `4,608` $B_0$-arm runs: `min = 11.3033s`, `P50 = 22.1508s`, `P90 = 22.4249s`, `P95 = 22.5989s`, `P99 = 22.8962s`, **`max = 23.294351s < 24.0000s`** (`0.7056s` margin below `24.0s` on the worst tail across all `4,608` runs; `0` violations).
     - `observed_wall_sec` across all `11,520` arm-runs: `P50 = 28.6845s`, `P90 = 30.1697s`, `P99 = 30.4932s`, **`max = 31.46033s`** (reflecting HiGHS post-deadline solver teardown whose late state is strictly quarantined by `R5-1` atomic $S_{\le D}$ rollback; `valid_30s_service_result = True` certifies strict in-budget credit and `b0_start + 6.0 <= 30.0`, not a hard OS preemptive 30.0s wall-clock ceiling).
     - Note wording precision per Round-7A review: the `2.00s` buffer was revised uniformly across all 4 $B_0$-protected arms based solely on runtime latency / reservation failure evidence, without conditioning on algorithm performance or significance, and **100%** of confirmatory results come from this single revised execution version (zero Attempt-1 Stage-3 rows mixed in).

2. **Full IEEE-754 Campaign Budget Reconciliation (`111.35977146 / 130.0 core-hours`, Round-7 P2 Closed)**:

| Component | Shards / Coverage | Failures / BF | Exact Billable (`eff_workers * wall`, h) | Notes |
|---|---|---:|---:|---|
| Stage 1A (`stage1-archive`, reused from v1) | `6 / 6`, `[0, 960)` | `0 / 0` | `7.29533558` | Exact disjoint `[0,960)` |
| Stage 1B (`stage1-target-ref`, reused from v1) | `6 / 6`, `[0, 288)` | `0 / 0` | `2.78301053` | Exact disjoint `[0,288)` |
| Stage 2 (`stage2-fit-cal`, reused from v1) | `5 / 5`, `[0, 8)` | `0 / 0` | `0.05027896` | `24` split `.pkl` (`Q120` & `NN120` isolated) |
| **Attempt-1 Aborted Stage-3 Carryover** (`v1` archived) | `t227237/238/240` (`t227239` queued-cancelled) | Archived `failed_health_gate` (`bf=10`) | **`9.10104525`** | Official Round-7A carryover (`eff*wall`); disclosed Attempt-1 declared-slot upper bound = `20.93348117h` (no claim on whole-campaign declared-slot `< 130h`) |
| Stage 3 (`stage3-eval`, clean `v2`) | `6 / 6`, `[0, 1152)` | `0 / 0` | `92.13010114` | `[0,16) 1.2036h`, `[16,256) 19.3909h`, `[256,496) 19.5125h`, `[496,768) 22.1640h`, `[768,1136) 28.5890h`, `[1136,1152) 1.2701h` |
| **23-Shard Sum (`v2` work dir)** | `23 / 23` | `0 / 0` | `102.25872621` | `completed_items_subtotal = 99.35824033h` |
| **Authoritative Campaign Total (`23-shard + Attempt-1`)** | **100% Settled (`active=0`)** | **`0` in `v2`** | **`111.35977146 / 130.0000`** | **Headroom `18.64022854h`**; full IEEE-754 sum diff = `0.000e+00` (`ledger_field` diff `1.42e-14`), `admission_ledger_reconciled_ok = true` |

3. **Pre-Specified Confirmatory Primary Hypothesis Family (`H_1`, `H_2`, `H_3` for `Dynamic-RstarQ`) — NONE REJECTED (`all_three_hypotheses_confirmed = False`)**:
   - Under the exact frozen one-sided Welch–Satterthwaite paired studentized $t$-test $\rightarrow$ IUT $\rightarrow$ Holm step-down procedure (FWER $\alpha = 0.05$, $\ge 10\%$ practical relative reduction on equal-weighted pooled ID $Y = \min(T_{\mathrm{stat},2\%}, 30\text{s})$, $n_P = n_M = 72$ targets, $4$ outer archives/regime):
     - **`H_1` (`Dynamic-RstarQ` vs `{FullDom-Q120-LPComp, NearestContext-LPComp}`)**: **NOT REJECTED** (`p_IUT = 0.996332`, Holm adj `p = 1.0`, min rel improvement **`-22.07%`**). `Dynamic-RstarQ` (`6.609s`) only marginally edged `FullDom-Q120-LPComp` (`7.175s`, `+7.88%`, `T = +1.38`, `p = 0.0850`) and **lost significantly to `NearestContext-LPComp`** (`5.414s`, `-22.07%`, `T = -2.72`, bootstrap 95% CI `[-2.066, -0.397]`).
     - **`H_2` (`Dynamic-RstarQ` vs `Rstar-Cut-Only` [`YA-Cut-Only`])**: **NOT REJECTED** (`p_IUT = 0.999995`, Holm adj `p = 1.0`, rel improvement **`-28.48%`**). **`YA-Cut-Only` (`5.144s`) crushed `Dynamic-RstarQ` (`6.609s`)** (`T = -4.59`, bootstrap 95% CI `[-2.084, -0.856]`).
     - **`H_3` (`Dynamic-RstarQ` vs `{Monolithic-Static-RstarQ, EpochMatched-Static-RstarQ, CutGen-Portfolio}`)**: **NOT REJECTED** (`p_IUT = 0.994426`, Holm adj `p = 1.0`, min rel improvement **`-14.31%`**):
       - vs `Monolithic-Static-RstarQ` (`8.429s`): `Dynamic` won by `+1.820s` (`+21.59%`, `T = +6.99`, `p = 4.96e-11`, CI `[+1.315, +2.317]`) — **HOWEVER**,
       - vs `EpochMatched-Static-RstarQ` (`6.701s`): `Dynamic` (`6.609s`) differed by only `+0.092s` (`+1.37%`, `T = +0.92`, **`p = 0.1795`**, CI `[-0.089, +0.289]`) — **statistically indistinguishable!**
       - vs `CutGen-Portfolio` (`5.782s`): `Dynamic` **lost significantly** by `-0.827s` (`-14.31%`, `T = -2.57`, CI `[-1.443, -0.193]`).
   - **`all_three_hypotheses_confirmed = False`**. Per our frozen stopping discipline, **all claims of `Dynamic-RstarQ` superiority on $T_{\mathrm{stat},2\%}$ are permanently stopped.**

---

## 2. Complete 10-Arm Confirmatory Results Tables (`n = 288` Runs / Cell / Arm)

### 2.1 Exchangeable ID Slices (`F_primary__ID` & `F_mixed__ID`, $T_{\mathrm{stat},2\%}$ Applicable)

| Arm (`resolved_ya_label`) | `F_primary` ID `Y` mean / med (s) | `F_primary` `deliv_stat` | `F_mixed` ID `Y` mean / med (s) | `F_mixed` `deliv_stat` | **Pooled ID `Y` (s)** | Pooled ID `T_K,2%` (s) | ID `deliv_global` (`P / M`) | ID `N_BE_stat` vs Cold (`P / M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Rstar-Cut-Only` (`YA-Cut-Only`)** | `6.339 / 2.722` | **`100.0%`** | **`3.949 / 2.429`** | **`100.0%`** | **`5.144`** | `2.287` | `0.0% / 0.0%` | **`346 / 548`** |
| **`NearestContext-LPComp`** | **`6.050 / 6.038`** | **`100.0%`** | `4.779 / 3.995` | **`100.0%`** | **`5.414`** | **`0.713`** | **`100.0% / 100.0%`** | **`334 / 639`** |
| `CutGen-Portfolio` (`YA-Q60`) | `7.232 / 3.253` | `94.4%` | `4.331 / 2.450` | `98.3%` | `5.782` | `2.111` | `87.2% / 89.6%` | `Not dom.` |
| `Dynamic-RstarQ` (`Dynamic-YA-Q60`) | `7.148 / 3.319` | `91.3%` | `6.070 / 2.896` | `95.5%` | `6.609` | `1.003` | `8.3% / 30.2%` | `Not dom.` |
| `EpochMatched-Static-RstarQ` | `7.246 / 3.289` | `91.0%` | `6.156 / 2.879` | `94.8%` | `6.701` | `1.063` | `5.2% / 27.4%` | `Not dom.` |
| `FullDom-Q60-LPComp` | `7.780 / 6.358` | `99.7%` | `6.255 / 4.575` | `99.7%` | `7.017` | `1.776` | `99.7% / 99.7%` | `Not dom.` |
| `FullDom-Q120-LPComp` | `8.395 / 6.560` | `99.3%` | `5.954 / 4.736` | `99.3%` | `7.175` | `1.955` | `99.3% / 99.3%` | `Not dom.` |
| `Monolithic-Static-RstarQ` | `9.837 / 7.169` | `91.3%` | `7.020 / 5.794` | `99.0%` | `8.429` | `1.119` | `5.6% / 27.8%` | `Not dom.` |
| `Y-Cut-Only-Baseline` | `13.792 / 13.424` | `100.0%` | `9.662 / 8.221` | `100.0%` | `11.727` | `10.743` | `19.8% / 22.2%` | `3,758 / 31,622` |
| `Online-Cold` | `14.546 / 15.079` | `100.0%` | `9.762 / 8.615` | `100.0%` | `12.154` | `11.504` | `100.0% / 100.0%` | *(baseline)* |

*(All 10 arms have `original_model_feasible_rate = 100.0%`; all 4 $B_0$-protected arms have `b0_pathwise_protected_rate = 100.0%`. Mean actual 120-instance offline archive + Stage-2 wall cost: `2,831.58s` on `F_primary`, `3,180.85s` on `F_mixed`. Arms with `< 100.0%` ID delivery are strictly marked `"Not dom."` on `N_BE_stat` against `100.0%`-delivering `Online-Cold`.)*

### 2.2 Non-Exchangeable Spatial OOD Slices (`F_primary__Spatial_OOD` & `F_mixed__Spatial_OOD`)

Per our explicit exchangeability contract, **`T_stat_2pct_capped_mean`, `delivered_stat_2pct_rate`, and `N_BE_stat_quality` are strictly `"not_applicable"` on all Spatial OOD slices** (`is_exchangeable_id = false`):

| Arm | `F_primary` OOD `T_K,2%` mean / med (s) | `F_mixed` OOD `T_K,2%` mean / med (s) | **Pooled OOD `T_K,2%` (s)** | OOD `hit_K,2%` (`P / M`) | OOD `deliv_global` (`P / M`) | OOD `rel_gap_to_L_ref` mean (`P / M`) | OOD `gap <= 1%` (`P / M`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`NearestContext-LPComp`** | **`1.296 / 0.655`** | **`0.775 / 0.513`** | **`1.036`** | **`100% / 100%`** | **`99.7% / 100%`** | `0.00069 / 0.00028` | `98.6% / 100%` |
| `EpochMatched-Static-RstarQ` | `1.505 / 1.020` | `1.125 / 0.681` | `1.315` | `100% / 100%` | `2.8% / 24.7%` | `0.00277 / 0.00172` | — |
| `Dynamic-RstarQ` | `1.527 / 1.021` | `1.116 / 0.689` | `1.322` | `100% / 100%` | `6.6% / 29.5%` | `0.00275 / 0.00171` | `96.5% / 99.3%` |
| `Monolithic-Static-RstarQ` | `1.652 / 1.015` | `1.248 / 0.678` | `1.450` | `99.7% / 100%` | `3.1% / 24.0%` | `0.00174 / 0.00049` | — |
| **`Rstar-Cut-Only` (`YA-Cut-Only`)** | `2.403 / 2.110` | `1.913 / 1.548` | `2.158` | **`100% / 100%`** | `0.0% / 0.0%` | **`0.00041 / 0.00026`** | **`100% / 100%`** |
| `CutGen-Portfolio` | `2.471 / 2.139` | `1.877 / 1.564` | `2.174` | `99.7% / 100%` | `81.9% / 83.0%` | `0.00316 / 0.00136` | `94.1% / 99.7%` |
| `FullDom-Q60-LPComp` | `3.385 / 0.966` | `2.366 / 0.711` | `2.876` | `100% / 100%` | `100% / 99.3%` | `0.00065 / 0.00046` | — |
| `FullDom-Q120-LPComp` | `3.923 / 1.153` | `1.954 / 0.652` | `2.939` | `99.0% / 100%` | `98.6% / 100%` | `0.00093 / 0.00037` | — |
| `Y-Cut-Only-Baseline` | `13.476 / 13.597` | `8.262 / 7.031` | `10.869` | `100% / 100%` | `15.6% / 20.8%` | `0.00035 / 0.00034` | `100% / 100%` |
| `Online-Cold` | `14.618 / 15.260` | `9.416 / 9.069` | `12.017` | `100% / 100%` | `100% / 100%` | `0.00033 / 0.00022` | `100% / 100%` |

### 2.3 Per-Archive Replicability Across All 8 Independent Outer Archives (ID $Y$, s)

| Arm | `Prim_0` | `Prim_1` | `Prim_2` | `Prim_3` | `Mix_0` | `Mix_1` | `Mix_2` | `Mix_3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Rstar-Cut-Only` (`YA`)** | **`5.50`** | `6.76` | `6.52` | **`6.58`** | **`5.11`** | **`3.61`** | **`3.30`** | **`3.77`** |
| **`NearestContext-LPComp`** | `5.57` | **`5.40`** | **`6.48`** | `6.75` | `6.05` | `4.93` | `3.93` | `4.20` |
| `CutGen-Portfolio` | `7.99` | `6.43` | `6.46` | `8.04` | `4.84` | `4.22` | `3.75` | `4.51` |
| `Dynamic-RstarQ` | `7.64` | `6.63` | `6.99` | `7.33` | `8.50` | `5.42` | `4.94` | `5.42` |
| `EpochMatched-Static` | `7.66` | `6.89` | `7.00` | `7.44` | `8.78` | `5.17` | `5.20` | `5.48` |
| `Monolithic-Static` | `9.72` | `8.41` | `10.11` | `11.10` | `9.05` | `6.89` | `5.77` | `6.37` |
| `Y-Cut-Only-Baseline` | `13.46` | `13.30` | `15.23` | `13.18` | `12.83` | `9.62` | `7.93` | `8.26` |
| `Online-Cold` | `13.57` | `14.02` | `15.89` | `14.71` | `12.64` | `9.73` | `8.01` | `8.67` |

---

## 3. Deep Mechanistic Diagnosis (4 Sharp Empirical Laws Exposed by `11,520` Runs)

1. **Law 1 — Combinatorial Set Geometry Dominates Conformal Localization (`YA >> Y`, Secondary Descriptive Welch–Satterthwaite Tests)**:
   - Coordinate-wise binary conformal localization (`Y-Cut-Only-Baseline`, `11.727s`) delivers barely `+3.51%` vs `Online-Cold` (`12.154s`, `T = +1.49`, `p = 0.069`) and suffers an unusable break-even (`N_BE = 3,758 / 31,622`), because discrete symmetry prevents individual coordinates from fixing tight binary subsets.
   - Jointly calibrated aggregate/pair localization (`YA-Cut-Only`, `5.144s`) slashes ID $T_{\mathrm{stat},2\%}$ by **`-57.68%` vs `Online-Cold` (`T = +15.19`, `p = 7.5e-32`)** and **`-56.14%` vs `Y-Cut-Only` (`T = +15.26`, `p = 9.8e-32`)** across **8 / 8 archives**, with **`100.0%` delivery**, **`100.0%` true ex-post gap $\le 1\%$ across both ID (`576/576`) and Spatial OOD (`576/576`)**, and **`11x–58x` better break-even (`N_BE = 346 / 548`)**!
   - `YA-Cut-Only` also significantly beats `CutGen-Portfolio` (`+11.03%`, `T = +2.88`, `p = 0.0023`), `FullDom-Q120-LPComp` (`+28.30%`, `T = +6.42`, `p = 1.55e-9`), and all 3 coupled `R+Q` arms on ID $T_{\mathrm{stat},2\%}$.

2. **Law 2 — Complete Decomposition of the `Dynamic-RstarQ` Null & the Epoch-Scheduling Confound**:
   - Online generator state genuinely mutated after Epoch 0 on **`100.0%`** of runs (`gen_mutated_rate = 1.000`), yet **`64.2%`** (`F_primary`) and **`68.1%`** (`F_mixed`) of ID runs **already certified $T_{\mathrm{stat},2\%}$ inside Epoch 0 BEFORE the first online update at `t = 4.0s`** (`stat_cert_before_first_update`).
   - Meanwhile, `monotone_expansion_count > 0` fired on only **`3.1%–4.9%`** of ID runs (`4.5%–5.9%` of Spatial OOD runs), because frozen `R_0 = YA` already retained $\le 1\%$-optimal solutions on `100%` of targets.
   - **Critical Methodological Finding**: Comparing `Dynamic-RstarQ` (`6.609s`) only to `Monolithic-Static-RstarQ` (`8.429s`) produces a **spurious `+21.59%` (`T = +6.99`, `p = 4.96e-11`) illusion of dynamic gain**; once controlled by `EpochMatched-Static-RstarQ` (`6.701s`), **95% of that difference vanishes** (`+0.092s`, `+1.37%`, `T = +0.92`, `p = 0.1795`)! The real driver was simply committing to the first restricted MILP after 4 LP completions instead of burning 16 LP completions upfront.

3. **Law 3 — Dual-Bound Starvation vs Primal-Discovery Complementarity in Coupled `R + Q`**:
   - On **pure primal discovery ($T_{K,2\%}$)**, coupling `YA` with `Q60` genuinely beat BOTH standalone legs: `Dynamic-RstarQ` (`1.003s` ID / `1.322s` OOD) significantly beat both `YA-Cut-Only` (`2.287s` ID, `+56.1%`, `T = +12.27`, `p = 1.4e-20`; `2.158s` OOD, `+38.8%`) and `FullDom-Q120-LPComp` (`1.955s` ID, `+48.7%`, `T = +4.52`, `p = 8.2e-6`; `2.939s` OOD, `+55.0%`).
   - **HOWEVER**, on **dual-bound-limited certification ($T_{\mathrm{stat},2\%}$)**, carving `6s` for $B_0$ + `2s` teardown buffer + 16 LP completions + 3 cold HiGHS restarts across epochs starved the restricted MILP branch-and-bound tree (**`milp_nodes_mean = 0.1` on `F_primary__ID` vs `29.4` for uninterrupted `YA-Cut-Only`**, and `0.9` vs `44.9` on `F_mixed__ID`!). This caused delivery rate to drop from `100.0%` (`YA-Cut-Only`) to `91.3%` (`F_primary`) / `95.5%` (`F_mixed`), adding censored `30s` penalties that pushed all 3 coupled arms behind both `YA-Cut-Only` and `CutGen-Portfolio`.

4. **Law 4 — Non-Parametric Retrieval (`NearestContext-LPComp`) Crushes Neural Conditional Flow Matching (`FullDom-Q120-LPComp`) & Creates a Two-Service Pareto Frontier with `YA-Cut-Only`**:
   - Simple 120-archive retrieval (`NearestContext-LPComp`, zero neural training) beat neural `FullDom-Q120-LPComp` decisively on **every metric and slice**: ID $Y$ (`5.414s vs 7.175s`, `+24.54%`, `T = +6.83`, `p = 2.9e-10`), ID $T_{K,2\%}$ (`0.713s vs 1.955s`, `+63.53%`, `T = +5.75`, `p = 4.2e-8`), and Spatial OOD $T_{K,2\%}$ (`1.036s vs 2.939s`, `+64.76%`, `T = +7.21`, `p = 2.4e-11`).
   - Comparing the two overall champions (**`YA-Cut-Only`** vs **`NearestContext-LPComp`**):
     - **ID $T_{\mathrm{stat},2\%}$**: `5.144s` vs `5.414s` (`+4.99%`, `T = +0.77`, two-sided `p = 0.44` — statistically tied pooled: `YA-Cut-Only` wins on `F_mixed` `3.95s vs 4.78s`, while `NearestContext-LPComp` edges `F_primary` `6.05s vs 6.34s`).
     - **Global certification & primal discovery**: **`NearestContext-LPComp` dominates** with **`100.0%` deterministic global 2% certification** (no exchangeability assumption needed!) vs `0.0%` for `YA-Cut-Only`, AND **`3.2x` faster ID $T_{K,2\%}$ (`0.713s vs 2.287s`, `T = +15.33`, `p = 5.4e-26`)** and **`2.1x` faster Spatial OOD $T_{K,2\%}$ (`1.036s vs 2.158s`)**!
     - Meanwhile, **`CutGen-Portfolio`** (`5.782s` ID $Y$, `87.2%–89.6%` global delivery, `100%` $B_0$ protection) dominates all 3 coupled `R+Q` architectures by letting the restricted dual solver run uninterrupted for `12s` first.

---

## 4. Tier-1 Codex Read-Only Truth Audit Summary (`PASS_WITH_MINOR_NOTES`)

Independent read-only audit saved at `workflow/03_diagnosis/batch_009_round8_phase1b_tracka_confirmation/02_codex_audit.md`:
- **Receipts & Ledger (Round-7 P2 Closed)**: Verified all 23 shard receipts (`6 + 6 + 5 + 6`) cover exact disjoint `[0,960)`, `[0,288)`, `[0,8)`, `[0,1152)` with `0` failures / `0` budget failures, exact decimal sum **`102.25872621 h`** (`math.fsum` binary64 within 1 ULP), and **`10.12862507 + 9.10104525 + 92.13010114 = 111.35977146 <= 130.0 core-hours`** (`0.000000000000` exact decimal diff; `5.59e-15` raw IEEE-754 binary64 input sum diff; `18.64022854h` headroom; `0` active reservations). Disclosed Attempt-1 declared-slot substitution alone yields `123.19220738h`.
- **Confirmatory Welch–Satterthwaite / IUT / Holm**: Recomputed all 6 pairwise tests from stored regime means & variances; max absolute discrepancy across all statistics was **`1.603e-7`** (well below `1e-6`), confirming IUT $p$-values `0.9963320077`, `0.9999951691`, `0.9944257179`, all Holm-adjusted $p = 1.0$, and `all_three_hypotheses_confirmed = false`.
- **Health, Wording & Exploratory Scope Notes**: Confirmed `all_health_gates_ok = true`, `11,520/11,520` audits, `4,608/4,608` pathwise protections, `6,912 = 6 * 1,152` scorer immutability checks, `b0_start_rel_sec max = 23.294351s < 24.0s`, Spatial OOD `not_applicable` contract, and `N_BE_stat` counts (`334/639` NearestContext, `346/548` YA-Cut-Only, `3,758/31,622` Y-Cut-Only, `Not dom.` for the other 6 arms). Recommended exact statistical phrasing ("none rejected" rather than "falsified"), explicit disclosure of `observed_wall_sec max = 31.46033s`, and clear separation between pre-registered confirmatory Holm tests (`H_1/H_2/H_3`) vs exploratory descriptive contrasts (`YA-Cut-Only` vs `Y-Cut-Only` / `Online-Cold` / `NearestContext-LPComp`; note our cluster-side paired contrast for `YA-Cut-Only` vs `NearestContext-LPComp` on ID $Y$ gave `delta = +0.2703s`, `SE = 0.3504s`, `T = +0.7715`, `df = 118.70`, two-sided `p = 0.4419`).

---

## 5. Strategic Fork & Frank *Operations Research* Viability Questions for ChatGPT `6 Pro` Max

We have **NOT** started any new cluster runs and will **NOT** move goalposts or p-hack Phase 1B. Before deciding whether to move directly to manuscript writing or design a distinct, separately pre-registered follow-up study, we need your **brutally honest OR senior-editor assessment** on three concrete questions:

1. **Confirmatory Execution & Ledger Sign-Off**: Do you verify and sign off `phase1b_tracka_v2` (`11,520/11,520`, `0` failures, `111.35977146 / 130.0 core-hours`, Round-7 P2 full-precision closure, and honest `H_1/H_2/H_3` falsification) as a clean, publication-grade confirmatory experiment?
2. **Honest *Operations Research* Acceptance Viability of the Current Evidence Alone (Path 1 vs Path 2)**:
   - **Path 1 (Refocus & Write OR Manuscript Now — Zero New Compute)**: Reframe Paper 2 honestly around *Set-Level Combinatorial Conformal Localization (`YA >> Y`), Service-Separated Certification Contracts, and a Pre-Registered Non-Confirmation of Dynamic Neural Bidirectional Coupling against Retrieval (`NearestContext-LPComp`), `YA-Cut-Only`, `EpochMatched-Static`, and `CutGen-Portfolio`*. **Frank question**: Would an *Operations Research* referee still reject Path 1 because on this `n_fac=24, n_cust=48, n_scen=32` CFLP regime, simple `NearestContext-LPComp` has no detected pooled ID $T_{\mathrm{stat},2\%}$ gap vs `YA-Cut-Only` (`5.41s vs 5.14s`, exploratory two-sided `p = 0.44`), beats it on `F_primary` (`6.05s vs 6.34s`), delivers `100%` observed deterministic global certificates on ID (without needing exchangeability!), and is `3.2x` faster on primal $T_{K,2\%}$ (`0.71s vs 2.29s`)?
   - **Path 2 (Targeted Separately Pre-Registered Phase-2 Follow-Up Before Writing)**: If Path 1 alone faces a lethal "`NearestContext-LPComp` is simpler, global, and just as fast" OR-referee objection, which (if any) single bounded follow-up experiment would actually settle the genuine OR value of combinatorial conformal localization (`YA`):
     - **Path 2A (Harder Dual-Bound Regime + Uninterrupted `YA + NearestContext` Single-Shot Warm-Start)**: Test a harder Track A CFLP regime (where full-domain HiGHS **cannot** close the global 2% dual bound within `30s` even with `NearestContext-LPComp` warm-start, so restricted `YA` dual bounds unlock high delivery where global warm-starts stall!) **AND** test uninterrupted `NearestContext-LPComp -> YA-Cut` (`<= 1s` retrieval warm-start feeding ONE uninterrupted restricted `YA` MILP — zero neural overhead, zero epoch restarts, combining `0.7s` primal discovery with `YA`'s dual speedup!)?
     - **Path 2B (Alternative OR Benchmark / Structural Pivot)**: Or does this evidence indicate we should keep Paper 2 compact for a different target venue / sharper scope rather than chasing a larger follow-up?
3. **Explicit YAML Verdict**: Please emit a structured YAML block summarizing:
   - `phase1b_execution_and_ledger_verified: true/false`
   - `round7_p2_precision_closed: true/false`
   - `h1_h2_h3_honestly_falsified: true/false`
   - `recommended_strategic_path: Path_1_Write_Now | Path_2A_Harder_Regime_And_SingleShot_YA_NN | Path_2B_Other`
   - `or_referee_kill_risk_of_path1` (concise assessment)
   - `disagreement_status` & `next_action`.
