# Round 6 Handoff — Final Pre-Phase-1B Execution-Boundary Binding (`R5-1`, `R5-2`, `R5-3`) & `phase1b_go` Sign-Off Request

> **Project**: Paper 2 — `Bidirectional_Meta_Pruner` (*Operations Research*)  
> **GitHub Branch**: `https://github.com/erzhu419/KG_op/tree/paper2/bidirectional-meta-pruner`  
> **Finalized Code Snapshot (`Commit 6A`)**: `89cc17972cf0cd04427e75ee0a19833f5d3f3455` (clean working tree at binding generation: `working_tree_has_round6_patches = false`)  
> **Launch Binding Receipt (`Commit 6B`)**: `Bidirectional_Meta_Pruner/experiments/phase1b_tracka_launch_binding.json` (`25,152` B, strict RFC-8259, file SHA-256 `bd05fe821f7ea976d5fc4cdfcbc56cc67022417c8988ebb6e983f7b9fe691ce9`, body SHA-256 `6ff6637257ce010083915d37ff052d4052d9c1f8f26103a3c938cf10dd822b5e`)  
> **Historic Scientific Manifest (100% UNMODIFIED)**: `Bidirectional_Meta_Pruner/experiments/phase1b_tracka_frozen_manifest.json` (`57,548` B, file SHA-256 `c49674814f8ad2e92b50853395a8c69ca39b4f9da96a24ea83158d44514348f5`, content SHA-256 `3099742f03a57b91e173b2ccaf549b50599cfe582874fc1cf15227c229723b7b`)  
> **Cluster Compute Spent in Round 6**: **0.000 core-hours** (strictly zero new screening runs, zero Track B/C runs, zero scientific scope expansion).  
> **Local Verification Receipts**: `verify-binding` PASS (`12/12` live core module SHA-256s verified); full `pytest -q tests/` **114/114 PASSED** (`132.54s`); Tier-1 Codex (`gpt-6.2-sol`, `read-only`) two-pass audit **0 remaining P0/P1 defects**.  
> **PI / User Mandate**: User explicitly approved (1) Track A confirmation convergence with Track B/C compute stopped, and (2) **Option A** — obtain GPT-6 Pro Max's explicit **`phase1b_go`** sign-off on this finalized execution snapshot BEFORE dispatching the `<= 130.0 core-hours` Phase 1B confirmation cohort on `node001–node006`.

---

## 0. Prior Frozen Approvals Maintained Untouched (Zero Re-Litigation)

Per GPT-6 Pro Round-5 Review (`reviews/20261129_1029_round5_pre_phase1b_clearance_gpt6pro_review.md`), all formally approved items remain strictly locked and untouched:
- **G0 (`PASS`)**, **Item 1 (`P1-A` monotone union geometry & tracker)**, **Item 2 (`P1-B` certificate-service evaluator)**, **Item 4 (`P1-D` zero-resolve Track A/B/C cleanup)**, **Item 5 (`R_star = YA` frozen; no re-screen)**, **Track A convergence (`Track B/C` permanently stopped at 0 added core-hours)**, and **historic `experiments/phase1b_tracka_frozen_manifest.json`** (`1,104` unique fresh seeds, `0` overlaps).
- This Round-6 handoff provides **strictly the three evidence blocks requested in Round-5 §7** plus the **three zero-compute wording corrections from §6** and §4.2.

---

## 1. Evidence Block 1 — `R5-1`: Atomic In-Budget Solver State Snapshot ($\mathcal{S}_{\le D}$)

### 1.1 Exact Code Fix
- **File**: [`src/benchmarks/track_a_phase1a_adapter.py`](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/src/benchmarks/track_a_phase1a_adapter.py#L966-L1949) (SHA-256 `f310891c807a6b336c3178bc2b71a33468fd30e086185870839ab97dc9da43bf`).
- **Atomic In-Budget Snapshot (`InBudgetSolverStateSnapshot`, L966)**:
  - Tracks `(primal_x, primal_val, subject_hash, feas_res, int_res, domain_subject_ok, primal_t_available_monotonic)` and `(dual_bound, dual_t_available_monotonic)` plus `in_budget_proven_optimal`, updated **strictly** inside callbacks / warmstart acceptance with `t_abs <= eff_deadline`.
- **Unconditional Rollback on Late Return (`not terminated_within_deadline`, L1648–L1752)**:
  1. Unconditionally restores `primal_x`, `primal_val`, `feas_res`, `int_res`, and `subject_hash` **exclusively** from `snapshot` (never comparing only scalar objectives, so a late subject $B$ with equal objective $100.0$ is NEVER substituted for in-budget subject $A$).
  2. Unconditionally restores `dual_bd` **exclusively** from `snapshot.dual_bound` (`-math.inf` if no in-budget dual bound was observed $\le D$).
  3. Recomputes `mip_gap` and `actual_gap` strictly from the restored in-budget `(primal_val, dual_bd)` pair.
  4. Forces `status_str = "time_limit"` unless `snapshot.in_budget_proven_optimal` was genuinely proven at $t \le D$ with restored in-budget gap $\le \text{mip\_rel\_gap}$.
  5. Blocks all late subjects from `incumbent_pool`, `incumbent_events`, and downstream dynamic `RegionBoundLedger` / feedback pools.
  6. Quarantines raw late terminal solver state (`status`, `primal_val`, `dual_bd`, `subject_hash`, `t_run_end_abs`, `eff_deadline`) **strictly inside `telemetry["late_post_deadline_audit"]` ONLY** (following Codex Round-6 P1 audit, top-level duplicate `late_post_deadline_primal_value` was completely removed).
  7. Exposes explicit monotonic timestamps `primal_t_available_monotonic`, `dual_t_available_monotonic`, and `in_budget_state_snapshot` all guaranteed $\le D$.

### 1.2 Deterministic Counterexample & Regression Verification (`tests/test_round6_r5_1_and_r5_2.py`)
All 3 tests **PASSED** in `114/114` suite:
- **Counterexample A (`L249`: `test_r5_1_counterexample_a_equal_objective_different_late_subject_blocked`)**: In-budget at `0.20s` `(subject=A, U=100.0, L=99.5)` before `D=1.0s`, late terminal return at `1.10s` `(subject=B != A, U=100.0, L=99.8, status=optimal)` -> returns strictly `subject=A`, `U=100.0`, `L=99.5`, `mip_gap=0.005`, `status="time_limit"`, `incumbent_pool=[A]` (`B` absent), `late_post_deadline_primal_value` absent from top-level telemetry, `B` quarantined exclusively inside `telemetry["late_post_deadline_audit"]`, and valid in-budget `0.20s` global 2% certificate preserved.
- **Counterexample B (`L346`: `test_r5_1_counterexample_b_late_dual_gap_optimal_restored_atomically`)**: In-budget at `0.20s` `(subject=A, U=100.0, L=80.0)` before `D=1.0s`, late terminal return at `1.10s` `(subject=B, U=90.0, L=90.0, status=optimal)` -> returns strictly `subject=A`, `U=100.0`, `L=80.0`, `mip_gap=0.2`, `actual_gap=0.2`, `status="time_limit"`, `delivered_stat_within_deadline=False`, `delivered_global_2pct_within_deadline=False`, and `(90, 90, optimal, B)` strictly inside `late_post_deadline_audit`.
- **Slow-Teardown Proven-Optimal & Downstream Non-Poisoning (`L448`: `test_r5_1_in_budget_proven_optimal_survives_slow_teardown_and_downstream_not_poisoned`)**: Confirms (1) genuine in-budget proven optimality (`0.30s <= 1.0s`) survives slow teardown at `1.15s`, and (2) Counterexample-B late return in Epoch 0 does NOT poison `Dynamic-RQ` `RegionBoundLedger`, feedback pool, or Epoch-1 MILP skip logic.

---

## 2. Evidence Block 2 — `R5-2`: Protected 6s `B_0` Reservation & Unified 30s Cutoff Across All 4 Arms

### 2.1 Exact Code Fix
- **File**: [`src/rendezvous/tracka_dynamic_protocol.py`](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L126-L168) & [`_run_protected_b0_branch` (L1172–L1240)](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/src/rendezvous/tracka_dynamic_protocol.py#L1172-L1240) (SHA-256 `5ff441604b264212c52e423734628017f292cd4abd5696a76b68bcdfb2f3973c`).
- **Monotone Learning Work Cutoff (`compute_learning_work_cutoff`, L145)**:
  - Fixed monotone cutoff `learning_work_cutoff = learn_deadline - LEARNING_TEARDOWN_BUFFER_SEC` (`24.0 - 0.50 = 23.50s`), **never** relaxing back toward `24.0s` when remaining time is smaller than the buffer.
  - Enforced uniformly across **ALL 4 learning+B_0 arms**: `run_dynamic_rq_arm` (`L2198`), `run_epoch_matched_static_rq_arm` (`L2224`), `run_monolithic_static_rq_arm` (`L2254`), and `run_cut_gen_portfolio_arm` (`L2667`).
- **Single-Timestamp Exact `B_0` Reservation Check (`_run_protected_b0_branch`, L1196–L1239)**:
  - Captures one timestamp `t_b0_start = time.perf_counter()` and checks **exact zero-tolerance** `t_b0_start + b0_budget_sec <= arm_deadline` (following Codex Round-6 P1 audit, removed all `+ 1e-9` and `+ 1e-12` deadline slacks across `_censor_rel_time`, `_mono_to_arm_rel`, `_is_available_within_deadline`, and `_run_protected_b0_branch`).
  - If violated (`t_b0_start + 6.0 > arm_deadline`): refuses to salvage post-30s credit, does **NOT** run post-deadline `B_0`, marks `b0_reservation_ok=False`, `budget_contract_failed=True`, `budget_contract_failure_reason="b0_6s_reservation_violated_before_start"`, `valid_30s_service_result=False`, and revokes all delivery credit (`delivered_stat_2pct=False`, `T_stat_2pct=+inf`, `delivered_global_2pct=False`, `T_global_2pct=+inf`) while preserving the failure record and exact observed wall cost.
  - If satisfied (`t_b0_start + 6.0 <= arm_deadline`): executes the full `6.0s` protected branch with `deadline_monotonic = min(t_b0_start + 6.0, arm_deadline) <= arm_deadline`.
- **Exact 30s Availability Filter (`_is_available_within_deadline`, L163)**:
  - Any candidate/incumbent/LP-completion with `t_available_monotonic > arm_deadline` (even by 1 ULP, `math.nextafter(arm_deadline, inf)`) is strictly excluded from `J_out`, `output_solution`, online feedback, and certificates.
  - Service acceptance relies strictly on explicit `t_available_monotonic <= arm_deadline` and `budget_contract_failed == False`, **never** on a loose `observed_wall_sec <= 30.2` tolerance.

### 2.2 Deterministic Verification Across All 4 Arms (`tests/test_round6_r5_1_and_r5_2.py`)
All 5 R5-2 tests **PASSED** in `114/114` suite:
- `L632` (`test_r5_2_test1_b0_reservation_violated_at_24p2s_fails_contract_across_all_4_arms`): Across all 4 arms, learning end at `24.2s` triggers `b0_reservation_ok=False`, `budget_contract_failed=True`, `valid_30s_service_result=False`, zero `B_0` salvage solver invocation, and revoked delivery credit.
- `L737` (`test_r5_2_test2_b0_starts_at_23p9s_gets_full_6s_deadline_29p9s`): Across all 4 arms, `B_0` start at `23.9s` passes exact reservation and receives full `6.0s` budget (`deadline = t_arm0 + 29.9s <= t_arm0 + 30.0s`).
- `L827` (`test_r5_2_test3_post_30s_candidate_strictly_excluded_from_j_out_and_feedback`): Candidate arriving at `30.05s` (even with strictly better objective) is rejected from `J_out`, `output_solution`, and feedback across all 4 arms.
- `L1020` (`test_r5_2_test4_learning_work_cutoff_monotone_across_all_4_arms`): At both `23.60s` and `23.90s` (`> 23.50s` cutoff), **all 4 arms** skip learning generation/LPComp/updates/learning MILP and enter `B_0` cleanly within `30.0s` (never relaxing cutoff to `24.0s`).
- `L1162` (`test_r5_2_exact_zero_tolerance_deadline_comparisons`): Verifies `math.nextafter(30.0, inf)` and `math.nextafter(arm_dl - 6.0, inf)` (1 ULP past exact deadline) are strictly rejected across all 4 helpers and `_run_protected_b0_branch`.

---

## 3. Evidence Block 3 — `R5-3`: Auditable 10-Arm Phase 1B Runner, Live 130h Admission Gate & Launch Binding

### 3.1 New Execution Modules & Pre-Dispatch Cryptographic Binding
- **10-Arm Confirmation Runner**: [`experiments/run_phase1b_tracka_cluster.py`](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py) (SHA-256 `d9cf909e21a046474852dca9a7e16862f48c95679efc87b42c1c0e7e5ef70545`).
- **Cluster Dispatcher & Live 130h Admission Gate**: [`experiments/dispatch_phase1b_tracka.py`](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py) (SHA-256 `af7a3a8457244a68c230815f856a7d6519b0aca4274a3606610545f15faa7a12`).
- **Launch Binding Receipt (`< 100 KB`, strict RFC-8259)**: `experiments/phase1b_tracka_launch_binding.json` (`25,152` B):
  - **Historic Scientific Manifest Binding (UNMODIFIED)**:
    - `manifest_file_sha256`: `c49674814f8ad2e92b50853395a8c69ca39b4f9da96a24ea83158d44514348f5` (`verified: true`)
    - `manifest_content_sha256`: `3099742f03a57b91e173b2ccaf549b50599cfe582874fc1cf15227c229723b7b` (`verified: true`)
    - `historic_manifest_modified`: `false`; `1,104` unique fresh seeds (`960` archive + `144` ID base), `0` prior overlaps.
  - **Git Execution Snapshot Provenance**:
    - `base_git_head`: `89cc17972cf0cd04427e75ee0a19833f5d3f3455` (`working_tree_has_round6_patches: false`).
  - **All 12 Core Module SHA-256 Hashes Verified Live by `dispatch_phase1b_tracka.py verify-binding`** (`combined_core_modules_sha256 = 7e016d192d38c933d074514e8d41a763826081f89e03a04bdce49fd113e427b1`):

| # | Core Module Path | Exact SHA-256 (`Commit 6A = 89cc1797`) |
| ---: | --- | --- |
| 1 | `src/stalactite/explicit_cuts.py` | `32f0b330dbfe1eedf707568ea5d18d8d8a3f893473e77add7457dd56590a0bc8` |
| 2 | `src/stalactite/calibration.py` | `55d16616dd06a94208c69ce5ccbf20757fb07344fd3612bdec647cdef11774f8` |
| 3 | `src/stalactite/monotone_relaxation.py` | `0f642d60085a82f9e5ac807419c64a052602a324a1215fe6f83e2b88703551af` |
| 4 | `src/benchmarks/track_a_2sp_cflp.py` | `7038e130513d8c12858cef4bd9a170e481f56e316f61fc434c7c7b5de4ce0c5c` |
| 5 | `src/benchmarks/track_a_phase1a_adapter.py` | `f310891c807a6b336c3178bc2b71a33468fd30e086185870839ab97dc9da43bf` |
| 6 | `src/rendezvous/tracka_dynamic_protocol.py` | `5ff441604b264212c52e423734628017f292cd4abd5696a76b68bcdfb2f3973c` |
| 7 | `experiments/run_phase1b_tracka_cluster.py` | `d9cf909e21a046474852dca9a7e16862f48c95679efc87b42c1c0e7e5ef70545` |
| 8 | `experiments/dispatch_phase1b_tracka.py` | `af7a3a8457244a68c230815f856a7d6519b0aca4274a3606610545f15faa7a12` |
| 9 | `src/stalagmite/l1_parametric_law.py` | `8991861d6879de2b2dfc5d9f1758838ee89d734784b3f3c601a8a4b85857f5cb` |
| 10 | `src/stalagmite/l2_neural_cfm.py` | `e7139bd8a1f306f648f07aa25dd1ab67055eb83d2aa7d99cfb4bdf496a9daf40` |
| 11 | `experiments/phase1b_tracka_manifest_spec.py` | `b2a059fe9f6a502c333c7fea819a5418239d49ca121f2fefd34355bfbeff8dbe` |
| 12 | `experiments/run_phase1a_tracka_cluster.py` | `6606ac5c7b142dea66f78e3d453374890c6b64ad7c2687028d5c6b2dfab0f943` |

### 3.2 Zero-Compute 11,520-Key Dry-Run, 10-Arm Mapping & `Q120` / Proposal-Stream Isolation
- **Exact Queue Enumeration (`enumerate_phase1b_execution_plan`, L460)**:
  - `2` regimes × `4` archives × `72` base targets × `2` slices (`ID`, `Spatial_OOD`) × `10` arms = **`11,520` unique arm-run keys** (`0` duplicates, `0` missing, `11,520` unique collision-free output paths `stage3_arm_runs/{regime}/{archive}/{slice}/{target}/{arm}.json`).
  - `canonical_11520_keys_sha256`: `0985b824adbfe1cd5472148bf931250da3c4e92aab93763b529ec82fbe36dbf0`.
  - `canonical_11520_plan_sha256`: `499779483aa5d44785efada726a9a53ae2acc7cd205af9e03179973a8a1092bb`.
- **Randomized 10-Arm Execution Order Incl. `Online-Cold` Across All `1,152` Blocks**:
  - `Online-Cold` position histogram across slots `0..9`: `{0:113, 1:123, 2:115, 3:108, 4:125, 5:115, 6:119, 7:91, 8:126, 9:117}` (`sum = 1,152`).
- **10-Arm Dispatch Mapping & Programmatic `Q120` Split Isolation (`load_stage2_artifact_for_arm`, L808; `_fit_and_save_one_archive_stage2`, L2378)**:
  - `bundle_60_60.pkl` (`train[:60]` L1/Q60/scales + `cal[:60]` common-pool 1% witness calibration; `contains_q120=False`, runtime tamper-checked): loaded by Arms 2, 5 (`YA-Cut-Only`), 6 (`Monolithic-Static-YA-Q60`), 7 (`EpochMatched-Static-YA-Q60`), 8 (`Dynamic-YA-Q60`), 9 (`CutGen-Portfolio-YA-Q60`), and 10 (`Y-Cut-Only-Baseline`).
  - `q120_only.pkl` (`all_120` L2NeuralCFM): loaded **exclusively** by Arm 3 (`FullDom-Q120-LPComp`).
  - `nn120_archive.pkl` (`all_120` retrieval contexts/solutions): loaded **exclusively** by Arm 4 (`NearestContext-LPComp`).
  - Arm 1 (`Online-Cold`) loads `none`.
  - Every generator-bearing arm instantiates an **independent `ExogenousInnovationGeneratorStream`** matching exogenous innovation seeds only (zero cross-arm unbilled cache reuse).
- **Explicit ID/OOD Exchangeability Validity Contract (`resolve_is_exchangeable_id`, `run_phase1a_tracka_cluster.py:L3782` shared by `run_phase1b_tracka_cluster.py:L1653`)**:
  - Only explicitly declared confirmatory ID slices `{"ID", "ID_primary", "ID_mixed"}` may carry `is_exchangeable_id=True`.
  - `"Spatial_OOD"`, `"OOD_demand_1p25x"`, and any unknown slice default strictly to `False`, and following Codex Round-6 P1 audit, **passing `is_exchangeable_id=True` for any non-declared-ID slice raises `ValueError`** (demoting ID via `False` remains allowed).
  - Spatial OOD marks ID conformal `T_stat_2pct` and `N_BE_stat` strictly `"not_applicable"` while reporting `T_K_2pct`, `hit_K_2pct`, `original_model_feasible`, `b0_pathwise_protected`, and `T_global_2pct` / `delivered_global_2pct`. Explicit `r_cut=0.01`, `r_target=0.02` (`stat_gap_threshold = 1/102 = 0.00980392157`) passed everywhere.

### 3.3 Frozen Primary Hypothesis Test (Slash Choice Removed)
- **Implementation**: [`_welch_satterthwaite_one_sided_contrast` (L1906)](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L1906-L2012) & [`compute_phase1b_primary_holm_tests` (L2013)](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/run_phase1b_tracka_cluster.py#L2013-L2160).
- **Frozen Exact Rule**: Primary $p$-values come **exclusively** from the one-sided Welch–Satterthwaite paired studentized $t$-test on $Y = \min(T_{\mathrm{stat},2\%}, 30.0)$ with $D_{fi}^{(b)} = \frac{1}{4}\sum_{a=1}^4(Y_{b,fia} - Y_{D,fia})$, $\widehat\Delta_b = \frac{1}{2}(\bar D_P^{(b)} + \bar D_M^{(b)})$, $v_f = s_f^2/(4 n_f)$ ($n_f=72$), $T_b = \widehat\Delta_b / \sqrt{v_P + v_M}$, $\nu = (v_P+v_M)^2 / (v_P^2/(n_P-1) + v_M^2/(n_M-1))$, $p_b = 1 - F_{t_\nu}(T_b)$, IUT $p_1 = \max(p_{Q120}, p_{\mathrm{NN}})$, $p_2 = p_{\mathrm{Cut}}$, $p_3 = \max(p_{\mathrm{Mono}}, p_{\mathrm{EpochStatic}}, p_{\mathrm{Portfolio}})$, and Holm step-down across $(p_1, p_2, p_3)$ at $\alpha = 0.05$. Stratified bootstrap is recorded **solely** as a secondary robustness 95% CI (never a primary $p$-value).

### 3.4 Live 130.0 Core-Hour Admission Gate & Cluster Governance
- **Implementation**: [`Phase1BAdmissionGate` (`dispatch_phase1b_tracka.py:L179`)](https://github.com/erzhu419/KG_op/blob/89cc17972cf0cd04427e75ee0a19833f5d3f3455/Bidirectional_Meta_Pruner/experiments/dispatch_phase1b_tracka.py#L179-L440).
- **Transparent Worst-Case Reservation Breakdown (`128.0h <= 130.0h`, `2.0h` unallocated headroom)**:
  - Stage 1A archive (`960 × 60s max`): `16.0h` (empirical P1A ~`6.13h`)
  - Stage 1B target refs (`288 × 60s max`): `4.8h` (empirical P1A ~`1.88h`)
  - Stage 2 fit & calibration (`8 × 180s max`): `0.4h` (empirical P1A ~`0.03h`)
  - Stage 3 online (`11,520 × 30s max`): `96.0h`
  - Startup / HiGHS teardown / aggregation reserve: `2.8h`
  - Explicit nonzero failure & tail buffer reserve: `8.0h`
- **Hardened Guards (Post-Codex Round-6 P0 Closure)**:
  - `_validate_hard_cap_core_hours` (`L118`) enforces immutable `0 < hard_cap_core_hours <= 130.0` across `Phase1BAdmissionGate.__init__`, `build_phase1b_budget_admission_plan`, `_load_ledger` (rejecting tampered ledgers), and all CLI subcommands (`--hard-cap 131` raises `ValueError`).
  - `_ledger_lock` (`L216`) wraps ledger reload -> admit/reject/settle -> atomic `mkstemp` + `fsync` + `os.replace` under an exclusive `fcntl.flock(LOCK_EX)` preventing concurrent double-spending (verified via multi-process race test in `test_round6_phase1b_runner_and_binding.py:L683`).
  - Preserves actual wall costs of failed shards and immediately halts further admission on any `budget_contract_failed` event.
  - Pre-dispatch `verify_launch_binding_before_dispatch` (`L445`) verifies both historic manifest hashes AND all 12 core module SHA-256s on disk before any `sync-repo` or `submit-stage*` call.
  - Explicit 6-node pool `node001..node006`, `vram=0`, `submit-cpu-batch`, `OMP/MKL/OPENBLAS/NUMEXPR/VECLIB=1`, `torch.set_num_threads(1)`, `CUDA_VISIBLE_DEVICES=""`, and read-only Paper 1 `stat` isolation check.

### 3.5 End-to-End 10-Arm Smoke & Test Receipts (`tests/test_round6_phase1b_runner_and_binding.py`)
All 7 Phase-1B runner/binding/gate tests **PASSED** in `114/114` suite:
- `L68`: Historic manifest immutability & `11,520`-key zero-compute dry-run (`0` collisions, `Online-Cold` randomized across all 10 slots).
- `L126`: Explicit `is_exchangeable_id` contract rejecting `Spatial_OOD` & unknown slices.
- `L262`: Analytical Welch–Satterthwaite $T_b, \nu, p_b$, IUT, and Holm verification against `scipy.stats.t.sf`.
- `L381`: Live `130.0h` `Phase1BAdmissionGate` rejection, failed-shard cost preservation, and immediate `budget_contract_failed` halt.
- `L465`: Strict RFC-8259 `phase1b_tracka_launch_binding.json` verification (`< 100 KB`, all 12 live hashes, tamper detection).
- `L525`: Full 6-facility 10-arm end-to-end smoke pipeline (`Stage 1 -> Stage 2 -> Stage 3 -> Aggregate`) verifying `Q120` isolation (tamper-tested), `budget_contract_failed` clamping & health-gate failure, and Spatial OOD `not_applicable` tagging.
- `L683`: Codex P0/P1 guard regression test (`--hard-cap 131` CLI/API/tampered-ledger rejection, two-process concurrent `fcntl.flock` race proving exactly 1 admitted & 1 rejected at `80h + 80h > 130h`, and `resolve_is_exchangeable_id("Spatial_OOD", True)` raising `ValueError`).

---

## 4. Three Zero-Compute Wording Corrections (§6) & §4.2 Honest `YA` Scoping

All four textual precision corrections requested in Round-5 §4.2 and §6 have been applied cleanly in `workflow/ROADMAP.md` and are formally recorded here:
1. **Discrete Candidate Divergence Denominator (§6.1)**: `8/8` scenarios in the Round-5A dynamic microcheck exhibited discrete candidate divergence; in Scenario 1 (`ya_prim_dev_000_ID`), matched post-Epoch-0 innovations were `13`, with `raw_hash_diverged = 13/13` (`100%`) and `y_hash_diverged = 7/13` (`53.85%`) — NOT "100% of post-Epoch-0 innovations diverged discretely".
2. **Track C Derived Confidence Interval (§6.2)**: In `experiments/phase1a_trackc_gate_derived_v1p1.json`, `Contextual-Static-RQ - Contextual-Dynamic-RQ` capped objective mean at 200 evals is `+0.00097642` (`SE = 0.00408484`), with exact $t_7$ 95% CI **`[-0.00868268, 0.01063553]`** ($p = 0.8179$, `WTL 1-5-2`), confirming no superiority of dynamic over static and supporting permanent Track C stop.
3. **5A Empirical Microcheck vs Finalized Round-6 Verification Boundary (§6.3)**: The historic Round-5A cluster microcheck JSON (`round5_dynamic_and_ood_microcheck_summary.json`) verifies the 5A state update, innovation divergence, and ledger paths; the finalized `R5-1` atomic deadline rollback and `R5-2` full 6s `B_0` reservation / exact 30s cutoff are verified by the Round-6 deterministic regression suite (`tests/test_round6_r5_1_and_r5_2.py` + `tests/test_round6_phase1b_runner_and_binding.py`, `114/114` passed) bound to `Commit 6A = 89cc1797`.
4. **Honest `YA` Freeze Scoping (§4.2)**: Under the pre-specified 2% statistical quality service, the full calibrated `YA` construction outperformed `Y` (`+51.58%`) and `YP` (`+52.93%`) on both dev regimes and is frozen as the Phase 1B primary geometry, **without separately isolating the causal contribution of the total-cardinality row**.

---

## 5. Specific Sign-Off Request to GPT-6 Pro Max

Please audit `Commit 6A` (`89cc17972cf0cd04427e75ee0a19833f5d3f3455`) and `experiments/phase1b_tracka_launch_binding.json` against your Round-5 §7 checklist:
1. Mark each of **`R5-1`**, **`R5-2`**, and **`R5-3`** as `RESOLVED`, `PARTIAL`, or `UNRESOLVED`.
2. Confirm whether any `P0` or execution-blocking `P1` defect remains in this exact launch snapshot.
3. State your explicit final launch clearance verdict: **`phase1b_go`** (authorizing immediate dispatch of the `<= 130.0 core-hours` Track A Phase 1B confirmation cohort on `node001–node006` using `Commit 6A` + `phase1b_tracka_launch_binding.json`) OR **`needs_targeted_fix`** (listing only concrete remaining blocking defects).
