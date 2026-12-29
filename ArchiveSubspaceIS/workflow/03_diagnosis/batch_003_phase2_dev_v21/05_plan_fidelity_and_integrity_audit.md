# Phase 2 (`v2.1`, Fresh `suite_seed=2027`) Plan-Fidelity, Integrity & Forensic Audit Dossier

- **Project**: `ArchiveSubspaceIS` (*When Should a Simulation Archive Guide Rare-Event Sampling? Projection Error and Transfer Tests under Small Budgets*, target: *Operations Research*)
- **Repository & Branch**: `https://github.com/erzhu419/KG_op` · branch `paper8/archive-subspace-is`
- **Executed Code SHA**: `e4e410bdacdde3bc27279b340cf004e4ef458a64` (152/152 unit/integration tests pass on Python 3.10.14 & 3.12; independent `read-only` Codex `gpt-6.3-astra @ ultra` re-audit verified **`P0_COUNT: 0`** in `batch_003_phase2_dev_v21/02_codex_reaudit.md`)
- **Executed Cluster Batch**: `phase2_dev_v21`, `batch=c6033cf424ddf81a...`, `suite_seed=2027`, `stream_seed=20261230` (96/96 shards + atomic `reduce_v2` on `node001–node006`, Python 3.10.14 / NumPy 2.2.6 / SciPy 1.15.3)
- **Frozen Custody & Isolation Verified**:
  - `MetaPrior_FourPillars/` (frozen Paper 4 v1) git tree = `4c433236fa766b60d63370aa56afa02a8ca8219b` (0 bytes diff vs baseline `62310b4b`).
  - Sealed confirmation splits (`pglib_opf_case300_ieee.m` and Kenneth French `2011-01-01` through `2025-12-31`) **STRICTLY UNTOUCHED** (`sealed_confirmation_locked: true`).
  - Phase 1 (`v2.0`, `suite_seed=2026`, `batch=50d1912e`) artifacts and scripts (`run_phase1_dev_study.py`) preserved untouched.

---

## 1. Plan-Fidelity Alignment Matrix (`v2.1` Manifest vs Executed Phase 2 Run)

| `v2.1` Plan Requirement (`protocol_manifest_v2_1.json`) | Status | Evidence / Deviation Note |
| :--- | :--- | :--- |
| Fresh independent dev sweep (`suite_seed=2027`, `stream_seed=20261230`, 3 domains × 12 targets × 80 replays, `B ∈ {128, 256, 512}`) | **EXACT** | 96/96 shards completed & reduced atomically (`phase2_dev_summary.json`, 28 MB). |
| Exact-null certification `Theorem 5` under `h=(3,4,4)`, `n0=(16,24,24)`, `alpha=0.10` + 250-replay/stratum verification across all 27 cells | **EXACT** | **27/27 PASS**: Thm 5 `max cvar_99_upper = 1.2297 < 1.25`; **108/108** stratified verifications (27 cells × 4 candidates) strictly within Thm 5 bounds (`max = 1.2102 < 1.2297`, orthogonality Frobenius error `6.58e-17`). |
| Pair-mass allocation upgrades (`G_C_sqrt`, `G_C_adapt`, `G_C_adapt_alpha`) alongside `focused_G_C_h344` & `M1b_focused_G_C_adapt` | **EXACT** | All 4 candidates + `M1b` + `G_A`/`G_B` evaluated on identical CRN streams. |
| Literal published Deo & Murthy (2021, `arXiv:2106.10236`) Algorithm 1 SSIS (`deo_murthy_ssis_published`) + quadratic ablation (`quadratic_ssis_variant`) | **EXACT** | Implemented directly from `wsc21paper.tex` (`inv` round-trip error `8.88e-16`, log-Jacobian FD error `5.71e-10`). |
| White-box KF49 pair-intersection oracle (`omc_kf49_pair_intersection`) + IEEE defensive OMC (`omc_structural_trigger_defensive`) | **EXACT** | Included in both scalar & R&S evaluations (`omc_kf49_pair_intersection`: `109.7× p_cv`, `70.4× CVaR`, `0.0558` R&S regret). |
| Complete R&S matrix (all common arms, 12 aligned + 2 near-tie tasks/domain, tie-aware regret + `PCS_tol`, explicit physical vs allocated row accounting) | **EXACT** | Complete 20-arm matrix executed & verified. |
| Replay-disjoint prospective transfer-benefit predictor (Replay 0 features -> Replays 1..80/200 labels, leave-one-task-cluster-out) | **EXACT** | `n=75`, `0` undefined: `B=256` **AUC = 0.9796, Accuracy = 98.7% (74/75), Positive-VRF Precision = 100.0%**. |
| Promotion Scorecard (`G1–G5`) | **MODIFIED / DIAGNOSTIC FAILURES IDENTIFIED (NOT PROMOTED TO SEALED CONFIRMATION YET)** | `all_passed = False` on all 4 candidates due to **3 clean, fully root-caused issues** (1 substantive pilot-radius geometry issue + 2 scorecard-gate artifacts; detailed in Section 3). We are **NOT** unlocking sealed confirmation before resolving these with your Round 3 sign-off. |

---

## 2. Complete Phase 2 (`v2.1`, `suite_seed=2027`) Results (Zero Hiding)

### Archive Fits (`suite_seed=2027` vs Phase 1 `suite_seed=2026`)
- `ieee118`: `d=99`, `k_wishart=2` (`k_mp=3`), `J=2` modes, `n_tail=439` (Phase 1 had `k=3, J=3, n_tail=485`).
- `kf49`: `d=49`, `k_wishart=4` (`k_mp=4`), **`J=4` modes**, `n_tail=472` (Phase 1 had `k=4, J=6, n_tail=437` — **key root cause of KF49 abstention spike; see Section 3.1**).
- `supply80`: `d=80`, `k_wishart=5` (`k_mp=5`), `J=5` modes, `n_tail=501` (Phase 1 had `k=5, J=5, n_tail=517`).

### Table 1: Full-Matrix Aligned Equal-Task Harmonic VRF vs Crude MC (`B=256`, 12 fresh targets/domain × 80 replays, `suite_seed=2027`)
| Arm | IEEE-118 (`p_cv` / `CVaR`, abst) | KF49 (`p_cv` / `CVaR`, abst) | Supply-80 (`p_cv` / `CVaR`, abst) | All-36 (`p_cv` / `CVaR`, abst) |
| :--- | :---: | :---: | :---: | :---: |
| `focused_G_C_adapt` | 5.51× / **11.82×** (0.0%) | 1.74× / **2.34×** (33.1%) | 1.35× / **3.57×** (1.5%) | 2.00× / **3.78×** (11.5%) |
| `focused_G_C_sqrt` | 5.52× / **11.81×** (0.0%) | 1.65× / **2.30×** (33.1%) | 1.37× / **3.59×** (1.5%) | 1.98× / **3.76×** (11.5%) |
| `focused_G_C_h344` | 5.19× / **10.82×** (0.0%) | 1.65× / **2.30×** (33.1%) | 1.40× / **3.58×** (1.5%) | 1.98× / **3.72×** (11.5%) |
| `focused_G_C_adapt_alpha` | 5.51× / **11.82×** (0.0%) | 1.67× / **2.28×** (33.1%) | 1.31× / **3.43×** (1.5%) | 1.95× / **3.68×** (11.5%) |
| `M1b_focused_G_C_adapt` | 4.86× / **11.47×** (0.0%) | 1.71× / **2.10×** (35.8%) | 1.34× / **3.41×** (2.5%) | 1.95× / **3.50×** (12.8%) |
| `focused_G_A_h344` | 5.59× / **12.12×** (0.0%) | 1.65× / **2.31×** (33.1%) | 1.16× / **3.21×** (1.5%) | 1.82× / **3.63×** (11.5%) |
| `focused_G_B_h344` | 5.07× / **10.24×** (0.0%) | 1.71× / **2.32×** (33.1%) | 1.34× / **3.68×** (1.5%) | 1.96× / **3.75×** (11.5%) |
| `as_dis_sym0_nopilot` | 3.46× / **6.92×** (0.0%) | 2.45× / **4.84×** (0.0%) | 1.25× / **3.24×** (0.0%) | 2.00× / **4.55×** (0.0%) |
| `rot_static_dis_nopilot` | 6.52× / **14.02×** (0.0%) | 0.31× / **1.14×** (0.0%) | 0.59× / **1.84×** (0.0%) | 0.59× / **2.02×** (0.0%) |
| `archive_projected_ce_is` | 4.06× / **6.81×** (5.8%) | 0.90× / **0.94×** (100.0%) | 0.87× / **0.91×** (100.0%) | 1.20× / **1.30×** (68.6%) |
| `omc_structural_trigger_is` | 1.86× / **2.13×** (0.0%) | 9.88× / **7.78×** (0.0%) | 2.10× / **2.28×** (0.0%) | 2.70× / **2.90×** (0.0%) |
| `omc_structural_trigger_defensive` | 1.50× / **1.75×** (0.0%) | — | — | — (domain-specific) |
| `omc_kf49_pair_intersection` | — | 109.67× / **70.36×** (0.0%) | — | — (domain-specific) |
| `unimodal_antipodal` | 1.66× / **1.80×** (23.1%) | 0.90× / **0.94×** (100.0%) | 0.87× / **0.92×** (99.0%) | 1.05× / **1.11×** (74.0%) |
| `axis_aligned_matched_rank` | 0.91× / **0.90×** (99.8%) | 0.90× / **0.94×** (100.0%) | 0.88× / **0.91×** (99.9%) | 0.90× / **0.92×** (99.9%) |
| `axis_aligned_tuned_rank` | 1.03× / **1.12×** (3.0%) | 0.91× / **0.94×** (99.9%) | 0.88× / **0.91×** (99.9%) | 0.93× / **0.99×** (67.6%) |
| `zerosim_proxy_best_is` | 0.93× / **0.92×** (51.1%) | 0.70× / **0.85×** (60.1%) | 0.69× / **0.91×** (50.4%) | 0.76× / **0.89×** (53.9%) |
| `cold_projected_ce_is` | 0.37× / **0.55×** (42.6%) | 0.42× / **0.69×** (49.5%) | 0.34× / **0.65×** (42.2%) | 0.37× / **0.62×** (44.8%) |
| `cold_full_ce_is` | 0.23× / **0.50×** (51.1%) | 0.37× / **0.74×** (60.1%) | 0.20× / **0.68×** (50.4%) | 0.25× / **0.62×** (53.9%) |
| `quadratic_ssis_variant` | 0.77× / **0.73×** (85.7%) | 0.71× / **0.80×** (89.4%) | 0.70× / **0.77×** (87.8%) | 0.73× / **0.77×** (87.6%) |
| `deo_murthy_ssis_published` | 0.13× / **0.38×** (30.6%) | 0.16× / **0.62×** (36.8%) | 0.12× / **0.59×** (15.4%) | 0.13× / **0.50×** (27.6%) |
| `crude_mc` | 1.00× / **1.00×** (0.0%) | 1.00× / **1.00×** (0.0%) | 1.00× / **1.00×** (0.0%) | 1.00× / **1.00×** (0.0%) |

**Key Highlights on `B=256` Paired Bootstrap `LCL95` (`CVaR_99`)**:
- `focused_G_C_sqrt` & `focused_G_C_adapt` **BOTH PASS** `ieee118/lcl95_vs_archive_projected_ce_is` (**`1.111` / `1.107 > 1.0`**), whereas original `focused_G_C_h344` failed (`0.981`).
- On `ieee118`, `focused_G_C_adapt` / `sqrt` also clear `LCL95` vs `crude_mc` (`8.35` / `8.43`) and `as_dis_sym0` (`1.342` / `1.351`), and beat white-box `OMC` by **`2.59×` (`p_cv`) / `4.84×` (`CVaR_99`)**.
- On `supply80`, `focused_G_C_adapt` / `sqrt` clear `LCL95` vs `crude_mc` (`3.01` / `2.99`) and `archive_projected_ce_is` (`3.33` / `3.33`), and beat `OMC` on `CVaR` (`3.57×–3.59×` vs `2.28×`).
- `focused_G_C_adapt_alpha` slightly underperforms `focused_G_C_adapt` (`3.68×` vs `3.78×` global `CVaR`) while giving negligible exact-null gain (`1.2084` vs `1.2102`) -> candidate to prune cleanly.

### Table 2: Ranking & Selection (`B=256`, 6 policies/task, 12 aligned + 2 near-tie tasks/domain × 80 replays)
| Arm | IEEE-118 Aligned Regret (PCS) | IEEE-118 Near-Tie Regret (`tie_reg`, `PCS_tol`) | KF49 Aligned Regret (PCS) | Supply-80 Aligned Regret (PCS) | Supply-80 Near-Tie Regret (`PCS_tol`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `focused_G_C_sqrt` | 3.7772 (72.5%) | **0.280 (0.000, 100.0%)** | 0.1577 (34.3%) | 0.0571 (96.8%) | 0.0891 (96.9%) |
| `focused_G_C_adapt` | 3.9421 (71.8%) | 0.289 (0.000, 100.0%) | 0.1597 (34.8%) | 0.0551 (96.8%) | 0.1188 (96.2%) |
| `focused_G_C_h344` | 4.4603 (70.8%) | 0.285 (0.000, 100.0%) | 0.1567 (34.4%) | 0.0445 (97.3%) | 0.0891 (96.9%) |
| `focused_G_C_adapt_alpha` | 3.9421 (71.8%) | 0.289 (0.000, 100.0%) | 0.1658 (32.8%) | 0.0582 (96.5%) | 0.1334 (95.6%) |
| `as_dis_sym0_nopilot` | 4.9452 (67.9%) | 0.755 (0.460, 96.9%) | 0.1518 (32.7%) | 0.0810 (94.8%) | 0.0306 (98.8%) |
| `rot_static_dis_nopilot` | 3.5945 (72.8%) | 0.389 (0.092, 99.4%) | 0.2159 (23.2%) | 0.1117 (92.3%) | 0.1491 (93.8%) |
| `archive_projected_ce_is` | 5.5154 (66.9%) | 0.394 (0.092, 99.4%) | 0.1825 (32.5%) | 0.9236 (63.0%) | 0.9242 (74.4%) |
| `omc_structural_trigger_is` | 11.1872 (52.8%) | 7.101 (6.743, 84.4%) | 0.1445 (32.3%) | 0.2177 (86.9%) | 0.1857 (92.5%) |
| `omc_kf49_pair_intersection` | — | — | **0.0558 (57.8%)** | — | — |
| `axis_aligned_matched_rank` | 27.9463 (35.6%) | 35.608 (35.102, 44.4%) | 0.1825 (32.5%) | 0.9213 (63.0%) | 0.9242 (74.4%) |
| `deo_murthy_ssis_published` | 64.3113 (19.3%) | 67.098 (66.472, 28.1%) | 0.1925 (29.7%) | 0.8015 (66.8%) | 1.0713 (70.0%) |
| `crude_mc` | 24.6741 (38.3%) | 28.225 (27.772, 50.6%) | 0.1823 (32.5%) | 0.8329 (66.2%) | 0.8769 (76.9%) |

### Table 3: Multi-Budget Aligned Performance (`B ∈ {128, 256, 512}`, Harmonic `p_cv` / `CVaR_99` VRF, Abstention %)
| Domain & Budget | `focused_G_C_adapt` | `focused_G_C_sqrt` | `focused_G_C_h344` | `as_dis_sym0` | `archive_ce` | `OMC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ieee118 B=128** | 3.24× / 10.82× (0.0%) | 3.47× / 11.17× (0.0%) | 3.51× / 10.29× (0.0%) | 4.19× / 5.88× (0.0%) | 2.18× / 4.71× (10.5%) | 1.58× / 1.55× (0.0%) |
| **ieee118 B=256** | 5.51× / 11.82× (0.0%) | 5.52× / 11.81× (0.0%) | 5.19× / 10.82× (0.0%) | 3.46× / 6.92× (0.0%) | 4.06× / 6.81× (5.8%) | 1.86× / 2.13× (0.0%) |
| **ieee118 B=512** | 4.83× / 13.60× (0.0%) | 4.54× / 13.85× (0.0%) | 4.62× / 13.63× (0.0%) | 3.27× / 8.24× (0.0%) | 3.42× / 9.21× (5.4%) | 1.50× / 2.08× (0.0%) |
| **kf49 B=128** | 1.54× / 1.98× (37.8%) | 1.56× / 1.96× (37.8%) | 1.55× / 1.94× (37.8%) | 2.92× / 4.92× (0.0%) | 0.89× / 0.91× (100.0%) | 11.62× / 7.39× (0.0%) |
| **kf49 B=256** | 1.74× / 2.34× (33.1%) | 1.65× / 2.30× (33.1%) | 1.65× / 2.30× (33.1%) | 2.45× / 4.84× (0.0%) | 0.90× / 0.94× (100.0%) | 9.88× / 7.78× (0.0%) |
| **kf49 B=512** | 1.77× / 2.22× (33.1%) | 1.75× / 2.18× (33.1%) | 1.76× / 2.19× (33.1%) | 2.55× / 4.15× (0.0%) | 0.98× / 0.97× (100.0%) | 10.67× / 7.43× (0.0%) |
| **supply80 B=128** | 1.51× / 2.88× (6.0%) | 1.51× / 2.90× (6.0%) | 1.47× / 2.93× (6.0%) | 1.41× / 2.98× (0.0%) | 0.88× / 0.88× (100.0%) | 2.44× / 2.18× (0.0%) |
| **supply80 B=256** | 1.35× / 3.57× (1.5%) | 1.37× / 3.59× (1.5%) | 1.40× / 3.58× (1.5%) | 1.25× / 3.24× (0.0%) | 0.87× / 0.91× (100.0%) | 2.10× / 2.28× (0.0%) |
| **supply80 B=512** | 1.52× / 3.19× (2.5%) | 1.41× / 3.39× (2.5%) | 1.47× / 3.33× (2.5%) | 1.46× / 2.95× (0.0%) | 0.96× / 0.96× (100.0%) | 2.27× / 2.39× (0.0%) |

### Table 4: Exact-Null Safety (`Theorem 5` Certificate + 250-Replay/Stratum Verification + 200-Replay Unconditional Across All 27 Cells)
| Candidate | Thm 5 `all_27 < 1.25` | Thm 5 Max `p_cv` / `CVaR_99` Upper | Stratified Within Thm 5 (`< 1.25`) | Stratified Max `p_cv` / `CVaR_99` | Uncond. Min CP-LCL95 (200 rep) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `focused_G_C_h344` | **PASS (27/27)** | 1.1824 / **1.2297** | **27/27 (27/27)** | 1.1612 / **1.2101** | 0.9689 |
| `focused_G_C_sqrt` | **PASS (27/27)** | 1.1824 / **1.2297** | **27/27 (27/27)** | 1.1618 / **1.2102** | 0.9689 |
| `focused_G_C_adapt` | **PASS (27/27)** | 1.1824 / **1.2297** | **27/27 (27/27)** | 1.1601 / **1.2102** | 0.9689 |
| `focused_G_C_adapt_alpha` | **PASS (27/27)** | 1.1824 / **1.2297** | **27/27 (27/27)** | 1.1507 / **1.2084** | 0.9689 |

### Table 5: Empirical Shift Stress Tests (`MSE / MC MSE`, lower is better; `< 1.0` beats MC)
| Domain & Budget | `rot_static` (`p_cv` / `CVaR`) | `as_dis_sym0` (`p_cv` / `CVaR`) | `focused_G_C_sqrt` (`p_cv` / `CVaR`, abst) | `focused_G_C_adapt` (`p_cv` / `CVaR`, abst) |
| :--- | :---: | :---: | :---: | :---: |
| **ieee118 B=128** | 0.443 / 0.106 | 0.604 / 0.175 | 0.470 / 0.116 (0%) | 0.482 / 0.119 (0%) |
| **ieee118 B=256** | 0.498 / 0.096 | 0.711 / 0.165 | **0.481** / 0.100 (0%) | **0.485** / 0.102 (0%) |
| **ieee118 B=512** | 0.509 / 0.109 | 0.760 / 0.178 | 0.529 / **0.097** (0%) | 0.531 / **0.100** (0%) |
| **kf49 B=128** | **5.001** / 1.399 | **3.453** / 1.299 | 1.145 / 1.115 (100%) | 1.145 / 1.115 (100%) |
| **kf49 B=256** | **4.298** / 1.825 | **2.743** / 1.836 | 1.162 / 1.132 (100%) | 1.162 / 1.132 (100%) |
| **kf49 B=512** | **3.608** / 2.354 | **3.308** / 2.230 | 1.094 / 1.087 (100%) | 1.094 / 1.087 (100%) |
| **supply80 B=128** | **4.611** / 1.152 | **4.142** / 1.140 | 1.145 / 1.105 (100%) | 1.145 / 1.105 (100%) |
| **supply80 B=256** | **4.605** / 1.652 | **3.707** / 1.596 | 1.112 / 1.087 (100%) | 1.112 / 1.087 (100%) |
| **supply80 B=512** | **4.509** / 2.489 | **3.738** / 2.194 | 1.014 / 1.019 (100%) | 1.014 / 1.019 (100%) |

### IEEE-118 $\rho$ Response Curve (`B=256`) & Replay-Disjoint Transfer-Benefit Predictor
- **IEEE-118 $\rho$ curve**: Monotonic decline in `focused_G_C_sqrt` (`CVaR` VRF `14.44× → 11.38× → 5.47× → 2.89×` as `cost_sd ∈ {0.04, 0.08, 0.18, 0.35}` and `mean_rho_rms: 0.9154 → 0.8930 → 0.7821 → 0.7068`), staying above white-box `OMC` (`2.35×–2.73×`) throughout.
- **Replay-Disjoint Transfer-Benefit Predictor** (Replay 0 features -> Replays `1..80` aligned/shift and `1..200` exact-null labels, `n=75`, `0` undefined):
  - `B=128`: `AUC = 0.9356`, `Acc = 90.7%`, `Precision = 94.1%`
  - `B=256`: **`AUC = 0.9796`**, **`Acc = 98.7% (74/75)`**, **`Positive-VRF Precision = 100.0%`** (sole error: `ieee118-null-0.020`, `score=0.017`, where 199-replay finite noise gave `vrf=1.051`)
  - `B=512`: `AUC = 0.9533`, `Acc = 93.3%`, `Precision = 98.0%`

---

## 3. Exact Forensic Root-Cause Diagnosis of ALL Remaining `v2.1` Promotion-Gate Failures

All 4 candidates (`focused_G_C_h344`, `focused_G_C_sqrt`, `focused_G_C_adapt`, `focused_G_C_adapt_alpha`) failed the exact same **5 checks** (plus `focused_G_C_h344` also failed `ieee118/lcl95_vs_archive_projected_ce_is`, which `sqrt` and `adapt` fixed). Forensic inspection revealed **3 clean, orthogonal root causes — zero code bugs**:

### Root Cause 1 (THE SOLE SUBSTANTIVE METHOD ISSUE — Causes `G2 cross_domain/lcl95_vs_sym0`, `G3 kf49/vs_axis`, and `G4 kf49/aligned/tost_vs_omc`): **Pilot Centroid Radial Shrinkage under Angular Averaging + `h=4` Power Loss**
- **What happened**: On fresh `suite_seed=2027`, `fit_archive_modes` selected `J=4` pairs on `KF49` (vs `J=6` on `suite_seed=2026`). Because `KF49` triggers when $\ge 2$ of 4 books exceed `1.70` ($\binom{4}{2}=6$ pairwise corners), compressing 6 corners into 4 Euclidean k-means centroids shrinks centroid radial norms via angular averaging (Jensen's inequality / cosine attenuation: $\|\frac{1}{|C_j|}\sum s_i Y_i\| < \frac{1}{|C_j|}\sum \|Y_i\|$).
- **Exact geometric numbers**:
  - `KF49` (`seed=2027`): `J=4`, centroid norms `[2.763, 2.789, 2.840, 2.757]`. After `radius_mult=1.20`, 2 of 4 modes sit strictly below the 2-book trigger (`mode 0`: `V@(1.2m) = [2.20, 1.65, -1.58, -0.62]`, only 1 book > 1.70; `mode 2`: `[1.27, -1.49, 1.61, -1.80]`, only 1 book > 1.70). With narrow `pilot_width=0.35`, mean pilot hit rate fell to **`0.171`**, driving `KF49` abstention under `h=(3,4,4)` to **`37.8%` (`B=128`), `33.1%` (`B=256`), `33.1%` (`B=512`)** (vs `3.0%` at `B=256` in Phase 1).
  - **Same general geometry on `Supply-80`**: centroid norms are `[2.991, 2.958, 3.000, 2.998, 2.967]` while actual archive tail projected norms $\|Y_i\|$ have `mean = 3.709`, `median = 3.708`, `q75 = 4.121`, `q90 = 4.679` — i.e., `1.20 * mode = 3.55–3.60` is STILL below the **median** archive tail radius!
- **Downstream cascade**: That `33.1%` `KF49` abstention caused ALL 3 substantive gate misses:
  1. `G3 kf49/p_raw` & `p_cv` vs `axis_aligned_matched_rank`: `1.91× / 1.92×` (missed `2.0×` by `0.08×`, while `CVaR` still passed at `2.47×`).
  2. `G2 cross_domain/lcl95_vs_sym0`: `KF49` dropped to `2.34×` vs `as_dis_sym0` `4.84×`, pulling All-36 `CVaR` down to `3.78×` vs `4.55×` (even though `focused_G_C_adapt`/`sqrt` beat `as_dis_sym0` on BOTH `IEEE-118` `11.82× vs 6.92×` and `Supply-80` `3.59× vs 3.24×`).
  3. `G4 kf49/aligned/tost_vs_omc`: `focused_G_C_adapt` achieved higher exact PCS than `OMC` (`34.8%` vs `32.3%`), but `33.1%` MC fallbacks raised regret from `~0.14` to `0.1597` vs `OMC` `0.1445` (`diff = +0.0152`, `95% CI [-0.0166, +0.0470]`, crossing `15% * MC_regret = 0.0273`).
- **Zero-Safety-Cost Diagnostic Check (Read-Only Local Probe — NOT Committed Yet)**:
  - Because **ANY in-subspace pilot radial placement** $Z_0 = \mu_{\text{pilot}} + \sigma_p U \xi + Z_\perp$ leaves the exact-null orthogonal coordinate $Z_\perp \sim \mathcal{N}(0, I - U U^\top)$ **100% identically distributed**, changing the **pilot-only** radius preserves **Theorem 5 exact-null safety bit-for-bit (`27/27 <= 1.2297 < 1.25`)** while keeping the main-stage IS proposal `modes` completely untouched!
  - Quick read-only diagnostic on `suite_seed=2027` (`B=256`, `h=4`, `n0=24`, `focused_G_C_adapt`):
    - **`KF49` (12 tasks × 30 replays)**: `rm=1.20` -> `abst=34.7%, p_cv=1.74×, CVaR=2.35×` | **`rm=1.35` -> `abst=1.9%, p_cv=3.65×, CVaR=5.62×`** | **`rm=1.45` -> `abst=0.0%, p_cv=4.11×, CVaR=6.31×`**!
    - **`Supply-80` (6 tasks × 25 replays)**: `rm=1.20` -> `abst=3.3%, p_cv=1.99×, CVaR=3.95×` | **`rm=1.35` -> `abst=0.0%, p_cv=2.02×, CVaR=5.29×`** | **`rm=1.45` -> `abst=0.0%, p_cv=2.02×, CVaR=5.35×`**!

### Root Cause 2 (Scorecard Finite-Sample Noise Artifact — `G1 ieee118/512/ru_bracket`)
- `G1` passed **35/36** checks (`p_raw`, `p_cv`, `target_zero_mass`, and 8/9 `ru_bracket` cells).
- On `ieee118 B=512`, `focused_G_C_adapt` had `mean_fitted = 187.515`, `true_mean = 186.200`, `upper_mean = 195.809`, `bias = +1.315 ± 2.412` (**`bias_zscore = +0.55`**, completely within 1 SE of zero; contrast `crude_mc` `bias_zscore = -2.92`).
- Line 858 of `run_phase2_dev_study.py` used a zero-tolerance point inequality `stats["mean"] <= true.mean() <= u` without accounting for finite-replay Monte Carlo SE (and finite 40k-draw oracle SE). When an IS estimator's downward RU bias shrinks below `0.6 SE` at `B=512`, a zero-tolerance point check fails purely from sampling noise!

### Root Cause 3 (Scorecard Definition Bug — `G5 empirical_shift` on Benign `ieee118` Shift)
- All **27/27 exact-null cells** passed `orthogonal`, `abstention`, and `stratified` (`100%`).
- All **36/36 adversarial shift checks** (`kf49` and `supply80` across `B ∈ {128, 256, 512}`) passed (`100%` abstention, `1.01×–1.16×` MC MSE vs `2.74×–5.00×` blowup for ungated `rot_static` and `as_dis_sym0`).
- On `ieee118` empirical shift, the archive subspace STILL transfers strongly (`rot_static` `CVaR MSE/MC = 0.096` = `10.4×` VRF; `focused_G_C_sqrt` `0.100` = `10.0×` VRF, `0%` abstention, beating `as_dis_sym0` `0.165` on 9/9 checks!). `G5` failed ONLY because line 1266 mechanically demanded `VRF > 1.0 vs BOTH ungated proposals` even when `rot_static` did NOT degrade (`0.096 << 1.0`) and pays zero pilot overhead (`n2=256` vs `232`)!

---

## 4. Concrete Questions & Candidate Remedies for Round 3 (`6.3 Astra Pro` Max)

1. **Principled Pilot Radial Placement (No Domain-Specific Tuning, Exact-Null Safety Preserved)**:
   - Compare two general, domain-agnostic fixes for Euclidean k-means centroid shrinkage in the **pilot stage only** (keeping `h=(3,4,4)`, `n0=(16,24,24)`, and main-stage `modes` unchanged, so Theorem 5 `27/27 <= 1.2297 < 1.25` holds bit-for-bit):
     - **Option P1 (Parameter-Free Cluster Radial-Quantile Pilot)**: Replace `radius_mult * mu_j` in `_draw_pilot` with placing each pilot probe ray along unit direction $\hat u_j = \mu_j / \|\mu_j\|$ at the archive cluster's own **75th percentile (or mean) projected radial norm** $r_j = \min(q_{0.75}(\{\|Y_i\| : i \in C_j\}),\, 4.0)$ (removing the ad hoc `radius_mult=1.20` magic constant altogether while directly correcting Jensen/cosine centroid shrinkage!).
     - **Option P2 (Fixed Universal `radius_mult = 1.40` or `1.45` capped at `4.0`)**: Minimal 1-constant update to existing `_draw_pilot` (already tested in quick diagnostic: `KF49` `34.7% → 0.0–1.9%` abstention, `CVaR` `2.35× → 5.62×–6.31×`; `Supply-80` `3.95× → 5.29×–5.35×`).
     - **Option P3 (Alternative / Pilot-Width or Ray-Clustering Fix)**: Would you prefer fixing `fit_archive_modes` (e.g., spherical / cosine k-means + cluster radial norm restoration for the pilot, or keeping `modes` unchanged for main IS while only fixing pilot radius)?
2. **Single Frozen Primary Candidate for Sealed Confirmation**:
   - Between `focused_G_C_sqrt` and `focused_G_C_adapt` (both beat `focused_G_C_h344` by `+1.0×` CVaR on IEEE-118 and clear `LCL95 > 1.0` vs `archive_projected_ce_is`, while `focused_G_C_adapt_alpha` can be pruned): which ONE should be frozen as our single primary method? (Notice `focused_G_C_sqrt` is simpler, zero extra pilot variance, slightly better on IEEE-118 R&S `3.78 vs 3.94` and Supply-80 near-tie `0.089 vs 0.119`, while `focused_G_C_adapt` has slightly higher `KF49` `p_cv` `1.74× vs 1.65×`.)
3. **Scorecard Refinements for `v2.2` Dev Verification -> Sealed Confirmation**:
   - **G1 `ru_bracket`**: Replace zero-tolerance point check `mean <= true <= upper` with statistical bracket check `bias_zscore <= 2.0` AND `upper_bias_zscore >= -2.0` (consistent with $\mathbb{E}[\widehat{\mathrm{CVaR}}_{\text{fitted}}] \le \mathrm{CVaR}_{\text{true}} \le \mathbb{E}[\widehat{\mathrm{CVaR}}_{\text{upper}}]$ under finite replays).
   - **G5 `empirical_shift`**: Distinguish **harmful shifts** (where ungated baseline `mse_ratio_vs_mc > 1.0`: require gated DIS to beat ungated AND stay bounded near MC, e.g. `<= 1.25`) from **benign/partially-aligned shifts** (where ungated baseline still gets `mse_ratio_vs_mc < 1.0`, like `ieee118` `0.096`: require gated DIS to also achieve `mse_ratio_vs_mc < 1.0` — or within small pilot-cost factor — and beat `crude_mc`, rather than demanding zero-pilot-cost dominance over an unbroken static proposal).
   - Confirm: once `v2.2` passes **100% of `G1–G5`** on a fresh dev verification sweep (`suite_seed=2028` or locked dev seed), are we fully cleared to unlock the **single-shot sealed confirmation** (`pglib_opf_case300_ieee.m` and Kenneth French `2018-01-01` through `2025-12-31`)?
