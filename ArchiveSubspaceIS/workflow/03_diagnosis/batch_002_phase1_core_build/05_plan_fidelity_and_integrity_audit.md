# Plan-Fidelity, Anti-Cheating & Phase 1 Dev Milestone Dossier (`batch_002_phase1_core_build`)

- **Repository**: `https://github.com/erzhu419/KG_op`
- **Branch**: `paper8/archive-subspace-is`
- **Verified Code `HEAD` (Run Provenance)**: `343f1f58b407a5af2ae3838728d718c8a821e12e`
- **Protocol Manifest**: `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2.json` (`protocol = 2.0`, SHA-256 `49e2afa341d67d4b...`)
- **Cluster Execution Batch ID**: `50d1912e3229473ae6f333de7327f7844817e8320ea71b90a6bcaff76e22cede` (96 shards, 6/6 chunks + atomic reduce passed on Linux cluster `node007` under Python 3.10.14 / NumPy 2.2.6 / SciPy 1.15.3 with `OMP=MKL=OPENBLAS=1` and HiGHS `threads=1`)
- **Independent Forensic Re-Audit (`read-only` Codex `gpt-6.3-astra @ ultra`)**: `P0_COUNT: 0` (`ArchiveSubspaceIS/workflow/03_diagnosis/batch_002_phase1_core_build/02_codex_reaudit.md`), followed by a 14-line Python 3.10 streaming SHA-256 fix (`P1-10`, 91/91 pytest passed).
- **Hard Isolation Verification**:
  - Frozen Paper 4 (`MetaPrior_FourPillars/`) Git tree: `4c433236fa766b60d63370aa56afa02a8ca8219b` (**0 bytes diff** vs frozen commit `62310b4b`).
  - Sealed confirmation splits (`pglib_opf_case300_ieee.m` and Kenneth French dates `>= 2011-01-01`): **STRICT ZERO ACCESS**, enforced unconditionally in both loaders (no bypass flag permitted).
  - Realized exact-null fitted-subspace orthogonality: `||D_null @ U_hat||_F = 1.66e-16` (`IEEE-118`, `k=3`), `1.30e-16` (`KF49`, `k=4`), `3.79e-16` (`Supply-80`, `k=5`), verified across 16.8M focused-probe indicator comparisons (`1.008%`, `1.012%`, `0.994%` vs `1.000%` nominal).

---

## 1. Plan-vs-Implementation Fidelity Table (`v2.0` Protocol)

| Planned Component (`ROADMAP.md` v2.0 / Round 1 Triage) | Status | Exact Verification / Caveat |
| :--- | :--- | :--- |
| Real-Time Ramp-Constrained Corrective DC-OPF on official `PGLib IEEE-118` (`186/186` `rateA`) + PD Heat Kernel $\exp(-2.5 L_{\rm norm})$ (`min_eig = +0.04487`) | **EXACT** | `ieee_corrective_opf.py`; SHA-256 verified before parsing; single-thread HiGHS verified. |
| Unpermuted Nonlinear `KF49` (`1999-01-01..2010-12-31`, `3,019` daily rows, original 49-industry Cholesky, parity-disjoint archive vs target signs) | **EXACT** | Zero cross-split sign-vector intersection (`8` even archive configs vs `8` odd target configs); within-split repetition across 12 tasks noted transparently. |
| Multi-Echelon Supply-80 Nonlinear Recourse (`d=80`) + Fitted-Subspace Exact-Null Controls (`< 1e-10`) on all 3 domains | **EXACT** | Realized overlaps `<= 3.79e-16` across all 3 domains; population-disjoint stresses tracked separately as `empirical_shift`. |
| Spectral Engine (`M1` sample-weighted, `M1b` capped task-weighted, `M2` independent-block symmetrized + Conditional Weighted-Wishart Interlacing + Antipodal Ray k-means++) | **EXACT** | Sign-flip and orthogonal-rotation invariance verified to `5.5e-15` across 1,040 basis changes. |
| `AS-DIS-GC` (`focused_G_C`, $h_{\min}=3$, `n0=16` at `B=128`, `n0=24` at `B=256,512`, $\alpha=0.10$, clipped opposite-fold CV `[0,0.01]`, unnormalized weighted RU CVaR + out-of-fold upper bracket) | **EXACT** | Core mechanism active (`94.4%–98.9%` activation on aligned targets; `98.5%–100%` abstention on exact nulls). |
| Full 24-Arm Matrix incl. Exact White-Box `omc_structural_trigger_is`, `archive_projected_ce_is`, `axis_aligned_{matched,tuned}`, `unimodal_*`, `Broad×Focused × G-A/G-B/G-C`, 15-Arm R&S + Near-Tie + Physical Call Ledger | **EXACT** | Zero task dropping across all 36 aligned targets; exact pairwise equal-task harmonic VRF; analytical/quadrature exact CVaR truth on all 9 exact-null controls. |
| `deo_murthy_ssis` Literature Comparator (`P1-05` caveat) | **MODIFIED_OR_COMPROMISED** | Implemented as a pilot-calibrated quadratic transformation $T_j(x)=x_j(1+c_j|x_j|)$ with exact Jacobian/likelihood ratio rather than the exact published Algorithm 1 scaling map of Deo & Murthy (2023). Must either be documented accurately as a quadratic SSIS variant or upgraded before confirmation. |
| IEEE Off-Trigger Aggregate Ramp Balance (`P1-04` caveat) | **MODIFIED_OR_COMPROMISED** | Off-trigger observations (`max raw util <= 1.0`) return zero loss without checking aggregate minimum-generation floor (e.g., `2984.9 MW` demand vs `2985.9 MW` min gen). OMC remains exact for the trigger-defined event; should note clearly or enforce balance cleanly. |
| Sealed Confirmation (`IEEE-300` & KF49 `2018–2025`) | **DROPPED_OR_DEFERRED** | Properly **HELD** — strict `v2` G5 (`15/27` PASS, `12/27` FAIL) and `G2`/`G4` diagnostic findings must be resolved first! |

---

## 2. Complete Full-Scale Dev Results (`dev_replays=80`, `null_replays=200`, `smoke=False`)

### 2.1 Archive Subspace Recovery (12 Archive Tasks × 4,096 Draws = 49,152 Archive Calls/Domain)
| Domain | Ambient `d` | `k_wishart (M1)` | `k_wishart (M1b)` | `k_mp` | `k_axis_tuned` | Mean Target `rho_rms` | Archive Fit Wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **IEEE-118** | 99 | **3** | 3 | 3 | 8 | `0.738` (range `0.645–0.767`) | 8.91 s |
| **KF49** | 49 | **4** | 4 | 4 | 8 | `0.926` (range `0.915–0.940`) | 2.26 s |
| **Supply-80** | 80 | **5** | 5 | 5 | 8 | `0.749` (range `0.728–0.761`) | 5.05 s |

### 2.2 Primary Aligned Results at `B = 256` (All 12 Target Tasks per Domain, No Task Dropping)
*(Columns report `pooled VRF vs MC` / `equal-task harmonic VRF vs MC`.)*

| Arm | IEEE-118 `p_cv` | IEEE-118 `CVaR_99` | KF49 `p_cv` | KF49 `CVaR_99` | Supply-80 `p_cv` | Supply-80 `CVaR_99` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`focused_G_C` (Primary)** | **5.70× / 5.92×** | **14.08× / 13.86×** | **3.53× / 3.40×** | **6.50× / 5.91×** | **1.47× / 1.42×** | **3.57× / 3.52×** |
| `focused_G_A` | 6.26× / 6.54× | 13.99× / 13.66× | 3.19× / 3.12× | 6.51× / 5.79× | 1.36× / 1.32× | 3.10× / 3.05× |
| `focused_G_B` | 5.47× / 5.68× | 13.21× / 13.01× | 3.21× / 3.08× | 6.04× / 5.69× | 1.47× / 1.44× | 3.60× / 3.57× |
| `broad_G_C` | 5.00× / 4.92× | 7.77× / 7.53× | 2.46× / 2.38× | 3.75× / 3.66× | 1.15× / 1.13× | 3.03× / 2.99× |
| `M1b_focused_G_C` | 5.56× / 5.80× | 13.50× / 13.30× | 3.18× / 3.06× | 5.86× / 5.36× | **1.62× / 1.59×** | **3.63× / 3.61×** |
| `M2_focused_G_C` | 4.66× / 4.90× | 10.15× / 9.92× | 1.46× / 1.42× | 2.13× / 2.05× | 0.75× / 0.73× | 1.37× / 1.36× |
| `as_dis_sym0_nopilot` (ungated antipodal) | 4.63× / 4.75× | 8.03× / 7.70× | 3.01× / 2.93× | 5.15× / 5.03× | 1.40× / 1.42× | 3.25× / 3.20× |
| `rot_static_dis_nopilot` / `naive_warm_is` (ungated static) | **8.33× / 8.49×** | **15.18× / 14.98×** | **0.57× / 0.57×** | 2.53× / 1.75× | **0.45× / 0.45×** | 1.22× / 1.22× |
| `naive_warm_is_nondefensive` | 8.65× / 8.96× | 16.75× / 16.69× | **0.38× / 0.39×** | 2.78× / 1.87× | **0.11× / 0.12×** | 1.28× / 1.30× |
| **`omc_structural_trigger_is` (white-box)** | **1.71× / 1.66×** | **1.60× / 1.52×** | **10.66× / 10.58×** | **7.71× / 7.54×** | **2.20× / 2.16×** | **2.20× / 2.13×** |
| `archive_projected_ce_is` | 2.26× / 2.12× | 2.72× / 2.77× | 0.91× / 0.91× | 0.92× / 0.93× | 0.91× / 0.91× | 0.90× / 0.90× |
| `axis_aligned_matched_rank` | 0.88× / 0.88× | 0.92× / 0.92× | 0.92× / 0.91× | 0.93× / 0.93× | 0.90× / 0.90× | 0.90× / 0.90× |
| `axis_aligned_tuned_rank` | 0.93× / 0.92× | 1.29× / 1.28× | 0.91× / 0.91× | 0.92× / 0.93× | 0.90× / 0.90× | 0.91× / 0.91× |
| `unimodal_antipodal` | 0.80× / 0.82× | 1.85× / 1.81× | 0.91× / 0.91× | 0.92× / 0.93× | 0.87× / 0.85× | 0.95× / 0.95× |
| `deo_murthy_ssis` | 0.72× / 0.72× | 0.73× / 0.72× | 0.75× / 0.74× | 0.76× / 0.79× | 0.70× / 0.69× | 0.77× / 0.77× |
| `cold_projected_ce_is` | 0.38× / 0.37× | 0.51× / 0.50× | 0.42× / 0.42× | 0.67× / 0.68× | 0.34× / 0.34× | 0.64× / 0.63× |
| `cold_full_ce_is` | 0.25× / 0.26× | 0.48× / 0.47× | 0.40× / 0.39× | 0.73× / 0.76× | 0.20× / 0.20× | 0.65× / 0.65× |
| `crude_mc` | 1.00× / 1.00× | 1.00× / 1.00× | 1.00× / 1.00× | 1.00× / 1.00× | 1.00× / 1.00× | 1.00× / 1.00× |

- **Budget Sweep (`B=128` / `B=256` / `B=512`) for `focused_G_C` (`p_cv` harm / `CVaR_99` harm)**:
  - `IEEE-118`: `7.20× / 11.10×` (`B=128`), `5.92× / 13.86×` (`B=256`), `5.62× / 13.97×` (`B=512`) — beats `broad_G_C` (`2.88× / 3.86×` at `B=128`) by **`2.5×–2.9×`** by slashing false abstention from `16.8%` to `0.2%`!
  - `KF49`: `2.12× / 3.30×` (`B=128`), `3.40× / 5.91×` (`B=256`), `3.52× / 5.96×` (`B=512`).
  - `Supply-80`: `1.50× / 3.27×` (`B=128`), `1.42× / 3.52×` (`B=256`), `1.52× / 3.59×` (`B=512`).
- **Exact Unbiasedness (`G1` — 9/9 PASS)**: `p_raw` / `p_cv` bias `|z| <= 1.35` across all 9 domain-budget cells; target zero-mass (`0.9904` vs `0.9904` oracle on IEEE; `0.9911` vs `0.9911` on KF49; `0.9895` vs `0.9896` on Supply-80).
- **Exact Pairwise Equal-Task Harmonic VRF of `focused_G_C` at `B=256` (`p_cv` / `CVaR_99`)**:
  - vs `omc_structural_trigger_is`: **IEEE `3.40× / 8.71×`**, KF49 `0.32× / 0.78×`, Supply-80 `0.64× / 1.56×`.
  - vs `archive_projected_ce_is`: **IEEE `2.27× / 3.29×`**, **KF49 `3.72× / 6.30×`**, **Supply-80 `1.56× / 3.89×`**.
  - vs `axis_aligned_matched_rank`: **IEEE `6.79× / 15.19×`**, **KF49 `3.72× / 6.29×`**, **Supply-80 `1.57× / 3.90×`** (**G3 PASS**).
  - vs `deo_murthy_ssis`: **IEEE `8.62× / 19.02×`**, **KF49 `4.53× / 7.36×`**, **Supply-80 `2.03× / 4.52×`**.
  - vs `rot_static_dis_nopilot`: IEEE `0.75× / 0.91×`, **KF49 `2.79× / 1.96×`** (pooled `6.22× / 2.57×`), **Supply-80 `2.61× / 2.57×`** (pooled `3.27× / 2.92×`).
  - vs `as_dis_sym0_nopilot`: **IEEE `1.36× / 1.71×`**, **KF49 `1.15× / 1.19×`**, Supply-80 `0.92× / 1.08×`.

### 2.3 15-Arm 6-Policy Ranking & Selection (`B = 256`, Physical Calls `1,416` vs Allocated `1,536`)
| Domain / Regime | `focused_G_C` Regret / PCS | `as_dis_sym0` | `rot_static` | `OMC` (white-box) | `archive_ce` | `axis_matched` | `crude_mc` | `SSIS` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **IEEE-118 Aligned** | **3.29 / 77.2%** | 4.86 / 71.0% | **2.76 / 78.5%** | 13.94 / 49.4% | 10.06 / 63.2% | 28.83 / 32.4% | 25.65 / 37.0% | 35.22 / 29.6% |
| **IEEE-118 Near-Tie** | **0.313 / 51.9% (100% tol)** | 0.318 / 49.4% | 0.314 / 50.6% | 2.470 / 46.9% | 4.456 / 51.2% | 42.60 / 23.7% | 36.59 / 26.9% | 57.76 / 20.6% |
| **KF49 Aligned** | **0.135 / 30.4%** | 0.154 / 30.0% | 0.176 / 19.4% | **0.131 / 32.8%** | 0.205 / 16.0% | 0.204 / 16.1% | 0.204 / 16.1% | 0.207 / 14.2% |
| **KF49 Near-Tie** | 0.0096 / 27.5% | 0.0099 / 23.7% | **0.0076 / 31.9%** | 0.0096 / 21.2% | 0.0136 / 5.0% | 0.0136 / 5.0% | 0.0136 / 5.6% | 0.0135 / 3.7% |
| **Supply-80 Aligned** | **0.038 / 97.4% (#1/15!)** | 0.076 / 95.7% | 0.175 / 91.4% | 0.240 / 86.0% | 1.063 / 60.5% | 1.062 / 60.6% | 0.932 / 63.9% | 1.247 / 55.2% |
| **Supply-80 Near-Tie** | 0.071 / **90.0%** (98.8% tol) | **0.052** / 88.1% | 0.158 / 78.7% | 0.291 / 68.8% | 0.989 / 46.9% | 0.989 / 46.9% | 0.769 / 51.2% | 1.137 / 43.8% |

- On **Supply-80 Aligned**, `focused_G_C` beats ALL **14/14** baselines (PASSING original G4 completely: **`6.27×` lower regret than OMC**, `24.4×` lower than MC, `2.0×` lower than `as_dis_sym0`, `4.6×` lower than `rot_static`).
- On **IEEE-118 Aligned**, `focused_G_C` crushes **12/14** baselines (`4.23×` lower regret & `+27.8pp` PCS vs OMC, `3.05×` vs `archive_ce`, `7.79×` vs MC, `1.48×` vs `as_dis_sym0`), statistically indistinguishable from ungated `rot_static` (paired regret diff `+0.53`, 95% CI `[-0.09, +1.16]`).
- On **KF49 Aligned**, `focused_G_C` crushes **13/14** baselines (`1.52×` vs MC/archive_ce/SSIS, `1.31×` vs `rot_static`) and statistically ties white-box oracle `OMC` (paired regret diff `+0.0039`, 95% CI `[-0.0136, +0.0214]`).

### 2.4 Empirical Shift Stress Tests (`B = 256`, `MSE / MSE_MC`)
| Domain (Shift Type) | `focused_G_C` Abst / `p_cv` / `CVaR` | `as_dis_sym0` (ungated) | `rot_static` (ungated) | `archive_ce` |
| :--- | :--- | :--- | :--- | :--- |
| **IEEE-118** (N-2 topology outage — partial overlap) | **0.0% / 0.269 (`3.7×` VRF) / 0.100 (`10.0×` VRF)** | 0.0% / 0.329 / 0.162 | 0.0% / 0.231 / 0.098 | 22.5% / 0.458 / 0.297 |
| **KF49** (Rotated disjoint industry books) | **98.8% / 1.303 / 1.157** | **0.0% / 4.287 / 1.818** | **0.0% / 4.706 / 1.882** | 99.2% / 1.115 / 1.140 |
| **Supply-80** (Disjoint shifted network) | **99.9% / 1.124 / 1.077** | **0.0% / 4.399 / 1.585** | **0.0% / 5.636 / 1.744** | 99.8% / 1.122 / 1.076 |

*(At `B=512`, `focused_G_C` holds `KF49` shift to `1.173 / 1.018` vs `rot_static` `4.144 / 3.601` and `as_dis_sym0` `3.466 / 2.517`, and holds `Supply-80` shift to `1.070 / 1.053` vs `rot_static` `4.974 / 2.522` and `as_dis_sym0` `3.926 / 2.439`!)*

### 2.5 IEEE-118 Projection Alignment Response Curve (`B = 256`, 4 Paired Operating Days)
| `cost_sd` | Mean `rho_rms` | `OMC` `p_cv` / `CVaR` | `rot_static` `p_cv` / `CVaR` | `focused_G_C` `p_cv` / `CVaR` |
| ---: | ---: | :--- | :--- | :--- |
| `0.04` | `0.755` | `1.60×` / `1.66×` | `7.81×` / `19.53×` | **`7.88×` / `18.63×`** |
| `0.08` | `0.750` | `1.53×` / `1.59×` | `7.92×` / `20.27×` | **`8.21×` / `19.31×`** |
| `0.18` | `0.745` | `1.45×` / `1.48×` | `5.16×` / `12.25×` | `2.42×` / **`13.52×`** *(see §3.2!)* |
| `0.35` | `0.713` | `1.28×` / `1.31×` | `4.00×` / `8.82×` | `2.64×` / **`10.46×`** |

### 2.6 Powered 200-Replay Exact-Null Safety (`27` Cells -> `15 PASS`, `12 FAIL` under Strict `v2` G5)
- **ALL 27/27 cells PASS the abstention Clopper–Pearson 95% LCL gate (`>= 0.95`)**: observed abstention `196/200` to `200/200` (`98.0%–100.0%`, `CP LCL = 0.9548–0.9851`).
- **ALL 9/9 cells at `p = 0.005` PASS strict `v2` G5 across all 3 domains and all 3 budgets (`128, 256, 512`)!**
- **Exact decomposition of the 12 strict `v2` G5 failures (`U95 > 1.25`)**:
  1. **7/12 failures had LITERALLY `0 / 200` (`100.0%`) false activations!** Every single one failed solely because pure abstention has theoretical pilot-tax ratio $B/(B-n_0) = 1.143$ (`B=128`) or `1.103` (`B=256`), so at `R = 200` replays the 95% bootstrap upper CI routinely reaches `1.261–1.346 > 1.25` even when the gate NEVER fires!
  2. **5/12 failures had `1..4 / 200` false activations (`p = 0.010` or `0.020`) — exposing a genuine `CVaR_99` tail-weight vulnerability**:
     - Worst case: `ieee118 B=512 null-0.020` (`3/200` false activations, `98.5%` abstention, `p_raw = 1.131`, `U95 = 1.236` PASS) hit **`cvar_99 MSE/MC = 2.041` (`U95 = 3.279`)**!
     - On that same cell, ungated `rot_static` hit **`15.995×` CVaR MSE/MC** and `as_dis_sym0` hit **`12.985×` CVaR MSE/MC** (vs only `3.845×` and `3.412×` on `p_raw`!).

---

## 3. Forensic Root-Cause Diagnosis of the 3 Open Methodological Gaps

1. **Gap 1 — Why 3/200 False Activations Doubled `CVaR_99` MSE on `ieee118-null-0.020 B=512` (Genuine Statistical Discovery)**:
   - Under `alpha = 0.10`, a single nominal draw landing in an exact-null event gets weight $W_i \approx 1/\alpha = 10$. For `p`, `10` inflates variance by `~3.8×–10×`, so `1.5%` false activation adds only `+0.06` to `p` MSE.
   - For **`CVaR_99` (`1 - beta = 0.01`)**, a single weight-$10$ draw carries `10 / 488 = 2.05% > 1%` of total mass, saturating the entire 1% RU quantile tail and causing a **`~70×` squared-error spike on that replay**!
   - Meanwhile, at $n_0 = 24, p = 0.02$, $h_{\min}=3$ still allows `P(Bin(24,0.02) >= 3) = 1.24%` (`~2.5/200` false activations).
   - **Candidate Remedy 1**: Increase `h_min` from `3` to `4` at `n0 = 24` (`P(Bin(24,0.02) >= 4) = 0.15%`, an **`8×` cut** in false activations, while aligned focused hit rates are `35%–70%` -> `8–17` expected hits!) **AND/OR** use a pilot-evidence-adaptive defensive floor $\alpha(h)$ (e.g., $\alpha = 0.25$ for marginal $h \in \{3, 4\}$, smoothly lowering to $\alpha = 0.10$ for strong evidence $h \ge 6$ — 100% pilot-measurable so Theorem 1 unbiasedness holds identically, cutting worst-case CVaR squared weight spike by `(10/4)^2 = 6.25×`!).
2. **Gap 2 — Why `focused_G_C` Lost `p_cv` on `ieee118-target-5` (`1.53×` vs `rot_static` `4.06×`) and `cost_sd=0.18 target-3` (`0.76×` vs `2.45×`) While Winning `CVaR_99` (`11.90×` vs `8.28×`)**:
   - Look at `IEEE-118` `B=256/512` & N-2 shift: **`focused_G_A` (`6.54×` / `6.31×`) consistently beat `focused_G_C` (`5.92×` / `5.62×`) on `p_cv`**!
   - Root cause: When a target day has a dominant mode plus a smaller secondary mode that happens to get `0` hits in `n0/J` focused pilot draws, `G-C`'s local mode reweighting concentrates nearly all mass on the dominant mode (great for `CVaR_99`!), starving the secondary mode so rare events there take defensive weight $W_i \approx 10$ and inflate `p_cv` variance.
   - **Candidate Remedy 2**: Add an explicit **prior-preserving mode-weight shrinkage floor** inside `G-C` (blending `G-C`'s empirical mode weights with a conservative floor proportional to the archive mode prior $w_j$, e.g., `(1 - lambda_floor) * pi_GC + lambda_floor * pi_GA` with `lambda_floor ~ 0.25–0.35`, OR empirical-Bayes Dirichlet pseudocount $\kappa$ scaled to `n0/J`), preventing any active-sign archive mode from being starved to near-zero while retaining full sign-flip adaptability on `KF49` and `Supply-80`!
3. **Gap 3 — Benchmark & Scorecard Framing (`G2`, `G4`, `G5`, and `Supply-80` Ceiling)**:
   - On `Supply-80`, Theorem 3's exact leakage ceiling (`vrf_ceiling = 1.99×` at `rho = [0.94, 0.81, 0.75, 0.64, 0.57]`) **predicts** why `p_cv` is `1.42×–1.62×` while `CVaR_99` reaches `3.57×–3.63×` and R&S hits #1/15 (`97.4%` PCS, `6.27×` lower regret than OMC).
   - On `KF49`, white-box `OMC` (`10.58×` `p_cv`) is an exact analytical halfspace oracle (`S ≈ p`), whereas `focused_G_C` beats EVERY black-box & archive baseline (`3.72×–6.30×`) and statistically ties `OMC` in R&S (`0.135` vs `0.131`).
   - On `G5`, requiring `U95 <= 1.25` at `R = 200` when `B / (B - n0) = 1.143` at `B = 128` fails **even at 200/200 (100.0%) abstention** purely from finite-replay bootstrap CI width!

---

## 4. Questions for Round 2 ChatGPT Web `6.3 Astra Pro` (max) Deep Analysis

We are continuing on our existing canonical thread (`ArchiveSubspaceIS-code-gpt`) and holding sealed confirmation (`IEEE-300` & KF49 `2018–2025`) strictly untouched until dev convergence. Please give a rigorous, constructive *Operations Research* critique covering:

1. **Mechanism Upgrades (Propose & Rank ≥2 Concrete Solutions for Gap 1 & Gap 2)**:
   - For **Gap 1 (`CVaR_99` tail-weight amplification under rare exact-null false activations)**: Compare (i) raising $h_{\min}=4$ at $n_0=24$, (ii) pilot-evidence-adaptive defensive floor $\alpha(h)$ (keeping exact Theorem 1 unbiasedness), and (iii) any tighter theoretical CVaR exact-null safety theorem (e.g., characterizing the `(1-beta)` vs `alpha` interaction `W_max / (n2 * (1 - beta))` as a **new named theoretical insight in Section 3**!).
   - For **Gap 2 (secondary-mode starvation in `focused_G_C` on `IEEE-118` `target-5` / `cost_sd=0.18`)**: Recommend the cleanest principled Bayesian/Dirichlet shrinkage floor inside `G-C` (zero per-domain tuning!) so we recover `G-A`'s `IEEE-118` stability while keeping `G-C`'s `KF49`/`Supply-80` sign-flip dominance.
2. **Honest Positioning of `AS-DIS-GC` vs White-Box `OMC` and Ungated Archive Proposals (`rot_static` / `as_dis_sym0`)**:
   - Does this 3-domain phase-diagram pattern (`IEEE-118` beats OMC `3.4×/8.7×`, `KF49` OMC wins linear-trigger `p` while `AS-DIS-GC` beats all black-box/archive baselines `3.7×–7.4×` & ties OMC in R&S, `Supply-80` Theorem 3 predicts `~2×` `p` ceiling while `AS-DIS-GC` beats OMC `1.56×` on `CVaR` & `6.27×` on R&S; ungated `rot_static`/`sym0` implode `4.3×–16.0×` under sign flips/shifts/nulls) **strengthen** the paper's core title *"When Should a Simulation Archive Guide Rare-Event Sampling?"* — or do we need any additional ablation/adjustment before touching sealed confirmation?
3. **Clean Dev-to-Confirmation Promotion Criteria**:
   - Given the `200/200` abstention `B=128` CI-width artifact (`1.143 + SE > 1.25`), what exact statistically sound `G5` confirmation test (e.g., `R = 400–500` replays, testing `MSE/MC <= B/(B-n0) + delta` vs fixed `1.25`, or fixing `n0 = 12` at `B = 128`) should replace the infeasible `B=128, R=200, U95<=1.25` rule without lowering scientific rigor?
   - Should we also upgrade `deo_murthy_ssis` (`P1-05`) to the exact Algorithm 1 map and fix `P1-04` (IEEE off-trigger balance) before launching sealed `IEEE-300` & KF49 `2018–2025`?
   - What is your concrete Go / Fix-First recommendation for Phase 2 before touching sealed confirmation?

Please respond strictly in **English**.
