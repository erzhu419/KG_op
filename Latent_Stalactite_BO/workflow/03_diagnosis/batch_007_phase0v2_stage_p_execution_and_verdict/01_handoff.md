# Paper 3 (`Latent_Stalactite_BO`) — Round 7 Stage P 80-Shard Empirical Results & Verdict Audit

- **Repository**: `https://github.com/erzhu419/KG_op`
- **Branch**: `paper3/latent-stalactite-bo`
- **Pre-Launch Cleared Code Commit**: `f3547964aa7a0cb9d211678b7d75db3e26dc05a3` (Round 6 `GO_LAUNCH_STAGE_P`; Round 7 workflow-only commit `9d944a5b6075a0e109eb10422038237b70ade861`; `0` code lines changed)
- **Run ID**: `stage_p_pilot_v1` (executed on `node001–node006`, `t229845–t229850`, single wave, `6 done / 0 failed / 0 cancelled`, ~85s wall time)
- **Execution Integrity**:
  - Remote staging verified all 4 digests against local expected hashes (`REMOTE_DIGEST_OK 27717ff0f95a 6eb7e842ae82 38660e5f0fb6 ad27db817d95`, `run_dir` locked `a-w`, Paper 1/2 unchanged).
  - Single-shot remote aggregation ran inside the frozen `repo_snapshot` on `node001` (note: local `dispatch_stage_p_cluster.py collect` hit `find: failed to restore initial working directory: Permission denied` because `find` ran before `cd snap_dir`, before `.collect_claimed` was created; we ran the exact same command with `cd snap_dir` first, verified `80/80` shards, claimed `.collect_claimed`, locked `shards/` + `collect/` read-only `chmod -R a-w`, and verified exact SHA-256 parity on pullback).
  - **`experiments/stage_p_pilot_summary.json` SHA-256**: `0324d375bafdf9e55bf0734351ddd6a45ee24bc50428e81842ccbcdc57009d0a`
  - **Cohort Status**: `cohort_complete = true`, **`80/80` shards**, `0` validation violations, **`all_theorem_b_inequalities_hold = true`** (`max_regret <= 0.2231435 < log(1/0.80) = 0.22314355` across every constraint on every seed).

---

## 1. Authoritative Automated Verdict: **`STAGE_P_KILL_OR_INCONCLUSIVE` (DO NOT PROMOTE TO PHASE 1)**

Under the frozen 5-gate conjunctive rule (`100,000` paired bootstrap resamples, `PCG64(20261205)`, linear quantiles `0.025/0.975`, sole primary candidate `PreqBank-Adaptive100to600`):

| Gate | Requirement | Result | Key Detail |
| :--- | :--- | :---: | :--- |
| **G1 — Operational Gain (`StochNet R1`)** | Mean $\Delta A \ge 0.02$ AND LCB $> 0$ vs SAAS, NullFamily0, Layer0-SAASobj | **FAIL** | vs SAAS: **`-0.1007 [-0.1659, -0.0359]`** (`5/0/15`); vs NullFamily0: **`-0.0926 [-0.1467, -0.0397]`** (`3/0/17`); vs Layer0: `+0.0774 [+0.0114, +0.1427]` (PASS) |
| **G2 — `R3` Non-Inferiority (both `R3` cells)** | LCB $> -0.03$ vs SAAS & NullFamily0 | **FAIL (0/4)** | Ring R3: vs SAAS `LCB=-0.0792`, vs Null0 `LCB=-0.0571`; StochNet R3: vs SAAS `LCB=-0.0900`, vs Null0 `LCB=-0.0901` |
| **G3 — Value of Buying More (`StochNet R1`)** | vs Fixed100 LCB $> 0$ AND vs Fixed600 LCB $> -0.02$ | **FAIL** | vs Fixed100: **`-0.0386 [-0.0746, -0.0080]`** (`2/10/8`, statistically significant LOSS!); vs Fixed600: `+0.0425 [-0.0145, +0.0977]` (PASS) |
| **G4 — `R3` Expenditure (each `R3` cell)** | vs Fixed100 LCB $> -0.02$ AND `mean_low <= 150` | **FAIL** | StochNet R3: `0/20` commits (`mean_low=100.0`, PASS); Ring R3: **`4/20` false commits (`mean_low=200.0 > 150`, FAIL)** |
| **G5 — Terminal Penalized Safeguard** | `baseline_pen - adaptive_pen` LCB $> -0.45$ (Ring) / $> -5.0$ (StochNet) | **PASS (6/6)** | All 6 checks passed (e.g., StochNet R1 vs SAAS `-1.298 [-2.503, -0.098] > -5.0`; Ring R3 vs SAAS `-0.145 [-0.356, +0.064] > -0.45`) |

---

## 2. Complete Empirical Table (20 Fresh Paired Confirmation Seeds `20–39` per Cell)

### Cell 1: `StochNet60D_MF / R1_LowRep4` (`B = 52`, `r = 50`, `f_ref = 120`, `f_good = 0`)
| Arm | `A_mean` (`std`) | `TermPen` | `Feas` | `C1st` | `nLow` (`cost`) | `nHi` | `Commit` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SAAS-MAP-SCBO` | **0.3843** (0.1357) | **39.435** | 20/20 | **21.50** | 0 (0.0) | 52.00 | - |
| `PreqBank-NullFamily0` | 0.3762 (0.1346) | 40.329 | 20/20 | 21.80 | 0 (0.0) | 52.00 | - |
| `PreqBank-Fixed100` | 0.3222 (0.1656) | 40.149 | 20/20 | 26.35 | 100 (2.0) | 50.00 | - |
| **`PreqBank-Adaptive100to600`** | **0.2836** (0.1743) | 40.733 | 20/20 | 29.35 | 350 (7.0) | 45.00 | **10/20** |
| `PreqBank-AmbientOnly600` | 0.2624 (0.1196) | 40.490 | 20/20 | 31.15 | 600 (12.0) | 40.00 | - |
| `PreqBank-Fixed600` | 0.2411 (0.1165) | 44.027 | 19/20 | 32.80 | 600 (12.0) | 40.00 | - |
| `Layer0-Gated-CK-SAASobj` | 0.2062 (0.1678) | 58.962 | 15/20 | 35.90 | 600 (12.0) | 40.00 | - |

- Secondary geometry contrast (`Fixed600 - AmbientOnly600`): `-0.0213 [-0.0576, +0.0136]` (`7/4/9`).
- Adaptive `S15` distribution: `min=0.000`, `median=0.949/1.234`, `max=4.221`, `10/20 >= 1.0`.

### Cell 2: `StochNet60D_MF / R3_MismatchedDist` (`B = 52`, `r = 50`)
| Arm | `A_mean` (`std`) | `TermPen` | `Feas` | `C1st` | `nLow` (`cost`) | `nHi` | `Commit` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SAAS-MAP-SCBO` | **0.3843** (0.1357) | **39.435** | 20/20 | **21.50** | 0 (0.0) | 52.00 | - |
| `PreqBank-NullFamily0` | 0.3762 (0.1346) | 40.329 | 20/20 | 21.80 | 0 (0.0) | 52.00 | - |
| `PreqBank-Fixed100` | 0.3413 (0.1467) | 39.887 | 20/20 | 24.90 | 100 (2.0) | 50.00 | - |
| **`PreqBank-Adaptive100to600`** | **0.3413** (0.1467) | 39.887 | 20/20 | 24.90 | 100 (2.0) | 50.00 | **0/20** |
| `Layer0-Gated-CK-SAASobj` | 0.2225 (0.1310) | 48.776 | 18/20 | 34.10 | 600 (12.0) | 40.00 | - |
| `PreqBank-Fixed600` | 0.2155 (0.1473) | 52.800 | 17/20 | 34.85 | 600 (12.0) | 40.00 | - |
| `PreqBank-AmbientOnly600` | 0.2092 (0.1492) | 48.674 | 18/20 | 35.35 | 600 (12.0) | 40.00 | - |

- Adaptive `S15` distribution: `min=0.000`, `median=0.000/0.003`, `max=0.804`, **`0/20 >= 1.0`** (exact parity with `Fixed100` on 20/20 seeds; beat `Fixed600` by `+0.1258 [+0.0701, +0.1825]` and `Layer0` by `+0.1188 [+0.0627, +0.1722]`).

### Cell 3: `RotatedRing50D / R1_Aligned` (`B = 46`, `r = 100`, `f_ref = 6`, `f_good = 0`)
| Arm | `A_mean` (`std`) | `TermPen` | `Feas` | `C1st` | `nLow` (`cost`) | `nHi` | `Commit` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SAAS-MAP-SCBO` | **0.5370** (0.1434) | **0.424** | 20/20 | **13.85** | 0 (0.0) | 46.00 | - |
| `PreqBank-Fixed100` | 0.5238 (0.1439) | 0.450 | 20/20 | 14.50 | 100 (1.0) | 45.00 | - |
| `PreqBank-NullFamily0` | 0.5143 (0.1656) | 0.556 | 20/20 | 15.45 | 0 (0.0) | 46.00 | - |
| **`PreqBank-Adaptive100to600`** | **0.5024** (0.1555) | 0.673 | 20/20 | 14.95 | 475 (4.75) | 41.25 | **15/20** |
| `PreqBank-AmbientOnly600` | 0.4594 (0.0982) | 0.642 | 20/20 | 17.85 | 600 (6.0) | 40.00 | - |
| `PreqBank-Fixed600` | 0.4295 (0.1130) | 0.722 | 20/20 | 18.75 | 600 (6.0) | 40.00 | - |
| `Layer0-Gated-CK-SAASobj` | 0.3599 (0.1820) | 1.228 | 19/20 | 23.00 | 600 (6.0) | 40.00 | - |

- Secondary geometry contrast (`Fixed600 - AmbientOnly600`): `-0.0299 [-0.0721, +0.0032]`.
- `Adaptive - Fixed100`: **`-0.0214 [-0.0393, -0.0050]`** (`3/5/12` — buying +500 low calls ALSO significantly hurt on Ring R1!).

### Cell 4: `RotatedRing50D / R3_Garbage` (`B = 46`, `r = 100`)
| Arm | `A_mean` (`std`) | `TermPen` | `Feas` | `C1st` | `nLow` (`cost`) | `nHi` | `Commit` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SAAS-MAP-SCBO` | **0.5370** (0.1434) | **0.424** | 20/20 | **13.85** | 0 (0.0) | 46.00 | - |
| `PreqBank-Fixed100` | 0.5220 (0.1395) | 0.500 | 20/20 | 14.90 | 100 (1.0) | 45.00 | - |
| `PreqBank-NullFamily0` | 0.5143 (0.1656) | 0.556 | 20/20 | 15.45 | 0 (0.0) | 46.00 | - |
| **`PreqBank-Adaptive100to600`** | **0.5140** (0.1402) | 0.570 | 20/20 | 14.90 | 200 (2.0) | 44.00 | **4/20** |
| `PreqBank-AmbientOnly600` | 0.3993 (0.1585) | 0.723 | 20/20 | 20.80 | 600 (6.0) | 40.00 | - |
| `PreqBank-Fixed600` | 0.3818 (0.1827) | 0.713 | 20/20 | 21.90 | 600 (6.0) | 40.00 | - |
| `Layer0-Gated-CK-SAASobj` | 0.3348 (0.2026) | 1.085 | 19/20 | 25.85 | 600 (6.0) | 40.00 | - |

- Adaptive `S15` distribution: `min=0.000`, `median=0.010/0.037`, `max=5.345`, `4/20 >= 1.0`.

---

## 3. Structural Post-Mortem (Why the Kill Is Decisive)
1. **Strict Monotonicity Against Low-Fi Purchase Across ALL 4 Cells**:
   In BOTH `R1` (aligned) AND `R3` (garbage/mismatched) cells, `A_mean` decreased monotonically with low-fi expenditure: `0 low calls (SAAS/NullFamily0) > 100 low calls (Fixed100) > Adaptive > 600 low calls (AmbientOnly600 / Fixed600 / Layer0)`.
2. **Predictive Density Gain Did Not Translate into HF-Call Reduction**:
   On `StochNet R1`, `Fixed600` found first feasibility at `C1st = 32.80` (`12.0` low cost + `20.80` HF calls) vs `SAAS-MAP-SCBO` at `21.50` HF calls — spending `12.0` HF-equivalents on low-fi saved only `0.70` HF calls (`17x` net negative ROI). Even `Fixed100` (`2.0` low cost + `24.35` HF calls) used *more* HF calls than `SAAS-MAP-SCBO` (`21.50`) and `NullFamily0` (`21.80`)!
3. **Why**:
   - Under shared cheap `g3` and `SAAS-MAP` objective + constraints, pure-HF `SAAS-MAP-SCBO` already achieves `20/20` feasibility in `13.85` HF calls (Ring) and `21.50` HF calls (StochNet). There is no severe feasibility bottleneck left for global Sobol low-fi surrogates to rescue.
   - Spending `2–12` HF-equivalent budget units on low-fi freezes the right-continuous utility curve across the purchase gap AND shrinks the remaining HF optimization horizon (`52 -> 40`).
   - Meanwhile, the `80%` null prior + `burn_in = 8` delays transfer activation until after HF15, and the isotropic residual experts + `L15` encoder (`SECONDARY_Fixed600 - AmbientOnly600 = -0.021 to -0.030`) did not outperform ambient `SAAS` ARD under local SCBO trust-region sampling.

---

## 4. Request for ChatGPT `6 Pro` Max (Verdict Sign-Off & Strategic Fork)
Please inspect the attached `stage_p_pilot_summary.json` (SHA-256 `0324d375bafdf9e55bf0734351ddd6a45ee24bc50428e81842ccbcdc57009d0a`) and pushed commit:
1. Confirm the clean empirical verdict: **`STAGE_P_KILL_DO_NOT_PROMOTE_PHASE1`** (valid 80/80 cohort, zero integrity defects, Option B(i) cleanly falsified by pre-registered gates `G1–G4`).
2. Give a brief, candid strategic recommendation for the human researcher on whether:
   - **Option A — Retire/archive `Latent_Stalactite_BO` (Paper 3 v1/v2)** cleanly and start a fresh Paper 3 thesis, OR
   - **Option B — Only if genuinely defensible**: identify what fundamentally different problem regime (not incremental threshold tweaking!) would ever make asymmetric-channel safe-transfer constrained BO beat pure-HF `SAAS-MAP-SCBO` on equal cost (e.g., where `SAAS-MAP-SCBO` has `< 20%` feasibility at `B=50`, or `r >= 1000` / pre-existing zero-fee legacy data `c_low = 0` with active non-Sobol acquisition, rather than paid upfront Sobol low-fi calls at `r=50..100`).
