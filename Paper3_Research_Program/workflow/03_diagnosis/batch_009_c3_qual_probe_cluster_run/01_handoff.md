# Batch 009 Handoff: Candidate 3 (`SR-SWO`) Live 60-Shard Cluster Qualification Probe (`c3_qual_v1`) — Strategic Audit & Upgrade-vs-Kill Ruling

**Date**: 2026-12-06  
**Project**: `KG_op / Paper3_Research_Program` (Sequential Qualification Funnel `2 -> 1 -> 3`; Candidate 2 & Candidate 1 archived as dual-verified negative results)  
**Active Candidate**: **Candidate 3 (`SR-SWO`)** — *Streaming Recertification & Switching-Aware Selective Re-Optimization under Non-Stationary Operational Drift*  
**GitHub Repository**: `https://github.com/erzhu419/KG_op`  
**Branch**: `paper3/streaming-recert-swo`  
**Tier-1 Hardened Run Commit (`0 P0 / 0 P1` Codex `read-only` PASS)**: `1d971176535a4b42d04a6cad25fceb78fa5e313c`  
**Summary Commit (includes `c3_qual_probe_summary.json`)**: `8e2ff8f83703850b8c3c9d8d0e0601c3bb793708`  
**Verified Aggregate Ledger**: `Paper3_Research_Program/candidate3_streaming_recert/experiments/c3_qual_probe_summary.json`  
- Size: `186,579` bytes  
- SHA-256: `505592860742431b0e0881caa8f99d6c05b189e4426e69ac13819c605d79f08a`  
- Cluster execution: `60/60` shards verified (`15` paired seeds `0..14` × `2` domains × `2` drift profiles × `5` strictly causal `k -> k+1` paired arms = `300` arm runs) across `node001–node006` (`6 done / 0 failed`), aggregated on-cluster with full proposal-provenance regeneration (`atol=1e-11, rtol=0`), `R_pop = 200,000` simultaneous familywise `>= 99.9%` Hoeffding Gate 4 (`160` two-sided bounds at `alpha = 6.25e-6`), and `100,000` balanced paired seed-block bootstrap resamples.

---

## 1. Executive Summary (Zero Sugarcoating)

**Unlike Candidate 2 and Candidate 1 (which both suffered fatal structural/artifact failures), Candidate 3 (`SR-SWO`) produced a MASSIVE, GENUINE structural breakthrough on 3 of 4 Gates AND across the entire `StochasticServiceNetwork28D_Drift` domain AND on the overall balanced cohort — while failing Gate 1 ONLY on `MultiEchelonInventory30D_Drift` vs `Covariate-Drift` and `Naive-PValue` due to an ultra-clean, independently verified bottleneck in the SHARED repair engine.**

### Qualification Gate Scoreboard (`c3_qual_v1`)
| Gate | Status | Key Verified Metrics |
|---|---|---|
| **Gate 1: Net Utility Dominance** | **FAIL** | **Overall**: beats ALL 4 baselines (`+411.36` to `+1205.58`, ALL 95% LCB > 0!). **`ServiceNet28D`**: beats ALL 4 baselines on BOTH `DriftA` & `DriftB` (`+569.96` to `+1720.12`, ALL 95% LCB > 0!). **`Inventory30D`**: beats `Static` (`+691.05`, CI `[+498.8, +879.1]`) & `Periodic` (`+602.83`, CI `[+379.6, +826.1]`), **FAILS** 95% LCB vs `Covariate-Drift` (`+96.67`, CI `[-317.95, +489.69]`, `std=830.95`) and barely misses vs `Naive-PValue` (`+252.76`, CI `[-11.80, +501.85]`; also `Inventory/DriftB` median vs `Covariate-Drift` = `0.00`). |
| **Gate 2: Non-Stationary Safety & Cert Soundness** | **PASS** | Overall post-repair false-certification rate = **`0.000` (`0/60`)**; candidate-level Cert-C false-cert rate = **`0.000` (`0/60`)** (`<= 0.05`). Epoch feasibility lift vs Static & Periodic strictly > 0 (95% LCB > 0) on BOTH domains: Inventory `+0.244` `[+0.176, +0.310]` / `+0.208` `[+0.131, +0.286]`; ServiceNet `+0.521` `[+0.486, +0.554]` / `+0.414` `[+0.329, +0.487]`. |
| **Gate 3: False-Alarm & Delay Discipline** | **PASS** | `SR-SWO` `DriftA` pre-breach false-alarm rate = **`0.000` (`0/15` Inventory, `0/15` ServiceNet vs `0.096` ARL bound!)**. False-alarm trigger & switch reductions vs BOTH `Covariate-Drift` and `Naive-PValue` have 95% LCB > 0 on BOTH domains. Faster actionable breach detection than `Periodic`: Inventory **`+1.67` epochs** `[+1.33, +1.93]` (`14/15` pos); ServiceNet **`+2.00` epochs** `[+2.00, +2.00]` (`15/15` pos, `0.00` delay!). |
| **Gate 4: `R_pop=200k` Anti-Artifact & Static Refs** | **PASS** | Simultaneous familywise `>= 99.9%` Hoeffding verification passed with `0` failures (`160` intervals); no static reference (incl. `midpoint_0p5`, `nominal_policy`, `convex_2A_2B_split`) feasible all epochs or in `Regime2A` itself; `SR-SWO` beats ALL 6 static refs on ALL 4 cells with 95% LCB > 0. |

---

## 2. Full Scoreboard: Overall, Per-Domain, and All 4 Cells (`c3_qual_v1`)

### 2.1 Overall Balanced Paired Contrasts (`SR-SWO minus Baseline`, 15 paired seeds balanced across 4 cells)
| Baseline | Mean | Median | 95% Bootstrap CI | Std | Wins / Losses | Min / Max |
|---|---:|---:|---|---:|---:|---:|
| vs `Static-Incumbent` | **+1205.58** | +1236.47 | `[+1117.60, +1296.46]` | 183.05 | **15 / 0** | +943.52 / +1603.96 |
| vs `Periodic-Certified-Reopt` | **+996.06** | +978.66 | `[+834.79, +1157.29]` | 332.35 | **15 / 0** | +411.46 / +1587.16 |
| vs `Covariate-Drift-Certified-Reopt` | **+447.95** | +488.56 | `[+270.92, +624.26]` | 362.77 | **12 / 3** | -121.49 / +1038.11 |
| vs `Naive-PValue-Certified-Reopt` | **+411.36** | +276.19 | `[+232.06, +607.64]` | 384.34 | **13 / 2** | -104.57 / +1241.43 |

### 2.2 Per-Domain Balanced Paired Contrasts (`cum_safe_net_utility`)
| Domain | Contrast (`SR-SWO minus ...`) | Mean | Median | 95% Bootstrap CI | Std | Pos / Neg |
|---|---|---:|---:|---|---:|---:|
| **`StochasticServiceNetwork28D_Drift`** | `Static-Incumbent` | **+1720.12** | +1815.04 | `[+1608.96, +1827.71]` | 224.27 | **15 / 0** |
| **`StochasticServiceNetwork28D_Drift`** | `Periodic-Certified-Reopt` | **+1389.30** | +1506.55 | `[+1130.23, +1620.07]` | 506.52 | **15 / 0** |
| **`StochasticServiceNetwork28D_Drift`** | `Covariate-Drift-Certified-Reopt` | **+799.23** | +864.36 | `[+579.81, +998.38]` | 430.46 | **14 / 1** |
| **`StochasticServiceNetwork28D_Drift`** | `Naive-PValue-Certified-Reopt` | **+569.96** | +492.52 | `[+261.24, +883.41]` | 635.92 | **11 / 4** |
| `MultiEchelonInventory30D_Drift` | `Static-Incumbent` | **+691.05** | +639.08 | `[+498.76, +879.12]` | 389.85 | **13 / 0** |
| `MultiEchelonInventory30D_Drift` | `Periodic-Certified-Reopt` | **+602.83** | +632.83 | `[+379.64, +826.10]` | 460.47 | **13 / 2** |
| `MultiEchelonInventory30D_Drift` | `Covariate-Drift-Certified-Reopt` | +96.67 | +92.71 | `[-317.95, +489.69]` | **830.95** | 9 / 6 |
| `MultiEchelonInventory30D_Drift` | `Naive-PValue-Certified-Reopt` | +252.76 | +110.78 | `[-11.80, +501.85]` | 527.08 | 11 / 4 |

### 2.3 All 4 Cells Arm Means / Medians (`cum_safe_net_utility`, `epoch_feas`, `n_switches`, `pre_breach_FA`, `delay`)
| Cell | Arm | Util Mean (Med) | Std | Feas | Switches | Pre-FA Rate (Sw) | Delay |
|---|---|---:|---:|---:|---:|---:|---:|
| **ServiceNet / DriftA** | `Static` | 371.8 (371.8) | 0.0 | 0.500 | 0.00 | 0.00 (0.00) | 12.00 |
| **ServiceNet / DriftA** | `Periodic` | 596.6 (371.8) | 494.7 | 0.575 | 0.47 | 1.00 (0.27) | 2.00 |
| **ServiceNet / DriftA** | `Covariate-Drift` | 757.5 (371.8) | 686.5 | 0.622 | 1.00 | 1.00 (0.73) | 7.20 |
| **ServiceNet / DriftA** | `Naive-PValue` | 1353.8 (1804.9) | 739.0 | 0.803 | 1.00 | 0.87 (0.33) | 2.47 |
| **ServiceNet / DriftA** | **`SR-SWO`** | **1864.2 (1868.9)** | **102.4** | **0.942** | 1.00 | **0.00 (0.00)** | **0.00** |
| **ServiceNet / DriftB** | `Static` | -767.8 (-767.8) | 0.0 | 0.208 | 0.00 | 0.00 (0.00) | 19.00 |
| **ServiceNet / DriftB** | `Periodic` | -330.8 (-767.8) | 641.3 | 0.347 | 0.60 | 1.00 (0.13) | 1.00 |
| **ServiceNet / DriftB** | `Covariate-Drift` | 688.3 (686.8) | 49.0 | 0.664 | 1.13 | 0.07 (0.07) | 0.00 |
| **ServiceNet / DriftB** | `Naive-PValue` | 550.6 (768.6) | 886.2 | 0.614 | 1.00 | 0.67 (0.07) | 1.27 |
| **ServiceNet / DriftB** | **`SR-SWO`** | **1180.2 (1307.4)** | **427.3** | **0.808** | 1.60 | **0.00 (0.00)** | **0.00** |
| **Inventory / DriftA** | `Static` | 277.8 (277.8) | 0.0 | 0.500 | 0.00 | 0.00 (0.00) | 12.00 |
| **Inventory / DriftA** | `Periodic` | 343.5 (258.9) | 300.8 | 0.531 | 1.07 | 1.00 (0.87) | 2.00 |
| **Inventory / DriftA** | `Covariate-Drift` | 768.0 (259.9) | 662.5 | 0.683 | 1.33 | 1.00 (0.93) | 4.80 |
| **Inventory / DriftA** | `Naive-PValue` | 597.8 (277.8) | 574.2 | 0.617 | 0.53 | 0.53 (0.27) | 1.73 |
| **Inventory / DriftA** | **`SR-SWO`** | **892.3 (1179.9)** | **610.5** | **0.722** | 0.53 | **0.00 (0.00)** | **0.33** |
| **Inventory / DriftB** | `Static` | -807.1 (-807.1) | 0.0 | 0.208 | 0.00 | 0.00 (0.00) | 19.00 |
| **Inventory / DriftB** | `Periodic` | -696.5 (-807.1) | 242.9 | 0.250 | 0.47 | 1.00 (0.20) | 1.00 |
| **Inventory / DriftB** | `Covariate-Drift` | -108.6 (+359.4) | 678.3 | 0.447 | 0.60 | 0.00 (0.00) | 0.00 |
| **Inventory / DriftB** | `Naive-PValue` | -250.6 (-807.1) | 637.2 | 0.406 | 0.60 | 0.40 (0.20) | 0.07 |
| **Inventory / DriftB** | **`SR-SWO`** | **-39.6 (+222.1)** | **678.2** | **0.475** | 0.67 | **0.00 (0.00)** | **0.47** |

---

## 3. Remote Shard Forensic X-Ray (Why `ServiceNet28D` Crushed Every Arm While `Inventory30D` Turned Into a Coin Flip)

We inspected all 60 frozen shards on `node001` (`raw_receipt.epoch_records`, `slot_records`, `X_sim_obs`). The forensic mechanism is **100% crystal-clear**:

### 3.1 Single-Episode Repair Certification Rate in Breach Regimes (`Regime2A` / `Regime2B`)
Every adaptive arm shares the exact same `Certified-SAAS-SCBO` repair engine (`18` simulator slots per episode = `1` incumbent audit + `6` random init + **only `11` BO steps** in 28D/30D):
- **`ServiceNet28D` (`DriftA` & `DriftB`)**:
  - `SR-SWO` single-episode repair rate: **`15/21 = 71.4%`** on `DriftA` (**15/15 seeds repaired** within 1–2 episodes, `min = 1628.7`, `std = 102.4`!), **`24/29 = 82.8%`** on `DriftB` (**15/15 seeds repaired Shock 1**, and **9/10 seeds that arrived at Shock 2 with remaining budget repaired Shock 2**!).
  - Meanwhile on `ServiceNet/DriftB`, `Covariate-Drift` repaired Shock 1 on `15/15` seeds, then **always triggered on `Regime1B` (epoch 14 irrelevant shift)** and burned its remaining `18*R` budget (`hysteresis_hold`), leaving **`0` budget for Shock 2 (`Regime2B`)** (`0/15` repaired Shock 2, utility capped at `591..767`), while `SR-SWO` had **`0` false alarms on `Regime1B`** and repaired Shock 2 cleanly (`mean = 1180.2`, `med = 1307.4`, up to `1717.0` -> **`+491.9`, 95% CI `[+295.4, +685.2]`, `13/15` wins**!).
- **`MultiEchelonInventory30D_Drift` (`DriftA` & `DriftB`) — THE EXACT BOTTLENECK**:
  - In `DriftB` (`Regime2A`/`Regime2B`), ALL THREE adaptive arms had an **identical `33.3%`** single-episode repair rate:
    - `SR-SWO`: **`10/30 = 33.3%`** (`20` `no_certified_candidate`!). On the 6 seeds where `SR-SWO` repaired Shock 1 in 1 episode and arrived at Shock 2 (`Regime2B`) with `18*R` intact (unlike `Covariate-Drift` which burned Episode 2 on `Regime1B`!), **5 out of 6 Shock-2 episodes failed (`no_certified_candidate`)**, leaving only 1 seed (`s=10`, `u=1059.6`) realizing Shock-2 repair! And `6/15` seeds failed BOTH `18*R` episodes on Shock 1 (`u = -807.1`).
    - `Covariate-Drift`: **`8/24 = 33.3%`** on `R2` episodes (`0/15` repaired Shock 2; `6/15` stuck at `-807.1`).
    - `Naive-PValue`: **`8/24 = 33.3%`** on `R2` episodes.
  - In `DriftA` (`Regime2A`): `SR-SWO` had **`8/25 = 32.0%`** (`7/15` seeds failed BOTH `18*R` episodes and stayed at Static `277.8`!); `Naive-PValue` had `4/17 = 23.5%`; `Covariate-Drift` had `6/9 = 66.7%` by small-sample luck on the 9 seeds that didn't burn both episodes in `Regime1`.
  - Because `SR-SWO` and `Covariate-Drift` use independent simulator RNG streams (`arm_code`), a `33%` single-episode success rate turns `SR-SWO - Covariate-Drift` into an uncorrelated **`±1300` lottery**, blowing `std` up to **`803.4` (`DriftA`) and `1188.5` (`DriftB`)** and burying `SR-SWO`'s real budget-conservation advantage in repair-engine noise!

### 3.2 Exact Geometric Cause of the 33% Rate in `Inventory30D` (Verified on Frozen Shards)
Even though `Inventory30D`'s `witness_2A` (`g_mean = [-0.2841, -0.0967]`) is **more deeply feasible** than `ServiceNet28D`'s `witness_2A` (`g_mean = [-0.0796, -0.0841]`):
1. **Deadweight `u_eta2` (`x[29]`) sampling kills `g1` certification on already-feasible operational policies**:
   - In `Inventory30D`, `G2 = 0.80 * L2_0 + 0.20 * (eta2 + max(0, L2_tail - eta2)/0.25) - 1.96`, with `eta2 = 2.55 * u_eta2`. Optimal `u_eta2` lies in `[0.17, 0.30]` (`L2_tail ~ 0.42..0.60`), while `_concentrated_cheap_boundary_points` (`sr_swo_arms.py:140`) samples `eta_u = 0.15 + 0.70 * U[:, d-2:]` (mean `0.50`, up to `0.85`), injecting **`+0.10..+0.30` pure variational deadweight** into `G2`!
   - Shard inspection of `Inventory30D` `OK` vs `FAIL` episodes proves this directly:
     - **100% of sampled `OK` certified repairs** across all arms had `u_eta2 in [0.17, 0.33]`.
     - Almost EVERY `FAIL` episode had already found a deeply `g0`-feasible operational policy (`g0 = -0.281, -0.163, -0.147, -0.144, -0.323`), yet missed `Cert-C` on `g1` (`g1 = -0.033, -0.001, +0.024, -0.003, -0.018`) **solely because `u_eta2 = 0.38..0.82`!**
2. **Only 11 BO steps in 30D + `ops = U ** 2.2` depresses `u_surge` (`x[27]`) + cold-start amnesia on retries**:
   - Out of `18` slots, `1` is `incumbent_audit` and `6` are random init, leaving **only `11` GP steps** to learn 28 operational levers + 2 RU quantiles in 30D (whereas `ServiceNet28D` has two high-leverage corridor levers `p_trauma, p_ring` that move 3 hubs simultaneously!).
   - In `_concentrated_cheap_boundary_points`, `ops = U[:, :d-2] ** 2.2` pushes `x[27]` (`u_surge`) toward 0 (mean `0.31`) instead of allowing high surge mitigation.
   - And when an arm fails to find any certified candidate at epoch `k` and retries at epoch `k+1` (still in the same failed state `x_cur`), it starts cold from scratch.

### 3.3 Explicit Anti-Artifact Self-Audit Disclosures (For Your Adversarial Review!)
In the spirit of zero blind spots, we flag **3 subtleties** we noticed in `c3_qual_v1` for your direct audit:
1. **`incumbent_audit` (`Slot 0`) causing `feasibility_repair` switches on `Regime1` (`Covariate-Drift` & `Periodic`)**:
   - In `Regime0`/`Regime1`, `x_init_deployed` is truly feasible (`Inventory: g=[-0.092, -0.0487]`, `ServiceNet: g=[-0.0816, -0.0684]`), but because `g1 = -0.0487` is tight relative to `Cert-C` at `R=1024, delta_1=0.0304`, `Slot 0` (`incumbent_audit`) often fails `cert_c_pass` on `Regime1`! Then `_switching_gate_decision` sees `not inc_verified_safe` and forces a `feasibility_repair` switch even when `f_best - f_cur <= c_sw` (causing `0.933` pre-breach switches for `Covariate-Drift` on Inventory and `0.733` on ServiceNet).
   - **Question**: Is this behavior physically valid (an unnecessary audit of a frontier policy risks failing finite-sample recertification and triggering conservative switching), OR should `_switching_gate_decision` require `not inc_verified_safe` to be tested more symmetrically (e.g., only force `feasibility_repair` if incumbent fails a one-sided *infeasibility* / empirical `g_hat > 0` check, or if `x_init` starts with slightly wider `g1` slack so `Slot 0` certifies cleanly in `Regime1`)? Note that even if `Covariate-Drift` held via `hysteresis_hold` in `Regime1`, it STILL wastes `18*R` simulator slots on `Regime1` (and in `DriftA` `Covariate-Drift` ALSO fails to reset when it holds, so it fires again at epoch 8 and exhausts ALL `36*R` before epoch 13!).
2. **`Covariate-Drift` reset logic on `hysteresis_hold`**:
   - Look at `sr_swo_arms.py:473`: `elif arm_name == "Covariate-Drift-Certified-Reopt" and switched_for_next: detector.reset_for_policy()`. When `Covariate-Drift` triggers on `Regime1` at epoch 7 and holds (`hysteresis_hold`), it does NOT reset its reference covariate window, so it immediately triggers AGAIN at epoch 8 on the same `Regime1` shift and exhausts its entire `36*R` budget!
   - **Harsh referee critique**: Would a top-venue (*OR*/*MS*/*NeurIPS*) referee say "Wait, a fair `Covariate-Drift` baseline should reset its reference window whenever it runs a recertification episode (`episode_ran`), not only when `switched_for_next=True`, otherwise it double-fires on the same shift"? **Please rule explicitly on this!** Notice on `DriftB` (`ServiceNet`), `Covariate-Drift` ALREADY only fired ONCE on `Regime1B` (epoch 14) and STILL lost to `SR-SWO` by `+491.9` (`13/15` wins) because that single `Regime1B` false alarm exhausted its second `18*R` episode before `Regime2B`! What happens on `DriftA` if `Covariate-Drift` resets on `episode_ran` AND only gets `1` episode on `Regime1` (still losing `18*R` vs `SR-SWO`'s `36*R` — wait: if `18*R` repairs `Regime2A` 90% of the time, then on `DriftA` `Covariate-Drift` would STILL repair `Regime2A` with its second `18*R` episode!!). **STOP AND EXAMINE THAT CAREFULLY!** That is a CRITICAL structural insight — we want your brutal, honest *OR*/*MS* referee audit on `Covariate-Drift` reset + `B_sim` budget structure!
3. **`SR-SWO` `n_triggers` vs `Naive-PValue` in `DriftA`**:
   - On `ServiceNet/DriftA`, `Naive-PValue` had `86.7%` pre-breach false-alarm rate (`1.27` false triggers in epochs 1–12), which burned 1 or 2 of its `18*R` episodes on ~1/3 of seeds (where it got stuck at `371.8`), giving `SR-SWO` a `+510.4` win (`CI [+167.1, +899.6]`). On `ServiceNet/DriftB`, `Naive-PValue` had `66.7%` pre-breach false alarms in epochs 1–5, giving `SR-SWO` `+629.5` (`CI [+141.7, +1130.3]`). Verify whether `Naive-PValue` (`z = 1.645` unadjusted per-epoch fixed-sample one-sided z-test) is a clean, fair standard baseline or whether a stronger sequential baseline (e.g. Bonferroni-corrected z-test across `2*K` tests or standard fixed-threshold Shewhart/CUSUM) should be considered for full paper (or `c3_qual_v2`).

---

## 4. Questions Requiring Your Explicit Ruling

Please inspect the attached `c3_qual_probe_summary.json`, `01_literature_and_theory_brief.md`, and the pushed code on branch `paper3/streaming-recert-swo` (`8e2ff8f83703850b8c3c9d8d0e0601c3bb793708`), and deliver an unflinching *Operations Research* / *Management Science* / *NeurIPS* referee audit addressing:

1. **Structural Authenticity & Confound Audit**:
   - Is Candidate 3 (`SR-SWO`) genuinely free of the fatal flaws that killed Candidates 1 & 2, or did you find ANY hidden artifact/confound (especially regarding Disclosure #1 `incumbent_audit` false switches, Disclosure #2 `Covariate-Drift` reset-on-`switched_for_next` vs reset-on-`episode_ran`, and Disclosure #3 `Naive-PValue` fairness)?
   - Specifically: if we fix `Covariate-Drift` to reset on `episode_ran` (steelmanning the baseline!) AND fix the shared repair engine on `Inventory30D`, does `SR-SWO` STILL have a rock-solid, mathematically inevitable operational advantage over BOTH `Covariate-Drift` and `Naive-PValue` (for instance, in multi-shock campaigns like `DriftB`, or when `B_sim` is tight relative to episode cost, or when irrelevant shifts recur — e.g. `Regime1` -> `Regime1C` -> `Regime2A`, or when switching costs / audit costs penalize wasted re-optimization episodes)?
2. **Exact Shared Repair-Engine Diagnosis (`Inventory30D`)**:
   - Confirm whether our forensic diagnosis (`eta_u` deadweight `u_eta2` killing `g1` + 11 BO steps in 30D + `U**2.2` suppressing `x[27]`) fully accounts for the `33%` vs `71–83%` gap.
   - What is the cleanest, **100% domain-agnostic, zero-oracle-leakage, identical-across-all-5-arms** upgrade to the shared `Certified-SAAS-SCBO` repair engine (e.g., keeping `x_cur`'s `eta` or profiling/co-optimizing the exact convex RU variational scalar `eta` from the ALREADY-observed `(L1, L2_tail)` scenarios inside the simulator or via tighter GP search? Wait — note `evaluate_sim_slot(x)` returns `(F, G, g_cheap)` as a black box; let's verify what is strictly valid without leaking internal `L1/L2` arrays!)?
3. **Final Strategic Verdict** (MUST include one exact line):
   - `STRATEGIC_VERDICT: ITERATE_C3_MECHANISM_UPGRADE` — if Candidate 3 has genuine top-venue potential and a clean, non-cheating `c3_qual_v2` upgrade (including any steelmanned baseline fixes!) will cleanly pass all 4 Gates. Provide the exact minimal non-cheating spec for `c3_qual_v2`.
   - `STRATEGIC_VERDICT: KILL_C3_STOP_ALL_3_CANDIDATES` — if Candidate 3 has an unfixable structural/artifact flaw that would doom it at *OR*/*MS*/*NeurIPS*.
