# Batch 009 Triage & Final Strategic Decision: Candidate 3 (`SR-SWO`) Dual-Verified Kill & End of `2 -> 1 -> 3` Funnel

**Date**: 2026-12-06  
**Round**: 9 (`batch_009_c3_qual_probe_cluster_run`)  
**Branch**: `paper3/streaming-recert-swo`  
**Executed Run Commit (Codex Tier-1 `PASS`, `0 P0 / 0 P1`)**: `1d971176535a4b42d04a6cad25fceb78fa5e313c`  
**Results Ledger Commit**: `8e2ff8f83703850b8c3c9d8d0e0601c3bb793708`  
**Verified Aggregate Summary**: `candidate3_streaming_recert/experiments/c3_qual_probe_summary.json` (`sha256=505592860742431b0e0881caa8f99d6c05b189e4426e69ac13819c605d79f08a`)  
**ChatGPT Web `6 Pro` Max Audit**: `03_web_diagnosis.md` (`1099.3s` thinking, `model_downgrade_suspected=false`, `25,920` chars) -> `STRATEGIC_VERDICT: KILL_C3_STOP_ALL_3_CANDIDATES`  
**Neon Final PI Verdict**: **`KILL_C3_STOP_ALL_3_CANDIDATES`** (`disagreement_status: aligned`)

---

## 1. Independent Local Verification of ChatGPT `6 Pro` Max's Claims

Before accepting `6 Pro`'s kill ruling, Neon independently verified every quantitative claim locally (`scratch/verify_6pro_c3_claims.py`) on fresh `R_pop = 200,000` draws (20 simultaneous two-sided Hoeffding intervals at `alpha = 0.001 / 20`, familywise `>= 99.9%`) and on the exact frozen `R_test = 20,000` scorer:

1. **DECISIVE — Fixed All-Regime Static Counterexamples (`100.0%` Confirmed)**:
   - **`MultiEchelonInventory30D_Drift`**: Keeping every operational coordinate of `convex_2A_2B_split` unchanged and changing ONLY the two Rockafellar–Uryasev auxiliary coordinates to `(0.80, 0.23)` (`g_cheap = -0.5200`):
     - Simultaneous `99.9%` Hoeffding `max_g_hoeff_ucb` across all 5 regimes:
       - `Regime0_Base`: `-0.080410`
       - `Regime1_IrrelevantShift`: `-0.083579`
       - `Regime2A_PrimaryBreach`: **`-0.012410`**
       - `Regime1B_IrrelevantShiftPost2A`: `-0.013632`
       - `Regime2B_SecondaryBreach`: **`-0.013444`**
     - Frozen `R_test = 20,000` scorer (deployed epoch 1..24, 0 switches, `24/24` feasible):
       - `DriftA`: **`1815.85`** vs `SR-SWO` `892.29` (**`+923.56`**)
       - `DriftB`: **`1669.57`** vs `SR-SWO` `-39.56` (**`+1709.13`**)
   - **`StochasticServiceNetwork28D_Drift`**: Keeping every operational coordinate of `midpoint_0p5` (`[0.50]*26`) unchanged and setting RU auxiliary coordinates to `(0.80, 0.23)` (`g_cheap = -0.5500`):
     - Simultaneous `99.9%` Hoeffding `max_g_hoeff_ucb` across all 5 regimes:
       - `Regime0_Base`: `-0.072014`
       - `Regime1_IrrelevantShift`: `-0.070562`
       - `Regime2A_PrimaryBreach`: **`-0.034394`**
       - `Regime1B_IrrelevantShiftPost2A`: `-0.032915`
       - `Regime2B_SecondaryBreach`: **`-0.037468`**
     - Frozen `R_test = 20,000` scorer (deployed epoch 1..24, 0 switches, `24/24` feasible):
       - `DriftA`: **`1901.95`** vs `SR-SWO` `1864.15` (**`+37.80`**)
       - `DriftB`: **`1806.83`** vs `SR-SWO` `1180.16` (**`+626.67`**)
   - **Root Mathematical Mechanism**: Physical mean–CVaR feasibility is `C_j(z) = inf_{eta_j} E[G_j(z, eta_j)] <= 0`. Gate 4 rejected `midpoint_0p5` and `convex_2A_2B_split` solely because of suboptimal hardcoded RU coordinates (`0.50` / `0.48`), NOT because those physical operating policies violate CVaR under `Regime2A` or `Regime2B`! Both domains actually admit a trivial single static vector feasible across all 5 regimes that beats `SR-SWO` on all 4 cells.

2. **Baseline Reset Confound & `q(1-q)` Structural Limit (`100%` Confirmed)**:
   - `sr_swo_arms.py:473` only reset `Covariate-Drift`'s reference window when `switched_for_next=True`, leaving `hysteresis_hold` episodes to immediately double-fire on the same shift. `6 Pro`'s 60-shard reset-on-episode counterfactual flipped `Inventory30D` balanced contrast negative (`-12.32`, CI `[-386.07, +326.97]`) and cut `ServiceNet/DriftA` from `+1106.6` to `+503.8`.
   - Furthermore, under 1-shock `DriftA` with 2-episode budget and reset-on-episode `Covariate-Drift`, `SR-SWO`'s repair reliability advantage is `1 - (1 - q)^2 - q = q(1 - q) -> 0` as the shared repair engine improves (`q -> 1`). A repair-only `c3_qual_v2` therefore cannot rescue a clean structural advantage.

3. **Exact Numerical Corrections to Batch 009 Handoff (`100%` Confirmed Locally)**:
   - `hurwitz_alpha_spending_delta(1, 0.05) = 0.0008196721`, `delta_18 = 0.0003680683`, `delta_36 = 0.0002180632`, `sum(1..36) = 0.0148130353` (`29.63%` of `alpha=0.05`), NOT `0.0304`.
   - `_concentrated_cheap_boundary_points` post-projection `x[27]` (`u_surge`) mean on 8,192 draws is `0.5198` (`35.3% > 0.8`, `26.3% == 1.0`), NOT `0.3125`.

4. **Comparator Calibration, Switching Accounting, & Top-Venue Novelty Gap (`100%` Confirmed)**:
   - `Naive-PValue` (`z = 1.645` uncorrected Studentized z-test under 4.4% off-peak skew) is too weak vs a calibrated per-epoch betting test (`delta_epoch = 48 / (2*6000) = 0.004`, matching `<= 0.096` 12-epoch false-alarm bound) or e-CUSUM.
   - `sr_swo_arms.py` billed `c_sw = 18.0` on full-vector equality including `(eta_1, eta_2)` rather than physical operational controls, and treated unresolved `incumbent_audit` (`not cert_c_pass`) as permission for `feasibility_repair` switching.
   - Composition of Shin, Ramdas & Rinaldo (*NEJSDS* 2024) mixture e-SR + Podkopaev & Ramdas (2022) risk-only drift monitoring + a shared BO loop lacks sufficient standalone theoretical novelty for *OR*/*MS*/*NeurIPS* once the empirical benchmark separation collapses.

---

## 2. Final Decision & Clean Funnel Closure

- **Decision**: **STOP Candidate 3 (`KILL_C3_STOP_ALL_3_CANDIDATES`)** and close the sequential `2 -> 1 -> 3` qualification funnel cleanly. Do NOT run a repair-only `c3_qual_v2`.
- **Archive & Preservation**:
  - Preserve `candidate3_streaming_recert/` + `c3_qual_probe_summary.json` + all batch 007–009 evidence permanently on branch `paper3/streaming-recert-swo` (zero modifications to frozen Paper 1 `SC-OLH-KG`, Paper 2 `Bidirectional_Meta_Pruner`, `Latent_Stalactite_BO`, `candidate2_causal_blanket`, or `candidate1_progressive_fidelity`).
  - Terminate idle C3 `/swarm` workers (`carbon-c3-theory`, `carbon-c3-builder`).
- **Strategic Meta-Takeaway for Future Paper 3 Redesign (Escalated to User)**:
  - All 3 synthetic RU-CVaR candidates (`C2`, `C1`, `C3`) failed independent adversarial verification on the exact same root pathology: **hand-crafted synthetic simulators with fixed RU auxiliary variables inside `x` leak hidden trivial static/midpoint feasibility solutions AND fail to supply a non-synthetic, top-venue-grade structural bottleneck.**
  - Any future Paper 3 proposal should abandon hand-built synthetic RU-CVaR toy simulators in favor of either (a) an authentic external operational / real-data / standard benchmark domain with irreducible physical constraints (no auxiliary-variable feasibility artifacts) OR (b) a genuinely novel theoretical/algorithmic mechanism whose value is non-trivial even against steelmanned static and calibrated sequential baselines.
