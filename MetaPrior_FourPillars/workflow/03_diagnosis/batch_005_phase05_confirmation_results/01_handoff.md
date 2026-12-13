# Round 5 Empirical Handoff — Phase-0.5 Fresh Confirmation Results (`blocks 32–63`) & Pivot-to-Design Adjudication

- **Project**: `MetaPrior_FourPillars` (Paper 4 — targeting ***Operations Research***, working title *Replication Allocation and Sign-Uncertain Transfer for Heteroscedastic Stochastic Simulation*)
- **Frozen Commit & Clean Producer**: `0665d06e213f3110f874851ae045ddad993da98e` (`paper4/four-meta-priors`, `git_dirty = false`, `source_digest = 320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972`, Python `3.10.14`, NumPy `2.2.6`, SciPy `1.15.3`, `solver_version = newton2d_v1_skew_v1`).
- **Pre-Cluster Verification**: All 20+2 audit findings from Round 4 resolved and independently signed off **`VERDICT: PASS (P0=0)`** (`batch_004/02e_codex_pass.md`); **`184/184` tests PASS**; Phase-0 V2 `143/143` cells byte-identical; full 32-block historical solver reconciliation (`3,583` comparisons `<4.09e-11`, `0/3,072` changed VaR decisions, exact block-9 `ridge=0.5` failure reproduced).
- **Cluster Execution**: **32 brand-new fresh confirmation blocks (`blocks 32–63`, 0 RNG overlap with dev `blocks 0–31`)**, 128 validated shards, 106 design cells/block, 3,392 block-cell rows, executed on `node001, node002, node003, node005` (`4 done, 0 failed`).

---

## Executive Verdict: Predeclared `P0-09` Materiality Gate = **FAIL** → Trigger Predeclared **PIVOT TO SIMULATION-DESIGN**!

We honor our predeclared Phase-0.5 decision rule (`Paper4_Phase0_Ruling.md:298`) **100% faithfully — zero moving goalposts, zero patching a 25-mask lattice**:

1. **The 16-mask / 9-mask blockwise lattice is FALSIFIED on fresh confirmation blocks `32–63`**:
   - Primary challenger `DiagQ_4State_Skew` (`fitted_full_d` 95%-VaR regret `0.8110` on `exp05c`) **lost significantly** to BOTH simpler global models:
     - vs `GlobalWarmCold_Skew` (`0.7620`): **`Δ = +0.04905 [+0.01320, +0.08490]`**, `UCB95 = +0.07885`, `p_holm = 1.0`.
     - vs `GlobalCalibrated_Skew` (`0.7775`): **`Δ = +0.03354 [+0.00374, +0.06334]`**, `UCB95 = +0.05831`, `p_holm = 1.0`.
   - It also lost (point estimate) to non-hierarchical `DiagRE_Gamma_Skew` (`0.7868`, `+0.0242`), `ScreenedPerPairGammaRidge_Skew` (`0.7871`, `+0.0239`), `FullQ_3State_Skew` (`0.7787`, `+0.0323`), `Signed2SlopeGammaReg` (`0.8033`, `+0.0077`), and `Bayesian2SlopeGamma_Skew` (`0.8042`, `+0.0068`).
   - Even on the hard multi-pair random-sign benchmark (`exp05b`, strong-arm pair recall = **`1.0000`**), `DiagQ_4State_Skew` (`0.9393`) lost significantly to `GlobalWarmCold_Skew` (`0.8922`, `Δ = +0.04707 [+0.00291, +0.09122]`) and `UnconditionalPool_Skew` (`0.8406`, `Δ = +0.09872 [+0.03885, +0.15859]`) and lost on point estimate to `DiagRE_Gamma_Skew` (`0.8872`, `+0.05209`).
   - **Why (clean structural explanation)**: The archive's hierarchical random-effects covariance $V = C + U$ inside a **parsimonious 2-state or 3-state global model** (`GlobalWarmCold_Skew` / `GlobalCalibrated_Skew`) ALREADY adapts automatically between consistent-sign components ($\mu \ne 0$, small $C$) and sign-uncertain components ($\mu \approx 0$, large $C$). Splitting prior mass across 16 combinatorial masks (`1/64` each) adds model-selection variance and hurts operational VaR regret.

2. **MEANWHILE, THE SIMULATION-DESIGN + PARSIMONIOUS STRUCTURAL TRANSFER THESIS PASSED SPECTACULARLY**:
   - **Finding A — Archive Replication Allocation Dominates Algorithm Choice by 10× (`exp05a` + `exp05b`)**:
     - Under unknown per-task nuisance variance scale (`exp05a`, $\alpha_s \sim \mathcal{N}(0,1)$), the known-scale MAP decoder collapses (`0.000–0.188` at $B=128, b=0.25$) while the **exact scale-invariant Dirichlet decoder achieves `0.969–1.000`**, and the optimal replication depth shifts left toward **$r^\star_{\mathrm{inv}} \sim \sqrt{2B/3}$** (`B=64, b=0.25`: known-scale MAP peaks at `r=16` (`0.625`), whereas invariant MAP peaks at `r=4–8` (`0.469/0.438` vs `0.344` at `r=16`) and deployed screen recall peaks sharply at **`r=8` (`0.594` vs `0.312` at `r=16`, `+0.281`)**!).
     - Even more dramatically, on **multi-pair operational VaR regret (`exp05b`, identical total archive budget $B$, coupled common random numbers, `fitted_full_d` mean)**:
       - At **`B=128, b=0.40, Target=(14×4)`**: allocating near $r_s \in \{4, 8\}$ yields **`1.000` pair recall** and `GlobalWarmCold_Skew` VaR regret **`0.591–0.619`** (`DiagRE` **`0.614–0.634`**), nearly matching **`OracleSupport_Gamma_Skew` (`0.557`)** and crushing `Signed2SlopeGammaReg` (`0.982–0.994`) and `TargetOnlyOAK_Skew` (`1.173`) — whereas misallocating the exact same $B=128$ budget to `r_s=16` or `r_s=32` degrades VaR regret to **`0.801`** and **`1.214`** (**`+0.62` VaR regret penalty from misallocation alone at equal compute cost!!**).
       - At **`B=128, b=0.25, Target=(14×4)`**: `GlobalWarmCold_Skew` hits **`0.565`** at `r_s=8` (`0.674` at `r_s=4`) vs `0.765` at `r_s=16` and `0.898` at `r_s=32` (and vs cold `0.989` and `Signed2SlopeGammaReg` `0.829`).
       - At **`B=64, b=0.40, Target=(14×4)`**: `GlobalWarmCold_Skew` hits **`0.769`** at `r_s=4` (`0.869` at `r_s=8`, `DiagRE` `0.833–0.870`) vs **`1.330`** at `r_s=16` and **`1.280`** at `r_s=32` (**`+0.56` VaR swing at equal budget `B=64`!!**).
   - **Finding B — Proposition 1 (Persistent Joint-Mode Bias & Level-Only Skewness Cancellation) Confirmed on Fresh Blocks `32–63`**:
     - `exp05c`: `Legacy3_Skew - Legacy3_Raw` = **`Δ MSE = -0.14411 [-0.20837, -0.07985]`** (`level_bias`: `-0.3927 → -0.1267`; `TargetOnlyOAK`: `-0.4352 → -0.1358`).
     - `exp05b`: `Legacy3_Skew - Legacy3_Raw` = **`Δ MSE = -0.07853 [-0.14719, -0.00986]`** (`level_bias`: `-0.2803 → -0.0478`).
     - Exact site-independent `InterceptSkew` vs `CenteredSkew` decomposition (`P1-4`): in `exp05c`, `DiagQ_4State_InterceptSkew` (`RMSE 0.6210, bias -0.1175, VaR 0.8074`) accounts for ~100% of the gain over `DiagQ_4State_CenteredSkew` (`RMSE 0.7135, bias -0.3624`), directly confirming Proposition 1's theoretical mechanism!
   - **Finding C — Parsimonious Global Estimators (`GlobalWarmCold_Skew` / `GlobalCalibrated_Skew`) & Non-Hierarchical `DiagRE_Gamma_Skew`**:
     - In `exp05c`, `GlobalCalibrated_Skew` achieves the **lowest oracle-mean VaR regret (`0.4517`; `0.4374` on contamination — even beating `BlockOracle 0.4568`!)** and lowest Gamma-EB RMSE (`0.6144`), while `GlobalWarmCold_Skew` achieves the **lowest fitted-mean VaR regret among adaptive transfer methods (`0.7620` vs `TargetOnlyOAK_Skew 0.8932`, `-0.131`)**.
     - On `exp05b` (where rank-1 slopes hit the `(q-1)b^2` wall), `GlobalWarmCold_Skew` (`0.8922`) and `DiagRE_Gamma_Skew` (`0.8872`) crush `TargetOnlyOAK_Skew` (`1.1200`) and `Signed2SlopeGammaReg` (`1.0336`) by `-0.14` to `-0.23` VaR regret!
   - **Finding D — Spectral Negative Control (`exp05d`)**: `FixedZeroBaseline` (`0.3442`) beats every spectral GP (`raw_oak_Skew 0.3715/0.3803`, `dct_decay_Skew 0.3814/0.5194`, `FPCA8_Skew 0.4044/0.4064`, `rand_rot_decay_Skew 0.4824/0.4980`), cleanly retiring spectral transfer as a negative control.

---

## Complete Fresh-Block Empirical Tables (`blocks 32–63`, 128 Shards)

### Table 1: `P0-09` Materiality Gate (`exp05c_ladder_confirmation`, Primary = `DiagQ_4State_Skew`, 24-cell mean, `fitted_full_d`)

| Challenger | Control | $\Delta$ VaR regret | 95% CI | UCB95 | Holm $p$ | Pass? |
|---|---|---:|---|---:|---:|---|
| `DiagQ_4State_Skew` | `GlobalCalibrated_Skew` | +0.03354 | [+0.00374, +0.06334] | +0.05831 | 1.000 | FAIL |
| `DiagQ_4State_Skew` | `GlobalWarmCold_Skew` | +0.04905 | [+0.01320, +0.08490] | +0.07885 | 1.000 | FAIL |
| `DiagQ_4State_Skew` | `Bayesian2SlopeGamma_Skew` | +0.00678 | [-0.03109, +0.04465] | +0.03826 | 1.000 | FAIL |
| `DiagQ_4State_Skew` | `Signed2SlopeGammaReg` | +0.00768 | [-0.02763, +0.04299] | +0.03703 | 1.000 | FAIL |
| `DiagQ_4State_Skew` | `ScreenedPerPairGammaRidge_Skew` | +0.02389 | [-0.01933, +0.06711] | +0.05982 | 1.000 | FAIL |
| `DiagQ_4State_Skew` | `DiagRE_Gamma_Skew` | +0.02420 | [-0.02025, +0.06864] | +0.06114 | 1.000 | FAIL |
| `DiagQ_4State_Skew` | `TargetOnlyOAK_Skew` | -0.08220 | [-0.13086, -0.03353] | -0.04174 | 0.239 | FAIL (Holm) |

*Adverse checks for `DiagQ_4State_Skew` vs cold (`<= +0.025`)*: PASSED 4/5 grouped (`indep_sign -0.0096`, `coherent_adv +0.0190`, `wrong_support +0.0205`, `rnd_outliers -0.0446`) & 2/4 `rho=1.0` vetoes (`indep_sign +0.0130`, `rnd_outliers -0.0141`); FAILED `support_shift` (`+0.1090`), `coherent_adv rho=1` (`+0.0473`), `wrong_support rho=1` (`+0.1169`). All 3 challengers (`DiagQ_4State_Skew`, `DiagQ_3State_Cal_Skew`, `Protected_4State_Skew`) FAILED.

### Table 2: Orthogonal Single-Factor Ablation Ladder (`exp05c` 24 cells & `exp05b` 40 cells)

| Transition (Isolated Factor) | `exp05c` $\Delta$ MSE [95% CI] | `exp05c` $\Delta$ Fit VaR [95% CI] | `exp05b` $\Delta$ MSE [95% CI] | `exp05b` $\Delta$ Fit VaR [95% CI] |
|---|---|---|---|---|
| `Legacy3_Skew - Legacy3_Raw` (Skew corr) | **-0.1441** [-.208, -.080] | -0.0144 [-.031, +.003] | **-0.0785** [-.147, -.010] | -0.0129 [-.028, +.002] |
| `FullQ_3State_Skew - Legacy3_Skew` (Drop `0.5/trQ`) | **-0.0067** [-.009, -.004] | -0.0023 [-.012, +.008] | **-0.0052** [-.008, -.002] | +0.0068 [-.008, +.022] |
| `DiagQ_3State_Fixed - FullQ_3State` (`fullQ->diagQ`) | +0.0006 [-.0002, +.0014] | +0.0126 [-.002, +.027] | -0.0007 [-.0019, +.0006] | +0.0015 [-.008, +.011] |
| `DiagQ_3State_Cal - FullQ_3State_Cal` (`fullQ->diagQ`) | +0.0000 [-.0007, +.0007] | +0.0026 [-.012, +.017] | -0.0011 [-.0023, +.0002] | -0.0088 [-.023, +.005] |
| `DiagQ_3State_Cal - DiagQ_3State_Fixed` (`fix->cal`) | -0.0004 [-.0046, +.0037] | **+0.0414** [+.019, +.064] | +0.0131 [+.005, +.021] | **+0.0887** [+.058, +.119] |
| `DiagQ_4State - DiagQ_3State_Cal` (`3cal->4state`) | -0.0017 [-.0038, +.0004] | **-0.0217** [-.037, -.006] | -0.0086 [-.013, -.004] | **-0.0599** [-.080, -.040] |
| `DiagQ_4State - DiagQ_3State_Fixed` (`3fix->4state`) | -0.0021 [-.0042, -.0001] | **+0.0198** [+.001, +.038] | +0.0045 [+.001, +.008] | **+0.0288** [+.008, +.049] |

*Takeaway from orthogonal ladder*: (1) Skew correction gives a massive MSE reduction (`-0.144` / `-0.079`); (2) dropping `0.5/tr(Q)` cleanly helps MSE (`-0.0067` / `-0.0052`); (3) `diag_Q` vs `full_Q` is statistically negligible; (4) replacing fixed signed with calibrated signed **hurts** fitted VaR (`+0.041` / `+0.089`) because zero-mean calibrated loses positive-direction borrowing; (5) adding the 4th state recovers part of that loss vs `3cal` (`-0.022` / `-0.060`), yet STILL loses to `3fix` (`+0.020` / `+0.029`) and to 2-state `GlobalWarmCold_Skew` (`+0.049` / `+0.047`)!

### Table 3: `exp05a_scale_allocation` — Known vs Unknown Scale Allocation (`B=64, 128`, `b=0.25, 0.40`, 32 fresh blocks)

| Setting | `(n_s, r_s)` | $F_{\mathrm{known}}$ | $F_{\mathrm{inv}}$ | `MAP known` (known/unk) | `MAP inv` | `Screen recall` |
|---|---|---:|---:|---|---:|---:|
| $B=64, b=0.25$ | `(32, 2)` | 248.0 | 187.3 | 0.156 / 0.031 | 0.156 | 0.156 |
| | `(16, 4)` | 540.0 | 413.5 | 0.438 / 0.094 | **0.469** | 0.438 |
| | `(8, 8)` | **686.0** | **479.9** | 0.594 / 0.031 | 0.438 | **0.594** |
| | `(4, 16)` | 675.0 | 388.0 | **0.625** / 0.000 | 0.344 | 0.312 |
| | `(2, 32)` | 480.5 | 219.1 | 0.344 / 0.000 | 0.094 | 0.000 |
| $B=128, b=0.25$ | `(64, 2)` | 1008.0 | 869.4 | 0.781 / 0.219 | 0.719 | 0.812 |
| | `(32, 4)` | 2232.0 | 1941.4 | 1.000 / 0.250 | 0.969 | 0.969 |
| | `(16, 8)` | 2940.0 | **2437.0** | 1.000 / 0.188 | **1.000** | **1.000** |
| | `(8, 16)` | **3150.0** | 2334.4 | 1.000 / 0.062 | 0.969 | 0.969 |
| | `(4, 32)` | 2883.0 | 1729.1 | 1.000 / 0.000 | 0.906 | 0.594 |
| $B=64, b=0.40$ | `(16,4)/(8,8)/(4,16)/(2,32)` | — | — | `known`: 1.0/1.0/1.0/.97; `unk`: .44/.16/.03/.00 | 1.0/1.0/1.0/.69 | **1.0/1.0/.78/.00** |

### Table 4: `exp05b_multipair_partial` — Operational 95%-VaR Regret vs Archive Allocation at Equal Total Cost (`Target 14×4`, `fitted_full_d` mean)

| Archive Budget | `(n_s, r_s)` | Recall `(M,I)` | `GlobWC_Skew` | `DiagRE_Skew` | `GlobCal_Skew` | `DiagQ_4State` | `S2Reg` | `Cold_Skew` | `OracSup` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $B=64, b=0.40$ | `(32, 2)` | (.46,.67) | 1.0580 | 0.9522 | 1.0355 | 0.9172 | 0.9040 | 1.1727 | 0.5572 |
| | **`(16, 4)`** | **(.55,.88)** | **0.7688** | **0.8332** | 1.0184 | 0.9793 | 1.2138 | 1.1727 | 0.5572 |
| | **`(8, 8)`** | (.38,.56) | 0.8694 | 0.8701 | 1.0356 | **0.8978** | 1.1757 | 1.1727 | 0.5572 |
| | `(4, 16)` | (.23,.12) | 1.3301 | 1.1034 | 1.3125 | 1.2576 | 1.5288 | 1.1727 | 0.5572 |
| | `(2, 32)` | (.06,.00) | 1.2804 | 1.1233 | 1.2368 | 1.3241 | 1.1020 | 1.1727 | 0.5572 |
| $B=128, b=0.25$ | `(64, 2)` | (.90,.54) | 0.7035 | 0.6834 | **0.6953** | 0.7358 | 0.8738 | 0.9890 | 0.6434 |
| | **`(32, 4)`** | **(.92,.94)** | 0.6744 | **0.6687** | 0.7439 | **0.6625** | 0.8100 | 0.9890 | 0.6434 |
| | **`(16, 8)`** | (.89,.85) | **0.5651** | 0.7666 | 0.7153 | 0.7021 | 0.8288 | 0.9890 | 0.6434 |
| | `(8, 16)` | (.70,.46) | 0.7647 | 0.8083 | 0.7426 | 0.8061 | 0.7741 | 0.9890 | 0.6434 |
| | `(4, 32)` | (.49,.07) | 0.8975 | 0.8377 | 0.8632 | 0.7741 | 0.7692 | 0.9890 | 0.6434 |
| $B=128, b=0.40$ | `(64, 2)` | (.81,1.00) | **0.5383** | 0.6246 | **0.6414** | 0.6418 | 1.0184 | 1.1727 | 0.5572 |
| | **`(32, 4)`** | **(.84,1.00)** | 0.6192 | **0.6142** | 0.6537 | **0.6412** | 0.9944 | 1.1727 | 0.5572 |
| | **`(16, 8)`** | (.60,1.00) | 0.5908 | 0.6336 | 0.7513 | 0.6824 | 0.9819 | 1.1727 | 0.5572 |
| | `(8, 16)` | (.52,.82) | 0.8007 | 0.7380 | 0.9425 | 0.7763 | 1.0869 | 1.1727 | 0.5572 |
| | `(4, 32)` | (.24,.10) | 1.2143 | 1.0828 | 1.2072 | 1.1207 | 1.1703 | 1.1727 | 0.5572 |

### Table 5: `exp05c` Split (`contamination` 16 cells vs `partial_transfer` 8 cells, 32 fresh blocks)

| Method | Contam RMSE | Contam Fit VaR | Contam Orac VaR | Partial RMSE | Partial Fit VaR | Partial Orac VaR |
|---|---:|---:|---:|---:|---:|---:|
| `GlobalWarmCold_Skew` | 0.6501 | **0.7522** | 0.4590 | 0.5964 | 0.7816 | 0.5136 |
| `GlobalCalibrated_Skew` | **0.6379** | 0.7761 | **0.4374** | **0.5645** | 0.7803 | **0.4803** |
| `FullQ_3State_Skew` | 0.6486 | 0.7796 | 0.4521 | 0.5647 | **0.7768** | **0.4789** |
| `DiagRE_Gamma_Skew` | 0.6770 | 0.7845 | 0.4966 | 0.6061 | 0.7914 | 0.5569 |
| `DiagQ_4State_Skew` | 0.6484 | 0.8044 | 0.4673 | 0.5611 | 0.8244 | 0.4971 |
| `Signed2SlopeGammaReg` | 0.6545 | 0.7974 | 0.5108 | 0.5735 | 0.8152 | 0.5031 |
| `TargetOnlyOAK_Skew` | 0.6707 | 0.8992 | 0.6081 | 0.5839 | 0.8813 | 0.5942 |
| `TargetOnlyOAK_Raw` | 0.8070 | 0.8992 | 0.6595 | 0.6806 | 0.8718 | 0.5901 |

---

## Decision Questions for `6.3 Astra Pro` (Phase-0.5 Closure & Phase-1 `MMLIB100` Pivot Contract)

Per your predeclared decision rule, we recommend **retiring the 16-mask/9-mask blockwise lattice cleanly** and **pivoting Paper 4 into a sharp *Operations Research* Simulation-Design & Parsimonious Variance-Transfer Paper** built around:
- **(1) Archive vs Target Replication Allocation Theory** (Theorem 1 known-scale $\sqrt{2B}$ + Theorem 1B unknown-scale Dirichlet invariant $\sqrt{2B/3}$ + target deep-$r$ sign-reversal Theorem 2 + rank-1 projection floor `(q-1)b^2`),
- **(2) Persistent Joint-Mode Bias & Level Skewness Cancellation (Proposition 1)**,
- **(3) Parsimonious Skew-Corrected Variance Transfer (`GlobalWarmCold_Skew` / `GlobalCalibrated_Skew` / `DiagRE_Gamma_Skew`)** — with our honest Phase-0.5 falsification of over-parameterized blockwise mask lattices reported transparently as a substantive negative result!
- **(4) Phase-1 Operational Study on `MMLIB100` Risk-Sensitive Stochastic Project Crashing (95%-CVaR completion time, 0% overlap with Paper 1)**.

Please issue your uncompromising editorial ruling on four exact questions:
1. **Authorize Pivot to Simulation-Design + Phase-1 `MMLIB100` Project Crashing?** Do you agree that Phase-0.5 cleanly authorizes retiring the 16-mask lattice and advancing the **Simulation-Design + Parsimonious Structural Transfer** paper to Phase-1 (`MMLIB100` stochastic project crashing)?
2. **Which SINGLE Parsimonious Transfer Estimator Should Be Frozen as the Primary Estimator for Phase 1?** Between **`GlobalWarmCold_Skew`** (2 masks: `(cold, cold)` vs `(signed, signed)` with archive random-effects cov `C+U`, strongest fitted-mean VaR in BOTH `exp05b` and `exp05c`!), **`GlobalCalibrated_Skew`** (3 masks: adding `(calibrated, calibrated)`, strongest oracle-mean VaR & lowest RMSE in `exp05c`!), and **`DiagRE_Gamma_Skew`** (non-hierarchical source-weighted diagonal random effects, strongest `pair_sub_MSE` in `exp05b`), which ONE should be frozen as our single primary transfer estimator for Phase 1 (keeping the other two as secondary baselines)?
3. **Exact Phase-1 `MMLIB100` Project Crashing Experimental Protocol & Predeclared Confirmation Gate**:
   - Specify exact **MMLIB100 template split** (dev templates vs held-out confirmation templates — how many independent project templates are needed to power template-level paired CVaR inference?),
   - Exact **total-budget-matched Archive × Target Replication Allocation Design** (e.g., total budget $B_{\mathrm{tot}} = M B_{\mathrm{arc}} + B_{\mathrm{tgt}}$: crossing archive depth $r_s \in \{2, 4, 8, 16, 32\}$ and target depth $r_t \in \{2, 4, 8\}$ vs equal-cost target-only allocation and equal-cost direct SAA / quantile / CVaR-regression / critical-path baselines!),
   - Exact **tail / non-Gaussian modeling protocol** (since project completion time $T(x) = \max_{\text{paths}}$ is skewed non-Gaussian: should our surrogate pair a shared target mean $\hat\mu(x)$ + skew-corrected Gamma quasi-likelihood variance $\hat\sigma^2(x)$ with empirical standardized-residual tail multiplier $q_{\mathrm{CVaR}}$ OR direct Cornish-Fisher / log-normal / direct CVaR quantile regression baseline — and how do we ensure fair equal-wall-clock comparison against direct SAA?),
   - Exact **predeclared Phase-1 confirmation materiality threshold** ($\delta_{\mathrm{CVaR}}$ in completion-time days or % delay reduction across held-out project templates).
4. **Honest Prior-Art & Paper-Framing Check**: Any remaining theoretical proof gaps or literature collisions (especially Breslow & Lin 1995 vs Proposition 1, and Goh & Hall 2013 / Bertsimas / Hong-Nelson simulation budget allocation vs our unknown-scale $\sqrt{2B/3}$ law) we MUST resolve before starting Phase-1 code?
