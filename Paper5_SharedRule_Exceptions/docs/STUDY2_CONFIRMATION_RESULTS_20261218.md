# Paper 5 — Study 2 Confirmation Results Dossier (Multi-Echelon Perishable Inventory DES)

- **Paper Title**: *The Price of Finding Exceptions to Shared Decision Rules in Simulation Optimization*
- **Target Venue**: *Operations Research* (Simulation Area)
- **Frozen Production Code Commit**: `17f6415256e95506bbe75556fb34994c1694c907` (`source_sha256 = 6b78d9c7e9fd6e9c30de22eed870a48e9ef2348317d94b04586275b87f661360`, zero drift verified across all 37 tracked source files)
- **Development Freeze Digest**: `87a48eccc063d718359cb596d3b0edaa7012d7ddbfc4b5d38de0de0c57defc93` (`R_opt = 64`, `N_eval = 4,096`, worst dev precision ratio `0.122653 << 1.0`)
- **Decision Lock Digest**: `7cc92447c718facda4f5adc3d7f98b174c35b22d2800447aea698a013dc06fcf` (`3,456` sealed decision rows)
- **Confirmation Archive Checksums**:
  - `study2_confirm_report.json`: `1a3a8bbe38957f03742e83566f2875dc94b4331e7e02214dc348b5e86bfcc4e0`
  - `study2_confirm_report.md`: `7bce95f1bd1a5e0976cbea3acaed4a224f66a63fd1ad94809ee5d4107bed3c4f`
  - `evaluation_ledger_sha256`: `0e4fde63f5c6a36a5a2b961953c5b71a8535e9a4e3ed99ed3ddcd79b4d5ec1e4`
  - `opt_seeds_bin_sha256`: `153214fb92add2975e0d87b0cf0c5e1a253bdbe56aa8c37e84178bac4c3bff9a`
  - Supplemental checksum manifest: `docs/study2_report_checksums_17f64152.json`
- **Immutable Cluster Raw Archive**: `/home/zhengliang01/scheduleurm_work/paper5_runs/study2_prod_17f64152/` (`node001–node006` shared NFS; `11,042,816` physical confirmation paired blocks / `22,085,632` trajectories; independently verified byte-for-byte via read-only cluster task `t235130`, `confirm_report_json_byte_exact = true`, `confirm_report_md_byte_exact = true`, `3,456/3,456` decision rows & `96/96` eval `.npz` files SHA-verified)
- **Tier-1 Independent Audit (`gpt-6.3-astra @ ultra`)**: `workflow/03_diagnosis/batch_006_phase2-des-core-and-dev-calibration/04_tier1_study2_confirm_audit.md` (`P0 = 0`; all `4` initial `P1`s and `3` `P2`s subsequently closed with zero confirmation reruns — see Section 9).

---

## 1. Executive Summary & Preregistered Primary Adjudication

> **Mandatory Clause 1 — Primary Claim**: **The preregistered combined economic claim is UNSUPPORTED.** In the primary `B-dev-b4-H3650` portfolio, `SharedRule-Inspect-VA` reduces estimated total economic cost relative to `BestDevRule` and `FitOnly` by `25,800.834` and `27,334.501`, respectively, but increases cost relative to `BestDevRule-Inspect-VA` (the development-transferred rule paired with the identical VA inspector) by `1,333.789`, with simultaneous 98.333% interval `[784.197, 2,263.911]`. All three development precision requirements passed (`dev_precision_passed = True`). Because the combined criterion required favorable simultaneous upper bounds on all three comparisons, the combined claim is formally rejected.

> **Mandatory Clause 2 — Inspection vs. Refitting**: The primary result supports the incremental economic value of inspecting a fitted rule relative to `FitOnly` (`-27,334.501`, break-even horizon `279.9` days) and relative to static transfer `BestDevRule` (`-25,800.834`, break-even horizon `386.4` days). It provides **no support** for paying to refit the shared rule when the development-selected rule can be transferred and inspected on the same terms. In `B-dev-b4-H3650`, refitting selected `B1` (`AlwaysChange`) on `61/64` roots and `B2` on `3/64` roots (roots `27, 31, 44`), whereas `BestDevRule` deterministically transferred the confirmation-optimal `B1` on all `64/64` roots. The positive third contrast decomposes exactly as:
>
> $$\Delta_{\text{VA} - (\text{BestDevRule+VA})} = \underbrace{784.197}_{\text{common fitting fee (128 pairs)}} + \underbrace{175.899}_{\text{extra inspection cost}} + \underbrace{373.693}_{\text{operating-cost disadvantage}} = +1,333.789.$$

> **Mandatory Clause 3 — Statistical Boundary of VA**: `SharedRule-Inspect-VA` and `BestDevRule-Inspect-VA` are development-calibrated, regularized studentized economic heuristics. **They have no finite-sample anytime-valid or familywise false-patch guarantee.** Their economic uncertainty intervals are approximate 50,000-draw crossed paired bootstrap intervals. Independent bounded evaluation adjudication is a separate post-hoc evaluation procedure and does not confer sequential FWER validity on VA.

### Table 1 — Primary Reference Portfolio (`B-dev-b4-H3650`, `R_opt = 64`, `N_eval = 4,096`, `50,000` Crossed Bootstrap Draws)

All contrasts are `SharedRule-Inspect-VA` minus comparator (negative favors `SharedRule-Inspect-VA`). Simultaneous level is `1 - 0.05/3 = 98.333%`.

| Contrast (`VA` minus) | $\hat\Delta$ | Nominal 95% CI | Simultaneous 98.333% CI | $\widehat V_{\text{opt}}$ | $\widehat V_{\text{eval}}$ | $\widehat V_{\text{plan}}$ | Boot Var | LOO Root Range | Infl. Root / Net | Disag. Roots | Prec. Pass | Claim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| `BestDevRule` (`B1`) | **−25,800.834** | [−26,486.651, −24,975.074] | [−26,610.952, −24,760.746] | 104,521.81 | 43,842.19 | 148,364.01 | 148,580.49 | [−26,050.44, −25,787.08] | r27 / net20 | 64 | True | **Supported** |
| `FitOnly` | **−27,334.501** | [−27,832.246, −26,860.091] | [−27,940.291, −26,757.943] | 22,817.16 | 39,828.43 | 62,645.60 | 61,972.86 | [−27,346.71, −27,215.45] | r31 / net20 | 64 | True | **Supported** |
| `BestDevRule-Inspect-VA` | **+1,333.789** | [+784.197, +2,057.975] | [+784.197, +2,263.911] | 105,991.54 | 66.73 | 106,058.27 | 105,194.25 | [+1,082.96, +1,342.51] | r27 / net10 | 3 | True | **Unsupported** |

*Rare-disagreement stress scope (`P2-1`)*: The stored one-sided zero-occurrence upper limit $1 - 0.05^{1/64} = 0.04573$ (`rare_disagreement_scope = "zero_occurrences_in_independent_roots"`) applies strictly to zero-event sensitivity (`cost_scale_stress = 33,962.189`; `one_extra_root_cost_stress = 11,604.257`). Neither is a confidence interval; observed disagreement root counts are `64`, `64`, and `3` respectively.

---

## 2. The Cost of Formal Finite-Sample Certification (Lemma 3A & Lemma 3B)

> **Mandatory Clause 4 — Lemma 3B & Support-Bounded Certification Obstruction**: For any local test valid over every i.i.d. distribution supported on $[-B, U]$ with nonpositive mean, Lemma 3B bounds the rejection probability at positive mean $g > 0$ by $\min\{1, \alpha(1 + g/B)^n\}$. This establishes a support-dependent certification obstruction at specified planning signals and paid caps; it does not assert universal impossibility under narrower proved models or richer observations. In `B-dev-b4-H3650`, screened `SharedRule-Inspect-Certified` and `SharedRule-Inspect-EB-CS` both decline inspection on `64/64` roots (`certified_equals_fit_only_roots = 64/64`, identical to `FitOnly`), avoiding `32,448` futile paired blocks (`$199,057.76` savings vs. ungated diagnostics). Even when ungated diagnostics run to full cap (`32,576` paid pairs/root, `$40,290,612.585`), they produce **`0` patches**. At `H = 36,500`, screened `Certified` and `EB-CS` pass the Lemma 3B screen on several `B` and `P` sites (`14,848` pairs on `B`, `4,352` pairs on `P`) yet still produce **`0` standard Certified or EB-CS patches** across all 54 cells. `SimultaneousReuse-Certified` does produce crossings on `E-original` and `P` (1,615 total crossings across 20 cells) and is reported separately.

### Table 2 — Certified, EB-CS & Ungated Diagnostics on Primary Portfolio (`B-dev-b4-H3650`)

| Method | Operational Target | Protection Scope | Paid Pairs | Paid Cost | Total Cost | All-in Cost | Measured-CPU Cost | Patches (64 roots) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `FitOnly` | Non-inspecting fit | None | 128.00 | 784.20 | 40,091,554.825 | 40,091,556.481 | 40,093,195.264 | N/A |
| `SharedRule-Inspect-Certified` | $Z_s > 0$ (1% mat.) | Cond. on locked fit | 128.00 | 784.20 | 40,091,554.825 | 40,091,562.248 | 40,093,201.030 | 0 (all screened) |
| `SharedRule-Inspect-EB-CS` | $Z_s > 0$ (1% mat.) | Cond. (support-dep.) | 128.00 | 784.20 | 40,091,554.825 | 40,091,562.124 | 40,093,200.906 | 0 (all screened) |
| `SharedRule-Inspect-Certified-Ungated` | $Z_s > 0$ (1% mat.) | Cond. on locked fit | 32,576.00 | 199,841.96 | 40,290,612.585 | 40,295,216.124 | 40,712,187.363 | 0 (all capped) |
| `SharedRule-Inspect-Certified-OrigBound` | $Z_s > 0$ (1% mat.) | Cond. on locked fit | 32,576.00 | 199,841.96 | 40,290,612.585 | 40,295,091.633 | 40,712,062.872 | 0 (all capped) |
| `SharedRule-Inspect-EB-CS-Ungated` | $Z_s > 0$ (1% mat.) | Cond. (support-dep.) | 32,576.00 | 199,841.96 | 40,290,612.585 | 40,299,470.419 | 40,716,441.658 | 0 (all capped) |
| `SimultaneousReuse-Certified` | $Z_s > 0$ (both signs) | Uncond. (fit+inspect) | 32,576.00 | 199,841.96 | 40,290,612.585 | 40,295,508.510 | 40,712,479.749 | 0 |
| `DirectLocal-Betting` | Raw $D > 0$ | Per-site over $m_e$ | 54,842.56 | 334,898.36 | 40,438,327.130 | 40,446,739.184 | 41,141,796.854 | 640 (10 sites) |

*Descriptive contrasts on `B-dev-b4-H3650`*: Both `SharedRule-Inspect-Certified` and `SharedRule-Inspect-EB-CS` match `FitOnly` exactly (`delta = 0.0`, CI `[0, 0]`) and trail `BestDevRule` and `BestDevRule+Certified/EB-CS` by `+1,533.666` (nominal 95% CI `[784.197, 2,512.554]`, simultaneous `[784.197, 2,764.229]`, $V_{\text{plan}} = 181,540.479$).

*Development Support-Scale Audit (`docs/STUDY2_DEV_POWER_AUDIT_17f64152.md` & `docs/figures/study2_dev_power_ceilings_17f64152.pdf`)*: Across all 80 eligible development sites (`4,096` pairs/site, `0` zero-variance sites), Lemma 3A cuts median $W/\hat\sigma_D$ by `65.5%` on `B` (`1,703.8 -> 587.7`), `61.6%` on `E` (`290.7 -> 111.7`), and `75.4%` on `P` (`626.2 -> 154.2`). Despite this 3–4× tightening, worst-case finite-horizon support remains `112–588` empirical standard deviations wide, capping the largest Lemma 3B tightened planning power ceiling in the primary `B` confirmation cell at `10.0328%` (`H = 3,650`).

---

## 3. Operational Target Alignment & Strong Benchmarks (Why Unhurdled Raw-$D$ Beats Hurdled VA on `B`)

> **Mandatory Clause 5 — Materiality vs. Raw Economic Gain**: `SharedRule-Inspect-VA`, `BestDevRule-Inspect-VA`, `Certified`, `EB-CS`, and `SimultaneousReuse-Certified` target a **1% materiality hurdle** ($Z_s = -sD - 0.01(C'_k + b_0) > 0$). By contrast, `DirectLocal-VA`, `DirectLocal-Betting`, `PooledPlusLocalOverride-DES`, and `ContextualRS-DES` optimize **unhurdled raw operating gains** ($D$ or $-sD$). At the primary `B` portfolio, **10** confirmation networks have negative estimated raw $\bar D < 0$ (`net_04, 05, 11, 16, 20, 22, 24, 27, 29, 30`), while **only 3** (`net_11, 20, 22`) clear the 1% materiality hurdle ($\bar Z_{+1} > 0$). The remaining 7 submaterial networks represent `24,224.753` in aggregate operating opportunity at `H = 3,650`.

> **Mandatory Clause 7 — Strong Benchmarks & Negative Results**: At the primary reference price (`B-dev-b4-H3650`), `ContextualRS-DES` and `PooledPlusLocalOverride-DES` outperform `SharedRule-Inspect-VA` by **`21,143.428`** and **`8,371.407`**, respectively (`VA - DirectLocal-VA = +347.793`, nominal 95% CI `[-1,905.09, +2,581.08]`). Across all 54 confirmation cells, `SharedRule-Inspect-VA` achieves the lowest mean total cost in **`0/54` cells** and improves on identical-inspector transfer (`BestDevRule-Inspect-VA`) in **`6/54` cells** (all in `P-dev` at `H = 3,650` and `H = 36,500`). Study 2 establishes no general algorithmic superiority claim.

### Table 3 — Full Primary Portfolio (`B-dev-b4-H3650`) Comparator Breakdown (Normalized vs. Measured-CPU Pricing & Tranches)

| Method | Total Cost | All-in Cost | Measured-CPU Cost | Paid Pairs | VA − Method (Total) | VA − Method (Meas. CPU) | Tranche 1 / Tranche 2 Mean Costs | Break-even $H^*$ (VA vs. Method) | Distinct Sites / Root Patches |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `ContextualRS-DES` | **40,043,076.90** | 40,043,743.54 | **40,051,100.14** | 590.75 | +21,143.43 | +19,578.05 | 18,393,765.5 / 21,649,311.4 | 8.7 d | N/A (no patch op) |
| `PooledPlusLocalOverride-DES` | 40,055,848.92 | 40,056,156.14 | 40,096,565.49 | 3,071.94 | +8,371.41 | **−25,887.30** | 18,396,902.9 / 21,658,946.0 | 2,352.7 d | 16 / 625 |
| `BestDevRule-Inspect-VA` | 40,062,886.53 | 40,062,938.46 | 40,067,393.50 | 347.50 | +1,333.79 | +3,284.69 | 18,401,296.1 / 21,661,590.4 | dominated | 3 / 192 |
| `DirectLocal-VA` | 40,063,872.53 | 40,064,480.19 | 40,126,108.39 | 4,796.62 | +347.79 | **−55,430.20** | 18,397,740.9 / 21,666,131.7 | 3,597.7 d | 25 / 1,361 |
| `SharedRule-Inspect-VA` | 40,064,220.32 | 40,064,279.22 | 40,070,678.19 | 510.12 | 0.00 | 0.00 | 18,402,196.3 / 21,662,024.0 | — | 9 / 199 |
| `BestDevRule` (`B1`) | 40,090,021.16 | 40,090,021.17 | 40,090,021.17 | 0.00 | −25,800.83 | −19,342.98 | 18,403,555.3 / 21,686,465.8 | 386.4 d | N/A |
| `FitOnly` | 40,091,554.82 | 40,091,556.48 | 40,093,195.26 | 128.00 | −27,334.50 | −22,517.07 | 18,404,954.5 / 21,686,600.4 | 279.9 d | N/A |
| `IncumbentOnly` (`B0`) | 40,725,786.26 | 40,725,786.28 | 40,725,786.28 | 0.00 | −661,565.93 | −655,108.09 | 18,649,610.6 / 22,076,175.7 | 16.8 d | N/A |

*Pricing-convention sensitivity (`Mandatory Clause 10`)*: Because `PooledPlusLocalOverride-DES` (`3,071.94` pairs) and `DirectLocal-VA` (`4,796.62` pairs) consume 6–9× more simulation blocks than `SharedRule-Inspect-VA` (`510.12` pairs), repricing simulation blocks at measured runtime CPU flips both comparisons strongly in favor of `SharedRule-Inspect-VA` (`VA - Pooled = -25,887.304`, `VA - DirectLocal-VA = -55,430.201`), whereas `ContextualRS-DES` (`590.75` pairs) retains its advantage (`+19,578.053`).

---

## 4. Three-Regime Transfer-vs.-Refit Trade-Off Across Interventions (`B`, `E`, `P`)

> **Mandatory Clause 6 — Three Descriptive Regimes**: Study 2 cleanly separates three operational regimes across the three fixed-catalog interventions:
> 1. **Strong transfer with material exceptions (`B-dev`, `B-original`, `E-original`, `P-original`)**: Inspection delivers large economic savings over static rules (`-25.8k` on `B-dev`, `-477.9k` on `E-original`, `-178.9k` on `P-original` at `b=4, H=3,650`), while refitting on confirmation adds overhead (`+784` to `+3,137` fitting cost plus occasional refit noise).
> 2. **Strong transfer with zero observed exceptions (`E-dev`)**: `E2` agrees with all 32 estimated raw action signs and has zero positive estimated material departures (`18` CONTRADICTED, `14` UNRESOLVED opposing orientations). Across all 9 `E-dev` cells (`18,432` eligible root–site decisions each for fitted VA and transferred VA), both VA inspectors produce **`0` patches** (`100% EARLY_RETAIN`), paying pure inspection overhead (`+2,871.5`, `+2,983.5`, `+6,719.1` at `b = 1, 4, 16`).
> 3. **Stale/mismatched transfer with material exceptions (`P-dev`)**: Development selects `P3` (`40,221,209.88`), which trails confirmation-fitted `P1` (`39,597,749.22`) by `$623,460.65`. Refitting pays back 386× over (`FitOnly - BestDevRule = -621,848.30`), and inspection saves another `$180,544.21` (`VA - BestDevRule = -802,392.51`, `VA - FitOnly = -180,544.21`). At medium/long exposures, `SharedRule-Inspect-VA` outperforms `BestDevRule-Inspect-VA` in point estimates at `b=4` (`-4,021.68` with wide nominal CI `[-14,094.40, +7,821.17]`; `-41,370.89` with CI `[-140,448.54, +75,806.84]` at `H=36,500`) and decisively at `b=16` (`-17,453.60`, CI `[-22,484.73, -12,648.34]` at `H=3,650`; `-170,010.75`, CI `[-218,860.69, -123,621.42]` at `H=36,500`), while beating `ContextualRS-DES` by `-26,109.69` (`b=4, H=3,650`) and `-285,949.66` (`b=4, H=36,500`). Counterevidence: at `P-dev-b4-H3650`, `SharedRule-Inspect-VA` still trails unhurdled `PooledPlusLocalOverride-DES` (`+10,721.14`) and `DirectLocal-VA` (`+9,999.73`), and at short horizon `H=365` transferred VA beats fitted VA across all 3 `P-dev` batches.

### Table 4 — Cross-Intervention Summary (`b = 4`, `H = 3,650`, 6 Representative Cells)

| Cell | BestDev / Fitted Rule | `BestDevRule` | `FitOnly` | `SharedRule-VA` | `BestDevRule-VA` | `ContextualRS` | `PooledOverride` | `DirectLocal-VA` | `Cert == Fit` Roots |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B-dev-b4-H3650` | `B1` / `61 B1, 3 B2` | 40,090,021.2 | 40,091,554.8 | 40,064,220.3 | 40,062,886.5 | **40,043,076.9** | 40,055,848.9 | 40,063,872.5 | 64/64 |
| `B-original-b4-H3650` | `B1` / `64 B1` | 40,090,021.2 | 40,090,805.4 | 40,063,670.7 | 40,062,886.5 | **40,043,060.7** | 40,055,848.9 | 40,063,872.5 | 64/64 |
| `E-dev-b4-H3650` | `E2` / `64 E2` | **36,069,626.4** | 36,070,410.6 | 36,072,609.9 | 36,071,825.7 | 36,071,325.5 | **36,069,626.4** | 36,072,622.8 | 64/64 |
| `E-original-b4-H3650` | `E3` / `64 E3` | 36,571,251.0 | 36,574,387.8 | 36,093,303.4 | 36,090,166.6 | **36,071,799.1** | 36,072,114.0 | 36,072,622.8 | 64/64 |
| `P-dev-b4-H3650` | `P3` / `64 P1` | 40,221,209.9 | 39,599,361.6 | 39,418,817.4 | 39,422,839.0 | 39,444,927.1 | **39,408,096.2** | 39,408,817.6 | 64/64 |
| `P-original-b4-H3650` | `P1` / `64 P1` | 39,597,749.2 | 39,599,361.6 | 39,418,817.4 | 39,417,205.0 | 39,444,929.3 | 39,413,531.9 | **39,408,817.6** | 64/64 |

---

## 5. Independent 160-Way Simultaneous Materiality Adjudication & Patch Accounting

> **Mandatory Clause 8 — Independent Adjudication**: Across the 80 eligible confirmation sites (160 oriented materiality hypotheses, simultaneous $\alpha = 0.05/160 = 0.0003125$, intersected Hoeffding + Waudby-Smith–Ramdas fixed-time EB intervals at `N_eval = 4,096`), **24** hypotheses are `SUPPORTED`, **34** are `CONTRADICTED`, and **102** are `UNRESOLVED` (`B`: `5 / 6 / 53`; `E`: `12 / 18 / 34`; `P`: `7 / 10 / 15`). All `199` primary `SharedRule-Inspect-VA` patches are formally `UNRESOLVED` under finite-sample bounded adjudication (`unresolved_fraction = 1.0`, though `198/199` have strongly positive studentized intervals > 15–50 SEs above zero and `1` is an estimated submaterial gain on `net_10` in root 31). Across ALL `148,809` repeated patch events in the entire 54-cell campaign:
> - `SharedRule-Inspect-VA`: `12 SUPPORTED`, **`0 CONTRADICTED`**, `8,487 UNRESOLVED` (`0` estimated sign errors, `34` estimated submaterial gains).
> - `BestDevRule-Inspect-VA`: `1,152 SUPPORTED`, **`0 CONTRADICTED`**, `7,999 UNRESOLVED`.
> - `SimultaneousReuse-Certified`: `2 SUPPORTED`, **`0 CONTRADICTED`**, `1,613 UNRESOLVED`.
> - `DirectLocal-Betting` / `-DevFallback`: `20,736 / 1,152 SUPPORTED`, **`0 / 0 CONTRADICTED`**, `14,184 / 3,510 UNRESOLVED`.
> - **Exhaustive non-zero `CONTRADICTED` patch entries (`7` total across all 54 cells, arising from just `2` distinct oriented sites)**: `PooledPlusLocalOverride-DES` (`E-original-b1-H365`, root `56`, `confirm_network_07|E|+1`: 1 entry), `DirectLocal-VA` (`P-{original,dev}-b1-H{365,3650}`, root `61`, `confirm_network_27|P|-1`: 4 matched-stream entries), and `DirectLocal-VA-DevFallback` (`P-dev-b1-H{365,3650}`, root `61`, `confirm_network_27|P|-1`: 2 matched-stream entries). Zero observed contradictions for fitted VA does **not** prove zero false-patch probability. Unresolved actions remain inside all economic scores.

---

## 6. Row-Verified `SimultaneousReuse-Certified` Overshoot Decomposition

Verified over all **`3,456/3,456` SHA-256-checked sealed decision rows** on cluster NFS (`scripts/study2_enriched_report.py --require-complete-rows`, `study2_nfs_replay_verification.json`):
- **Total crossings across all 54 cells**: `1,615` (across 20 active cells in `E-original`, `P-dev`, `P-original`; `0` in `B` and `E-dev`).
- **Fit-phase crossing events (`fit_crossings`)**: **`0`** across all `3,456` decision rows.
- **Total mandatory fitting tail (`mandatory_fit_tail`)**: **`0` blocks** across all 54 cells.
- **Total within-crossing-batch overshoot (`within_batch_overshoot`)**: **`4,760` blocks** (`0` across `544` crossings at `b=1`; `802` across `539` crossings at `b=4`, mean `1.488 < 4`; `3,958` across `532` crossings at `b=16`, mean `7.440 < 16`), matching `total_reported_overshoot = 4,760` identically on every cell.

---

## 7. Statistical Population, Economic Normalization & Development-Only Fast Control

> **Mandatory Clause 9 — Statistical Population & Multiplicity**: Study 2 evaluates three overlapping fixed-catalog portfolios on 32 confirmation networks (`B`: 32 eligible; `E`: 32 eligible; `P`: 16 eligible + 16 structural ties retained in economic totals and excluded from paid inspection). Interventions are **not** additive independent savings and cannot be treated as 96 independent networks. Only the three preregistered primary VA contrasts carry the designated simultaneous economic decision rule; all other economic contrasts are descriptive. Certified FWER guarantees apply to each specified deployment family and target (`SimultaneousReuse-Certified` unconditionally over fit + inspection via $\alpha/(2m_e)$); joint error control across multiple deployments, interventions, methods, and horizons requires separate prespecified error allocation.

> **Mandatory Clause 10 — Economic Normalization & Fast Control**: Simulation prices are normalized scenarios derived from frozen pilot-time ratios ($K_* = 9625.215625$, $\tau_* = 6.3409725$, $c_6 = 4.752815$, $c_{12} = 7.500268$). Deployment exposure $F = H_{\text{deploy}}/56$ represents repeated versions of the measured 56-period window after warm-up, not a continuous century-long steady-state trajectory. The single-store, 8-period fast control (`study2_fast_control.json`, `split = dev`, `137,216` pairs, `0.6299 ms/pair` measured simulation CPU) provides **development-only** computational timing and price-sensitivity evidence (`0.1× / 1× / 10×` block prices: `0.0320 / 0.3196 / 3.1957`; VA uses `15.19` pairs at `0.79 ms` algo CPU and `9.70 ms` sim CPU vs. `DirectLocal-Betting` `1,943.25` pairs at `178.1 ms` algo CPU and `1,223.0 ms` sim CPU; dev costs remain stable for VA `34,673.4 / 34,677.8 / 34,721.5` while `DirectLocal-Betting` balloons from `34,822.8` to `40,970.9` at `10×` price).

---

## 8. Reproducibility Boundary, Execution Record & Closure of Tier-1 Findings

> **Mandatory Clause 11 — Reproducibility Boundary**: Confirmation is bound to frozen commit `17f64152`, its verified `source_sha256`, development freeze (`87a48ecc`), and decision lock (`7cc92447`). Reporting-layer scripts (`scripts/study2_enriched_report.py`, `scripts/verify_study2_nfs_replay.py`) are versioned separately outside `src/shared_rule_simopt/` so frozen simulation and inference code remain byte-identical to `17f64152`.

### Execution & Release Chronology (`P2-3`)
1. **Development calibration & freeze** (`17f64152`, `node001–node005`): `11,042,816` physical dev blocks (`55.22` sim CPU-hrs), `278,231,919` counterfactual blocks, `16/16` shards complete (`0` failures), sealed `dev_freeze_digest = 87a48eccc063d718359cb596d3b0edaa7012d7ddbfc4b5d38de0de0c57defc93` verified identically across all 6 nodes `node001–node006`.
2. **Pre-confirmation Tier-1 audit & formal closure (`7d3f52a0`)**: Closed initial release-audit `P0-1` and `P1-1..P1-3` before unlocking confirmation via `docs/PHASE2_DES_PREREGISTRATION_CLARIFICATION_V1_2.md` and `docs/STUDY2_DEV_POWER_AUDIT_17f64152.md`.
3. **4-stage locked confirmation campaign (`task-12772`, `53m21s`, `exit_code = 0`, `node001–node005`)**:
   - `confirm-opt-sim` (`5` shards, `160` items, `10,649,600` pairs, `57.85` CPU-hrs, `0` failures),
   - `confirm-opt-run` (`5` shards, `192` items, sealed `decision_manifest.json` `7cc92447`, `0` failures),
   - `confirm-eval-sim` (`5` shards, `96` items, `393,216` pairs, `1.70` CPU-hrs, `0` failures),
   - `confirm-analyze` (`1` shard on `node004`, `289.0s`, `50,000` crossed bootstrap draws + `160` adjudications, `0` failures).
4. **Tier-1 Confirmation Audit (`04_tier1_study2_confirm_audit.md`) -> Full Closure of `P1-1..P1-4` & `P2-1..P2-3`**:
   - **`P1-1` (Raw NFS integrity & exact bootstrap/EB replay)**: Closed via read-only cluster task `t235130` (`node004`, `317.4s`, `study2_nfs_replay_verification.json`) against immutable NFS directory `/home/zhengliang01/scheduleurm_work/paper5_runs/study2_prod_17f64152/`: verified `3,456/3,456` decision-row SHA-256s, `opt_seeds.bin`, and `96/96` eval `.npz` SHA-256s, and independently re-executed `analyze_confirmation` in an isolated temporary directory with **byte-for-byte identical SHA-256** on both `study2_confirm_report.json` (`1a3a8bbe...`) and `study2_confirm_report.md` (`7bce95f1...`).
   - **`P1-2` (Reporter version drift)**: Closed by committing schema-v3 `scripts/study2_enriched_report.py` (`933896a2...`), syncing the identical copy into the local archive, and binding all inputs/outputs in `docs/study2_report_checksums_17f64152.json`.
   - **`P1-3` (Distinct operational target vs. statistical guarantee)**: Closed in schema-v3 `study2_enriched_report.{json,md}`, explicitly separating `operational_target`, `fallback_orientation`, `protection_scope`, `statistical_guarantee`, and `patch_accounting_applicable` (marking `ContextualRS-DES` and deterministic/fit arms `N/A`).
   - **`P1-4` (Row-verified `SimultaneousReuse` overshoot decomposition)**: Closed via `--require-complete-rows` over all `3,456/3,456` verified decision rows (`1,615` crossings, `0` fit crossings, `0` mandatory fit tail, `4,760` within-batch overshoot).
   - **`P2-1..P2-3`**: Closed via explicit rare-disagreement scope (Section 1), publication-grade Lemma 3/3A/3B development power figure (`docs/figures/study2_dev_power_ceilings_17f64152.{pdf,png}`), complete measured-CPU / tranche / variance / break-even / unresolved disclosures (Sections 1–7), and execution chronology (Section 8).

---

## 9. Scope Closure of Optional Phase 3 & Readiness for Phase 4 (*Operations Research* Manuscript)

Consistent with `6.3 Astra Pro`'s Phase 1 sign-off recommendation and the zero-LLM research architecture of Paper 5, **optional Phase 3 (live LLM proposer study) is formally declined (`CLOSED — ZERO LLM SPEND`)**. Phases 0, 1 (Study 1: 150 cells, 125,952 roots), and 2 (Study 2: 54 cells, 22.09M confirmation trajectories, byte-exact NFS replay verified) form a complete, self-contained, dual-audited *Operations Research* empirical and theoretical package ready for **`code_stage_complete`** sign-off and transition to Phase 4 (`paper-writing-relay`).
