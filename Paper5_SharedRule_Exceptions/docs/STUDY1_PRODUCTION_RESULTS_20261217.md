# Paper 5 | Phase 1 (Study 1) Production Results & Honest Calibration Dossier

**Commit:** `1712dd6c00b45414da0c87d97a1f4be4673fbe2c` (`paper5/shared-rule-exceptions`, branched from Phase 0 freeze `2c12781512fbaa117dd7d416bd930e8d6141415d`)  
**Date:** 17 December 2026 · **Compute:** CPU-only on `node001–node005` (`scheduleurm`, 1 thread/worker) · **Live LLM spend:** `$0`  
**Audit status:** Tier-1 independent read-only Codex `gpt-6.3-astra @ ultra` audited (`P0 = 0`, `266/266` `-W error` tests, 0 numerical discrepancies across all 150 cells & 125,952 roots, 100% of raw NFS ledgers independently stream-verified; archival P1 closed via supplementary checksum manifest `docs/study1_report_checksums_1712dd6c.json`).

---

**18 December 2026 interpretation update.** The [Tier-2 review](GPT63_PHASE1_SIGNOFF_AND_PHASE2_REVIEW_20261218.md) accepted Phase 1 execution and found that **0/4** primary contrasts met the complete empirical robustness criterion. The analytical additions below leave all 150 production cells, 125,952 roots and frozen selections unchanged.

## 1. Provenance & Execution Summary

| Item | Verified Value |
|---|---|
| Canonical matrix | 150 unique cells, 125,952 cell–root pairs, SHA-256 `911ad42d0a54f2649f8c5cc9e8e5ce35866704e505f09069a1e52e29cfc8fc98` |
| Development tuning freeze | 43 disjoint public-design owners, 64 roots/stratum, 137 selector reports, 2,430 candidates, `8,212,906,128` offline blocks (`4,694.74` CPU-s), `freeze_digest = 7ea6bec4f809ff0e3001ebca7604467107ae253cc21528dccb15895f16b40019` |
| Evaluation namespace | `P5-S1-eval-2c127815-v1` (strictly locked until verified `dev_freeze_manifest.json` bound every worker) |
| Production completion | 150/150 cells, 125,952/125,952 roots, 1,158,144 completed method executions, 1,024 analytical non-termination records (`P5-113`/`P5-115` v1), **0 failures**, 59m53s wall clock (`11.44` total method CPU-hrs) |
| Frozen `v1` branch counts | Panel A `(8 declines, 24 fits, 16 sweeps)`, Panel B `(2, 22, 12)`, Panel F `(11 admissions, 7 bypasses)` — exact match |
| Frozen solver preservation | Original 282 lines of `TwoStageExceptionSolver` and `CovariateGuardLocalizer` byte-identical to `2c127815` |
| Bound SHA-256 digests | `provenance_manifest.json`: `211494025e...` · `study1_eval_report.json`: `7947d68aab...` · `study1_eval_report.md`: `9a3b30d931...` (verified identical on NFS and local durable archive via `docs/study1_report_checksums_1712dd6c.json`) |

### Pre-evaluation Amendment v1.1 and Proposition 3B

The eight-root dry preflight exposed a risk of nontermination in Panel D before the evaluation namespace opened. In each of `P5-113` and `P5-115`, 32 of 64 coordinates have binary gap $1/20$ under nominal $\Delta=1/5$. For fresh i.i.d. unit signs $U$ with mean $\mu$, the two fixed-bet linear log drifts $g_\pm=E[\log(1\pm\Delta U)]$ are both negative when $|\mu|<\Delta_{\rm crit}=-\log(1-\Delta^2)/\log((1+\Delta)/(1-\Delta))$. The equality case lies outside Proposition 3B.

The generated report gives these outward bounds at $\mu=1/20$. Reversing the fitted sign swaps the drifts.

| Quantity | Lower bound | Upper bound |
|---|---:|---:|
| $\Delta_{\rm crit}$ | 0.1006794264264169 | 0.1006794264264170 |
| $g_+$ | -0.01027436955742346 | -0.01027436955742345 |
| $g_-$ | -0.03054762496283168 | -0.03054762496283167 |

For the uncapped two-barrier `TwoStageExceptionSolver-v1`, the [amendment's square-root supermartingale bound](PHASE1_STUDY1_PREREGISTRATION_AMENDMENT_V1_1.md) gives probability at most $(\sqrt{1/8192}+\sqrt{1/128})^{32}<10^{-32}$ of completing all 32 weak sites. Positive probability of infinite sampling implies **infinite expected risk**. All 1,024 affected roots record `status="analytically_nonterminating"` and `analytical_expected_risk="inf"` for frozen `v1`. The other 11 arms ran normally.

For `TwoStageGapTilt`, the truth-oriented log drift $\ell\Delta_j$ is strictly positive at every positive true gap, giving almost sure termination and a finite expected stopping time. The empirical **mean scaled risks** were **1,340.65** on `P5-113` (clean) and **1,464.26** on `P5-115` (one flip). The preregistration withdraws exact-gap error guarantees for these cells.

---

## 2. Primary Preregistered Contrasts (`C1–C4`, Panel A `x = M^3`, `M = 64, 128`)

We averaged clean (`flips=0`) and one-flip (`flips=1`) risks equally over 2,048 roots per stratum. Negative paired differences favor `TwoStageGapTilt`. The two-sided Bonferroni 98.75% intervals use 20,000 stratified paired bootstrap replicates (`P5-S1-bootstrap-v1`). The last two columns add the Clopper–Pearson (CP) tail adjustment at single-coordinate and full-vector loss scales.

| ID | $M$ | Comparator | Clean Diff | 1-Flip Diff | Equal-Weight Mean | Paired 98.75% CI | Exact-Tilt minus Empirical Comp (98.75% CI) | Empirical Upper + $x/M$ CP Tail | Empirical Upper + $x$ CP Tail |
|---|---:|---|---:|---:|---:|---|---|---:|---:|
| **C1** | 64 | `PooledPlusLocalOverride` | -10.804 | -38.861 | **-24.832** | **[-47.809, -2.967]** | **-22.035 [-45.971, -0.515]** | +16.443 | +1,239.33 |
| **C2** | 64 | `ContextualRS` | -147.271 | -131.170 | **-139.220** | **[-152.615, -125.949]** | **-136.423 [-146.855, -127.918]** | **-106.538** | +1,116.35 |
| **C3** | 128 | `PooledPlusLocalOverride` | -14.006 | -204.730 | **-109.368** | **[-177.616, -45.324]** | **-124.652 [-201.100, -52.480]** | +31.078 | +9,734.18 |
| **C4** | 128 | `ContextualRS` | -279.655 | -256.024 | **-267.840** | **[-307.949, -224.045]** | **-283.124 [-311.142, -263.000]** | **-147.642** | +9,555.46 |

**0/4 primary contrasts passed the complete preregistered full-vector robustness gate.**

> All four prespecified large-exposure comparisons favored TwoStageGapTilt in their estimated mean risks and nominal multiplicity-adjusted bootstrap intervals. Analytical evaluation of Tilt produced consistent directional evidence against the frozen development-selected comparators. However, none passed the prespecified full-vector rare-loss sensitivity analysis.

[Section 6 of the preregistration](PHASE1_STUDY1_PREREGISTRATION.md) and [Amendment v1.1](PHASE1_STUDY1_PREREGISTRATION_AMENDMENT_V1_1.md) require both a negative adjusted bootstrap upper endpoint and preservation of that sign under the full-vector check. The latter endpoints are all positive. C1 and C3 also fail the single-coordinate check. The exact Wald calculation integrates rare Tilt exits and fit failures under the binary law, leaving comparator uncertainty (C1 upper endpoint $-0.515$). It cannot replace the registered check. Failure of this conservative sensitivity leaves the empirical ordering unresolved and supplies no evidence of reversal.

---

## 3. Panel A Anchors, Factorized Ablation & Small-$M$ Reversals

The table gives equal-weight clean and one-flip mean risks at $x=M^3$ over 2,048 roots per stratum. Parentheses show analytical risks for `v1`, Tilt and the local minimax benchmark.

| Method | $M=16$ | $M=32$ | $M=64$ | $M=128$ |
|---|---:|---:|---:|---:|
| **`TwoStageGapTilt`** | 56.190 *(55.769 exact)* | 101.729 *(102.293 exact)* | **195.950** *(198.747 exact)* | **434.961** *(419.677 exact)* |
| `V1LevelsExponential` | 61.102 | 115.215 | 217.137 | 481.979 |
| `TiltLevelsLinear` | 139.403 | 300.055 | 662.059 | 1,471.833 |
| `TwoStageExceptionSolver-v1` | 137.349 *(137.294 exact)* | 297.298 *(296.761 exact)* | 658.643 *(658.318 exact)* | 1,467.687 *(1,465.883 exact)* |
| `DirectBinaryMinimax` ($V_{\mathrm{loc}}$) | 57.063 *(57.114 exact)* | 133.349 *(136.265 exact)* | 314.624 *(316.557 exact)* | 757.149 *(720.931 exact)* |
| `PooledPlusLocalOverride` | **32.098** | **73.269** | 220.782 | 544.329 |
| `ContextualRS` (per-block EVSI) | 40.013 | 114.250 | 335.170 | 702.801 |
| `TunedCUSUM` | 149.760 | 379.845 | 1,217.575 | 4,780.672 |
| `CleanOnly` / `FitOnly` | 145.515 / 149.760 | 532.800 / 535.680 | 2,072.960 / 2,074.600 | 8,221.120 / 8,222.080 |

**Factorized ablation.** At $M=128$, switching from linear betting to exponential tilting at the original levels lowers mean risk from 1,467.687 to 481.979. That accounts for **95.45%** of the total reduction to 434.961. The subsequent level change accounts for the remaining **4.55%**, or **9.76%** relative to 481.979. The level change reduces false changes from 22 to 0 at $M=64$ and from 13 to 1 at $M=128$, leaving misses unchanged at 14 and 10. Changing levels alone on linear betting slightly worsens mean risk at every size.

**Local minimax comparison.** At $M=32,64,128$, exact equal-weight binary Tilt risks are 24.9%, 37.2% and 41.8% below $V_{\rm loc}$. The reductions for the higher-risk **one-flip** stratum are **19.5%, 31.6% and 37.6%**. These model averages over prototype orientations are distinct from the uniform worst-case separation proved in [Theorem 1B](theory_proofs_v1.md). Its upper bounds 119.059, 232.928 and 479.168 are strictly below 136.265, 316.557 and 720.931. Frozen `v1` has more than twice the local minimax risk on the equal-weight binary model at all four sizes.

**Small sizes and low exposure.** At $M=16$ the registered Tilt one-flip risk (60.197) exceeds $V_{\rm loc}$ (57.114). The development-selected pooled comparator wins at $M=16$ and $32$ and beats Tilt in 31 of the 48 Panel A cells, with seven losses and ten ties.

### Post-evaluation analytical pooled-grid sensitivity

The registered grid contains `PooledPlusLocalOverride(fit_frac=1, upper_mult=2, lower_mult=0.5, skip_override=False)`. This candidate uses the full fit and reuses local scores. The [finite summation](theory_proofs_v1.md#post-evaluation-analytical-sensitivity-to-the-pooled-grid) integrates the joint distribution of site visits, truth-aligned votes and other prototype votes. The last column retains the observed mean for the frozen development selection. All other risk columns are binary-model calculations at $x=M^3$.

| $M$ | Fixed pooled clean | Fixed pooled one flip | Fixed pooled equal-weight | Tilt equal-weight | Frozen tuned pooled empirical |
|---:|---:|---:|---:|---:|---:|
| 16 | 29.541 | 42.979 | **36.260** | 55.769 | 32.098 |
| 32 | 59.092 | 89.311 | **74.202** | 102.293 | 73.269 |
| 64 | 140.862 | 194.242 | **167.552** | 198.747 | 220.782 |
| 128 | 307.208 | 440.592 | **373.900** | 419.677 | 544.329 |

The fixed candidate beats Tilt in **all eight conditional comparisons**, with equal-weight risks 15.7% and 10.9% lower at the two large anchors. C1–C4 remain unchanged and compare against the specified selection procedure using 64 development roots per stratum. They cannot establish superiority over the pooled family. Reusing fit evidence does not inherit Tilt's conditional-on-fit false-change guarantee.

### Post-evaluation shortened-fit existence corollary

At $M=16$, $x=4096$ and $r=1$, shorten the fit from 544 to 272 blocks and retain fresh inspection with integer barriers 9 and 21. Counting prototype ties against the truth gives worst-orientation risks **40.536066** (clean) and **49.584535** (one flip), both below **$V_{\rm loc}=57.113820$**. Conditional false-change probability remains bounded by $16(2/3)^{21}<0.05$. The [corollary](theory_proofs_v1.md) integrates fit error directly, giving up the original conservative fit-failure bound. This resolves the existence question for opposite prototypes while preserving the registered $M=16$ reversal.

---

## 4. Panels B–G Summary & Honest Scope Limits

### Panel B · Walsh multi-prototype libraries (36 cells)

Tilt improves on `v1` in 12 cells and ties in 24. It loses to `PooledPlusLocalOverride`, `ContextualRS` and `DirectBinaryMinimax` in **all 36 cells**. The Hoeffding fit scales as $O(\eta^{-2}\log((K-1)(1+x)))$. At `walsh32` and $y=1$, 35,284 blocks cost approximately 1,411 scaled units. This measures the **observed cost of conservative nonadaptive fitting under the tested geometries**.

### Panel C · Paired correlation, amplitude and heteroscedasticity (20 cells)

Tilt beats `v1` and `DirectBinaryMinimax` in all 20 cells and `ContextualRS` in 15. `PooledPlusLocalOverride` beats Tilt in all 20 cells. Each paired block counts as two physical observations.

### Panel D · Boundary forks and misspecification (12 cells)

- Around $y=1$ (63/64, 1, 65/64), forced inspection adds 25.3 to 26.6 on clean worlds and saves 5.1 to 11.5 on one-flip worlds. The proof policy changes at $y=1$. The measured effects depend on the world.
- With declared $r=1$, Tilt beats `v1` at eight flips (304.8 vs 381.5 and 425.4 vs 721.0). The ordering reverses at 32 flips (912.7 vs 624.5 and 1,219.6 vs 919.1). `DirectBinaryMinimax` beats Tilt on all four cells.
- In the unequal-gap cells, `v1` has infinite expected risk. Tilt records 499 and 561 coordinate mistakes across 512 roots **per cell** on `P5-113` and `P5-115`, respectively. Conditional on a correct fit in **`P5-113`**, the weak-site truth-oriented barriers $+12,-31$ give wrong-change probability $e=((19/21)^{31}-(19/21)^{43})/(1-(19/21)^{43})\approx0.0318434$. Among 32 independent weak sites the probability of at least one false change is $1-(1-e)^{32}\approx0.64497$, or **64.50%**. This post-evaluation calibration illustrates why finite termination alone cannot justify exact-gap Tilt for Study 2.
- On the near-geometry cells (`P5-114`, `P5-116`), both methods decline sampling (31.25 and 95.88).

### Panel E · Compulsory vector certification (12 cells, 12,288 roots)

The menu policy selects joint draws at $p=1.5$ and single draws at $p\in\{32,48\}$. At the latter prices and $\delta=10^{-8}$, its cost is 1.19 times the certified LP lower bound. Each entry below counts vector errors among 1,024 roots.

| Price | $\delta=0.05$ | $\delta=0.005$ | $\delta=10^{-4}$ | $\delta=10^{-8}$ |
|---:|---:|---:|---:|---:|
| 1.5 | 50/1024 | 5/1024 | 0/1024 | 0/1024 |
| 32 | 50/1024 | 5/1024 | 0/1024 | 0/1024 |
| 48 | **60/1024** | **2/1024** | 0/1024 | 0/1024 |

With zero errors the 95% upper endpoint is about 0.0036. These samples cannot validate the two smallest targets.

### Panel F · Paid group presence diagnostics (18 cells, 9,216 roots)

**Scalar Tilt uses fewer blocks and has lower risk than either group localizer.** It uses 5,236.3 blocks at risk 226.23 without a group-presence oracle. **Random and covariate partitions tie.** Both `RandomPartitionLocalizer` and `CovariateGuardLocalizer` use 7,867.7 blocks at risk 314.71. Uniform random flip masks provide no positive evidence for covariate localization.

On the matched `v1` engine, `CovariateGuardLocalizer` reduces mean paid blocks by 58.5% relative to scalar `v1` (18,938.7) and 56.1% relative to `SingletonPresenceSweep` (17,908.8). It records zero accepted mistakes, zero cap breaches and 512 outside detections.

### Panel G · Lifetime FWER implementation screen (4 cells, 32,768 roots)

The **analytical FWER target remains 5%**. All four checks passed the preregistered **6% empirical implementation screen** on the one-sided Clopper–Pearson upper endpoint (tail $0.05/4$ per cell).

| Check | Rejections | Rate | CP upper endpoint |
|---|---:|---:|---:|
| `fair` | 167/8192 | 0.02039 | 0.02417 |
| `child` | 158/8192 | 0.01929 | 0.02298 |
| `select` | 321/8192 | 0.03918 | 0.04426 |
| `clip` | 0/8192 | 0.00000 | 0.000535 |

Exact enumeration gives $3/128$ for `fair`. The invalid uncorrected clip crossed on 8,192/8,192 roots and the conservative moment correction on 0/8,192. The exact-bias clip's maximum wealth $1.005^{256}\approx3.585<20$ precludes crossing, so its zero count is a consistency check with no power to detect a crossing.
