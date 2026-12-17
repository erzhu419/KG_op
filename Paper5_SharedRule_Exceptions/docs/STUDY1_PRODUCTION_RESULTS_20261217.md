# Paper 5 | Phase 1 (Study 1) Production Results & Honest Calibration Dossier

**Commit:** `1712dd6c00b45414da0c87d97a1f4be4673fbe2c` (`paper5/shared-rule-exceptions`, branched from Phase 0 freeze `2c12781512fbaa117dd7d416bd930e8d6141415d`)  
**Date:** 17 December 2026 · **Compute:** CPU-only on `node001–node005` (`scheduleurm`, 1 thread/worker) · **Live LLM spend:** `$0`  
**Audit status:** Tier-1 independent read-only Codex `gpt-6.3-astra @ ultra` audited (`P0 = 0`, `266/266` `-W error` tests, 0 numerical discrepancies across all 150 cells & 125,952 roots, 100% of raw NFS ledgers independently stream-verified; archival P1 closed via supplementary checksum manifest `docs/study1_report_checksums_1712dd6c.json`).

---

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

### Pre-Evaluation Protocol Amendment v1.1 (Proposition 3B — Analytical Non-Termination Cliff)
During the 150-cell 8-root dry preflight (before opening `P5-S1-eval-2c127815-v1`), `P5-113` and `P5-115` (Panel D `unequal`, where 32 of 64 coordinates have true binary gap $\Delta_j = 1/20 = 0.05$ under nominal $\Delta = 1/5 = 0.20$) uncovered a fundamental structural weakness of fixed-bet linear e-processes (`TwoStageExceptionSolver-v1`):
- **Proposition 3B:** For symmetric fixed-bet linear updates $E_t^\pm = \prod_{s=1}^t (1 \pm \Delta U_s)$, BOTH log-drifts $\mathbb{E}[\log(1\pm \Delta U)]$ are strictly negative whenever $|\mu| < \Delta_{\mathrm{crit}}(\Delta) := -\log(1-\Delta^2)/\log((1+\Delta)/(1-\Delta))$. At $\Delta = 1/5$, outward interval arithmetic certifies $\Delta_{\mathrm{crit}} \in [0.1006794264264169, 0.1006794264264170]$. At $\mu = 1/20$, $\mathbb{E}[\log(1+U/5)] \in [-0.01027437, -0.01027436] < 0$ and $\mathbb{E}[\log(1-U/5)] \in [-0.03054762, -0.03054762] < 0$, yielding probability $< 10^{-32}$ of completing all 32 weak coordinates and **infinite expected risk ($\mathbb{E}[R] = +\infty$)**.
- By contrast, additive exponential tilting (`TwoStageGapTilt`) has strictly positive drift $+\ell\mu > 0$ for every $\mu > 0$ and terminates almost surely with finite expected stopping time (`1,340.65` clean / `1,464.26` 1-flip on `P5-113`/`P5-115`, with exact-gap guarantees withdrawn as preregistered).
- Rather than silently truncating frozen `v1`, Amendment v1.1 recorded `v1` explicitly as `status="analytically_nonterminating"`, `analytical_expected_risk="inf"` on all 1,024 roots of `P5-113`/`P5-115`, while executing all 11 other arms normally.

---

## 2. Primary Preregistered Contrasts (`C1–C4`, Panel A `x = M^3`, `M = 64, 128`)

Equal-weight average of clean (`flips=0`) and one-flip (`flips=1`) risks (`2,048` roots/stratum); paired differences `TwoStageGapTilt - Comparator` (negative favors `TwoStageGapTilt`); **20,000 stratified paired bootstrap replicates** (`P5-S1-bootstrap-v1`); **Bonferroni two-sided 98.75% CIs**.

| ID | $M$ | Comparator | Clean Diff | 1-Flip Diff | Equal-Weight Mean | Paired 98.75% CI | Exact-Tilt minus Empirical Comp (98.75% CI) | Empirical Upper + $x/M$ CP Tail | Empirical Upper + $x$ CP Tail |
|---|---:|---|---:|---:|---:|---|---|---:|---:|
| **C1** | 64 | `PooledPlusLocalOverride` | -10.804 | -38.861 | **-24.832** | **[-47.809, -2.967]** | **-22.035 [-45.971, -0.515]** | +16.443 | +1,239.33 |
| **C2** | 64 | `ContextualRS` | -147.271 | -131.170 | **-139.220** | **[-152.615, -125.949]** | **-136.423 [-146.855, -127.918]** | **-106.538** | +1,116.35 |
| **C3** | 128 | `PooledPlusLocalOverride` | -14.006 | -204.730 | **-109.368** | **[-177.616, -45.324]** | **-124.652 [-201.100, -52.480]** | +31.078 | +9,734.18 |
| **C4** | 128 | `ContextualRS` | -279.655 | -256.024 | **-267.840** | **[-307.949, -224.045]** | **-283.124 [-311.142, -263.000]** | **-147.642** | +9,555.46 |

**Defensible vs. Non-Defensible Claims (Strict Honesty Calibration):**
- **Supported (Model-Qualified Large-Anchor Advantage):** On the preregistered binary opposite-prototype anchors at $x=M^3$, $M\in\{64,128\}$, `TwoStageGapTilt` achieves strictly lower equal-weight mean risk than both dev-tuned comparators (`PooledPlusLocalOverride`, `ContextualRS`), with all four Bonferroni 98.75% paired bootstrap intervals AND all four exact-Wald Tilt vs. empirical comparator 98.75% intervals strictly below zero (`exact_tilt` already integrates all rare Tilt exits/fit failures analytically; any unseen comparator errors only shift `Tilt - Comparator` further negative). Note `C1`'s exact-Tilt upper endpoint is tight (`-0.515`).
- **Explicitly Disclosed Limitation:** All four purely empirical full-vector worst-case tail checks (`+ CP_excess * x`) fail (`+1,239` to `+9,734`), and `C1`/`C3` also fail at single-coordinate scale (`+16.44`, `+31.08`), directly illustrating why finite Monte Carlo (`2,048` roots) cannot certify rare events of magnitude $x = M^3$ without analytical exactness. We will NOT make an unqualified claim of purely empirical tail-robust superiority.

---

## 3. Panel A Anchors, Factorized Ablation & Small-$M$ Reversals

Equal-weight clean/one-flip mean risks at $x = M^3$ (`2,048` roots/stratum; exact analytical predictions in parentheses for `v1` and `Tilt`):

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

**Key Mechanisms & Negative Calibrations:**
1. **Factorized Mechanism Separation:** Switching linear betting (`v1`) to exponential gap-tilting (`V1LevelsExponential`) accounts for **~90% of the risk reduction** (`1,467.69 -> 481.98` at $M=128$). Adding asymmetric tilt levels (`TwoStageGapTilt`) trims an additional **~10%** (`481.98 -> 434.96`), reducing false changes from `22 -> 0` ($M=64$) and `13 -> 1` ($M=128$) while keeping misses unchanged (`14`, `10`). Changing levels alone on linear betting (`TiltLevelsLinear`) slightly worsens risk at every $M$.
2. **Exact Separation vs. Local Minimax:** At $M=32, 64, 128$, `TwoStageGapTilt` strictly breaks the exact local minimax barrier $V_{\mathrm{loc}}$ (cutting risk by 24%, 38%, and 43%), whereas frozen `v1` loses to $V_{\mathrm{loc}}$ at all four sizes (`> 2×` worse) — confirming the Phase 0 negative calibration.
3. **Honest Small-$M$ & Low-Exposure Reversals:** At $M=16$, exact `TwoStageGapTilt` 1-flip risk (`60.197`) strictly exceeds $V_{\mathrm{loc}}$ (`57.114`). `PooledPlusLocalOverride` wins at $M=16$ (`32.10`) and $M=32$ (`73.27`), and beats `Tilt` in 31 of 48 total Panel A cells (losing 7, tying 10) because lower-exposure regimes reward smaller adaptive fit fractions over worst-case union-bound fits.

---

## 4. Panels B–G Summary & Honest Scope Limits

- **Panel B (Walsh Multi-Prototype Libraries, 36 cells — Critical Negative Result):** `TwoStageGapTilt` improves over `v1` in 12/36 cells (ties 24) but loses to `PooledPlusLocalOverride`, `ContextualRS`, and `DirectBinaryMinimax` in **all 36/36 cells** because conservative non-adaptive Hoeffding fitting scales as $O(\eta^{-2}\log((K-1)(1+x)))$ (e.g., `35,284` blocks / risk `1,411` at `walsh32`, $y=1$). This empirically quantifies the exact **geometric price of weak library separation $\eta$**.
- **Panel C (Paired CRN Correlation, Amplitude & Heteroscedasticity, 20 cells):** `TwoStageGapTilt` beats `v1` and `DirectBinaryMinimax` in 20/20 cells and `ContextualRS` in 15/20 cells, while `PooledPlusLocalOverride` beats `Tilt` in 20/20 cells. Every paired block is transparently accounted as 2 physical observations.
- **Panel D (Boundary Forks & Misspecification, 12 cells):**
  - Auxiliary boundary forks around $y=1$ (`63/64, 1, 65/64`): forced inspection adds `+25.3` to `+26.6` on clean worlds and saves `-5.1` to `-11.5` on 1-flip worlds (confirming $y=1$ is the proof-policy boundary, not an empirical indifference cutoff).
  - Excess exceptions (`8` and `32` vs. declared $r=1$): `Tilt` still beats `v1` at 8 flips (`304.8` vs `381.5`; `425.4` vs `721.0`) but reverses at catastrophic 32 flips (`912.7` vs `624.5`; `1,219.6` vs `919.1`), while `DirectBinaryMinimax` beats `Tilt` on all 4 cells.
  - `unequal` (`P5-113`, `P5-115`): `v1` is analytically non-terminating (`inf`), while `Tilt` terminates (`1,340.65` / `1,464.26`, with exact-gap guarantees withdrawn and 499 / 561 mistakes across 512 roots).
  - `near` (`P5-114`, `P5-116`): both decline sampling cleanly (`31.25` / `95.88`).
- **Panel E (Compulsory Vector Certification, 12 cells, 12,288 roots):** Menu choice selects joint draws at $p=1.5$ and single draws at $p\in\{32,48\}$, reaching **`1.19×`** of the certified LP lower bound at $p\in\{32,48\}, \delta=10^{-8}$; empirical error rates match targets where testable (`50/1024` at $\delta=0.05$, `5/1024` at $\delta=0.005$, `0/1024` at $10^{-4}, 10^{-8}$ — with 95% upper `0.0036` disclosed as unable to validate $10^{-4}/10^{-8}$ by simulation).
- **Panel F (Paid Group Presence Diagnostics, 18 cells, 9,216 roots):** On the matched `v1` engine, `CovariateGuardLocalizer` cuts mean paid blocks by **58.5%** (`7,867.7` vs `18,938.7` scalar `v1`) and **56.1%** vs `SingletonPresenceSweep` (`17,908.8`), with `0` accepted mistakes, `0` cap breaches, and exact `512` outside detections. Under uniform random flip masks, `RandomPartitionLocalizer` matches `CovariateGuardLocalizer` identically (`7,867.7` blocks) — AND scalar `TwoStageGapTilt` achieves even fewer blocks (`5,236.3`, risk `226.23` vs `314.71`) without any group-presence oracle!
- **Panel G (Lifetime FWER Verification, 4 cells, 32,768 roots — 4/4 PASS):**
  - `fair`: `167/8192 = 0.02039` (CP upper `0.02417 <= 0.06`, exact enum `3/128`) -> **PASS**
  - `child`: `158/8192 = 0.01929` (CP upper `0.02298 <= 0.06`) -> **PASS**
  - `select`: `321/8192 = 0.03918` (CP upper `0.04426 <= 0.06`) -> **PASS**
  - `clip`: `0/8192 = 0.00000` (CP upper `0.000535 <= 0.06`; invalid uncorrected clip crossed `8,192/8,192`, conservative moment correction `0/8,192`; honestly disclosing that exact-bias clip max wealth $1.005^{256} \approx 3.585 < 20$ gives consistency check rather than high power) -> **PASS**.
