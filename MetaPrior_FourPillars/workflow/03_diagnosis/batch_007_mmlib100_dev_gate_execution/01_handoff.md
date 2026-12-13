# Paper 4 — Round 7 Handoff: Complete OR Theory Proofs + 150/150 `MMLIB100` Dev-Only Direct-Race Gate

- **Repository**: `https://github.com/erzhu419/KG_op` (branch `paper4/four-meta-priors`)
- **Evaluated Clean Commit**: `4ce12e63` (`git_dirty=false`, `290/290` tests PASS, independent `Codex read-only` audits `02_codex_audit.md` → `02b_codex_pass.md` → `02f_codex_pass.md` → `02_codex_sym_pass.md` all certified **`VERDICT: PASS (P0=0)`**)
- **Frozen Phase-0.5 Producer**: `src/metaprior_var/*` **100% byte-identical** to `0665d06e` (`source_digest: 320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972`)
- **Paper 1–3 Isolation**: 0% overlap, 0 imports from `SC-OLH-KG/`, `Bidirectional_Meta_Pruner/`, or `Paper3_Research_Program/`.
- **Confirmation Seal**: **100% INTACT.** All 78 held-out `MMLIB100` confirmation classes (`390` templates) remain strictly sealed (never evaluated, and physically excluded from cluster upload: `remote_mm_files == 150` dev-only!).

---

## 1. Track A — Complete *Operations Research* Proofs (`docs/theory_proofs_v1.md`)

All 7 sections (`679` lines) + numerical verification module (`src/metaprior_mmlib/theory_ext.py`) + `54` deterministic proof tests (`tests/test_theory_proofs.py`) were independently audited in strict `read-only` mode by `Codex gpt-6.3-astra @ ultra` with **`0 P0 / 0 P1`** mathematical errors (all P2 qualifications & numerical edge cases also resolved):

1. **Theorems 1 & 1B (Weak-Signal Known vs. Unknown-Scale Allocation)**:
   - Explicit $L^2$ fourth-derivative envelope, exact scaled-Dirichlet likelihood ratio (citing Chow 2022), exact closed-form rational polynomial reduction for $4 F_{\mathrm{inv}} / B^2$, complete compact-interval localization proving global optimality $r^\star_{\mathrm{inv}}/\sqrt{B} \to \sqrt{2/3}$ vs $r^\star_{\mathrm{known}}/\sqrt{B} \to \sqrt{2}$, divisibility-qualified integer corollary, and fixed balanced-column aliasing proof $T^3(T+1)(1-\rho^2)/[(T+2)(T+3)]$ restricted explicitly to scale-invariant observations.
2. **Theorem 1C (Competing Fixed-Signal Regime — Non-Commuting Limits)**:
   - Complete proof of $-\frac{\log P_e}{MB} \to g_b(r) = \frac{1}{r}\log\frac{2}{1+\cosh(b)^{-(r-1)/2}}$ for both known-scale and invariant MAP decoders: unitary $L^2(\mathbb{R}_+)$ Cauchy-Schwarz upper bound $\rho(z) \le A_0$, Tonelli conditional total integral $\ge 2e^{-1/8}/\sqrt{T}$, sign-mixture factor $2$, universal lower-bound 2nd moment $\le 8(A_0^{-1}-1)$, **sharper sharp multi-hypothesis averaging factor $(D-1)/D$** (with shared-atom sharpness example), strict unimodality via $N'(x) = (x+k)f''(x) < 0$, interval-arithmetic brackets (`16.1667` at $b=0.25$, `10.2566` at $b=0.40$; 100+ digit dynamic `Decimal` tie-breaker verified at `b=1.4462429780959922` and `b=6e-50`), and formal non-commutativity proof on the **same** pairwise-affinity criterion $r_{\mathcal{A}}(B, b)$.
3. **Lemma 4 (Non-Gaussian Centered Moment-Score Allocation Bridge)**:
   - Exact finite-$n$ $A_n = 1 - 2/n + 2/n^2$ and $D_n = 1 - 2/n + 3/n^2 + \gamma(2/n^2 - 3/n^3)$, uniform boundedness of $\gamma$ from finite eighth moment via Hölder, positivity $D_n - A_n^2 \ge q(2 - 9q + 12q^2) > 0$, compact-interval localization proving $r^\star_{\mathrm{moment}} \sim \sqrt{4B/[3(\kappa-1)]}$ (recovering $\sqrt{2B/3}$ at $\kappa=3$).
4. **Proposition 1 + Non-Gaussian Kurtosis & Decision-Boundary Theorem**:
   - Strict negative bias $c_t < 0$ for all $t>0$ via conditional posterior score and strict Jensen; global Lambert-W derivative boundedness $W^{(j)}(x) = e^{-jW} P_j(W)/(1+W)^{2j-1}$ avoiding illegal series-expectation interchange; one-sided implicit-root remainder bound giving $c_t = -\frac{t}{2} + \frac{a+1}{2}t^2 - \frac{(a+1)(3a+11)}{6}t^3 + O(t^4)$; exact joint-Hessian square-completion proving double-order skew cancellation to $+\frac{a+1}{6}t^3 + O(t^4)$; non-Gaussian kurtosis restoration $c_{\mathrm{corr}} = -\frac{r-1}{2r}(\kappa-3)t + O(t^2)$ & $\operatorname{Cov}(\bar Y, S^2) = \mu_3/r$; exact pathwise location-cancellation ($\hat q' e^{(\hat g+c)/2} = \hat q e^{\hat g/2}$); and stronger two-world Day-1 oracle-moment CVaR impossibility ($T_A$ vs $T_B$: CVaR `101` vs `104.2589`).
5. **Theorem 2 & Proposition 2 (Sign-Reversal Lower Bound & Archive Acquisition Break-Even Economics)**:
   - Complete adaptive-policy Theorem 2 proof & rank-1 floor $(q_{\mathrm{pair}}-1)b^2$.
   - Formal **Proposition 2**: exact common-budget reuse thresholds $m_\le, m_<, H^\star(m)$ with ties intact, explicit closed-form two-action Gaussian screening frontier $D_2(C) = \Delta\Phi(-\sqrt{C}\Delta/(2s_0))$, ex-ante leftover-call weighting, and **Delayed-Menu Access** economic payback condition ($H G \ge p A_{\mathrm{off}}$).
6. **14-Row Prior-Art Differentiation Matrix**: Covers Breslow & Lin (1995), Katsevich (2023), Chow (2022), Wang & Chen (2016), Binois et al. (2019), Hong/Fan/Luo (2021), Goh & Hall (2013), Bertsimas/Natarajan/Teo (2006/2002), Peng & Chen (2026), two-step ES regression (Barendse / He-Tan-Zhou / Patton-Ziegel-Chen / Dimitriadis-Bayer), plus heteroscedasticity discrimination (`JRSS-B` 2023), GP-OCBA (`EJOR` 2024), CVaR kriging (`TOP` 2025), and CVaR best-arm selection (`JRFM` 2022).

---

## 2. Official `MMLIB100 v2.1` Structural Audit — Caught & Resolved 26 Cross-Split DAG Collisions Before Outcomes!

Following `Paper4_Phase05_Decision.md` §3.1, we downloaded and authenticated all 540 `.mm` files from Mario Vanhoucke's official `v2.1` release (`MMLIB_v2_1.zip` SHA-256 `4f6f5318...`, inner `MMLIB100.zip` SHA-256 `d2fb5f03...`; `J1001_1.mm` reproduced exact `(325,294), (227,249), (223,156)` vs `(172,145)`).

- **Structural Discovery**: While all 540 files and resource tables are unique (`0` duplicates), **76 exact/WL-isomorphic precedence DAGs are shared across generator classes** (`459` unique DAGs across `540` templates; classes form `33` DAG-connected components strictly inside the three `I2` strata `1..36`, `37..72`, `73..108`). Under the preliminary unauthenticated 24/84 class split, **26 exact precedence DAGs crossed the dev/confirm boundary**.
- **Pre-Outcome Resolution (`data/mmlib100_manifest.json`, v2)**: Regrouped by DAG-connected components BEFORE any outcomes — **30 Dev classes (`150` templates, `8` DAG components; `[18, 6, 6]` across the 3 `I2` strata, containing Class 1's entire component)** vs **78 Confirmation classes (`390` templates, `25` DAG components; `[18, 30, 30]`)** with **0 cross-split files, 0 cross-split resource tables, 0 cross-split exact/WL DAGs, and 0 cross-split classes**.

---

## 3. Complete `150/150` `full_45cell` `MMLIB100` Dev-Only Direct-Race Gate Ledger (Unvarnished Truth)

Executed on homogeneous `Intel(R) Xeon(R) Platinum 9242 @ 2.30GHz` compute nodes (`node001, node002, node003, node005`), single-thread per worker (`OMP/MKL/OpenBLAS=1`), compiled C99 event scheduler (`-ffp-contract=off`, verified to `<1e-12` against pure Python across all 150 dev templates), independent `dev_penalty_tune` (`1,612,800` calls; locked `mean=1, quantile=1, es=10`), independent `dev_timing_calibration` (`1,350` warmed end-to-end runs with fresh primary-specific setup inside the clock → locked `p95` cap **`14,879 ms`**), independent `oracle_selection_panel` (`4,096` scenarios), and two independent `4,096`-scenario truth panels (`A, B`) with conservative split-panel CVaR evaluation normalized by $D_i$.

- **Gate Eligibility**: `joint_gate_eligible = True` (`150/150` templates, `30/30` classes, `8/8` DAG components, `ineligibility_reasons = []`, `git_dirty = False`).
- **Joint Gate Outcome**: **`FAIL` (`0/17` conditions passed; `joint_gate_passed = False`; `confirmation_release_ready = False`; `power_adequate_78class = False`; `power_adequate_25comp = False`)**.

### 3.1 Headline Policy Comparison (`150/150` Dev Templates, 30 Dev Classes, Normalized 95%-CVaR ↓)

| Policy | Paid Calls / Decision | Final CVaR ↓ | Unrefined CVaR | Ranking Gain | Class Δ (Primary − Rival) | 95% Student U | DAG-Component Δ | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TimedRace`** (14.879s locked cap) | **750,909** | **2.12153** | — | — | **+0.07514** | +0.08655 | +0.08201 | **0 / 1,350** |
| `OracleMomentDiagnostic` (separate panel) | 0 | 2.12194 | — | — | +0.08003 | — | +0.08447 | 0 |
| **`DirectAdaptiveRace`** (`64×32 + 8×256`) | 4,096 | **2.12432** | — | — | **+0.07764** | +0.08962 | +0.08084 | 0 |
| **`Race_Hinf`** (100% sunk / Delayed Menu!) | 2,304 avg | **2.12732** | — | — | **+0.07466** | — | +0.07910 | 0 |
| `DirectSAA` (`64×64`) | 4,096 | 2.12940 | — | — | +0.07255 | +0.08404 | +0.07839 | 0 |
| `QuantileRegression` (`3584+512`) | 4,096 | 2.13556 | 2.16168 | +0.02612 | +0.06630 | +0.07876 | +0.06331 | 0 |
| `DirectESRegression` (`3584+512`) | 4,096 | 2.14684 | 2.23020 | +0.08336 | +0.05505 | +0.06810 | +0.06170 | 0 |
| **`NominalSchedule`** (zero simulation!) | **0** | **2.16517** | — | — | **+0.03680** | +0.05586 | +0.05136 | 0 |
| `Depth_2_8` (best constant pair, $r_t=8$) | 4,096 | 2.18706 | 2.32745 | +0.14039 | +0.01479 | +0.02496 | +0.02088 | 0 |
| `GlobalCalibrated_Skew` | 4,096 | 2.19261 | 2.35702 | +0.16442 | +0.00884 | — | +0.00610 | 0 |
| `TimedPrimary` (14.879s locked cap) | 4,007.25 | 2.19617 | — | — | +0.00535 | — | +0.00299 | **235 / 1,350** |
| `FullBudgetCold` (`3584+512`) | 4,096 | 2.20061 | 2.35607 | +0.15547 | +0.00109 | +0.01143 | +0.01053 | 0 |
| **`Primary` (`GlobalWarmCold_Skew`)** | 4,096 | **2.20140** | 2.37926 | +0.17786 | 0.00000 | — | 0.00000 | 0 |
| `GlobalWarmCold_Raw` | 4,096 | 2.20406 | 2.38579 | +0.18173 | −0.00262 | — | +0.00002 | 0 |
| `IncrementalCold` (identical target sites) | 2,304 avg | 2.20437 | 2.38589 | +0.18152 | −0.00293 | +0.00008 | −0.00356 | 0 |
| `UnconditionalPool_Skew` | 4,096 | 2.23031 | 2.41944 | +0.18913 | −0.02845 | — | −0.02345 | 0 |
| `BalancedDesign` | 4,096 | 2.23595 | 2.47806 | +0.24211 | −0.03388 | — | −0.04019 | 0 |
| `PrecedenceCP` (zero simulation) | 0 | 2.24154 | — | — | −0.03937 | — | −0.02070 | 0 |
| `DiagRE_Gamma_Skew` | 4,096 | 2.25035 | 2.45802 | +0.20768 | −0.04838 | — | −0.04559 | 0 |

### 3.2 Advance-Menu Reuse Horizons ($H$) & Delayed-Menu Diagnostic (Empirical Verification of Proposition 2 Impossibility Regime!)

| Source Budget $B_s$ | Online Budget $B_t$ | $H=1$ Δ | $H=4$ Δ | $H=16$ Δ | $H=64$ Δ | $H=\infty$ / Delayed Menu Δ | Empirical Crossing $H$ |
|---:|---:|---:|---:|---:|---:|---:|---|
| 64 | 3,328 | +0.07158 | +0.07103 | +0.07147 | +0.07112 | **+0.07025** | None (`—`) |
| 128 | 2,560 | +0.07456 | +0.07423 | +0.07102 | +0.07206 | **+0.07372** | None (`—`) |
| 256 | 1,024 | +0.08677 | +0.08435 | +0.08170 | +0.08287 | **+0.08000** | None (`—`) |

Adverse regimes (Gates 15–16): Primary loses to `DirectAdaptiveRace` by **`+0.09937`** (`U = +0.12909`) in Regime 1 `(+0.45, 0.02)` and **`+0.06194`** (`U = +0.08187`) in Regime 2 `(-0.45, 0.075)`.

### 3.3 Four Causal Mechanisms Exposed by the `150/150` Diagnostics

1. **Extreme Native Sign Reversal & High-Dimensional Aliasing**: Across 6.20M feasible mode rectangles, **98.6%–99.96%** of estimable rectangles reverse sign across the 12 source regimes (`max_canonical_correlation = 1.0`, `effective_rank = 1,554` across `19,700` pair columns).
2. **Target Depth & Archive-Share Inversion**: Target depth $r_t=8$ (`2.1871–2.1900`) decisively outperforms $r_t=4$ (`2.1997–2.2031`) and $r_t=2$ (`2.2227–2.2254`), while varying source depth $r_s \in \{2..32\}$ at fixed $r_t=4$ shifts CVaR by `< 0.0034` (`KnownScale` vs `Primary` differs by `+0.00017`). Smaller archives systematically win (`64 - 256 = -0.01480`, `128 - 256 = -0.01185`).
3. **Location Cancellation Confirmed Empirically**: `GlobalWarmCold_Skew` (`2.20140`) vs `GlobalWarmCold_Raw` (`2.20406`) differs by only `-0.00262` (`DAG Δ = +0.00002`), directly illustrating Proposition 1's cross-fitted residual-multiplier cancellation.
4. **Pool-vs-Menu Dilution & Wall-Time Overhead (Proposition 2's $B_t \gg K$ Regime)**: Because $K=64$ while $B_t \in \{1024, 2560, 3328\}$ ($B_t / K = 16\text{--}52$), direct racing tests every action thoroughly (and C99 `TimedRace` executes `750,909` paths in the `14.88s` cap vs Primary's `5.38s` setup overhead and `235/1,350` timeouts!), whereas random pool surrogates waste ~97% of calls outside the 64-action menu (`FullBudgetCold` `2.20061` even loses to 0-call `NominalSchedule` `2.16517`). Note also that **both** `exp05b` ($K=200, C \ge 1568$) and `MMLIB100` ($K=64, B_t \ge 1024$) lived strictly in the $B_t \gtrsim K$ regime!

---

## 4. Three Specific Adjudication Questions for `6.3 Astra Pro (max)`

1. **Track A Proof Audit (`docs/theory_proofs_v1.md`)**: Please audit the completed 679-line proofs of **Theorems 1, 1B, 1C, Lemma 4, Proposition 1 (incl. non-Gaussian kurtosis, location cancellation, Day-1 tail reversal), Theorem 2, and Proposition 2 (Archive Acquisition Break-Even Economics)** directly from GitHub (`docs/theory_proofs_v1.md`). Are all proofs *Operations Research*-grade and gap-free, or are any specific mathematical refinements required?
2. **Closing `MMLIB100` Confirmation + Optional Study 3 (Positive Side of Proposition 2's Phase Diagram?)**:
   - We formally propose **keeping all 78 `MMLIB100` confirmation classes permanently sealed** and closing the paid-archive operational superiority claim per `Paper4_Phase05_Decision.md` §5.
   - **Key strategic question**: Right now, our empirical evidence demonstrates: (a) the two-regime allocation / scale-invariance phenomenon (`exp05a`, `exp05b`), (b) negative lattice falsification (`exp05c`), and (c) Proposition 2's **negative economic boundary** where $B_t \gtrsim K$ causes direct racing to crush transfer even at $H = \infty$ (`exp05b` & `MMLIB100`). To fully answer the paper's title ***"When Is a Simulation Archive Worth Acquiring?"*** for *Operations Research*, should we run **ONE compact, pre-registered Study 3 (Economic Phase-Diagram Experiment)** mapping BOTH sides of Proposition 2 — specifically testing large-menu / scarce-online-budget regimes ($K \gg B_t$, e.g., $K \in \{64, 256, 1024, 4096\}$ with tight $B_t \in \{32, 64, 128\}$ and reuse horizon $H \in \{1, 4, 16, 64, 256, \infty\}$ under both advance and delayed menu access, plus high-kurtosis $\kappa > 3$ checking Lemma 4's $\sqrt{4B/[3(\kappa-1)]}$!) — OR should we freeze the Code Stage right now with Phase 0.5 + MMLIB100 Dev Gate as our complete empirical package?
3. **Code-Stage Closure & Manuscript Readiness**: Confirm the exact remaining checklist (if any) to declare `code_stage_complete` and hand off Paper 4 to `paper-writing-relay` for *Operations Research* manuscript drafting.
