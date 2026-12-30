# Neon Surgical Harness Contract — Build Isolated Study 2 (`v3`: `B1 + B2 + B3`) Package

Please respond strictly in **English**.

## 1. Mission & Absolute Hard Isolation Boundary
Build the complete, prospectively pre-registered **Study 2 (`v3`)** package strictly inside the isolated directory **`ArchiveSubspaceIS/study2/`** implementing every single one of the six Round 6 P0 amendments recorded in:
- `ArchiveSubspaceIS/workflow/03_diagnosis/batch_006_study2_v3_prospective_plan/attachments/ArchiveSubspaceIS_R6_prebuild.md`
- `ArchiveSubspaceIS/workflow/03_diagnosis/batch_006_study2_v3_prospective_plan/04_triage_decision.md`
- `ArchiveSubspaceIS/study2/manifests/protocol_manifest_study2_v3.json`

### STRICT FILE WHITELIST (ZERO DRIFT / ZERO TAMPERING)
- You MAY create/edit files **ONLY** under `ArchiveSubspaceIS/study2/`:
  - `ArchiveSubspaceIS/study2/src/study2_is/__init__.py`
  - `ArchiveSubspaceIS/study2/src/study2_is/adaptive_cv.py`
  - `ArchiveSubspaceIS/study2/src/study2_is/loao_v3.py`
  - `ArchiveSubspaceIS/study2/src/study2_is/domains.py`
  - `ArchiveSubspaceIS/study2/src/study2_is/angle_sweep.py`
  - `ArchiveSubspaceIS/study2/src/study2_is/scoring_v3.py`
  - `ArchiveSubspaceIS/study2/scripts/run_study2_prospective.py`
  - `ArchiveSubspaceIS/study2/tests/test_study2_v3.py`
- **STRICTLY FORBIDDEN (MUST REMAIN 0 BYTES DIFF)**:
  - `ArchiveSubspaceIS/src/` (CRITICAL: Study 1 recursively hashes `ArchiveSubspaceIS/src/`, so NEVER create or modify ANY file under `ArchiveSubspaceIS/src/`!)
  - `ArchiveSubspaceIS/scripts/`, `ArchiveSubspaceIS/tests/`, `ArchiveSubspaceIS/workflow/`, `MetaPrior_FourPillars/`, and all Study 1 manifests/receipts.
  - **DO NOT** download `pglib_opf_case200_activ.m`, **DO NOT** access `pglib_opf_case300_ieee.m` or any Kenneth French returns, and **DO NOT** run live confirmation or large sweeps! Only run local deterministic unit tests (`python3 -m pytest ArchiveSubspaceIS/study2/tests/test_study2_v3.py -q`).

---

## 2. Exact Technical Specifications (All 6 Round 6 P0 Amendments)

### 2.1 Isolated Source Provenance (`study2_is/__init__.py`)
- Import frozen Study 1 / `v2.2` subroutines strictly read-only from `archive_subspace_is` (`subspace.py`, `gates_and_estimators.py`, `baselines.py`, `safety_certificates.py`) via `sys.path` or package import.
- Implement `study2_source_provenance()` hashing all `.py` files under `ArchiveSubspaceIS/study2/src/` and `ArchiveSubspaceIS/study2/scripts/`, plus recording the verified read-only digests of `v2.2` (`1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360`) and Study 1 (`ba6e4ccf1d2d2663f28964502cab05622fc3417438b71a7938732644e49d9480`) and asserting they match exact pinned values!

### 2.2 Adaptive Unbiased Cross-Fitted CV & Exact-Null Certification (`study2_is/adaptive_cv.py`)
- Implement exact two-fold cross-fitted adaptive-CV probability estimator on the $n_2 = B - n_0$ fresh integration draws (equal halves of size $\ell = n_2 // 2$):
  - Within training half $a$, let $X = W \mathbf{1}\{L > 0\}$ and $V = W - 1$. If $\alpha = 1$ or $\mathrm{Var}(V) \le 10^{-15}$, set slope $b_a = 0$. Otherwise compute ridge-stabilized slope $\hat\beta_{\mathrm{OLS}} = \mathrm{Cov}(X, V) / (\mathrm{Var}(V) + 10^{-12})$ clipped strictly to $[0, \min(1.0, \bar X_a)]$, where $\bar X_a = \mathrm{mean}(X)$ on training half $a$.
  - Apply $b_a$ strictly to the disjoint evaluation half $b$: $\hat p_{\mathrm{cv}} = \frac{1}{2}[(\bar X_1 - b_2 \bar V_1) + (\bar X_2 - b_1 \bar V_2)]$. Do NOT clip the final estimate; keep unnormalized weights.
  - Also compute on the **exact same integration rows**: `p_raw`, `p_cv_old001` (clipped to `[0, 0.01]` for paired ablation), `p_cv_adaptive`, `cvar_99`, `cvar_upper`, `fold_slopes = (b_1, b_2)`, `zero_slope_count`, and full call ledger (`n_calls_used`, `n0`, `n2`, `abstained`, `alpha_eff`).
- Support `mc_full` offline bypass (`n0 = 0, n2 = B, alpha = 1.0`, `b = 0`) AND arbitrary offline $\alpha \in (0, 1]$ with unchanged frozen `focused_G_C_sqrt` pilot (`radius_mult = 1.45`, `pilot_radius_cap = 4.0`, `pilot_width = 0.35`, `h_min = (3, 4, 4)` for `B = (128, 256, 512)`, `n0 = (16, 24, 24)`).
- Implement `adaptive_cv_exact_null_certificate(p, B, n0, h_min, alpha)`:
  - Exact bound from Round 6 Theorem:
    $$v_{\max} = \frac{1}{\alpha} - 1, \quad \ell = \frac{B - n_0}{2}, \quad F(p, \ell, v_{\max}) = 1 + \frac{v_{\max}}{1-p}\left(1 + 2p + \frac{2(1 + v_{\max} - p)}{\ell}\right)$$
    $$a = \Pr(\mathrm{Bin}(n_0, p) \ge h_{\min}), \quad R_{\mathrm{cv}}^{\mathrm{upper}} = \frac{B}{B - n_0}[1 + a(F - 1)], \quad R_{\mathrm{raw}}^{\mathrm{upper}} = \frac{B}{B - n_0}\left[1 + a\frac{v_{\max}}{1-p}\right].$$
  - Verify mathematically that for `alpha >= 0.10`, `h = (3, 4, 4)`, `p <= 0.02`, `R_cv_upper < 1.209 < 1.25`.
- Implement `verify_stratified_exact_null_v3(...)` replacing both the estimator (with `adaptive_cv`) and the unsampled-stratum factor (with $F(p, \ell, v_{\max})$), verifying orthogonality `< 1e-12`, Clopper–Pearson abstention LCL95 $\ge 0.95$, common-noise invariance, and separate tests for offline bypass vs forced activation.

### 2.3 Archive LOAO (`B2`), Objective Routing (`B1`) & Strong Comparators (`study2_is/loao_v3.py`)
- Validate that the $M = 12$ archive tasks have disjoint base draw group IDs across tasks and intact antithetic pairs (`N = 4096` -> `2048` pairs) within each task.
- For each fold $t \in \{0, \dots, M-1\}$:
  - Fit strictly on `archive[-t]` using unchanged frozen `v2.2` fitters:
    - `R`: `M1_sample_weighted_delta(..., q0=0.05)` + `select_rank_wishart` -> $U_R^{(-t)}$, `fit_archive_modes(..., max_modes=6)`
    - `A`: `_tune_axis_rank(..., k_max=8)` + `fit_axis_aligned_subspace` -> $U_A^{(-t)}$, `fit_archive_modes(..., max_modes=6)`
    - Handle rank-0 / empty-modes explicitly as nominal ($\alpha = 1$, $W \equiv 1$).
  - Construct primary surrogate proposal **`q_sym_sqrt`**: pair masses $b_j^{\mathrm{sqrt}} \propto \sqrt{b_j}$, split 50/50 across $+\mu_j$ and $-\mu_j$, `comp_scale = 1.15`.
  - Split held-out task $t$'s $2{,}048$ independent antithetic pairs deterministically into two halves (`1,024` pairs each) and evaluate both directions (`1->2` and `2->1`):
    - **CVaR hinge**: estimate $\hat\eta_{0.99}$ on training half, set $g = (L - \hat\eta)_+, b = 0$ on evaluation half.
    - **Probability (`p_cv` and `p_raw`)**: on training half, estimate $\hat p_{\mathrm{tr}} = \mathrm{mean}(\mathbf{1}_E)$, $\widehat{\mathbb{E}}_P[(W-1)\mathbf{1}_E]$, and $\widehat{\mathbb{E}}_P[W] - 1$; if $\alpha = 1$ or denominator $\le 10^{-12}$, set $b = 0$, else $b = \mathrm{clip}(\widehat{\mathbb{E}}_P[(W-1)\mathbf{1}_E] / (\widehat{\mathbb{E}}_P[W] - 1),\, 0,\, \min(1.0, \hat p_{\mathrm{tr}}))$. On evaluation half set $h_i = \mathbf{1}\{L_i > 0\} - b$ (for `p_cv`) and $h_i = \mathbf{1}\{L_i > 0\}$ (for `p_raw`).
    - Exact independent-pair U-statistic on evaluation half ($G$ pairs, $2G$ rows): let $z_j$ be the average of $h_i$ within pair $j$, then
      $$D = \frac{(\sum_j z_j)^2 - \sum_j z_j^2}{G(G-1)}, \qquad N_Q = \overline{W h^2} - D, \qquad N_P = \overline{h^2} - D$$
      (using **individual row squares** for $\overline{W h^2}$ and $\overline{h^2}$, NEVER squared pair averages!).
    - Pool directions BEFORE dividing: $\widehat{R}_t = \frac{B}{B - n_0}\frac{N_{Q,12} + N_{Q,21}}{N_{P,12} + N_{P,21}}$.
    - Record pair-level contribution ESS $(\sum_j d_j)^2 / \sum_j d_j^2$ ($d_j = \sum_{i \in j} W_i h_i^2$), largest pair share, contributing pair count, and paired `(R - A)` score differences. Never trim or drop hard folds.
- **Deterministic failure & selection policy**:
  - Require finite positive pooled $N_P$ and finite nonnegative $N_Q$ on all 12/12 matched tasks. If unresolved on hinge comparison, default to `R` and set `selection_supported = False`.
  - Switch `R -> A` iff `all_12_valid` AND $\overline{R}_{\mathrm{cvar}}(A, 0.10; 256) \le 0.90 \cdot \overline{R}_{\mathrm{cvar}}(R, 0.10; 256)$ AND `A` beats `R` on $\ge 7/12$ tasks.
  - Refit full-archive `R` and `A` once on all 12 archive tasks with common preassigned seeds; ensure `v3_auto` reproduces the selected arm bit-for-bit on identical streams!
- **Objective routing (`B1`)** on selected basis $U^\star$ per budget $B \in \{128, 256, 512\}$:
  - `v3_decoupled`: for `CVaR_99` use `v3_auto` ($\alpha = 0.10$); for `p` use `mc_full` (zero pilot, score `(1, 1)`) unless $\overline{R}_{p,\mathrm{cv}}(U^\star, 0.10; B) < 1.0$ (with all 12 folds valid).
  - `v3_joint`: evaluate grid `{0.10, 0.25, 0.50, 0.75, "mc_full"}` where `"mc_full"` has exact score `(R_p_cv=1.0, R_hinge=1.0)` (zero pilot); among feasible finite candidates with $\overline{R}_{p,\mathrm{cv}} \le 1.15$, pick argmin $\overline{R}_{\mathrm{hinge}}$ (breaking exact ties toward larger $\alpha$, with `"mc_full"` as $\alpha = 1.0$).
- **Free Diagnostics (logged without changing primary decision)**:
  1. **64-vertex extreme-sign worst-case empirical second-moment envelope** (`u_j in {0.01, 0.99}` over up to 6 mode pairs + abstention);
  2. **Half-split signed surrogate sensitivity**;
  3. **Full-archive leverage geometry table** (`d, k, m, effective_count, eff_over_d, m_over_d, C_m, C_max, score_share`, matching `ArchiveSubspaceIS_R5_geometry.py`).
- **New Strong Comparators**:
  - `fixed_50_50_ra_mixture`: fixed 50/50 convex mixture of full-archive `R` and `A` symmetric-sqrt (or pilot-gated) proposals with **exact full-mixture density denominator** $\frac{1}{2}q_R(U_R^\top z) + \frac{1}{2}q_A(U_A^\top z)$ (compute exact full-space log-density ratio against $\mathcal{N}(0, I_d)$ via $\alpha \phi_d + \frac{1-\alpha}{2} q_R^{\text{full}} + \frac{1-\alpha}{2} q_A^{\text{full}}$ — note that on the orthogonal complement of each subspace the ratio factor is 1, so the exact ratio is $\alpha + \frac{1-\alpha}{2} \exp(\log r_R(U_R^\top z)) + \frac{1-\alpha}{2} \exp(\log r_A(U_A^\top z))$! Double-check that exact identity: $dQ/dP(z) = \alpha + \frac{1-\alpha}{2} \frac{q_R(U_R^\top z)}{\phi_k(U_R^\top z)} + \frac{1-\alpha}{2} \frac{q_A(U_A^\top z)}{\phi_m(U_A^\top z)}$! That is 100% exact in $\mathbb{R}^d$, strictly unbiased, and satisfies $\mathbb{E}_Q[W] = 1$ to `1e-15`!).
  - `coord_projected_ce_is`: coordinate-basis (`U_A`) projected CE using frozen `archive_projected_ce_is` mechanics on `U_A`.
  - `antithetic_mc` (antithetic pairs on $B$ calls) and `archive_only_policy_selection` (zero-target-call R&S arm selecting argmin archive-average `CVaR_99` policy).

### 2.4 Isolated Domains (`study2_is/domains.py`)
#### Domain 2A — Isolated PGLib-OPF Corrective DC-OPF (`case200_activ` live; `case57` rehearsal)
- Write a clean isolated MATPOWER `.m` parser (`load_study2_pglib_case(path, expected_sha256=None)`) supporting any valid MATPOWER case (`case57`, `case200_activ`), verifying SHA-256, graph connectivity, slack/ref bus, generator bounds, branch ratings, and computing exact MATPOWER `makeBdc` phase-shift flow offset `f_shift` (unit-tested against direct bus-angle flow equations to `< 1e-11 MW`!).
- **CRITICAL P0-4 FIX**: In `evaluate_policies(Z)`, **explicitly evaluate ALL 6 policies on EVERY scenario** (NEVER skip policies when policy 0 has zero loss!).
- **6 Distinct Regional Reserve & Penalty Policies**: Partition demand/generator buses deterministically into 3 geographic/spectral zones (from graph Laplacian Fiedler/k-means or deterministic bus-order terciles on the case topology), and define 6 economically meaningful reserve-reallocation portfolios (e.g., Baseline uniform reserve, Zone-1-heavy reserve, Zone-2-heavy reserve, Zone-3-heavy reserve, Balanced+tighter ramp reserve, High-reserve/high-carry portfolio) where each policy has a realistic carrying cost and genuinely redistributes ramp/reserve margins across zones (so policy 0 does NOT nest policies `1..5`, AND different daily load profiles favor different optimal policies!).
- **Solver & Fallback Accounting**: Unit-box rescaled HiGHS fallback chain (`tol = 1e-8` on primary/scaled attempts, explicit `1e-6` final dual-simplex attempt if needed), returning structured fallback counts & max original-unit feasibility residuals, failing closed (`RuntimeError`) on any unresolved classification!
- **Disjoint Calibration Bank & Monotone Bisection**:
  - Generate `8` calibration days (strictly disjoint seeds/day-profiles from the `12` LOAO archive days and target days) with `1,024` shared nominal shocks per day.
  - Bisect `rel_sigma` on those IDENTICAL calibration shocks (keeping dispatch fixed per day, affine load $d_0 + \sigma \Delta$, no shock redraw!) to find the smallest bracketed $\sigma$ achieving pooled equal-day empirical rate $\ge$ lower band endpoint (`0.015` for `2A-Rare`, `0.25` for `2A-Common`), and assert it lands inside `[0.015, 0.035]` / `[0.25, 0.35]` (recording calibration rates, policy winner diversity across calibration days, and calibration 2% loss tolerance scale!).
- **Topology-Only N-2 Outage Shift**: Deterministically select two non-bridge high-connectivity branches purely from the case graph topology.

#### Domain 2B — `Supply-120-NL` (`d = 120`, Convex Piecewise-Linear Epigraph Recourse LP)
- Completely distinct from dev `Supply-80`: `2 coasts × 6 regions × 10 correlated nodes = 120` dimensions (`4` suppliers, `3` hubs, `3` markets/corridors per region).
- **Dense Oblique Factor Covariance**: Coastal weather (`2` factors) + regional storm (`12` factors) + cross-regional commodity-corridor factors (`6` factors spanning regions) + port/facility local shocks, normalized to unit diagonal correlation matrix + Cholesky factor `L_120`, producing genuinely delocalized oblique risk geometry (`effective_count / d` large!).
- **Genuine Convex Piecewise-Linear Epigraph Recourse LP**:
  - Each of the 6 active-coast regions has regional flow deficit $u_r = \max(0, \text{demand}_r - \text{min\_cut\_capacity}_r)$ (from 4 suppliers, 3 hubs, and regional bypasses).
  - Total coast-wide shortfall $U_{\mathrm{tot}} = \sum_{r=1}^6 u_r$ is served by a shared **3-tier convex piecewise-linear emergency expediting epigraph LP**:
    $$\min_{e_1, e_2, e_3 \ge 0} \; c_1 e_1 + c_2 e_2 + c_3 e_3 \quad \text{s.t.} \; e_1 + e_2 + e_3 \ge U_{\mathrm{tot}}, \; e_1 \le K_1, \; e_2 \le K_2$$
    with strictly increasing slopes $0 < c_1 < c_2 < c_3$ (complete recourse since $e_3$ is uncapped!) PLUS per-region convex piecewise-linear overtime penalties on $u_r$!
  - Because $c_1 < c_2 < c_3$, this epigraph LP has an **exact closed-form vectorized water-filling solution** (super fast: microseconds per draw!), AND we MUST include a unit test in `test_study2_v3.py` verifying that the vectorized solver matches an explicit `scipy.optimize.linprog(method="highs")` LP formulation to `< 1e-11` across random draws!
  - **Genuine Zero-Loss Region**: $L(Z) = \max(C_{\mathrm{recourse}}(Z) - c_0, 0)$ where $c_0$ is calibrated on **8 disjoint calibration tasks** to hit `[0.015, 0.035]` positive-loss rate (fixed policy carrying premiums kept strictly outside the event `L > 0`!).
  - **6 Distinct Stocking / Expediting Policies** (varying supplier reserve, hub reserve, bypass capacity, and Tier-1/Tier-2 expedite pool caps $K_1, K_2$ with realistic carrying costs, verified distinct winners across calibration tasks!), plus coast-reversal empirical shift (`coast 0 -> coast 1` with fixed archive) and exact-null controls (`p = 0.005, 0.01, 0.02`).

### 2.5 Exact Augmented Gaussian Information-Loss Rotation (`study2_is/angle_sweep.py`)
- Given frozen `U_R` and `U_A`, compute orthonormal $S \in \mathbb{R}^{120 \times r}$ spanning $\mathrm{span}(U_R \cup U_A)$ via SVD (`tol = 1e-10`).
- Implement exact map for $\theta \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ, 60^\circ, 75^\circ, 90^\circ\}$:
  - Set `rho = 1.0, sin_t = 0.0` exactly at `0°` and `rho = 0.0, sin_t = 1.0` exactly at `90°` (exact arithmetic endpoints!).
  - $X_\theta(Z, \xi) = (I - SS^\top)Z + S(\rho S^\top Z + \sin\theta\,\xi)$, where $\xi \sim \mathcal{N}(0, I_r)$ is independent nominal auxiliary noise paired across arms within each replay stream!
- Evaluate `32` independent base tasks across all 7 angles and 3 budgets `{128, 256, 512}`, sharing exact nominal reference truth at every angle.
- Compute task-clustered bootstrap inference (resampling the `32` base tasks, carrying all angles/budgets together!) for:
  - Pooled intermediate-angle (`15..75°`) AUC of frozen score `H / n0` at `B = 256` (replay 0 features, replays `1..R-1` CVaR-vs-MC labels, zero $\theta$ in predictor);
  - Equal-angle average **within-angle concordance** (averaging over positive–negative pairs within each intermediate angle, ties = 0.5, reporting `"inconclusive"` if any stratum has only 1 class — NEVER silently dropping strata!) and its one-sided 95% lower bound (`LCL95 > 0.50`);
  - Secondary comparators: binary `H >= h` balanced accuracy, angle-only baseline score, confusion counts, near-unit label sensitivity (`|vrf - 1| > 0.10`).

### 2.6 Scoring, Sharded Runner & Reservation Custody (`study2_is/scoring_v3.py`, `scripts/run_study2_prospective.py`)
- Implement full `S2-1..S2-5` scorecard strictly matching `study2/manifests/protocol_manifest_study2_v3.json`:
  - `S2-1`: Holm-adjusted bias consistency across all primary `(regime, route, budget)` groups, `0` RU violations, weight identity `< 1e-12` on every route/alpha branch (including `fixed_50_50_ra_mixture`!).
  - `S2-2`: Paired task/replay/reference-bank one-sided 95% LCLs on $V_{\mathrm{auto}}/V_R \ge 0.90$, $V_{\mathrm{auto}}/V_A \ge 0.90$, $V_{\mathrm{auto}} > 1.5$ in every regime (`2A_rare`, `2A_common`, `2B`); family-weighted `(1/4, 1/4, 1/2)` aggregate and descriptive rankings.
  - `S2-3`: `2A_common` LCL95s (`v3_decoupled_p >= 0.95`, `v3_joint_p_cv >= 0.80`, `v3_joint_cvar >= 3.00`); `2A_rare` & `2B` LCL95s (`v3_joint_p_cv >= 1.20`, `v3_joint_cvar >= 2.50`); log selected $\alpha^\star$, predicted vs realized risk, and MC fallback rates.
  - `S2-4`: Paired task-level 95% CI for `v3_auto - crude_mc` regret `< 0` on both decision panels (`2A_rare`, `2B`), plus predeclared calibration 2%-tolerance normalized differences vs all black-box comparators, exact & tol PCS, archive-only policy baseline, and policy-bank sensitivity CIs.
  - `S2-5`: Exact-null certification (`CP LCL95 >= 0.95`, analytic `< 1.25`, stratified `<= 1.25`, invariance), shift & `90°` endpoint (`UCL95 MSE ratio <= 1.25` for CVaR & joint prob across all 3 budgets), intermediate-angle pooled AUC `>= 0.80`, and within-angle equal-avg concordance `LCL95 > 0.50`.
- CLI supports `--mode {rehearsal,live}`, `--stage {prepare,shard,reduce}`, `--shard-index`, `--num-shards`, `--case-path`, `--out-dir`, `--manifest`.
- Isolated immutable live reservation file (`study2/manifests/.study2_v3_live_reservation.json`), atomic `fsync` writes, deterministic shard-count invariance, and explicit `rehearsal_eligible_for_live_unlock` flag!

---

## 3. Mandatory Verification (`test_study2_v3.py`)
Write fast, comprehensive unit tests covering EVERY required check:
1. Bit-exact preservation of frozen `v2.2` `source_code_sha` (`1b7fd67c...`) AND Study 1 `confirm_code_sha` (`ba6e4ccf...`).
2. Disjoint archive group IDs & antithetic pair preservation; exact U-statistic unbiasedness on synthetic data; zero-rank & empty-modes fallback.
3. Adaptive-CV conditional unbiasedness, weight-10 event in a 56-row half-fold, no-hit training half, $\alpha \in \{0.10, 1.0\}$, and exact-null certificate (`R_cv < 1.209` at $p \le 0.02, h=(3,4,4)$).
4. `fixed_50_50_ra_mixture` exact weight identity $\mathbb{E}_Q[W] = 1$ (analytical & Monte Carlo check).
5. Planted OPF shock on `case57` where policy 0 has **zero** blackout loss and another regional policy has **strictly positive** blackout loss — verifying `evaluate_policies` catches it (zero skipping bug!).
6. `Supply-120-NL` vectorized exact piecewise-linear epigraph LP matches explicit `scipy.optimize.linprog(method="highs")` to `< 1e-11` across random draws, with genuine zero-loss region & complete recourse.
7. Augmented Gaussian information-loss rotation: exact `X_0 == Z` bitwise, exact independence of `X_90` from `S^T Z`, exact $\mathcal{N}(0, I_{120})$ covariance at all angles, and empirical verification of Theorem 6 monotonicity on a toy quadratic/hinge integrand.
8. Selector equality to selected arm (`V_auto / V_selected == 1.0` on identical streams); one-class within-angle stratum returns `"inconclusive"` without dropping strata; manifest/receipt replay rejection; shard-count invariance (`1` shard vs `4` shards produce bit-identical reduced JSON!); and end-to-end mini-rehearsal smoke test on `case57` + `Supply-120-NL`.

Run `python3 -m pytest ArchiveSubspaceIS/study2/tests/test_study2_v3.py -q` AND `python3 -m pytest ArchiveSubspaceIS/tests/ -q` (verifying ZERO regressions on Study 1 tests!) before finishing.
Report exact changed files, test results, and per-draw timing benchmarks for `Supply-120-NL` and `case57`.
