# Research Roadmap (`v2.1`) — `ArchiveSubspaceIS` (Target: *Operations Research*)

> **Working Title (Adopted after Round 1 `6.3 Astra Pro` Audit)**: *When Should a Simulation Archive Guide Rare-Event Sampling? Projection Error and Transfer Tests under Small Budgets*

---

## 1. Self-Contained Verbatim Provenance Anchors (Anti-Compaction North Star)

### 1.1 Repository, Branch & Isolation Boundaries
- **GitHub Repository**: `https://github.com/erzhu419/KG_op` (`git@github.com:erzhu419/KG_op.git`)
- **Active Branch**: `paper8/archive-subspace-is` (branched from frozen tag `paper4-v1-or-ready-20261214` @ `62310b4ba4e88292cceeeedd88841d703304b42c`)
- **Project Subtree**: `ArchiveSubspaceIS/` (**0 bytes diff** to frozen sibling `MetaPrior_FourPillars/`, `SC-OLH-KG/`, or any other paper directory)
- **Authoritative Protocol Manifest**: `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2.json` (single machine-readable source of truth reconciling all Plan/Roadmap parameters; original `v1.0` promotion gates preserved transparently alongside `v2.0` scorecard)
- **Strictly Frozen / Zero-Overlap Siblings**:
  - **Frozen Paper 4 v1** (`paper4/four-meta-priors` @ `62310b4b`, OR submission bundle `OR_Submission_Paper4_Archive_Design_20261228/`): combinatorial surrogate/archive design on RCPSP/MMLIB. **0 bytes diff; never touch.**
  - **Sibling `"paper 2 续"` / Paper 7** (`paper7/dual-track-screens`): SUMO/OPSD continual safe constraint manifolds & Sioux Falls DNDP-UE / 2SP pure fathoming. **Zero overlap (no SUMO, OPSD, Sioux Falls, or MILP branching).**
  - **Sealed Confirmation Splits** (strictly zero access during dev): Kenneth French `>= 2011-01-01` (`1999–2010` dev only; `2011–2017` optional pre-confirmation validation if registered prior to freeze; `2018–2025` strictly sealed final confirmation); `PGLib-OPF` `case300_ieee` (`d = 191` demand buses, `411/411` `rateA`, fresh disjoint on-grid archive testing frozen algorithm generalization to higher dimension — zero access during dev!).

### 1.2 Original Conception & Evolution Arc (`ArchiveSubspaceIS/workflow/ORIGIN_GENESIS.md`)
- Originated in July 2026 (`MetaPrior_FourPillars/workflow/01_brainstorm/ORIGIN_GENESIS.md`) to solve high-dimensional low-budget simulation degrees-of-freedom collapse via invariant structural priors. Systematic Nov–Dec 2026 falsifications across EMS, Hedging `B1`, SNDlib Abilene, and 48D/60D DES screening (`21.48M` replications) motivated inverting archive structure from *policy restriction* to **zero-bias subspace importance sampling**.
- Round 1 (`0d858daf`, 2026-12-29) independent audit by `6.3 Astra Pro` (max) (`batch_001_preregistered_plan_review/{03_web_diagnosis.md,attachments/ArchiveSubspaceIS_R1_Review.md,04_triage_decision.md}`) confirmed `research_direction: CONTINUE`, exposed a critical white-box comparator (`Owen–Maximov–Chertkov` conditional PTDF union sampler achieving `21×–151×` on N-0 DC-OPF IEEE-118!), corrected all 4 theorems, and elevated **Projection-Error vs. Proposal-Mismatch Decomposition + Finite-Budget Transfer Tests** as the paper's central statistical contribution.

### 1.3 Verbatim External Public Datasets & Benchmarks
1. **IEEE PES Power Grid Library — Optimal Power Flow (`PGLib-OPF` v23.07, CC-BY-4.0, TL-Stat official benchmark ratings)**
   - Official repo: `https://github.com/power-grid-lib/pglib-opf` (Babaeinejadsarookolaee et al., `arXiv:1908.02788`)
   - Dev primary grid: `ArchiveSubspaceIS/data/pglib_opf_case118_ieee.m` (`118` buses, `99` positive-demand buses, `19` active generators with `Pmax > 0` + `35` synchronous condensers, `186/186` official statistically-constructed `rateA > 0`; SHA-256 `b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78`).
   - Strictly PD spatial correlation: normalized graph heat kernel $\exp(-\tau L_{\mathrm{norm}})$ (`tau = 2.5`, verified `min_eig = +0.04487 > 0`, zero PSD clipping!).
   - Physics (`v2.0` P0-08 upgrade): **Real-Time Ramp-Constrained Corrective DC-OPF Redispatch** — raw pre-redispatch AGC overloads happen `~70%` of the time ($S_{\mathrm{PTDF}} > 1.0 \implies$ white-box OMC single-line trigger sampler collapses to `~1.4×`!), while genuine LP-infeasible transmission blackouts remain rare (`p ~ 0.004–0.015`, `max_abs_local_gradient == 0`).
   - Sealed confirmation grid (UNTOUCHED during dev): `pglib_opf_case300_ieee.m` (`300` buses, `191` demand buses, `411/411` `rateA > 0`; SHA-256 `7ecf056d5942135765200ad7ae8791c28f0d35fb1dc888ba2c32dfc950f3c2f5`), tested with a fresh disjoint on-grid archive to verify algorithm scaling + amortized archive cost.
2. **Kenneth French 49-Industry Daily Portfolios (`mba.tuck.dartmouth.edu`)**
   - Exact URL: `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip` (SHA-256 `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`, `4,180,758` B, vintage `2026-12-08`).
   - Public-return-calibrated **nonlinear multi-book short-gamma & cross-margin fire-sale cascade** (`d = 49`, standard unpermuted Cholesky, NO single affine halfspace cover, `max_abs_local_gradient == 0`). Dev strictly `1999–2010`; `2018–2025` strictly sealed.
3. **Capacitated Multi-Echelon Recourse-LP Supply Network Disruption + R&S (`d = 80`)**
   - Dense mechanistic regional disruption loading matrix (NOT just an orthogonal rotation of IID noise!), where single-node disruptions are absorbed by multi-echelon recourse-LP rerouting ($S_{\mathrm{single}} \gg 1 \implies$ single-trigger OMC collapses!) and rare unmet-demand blackouts arise from simultaneous multi-corridor min-cut saturation + well-separated 6-policy emergency-reserve R&S (with explicit per-policy AND total call accounting + near-tie sensitivity).

### 1.4 Complete Prior-Work & Competitor Matrix (10 Comparators — Zero Straw-Men)
1. **Owen, Maximov & Chertkov (`https://arxiv.org/abs/1710.06965`) — Exact Conditional First-Overload Union Sampler (`omc_ptdf_trigger_is` / structural trigger analogue)**: Exact analytical union-of-halfspaces trigger sampler (`S * 1_E / N(Z)`). Mandatory white-box killer baseline on Domain 1 & single-trigger analogue on Domains 2–3.
2. **Deo & Murthy (*Operations Research* 73(1):325–343, 2025; `https://arxiv.org/abs/2102.07060` & `https://arxiv.org/abs/2106.10236`) — Self-Structuring IS (`deo_murthy_ssis`)**: Faithful componentwise transformation and change-of-variables Jacobian (NOT isotropic inflation).
3. **Uribe, Papaioannou, Marzouk & Straub (*SIAM/ASA JUQ* 2021; `https://arxiv.org/abs/2006.05496`) & Gradient-Free Projected CE (`https://arxiv.org/abs/2012.11241`)**: Explicit gradient-free cold projected CE (`cold_projected_ce_is`) + `cold_full_ce_is` with regularized covariance & zero-hit fallback.
4. **Matched-Information Archive Projected CE (`archive_projected_ce_is`)**: Fits projected Gaussian/mixture CE directly on historical archive tails using the **EXACT same** gate, defensive mixture, and clipped $(W-1)$ CV — directly isolating our spectral subspace & sign-model-averaging contribution against a competent archive competitor!
5. **Choe, Byon & Chen (*Technometrics* 2015) & Owen & Zhou (*JASA* 2000) & Glasserman et al. (*Mgmt Sci* 1999) & Cook & Li (*Ann. Stat.* 2002) & El Masri, Morio & Simatos (*Computo* 2024)**: Foundational theory properly credited in Theorems 1–4.
6. **Mandatory Internal Baselines & Ablations**: `crude_mc`, `naive_warm_is` (direct source tilt), `rot_static_dis` (zero-pilot frozen archive), `as_dis_sym0` (zero-pilot symmetric antipodal), `axis_aligned_archive_dis` (both matched-rank and independently-tuned rank), `unimodal_archive_dis` (1 Gaussian vs 1 antipodal pair).

---

## 2. Four Exact *Operations Research* Theorems (Post-R1 Corrected Blueprint)

1. **Theorem 1 (Exact Probability Unbiasedness, Corrected Defensive Bound, Two-Fold Cross-Fitting Decomposition & RU CVaR Bracketing)**:
   - Exact complement cancellation & unbiasedness for any integrable fixed functional ($\mathbb{E}_Q[\hat{p} \mid \mathcal{F}_1] \equiv p$, $W \le 1/\alpha$);
   - Exact raw equal-$n$ variance bound $\frac{\mathrm{Var}_Q(\hat{p})}{\mathrm{Var}_{\mathrm{MC},n}(\hat{p})} \le \frac{1/\alpha - p}{1-p}$ (with $1/\alpha$ reserved for oracle linear control);
   - Exact two-fold cross-fitting variance identity $\mathrm{Var}(\hat{p}_{\mathrm{CF}}) = \frac{\mathrm{Var}(X-\beta_*C)}{n} + \frac{v\mathbb{E}[D^2]}{n} + \frac{(\mathbb{E}[D\bar C])^2}{2}$ + clipped slope $\hat{\beta} \in [0, 0.01]$ finite-sample safeguard;
   - Honest finite-sample weighted RU CVaR expectation bracketing $\mathbb{E}[\min_\eta \widehat{F}(\eta)] \le \min_\eta F(\eta) \le \mathbb{E}[F(\hat{\eta}_{\mathrm{train}})]$ (MSE primary metric for CVaR).
2. **Theorem 2 (Exact Symmetry Group, Finite-Sample Pooled Operator Error & Conditional Weighted-Wishart Interlacing Rank Test)**:
   - Exact symmetry group stated honestly (common frame $O(d)$ projector equivariance, global sign reversal, rank-preserving transforms with consistent thresholds);
   - Matrix-Bernstein + Davis–Kahan bound separating estimation error from target mismatch $\|D_w - D_T\|$;
   - Finite-sample **Conditional Weighted-Wishart Interlacing Rank Test** accommodating antithetic duplication and shared archive draws (controlling over-selection cleanly under common-ridge null, compared against SW `M1`, capped task-weighted `M1b`, and independent-block symmetrized squared-excess `M2`).
3. **Theorem 3 (Projection-Error vs. Proposal-Mismatch Decomposition & Measurable Relative-Density Leakage Ceiling — CENTERPIECE)**:
   - $\mathrm{Var}_Q(W\mathbf{1}_E) = (s^2 - p^2) + s^2 \chi^2(q_* \| q)$ where $s = \mathbb{E}_{\phi_k}[\sqrt{a(Y)}]$ (crediting Choe–Byon–Chen 2015 for $q_*$), with exact Gaussian halfspace projection-loss exponent $\lim_{b\to\infty} b^{-2}\log M_2(q_*) = -\frac{1}{2-\rho^2}$ ($\rho = \|\hat{U}^\top u\|$) proving that fixed projection error $\rho < 1$ strictly degrades large-deviation efficiency despite exact unbiasedness;
   - Exact measurable relative-density leakage floor: for $A \subset E$ with $P(A) = p\delta$ and $R(A) \le \epsilon P(A)$, $D = \alpha + (1-\alpha)\epsilon \le 1/2 \implies \mathrm{VRF}_{\rm raw, equal\ n} \le D/\delta$;
   - Strict separation of fixed-budget capped implementation ($\|c_j\| \le 3$) from idealized growing-shift asymptotic efficiency theorem.
4. **Theorem 4 (Calibrated Null-Class Safety Certificate, Two-World Power Limitation & Paired Decision Regret)**:
   - Under the exact null ($P(E \mid Y) = p \in [0.003, 0.02]$, independent fresh complements), `h_min = 3` at $(B, n_0) \in \{(128,16), (256,24), (512,24)\}$ guarantees exact abstention $\ge 98.82\%$ and uniform clipped-CV MSE ratio $\le 1.182 / 1.226 / 1.165$;
   - **Two-World Power Limitation**: proves mathematically that broad fixed-pilot binary transfer tests face a fundamental power/abstention ceiling, motivating **separating the focused detection pilot (medoid-concentrated, narrow width) from the broad integration proposal** + **Global/Local Sign Model Averaging (`G-C`)**;
   - Paired-difference R&S regret bound $\mathbb{E}[C_{\hat{a}} - C_{a_*}] \le \sqrt{\sum_{a \neq a_*} \mathbb{E}[(e_a - e_{a_*})^2]}$ with explicit paired-error & total-budget accounting.

---

## 3. Milestones & Phase 1 Build Order (Following Round 1 Priority Table)
- **Step 1 (Immediate)**: Complete Corrective-OPF IEEE-118 projection-alignment & VRF diagnostic -> lock `protocol_manifest_v2.json` -> record Round 1 in `loop_controller.py`.
- **Step 2 (Phase 1 Build — Parallel Codex `gpt-6.3-astra @ ultra`)**: Build modular, verified `ArchiveSubspaceIS/src/archive_subspace_is/`:
  1. `benchmarks/{ieee_corrective_opf.py,kf49_nonlinear.py,supply_recourse.py}` (fast vectorized, strict sealed-split guards, verified physics & zero local gradient);
  2. `subspace.py` (`M1` SW, `M1b` capped task-weighted, `M2` independent-block symmetrized squared-excess, Conditional Weighted-Wishart Interlacing Rank Test);
  3. `gates_and_estimators.py` (Broad vs Focused pilot factorial × `G-A` Hierarchical / `G-B` Pairwise / `G-C` Global-Local Model Averaging at $h_{\min}=3$ + clipped two-fold $(W-1)$ CV + weighted RU CVaR + expectation brackets);
  4. `baselines.py` (all 10 comparators including exact `omc_ptdf_trigger_is`, faithful componentwise `deo_murthy_ssis`, gradient-free `cold_projected_ce_is`, and matched-info `archive_projected_ce_is`).
- **Step 3 (Phase 1 Completed — `batch 50d1912e`, SHA `343f1f58`, `P0=0`)**: Independent `read-only` Codex re-audit (`P0_COUNT: 0`), full 96-shard 3-domain cluster dev sweep (`dev_replays=80`, `null_replays=200`), Plan-Fidelity Dossier (`27ffed30`), and Round 2 `6.3 Astra Pro` (max) audit (`GO_PHASE2_DEV_FIX_FIRST | HOLD_SEALED_CONFIRMATION`). Historical v1/v2 scorecard preserved intact (`G1 PASS`, `G3 PASS`, `G2/G4/G5 FAIL` documented transparently).
- **Step 3B (Phase 2 Prospective Dev `v2.1` — Active, `protocol_manifest_v2_1.json`)**:
  - Add **Theorem 5 (Finite-Sample Exact-Null RU CVaR Risk Certificate)**: uniform active-state bound $A = C^2 + \mathbb{E}[(L^2-2CL)_+]/t$, tail-underfill vs saturation dichotomy, and gated ratio $[(1-a)M_{B-n_0}+aA]/M_B \le 1.230 < 1.25$ across **27/27 exact-null cells** under $h_{\min}=(3,4,4)$ with quadrature/tail enclosures + binomial activation-stratified `H=k` verifier.
  - Benchmark pair-mass challengers `focused_G_C_sqrt` (`C1`, parameter-free $\sqrt{b_j}$ KL midpoint), `focused_G_C_adapt` (`C2`, $0.5 b_j + 0.5 a_j$ exposure-normalized hierarchical adaptation), and `focused_G_C_adapt_alpha` ($\alpha(H)=0.25$ for $H \le 5$, $0.10$ for $H \ge 6$) vs frozen `focused_G_C_h344` on **fresh independent dev split (`suite_seed=2027`)** to select **ONE single frozen winner** across all 3 domains.
  - Repair `P1-04` (IEEE off-trigger balanced ramp-box feasibility witness + OMC support), `P1-05` (faithful published Deo & Murthy SSIS `deo_murthy_ssis_published` + explicit `quadratic_ssis_variant`), add `omc_kf49_pair_intersection`, fix static-vs-gated leakage attribution, extend R&S to `G-A`/`G-B`/`C1`/`C2` with TOST equivalence margin, and validate a pre-outcome transfer-benefit predictor.
  - Pass clean `read-only` Codex `P0=0` audit + full cluster Phase 2 dev sweep + Round 3 `6.3 Astra Pro` sign-off before unlocking Step 4.
- **Step 4 (Sealed Confirmation — STRICT HOLD until Phase 2 `v2.1` passes ALL promotion gates)**: Frozen `HEAD` single-shot evaluation of the single winning rule on sealed `PGLib IEEE-300` & sealed `2018–2025` KF49 -> Dual-Model Convergence -> `paper-writing-relay`.
