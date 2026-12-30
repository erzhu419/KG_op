# Research Roadmap (`Code Stage Complete -> Paper Writing Relay`) — `ArchiveSubspaceIS` (Target: *Operations Research*)

> **Final Adopted Title (Round 5 `6.3 Astra Pro` Sign-Off)**: *When Should a Simulation Archive Guide Rare-Event Sampling? Projection, Tail Severity, and the Cost of Transfer under Small Budgets*

---

## 1. Self-Contained Verbatim Provenance Anchors (Anti-Compaction North Star)

### 1.1 Repository, Branch & Isolation Boundaries
- **GitHub Repository**: `https://github.com/erzhu419/KG_op` (`git@github.com:erzhu419/KG_op.git`)
- **Active Branch**: `paper8/archive-subspace-is` (branched from frozen tag `paper4-v1-or-ready-20261214` @ `62310b4ba4e88292cceeeedd88841d703304b42c`)
- **Project Subtree**: `ArchiveSubspaceIS/` (**0 bytes diff** to frozen sibling `MetaPrior_FourPillars/`, `SC-OLH-KG/`, or any other paper directory)
- **Authoritative Protocol Manifests**:
  - **Executed Final Technical Addendum (`confirm_v1.1b`, permanently completed 2026-12-30)**: `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1_1b.json` (SHA-256 `eaf4ce12...`; release commit `14ac04dc...`, `confirm_code_sha = ba6e4ccf...`, `v2.2` `source_code_sha = 1b7fd67c...` untouched; completed live receipt `batch_005/06_completed_live_reservation_receipt_confirm_v1_1b.json` SHA-256 `5487ed5c...`, 242/242 stages DONE, 0 failures, `incidents: []`; `confirmation_summary.json` SHA-256 `44c864fe...`). Both pre-reduction technical failure receipts (`v1.1` phase-shifter `4acdf000...`, `v1.1a` HiGHS shard `0088` `e7f7d7f8...`) and intermediate manifests (`confirm_v1_1.json` `21838f9e...`, `confirm_v1_1a.json` `3e2ea4f4...`) are preserved verbatim in Git.
  - **Preserved Original Confirmation Manifest (`confirm_v1.0`, untouched)**: `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1.json` (SHA-256 `3173c7f2b582980a9d47524a4a7f14f4537ad743cb3d0e9402c1ea1d7f603098`).
  - **Frozen Dev Manifest (`v2.2`, executed on `b7c90df1`, `suite_seed=2028`, `all_passed=False` preserved honestly)**: `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2_2.json` (SHA-256 `bb457d5aed1a765202d8c6413aa28ef4fc80c442cd812070169fbaff0d371da9`; summary SHA-256 `a0b8b530c73d9c5e94da23b8b6863fc98cc67cb0282696bd25d34e01317fe3c0`; frozen predictor SHA-256 `3f00c15a4a57bf5d2acedcbe96826bea24459e9e92e176f64c8001538d6fe2e6`).
  - **Preserved Historical Dev Manifests**: `protocol_manifest_v2.json` (Phase 1 `batch 50d1912e`), `protocol_manifest_v2_1.json` (Phase 2 `v2.1`, `batch c6033cf4`, `FAIL_PRESERVED`).
- **Strictly Frozen / Zero-Overlap Siblings**:
  - **Frozen Paper 4 v1** (`paper4/four-meta-priors` @ `62310b4b`, tree `4c433236fa766b60d63370aa56afa02a8ca8219b`, OR submission bundle `OR_Submission_Paper4_Archive_Design_20261228/`): combinatorial surrogate/archive design on RCPSP/MMLIB. **0 bytes diff; never touch.**
  - **Sibling `"paper 2 续"` / Paper 7** (`paper7/dual-track-screens`): SUMO/OPSD continual safe constraint manifolds & Sioux Falls DNDP-UE / 2SP pure fathoming. **Zero overlap (no SUMO, OPSD, Sioux Falls, or MILP branching).**
  - **Sealed Confirmation Splits** (strictly zero access until qualifying `confirm_v1.1` rehearsal passes; `2011–2017` unconditionally forbidden forever): Kenneth French `2018-01-01` through `2025-12-31` (`1999–2010` dev/rehearsal only); `PGLib-OPF` `case300_ieee` (`d = 191` demand buses, `411/411` `rateA`, fresh disjoint on-grid archive).

### 1.2 Original Conception & Evolution Arc (`ArchiveSubspaceIS/workflow/ORIGIN_GENESIS.md`)
- Originated in July 2026 (`MetaPrior_FourPillars/workflow/01_brainstorm/ORIGIN_GENESIS.md`) to solve high-dimensional low-budget simulation degrees-of-freedom collapse via invariant structural priors. Systematic Nov–Dec 2026 falsifications across EMS, Hedging `B1`, SNDlib Abilene, and 48D/60D DES screening (`21.48M` replications) motivated inverting archive structure from *policy restriction* to **zero-bias subspace importance sampling**.
- **Round 1 (`0d858daf`, 2026-12-29)**: `6.3 Astra Pro` (max) confirmed `research_direction: CONTINUE`, exposed white-box `Owen–Maximov–Chertkov` conditional PTDF union sampler, corrected Theorems 1–4, and elevated Projection-Error vs Proposal-Mismatch Decomposition + Finite-Budget Transfer Tests.
- **Round 2 (`1ba2648e`, 2026-12-29)**: Phase 1 (`v2.0`, `seed=2026`, `batch 50d1912e`) passed `G1`/`G3` and exposed `99.7%` tail-underfill CVaR exact-null mechanism -> led to **Theorem 5** exact-null RU CVaR certificate (`h=(3,4,4)` <= `1.2297 < 1.25`) and pair-mass upgrades (`G_C_sqrt`, `G_C_adapt`).
- **Round 3 (`579fc59d`, 2026-12-29)**: Phase 2 (`v2.1`, fresh `seed=2027`, `batch c6033cf4`) proved **27/27 Theorem 5 + 108/108 stratified exact-null certification**, proved `+1.0×` IEEE-118 CVaR gain from `G_C_sqrt`/`G_C_adapt`, proved literal Deo & Murthy Algorithm 1 collapse, and exposed pilot centroid radial shrinkage -> approved single primary **`focused_G_C_sqrt` + pilot-only `radius_mult = 1.45` (cap `4.0`)**, revised `G1/G4/G5`, and separate 2-domain confirmation protocol.
- **Round 5 (`b2ddbc07` -> `CODE_STAGE_COMPLETE`, 2026-12-30)**: Completed qualifying `confirm_v1.1b` cluster rehearsal (`case57 + KF49 1999–2010`, `48` shards, `rehearsal_eligible_for_live_unlock == True`) and single-shot live sealed confirmation (`PGLib IEEE-300` + `KF49 2018–2025`, `242/242` stages, 0 failures, `state: "completed"`, zero post-hoc reruns). Honest dual scorecards: **`confirm_v1.1b` `C1 & C5 PASS, C2–C4 FAIL`** (`confirm_v1.0` `C1 PASS, C2–C5 FAIL`). Held out-of-sample: `CVaR_99` VRF vs MC at `B=256` = **`7.22×` (`IEEE-300`)** and **`6.61×` (`KF49 2018–2025`)** (`6.9037` equal-domain harmonic point estimate, #1 of 16 common arms narrowly ahead of `adapt 6.8621`), `18/18` `C1` consistency + `6.66e-16` weight identity, `18/18` exact-null & `12/12` binding shift `C5` passes, `KF49` `3/3` rotation wins (`6.98×` CVaR vs matched axes) and `-73.5%` R&S regret vs MC (`0.1102 vs 0.4156`). Honest failure boundaries directly answer the paper's title: non-rare `IEEE-300` (`median p=0.3406`, `m=1.47–2.03 > 0.9382` break-even, `98.0–99.7%` weighted moderate-loss second-moment share), sparse-coordinate `IEEE-300` archive (`6.11/191 = 3.20%` effective leverage vs delocalized `22.12/49 = 45.13%` on `KF49` in verified read-only `07_exploratory_archive_geometry_table.md`, accompanying `axis_aligned_tuned_rank = 22.20×`), and `KF49` R&S `+40.0%` vs white-box `OMC` (`0.0787`). `6.3 Astra Pro` (max) issued **`APPROVE_CODE_STAGE_COMPLETE`** and **`paper_writing_relay: APPROVED`** with sealed confirmation permanently closed.

### 1.3 Verbatim External Public Datasets & Benchmarks
1. **IEEE PES Power Grid Library — Optimal Power Flow (`PGLib-OPF` v23.07, CC-BY-4.0, TL-Stat official benchmark ratings)**
   - Official repo: `https://github.com/power-grid-lib/pglib-opf` (Babaeinejadsarookolaee et al., `arXiv:1908.02788`)
   - Dev primary grid: `ArchiveSubspaceIS/data/pglib_opf_case118_ieee.m` (`118` buses, `99` demand buses, `19` active generators, `186/186` `rateA > 0`; SHA-256 `b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78`). Rehearsal grid: `case57` (`aa3b48f7cbaade2afd69cb3790ef72be981db8494dcef9277bee460f754bdb22`).
   - Strictly PD spatial correlation: normalized graph heat kernel $\exp(-\tau L_{\mathrm{norm}})$ (`tau = 2.5`, strict min eigenvalue floor `> 0.01`).
   - Physics: **Real-Time Ramp-Constrained Corrective DC-OPF Redispatch** (`sev_thresh = 0.05`, verified balanced ramp-box witness before returning zero loss).
   - Sealed confirmation grid (staged ONLY after qualifying rehearsal passes): `pglib_opf_case300_ieee.m` (`300` buses, `191` demand buses, `411/411` `rateA > 0`; SHA-256 `7ecf056d5942135765200ad7ae8791c28f0d35fb1dc888ba2c32dfc950f3c2f5`).
2. **Kenneth French 49-Industry Daily Portfolios (`mba.tuck.dartmouth.edu`)**
   - Exact URL: `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip` (SHA-256 `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`, `4,180,758` B, vintage `2026-12-08`).
   - Nonlinear multi-book short-gamma & cross-margin fire-sale cascade (`d = 49`). Dev/rehearsal strictly `1999-01-01..2010-12-31`; `2011–2017` unconditionally excluded; `2018-01-01..2025-12-31` strictly sealed confirmation.
3. **Capacitated Multi-Echelon Recourse-LP Supply Network Disruption + R&S (`d = 80`)** — Development-only third domain verifying multi-corridor min-cut recourse generality and R&S separation.

### 1.4 Complete Prior-Work & Competitor Matrix (Zero Straw-Men)
1. **Owen, Maximov & Chertkov (`https://arxiv.org/abs/1710.06965`)**: Exact conditional union-of-halfspaces trigger sampler (`omc_structural_trigger_is`), defensive IEEE variant (`omc_structural_trigger_defensive`), and exact KF49 2-call pair-intersection white-box oracle (`omc_kf49_pair_intersection`).
2. **Deo & Murthy (*Operations Research* 73(1):325–343, 2025; `https://arxiv.org/abs/2102.07060` & `https://arxiv.org/abs/2106.10236`)**: Literal published Algorithm 1 SSIS (`deo_murthy_ssis_published`) + prior quadratic ablation (`quadratic_ssis_variant`).
3. **Uribe et al. (*SIAM/ASA JUQ* 2021; `https://arxiv.org/abs/2006.05496`) & Gradient-Free Projected CE (`https://arxiv.org/abs/2012.11241`)**: `cold_projected_ce_is`, `cold_full_ce_is`.
4. **Matched-Information Archive Projected CE**: registered `archive_projected_ce_is` + radius-matched sensitivity `archive_projected_ce_is_r145`.
5. **Internal Baselines & Ablations**: `crude_mc`, `rot_static_dis_nopilot`, `as_dis_sym0_nopilot`, `axis_aligned_matched_rank` & `axis_aligned_tuned_rank` (matched `G_C_sqrt + 1.45` pilot geometry), `unimodal_antipodal`, `zerosim_proxy_best_is`, plus labeled ablations `focused_G_C_adapt`, `focused_G_C_sqrt_p1_q75`, `M1b_focused_G_C_sqrt`, `focused_G_A_h344`, `focused_G_B_h344`.

---

## 2. Five Exact *Operations Research* Theorems + Round 4 Structural Results
1. **Theorem 1 (+ Clipped-CV Lower Bound Proposition)**: Exact probability unbiasedness, defensive variance bound $(1/\alpha - p)/(1-p)$, two-fold cross-fitting variance identity with clipped slope $[0, 0.01]$ proving $\operatorname{MSE}(\hat p_{\rm cv}) \ge 0.9801\operatorname{MSE}(\hat p_{\rm raw})$ (at most 1.99% population MSE gain), and finite-sample RU CVaR expectation bracketing ($E[L] \le C \le E[U]$ + deterministic $L \le U$).
2. **Theorem 2**: Exact symmetry group, finite-sample pooled operator Matrix-Bernstein/Davis–Kahan error bound, and Conditional Weighted-Wishart Interlacing Rank Test (`M1`, `M1b`, `M2`).
3. **Theorem 3 (Centerpiece + Objective-Split Corollary)**: Projection-error vs proposal-mismatch decomposition $\mathrm{Var}_Q(W\mathbf{1}_E) = (s^2 - p^2) + s^2 \chi^2(q_* \| q)$, Gaussian halfspace large-deviation exponent $-1/(2-\rho^2)$, measurable relative-density leakage ceiling, and optimal defensive projected proposal split $q_f^* \propto \phi \max\{\alpha, c\sqrt{\mathbb{E}[f^2\mid y]}\}$ explaining why partial-overlap moderate losses can inflate probability MSE while extreme losses still achieve `5×–8×` CVaR VRF.
4. **Theorem 4**: Calibrated exact-null probability safety certificate, Two-World Power Limitation motivating focused pilot separation + `G-C` sign model averaging, and paired R&S regret bound.
5. **Theorem 5**: Finite-sample exact-null RU CVaR risk certificate $[(1-a)M_{B-n_0} + aA]/M_B \le 1.2297 < 1.25$ across 27/27 cells under $h=(3,4,4)$, exact invariance of exact-null activation to in-subspace pilot radii (`radius_mult=1.45` capped at `4.0`), and Gaussian TV bound $2\Phi(D/2)-1$ under partial subspace overlap.

---

## 3. Completed Milestones & Paper Handoff (`CODE_STAGE_COMPLETE`)
- **Step 1–3C (Completed — Algorithm Permanently Frozen)**: Phase 1 (`v2.0`, `seed=2026`), Phase 2 (`v2.1`, `seed=2027`), and frozen `v2.2` (`seed=2028`, `b7c90df1`, 96/96 shards, `0 P0/P1/P2` audit) + Round 1–4 `6.3 Astra Pro` (max) audits completed.
- **Step 4A–4B (Completed — Sealed Confirmation Permanently Closed, 0 Post-Hoc Reruns)**:
  - `confirm_v1.1b` (`14ac04dc`, `330/330` tests, `0 P0` audit) passed qualifying cluster rehearsal (`rehearsal_eligible_for_live_unlock == True`) and single-shot live sealed confirmation (`IEEE-300` + `KF49 2018–2025`, `242/242` stages, 0 failures, `5487ed5c...`).
  - Read-only exploratory archive geometry diagnostic verified on untouched cluster banks (`batch_005/07_exploratory_archive_geometry_table.md`: `6.11/191 = 3.20%` vs `22.12/49 = 45.13%`).
  - Round 5 `6.3 Astra Pro` (max) sign-off (`03_web_diagnosis.md`, `ArchiveSubspaceIS_R5_handoff.md`) & Neon triage (`04_triage_decision.md`) closed Code Loop (`code_stage_complete = true`).
- **Step 5 (Next — `paper-writing-relay` for *Operations Research* LaTeX Manuscript)**:
  - Draft full anonymous *Operations Research* manuscript (`tier_s`, English LaTeX) organized around the unified projection/mismatch exposition lemma, raw probability break-even criterion, objective-split evidence, representation geometry contrast, decision regret boundaries, and transparent custody/confounding disclosures.
