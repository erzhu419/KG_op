# Round 4 Handoff — P1-1..P1-6 Closure, Zero-Resolve `v1p1`, Track A `J/Y/YA` Trial, Track B Residual Arena & Track C Rover Micro-Gate

> **Date**: 2026-11-29  
> **Project**: Paper 2 — `Bidirectional_Meta_Pruner` (*Operations Research* regular paper target)  
> **GitHub Repo & Dedicated Branch**: `https://github.com/erzhu419/KG_op` · branch `paper2/bidirectional-meta-pruner`  
> **Two-Commit Forensic Provenance Chain** (strictly inside `Bidirectional_Meta_Pruner/`, ZERO Paper 1 `SC-OLH-KG/` files staged or modified):
> 1. **Commit 4A (`c40398b8898ec7f3bced4cca0a3270512ed93402`)**: Exact unmodified Round-4 source code + 4 cluster summary JSONs (`8/8` stamped `.py` module SHA-256 hashes inside all 4 JSONs verified bit-identical to `c40398b8`!).
> 2. **Commit 4B (`HEAD`, cited in send prompt)**: Post-Codex Tier-1 surgical P1 hardening fixes (monotone nearest-integer closure in `BinaryAggregateCutDomain`, length check in equivalence guard, strict `e_lb > 0.0` + LP `time_limit` enforcement, Track B `delta_verify == 0.05` parity guard) + regression tests (`66/66` pytest PASSED) + updated `workflow/ROADMAP.md` + this `01_handoff.md`.

---

## 0. Executive Summary & Verifiable Artifact Manifest

Every single deliverable requested in GPT-6 Pro Round-3 Review (`reviews/20261129_0441_round3_phase1a_tracka_gpt6pro_review.md` §§2–7) has been executed on `node001–node006` (`vram=0`, `OMP/MKL/OPENBLAS=1`, `torch_threads=1`) within **2.7450 total core-hours** (`18.3%` of the `15.0` core-hour Round-4 cap: Track A `1.1584 / 3.0`, Track B `1.3972 / 10.0`, Track C `0.1894 / 2.0`), audited by two focused Tier-1 Codex `gpt-6.2-sol` (`read-only`) sessions, and pushed to `paper2/bidirectional-meta-pruner`:

| Artifact (Commit 4A `c40398b8`, strict RFC-8259 zero NaNs) | Bytes | SHA-256 | Compute |
|---|---:|---|---|
| `experiments/phase1a_tracka_summary_derived_v1p1.json` | 262,307 | `883eaa280392623243146c87f7db0dd422c8657f8b0c10e5c43cbcecd13afdf4` | `0.0000` (zero re-solves; raw SHA `40c0009c...`) |
| `experiments/phase1a_tracka_ya_trial_summary.json` | 44,005 | `e4e7922ca54d4da921663972345d1ae59d4d43c5963abf2aef19f3b6446ca191` | `1.1584 / 3.0` core-hrs |
| `experiments/phase1a_trackb_residual_summary.json` | 658,418 | `f1c1fadc2028dc73aef5d15d5f19d32fefea8f7b192f7297bbcc1ca8de1a5dba` | `1.3972 / 10.0` core-hrs\* |
| `experiments/phase1a_trackc_gate_summary.json` | 48,580 | `e8e3ac4c381e8e390dc65ba9870835926771bfbf5ba643ec204a144360b8dd77` | `0.1894 / 2.0` core-hrs |

*\*Transparent Codex Tier-1 audit disclosure: Track B Stage-1 timer omitted task-pool construction and post-verification witness truth audit (`1.3972` core-hrs covers archive solver runs + fitting/cal + 1,392 target runs & 4,000-rep audits; total remains far below 10.0 core-hrs).*

**Three Decisive Round-4 Scientific Findings (Zero Spin — Positive Mechanisms & Honest Negative Gates Both Reported Verbatim)**:
1. **Track A — GPT-6 Pro §4.1 Confirmed 100% + Clear `J -> Y -> YA` Causal Decomposition (`1.1584` core-hrs)**:
   - On `F_primary_M120` (`v1p1` critical calibration audit), **ONLY `5/60` calibration tasks were continuous-controlled, and `5/5` (`100%`, ranks `56..60`) were closed facilities with `y_i = 0, e_i = 0.0`!** Rank-58 pivot `p1a_prim_cal_037` had `continuous_score = 1.0971` (`e_13 = 0.0`, `mu_e = 8.48`, `sigma_e = 2.15`) vs `binary_score = 0.9305` (`raw_bin = 0.8770 < 1`).
   - In the fresh `J / Y / YA` cluster trial (`60+8` Primary, `25+8` Mixed, frozen `L1/L2N` reused without classifier swap, randomized arm order incl. `Online-Cold`, `K=16` true CRN stream, `30s` unified deadline):
     - Dropping the continuous $e$-box (**`Y`**) immediately unlocks **`4.00/24` (`16.7%`) fixed binaries** on `F_primary` (`93.75%` median combinatorial pruning) -> **`Y-Cut-Only`** cuts `J-Cut-Only` wall time by **`+10.87%`** (`21.18s -> 18.88s`) and B&B nodes by **`-27.80%`** (`175.4 -> 126.6`).
     - Single-witness jointly calibrated **`YA`** (`max{S_ind/s_ind, S_pair/s_P, S_total/s_T}` using strictly public spatial NN pairs) prunes **`97.79%`** of binary combinations on `F_primary` (`8.25` active rows, `6.125` pair `>=1` rows) and **`67.46%`** on `F_mixed` (`3.00` rows) with **`100.0%` (`16/16`) `cold_opt_in_R`**, slashing cut-only $T_{K_{0.02}}$ by **`5.6×–6.2×`** (`7.46s -> 1.20s`, **`+83.88%`** on `F_primary`; `6.04s -> 1.08s`, **`+82.16%`** on `F_mixed`, ZERO generator/LPComp calls!).
     - On `F_primary`, **`YA-Qy-LPComp`** beats `FullDom-Qy-LPComp` by **`+13.38%` wall** (`20.65s` vs `23.84s`, median `17.61s` vs `22.37s`) and `YA-Cut-Only` beats `Online-Cold` by **`+9.30%` wall** (`19.01s` vs `20.96s`, median `15.15s` vs `19.03s`).
     - **Honest Failure / Mechanism Discovery**: (i) Taking `max` in `YA` pushed `s_ind * q_hat_YA = 1.299 > 1.0` — the exact same max-block competition turned OFF individual fixing (`0.00` vs `4.00` in `Y`) while turning ON aggregate rows; (ii) on small-$n_{\mathrm{cal}}=25$ `F_mixed`, dense 24-variable total-cardinality rows in `YA` added per-node LP overhead without cutting nodes (`144.1` vs `144.0`), slowing MILP wall time by **`-18.43%`** (`20.48s` vs `17.29s`), whereas sparse `Y-Cut-Only` (`17.30s`) incurred zero overhead!
2. **Track B — Honest Paper 1 Residual Arena (`1.3972` core-hrs): INCONCLUSIVE / NO CONFIRMED GAIN OVER FULL PAPER 1**:
   - Strict read-only `SC-OLH-KG/v2_or` backend (`16`-manifest exclusion audit covering `101` Paper 1 inventory task hashes, `0` collisions; strictly pre-decision $\phi(C)$ with `0` `_law` access; intact `Full-CA-TS` & `Full-Warm-Cascade-KG` at matched `76` search calls & `delta_verify = 0.05` exact binomial gate; `1,392` arm runs).
   - **Self-caught & Codex-flagged JSON label note**: The JSON's machine field `honest_verdict.headline` printed `"POSITIVE_RESIDUAL_SIGNAL_OVER_FULL_PAPER1"` based solely on point-estimate sign (`+0.0309` on `M120 ID L2A`) after choosing `L2A` on the same 8 targets. Scientifically, **this is INCONCLUSIVE / NEGATIVE for confirmed residual superiority**: `t_p = 0.561 / 0.331 / 0.500`, ALL 95% CIs cross zero (`[-0.068, +0.130]`), `WTL = 3-0-5 / 5-0-3 / 4-0-4`, OOD is neutral (`-0.0002`, `2-0-6`, though `Joint-Dyn` genuinely rescued `L2A` from Static's `+0.0076` back to `+0.0207` via `5.0` updates & `0.21` expansions), `M20` pays the honest 50/50 split penalty vs full Paper 1, and CPU `N_BE` is `"Not dom."` everywhere. Following GPT-6 Pro §6.2, we retain this honest negative/neutral result without weakening Paper 1 or expanding Track B.
3. **Track C — 56D Constrained Rover Feasibility Micro-Gate (`0.1894` core-hrs): CLEAN MICRO-GATE `FAIL` -> STOP 8 CORE-HR EXPANSION**:
   - Explicit `56` free dims (`30` 2D control points, fixed endpoints), pure black-box `(obj, con)` oracle (`MetricAvailability.NOT_AVAILABLE`), proper 4-step train-time `Shuffled-Context-NegCtrl`.
   - `Sobol-Random` (`12.5%` feas) and `SCBO` (`25% -> 50%` feas) are non-trivial, and `Nearest-Context-Repair` jumps to **`87.5%` feas at 50 queries** (`0/48` straight-chord feasible across 4 reference homotopy corridors), confirming $\phi(C)$ carries real corridor signal.
   - Yet **`Unconditional-Gen [L2N]` (`100.0%` feas, `1.3508` obj, `75%` ref-hit) beats `Shuffled-Context` (`62.5%` feas, `3.1263` capped obj), which beats BOTH `Contextual-Static-RQ` (`37.5%`, `4.2536`) and `Contextual-Dynamic-RQ` (`37.5%`, `4.2526`)!**
   - Root cause cleanly isolated: with `M_trn = 20` split across 4 homotopy corridors (`~5` tasks/mode) and `dim(phi) = 57`, parametric/neural conditioning overfits $\phi(C)$ into obstacle-colliding extrapolations, and unimodal box `R_0(C)` inflates to `mean_box_width = 0.9710` across disjoint modes. Following GPT-6 Pro §6.1/§6.3, **we STOP the 8 core-hour Track C expansion** and retain this honest negative boundary-of-validity result!

---

## 1. Round-3 P1-1..P1-6 Closure & Tier-1 Codex Post-Audit Hardening

Two focused Tier-1 Codex `gpt-6.2-sol` (`read-only`) audits examined Track A and Track B/C separately (**0 P0 defects**). Every P1 edge case Codex caught was immediately patched and regression-tested in **Commit 4B** (`66/66` pytest PASSED):

| Item | Round-4 Implementation (`Commit 4A`) + Codex Post-Audit Hardening (`Commit 4B`) | Status |
|---|---|---|
| **P1-1 (True CRN Stream)** | `SharedCRNProposalStream` in `track_a_phase1a_adapter.py` indexes raw draws by `(target_id, model_id, replicate, proposal_index)` with per-proposal deterministic seeds, logging `proposal_id` & `raw_candidate_hash`; unit-tested **16/16 exact prefix identity** across `batch=16` vs `batch=64`. | **CLOSED** |
| **P1-2 (`domain_signature` Guard)** | Canonical `domain_signature()` / `domain_signature_hash()` across all `CutDomain` subclasses (coord semantics, exact binary allowed sets, clipped cont bounds, canonical aggregate rows). `compute_guarded_witness_breakeven` emits `N_BE = null ("+inf")`, `reason = "equivalent_localization"`, preserving raw wall-clock as noise diagnostic. **Codex catch fixed in 4B**: require `len(refined) == len(pool)` so prefix-matching unequal lists cannot pass. | **CLOSED** |
| **P1-3 (Service-Separated `N_BE`)** | Split into `N_BE_K` (same `K_0.02` discovery), `N_BE_R` (restricted solve), `N_BE_global` (global dual proof; `null` on all restricted arms), and `N_BE_stat_quality` (`r_total = (1+r_cut)/(1-eps_R) - 1 = 0.020102`). | **CLOSED** |
| **P1-4 (Static vs Dynamic Honesty)** | Removed no-op `update_online` + `reset_online` from static Track A `Bi-Pruner` arms (zero unbilled `L2N` ODE time); tagged `online_feedback_active=false`. Genuine multi-step online feedback tested & logged in Track B (`5.0` upd, `0.21` exp, `0.152` shift) and Track C (`23.0` upd, `6.88` exp, `0.163` shift). | **CLOSED** |
| **P1-5 (LPComp & Unified Deadline)** | `solve_fixed_y_lp_completion` verifies finiteness & tolerances BEFORE clipping, rejects positive caller `e_lb` when `y_i = 0`, binds `returned_subject_hash`/`returned_in_R`/`returned_source` & in-domain `restricted_gap`, and enforces unified arm deadline across pre-solve + restricted + fallback MILP. **Codex catches fixed in 4B**: tightened closed-facility rejection from `> 1e-12` to `> 0.0`, and passed `time_limit=rem_lp` into every LP completion call (in saved Commit 4A `YA` run, `14/96` arm runs overran `30.0s` by up to `0.122s`, max `30.122s`, before LP `time_limit` enforcement). | **CLOSED** |
| **P1-6 (Wording & Soft-Cap Clarity)** | Quantile-Adaptive documented strictly as a **valid upper bound** (not generally Uniform-equivalent); Uniform labeled `budget-capped uniform refinement` (`49/60` on M120, `183.10s`); `LPComp` first-hit vs full-batch time separated; OOD labeled `solver backstop`. | **CLOSED** |
| **Codex YA Monotonicity Catch (4B)** | Codex caught that `BinaryAggregateCutDomain`'s default `"relax_coord_to_full"` could shrink a domain when `q` increases across `0.5` (e.g. `p=(0.4, 0.6)`, `q=0.30 -> 0.45`). **Fixed in 4B**: switched default to `"relax_to_nearest_or_full"` with unique monotone nearest-integer empty-interval closure for individual, pair, and total bounds; Codex's exact `(0.4, 0.6)` counterexample added to `tests/test_round4_tracka_p1_and_ya.py`. | **CLOSED** |
| **Codex Track B Parity Catch (4B)** | Codex verified `delta_verify == 0.05` parity held for the saved run, and noted CLI allowed overriding `delta_verify` on residual arms only. **Fixed in 4B**: `run_trackb_arm` now enforces `delta_verify == 0.05` (raising `ValueError` otherwise) and is regression-tested. | **CLOSED** |

---

## 2. Zero-Resolve Derived Re-Aggregation of `phase1a_tracka_v1` (`phase1a_tracka_summary_derived_v1p1.json`)

Computed strictly from existing remote NFS receipts (`zero_re_solves = true`, referencing immutable raw `phase1a_tracka_summary.json` SHA-256 `40c0009c38355d9c07c885bf7817d4fe31b3071ad6cd379ab0510a72710f6dc3`):

1. **`domain_signature` Guard Eliminates All False Finite `N_BE^W`s**:
   - All 8 `F_primary` cells (`ID/OOD × M8/M20/M50/M120`): `16/16` targets have bit-identical `domain_signature` -> ALL guarded `N_BE_W = null ("+inf")`, `reason = "equivalent_localization"`, preserving raw wall-clock noise diagnostics (`+0.0145s` `ID_primary_M120 Cut-Only`, `+0.4002s` `Bi-Pruner-L1 Unif`, `+0.7219s` `OOD M120`).
   - `ID_mixed_M50`: `11/16` targets strictly tighter (`5/16` identical) -> `Cut-Only_Adapt_vs_Pool` finite dev point estimate `N_BE_W = 5` (`wall_sec`, exact `4.38`, `delta_wit = 3.76s`, savings `0.859s`) / `79` (`T_K_2pct`).
   - Service-separated `N_BE`: `N_BE_global = null` (`no_global_dual_certificate_restricted_domain`) on ALL restricted arms; `N_BE_K` (full / excl-archive): `ID_mixed_M50` `Gen-Only-LPComp-L2N = 125 / 1`, `Bi-Pruner-L2N = 379 / 3`; `ID_primary_M120` `Bi-Pruner-L1 = 440 / 2`; `N_BE_stat_quality` vs Cold `T_cert_2pct` = `"Not dom."` (`r_total = 0.020102`).
2. **Exact Per-Target Node Reduction Table (`ID_mixed_M50`, `243 = 198 + 45` verified per target)**:
   - `sum_cold = 2,940` (`183.75`), `sum_pool = 2,016` (`126.00`), `sum_adapt = 1,773` (`110.81`) -> `total_node_reduction_pool_to_adapt = 243` = **`198`** (`p1a_mix_id_008`: `341 -> 143`, `+1` fixed binary) + **`45`** (`p1a_mix_id_013`: `125 -> 80`, `+1` fixed binary); `3/16` targets gained `+1` fixed binary. `ID_primary_M120`: `2,678 / 2,708 / 2,703` (`0` extra fixings); `OOD_demand_1p25x_M120`: `34 / 34 / 34`.
3. **Exact Execution Unit Core-Hour Ledger (from 367 raw receipt JSONs)**:
   - Stage 1 (`218` units): `4,773.54s` (`1.3260` core-hrs); Stage 2 (`5` units): `428.26s` (`0.1190` core-hrs); Stage 3 (`144` units): `18,218.88s` (`5.0608` core-hrs) -> **Total = `367` units, `23,420.68s` = `6.50574582 core-hours`**.
4. **Critical Calibration Coordinate Diagnostics (GPT-6 Pro §4.1 Confirmed 100%)**:
   - `F_primary_M120` (`n_cal=60, k=58, a_b=0.9424, a_c=3.5958, q_hat=1.0971, a_b*q_hat=1.0339 > 1`): `55/60` binary-controlled, **`5/60` continuous-controlled — ALL 5 (`ranks 56..60`, `100%`) at `y_i = 0, e_i = 0.0`!** Rank-58 pivot `p1a_prim_cal_037`: `continuous_score = 1.0971` (`e_13 = 0.0`, `mu_e = 8.4839`, `sigma_e = 2.1506`) vs `binary_score = 0.9305` (`raw_bin = 0.8770 < 1`).
   - `F_mixed_M50` (`n_cal=25, k=25, a_b=0.9319, q_adapt=0.9773, a_b*q_adapt=0.9108 < 1`): rank-25 pivot `p1a_mix_cal_002` binary `y_16` refined `0.9831 -> 0.5236`, new rank-25 `p1a_mix_cal_013` binary `y_20`.

---

## 3. Bounded `<= 3.0 core-hours` Track A `J / Y / YA` Cluster Trial (`phase1a_tracka_ya_trial_summary.json`)

**Protocol (strict GPT-6 Pro §4.4)**: Native `24/48/32`; reused exact frozen `phase1a_tracka_v1` `L1` predictor & `L2N` $y$-marginal (NO classifier swap, NO new CFM); fresh disjoint calibration (`60` Primary `20286000..59`, `25` Mixed `20296000..24`) & dev targets (`8` Primary `20287000..07`, `8` Mixed `20297000..07`); 60s reference cap; **30s unified arm deadline** (note: `14/96` runs up to `30.122s` before Commit 4B LP `time_limit` fix); `K=16` true CRN stream; **16 distinct randomized arm orders INCLUDING `Online-Cold`**. Total compute: **`1.158424 core-hours`** (`Stage 1: 0.6123`, `Stage 2: 0.0123`, `Stage 3: 0.5338`).

### 3.1 Geometry, Calibration & Exact Combinatorial Pruning (`8` fresh dev targets/family)
Frozen train-OOF `YA` scales: `F_primary` `(s_ind=0.9424, s_pair=1.2055, s_total=1.5839)`; `F_mixed` `(s_ind=0.9319, s_pair=1.1949, s_total=2.1401)`. Pairs $\mathcal{P}(C)$ derived strictly from public facility coordinates via permutation-equivariant greedy NN matching.

| Family | Geom | `q_hat` (pool -> adapt) | Fixed `y` (mean) | Active Agg Rows (mean) | Pair `>=1` (mean) | Comb. Pruned% (med / mean) | Log2 Red. (mean) | `cold_opt` in `R` | `any_K2` in `R` | $\hat{\rho}$ (`L2N`) |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `F_primary` (`n_cal=60`) | `J` | `1.0407 -> 1.0407` | `0.00` | `0.00` | `0.00` | `0.0% / 0.0%` | `0.00` | `100.0%` | `100.0%` | `1.000` |
| `F_primary` (`n_cal=60`) | `Y` | `0.9342 -> 0.9342` | **`4.00`** (`16.7%`) | `0.00` | `0.00` | **`93.75% / 88.57%`** | `4.00` | `75.0%` | `87.5%` | `0.551` |
| `F_primary` (`n_cal=60`) | `YA` | `1.4337 -> 1.3786` | `0.00` | **`8.25`** | **`6.125`** | **`97.79% / 97.53%`** | **`5.70`** | **`100.0%`** | **`100.0%`** | `0.552` |
| `F_mixed` (`n_cal=25`) | `J` | `1.0786 -> 1.0786` | `0.00` | `0.00` | `0.00` | `0.0% / 0.0%` | `0.00` | `87.5%` | `100.0%` | `1.000` |
| `F_mixed` (`n_cal=25`) | `Y` | `0.9478 -> 0.9478` | `0.38` (`1.6%`) | `0.00` | `0.00` | `0.0% / 15.63%` | `0.38` | `100.0%` | `100.0%` | `0.919` |
| `F_mixed` (`n_cal=25`) | `YA` | `1.5439 -> 1.5439` | `0.00` | **`3.00`** | **`1.000`** | **`67.46% / 66.90%`** | **`1.94`** | **`100.0%`** | **`100.0%`** | `0.797` |

### 3.2 Verbatim 6-Arm Dev Results (`100%` `hit_K_2pct`, `0%` fallback across all 96 arm runs)

| Arm | `F_primary` Wall Mean/Med (s) | `F_primary` $T_{K_{0.02}}$ Mean/Med (s) | `F_primary` Nodes Mean/Med | `F_mixed` Wall Mean/Med (s) | `F_mixed` $T_{K_{0.02}}$ Mean/Med (s) | `F_mixed` Nodes Mean/Med |
|---|---:|---:|---:|---:|---:|---:|
| `Online-Cold` | `20.96 / 19.03` | `7.46 / 7.04` | `184.9 / 109.0` | **`17.29 / 15.85`** | `6.04 / 6.13` | `144.0 / 96.0` |
| `J-Cut-Only` | `21.18 / 18.17` | `7.45 / 7.31` | `175.4 / 103.0` | `18.32 / 17.03` | `5.38 / 4.64` | `140.6 / 90.0` |
| `Y-Cut-Only` | **`18.88 / 18.77`** | `6.77 / 6.68` | **`126.6 / 96.5`** | `17.30 / 15.71` | `6.02 / 5.88` | `142.5 / 90.0` |
| `YA-Cut-Only` | `19.01 /` **`15.15`** | **`1.20 / 1.18`** | `164.0 /` **`94.0`** | `20.48 / 19.00` | **`1.08 / 1.07`** | `144.1 / 107.0` |
| `FullDom-Qy-LPComp` | `23.84 / 22.37` | **`0.78 / 0.79`** | `141.1 / 109.0` | `19.97 / 19.19` | **`0.50 / 0.49`** | **`138.8 / 96.0`** |
| `YA-Qy-LPComp` | `20.65 / 17.61` | `0.91 / 0.88` | `143.5 / 94.0` | `22.09 / 20.74` | `0.68 / 0.70` | `141.8 / 107.0` |

**Honest §4.4 Screening Gate Takeaway**:
- **Primary (`n_cal=60`)**: `Y-Cut-Only` cuts `J` wall by **`+10.87%`** and nodes by **`-27.80%`**; `YA-Cut-Only` cuts `Online-Cold` $T_{K_{0.02}}$ by **`+83.88%`** (`7.46s -> 1.20s`, **6.2× faster** with ZERO generator calls!) and wall by **`+9.30%`**; `YA-Qy-LPComp` beats `FullDom-Qy-LPComp` by **`+13.38%`** wall (`-3.19s` mean, `-2.58s` med), though `FullDom-Qy-LPComp` stays `0.13s` faster on $T_{K_{0.02}}$ (`0.78s` vs `0.91s`) due to `YA` LP-build/projection overhead.
- **Mixed (`n_cal=25`)**: `YA-Cut-Only` cuts $T_{K_{0.02}}$ by **`+82.16%`** (`6.04s -> 1.08s`, **5.6× faster**!), but dense 24-variable total-cardinality rows slow full MILP wall time by **`-18.43%`** (`20.48s` vs `17.29s`) and `YA-Qy` vs `FullDom-Qy` by **`-10.63%`** (`22.09s` vs `19.97s`) without cutting nodes (`144.1` vs `144.0`). Neither arm hits the `20%` capped wall-clock screening threshold across both families simultaneously — while the **`Y` vs `YA` max-block trade-off** (sparse bound fixings vs dense total-cardinality rows) is now completely illuminated!

---

## 4. Phase 1A Track B Honest Paper 1 Residual Arena (`phase1a_trackb_residual_summary.json`)

**Protocol**: Strictly read-only `SC-OLH-KG/v2_or` (`v2_or` SHA-256 prefix `278f6f6669ae`); 16-manifest exclusion audit verified **101** Paper 1 inventory task hashes & all 7 Paper 1 inventory seeds (`[1101, 2101, 5101, 6101, 8101, 2611201, 4611201]`), **0** collisions; native `H=48` (`d=96`); strictly pre-decision $\phi(C)$ (`0` `_law` access); `M120` (`60/60`, `q_hat = 3.8373`, `k=58`, `1` unverified witness preserved as `+inf`, `0%` post-hoc infeasible witness) & `M20` (`10/10`, `q_hat = +inf`); `8 ID` + `8 OOD (shift_scale=1.6)` × `3` seeds = `24` runs/cell (`1,392` total runs, `76` search calls + exact binomial gate `delta_verify=0.05` + `4,000`-rep audit, `0` `NOT_CERTIFIED -> INFEASIBLE`, `MetricAvailability.NOT_AVAILABLE` for global opt, labeled `reference_quality_retention`). Reported cluster compute: `1.3972` core-hrs (Codex noted Stage-1 timer omitted task-pool construction & witness truth audit).

### Verbatim 7-Row Residual Table (`M120`, `equal_total_archive`, `L2A`, `24` runs/cell across `8` tasks)

| Arm | ID Cert% [95% CI] | ID FC% | ID SaveVsAnc | ID Paired $\Delta$KG (`t_p`, WTL/8) | OOD Cert% | OOD SaveVsAnc | OOD Paired $\Delta$KG (`t_p`, WTL/8) | Wall(s) | Upd/Exp/Shift |
|---|---|---:|---:|---|---:|---:|---|---:|---|
| 1. `Cold-Cascade-KG` | `100% [85.8,100]` | `0.0%` | `+0.0268` | `-0.0034 (0.930, 2-0-6)` | `100%` | `-0.0021` | `-0.0231 (0.253, 2-0-6)` | `3.27` | `0 / 0.00 / 0.000` |
| 2. `Full-CA-TS` | `95.8% [78.9,99.9]` | `0.0%` | `+0.0328` | `+0.0027 (0.923, 3-0-5)` | `100%` | `+0.0120` | `-0.0090 (0.599, 4-0-4)` | `2.64` | `0 / 0.00 / 0.000` |
| 3. `Full-Warm-Cascade-KG` | `100% [85.8,100]` | `0.0%` | `+0.0301` | `+0.0000 (1.000, 0-8-0)` | `100%` | `+0.0210` | `+0.0000 (1.000, 0-8-0)` | `3.43` | `0 / 0.00 / 0.000` |
| 4. `P1-Backend + R(C)` | `100% [85.8,100]` | `0.0%` | `+0.0539` | `+0.0238 (0.603, 4-0-4)` | `100%` | `+0.0085` | `-0.0125 (0.513, 4-0-4)` | `3.65` | `0 / 0.08 / 0.000` |
| 5. `P1-Backend + Q(.|C)` | `100% [85.8,100]` | `0.0%` | `+0.0544` | `+0.0243 (0.523, 3-0-5)` | `100%` | `+0.0137` | `-0.0073 (0.552, 3-0-5)` | `3.48` | `0 / 0.00 / 0.000` |
| 6. `P1-Backend + Static(R,Q)` | `100% [85.8,100]` | `0.0%` | `+0.0519` | `+0.0217 (0.631, 2-0-6)` | `100%` | `+0.0076` | `-0.0133 (0.236, 2-0-6)` | `3.79` | `0 / 0.00 / 0.000` |
| 7. `P1-Backend + Joint-Dyn(R,Q)` | `100% [85.8,100]` | `0.0%` | `+0.0611` | `+0.0309 (0.561, 3-0-5)` | `95.8%` | `+0.0207` | `-0.0002 (0.981, 2-0-6)` | `3.84` | `5.0 / 0.21 / 0.152` |

*(Equal-train-subset `M120 ID`: `Full-CA-TS +0.0485`, `Full-Warm-KG +0.0360 [FC 4.2%]`, `L2A Joint-Dyn +0.0611 [dKG=+0.0250, t_p=0.500, 4-0-4]`. `M20 equal_total`: `Full-CA-TS +0.0601 ID / +0.0246 OOD` and `Full-Warm-KG +0.0578 ID / +0.0151 OOD` outperform `L2A Joint-Dyn +0.0494 / +0.0181` due to the 50/50 split penalty + `q_hat=+inf`. All CPU `N_BE` = `"Not dom."`.)*

**Honest Verdict**: **INCONCLUSIVE / NO CONFIRMED RESIDUAL SUPERIORITY OVER FULL PAPER 1** (explicitly overriding the JSON's point-estimate-only `headline` string flagged by Codex). Notably, `Joint-Dyn(R,Q)` did show genuine online causality (`5.0` updates, `0.21` expansions, `0.133–0.152` shift) rescuing OOD `L2A` from Static's `+0.0076` back to `+0.0207`, but did not statistically beat intact `Full-Warm-Cascade-KG` or `Full-CA-TS`.

---

## 5. Phase 1A Track C 56D Constrained Rover Micro-Gate (`phase1a_trackc_gate_summary.json`)

**Protocol (strict GPT-6 Pro §6.3)**: `30` 2D B-spline control points, fixed endpoints -> **`56` free dims** in `[0,1]^56`; pure black-box `(obj, con)` oracle (`MetricAvailability.NOT_AVAILABLE`); `M_src = 40` (`20 trn / 20 cal`), **`8` dev targets × `200` joint queries**; proper 4-step train-time `Shuffled-Context-NegCtrl`; total compute **`0.189401 / 2.0 core-hours`**.

| Arm (Primary `Q = L2N` via 5-fold train CV) | Feas% `50 / 100 / 200` | CappedObj `50 / 100 / 200` | FeasOnlyObj `200` | RefHit% `50 / 200` | OnlineWall(s) | Upd/Exp/Shift |
|---|---|---|---:|---|---:|---|
| 1. `Sobol-Random` | `12.5 / 12.5 / 12.5%` | `5.478 / 5.478 / 5.477` | `1.814` | `0.0 / 0.0%` | `0.044` | `0 / 0.00 / 0.000` |
| 2. `Nearest-Context-Repair` | **`87.5`** `/ 87.5 / 87.5%` | **`2.138`** `/ 2.080 / 2.028` | `1.460` | `25.0 / 62.5%` | `0.051` | `0 / 0.00 / 0.000` |
| 3. `Unconditional-Gen` `[L2N]` | `75.0 /` **`100 / 100%`** | `2.628 /` **`1.434 / 1.351`** | `1.351` | `25.0 /` **`75.0%`** | `2.700` | `0 / 0.00 / 0.000` |
| 4. `SCBO` | `25.0 / 50.0 / 50.0%` | `4.922 / 3.899 / 3.772` | `1.543` | `0.0 / 12.5%` | `2.333` | `0 / 0.00 / 0.000` |
| 5. `Contextual-Static-RQ` `[L2N]` | `37.5 / 37.5 / 37.5%` | `4.310 / 4.281 / 4.254` | `1.343` | `0.0 / 25.0%` | `2.662` | `0 / 0.00 / 0.000` |
| 6. `Contextual-Dynamic-RQ` `[L2N]` | `37.5 / 37.5 / 37.5%` | `4.307 / 4.279 / 4.253` | **`1.340`** | `0.0 / 25.0%` | `3.113` | `23.0 / 6.88 / 0.163` |
| 7. `Shuffled-Context-NegCtrl` `[L2N]` | `62.5 / 62.5 / 62.5%` | `3.178 / 3.153 / 3.126` | `1.402` | `12.5 / 37.5%` | `2.677` | `0 / 0.00 / 0.000` |

**Honest Verdict**: **MICRO-GATE `FAIL` (`4/6` criteria pass, Criteria 3 & 4 fail -> STOP 8 core-hour expansion per §6.1/§6.3).** High-dim conditioning (`dim(phi)=57`) with `M_trn=20` across 4 reference homotopy corridors overfits relative to `Unconditional-Gen` (`100%` feas) and `Nearest-Context-Repair` (`87.5%`), and unimodal box `R_0(C)` inflates to `0.9710` width.

---

## 6. Strategic OR Decision Questions for GPT-6 Pro Max (Round 4 Review -> Phase 1B Convergence)

Please review Commits `4A (c40398b8) -> 4B (HEAD)` and the 4 verified JSONs above, and provide concrete verdicts on 4 focused questions:

1. **Formal P1-1..P1-6 Closure & Derived `v1p1` Audit**: Do you formally sign off on closing all 6 Round-3 P1s (plus Commit 4B's post-Codex monotonicity, length-guard, LP-deadline, and Track B `delta_verify` parity fixes)?
2. **Track A Geometry Freeze for Phase 1B (`Y` vs `YA` vs `Y + Pair-Only`) & Dynamic Update**:
   - Our `J / Y / YA` diagnostic revealed TWO crystal-clear mechanisms: (a) removing continuous $e$ unlocks sparse single-variable fixing (`Y`: `4.0/24` fixed, `-27.8%` nodes, `+10.9%` wall vs `J`); (b) adding pair + total rows (`YA`) cuts cut-only $T_{K_{0.02}}$ by **`5.6×–6.2×`** (`+82%–84%`) with `100%` cold-opt retention and `+13.4%` wall for `YA-Qy-LPComp` vs `FullDom-Qy-LPComp` on `F_primary`, YET dense total-cardinality rows slow full MILP by `-18.4%` on `F_mixed` (`n_cal=25`) AND `max{S_ind, S_pair, S_total}` turns off individual fixing (`0.00` vs `4.00`)!
   - Before launching Phase 1B (`n_test = 72`, `>= 4` outer archives), should we: (i) freeze **`Y` (sparse binary-only)** and **`YA-PairOnly` (binary + sparse 2-variable pair rows ONLY, dropping the dense 24-var total-cardinality row)** — or run ONE final `<= 1.0 core-hour` screen comparing `Y` vs `YA-PairOnly` vs `YA` before locking Phase 1B; AND (ii) how should we instantiate a **genuine dynamic bidirectional arm** on Track A (e.g., adaptive solver-feedback cut relaxation / online generator refinement under a shared 30s wall-clock budget, or active-binding OOD monotone expansion)?
3. **OR Portfolio Convergence (Honest Cross-Track Synthesis)**:
   - Track B (`1.40 core-hrs`) showed honest inconclusive/neutral residual gain over intact Paper 1, and Track C (`0.19 core-hrs`) cleanly failed its micro-gate on unimodal high-dim black-box conditioning.
   - Do you endorse locking **Track A (two-stage stochastic MILP)** as the **primary Phase 1B confirmation & OR theoretical anchor** (centering on *set-level near-optimal retention*, *upper-bound-dominated adaptive witness budget governance*, *combinatorial localization geometry vs LP-completion solver physics*, and *certified statistical-quality stopping* cleanly demarcated from ConPaS 2024 and Clarke–Stellato 2026), while retaining **Track B & Track C as honest pre-registered boundary-of-validity / negative-control sections** (spending zero additional cluster budget on Track B/C)?
4. **Exact Phase 1B Launch Gate**: If you endorse Question 3, please confirm the exact frozen Track A Phase 1B specification (`n_test = 72` per family, `>= 4` outer archive resamples, active-binding OOD slice, randomized arm order incl. `Online-Cold`, exact fixed 3-hypothesis Holm family, `T_K` / `T_stat_quality` / `T_global_cert` + service-separated `N_BE`) so Round 5 can execute cleanly!
