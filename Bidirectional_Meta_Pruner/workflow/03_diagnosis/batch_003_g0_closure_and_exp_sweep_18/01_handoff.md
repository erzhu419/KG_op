# Round 3 Handoff — G0 Final Closure, Pilot-48 Backfill, Option-B 18-Sweep & Full Phase 1A Track A Diagnostic Campaign (`phase1a_tracka_v1`)

> **Date**: 2026-11-29  
> **Project**: Paper 2 — `Bidirectional_Meta_Pruner` (*Operations Research* regular paper target)  
> **GitHub Repo & Dedicated Branch**: `https://github.com/erzhu419/KG_op` · branch `paper2/bidirectional-meta-pruner`  
> **Immutable Commits on `paper2/bidirectional-meta-pruner`** (strictly inside `Bidirectional_Meta_Pruner/`, ZERO Paper 1 files staged or modified):
> - G0 Closure + Pilot-48 Backfill + Option-B Sweep-18: `56d7b456d9516aff306ef3a6d7e4c6823afec307`
> - Phase 1A Track A Adapter, Unit Tests & Cluster Runner (`source_commit` stamped in all Stage-1/2/3 governance records): `8a71e4eb1a9d4eb0b97a04e007c29185b4727ad8`
> - Phase 1A Track A Summary JSON & Updated ROADMAP: `7014959d0f2844bc60e9877aedfa0891e8e40636`
> - Compare link from Round 2 (`7d12f6ce`) to `7014959d`: https://github.com/erzhu419/KG_op/compare/7d12f6ceea30fbd9448bd73580b8c638c1f682d7...7014959d0f2844bc60e9877aedfa0891e8e40636

---

## 0. Executive Summary & Verifiable Artifact Manifest

Every single item from GPT-6 Pro Round-2 Review (`reviews/20261129_0243_round2_g0_signoff_and_pilot_gpt6pro_review.md` §2–§6) has been executed, audited by Tier-1 Codex (`gpt-6.2-sol`, `read-only`), and pushed to `paper2/bidirectional-meta-pruner`:

| Artifact (on branch `paper2/bidirectional-meta-pruner`) | Commit | Bytes | SHA-256 |
|---|---|---:|---|
| `Bidirectional_Meta_Pruner/experiments/phase1a_tracka_pilot_48_backfill_metrics.json` | `56d7b456` | 156,286 | `19580259facbb117e2220ff58fd1edefd22fc5b00ecd1ea34186cfecba377e5d` |
| `Bidirectional_Meta_Pruner/experiments/phase1a_tracka_exp_sweep_18_summary.json` | `56d7b456` | 127,398 | `433087ae1fd6d932c9a7aa1398f81e35fc76638a8aeddb2ac6af6bfeca2cf210` |
| `Bidirectional_Meta_Pruner/experiments/phase1a_tracka_summary.json` | `7014959d` | 271,914 | `40c0009c38355d9c07c885bf7817d4fe31b3071ad6cd379ab0510a72710f6dc3` |

**Core Headline Findings (Zero Spin — Both Wins and Honest Failure Domains Reported Verbatim)**:
1. **G0 Closure Verified**: Round-2 §2.2 witness-cache exact raw float64 matching, §2.3 `FULL_POINT` exact equality & cross-context `is_superset_domain` binding, §2.4 `BidirectionalLoop` receipt plumbing & `effective_cost_per_returned_sample` sync, and `v1.2.2` doc header alignment are all closed (**44/44 pytest PASSED**, Tier-1 Codex `read-only` **0 P0 defects**).
2. **Genuine Primal Discovery Window Confirmed (§3.2)**: Zero-resolve backfill of all 48 Pilot-48 raw JSONs proves $H_{2\%}(U_{\mathrm{ref}}) = T_{K_{0.02}} = T_{\mathrm{cert},0.02} = T_{\mathrm{gap},0.02}$ on **12/12** primary instances (`10.323s` median for `xi=0.03`, `7.882s` for `xi=0.12`, root bound gap `0.217%`/`0.286%`).
3. **Option-B 18-Instance Expansion Sweep (§3.5)**: Honoring the single-bounded-sweep discipline (`0.0786` core-hrs, `18/18` solved `<30s`), `0/3` cells reached $\ge 4/6$ instances with $f_{\mathrm{int}} \ge 0.20$; `eb0p40_lE2p5` had the strongest interior behavior (`f_int=0.133`, `4/6 > 0`, `open_frac=0.625`, `T_K_2pct=5.076s`). We therefore froze **`F_primary`** (`g1p35_lF2p5_xi0p03`, discrete-dominant) + **`F_mixed`** (`g1p35_lF2p5_xi0p03_eb0p40_lE2p5`, mixed-expansion contrast) as co-primary Phase 1A Track A families.
4. **Full Phase 1A Track A Diagnostic Campaign (`phase1a_tracka_v1`, `6.5057` core-hrs = `3.6%` of 180 core-hr cap, `218` Stage-1 / `5` Stage-2 / `144` Stage-3 units verified on `node001–node006`, Paper 1 `stat` unchanged)**:
   - **Quantile-Adaptive Witness Refinement (§4.2–4.3)** achieves the **exact same calibrated $\hat{q}$** as Uniform Hybrid (`180s` cap) at **11.4×–21.3× lower witness cost** (`6.29s` vs `72.00s` on `F_mixed_M50` with 2 Short-MIP calls; `8.58s` vs `183.10s` on `F_primary_M120` with 1 Short-MIP call).
   - **Genuine Bidirectional Complementarity on `ID_mixed_M50`** (where $q_b = 0.9107 < 1.0$ activates `12.5%` median binary fixing):
     - Deterministic B&B nodes drop **`-39.7%`** (`Target-Only`: `183.75` mean / `87.0` med -> `FullDom-WarmStart`: `179.88–183.75` / `87.0` -> `Cut-Only-Pool`: `126.00` / `47.0` -> `Cut-Only-AdaptiveHybrid` & `Bi-Pruner`: **`110.81` / `47.0`**) with **`100.0%` (16/16) `K_0.02` retention** (`0%` fallbacks, fixed-$N$ unbiased $\hat{\rho} \in [0.451, 0.594]$).
     - Simultaneously, Stalagmite (`L2-Neural CFM`) slashes same-quality discovery time $T_{K_{0.02}}$ by **15.1×** (`4.770s` Cold / `4.377s` Cut-Only -> **`0.315s`** `Bi-Pruner-L2N`).
     - Marginal witness refinement (`q_adapt=0.9773` vs `q_pool=0.9831`, `+3.76s`) genuinely fixes `+1` extra binary on 3/16 targets, saving `198` and `45` deterministic B&B nodes (`126.00 -> 110.81`, `-12.1%`, raw `N_BE^W = 5`).
   - **Decisive §5.2 Structural Control (`Gen-Only-LPComp` vs `Gen-Only`)**: Generating binary $y$ + **metered Fixed-$y$ LP Completion** (`~0.11–0.13s/unique y`, billed strictly in `subsolve_sec` with `verification_sec = 0.0`) **strictly dominates generating raw $(y,e)$ for primal discovery**, boosting `K_0.02` hit rate from `37.5%–75.0%` -> **`93.8%–100.0%`** across BOTH `ID_primary` and `ID_mixed` (`T_K_2pct` = **`0.217s–0.269s`** for `L2N`, median gap `0.75%–0.84%`, paired objective gain `+156 to +237`).
   - **Honest Failure Domain on `ID_primary_M120` & OOD Stress Recovery**:
     - On `ID_primary_M120` (`xi=0.03` near-substitute pairs), single-mode axis-aligned `MixedBoxCutDomain` yields $q_b = a_b \hat{q} = 0.9424 \times 1.0971 = 1.0339 \ge 1.0$, fixing **`0%` binaries** (`nodes_mean = 169.81` vs `167.38` Cold) — exposing why unimodal single-box cuts saturate on near-substitute pairs! Meanwhile, `Bi-Pruner-L2N` still slashes $T_{K_{0.02}}$ by **78.8×** (`7.693s -> 0.098s`).
     - On `OOD_demand_1p25x` (`1.25x` frozen-network demand stress, `open_frac=0.958`), `Gen-Only` collapses to **`0.0%` `K_0.02` hit rate** (`30.8%–145.1%` gap), whereas `Bi-Pruner` recovers **`100%` `K_0.02` hit rate** (`2.86e-6` median gap) within `<4%` wall-clock of Cold HiGHS.
   - **Self-Caught Measurement-Order & Identical-`q_hat` Noise Caveat (Explicit Audit Flag)**:
     - On cells where `q_pool == q_adapt == q_unif` (`ID_primary_M50/M120`, `OOD_demand_1p25x_M50/M120`), cut domains are bit-identical, so raw wall-clock differences (`~0.4–0.9s`, ~2–5%) across sequential arms on shared cluster nodes reflect CPU load jitter (and on 1/16 60s-timeout target, 5 nodes at cutoff), NOT algorithmic speedup! True deterministic $N_{\mathrm{BE}}^W$ on identical-`q_hat` cells is **`+inf` (`Not dom.`)**, and we explicitly recommend **randomized/interleaved arm execution order** + an identical-`q_hat` guard in `aggregate` for Phase 1B!

---

## 1. G0 Final Closure Audit (`commit 56d7b456` + `8a71e4eb`)

| Round-2 Item | Code Fix & Regression Test | Status |
|---|---|---|
| **§2.2 Witness Cache Aliasing** | `src/benchmarks/track_a_2sp_cflp.py`: replaced 12-decimal rounded `_sha256_arrays` cache key with exact raw IEEE-754 float64 `(cand_exact.shape, cand_exact.tobytes())` (canonicalizing only `-0.0 -> +0.0`), `isfinite` + `np.array_equal` check + `ver.subject_payload` verification + exact `subject_hash_exact`. Regression test `test_gpt6pro_round2_witness_cache_exact_match_counterexample` reproduces exact $A=(1,0), B=(1,4\times10^{-13})$ counterexample and proves 2 independent verifications & rejection of $B$. | **CLOSED** |
| **§2.3 Narrow-Interface Guards** | `src/stalactite/monotone_relaxation.py`: `is_excluded_by_hard_cuts` now enforces exact `np.array_equal` + `isfinite` (closes `-5e-10` vs `0.0`); `is_superset_domain` now binds `dim`, `variable_types`, `instance_hash`, `semantic_coordinate_map` (closes binary-vs-continuous cross-context bug). Verified by `test_gpt6pro_round2_hard_cut_exact_point_cross_context_superset_and_loop_receipts`. | **CLOSED** |
| **§2.4 Diagnostics Plumbing** | `src/rendezvous/bidirectional_loop.py` propagates `n_failed_projections_total`, `all_in_domain_every_step`, `rejection_exhausted_steps`, `projection_receipts` (even across stalagmite empty-return fallback) into `BidirectionalRunResult.metadata`. `L1/L2A/L2N` (including MCMC path) sync `effective_cost_per_returned_sample` with outer `wall_sec` (`+inf` on 0 samples). Fixed-$N$ `estimate_region_mass` wired live in Stage 3 (`N=256/1024`). | **CLOSED** |
| **§4.1 Doc & Version Alignment** | Unified headers to `v1.2.2` across `README.md`, `02`, `03`, `05`, `workflow/ROADMAP.md`; corrected `root_gap -> root_bound_gap_to_final_incumbent`. | **CLOSED** |
| **Verification** | `44/44` pytest PASSED in `11.24s` (including 4 new Phase 1A adapter tests in `tests/test_phase1a_tracka_adapter.py`). Tier-1 Codex `read-only` audit on Phase 1A code + JSONs: **0 P0** (confirmed zero Stage-2 leakage, zero `L_ref` leakage, honest `is_restricted_domain=True`/`dual_bound=None`, exact §5.2 `subsolve_sec` with `verification_sec=0.0`, witness dominance, fixed-$N$ $\hat{\rho}$). *(Note: Codex flagged pre-existing uncommitted local working-tree edits in `../SC-OLH-KG/` outside our branch; `git diff --name-only 7d12f6ce..7014959d` touches ZERO files outside `Bidirectional_Meta_Pruner/` and remote Paper 1 `stat` timestamps are bit-identical.)* | **VERIFIED** |

---

## 2. Pilot-48 Zero-Resolve Backfill & Option-B 18-Instance Expansion Sweep

### 2.1 Pilot-48 Zero-Resolve Backfill (`phase1a_tracka_pilot_48_backfill_metrics.json`, `0` re-solves)
All 48 remote raw JSONs verified (`pool_truncated_at_32_count = 0`, `max_pool_size = 8`, `repeat_hash_callback_count_primary_12 = 0`):

| Primary Cell (`e_bar=0.20*K_i, lE=1.0`, $n=6$) | `solve_wall` med (s) | $H_{2\%}(U_{\mathrm{ref}})$ med (s) | $T_{K_{0.02}}$ med (s) | $T_{\mathrm{cert},0.02}$ med (s) | $T_{\mathrm{gap},0.02}$ med (s) | `root_bound_gap_to_final_incumbent` med | $R_E$ med | $f_{\mathrm{int}}$ med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `g1p35_lF2p5_xi0p03` | `18.842` | `10.323` | `10.323` | `10.323` | `10.323` | `0.002168` (`0.217%`) | `1.000` | `0.000` |
| `g1p35_lF2p5_xi0p12` | `15.657` | `7.882` | `7.882` | `7.882` | `7.882` | `0.002865` (`0.286%`) | `1.000` | `0.000` |

Because the root dual bound is already within `0.22%–0.29%` of the final optimum, HiGHS spends its first `~8–10s` purely on **primal discovery** (`H_2pct_U_ref == T_K_2pct == T_cert_2pct == T_gap_2pct` on `12/12` instances).

### 2.2 Option-B 18-Instance Paired Expansion Sweep (`phase1a_tracka_exp_sweep_18_summary.json`, `run_id=pilot18_exp_sweep_v1`)
Fixed `I=24, J=48, S=32, gamma=1.35, lambda_F=2.5, xi=0.03, e_bar=0.40*K_i`, 6 new disjoint dev seeds `20270100..20270105` × `lambda_E in {2.5, 4.0, 5.5}` (`0.0786` core-hrs, `peak_rss <= 517.6 MB`, bit-identical pairing & pairwise non-dominance `18/18` verified):

| Cell (`eb0p40`) | Closed `<60s` | `solve_wall` med (s) | $T_{K_{0.02}}$ med (s) | Nodes med | `open_frac` med | $R_E$ med | $f_{\mathrm{low}} / f_{\mathrm{int}} / f_{\mathrm{high}}$ med | `#(f_int >= 0.20)` / `>0` | `lp_verify` med (s) | `lp_comp` med (s) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `lE=2.5` | `6/6` | `16.716` | **`5.076`** | `38.0` | `0.625` | `0.904` | `0.000 / 0.133 / 0.867` | `1/6` / `4/6` | `0.0229` | `0.1066` |
| `lE=4.0` | `6/6` | `16.076` | `2.360` | `6.0` | `0.833` | `0.098` | `0.859 / 0.051 / 0.050` | `0/6` / `6/6` | `0.0245` | `0.1295` |
| `lE=5.5` | `6/6` | `13.456` | `2.249` | `6.0` | `0.875` | `0.000` | `1.000 / 0.000 / 0.000` | `0/6` / `1/6` | `0.0250` | `0.1295` |

Honoring GPT-6 Pro §3.5's single-bounded-sweep discipline (no further parameter tuning), we locked **co-primary families**: `F_primary` (`g1p35_lF2p5_xi0p03`, `eb0p20_lE1p0`, discrete-dominant) + `F_mixed` (`g1p35_lF2p5_xi0p03_eb0p40_lE2p5`, mixed-expansion contrast).

---

## 3. Full Phase 1A Track A Diagnostic Campaign (`phase1a_tracka_v1`, `phase1a_tracka_summary.json`)

**Execution & Budget Accounting**:
- **Cluster**: `node001–node006`, `vram=0`, `OMP/MKL/OPENBLAS=1`, `torch.set_num_threads(1)`, isolated venv `bmp-py310-20261129` (`highspy 1.16.0`, `numpy 2.2.6`, `scipy 1.15.3`, `torch 2.5.1+cu121`).
- **Disjoint Seeds**: `F_primary` train `20280000..59` (60), cal `20281000..59` (60), ID `20285000..15` (16), OOD `1.25x` paired on identical frozen ID networks (16); `F_mixed` train `20290000..24` (25), cal `20291000..24` (25), ID `20295000..15` (16).
- **Compute**: Stage 1 (`218` MILPs) = `1.3260` core-hrs, Stage 2 (`5` configs) = `0.1190` core-hrs, Stage 3 (`144` target units) = `5.0608` core-hrs -> **Total = `6.5057` core-hrs** (`3.6%` of 180 core-hr Track A cap; `all_governance_ok = true`, `raw_directories_downloaded = 0`).

### 3.1 Stage-1 Cold References (`218` instances across 7 roles)

| Role | $n$ | Optimal (`<60s`) | `wall_sec` med (s) | $T_{K_{0.02}}$ med (s) | $T_{\mathrm{cert},0.02}$ med (s) | Nodes med | `open_frac` med | $R_E$ med | $f_{\mathrm{int}}$ med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `primary_train` | 60 | `98.3%` | `17.858` | `7.560` | `7.560` | `34.0` | `0.750` | `1.000` | `0.000` |
| `primary_cal` | 60 | `98.3%` | `17.402` | `7.868` | `7.868` | `43.0` | `0.750` | `1.000` | `0.000` |
| `primary_id` | 16 | `93.8%` | `17.429` | `7.693` | `7.693` | `63.0` | `0.750` | `1.000` | `0.000` |
| `primary_ood_1p25x` | 16 | `100.0%` | `17.778` | `0.789` | `0.796` | `1.0` | `0.958` | `1.000` | `0.000` |
| `mixed_train` | 25 | `100.0%` | `20.880` | `7.134` | `8.092` | `75.0` | `0.667` | `0.880` | `0.125` |
| `mixed_cal` | 25 | `100.0%` | `23.461` | `9.743` | `9.898` | `95.0` | `0.667` | `0.899` | `0.071` |
| `mixed_id` | 16 | `100.0%` | `26.161` | `4.770` | `5.194` | `87.0` | `0.646` | `0.881` | `0.065` |

### 3.2 Stage-2 Model Fitting & Witness Calibration (`Pool` vs `Quantile-Adaptive Hybrid` vs `Uniform Hybrid`)
Models (`L1ParametricLaw` equivariant item+global mode `encode_fn=None`, `L2AnalyticGMM`, `L2NeuralCFM` `latent_r=6`) and OOF `(a_b, a_c)` scales were frozen strictly on `train[:M_trn]` only; calibration ran strictly on `cal[:M_cal]` with `r=0.02, delta_cut=0.05, beta_cal=0.05, short_mip=2.0s`:

| Config | $M_{\mathrm{trn}}/M_{\mathrm{cal}}$ | Train-OOF $(a_b, a_c)$ | Pool $\hat{q}$ (`sec`) | Quantile-Adaptive $\hat{q}$ (`runs`, `sec`) | Uniform Hybrid $\hat{q}$ (`sec`) | $q_b = a_b \hat{q}_{\mathrm{adapt}}$ | EB (`MODEL_BASED`) |
|---|---|---|---:|---:|---:|---:|---:|
| `F_primary_M8` | `4/4` | `(0.9505, 3.8517)` | `+inf` (`0.31s`) | `+inf` (`0`, `0.31s`) | `+inf` (`17.82s`) | `+inf` | `2.3571` |
| `F_primary_M20` | `10/10` | `(0.9314, 4.1779)` | `+inf` (`1.27s`) | `+inf` (`0`, `1.27s`) | `+inf` (`40.23s`) | `+inf` | `1.9717` |
| `F_primary_M50` | `25/25` | `(0.9479, 3.9058)` | `2.2333` (`2.42s`) | `2.2333` (`1`, `7.40s`) | `2.2333` (`89.57s`) | `2.1170` | `—` |
| `F_primary_M120` | `60/60` | `(0.9424, 3.5958)` | `1.0971` (`6.02s`) | `1.0971` (`1`, `8.58s`) | `1.0971` (`183.10s`) | `1.0339` ($\ge 1$) | `—` |
| `F_mixed_M50` | `25/25` | `(0.9319, 2.5389)` | `0.9831` (`2.53s`) | **`0.9773`** (`2`, **`6.29s`**) | `0.9773` (`72.00s`) | **`0.9107`** ($<1$) | `—` |

**Takeaway**: Under GPT-6 Pro §4.2 Upper-Bound Dominance, **Quantile-Adaptive Hybrid matches Uniform Hybrid bit-for-bit on $\hat{q}$ across all 5 configs while cutting total witness time by 11.4× (`F_mixed_M50`) to 21.3× (`F_primary_M120`)**!

### 3.3 Stage-3 Key Attribution Table A — `ID_mixed_M50` ($n=16$, Active Binary Fixing `12.5%`, `q_b=0.9107`)
- **Stalactite Geometry & Fixed-$N$ Mass (`N=256`)**: `binary_fixing_fraction = 0.125` (median 3/24 fixed), `cold_opt_in_R = 87.5%`, `any_pool_K2pct_in_R = 93.75%`, actual restricted-MILP `K_2pct_retained = 100.0%` (`0%` fallbacks), unbiased fixed-$N$ $\hat{\rho}$ (`AdaptiveHybrid`): `L1 = 0.594`, `L2A = 0.451`, `L2N = 0.533`.

| Arm | Cert. Level | Wall med / mean (s) | $T_{K_{0.02}}$ med (s) | `hit_K_2pct` | `rel_gap` med | Nodes med / mean | `ws_acc` | `N_BE` (full / excl-arch) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Target-Only` (Cold HiGHS) | Global `1e-4` | `26.161 / 26.866` | `4.770` | `100%` | `9.6e-5` | `87.0 / 183.75` | — | baseline |
| `Static-Prior` (NN WS) | Global `1e-4` | `26.940 / 28.476` | `0.822` | `100%` | `9.6e-5` | `87.0 / 183.75` | `100%` | `Not dom.` (`TK2: 313`) |
| `FullDom-WarmStart-L1` | Global `1e-4` | `27.367 / 28.473` | `0.489` | `100%` | `9.6e-5` | `87.0 / 183.75` | `100%` | `Not dom.` (`TK2: 272`) |
| `FullDom-WarmStart-L2A` | Global `1e-4` | `25.965 / 27.754` | `1.416` | `100%` | `9.6e-5` | `87.0 / 179.88` | `100%` | `Not dom.` (`TK2: 353`) |
| `FullDom-WarmStart-L2N` | Global `1e-4` | `26.494 / 27.211` | `0.341` | `100%` | `9.6e-5` | `87.0 / 183.75` | `100%` | `Not dom.` (`TK2: 222`) |
| `FullDom-WS-LPComp-L1` | Global `1e-4` | `27.412 / 28.658` | `0.558` | `100%` | `9.6e-5` | `87.0 / 179.88` | `100%` | `Not dom.` (`TK2: 152`) |
| `Cut-Only-Pool` | Restricted $R(C)$ | `22.350 / 25.181` | `4.203` | `100%` | `9.6e-5` | `47.0 / 126.00` | — | `742 / 2` |
| `Cut-Only-AdaptiveHybrid` | Restricted $R(C)$ | `22.806 / 24.321` | `4.377` | `100%` | `9.6e-5` | **`47.0 / 110.81`** | — | `493 / 3` (`N_BE^W=5`) |
| `Bi-Pruner-L1` | Restricted $R(C)$ | `20.822 / 22.619` | `0.845` | `100%` | `9.6e-5` | **`47.0 / 110.81`** | `100%` | `296 / 2` (`TK2: 457`) |
| `Bi-Pruner-L2A` | Restricted $R(C)$ | `20.961 / 22.464` | `2.624` | `100%` | `9.6e-5` | **`47.0 / 110.81`** | `100%` | `285 / 2` (`TK2: 660`) |
| **`Bi-Pruner-L2N`** | Restricted $R(C)$ | **`21.168 / 22.291`** | **`0.315`** | `100%` | `9.6e-5` | **`47.0 / 110.81`** | `100%` | **`275 / 2`** (`TK2: 379`) |
| `Gen-Only-L2N` (`K=16`) | Primal-only | `0.607 / 0.613` | `0.341` | `75.0%` | `0.01634` | — | — | `Not dom.` (hit `<100%`) |
| `Gen-Only-LPComp-L2N` | Primal-only (§5.2) | `2.176 / 2.106` | **`0.269`** | **`100.0%`** | **`0.00747`** | — | — | `Not dom.` (no dual cert) |

**Exact Attribution on `ID_mixed_M50`**:
1. **Stalactite $R(C)$** cuts deterministic B&B nodes by **`-39.7%`** (`183.75 -> 110.81`, median `87 -> 47`); Quantile-Adaptive witness refinement (`+3.76s`) fixes `+1` extra binary on 3/16 targets and cuts `198` + `45` deterministic nodes vs `Cut-Only-Pool` (`126.00 -> 110.81`, `-12.1%`).
2. **Stalagmite $Q(\cdot|C)$ (`L2N`)** cuts same-quality discovery $T_{K_{0.02}}$ by **`15.1×`** (`4.770s -> 0.315s`) while preserving `100%` warm-start acceptance (`ws_acc=1.0`, `0` failed projections, `0%` rejection exhaustion on `L1/L2N`, `12.5%` on `L2A`).
3. **Honest Certificate & Timing Caveats**: (a) `Bi-Pruner` / `Cut-Only` certify optimality **inside $R(C)$** (`is_restricted_domain=True`, `dual_bound=None`), not global dual proof (`Target-Only` / `FullDom-WarmStart`); (b) between `Cut-Only-AdaptiveHybrid` (`110.81` nodes, `24.32s`) and `Bi-Pruner-L2N` (`110.81` nodes, `22.29s`), node counts are identical (`node_diffs = [0]*16`), so while `Bi-Pruner-L2N` won `11/16` paired targets (`med_diff = +1.41s`, consistent with skipping root primal heuristics), sequential arm order on shared nodes prevents claiming wall-clock synergy beyond `nodes + T_K_2pct` until we randomize arm order in Phase 1B!

### 3.4 Stage-3 Key Attribution Table B — `ID_primary_M120` & `OOD_demand_1p25x_M120` ($n=16$ each)
- **`ID_primary_M120`** (`q_pool == q_adapt == q_unif == 1.0971`, $q_b = 1.0339 \ge 1.0$): **`binary_fixing_fraction = 0.0`**, `cont_width_ratio_mean = 0.996`, fixed-$N$ (`N=1024`) $\hat{\rho} = 1.0$ across all 3 models!
  - `Target-Only`: `wall = 17.429 / 20.404s`, `T_K2 = 7.693s`, `nodes = 63.0 / 167.38`.
  - `Cut-Only-{Pool, Adapt, Unif}`: `wall = 17.28–17.35 / 21.06–21.11s`, `T_K2 = 7.54–7.58s`, `nodes = 64.0 / 168.94–169.25` (**0% pruning gain**; tiny 5-node diff on the 1/16 60s-timeout target).
  - `FullDom-WarmStart-{L1, L2A, L2N}`: `wall = 18.13–18.29 / 21.46–21.91s`, **`T_K2 = 0.533 / 0.322 / 0.212s`**, `nodes = 63.0 / 178.06–182.06`.
  - `Bi-Pruner-{L1, L2A, L2N}`: `wall = 16.86–17.04 / 19.91–20.21s`, **`T_K2 = 0.291 / 0.258 / 0.098s`** (**78.8× faster discovery** for `L2N`!), `nodes = 64.0 / 169.81` (`100%` `ws_acc`, `0` failed projections).
  - **Explicit Identical-`q_hat` Noise Audit**: Because `q_pool == q_adapt == q_unif == 1.0971` on `ID_primary_M120` (and `2.2333` on `M50`), the raw `N_BE^W` figures in `phase1a_tracka_summary.json` for identical-`q_hat` cells (`Bi-Pruner-L1_Unif_vs_Pool = 443`, `Cut-Only_Adapt_vs_Pool = 177 / 12 / 123 / 4`) are **wall-clock jitter artifacts across identical deterministic domains** (`nodes = 169.81` identically across all 7 `Bi-Pruner` variants!). True deterministic $N_{\mathrm{BE}}^W$ is **`Not dom.` (`+inf`)** on all 4 identical-`q_hat` cells; ONLY `ID_mixed_M50` has a real non-zero witness improvement (`q_adapt < q_pool`, `-15.2` mean nodes, `N_BE^W = 5`).
- **`OOD_demand_1p25x_M120`** (`1.25x` frozen-network demand stress, `open_frac = 0.958`, `nodes_med = 1.0`):
  - `Target-Only`: `wall = 17.778 / 15.088s`, `T_K2 = 0.789s`, `nodes = 1.0 / 2.13`.
  - `Gen-Only-{L1, L2A, L2N}`: **`hit_K_2pct = 0.0%`**, median `rel_gap = 0.536 / 0.308 / 1.451` (neural `L2N` extrapolates worst in open-loop!).
  - `Bi-Pruner-{L1, L2A, L2N}`: **`hit_K_2pct = 100.0%`**, `rel_gap = 2.86e-6`, `wall = 17.76–17.99 / 15.40–15.70s` (`+0.32–0.62s` = `<4.1%` overhead vs Cold, clean OOD recovery!).

### 3.5 Decisive GPT-6 Pro §5.2 Structural Control: Paired `Gen-Only-LPComp` vs `Gen-Only` (`K=16` CRN Draws)
Every `LPComp` call is billed strictly under `subsolve_sec` (`lpcomp_verification_sec_max = 0.0` across all 12 pairs!):

| Cell ($n=16$ paired) | Model | `Gen-Only` Hit $K_{0.02}$ | `LPComp` Hit $K_{0.02}$ | Paired Obj Gain med | `Gen-Only` / `LPComp` `rel_gap` med | `LPComp` $T_{K_{0.02}}$ med (s) | `LPComp` `subsolve_sec` med (s) |
|---|---|---:|---:|---:|---|---:|---:|
| `ID_primary_M20` | `L1 / L2A / L2N` | `68.8 / 75.0 / 81.2%` | **`93.8 / 87.5 / 93.8%`** | `+128.3 / +94.9 / +109.8` | `1.59–1.46%` -> `0.99–0.88%` | `0.516 / 0.337 / 0.385` | `2.05 / 1.98 / 2.04` |
| `ID_primary_M50` | `L1 / L2A / L2N` | `50.0 / 62.5 / 81.2%` | **`100 / 93.8 / 100%`** | `+190.9 / +145.9 / +141.3` | `2.02–1.39%` -> `1.18–0.73%` | `0.681 / 0.270 / 0.231` | `2.16 / 2.07 / 2.12` |
| `ID_primary_M120` | `L1 / L2A / L2N` | `68.8 / 62.5 / 68.8%` | **`100 / 100 / 100%`** | `+209.0 / +163.3 / +156.2` | `1.79–1.67%` -> `0.95–0.84%` | `0.715 / 0.267 / 0.217` | `2.09 / 2.09 / 2.00` |
| `ID_mixed_M50` | `L1 / L2A / L2N` | `56.2 / 37.5 / 75.0%` | **`93.8 / 100 / 100%`** | `+236.7 / +229.3 / +172.3` | `2.05–1.63%` -> `0.92–0.75%` | `0.558 / 0.408 / 0.269` | `2.20 / 2.08 / 2.17` |

**Honest §5.2 Verdict**: On 2SP-CFLP with LP recourse, learning continuous expansion $e$ does **NOT** beat metered Fixed-$y$ LP Completion (`~0.11–0.13s/unique y`). Discrete-$y$ Stalagmite + metered LP Completion reaches **`100%` `K_0.02` discovery in `0.22–0.27s`** (`17.7×–35.4×` faster than Cold HiGHS)!

---

## 4. Strategic OR Decision Questions for GPT-6 Pro Max (Round 3 Review)

Please review commits `56d7b456 -> 8a71e4eb -> 7014959d` and the 3 verified JSONs above, and provide concrete verdicts on 4 focused points:

1. **Formal G0 Closure & Phase 1A Track A Audit**: Do you formally sign off on G0 closure (§2.2–§2.4 fixes + 44/44 tests) and confirm that `phase1a_tracka_v1` has zero data leakage, honest certificate separation, and valid §5.2 billing? (We already self-flagged the identical-`q_hat` wall-clock jitter artifact in `N_BE^W` and will enforce `|q_ref - q_pool| <= 1e-12 -> Not dom.` + randomized arm execution order in Phase 1B.)
2. **Track A Stalactite Redesign for Near-Substitute Pairs (`F_primary`) & Discrete-$y$ + LP Completion Architecture**:
   - Our diagnostic cleanly revealed *why* single-box `MixedBoxCutDomain` fixed `0%` binaries on `F_primary_M120` ($q_b = 1.034 \ge 1$) while fixing `12.5%` on `F_mixed_M50` (`-39.7%` B&B nodes): (i) `L1` linear ridge produces conservative probabilities near `0.5` on near-substitute pairs (`xi=0.03`), and (ii) a single coordinatewise $L_\infty$ box widens whenever either member of a near-substitute pair swaps.
   - Before locking Track A for Phase 1B, should we test ONE bounded Stalactite upgrade on `F_primary` & `F_mixed` (strictly trained on train-only, calibrated via Quantile-Adaptive Hybrid): **(a) binary-only conformal localization $R_y(C)$ (dropping continuous $e$ from the Stalactite since Fixed-$y$ LP Completion handles $e$ exactly, eliminating $s_{\mathrm{cont}}$ tail inflation!) + logistic/MLP calibrated opening probabilities + regional/pair aggregate linear cuts (`y_{2p} + y_{2p+1} >= 1`, total open cardinality cut `sum y_i in [L, U]`)**, paired with **`L2-Neural` discrete-$y$ Stalagmite + metered LP Completion**?
3. **Certificate-Level Framing for Track A (`T_{K_{0.02}}` vs Restricted Optimality vs Global Optimality)**:
   - On `ID_mixed_M50`, `Bi-Pruner-L2N` delivers both **15.1× faster verified $K_{0.02}$ discovery** (`0.315s` vs `4.770s`) AND **`-39.7%` B&B nodes** inside $R(C)$ with `100%` `K_0.02` retention — whereas `FullDom-WarmStart` gets `0%` node reduction on global dual proof. What exact presentation & statistical test protocol do you recommend for Track A Phase 1B (`n_test >= 60`, randomized arm order, reporting BOTH same-quality discovery `T_K_2pct` and restricted-vs-global solve cost honestly)?
4. **Immediate Progression into Phase 1A Track B & Track C**:
   - Track A Phase 1A spent only `6.51` core-hrs (`3.6%` of cap). Should we proceed in parallel to (i) the bounded Track A binary-only/aggregate-cut Stalactite upgrade (~3 core-hrs) AND (ii) **Phase 1A Track B** (honest Paper 1 residual arena with excluded touched instances + full `CA-TS` / `warm Cascade KG` + matched Model B likelihood) and **Track C** (black-box parameterized nonconvex constrained family with shuffled-context negative control)?
