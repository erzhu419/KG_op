# Neon Surgical Harness Prompt — Builder 1: Core `SIVAR-Race` + Track 1 (NYC EMS Discrete-Event Dispatch CVaR + G0 Audit)

You are executing an authorized Scheme A `workspace-write` build in an isolated git worktree (`work/p4v2-sivar-ems`) for **Paper 4 v2 (`MetaPrior_FourPillars`)**. Respond strictly in **English**.

## 1. Authoritative Specification (Read First)
Read these two pinned repository files in full before writing code:
1. `MetaPrior_FourPillars/workflow/03_diagnosis/batch_009_v2_sivar_race_plan_review/attachments/Paper4_V2_Prebuild_Ruling.md` (especially Executive Record `P0.1`–`P0.6`, `§2`, `§3`, `§5`, `§6`, `§7`).
2. `MetaPrior_FourPillars/workflow/03_diagnosis/batch_009_v2_sivar_race_plan_review/attachments/Paper4_V2_Analytical_Checks.py`.

## 2. Strict File Whitelist & Anti-Drift Ban
- **ALLOWED paths ONLY**:
  - `MetaPrior_FourPillars/src/metaprior_sivar/**`
  - `MetaPrior_FourPillars/src/metaprior_ems/**`
  - `MetaPrior_FourPillars/scripts/run_ems_g0.py`
  - `MetaPrior_FourPillars/scripts/run_ems_phase0.py`
  - `MetaPrior_FourPillars/tests/test_sivar_core.py`
  - `MetaPrior_FourPillars/tests/test_ems_g0.py`
- **STRICTLY FORBIDDEN** (zero modifications permitted):
  - `MetaPrior_FourPillars/src/metaprior_var/**`
  - `MetaPrior_FourPillars/src/metaprior_mmlib/**`
  - `MetaPrior_FourPillars/src/metaprior_study3/**`
  - `MetaPrior_FourPillars/src/metaprior_hedging/**` (owned by Builder 2!)
  - `MetaPrior_FourPillars/paper/**`
  - Any sibling project (`SC-OLH-KG`, `Bidirectional_Meta_Pruner`, `Paper3_Research_Program`) — ZERO imports from them.
- **Data Custody Hard Ban**: NEVER inspect, evaluate outcomes on, or unlock the **2024 EMS confirmation origins** (`96` shifts) during G0 or dev runs. Enforce a hard programmatic guard (`allow_confirmation=False` default raising `PermissionError`).

## 3. Shared Track Adapter Contract (`src/metaprior_sivar/types.py`)
Define a clean, track-agnostic dataclass/protocol `OperationalContext` & `TrackEvaluator` that BOTH Track 1 (EMS) and Track 2 (Hedging, built in parallel by Builder 2) will implement identically:
- `OperationalContext`:
  - `origin_id: str`
  - `split: str` (`"source" | "dev" | "confirmation"`)
  - `menu_size: int` (`K = 2048`)
  - `features: np.ndarray` shape `(K, p)` (outcome-free, exact rank dependencies removed, parent-residualized interactions, deterministic column names `feature_names: tuple[str, ...]`)
  - `proxy_scores: np.ndarray` shape `(K,)` (lower = better deterministic domain proxy; `incumbent_idx: int = argmin` with deterministic tie-break)
  - `mean_anchor_cols: tuple[int, ...]` (the 2 fixed domain mean-effect column indices: largest deficit & second coverage for EMS; expected turnover & market beta for hedging)
  - `policy_metadata: dict`
- `TrackEvaluator` protocol:
  - `eval_batch(context, policy_indices, scenario_keys, *, mode="scalar_or_weighted") -> EvalBatchResult` returning:
    - `scalar_losses`: `(len(policy_indices), len(scenario_keys))` float64 (for Track 1 EMS: tagged high-priority patient loss on size-biased shift trace; for Track 2 Hedging: 60-day terminal loss in bp)
    - `weighted_ru_data`: optional structured per-shift all-patient arrays `(wait_times, weights)` for EMS all-patient size-biased RU CVaR (charging 1 whole shift = 1 paid call per policy!)
    - `aux_metrics`: dict (e.g., ordinary-priority delay, timeout/fallback flags)
    - `calls_charged: int` (MUST equal `len(policy_indices) * len(scenario_keys)`, strictly accounted!)
    - `wall_seconds: float`

## 4. Deliverables to Build

### A. Core Library `MetaPrior_FourPillars/src/metaprior_sivar/`
1. **`streams.py`**: Immutable 5-field Philox RNG stream derivation `(study_id, track, origin_id, replay_id, role)` using `numpy.random.SeedSequence` / `Philox` with SHA-256 hashing; enforces CRN order-invariance.
2. **`metrics.py`**:
   - Exact Rockafellar–Uryasev empirical 95%-CVaR (`tau=0.05`) for both scalar arrays AND EMS size-biased all-patient shift traces (`R_x = inf_z [z + E sum_{a=1}^N (T_{xa}-z)_+ / (0.05 E N)]`, weighted by `1/N` per size-biased trace).
   - Paired dual-panel conservative gain `g_minus` and ordinary gain `g_ord` (`0.0` when identical action chosen; NEVER call `g_minus` unbiased!).
   - One-sided 97.5% Student lower/upper limits, IUT conjunction, paired 10,000-resample whole-replay bootstrap, Holm adjustment for secondary family, and continuous-contrast 80% joint-power projection (`§6.3`).
3. **`decoder.py`**:
   - Exact **Split-Half Scale-Invariant Projection Score** (`§6.1`): uniform source sites split into two iid halves `a in {1,2}`, menu-centered RMS-normalized features, `Z_{saj} = sum_{i in a} phi_{sij} S^2_{si} / sum_{i in a} S^2_{si}` (logging any zero denominator as 0), `Q_j = M^{-1} sum_s Z_{s1j} Z_{s2j}`, ranked descending with deterministic feature-ID tie-break.
   - Exact mechanism-control decoders: `unnormalized_projection`, `common_scale_global`, `centered_log_var`, `mean_only_support`, `signed_pooling`, `random_support`, `standardized_multitask_ridge` (P0.3 strong archive competitor).
4. **`sivar_race.py`**:
   - Exact locked **Static-Basis `SIVAR-Race`** (`§6.1` table):
     - `B_t=64` (`boundary`): `4x4` cal, `k_S <= 1`, `m=2` (`m_safe=1`), no challenger round, `2x24` fresh duel.
     - `B_t=128` (`required`): `8x4` cal, `k_S <= 2`, `m=2` (`m_safe=1`), no challenger round, `2x48` fresh duel.
     - `B_t=256` (`main`): `16x4` cal, `k_S <= 4`, `m=3` (`m_safe=1`), `2x32` challenger round -> `2x64` fresh duel.
   - Exact Stage-1 calibration: start with proxy incumbent, greedy regularized log-det selection (`1e-3 I + sum phi phi^T`, without replacement, deterministic tie order) on union of intercept + proxy + active support; fit mean ridge (`lambda=0.1`, unpenalized intercept, proxy + up to 2 fixed mean anchor cols) and variance ridge (`lambda=0.1`, unpenalized intercept, active support cols, dropping trailing slopes if > ceil(n_1/2)); clamp negative variance to 0 before sqrt; fixed score `mu_hat + 2.0 * sqrt(max(0, v_hat))`; fallback to incumbent on invalid design/timeout (always logged in denominator); measure exact online overhead time.
5. **`baselines.py`**:
   - `ZeroCallNominal`
   - `DirectSAA`
   - `TopProxyDirectRace` & `IncumbentNeighborDuel`
   - **`NominalSeededResidualRiskRace`** (mandatory P0.3 toughest competitor from `§5`: top-64 proxy + 64 greedy farthest-feature diverse pool, screening fractions `0.0`, `0.25`, `0.50`, cross-fitted by scenario groups for residual mean/scale AND 2-fold RU ES pseudo-response `z_hat + (Y - z_hat)_+ / 0.05`, same protected final duel, scaling cleanly to large `C_H` budgets for $H \in \{1,4,16,64,256,\infty\}$!)
   - `ColdFullFeatureScreenDuel`
   - `ColdDSPBO_CVaR` (Hvarfner $\sqrt{p}$-scaled GP / adaptive re-sampling control on $\Psi(x)$ + protected final duel)
   - `StaticOneShotSurrogate` (`16x16` screening, no Stage-2 race) & `SingleDuel96` (`16x4` + `2x96` duel at `B_t=256`)
   - **P0.6 Fixed R1 Recursive Grammar (`RecursiveR1Grammar`)**: Build=16 inner expanding folds (`8->4`, `12->4`), 4 operator types (orthogonal pairwise, source-quartile bottleneck hinge, cluster/graph pooling, residualized downside split), max 3 rounds, max 12 additions/round, max 120 columns, max 4 active terms; seals EXACTLY ONE frozen candidate before touching Gate=8 ONCE; plus `OneShotGrammarUnion`, `BuildMatchedStatic`, `RandomExpansion`, `NoPruning`.

### B. Track 1 NYC EMS Module `MetaPrior_FourPillars/src/metaprior_ems/`
1. **`data_custodian.py`**:
   - Clean downloader/stager for NYC Open Data EMS Incident Dispatch (`https://data.cityofnewyork.us/resource/76xm-jjuj.csv`) for 2021, 2022, 2023, and 2024 (chunked by month with `.part` resume, gzip/parquet compact storage, SHA-256 manifest, invalid/missing/duplicate/cancelled audit report).
   - Programmatic custody seal: refuses returning 2024 confirmation origins unless `allow_confirmation=True` (explicitly blocked in all G0/dev scripts).
   - Builds **24 deterministic contiguous ZIP zones** (borough-constrained, balanced by 2021 Q1–Q3 workload, deterministic tie-breaking), empirical road-network travel-time matrix & physical adjacency graph (23-edge MST + 9 strongest ex-ante flow links = 32 corridor links), and source-only 2021 Q1–Q3 arrival/travel/scene/transport distributions + 2021 Q4 untouched validation holdout.
   - Also provides a **fast deterministic synthetic-mini fixture** for unit tests (`pytest`) so tests run in `< 3 s` offline without hitting the network!
2. **`simulator.py`**:
   - **High-speed single-threaded C99 discrete-event EMS shift engine** (compiled on-the-fly or via `gcc -O3 -shared -fPIC` into a cache `.so` with `ctypes`, matching `metaprior_mmlib/scheduler.py`'s pattern, with pure-Python reference fallback verified to match bit-for-bit on small seeds!).
   - Implements EVERY rule in `§3.2`: 24 zones, 08:00–16:00 shift + 8h common warm-up, complete drain until all scored incidents served, priority queue (initial severity 1–3 high-priority vs ordinary), nearest earliest-available unit, local reserves with 10-min ordinary override, mutual-aid spillover, 30-min idle relocations with charged travel (max 1 outbound/donor/review), explicit FCFS hospital offload servers (lognormal mean 25 min CV 0.5, sized to 0.80 source utilization; stresses: 15 min, 40 min, unlimited), exact CRN keying by `(origin, replication, incident, draw_type, corridor, time_block)` invariant to policy evaluation order!
   - Size-biased marked day trace bootstrap from past 336 days ending 28 days before origin (same weekday/holiday class, fallback documented), plus all-patient weighted RU CVaR & tagged-patient scalar loss!
3. **`menu_and_features.py`**:
   - Outcome-free 2,048-policy menu (512 workload-proportional + 512 expected-coverage/queue-proxy + 512 local swap/reserve neighbors + 512 constrained space-filling, deduplicated, including exact best analytical coverage proxy incumbent).
   - 88 compact features (`24` workload-adjusted coverage slacks + `24` reserve shares + `32` corridor products + `8` global coverage/congestion scalars), dropping exact dependencies (`1e-6` residual norm & `1e6` condition guard) and residualizing interactions against parents on 2021 reference.
4. **`g0_audit.py` + `scripts/run_ems_g0.py` + `scripts/run_ems_phase0.py`**:
   - Runs source-only G0 validation (2021 Q1–Q3 -> 2021 Q4 relative errors `<=15%/20%/25%`, CRN order-invariance, call conservation, proxy-vs-favorable headroom check on source origins, C99 calls/sec throughput, and exact 16-replay & 80-replay cluster CPU/storage estimate).
   - `run_ems_phase0.py` supports `--stage g0 | futility16 | dev80`, `--shard-index`, `--num-shards`, `OMP/MKL/OPENBLAS=1`, checkpoint/resume per shard, and hard-blocks 2024 confirmation origins.

## 5. Verification Commands (MUST Run & Pass Before Exiting)
1. `pytest -q MetaPrior_FourPillars/tests/test_sivar_core.py MetaPrior_FourPillars/tests/test_ems_g0.py` (all tests green, `< 30 s` total, zero network dependency in pytest).
2. Verify `git status --short` touches ONLY whitelisted paths (ZERO edits to frozen v1 packages or `paper/`).
3. Run a tiny deterministic smoke test of `SIVAR-Race` + `NominalSeededResidualRiskRace` + `RecursiveR1Grammar` on the synthetic EMS fixture verifying exact call conservation (`64/128/256`), CRN order-invariance (`0.0` max abs diff), and zero errors.
