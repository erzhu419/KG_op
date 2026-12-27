# Neon Surgical Harness Prompt — Builder 2: Track 2 (Kenneth French 49-Industry Multi-Period Dynamic Hedging CVaR + G0 Audit)

You are executing an authorized Scheme A `workspace-write` build in an isolated git worktree (`work/p4v2-hedging`) for **Paper 4 v2 (`MetaPrior_FourPillars`)**. Respond strictly in **English**.

## 1. Authoritative Specification (Read First)
Read this pinned repository file in full before writing code:
1. `MetaPrior_FourPillars/workflow/03_diagnosis/batch_009_v2_sivar_race_plan_review/attachments/Paper4_V2_Prebuild_Ruling.md` (especially Executive Record `P0.1`–`P0.6`, `§4`, `§5`, `§6`, `§7`).

## 2. Strict File Whitelist & Anti-Drift Ban
- **ALLOWED paths ONLY**:
  - `MetaPrior_FourPillars/src/metaprior_hedging/**`
  - `MetaPrior_FourPillars/scripts/run_hedging_g0.py`
  - `MetaPrior_FourPillars/scripts/run_hedging_phase0.py`
  - `MetaPrior_FourPillars/tests/test_hedging_g0.py`
- **STRICTLY FORBIDDEN** (zero modifications permitted):
  - `MetaPrior_FourPillars/src/metaprior_sivar/**` (owned by Builder 1!)
  - `MetaPrior_FourPillars/src/metaprior_ems/**` (owned by Builder 1!)
  - `MetaPrior_FourPillars/src/metaprior_var/**`
  - `MetaPrior_FourPillars/src/metaprior_mmlib/**`
  - `MetaPrior_FourPillars/src/metaprior_study3/**`
  - `MetaPrior_FourPillars/paper/**`
  - Any sibling project (`SC-OLH-KG`, `Bidirectional_Meta_Pruner`, `Paper3_Research_Program`) — ZERO imports from them.
- **Data Custody Hard Ban**: NEVER inspect, evaluate outcomes on, or unlock the **2018–2025 Hedging confirmation origins** (`32` quarterly origins) during G0 or dev runs. Enforce a hard programmatic guard (`allow_confirmation=False` default raising `PermissionError`). Also remember Kenneth French license terms: NEVER commit raw French CSV/ZIP files into Git; store them only in an ignored local/cluster data-custodian directory and expose date-filtered views with pinned SHA-256 + vintage metadata!

## 3. Shared Track Adapter Compatibility
Builder 1 is building `src/metaprior_sivar/` in parallel on a separate worktree. Design `src/metaprior_hedging/adapter.py` so it has **ZERO hard import crash** before merge (use a lightweight local duck-typed dataclass matching the exact interface below, and seamlessly interoperating with `metaprior_sivar` after merge):
- `OperationalContext`:
  - `origin_id: str`
  - `split: str` (`"source" | "dev" | "confirmation"`)
  - `menu_size: int` (`K = 2048`)
  - `features: np.ndarray` shape `(K, p)` (outcome-free, exact rank dependencies removed, deterministic `feature_names: tuple[str, ...]`)
  - `proxy_scores: np.ndarray` shape `(K,)` (lower = better deterministic domain proxy; `incumbent_idx: int = argmin` with deterministic tie-break)
  - `mean_anchor_cols: tuple[int, ...]` (the 2 fixed domain mean-effect columns: expected turnover and market beta!)
  - `policy_metadata: dict`
- `TrackEvaluator.eval_batch(context, policy_indices, scenario_keys) -> EvalBatchResult`:
  - `scalar_losses`: `(len(policy_indices), len(scenario_keys))` float64 (60-session net terminal loss in **basis points of initial NAV**)
  - `weighted_ru_data`: `None` (scalar paths)
  - `aux_metrics`: dict (`max_drawdown_bp`, `turnover`, `mean_pnl_bp`, `margin_breach_rate`, `voluntary_stop_rate`)
  - `calls_charged: int` (`len(policy_indices) * len(scenario_keys)`)
  - `wall_seconds: float`

## 4. Deliverables to Build (`MetaPrior_FourPillars/src/metaprior_hedging/`)

1. **`data_custodian.py`**:
   - Downloads and verifies official Kenneth French static archives (`49_Industry_Portfolios_daily_CSV.zip` and `F-F_Research_Data_5_Factors_2x3_daily_CSV.zip` from `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/`) into an ignored custodian cache directory (default `~/.cache/metaprior_hedging_data` or `--data-dir`), pinning file vintage date, byte size, and SHA-256.
   - Parses daily value-weighted total returns for 49 industries + FF5 + RF; **decodes `-99.99` and `-999` missing sentinels BEFORE unit conversion** (`/ 100.0`); aligns strictly by common observed trading dates; computes market total return = `Mkt-RF + RF`.
   - Builds deterministic **12 frozen industry baskets** via average-linkage hierarchical clustering on **1990–1997 daily returns only** at distance `1 - corr`, cutting at 12 clusters, breaking ties by first French industry index, equal-weighting within basket, freezing and logging cluster memberships.
   - Chronological origin calendar (`§4.3`):
     - `1990–1998`: warm-up, QA, 1998 held-forward G0 validation (origins at trading sessions 1, 61, 121, 181 of 1998).
     - `1999–2010`: 24 historical source origins (sessions 1 & 121 each year).
     - `2011–2017`: 28 development origins (sessions 1, 61, 121, 181 each year).
     - `2018–2025`: 32 **SEALED confirmation origins** (refused by default with `PermissionError`!).
     - Reject any year/origin that cannot supply full 60 forward sessions.
   - Past-only **1,260-session stationary bootstrap** (`§4.3`): at open of session `s`, restrict strictly to observed trading vectors `<= s - 1 - embargo` (`embargo = 5` sessions); circular stationary bootstrap (Politis–Romano geometric block mean `10`, sensitivity `5` and `20`, restart prob `1/L`) sampling rows jointly across 49 industries + RF + FF5; **ZERO wrap or lookahead into future observations!**
   - Also provides a fast deterministic synthetic-panel fixture for offline unit tests (`pytest`) so `pytest` runs in `< 5 s` with zero network dependency!

2. **`simulator.py`**:
   - **High-speed single-threaded C99 60-session dynamic hedging kernel** (compiled via `gcc -O3 -shared -fPIC` into cache `.so` with `ctypes`, plus pure-Python reference implementation verified to match within `1e-12`!).
   - Implements EVERY accounting & execution rule in `§4.2`:
     - Non-saleable equal-initial-weight 49-industry buy-and-hold book (initial NAV = `1.0`) + financed short total-return-swap overlay across the 12 frozen industry baskets (initial gross hedge = `0.50` NAV, voluntary target interval `[0.40, 0.60]`, per-basket cap `0.10`, NO unpriced options).
     - Policy vector: 12 target basket shares (summing to `[0.40, 0.60]`, each in `[0, 0.10]`), 12 rebalance bands in `[0.0025, 0.0200]` NAV, 12 partial reset fractions in `[0.25, 1.0]`, and 1 voluntary peak-to-trough drawdown stop threshold in `[0.05, 0.20]`.
     - Segregated collateral `0.15` initial NAV financed at `lagged_RF + 50 bp/yr` (with offsetting initial funding liability in net wealth so collateral is NOT counted as extra initial wealth!); short borrow spread `50 bp/yr` charged daily (`1/252`); return swap pays basket total return and receives lagged RF on short notional.
     - Exact daily close-`t` sequence: (1) mark previously held book & short overlay, (2) settle cash/carry/RF/borrow charges, (3) test contractual maintenance margin (`collateral < maint_frac * gross_overlay`, default `maint_frac = 0.20`; stress `0.25`) -> mandatory full closeout with `50 bp` additional slippage and NO re-entry, (4) check voluntary peak-to-current total wealth drawdown stop -> reduces overlay target to `0.40` NAV at next legal execution (distinct event record from margin closeout!), (5) compute voluntary band-breach rebalance orders using ONLY observations through `t` and execute at next legal price with fee per nonzero basket order = `0.1 bp` initial NAV fixed + `5 bp` proportional + `1e-3 * trade^2` quadratic (stress `0.5x` and `2.0x`), (6) nonpositive wealth -> close out, book deficit, terminate; (7) terminal unwind at session 60.
     - Objective: 60-session net terminal loss in **basis points of initial NAV** (`(1.0 - W_60) * 10000.0`).
     - Strict CRN keying by `(origin, replay, scenario_idx)` invariant to policy evaluation order!

3. **`menu_and_features.py`**:
   - Outcome-free 2,048-policy menu (4 equal 512 strata: proxy-efficient, band/stop perturbations, near-optimal neighbors, feasible space-filling; includes mandate-compliant static reference AND exact best projected convex tracking incumbent).
   - 80 compact features (`36` per-basket controls [12 shares, 12 bands, 12 reset fracs] + `12` ex-ante risk contributions from past-only 1,260-day covariance + `12` volatility-to-band ratios + `12` selected cross-basket exposure products + `8` global exposure, expected turnover, market beta, cost & trigger summaries), removing exact linear dependencies (`1e-6` residual norm & `1e6` condition guard) and residualizing cross-basket products against parent features on 1990–1997 reference.

4. **`whitebox_controls.py`**:
   - Projected convex tracking proxy (mandate-compliant QP/projected gradient on past-only 1,260-day covariance & historical downside proxy, 0 simulation calls — used as the domain incumbent).
   - Batched vectorized historical scenario scoring + full-menu enumeration timing benchmark for honest wall-clock parity (`§4.1`, `§5`).

5. **`g0_audit.py` + `scripts/run_hedging_g0.py` + `scripts/run_hedging_phase0.py`**:
   - Runs complete **G0 Source-Only Validation** (`§6.4`):
     1. 1998 held-forward check against past-only 1,260-day stationary bootstrap (`<=25%` relative error on annualized book vol & mean absolute daily return, plus tail diagnostics);
     2. Deterministic accounting ledger conservation (`<= 1e-12` error);
     3. Explicit nonconvexity counterexample verification (`§4.1` flat-continuation band `0.010 / 0.0175 / 0.025` midpoint violation);
     4. Trigger binding rates (overall & top-5% tail) + fees/liquidation-disabled ablation + proxy-vs-favorable headroom check on 1999–2010 source origins;
     5. C99 throughput & exact 16-replay / 80-replay cluster CPU & storage estimate!
   - `run_hedging_phase0.py` supports `--stage g0 | futility16 | dev80` (with graceful import of `metaprior_sivar` for `futility16/dev80`), `OMP/MKL/OPENBLAS=1`, shard checkpoint/resume, and hard-blocks 2018–2025 confirmation origins!

## 5. Verification Commands (MUST Run & Pass Before Exiting)
1. `pytest -q MetaPrior_FourPillars/tests/test_hedging_g0.py` (all tests green, `< 30 s` total, zero network dependency in pytest — covering accounting conservation to `1e-12`, zero day `t+1` lookahead, 5-session embargo, stationary bootstrap zero-future-leakage, nonconvexity counterexample, CRN order invariance, and hard `PermissionError` on 2018–2025 confirmation origins!).
2. Verify `git status --short` touches ONLY whitelisted paths (ZERO edits to frozen v1 packages, `metaprior_sivar`, `metaprior_ems`, or `paper/`).
