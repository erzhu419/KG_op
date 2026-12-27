# Neon Surgical Harness Prompt — Worker A: Track 2 RiskMetrics EWMA-FHS G0 Fix, Shared `metaprior_sivar/phase0.py` Bridge, and NYC EMS `prepare_ems_roads.py`

You are executing an authorized `workspace-write` integration pass on branch `paper4/v2-sivar-race` in `/home/erzhu419/.local/state/kg-op/paper4-v2-sivar-race`. Respond strictly in **English**.

## 1. Authoritative Reference
Read:
- `MetaPrior_FourPillars/workflow/03_diagnosis/batch_009_v2_sivar_race_plan_review/attachments/Paper4_V2_Prebuild_Ruling.md` (`§3.1–3.3`, `§4.2–4.3`, `§5`, `§6`, `§7`)
- `MetaPrior_FourPillars/src/metaprior_hedging/README.md`, `data_custodian.py`, `g0_audit.py`, `phase0.py`, `adapter.py`
- `MetaPrior_FourPillars/src/metaprior_ems/phase0.py`, `geography.py`, `data_custodian.py`
- `MetaPrior_FourPillars/src/metaprior_sivar/sivar_race.py`, `baselines.py`, `decoder.py`, `metrics.py`

## 2. Strict File Whitelist & Anti-Drift Ban
- **ALLOWED paths ONLY**:
  - `MetaPrior_FourPillars/src/metaprior_sivar/phase0.py` (NEW shared replay runner for Track 2 Hedging + generic track interface)
  - `MetaPrior_FourPillars/src/metaprior_hedging/**`
  - `MetaPrior_FourPillars/scripts/run_hedging_g0.py`
  - `MetaPrior_FourPillars/scripts/run_hedging_phase0.py`
  - `MetaPrior_FourPillars/scripts/prepare_ems_roads.py` (NEW helper staging official pre-2021Q3 LION 21c + MODZCTA into `roads.json`)
  - `MetaPrior_FourPillars/tests/test_hedging_g0.py`
  - `MetaPrior_FourPillars/tests/test_sivar_hedging_bridge.py` (NEW integration test)
- **STRICTLY FORBIDDEN**:
  - ZERO modifications to `src/metaprior_var/`, `src/metaprior_mmlib/`, `src/metaprior_study3/`, `paper/`, or any frozen v1 file.
  - ZERO modifications to `src/metaprior_ems/` (being audited concurrently by Worker B!).
  - NEVER unlock or access `2018–2025` Hedging confirmation origins or `2024` EMS confirmation origins!
  - NEVER commit raw Kenneth French CSV/ZIP or NYC GIS files into Git!

## 3. Exact Tasks

### Task 1 — Track 2 Hedging: Textbook Past-Only RiskMetrics EWMA-FHS (`lambda = 0.94`)
Why: Official G0 on the 1990–2010 Kenneth French archive passed accounting (`6e-15`), nonconvexity, triggers, diversity, and headroom (`+127.17 bp`), failing ONLY 1998 vol/MAD calibration (`10.27%` vs `17.90%`) because unfiltered 1,260-day stationary bootstrap pooled calm 1993–1997 returns into 1998. `Paper4_V2_Prebuild_Ruling.md` §4.3 explicitly permits a pre-specified past-only forecast-volatility filter.
- Implement textbook **RiskMetrics EWMA-FHS ($\lambda = 0.94$, ZERO tuning to 1998)** strictly inside the embargoed past-only 1,260-day window (`<= s - 1 - 5` sessions) as the primary generator (`vol_filter="ewma94"`, keeping `"none"` as a reported diagnostic sensitivity in `g0.json`!):
  1. Compute equal-weight 49-industry book returns $r_t$ inside the 1,260-day past window; initialize $\hat\sigma_0^2 = \mathrm{Var}(r_{0:60})$ and update causally $\hat\sigma_t^2 = 0.94\,\hat\sigma_{t-1}^2 + 0.06\,r_{t-1}^2$ strictly within the past window; obtain end-of-window forecast variance $\hat\sigma_{\mathrm{cur}}^2 = 0.94\,\hat\sigma_{T-1}^2 + 0.06\,r_{T-1}^2$.
  2. Standardize the 49-industry return vectors (and factors) by $\hat\sigma_t$ (leaving RF unscaled, since RF is an interest rate, not a return shock!), then run the exact same Politis–Romano stationary block bootstrap (geometric block mean `10`, sensitivities `5` and `20`) on the standardized vectors $\{z_t\}$.
  3. Propagate the simulated 60-session path forward with causal RiskMetrics recursion: $\tilde\sigma_0^2 = \hat\sigma_{\mathrm{cur}}^2$, $\tilde R_h = \tilde\sigma_h z_{\pi(h)}$ (clamped strictly above `-0.99` to keep gross returns positive), $\tilde\sigma_{h+1}^2 = 0.94\,\tilde\sigma_h^2 + 0.06\,\tilde r_h^2$ (where $\tilde r_h = \frac{1}{49}\sum_{i=1}^{49}\tilde R_{h,i}$).
  4. Verify in unit tests that (a) ZERO future observations enter the filter (`<= s - 1 - 5`), (b) accounting conservation remains `<= 1e-12`, (c) CRN order-invariance remains exact (`0.0` diff), and (d) re-running official `run_hedging_g0.py --data-dir ~/.cache/metaprior_hedging_data` (reusing the cached Kenneth French ZIPs if already in `/tmp/metaprior-hedging-data.*` or downloading cleanly) passes ALL G0 checks (`passed == True`, `eligible_for_dev == True`, 1998 annualized vol & MAD relative error `<= 25%`, plus check block-length `5` and `20` sensitivities!).

### Task 2 — Shared `MetaPrior_FourPillars/src/metaprior_sivar/phase0.py:run_replay` Bridge for Track 2 Hedging
Read `src/metaprior_hedging/phase0.py` and `src/metaprior_ems/phase0.py` carefully and implement `metaprior_sivar/phase0.py:run_replay(replay, source_contexts, dev_contexts, evaluator, g0_report)` so `run_hedging_phase0.py --stage futility16 | dev80` runs end-to-end with ZERO missing pieces:
- Exact call-matched & wall-clock-matched roster required by `metaprior_hedging/phase0.py:_validated_gains` and `Paper4_V2_Prebuild_Ruling.md` §5–6:
  - Offline archive acquisition (`M=24, B_s=256, r_s=8`, `A=6144`) via `metaprior_sivar.decoder.buy_archive` & `decode` (plus all G2 mechanism supports: `random`, `mean`, `signed`, `multitask`, `unnormalized`, `log_variance`, `permuted`).
  - Online budgets `B_t in (128, 256)` under `delayed`, `advance` (`H=4` mandatory 1-year finance gate AND `H=64` plus full horizon curve `H in (1, 4, 16, 64, 256, inf)`), `timed_delayed`, and `timed_advance` (using `g0_report` canary wall-clock cap + `archive_cpu / H` for advance, including `TimedBatchedSAA` white-box control and `PersistentDirect` resetting every `H_0 = 4` origins!).
  - Complete Tier-1 direct roster (`nominal`, `saa`, `proxy`, `neighbor`, `gp`, `cold`, `zero_screen`, `mean_scale-25`, `mean_scale-50`, `es-25`, `es-50`, plus `persistent` & `batched` where applicable).
  - Complete G2 ablations at `B_t=256` (`random`, `mean`, `signed`, `multitask`, `one_shot`, `duel96`, `cold`, `challenger` nominee-vs-random-nominee, plus secondary `mean_score`, `unnormalized`, `log_variance`).
  - Complete G3 stress battery (`high_vol` top quartile trailing 60d book vol from `g0_report["summary"]["trailing_vol_q75"]`, `double_cost` `2x` fees, `maint_25` `0.25` maintenance, `permuted` support), tracking mean harm (`<= 10 bp`), mean net return harm (`<= 10 bp`), and catastrophic event (`> 50 bp` on uniformly pre-drawn origin per stress/budget).
  - Shared dual-panel truth scoring (`4,096 x 2` fresh paths per distinct returned policy per origin, cached across identical policy IDs within `(origin, replay)`, `16 x 2` in synthetic smoke mode).
  - Check carefully that `metaprior_hedging/phase0.py`'s `_validated_gains` and `_contrast_limits` ALSO cover `H=4` AND `H=64` advance gates cleanly (update `metaprior_hedging/phase0.py` if needed so BOTH `advance_H4` and `advance_H64` + G2/G3 summaries are validated and emitted cleanly!).

### Task 3 — Official NYC EMS `scripts/prepare_ems_roads.py` Helper
- Write `MetaPrior_FourPillars/scripts/prepare_ems_roads.py` that downloads & caches (with `.part` resume and SHA-256 verification) the official pre-2021Q3 NYC DCP LION 21c roadbed (`https://www.nyc.gov/assets/planning/download/zip/data-maps/open-data/nyclion_21c.zip`, vintage `2021-08-31`) and NYC MODZCTA GeoJSON (`https://data.cityofnewyork.us/api/geospatial/pri4-ifjk?method=export&format=GeoJSON`), maps each MODZCTA polygon cleanly to its FDNY borough (resolving any missing/cross-borough ZIPs deterministically), and calls `metaprior_ems.geography.prepare_roads` to output `roads.json` + `roads_manifest.json`.
- Check what GIS libraries exist in local WSL Python (`geopandas`, `fiona`, `pyogrio`, `shapely`, `ogr2ogr`); if pure Python fallback or `shapely`/`pyogrio` is needed to read `.gdb` + `.geojson`, document clearly or support reading via `ogr2ogr` / `geopandas` cleanly. Do NOT download the 40 MB LION zip inside pytest; provide a CLI `--output-dir` script with `--dry-run` / unit test coverage.

## 4. Mandatory Verification Before Exiting
1. Run `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=MetaPrior_FourPillars/src python3 -m pytest -q MetaPrior_FourPillars/tests/test_sivar_core.py MetaPrior_FourPillars/tests/test_ems_g0.py MetaPrior_FourPillars/tests/test_hedging_g0.py MetaPrior_FourPillars/tests/test_sivar_hedging_bridge.py` -> ALL PASS.
2. Run official Track 2 `run_hedging_g0.py` on real Kenneth French 1990–2010 data (`--data-dir /home/erzhu419/.cache/metaprior_hedging_data`) and print the exact 1998 validation vol/MAD errors, headroom, and `passed / eligible_for_dev` booleans.
3. Run a 1-replay synthetic end-to-end smoke of `run_hedging_phase0.py` via `metaprior_sivar.phase0:run_replay` confirming valid `g1_gains_bp`, G2, G3, and checkpoint resume.
4. Confirm `git diff --stat paper4-v1-or-ready-20261214 -- MetaPrior_FourPillars/src/metaprior_var MetaPrior_FourPillars/src/metaprior_mmlib MetaPrior_FourPillars/src/metaprior_study3 MetaPrior_FourPillars/paper` is EMPTY.
