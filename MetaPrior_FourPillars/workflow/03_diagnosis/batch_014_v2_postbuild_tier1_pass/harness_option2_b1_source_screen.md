# Neon Surgical Harness Prompt — Option 2: Strictly Source-Only `B1` Falsification Screen on Track 2 Hedging

You are implementing a **tightly bounded, standalone, strictly source-only falsification screen** (`gpt-6.3-astra @ ultra`, `workspace-write`) inside isolated worktree `/home/erzhu419/.local/state/kg-op/paper4-wt-option2-b1` (branch `work/option2-b1-source-screen`). Respond strictly in **English**.

## 0. Hard Scope & Zero-Contamination Custody Rules
- **Allowed edits ONLY (new files ONLY — ZERO edits to existing locked v1 or v2 modules!)**:
  - `MetaPrior_FourPillars/src/metaprior_hedging/b1_source_screen.py` (core module)
  - `MetaPrior_FourPillars/scripts/run_hedging_b1_source_screen.py` (CLI entry point supporting `--num-shards`, `--shard-index`, `--replays`, `--data-dir`, `--output-dir`, `--synthetic`)
  - `MetaPrior_FourPillars/tests/test_hedging_b1_screen.py` (unit & integration tests)
- **FORBIDDEN (ZERO edits)**:
  - Do NOT edit ANY existing file in `src/metaprior_sivar/`, `src/metaprior_hedging/` (existing files), `src/metaprior_ems/`, `src/metaprior_var/`, `src/metaprior_mmlib/`, `src/metaprior_study3/`, `paper/`, or existing tests.
- **STRICT SOURCE-ONLY CUSTODY**:
  - `data.load_panel(data_dir, end_year=2010)` ONLY! Hard-guard that NO origin with year `>= 2011` (`dev` 2011–2017 or `confirmation` 2018–2025) can EVER enter any function in `b1_source_screen.py` (`raise PermissionError` before loading or evaluating if any date `>= 2011-01-01` appears!).
  - Fixed 1990–1997 `FeatureReference` and `baskets` stay identical to `metaprior_hedging`. Five-session embargo stays identical.

## 1. Exact Precommitted Source-Only Falsification Protocol (Per `Paper4_Batch014_Milestone_Ruling.md` §2A)

### A. Strictly Causal Expanding-Window Design on the 24 Source Origins (`1999–2010`)
- Order the 24 source origins (`1999-01-04` .. `2010-06-25`) chronologically (`0..23`).
- Use the earliest 8 origins (`0..7`, `1999–2002`) as warm-up.
- Four strictly causal expanding blocks evaluating **16 forward target origins (`8..23`, `2003–2010`)**:
  - Block 0: train on `0..7` (8 origins) -> evaluate on `8..11` (4 origins)
  - Block 1: train on `0..11` (12 origins) -> evaluate on `12..15` (4 origins)
  - Block 2: train on `0..15` (16 origins) -> evaluate on `16..19` (4 origins)
  - Block 3: train on `0..19` (20 origins) -> evaluate on `20..23` (4 origins)
- **CRITICAL CAUSAL REFIT INSIDE EACH TRAINING PREFIX**:
  - For block $b$ with training prefix `train = source[:m]` ($m \in \{8, 12, 16, 20\}$):
    - Compute the trailing-volatility gate cutoff `prefix_q75 = float(np.quantile([ev.trailing_vol(c) for c in train], 0.75))` **strictly from `train`** (NEVER using later source origins!).
    - Buy each archive **once per replay per training prefix** (actually, to avoid buying overlapping archives 4 times or to mirror real expanding history: buy 1 shared source archive for all 20 origins `0..19` once per replay using `Stream("p4v2-b1", "hedging", c.origin_id, replay, "archive-crn:8")`, then block $b$ slices ONLY `archive[:m]`! That is 100% causal because origin $s$'s archive draw depends ONLY on `(origin_id, replay)`, identical to expanding sequential arrival, AND costs only `20 * 256 = 5,120` calls per replay!).
    - Record BOTH the conservative full-offer cost hurdle (`A = 6,144` calls -> advance `H=64` adds `96` calls = `352`, advance `H=4` adds `1,536` calls = `1,792`) AND disclose actual prefix archive calls (`m * 256 = 2048, 3072, 4096, 5120`).

### B. Within-Half CRN Centered Archive Decoders (All Using Exact Same `256` Calls per Source Origin = 16 Sites × 8 Paths × 2 Independent Halves!)
For each source origin $s$ in `0..19` and replay $r$:
- Draw `32` uniform policy indices with replacement from `0..2047` via `Stream("p4v2-b1", "hedging", c.origin_id, replay, "archive-crn:8").generator()`.
- Split into Half A (`indices[:16]`) and Half B (`indices[16:]`).
- Draw `8` shared CRN scenario keys for Half A (`keys_a`) and `8` **independent** shared CRN scenario keys for Half B (`keys_b`).
- Evaluate `eval_batch(c, indices[:16], keys_a)` (128 calls) and `eval_batch(c, indices[16:], keys_b)` (128 calls). Total = `256` calls per origin, Half A and Half B strictly independent!
- Implement **4 archive support selectors** ($k_S = 4$, deterministic tie-breaking by column index):
  1. **`b1_resid_cvar`**: On each half $a \in \{1,2\}$ of task $s$, compute `r_i = cvar_8(losses_i) - proxy_i`, center & standardize within half: `rc = (r - mean(r)) / std(r)` (0 if `std == 0`), compute `z_{s,a,j} = mean_i(phi_{s,i,j} * rc_i)` (with `phi` standardized on each origin's full menu, centered per half too: `(phi - phi.mean(axis=0))`!), and score `Q_j = mean_s(z_{s,1,j} * z_{s,2,j})`.
  2. **`b1_centered_var`**: Same within-half CRN archive, compute `v_i = var_8(losses_i, ddof=1)`, center & normalize within half: `vc = (v - mean(v)) / mean(v)` (0 if `mean <= 0`), cross-half product `Q_j` with centered `phi`.
  3. **`b1_proxy_only_sup`** *(Zero archive calls — outcome-free control!)*: On training prefix menus `train`, project standardized `proxy_scores` onto standardized menu features `phi` (`r_{s,j} = corr(phi_{s,:,j}, proxy_s)`), rank by `mean_s(r_{s,j}^2)` -> top 4 columns!
  4. **`b1_lowrank_public`** *(Zero archive calls — outcome-free public low-rank basis control!)*: Compute the top-4 right singular vectors $V_4 \in \mathbb{R}^{p \times 4}$ of the stacked centered standardized menu features across `train` (or frozen 1990–1997 reference menu — freeze inside `train`!), projecting every target menu's standardized features into `X_target @ V_4` (4 dense public-geometry coordinates!).
  5. **`b1_random_sup`**: Size-matched 4-feature random support drawn deterministically from `Stream("p4v2-b1", "hedging", f"block-{m}", replay, "random-sup")`.
  6. **`b1_permuted_sup`**: Fixed deterministic permutation of `b1_resid_cvar`'s selected support (using `freeze_permutation("hedging", feature_names)`).

### C. Primary Candidate & Complete Matched Roster (`B_t = 256`, **`z = 0`** Everywhere for Clean Unconfounded Attribution!)
Implement `ResidCVaRRace(basis_spec, *, penalty=0.25)` (`B_t = 256`: `16 × 4` calibration + `2 × 32` challenger + `2 × 64` fresh protected duel against `incumbent_idx = 0`, **`z = 0`**, ties to incumbent!):
- `basis_spec` supports either a column index tuple `support` (`v = standardized(c.features[:, support])`), a precomputed public linear projection matrix `V_4` (`v = standardized(standardized(c.features) @ V_4)`), or `"full"` (all `p = 78` features -> `b1_full_cold_resid`).
- `design = [1, standardized(proxy), v]`, `sites = greedy_design(design, 16, [inc])`, `batch = ledger.buy(sites, 4, "calibration")`.
- `obs = batch_risk(batch) - c.proxy_scores[sites]`, `score = c.proxy_scores + ridge_predict(v, sites, obs, penalty=0.25)`.
- `others = ordered_others(score, inc)`, then `ledger.race(others[:2], 32, 64)`.

Evaluate ALL **18 arms** on every forward target origin `c` (`8..23`) in randomized method order with exact paired streams (`replay_id=replay`, `study_id="p4v2-b1"`):
- **Ungated Attribution Family (all `B=256`, identical `16×4 + 2×32 + 2×64` race, **`z = 0`**)**:
  1. `b1_resid_cvar` *(Primary candidate)*
  2. `b1_centered_var`
  3. `b1_random_sup` *(Same-`z=0` random support attribution!)*
  4. `b1_proxy_only_sup` *(Zero-archive proxy-structure attribution!)*
  5. `b1_permuted_sup` *(Support permutation control!)*
  6. `b1_lowrank_public` *(Zero-archive public-geometry low-rank basis!)*
  7. `b1_full_cold_resid` *(Direct matched residual ridge on all 78 features!)*
- **Competent Direct & Zero-Call Controls**:
  8. `nominal` *(0 calls, incumbent `0`)*
  9. `filtered_moment_proxy` *(0 calls: recompute `projected_tracking_proxy` on the **EWMA volatility-filtered** past window `data.filter_window(past, vol_filter=data.VOL_FILTER)` and pick `argmin` over the **exact same 2,048 policies**! Never changes menu or incumbent!)*
  10. `hist_winner_transfer` *(Same-cost archive policy-ID transfer control: using the training prefix CRN archive, rank all policies evaluated across `train` by empirical average `cvar_8 - nominal_cvar_8` [with shrinkage toward 0 for low counts] or best recurring policy ID, and run a protected `2 × 128` fresh duel against `incumbent`! Note: tests whether recurring ID `1600` explains gains without features!)*
  11. `delayed_cold` (`ColdFullFeatureScreenDuel`, `256` calls)
  12. `delayed_es25` (`NominalSeededResidualRiskRace(0.25, "es")`, `256` calls)
  13. `advance_H64_cold` (`352` calls) and `advance_H64_es25` (`352` calls)
  14. `advance_H4_cold` (`1,792` calls) and `advance_H4_es25` (`1,792` calls)
- **Symmetric Causal Volatility-Gated Family (`vg_*`, using EXACT `prefix_q75` learned strictly on `train`!)**:
  - When `ev.trailing_vol(c) < prefix_q75`: return `incumbent_idx = 0` at **0 calls**!
  - When `ev.trailing_vol(c) >= prefix_q75`: reuse the exact corresponding arm decision (exact same CRN decision & calls)!
  - Evaluate symmetric `vg_` versions for ALL 6 key arms:
    - `vg_b1_resid_cvar`
    - `vg_b1_random_sup`
    - `vg_b1_full_cold_resid`
    - `vg_delayed_es25`
    - `vg_delayed_cold`
    - `vg_advance_H64_es25`
    - `vg_advance_H4_cold`

### D. Truth Scoring, Nominee Coverage & Summary Statistics
- For each replay (`40` replays default, `4` in `--synthetic` smoke) and each of the `16` forward origins:
  - Score EVERY distinct selected policy AND EVERY distinct **pre-duel nominee** (`challenger_idx` across all `b1_*`, `delayed_*`, `advance_*` arms — 100% nominee coverage!) on **two independent shared 4,096-path truth panels A & B** (`16` rows in `--synthetic`), using `Stream("p4v2-b1", "hedging", c.origin_id, replay, "truth-A" / "truth-B")`.
  - Compute BOTH **conservative gain `g_minus`** (`paired_gains(risk_primary, risk_comp).g_minus`) and **ordinary gain `g_ord`** (`within(comp) - within(primary)`), plus `mean_pnl_bp`!
  - Report:
    - Full table of every arm's gain over `nominal` (All 16 origins, High-vol causal origins, Normal-vol causal origins, average calls spent, incumbent pick rate).
    - **Key Falsification Contrasts (40-replay mean, SD, one-sided 97.5% Student LCL, conservative `g_minus` AND ordinary `g_ord`)**:
      - Ungated `b1_resid_cvar` vs: `nominal`, `filtered_moment_proxy`, `b1_random_sup`, `b1_proxy_only_sup`, `b1_lowrank_public`, `b1_full_cold_resid`, `hist_winner_transfer`, `delayed_es25`, `delayed_cold`, `vg_delayed_es25`, `vg_delayed_cold`, `advance_H64_es25`, `advance_H64_cold`, `advance_H4_cold`.
      - Volatility-gated `vg_b1_resid_cvar` vs: `vg_b1_random_sup`, `vg_b1_full_cold_resid`, `vg_delayed_es25`, `vg_delayed_cold`, `vg_advance_H64_es25`, `vg_advance_H4_cold`.
    - Pre-duel nominee quality (`within(nom) - within(nominee)`) with 100% coverage for every racing arm.
    - Support stability across the 40 replays per expanding prefix (`8, 12, 16, 20`).
    - Automatic **Pass/Stop Decision**:
      - `cleared_delayed_6p25` (beats all delayed & vol-gated delayed controls by `> 6.25 bp` conservative mean AND positive matched attribution vs `b1_random_sup`, `b1_proxy_only_sup`, `b1_lowrank_public`, `b1_full_cold_resid`),
      - `cleared_H64_5p00` (same vs `H64` controls at `> 5.0 bp`),
      - `cleared_H4_5p00` (same vs `H4` controls at `> 5.0 bp`).
- Support clean sharding (`--num-shards N --shard-index k --replays 40`) with atomic per-replay JSON checkpoints (`replay-{r:02d}.json`) via `metaprior_hedging.checkpoints.checkpoint` and atomic summary write (`b1_source_screen_summary.json`) when all `replays` checkpoints exist!

## 2. Verification Required
1. Run `pytest -p no:cacheprovider -q MetaPrior_FourPillars/tests/test_hedging_b1_screen.py` AND all existing tests (`test_hedging_g0.py`, `test_sivar_core.py`, `test_sivar_hedging_bridge.py`).
2. Test specifically in `test_hedging_b1_screen.py`:
   - `PermissionError` raised if any origin `>= 2011` is passed;
   - Strictly causal prefix cutoff `prefix_q75` (mutating future origins `8..23` does NOT change block 0's `prefix_q75`, archive, support, or `b1_proxy_only_sup` / `b1_lowrank_public`!);
   - Half A & Half B CRN archive independence & exact 256-call conservation per source origin;
   - `filtered_moment_proxy` uses filtered past window and returns a legal index in `0..2047` without changing the menu;
   - End-to-end synthetic 2-shard smoke (`--synthetic --replays 4 --num-shards 2`) verifying atomic aggregation, 100% nominee coverage, and zero NaN/Inf.
3. Keep `git status` strictly confined to the 3 new files. Do NOT commit or push.
