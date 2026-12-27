# Neon Surgical Harness Prompt — Wave 3: Close ALL Tier-L P0 (#1–#4) & P1 (#5–#13) Audit Findings + Track 2 Hull–White RiskMetrics FHS G0 + Stage-1 Vectorization

You are executing an authorized `workspace-write` surgical repair pass on branch `paper4/v2-sivar-race` in `/home/erzhu419/.local/state/kg-op/paper4-v2-sivar-race`. Respond strictly in **English**.

## 1. Authoritative Inputs (Read First)
1. `MetaPrior_FourPillars/workflow/03_diagnosis/batch_011_v2_g0_integration_and_audit/workerB_audit_sivar_ems.md` (ALL 4 P0s, 9 P1s, and P2 #14 — fix EVERY ONE cleanly!).
2. `MetaPrior_FourPillars/workflow/03_diagnosis/batch_009_v2_sivar_race_plan_review/attachments/Paper4_V2_Prebuild_Ruling.md`.

## 2. Strict File Whitelist & Anti-Drift Ban
- **ALLOWED paths ONLY**:
  - `MetaPrior_FourPillars/src/metaprior_sivar/**`
  - `MetaPrior_FourPillars/src/metaprior_ems/**`
  - `MetaPrior_FourPillars/src/metaprior_hedging/**`
  - `MetaPrior_FourPillars/scripts/run_ems_*.py`, `MetaPrior_FourPillars/scripts/run_hedging_*.py`
  - `MetaPrior_FourPillars/tests/test_sivar_core.py`, `test_ems_g0.py`, `test_hedging_g0.py`, `test_sivar_hedging_bridge.py`
- **STRICTLY FORBIDDEN**:
  - ZERO edits to `src/metaprior_var/`, `src/metaprior_mmlib/`, `src/metaprior_study3/`, `paper/`, or any frozen v1 file.
  - NEVER access or unlock `2024` EMS confirmation or `2018–2025` Hedging confirmation origins.
  - NEVER commit raw CSV/ZIP/GIS data files into Git.

## 3. Mandatory Repairs (Every Item Must Have a Deterministic Regression Test)

### A. Close ALL 4 Blocking P0 Findings from `workerB_audit_sivar_ems.md`
1. **P0 #1 (Shift-change rebasing in `src/metaprior_ems/shift.c` & `simulator.py`)**:
   - At 08:00 (28,800 s), preserve every in-transit vehicle's active travel leg (current departure point, destination, departure time). Store the new policy home as a `pending_home` and initiate relocation to `pending_home` ONLY after arrival or diversion.
   - Add Worker B's exact deterministic regression test to BOTH C99 and Python engines (`t=28799` return `1->0`, new home `2` at `28800`, high-priority zone-1 incident at `28801`: response must be identical `3 s`, NOT `100 s`!).
2. **P0 #2 (Remove public `allow_confirmation=True` bypass in BOTH Track 1 EMS AND Track 2 Hedging)**:
   - Remove the `allow_confirmation` Boolean override parameter from all public dev-build entry points in `metaprior_ems/data_custodian.py`, `metaprior_ems/menu_and_features.py`, and `metaprior_hedging/data_custodian.py`! Hard-seal `year >= 2024` (EMS) and `year >= 2018` (Hedging) unconditionally with `PermissionError` in the development build. Update tests to verify rejection through every public entry point (and zero way to override via kwargs).
3. **P0 #3 (Long-drain retry accounting in `shift.c` & `simulator.py`)**:
   - Return the first incomplete policy index from the C99 kernel when road-clock blocks run out. Preserve all completed policy results in the batch and resume ONLY the unfinished policy suffix after extending the road clock (logging retry count separately).
   - Add Worker B's exact `[1846, 175]` vs `[175, 1846]` order-invariance call-count regression test verifying identical completed shift counts in both orders!
4. **P0 #4 (Missing `OptDesignLinearRace` competitor + immutable full protocol manifest in BOTH EMS & Hedging `inference.py`)**:
   - Add a genuine **Regularized Optimal-Design Linear Elimination (`OptDesignLinearRace`)** competitor to `metaprior_sivar/baselines.py` (using G/D-optimal regularized linear design on $\Psi(x)$ with elimination + protected final duel, obeying exact call conservation!) and include it in BOTH EMS and Hedging Tier-1 rosters.
   - Define an **immutable protocol manifest** (`expected_origins`, `expected_g1_contrasts`, `expected_g2_contrasts`, `expected_g3_contrasts`, `expected_timeout_keys`) enforced in BOTH `metaprior_ems/inference.py` and `metaprior_hedging/inference.py` (with a separate explicitly marked synthetic mini-manifest for `--synthetic` tests). Verify in a regression test that passing an incomplete single-origin or single-contrast checkpoint raises `ValueError`!

### B. Close ALL 9 Substantive P1 Findings + P2 #14
5. **P1 #5 (Mid-batch exception call accounting)**: In `Ledger.buy()` (`sivar_race.py`) and evaluators, validate inputs before dispatch and propagate partial completed-path counts and elapsed time on exceptions; record failed stages explicitly.
6. **P1 #6 (High-precision weighted RU threshold search in `metrics.py`)**: Replace sequential `longdouble` cumsum with exact grouped/compensated high-precision summation (`math.fsum` / Kahan-Neumaier or exact integer numerator tracking using known trace denominators) around the `tau=0.05` boundary. Add Worker B's exact `4096 * 790` weighted boundary regression test confirming `lower_minimizer == 0.0` and exact `50.0` crossed risk!
7. **P1 #7 (Strict 28-day as-of EMS Q1–Q3 fit cutoff)**: Fit 2021 Q1–Q3 geometry/workload/service/reference inputs strictly through **`2021-09-03`** (`<= HOLDOUT - 28 days`) so ALL 92 Q4 validation days (including Oct 1) obey a universal 28-day release lag with zero leakage! Update the prefix invariance test to reconstruct fitted inputs from truncated days.
8. **P1 #8 (Per-origin/replay setup timing + hardware metadata)**: Measure common setup cleanly per origin/replay (or explicitly record conditioned setup), log node/CPU/compiler metadata, and add deadline checks inside batch execution so `TimedDirect` / `TimedPrimary` cannot massively overrun wall-clock caps.
9. **P1 #9 (Matched cold variance-only G2 control)**: Add `cold_var_only` (keeping the exact primary 3-slope mean design `[intercept, proxy, 2 mean anchors]` fixed while expanding ONLY the variance basis to all features) to G2 in BOTH EMS and Hedging, retaining full-mean/full-var `cold` as a Tier-1 competitor!
10. **P1 #10 (Fixed G3 support permutation locked once in G0)**: Generate ONE fixed seeded permutation of the frozen feature IDs in G0 (stored in `g0.json` with digest) and apply that exact fixed permutation in G3 across all replays (both EMS and Hedging).
11. **P1 #11 & #12 (`RecursiveR1Grammar` fixes)**: Pass a **comparator factory** `direct_factory: Callable[[], Strategy]` into `RecursiveR1Grammar.gate()` so stateful `PersistentDirect` instantiates cleanly per replay (add regression test verifying 0 false fallbacks across replay 0 and replay 1!). Bind `SourceTask` provenance `(study_id, track, replay_id, depth, scenario_keys_sha256)` and enforce uniqueness/verification at `seal()` and `gate()`.
12. **P1 #13 (Complete mechanism controls)**: Add `joint_mean_var`, `frozen_sign`, `no_protection` ablations, and optional source-depth runner support (`r_s in (2, 4, 16, 32)`) cleanly in `metaprior_sivar/decoder.py` & `sivar_race.py` and both `phase0.py` runners (marking secondary mechanism claims cleanly under Holm adjustment!).
13. **P2 #14 (`shift.c` input validation & `size_t` indexing)**: Validate all service distributions, probabilities (`isfinite` and in `[0,1]`), recovery times, and road multipliers before C99 dispatch (add NaN-probability rejection test!), and use checked `size_t` arithmetic for array indexing in `shift.c`.

### C. Track 2 Hedging: Textbook Hull–White (1998) RiskMetrics (`lambda = 0.94`) Volatility-Rescaled FHS + Stage-1 Sherman–Morrison Vectorization
14. **Hull–White (1998) RiskMetrics (`lambda = 0.94`) Constant-Horizon FHS (`vol_filter="hw_ewma94"`)**:
    - Why: Forward IGARCH recursion ($\alpha+\beta=1.00$ with zero mean reversion) exploded on Sept 1998 (`26.15%` vs `17.90%`, `31.5%` error). By contrast, textbook **Hull & White (1998) RiskMetrics $\lambda = 0.94$ Volatility-Rescaled FHS** (standardize past 1,260-day returns by causal EWMA $\hat\sigma_t$, normalize standardized residuals $z_t$ to unit variance, stationary-block-bootstrap $z_{\pi(h)}$, and rescale by origin causal volatility forecast $\hat\sigma_{\mathrm{cur}}$ — NO explosive forward IGARCH feedback, ZERO tuning to 1998, strictly `<= s - 1 - 5` embargo!) achieves **`11.82%` vol error and `5.50%` MAD error** on 1998 (more than 2× inside the `25%` G0 gate!).
    - Implement `vol_filter="hw_ewma94"` as the primary generator in `metaprior_hedging/data_custodian.py` & `g0_audit.py` (preserving `"none"` unfiltered as a diagnostic sensitivity).
    - Re-run official `run_hedging_g0.py --data-dir /home/erzhu419/.cache/metaprior_hedging_data` and verify **`passed == True`, `eligible_for_dev == True`** across block means `5, 10, 20`!
15. **Vectorize `SIVARRace` Stage-1 Greedy Log-Det Selection (`sivar_race.py`)**:
    - Replace slow per-candidate matrix determinant/inverse calls with vectorized **Sherman–Morrison rank-1 inverse updates** (`inv_M @ Phi.T` once per step, leverage scores `sum(Phi * (Phi @ inv_M), axis=1)` in pure BLAS!) so Stage-1 online screening runs in **`< 1–2 ms`** for `K = 2,048` and `TimedPrimary` completes comfortably inside the C99 canary cap with `0%` timeouts!

## 4. Mandatory Verification Before Exiting
1. Run full combined `pytest` across all 4 test suites (`test_sivar_core.py`, `test_ems_g0.py`, `test_hedging_g0.py`, `test_sivar_hedging_bridge.py`) — ALL PASS.
2. Run official `run_hedging_g0.py --data-dir /home/erzhu419/.cache/metaprior_hedging_data` and confirm **`passed == True, eligible_for_dev == True`** (print exact 1998 vol/MAD errors, headroom, and canary wall-clock!).
3. Run synthetic end-to-end smoke of BOTH `run_ems_phase0.py` AND `run_hedging_phase0.py` confirming **0 timeouts** on `TimedPrimary`, exact call conservation, and full immutable manifest validation!
4. Confirm `git diff --stat paper4-v1-or-ready-20261214 -- MetaPrior_FourPillars/src/metaprior_var MetaPrior_FourPillars/src/metaprior_mmlib MetaPrior_FourPillars/src/metaprior_study3 MetaPrior_FourPillars/paper` is EMPTY.
