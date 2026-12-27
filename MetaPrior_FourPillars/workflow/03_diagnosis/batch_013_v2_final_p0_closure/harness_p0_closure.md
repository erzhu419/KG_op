# Neon Surgical Harness Prompt — Final P0/P1 Closure (`P0-A`, `P0-B`, `P1-A`–`P1-D`)

You are executing a fast, surgical Cycle-2 `workspace-write` closure pass on branch `paper4/v2-sivar-race` in `/home/erzhu419/.local/state/kg-op/paper4-v2-sivar-race`. Respond strictly in **English**.

## Authoritative Audit to Close (Read First)
`MetaPrior_FourPillars/workflow/03_diagnosis/batch_012_v2_p0_p1_closure_and_fhs/confirm_audit_all_tracks_report.md` (EXACTLY 2 P0s + 4 P1s; ALL 14 prior items except #4/#5 are already PASS — do NOT break any passing check!).

## Strict File Whitelist
- ALLOWED ONLY:
  - `MetaPrior_FourPillars/src/metaprior_sivar/**`
  - `MetaPrior_FourPillars/src/metaprior_ems/**`
  - `MetaPrior_FourPillars/src/metaprior_hedging/**`
  - `MetaPrior_FourPillars/tests/test_sivar_core.py`, `test_ems_g0.py`, `test_hedging_g0.py`, `test_sivar_hedging_bridge.py`
- FORBIDDEN: ZERO edits to `src/metaprior_var/`, `src/metaprior_mmlib/`, `src/metaprior_study3/`, `paper/`, or any confirmation split (`2024` EMS / `2018–2025` Hedging).

## Exact 6 Surgical Fixes (Add a Deterministic Regression Test for Each!)

1. **P0-A (Eliminate zero-work / incomplete checkpoint bypass in BOTH EMS & Hedging)**:
   - In `src/metaprior_sivar/protocol.py`, `src/metaprior_ems/inference.py`, `src/metaprior_ems/phase0.py`, `src/metaprior_hedging/inference.py`, and `src/metaprior_hedging/phase0.py`:
     - Independently enumerate ALL required `decisions` keys per origin (`primary`, every Tier-1 direct & timed entrant including `opt_design`, every G2 ablation, every G3 stress decision) inside the immutable protocol manifest.
     - Validate every saved replay checkpoint BEFORE stripping `decisions` / `panel_risks`:
       (a) verify `archive_calls == expected_archive_calls` (> 0),
       (b) verify every required decision key exists in `row["decisions"]` with exact valid `calls_charged` & `stage` product consistency,
       (c) verify `row["online_calls"] == sum(d["calls_charged"] for d in row["decisions"].values())` and `row["truth_calls"] > 0` matches distinct evaluated policies $\times 2 \times \text{truth\_rows}$,
       (d) recompute every `row["contrasts"][label]` directly from `row["decisions"][left/right]["policy_idx"]` and `row["panel_risks"]` and assert agreement (`abs diff <= 1e-9`)!
     - Add regression tests reproducing the auditor's two attacks: (i) zero-call empty-decision fabricated checkpoint MUST raise `ValueError`; (ii) removing `opt_design` from `decisions` and adjusting `online_calls` MUST raise `ValueError`!

2. **P0-B (Add Mandatory White-Box `TimedHistoricalEnumeration` to Track 2 Hedging Timed G1)**:
   - Wire `whitebox_controls.historical_enumeration` (scoring all 2,048 policies across past-only rolling windows / vectorized batched paths inside the exact locked clock allowance `cap` for `timed_delayed` and `cap + archive_cpu / H` for `timed_advance` at `H=4` and `H=64`) as an explicit timed G1 entrant (`hist_enum`) in `metaprior_sivar/phase0.py`, `metaprior_hedging/planning.py`, `metaprior_hedging/inference.py`, and `metaprior_sivar/protocol.py`!
   - Record its exact `calls_charged`, `wall_seconds`, and `policy_idx` in `decisions`, and include `timed_delayed/{128,256}/hist_enum`, `timed_advance_H4/{128,256}/hist_enum`, and `timed_advance_H64/{128,256}/hist_enum` in the mandatory G1 roster & protocol manifest!

3. **P1-A (Partial-call accounting on exceptions in archive & truth purchases)**:
   - In `metaprior_sivar/decoder.py:buy_archive`, `metaprior_sivar/phase0.py`, and `metaprior_ems/g0_audit.py:truth_panels`, accumulate completed calls in a ledger/exception attribute (`exc.calls_charged` / `partial_calls`) when a subsequent batch raises an error, and add a regression test reproducing `4/12` archive & `4/8196` truth failure preserving exact completed call counts (`>= 4`, zero lost work)!

4. **P1-B (Fix Track 2 proxy unit mismatch for `NominalSeededResidualRiskRace`)**:
   - In `metaprior_hedging/whitebox_controls.py` & `menu_and_features.py`, convert the deterministic convex tracking proxy score strictly into **basis points of 60-session CVaR scale** (specifically `expected_60d_mean_loss_bp + 2.0627 * sqrt(60 * daily_var) * 10000.0 + expected_fee_bp`, strictly deterministic from past-only 1,260-day covariance & policy params!) so `proxy_scores` and `scalar_losses` share identical **bp** units (`O(100-1000 bp)`), making `NominalSeededResidualRiskRace`'s residual subtraction (`Y - proxy`) genuinely unit-consistent! Add a unit test verifying `proxy_scores` are in `bp` scale and non-trivially affect residual-risk predictions (`> 1.0 bp` difference when zeroed)!

5. **P1-C (Fix EMS G3 `high_load` stream reuse & base-law truth-panel caching)**:
   - In `metaprior_ems/phase0.py`: for the `high_load` stratum (which uses the **unchanged** base-law simulator and unchanged `primary` support!), DO NOT re-run `SIVARRace` under a fresh `"p4v2-stress-high_load"` namespace — directly **reuse** the exact already-computed base `128/primary` and `256/primary` decisions and base `risk` truth panels! For `permuted` (which runs on the **unchanged** base-law simulator with permuted support), score any policy already present in base `risk` from the shared cached base `panel_risks` (only simulating genuinely new distinct policy indices under the SAME base truth panels!). Only modified-physics stresses (`fleet`, `offload`) use their own stress evaluator & truth panels. Add a regression test verifying `high_load` policy matches base `primary` identically and shares truth panels!

6. **P1-D (Transparently document 1998 generator refinement & add untouched 1999–2000 source-only held-forward calibration check in Track 2 G0)**:
   - In `metaprior_hedging/g0_audit.py` and `README.md`, explicitly label `1998` as `calibration_refinement_1998` (noting the prior unfiltered & dynamic-EWMA failures transparently) AND add an **untouched fresh held-forward source-only validation check on 1999–2000** (8 quarterly origins strictly inside the `1990–2010` source period, ZERO dev or confirmation access, same `<= 25%` vol & MAD threshold!). Also add defensive dimension-product & finite checks inside `hedge.c` (`size_t` safe indexing).

## Verification Commands (MUST Run & Pass Before Exiting)
1. Full 4-suite `pytest -q` (`test_sivar_core.py`, `test_ems_g0.py`, `test_hedging_g0.py`, `test_sivar_hedging_bridge.py`) — ALL PASS.
2. Re-run official Track 2 `run_hedging_g0.py --data-dir /home/erzhu419/.cache/metaprior_hedging_data` and report BOTH `1998` AND untouched `1999–2000` vol/MAD errors + `passed / eligible_for_dev`!
3. Run synthetic smoke of BOTH `run_ems_phase0.py` and `run_hedging_phase0.py` verifying `hist_enum` is present in Hedging timed G1, full checkpoint gain reconstruction passes, and frozen v1 diff is EMPTY.
