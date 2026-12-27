# Paper 4 v2 (`SIVAR-Race`) — Post-Build Plan-Fidelity & Integrity Audit Dossier (Pre-Pilot)

- **Repository**: `https://github.com/erzhu419/MetaPrior_FourPillars` (worktree branch `paper4/v2-sivar-race`)
- **Audited Code Commit**: `f04b5d9bc3b6a7bfd28b2b3962d18d90d392203b` (`src/` and `scripts/` code hashes locked; zero edits in frozen v1 fallback `paper4-v1-or-ready-20261214` / `62310b4b`)
- **Stage**: Pre-Pilot (`futility16` development screen clearance on real public data; confirmation splits `2024` EMS and `2018-2025` Hedging remain unconditionally sealed with `PermissionError`)
- **Independent Forensic Audits Completed**:
  - Round 1 Tier-L (`read-only` Codex `gpt-6.3-astra @ ultra`): `workflow/03_diagnosis/batch_011_v2_track1_track2_build/workerB_audit_sivar_ems.md` -> 14 findings identified and fixed (`db8d27af`).
  - Round 2 Tier-L (`read-only` Codex `gpt-6.3-astra @ ultra`): `workflow/03_diagnosis/batch_012_v2_p0_p1_closure_and_fhs/confirm_audit_all_tracks_report.md` -> 2 P0 + 4 P1 findings identified and fixed (`f04b5d9b`).
  - Round 3 Tier-L Verification (`read-only` Codex `gpt-6.3-astra @ ultra`): `workflow/03_diagnosis/batch_013_v2_final_p0_closure/p0_zero_verify_report.md` -> **`VERDICT: PASS (P0=0, P1=0)`**.
- **Automated Test Suite**: `132/132` tests passing across `tests/test_sivar_core.py`, `tests/test_ems_g0.py`, `tests/test_hedging_g0.py`, and `tests/test_sivar_hedging_bridge.py`.

---

## 1. Itemized Plan-vs-Implementation Fidelity Table

Reference plan: `workflow/01_brainstorm/PAPER4_V2_SIVAR_RACE_UPGRADE_PLAN.md` + `workflow/03_diagnosis/batch_009_v2_sivar_race_plan_review/attachments/Paper4_V2_Prebuild_Ruling.md` (`P0.1`–`P0.6`) + `04_triage_decision.md`.

| Plan Item | Status | Implementation Evidence & Notes |
|---|---|---|
| **Frozen v1 Fallback Preservation** (`62310b4b`) | **EXACT** | `git diff 62310b4b..HEAD -- MetaPrior_FourPillars/src/metaprior_var MetaPrior_FourPillars/src/metaprior_mmlib MetaPrior_FourPillars/src/metaprior_study3 MetaPrior_FourPillars/paper` is strictly empty (0 bytes). |
| **Core Static-Basis `SIVAR-Race`** (`B_t=64, 128, 256`, split-half scale-invariant projection $Q_j$, vectorized Sherman-Morrison Stage-1 greedy log-det, protected 2/3-finalist CRN duel/race, $m_{\text{safe}}=1$ incumbent protection) | **EXACT** | `src/metaprior_sivar/decoder.py`, `src/metaprior_sivar/sivar_race.py`. Vectorized Stage-1 executes in `0.302 ms` median at $K=2,048$. Split-half invariance and exact call accounting verified in `tests/test_sivar_core.py`. |
| **P0.1/P0.2 Matched-CRN Purchase & Equal-Cost / Equal-Clock Regimes** (`delayed`, `H=4, 16, 64`, timed `delayed/H4/H64`) | **EXACT** | `src/metaprior_sivar/baselines.py`, `src/metaprior_sivar/phase0.py`, `src/metaprior_ems/phase0.py`, `src/metaprior_hedging/phase0.py`. Clock caps anchored to source canary p95; partial calls preserved on timeout or exception (`P1-A`). |
| **P0.3 Toughest Residual-Risk & Structural Controls** (`NominalSeededResidualRiskRace` 5 variants, `OptDesignLinearRace`, `ColdDSPBO_CVaR`, `PersistentDirect`, `TimedBatchedSAA`, `TimedHistoricalEnumeration` `hist_enum`, G2 ablations `random/mean/signed/multitask/one_shot/duel96/cold_var_only/cold`) | **EXACT** | `src/metaprior_sivar/baselines.py`, `src/metaprior_hedging/whitebox_controls.py`. Independent full decision roster + call reconciliation + contrast gain reconstruction validated before ledger stripping (`P0-A`). `hist_enum` wired into all 6 Hedging timed G1 cells (`P0-B`). Hedging proxy expressed in 60-session bp CVaR units matching scalar loss (`P1-B`). |
| **P0.4/P0.5 Track 1 NYC EMS Spatial-Temporal Surge CVaR** (C99 `shift.c` + Python parity, 24 contiguous zones, 88 compact features, `2021-09-03` 28-day as-of cutoff, size-biased all-patient RU CVaR, G3 stress battery) | **EXACT** | `src/metaprior_ems/shift.c`, `simulator.py`, `data_custodian.py`, `menu_and_features.py`, `g0_audit.py`, `phase0.py`. 08:00 shift rebasing and long-drain retry parity verified; `high_load` reuses primary decisions and `permuted` shares cached base-law truth panels (`P1-C`). Real 2021-2022 FDNY CAD + pre-2021Q3 LION 21c road network staged; official cluster G0 running (`t242276`). |
| **P0.6 Track 2 Kenneth French 49-Industry Dynamic Hedging CVaR** (C99 `hedge.c` + Python parity, 49-industry buy-and-hold + financed 12-cluster short overlay, 60-day path-dependent bands/stops/margin/fees, causal past-only FHS) | **MODIFIED_OR_COMPROMISED** *(Good Drift — calibration refinement documented)* | Unfiltered stationary bootstrap failed 1998 vol calibration (`74.3%` error) and dynamic forward IGARCH overshot (`31.5%`); replaced on source-only data with textbook Hull-White (1998) RiskMetrics ($\lambda=0.94$) constant-horizon volatility-rescaled FHS (fixed 1% causal initial vol prior, 5-session embargo, RF unscaled) and independently validated on 8 untouched `1999-2000` held-forward source origins (`2.14%` vol err, `6.00%` MAD err; `P1-D`). Official cluster G0 (`t242284`, immutable `code_f04b5d9b`) **PASSED ALL 7 CHECKS**: `+24.12 bp` conservative headroom, `proxy_overlap = 0.0298`, non-convex winner-change rates `83.3%-91.7%`. |
| **R1 Deterministic 4-Operator Typed OR Grammar** (Build=16 / Gate=8 custody isolation, separately costed secondary study) | **EXACT** | `src/metaprior_sivar/grammar.py` implemented and unit-tested with strict Build/Gate isolation and comparator factory binding. Deferred in execution until static-basis `SIVAR-Race` clears G1-G3 on `dev80` (as precommitted in `04_triage_decision.md`). |
| **Confirmation Split Custody Seals** (`2024` EMS 96 origins, `2018-2025` Hedging 32 origins) | **EXACT** | Unconditionally raise `PermissionError` in `data_custodian.py` with zero public override kwargs; verified by unit tests and Codex `read-only` audit. |

- **Omissions count**: `0` (all pre-registered v2 primary components, controls, and R1 secondary module implemented; R2 Hegel LLM proposer was pre-deferred to Paper 5 in `04_triage_decision.md`).
- **Compromises / Good-Drift refinements count**: `1` (Track 2 FHS volatility rescaling refined from unfiltered stationary bootstrap to Hull-White 1998 RiskMetrics $\lambda=0.94$ constant-horizon FHS using only source 1998 refinement + untouched 1999-2000 held-forward source check).

---

## 2. Anti-Cheating, Non-Isomorphism & Mechanism Activation Verification

1. **Zero Cheating / Zero Spoilers / Zero Leakage**:
   - No target outcomes, future dates, or confirmation data enter source fitting, reference normalization, or G0 checks (`5-session` embargo in Hedging, `28-day` cutoff `2021-09-03` in EMS).
   - Track 1 (continuous-time discrete-event ambulance queueing/routing on NYC road graph, size-biased patient response-time CVaR) and Track 2 (discrete-time multi-asset financial path-dependent portfolio overlay with rebalancing bands, margin liquidation, and transaction fees) share ZERO domain physics or synthetic generator code (genuine heterogeneous tracks).
   - Independent `read-only` Codex Ultra audit (`p0_zero_verify_report.md`) confirmed full decision-roster + call-total + gain-reconstruction checks reject forged or zero-work checkpoints on both tracks.
2. **Core Mechanism Activation (Pre-Pilot Verified)**:
   - Track 2 official cluster G0 (`t242284`, `runs/hedging_f04b5d9b/g0.json`): `43,008` archive/enumeration calls and `24` source origins executed with `max_conservation_error = 5.995e-15`, `mean_conservative_headroom_bp = +24.12 bp`, `band_breach` trigger rate `90.0%`, `margin_breach` trigger rate `41.3%`, `winner_change_rate` `83.3%-91.7%`, and synthetic end-to-end `SIVARRace` smoke verifying all `160` G1 contrasts + G2 ablations + G3 stresses execute and conserve every call.
3. **Pre-Pilot Scope Disclosure**:
   - Real-data dev `futility16` / `dev80` baseline comparisons have not yet been executed; this pre-pilot dossier clears ONLY `futility16` (the pre-registered 16-replay development futility screen). Full real-data baseline dominance across the complete roster MUST be audited and reviewed by ChatGPT Web `6.3 Astra Pro` before any confirmation release.
