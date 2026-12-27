# Tier-L Forensic Read-Only Audit — Core `metaprior_sivar` & Track 1 `metaprior_ems`

You are serving as an independent `read-only` forensic code and statistical auditor (`gpt-6.3-astra @ ultra`) for **Paper 4 v2 (`MetaPrior_FourPillars`)**. Respond strictly in **English**.

## Scope (Read-Only Inspection ONLY)
Inspect ALL files under:
- `MetaPrior_FourPillars/src/metaprior_sivar/**`
- `MetaPrior_FourPillars/src/metaprior_ems/**`
- `MetaPrior_FourPillars/scripts/run_ems_g0.py`, `MetaPrior_FourPillars/scripts/run_ems_phase0.py`
- `MetaPrior_FourPillars/tests/test_sivar_core.py`, `MetaPrior_FourPillars/tests/test_ems_g0.py`

Compare line-by-line against `MetaPrior_FourPillars/workflow/03_diagnosis/batch_009_v2_sivar_race_plan_review/attachments/Paper4_V2_Prebuild_Ruling.md` (`P0.1`–`P0.6`, `§2`, `§3`, `§5`, `§6`, `§7`).

## Specific Forensic Checklist (Flag Concrete P0/P1 Bugs with Exact File:Line Citations)
1. **Call Conservation & Hidden Calls**: Verify EVERY algorithm (`SIVARRace`, `DirectSAA`, `TopProxyDirectRace`, `IncumbentNeighborDuel`, `NominalSeededResidualRiskRace`, `ColdFullFeatureScreenDuel`, `ColdDSPBO_CVaR`, `StaticOneShotSurrogate`, `SingleDuel96`, `PersistentDirect`, `TimedBatchedSAA`, `TimedDirect`, `RecursiveR1Grammar`) charges every single simulator evaluation honestly (zero free peeks, zero uncharged calibration/validation calls, exact 64/128/256 budgets).
2. **CRN & Anti-Leakage**: Verify `EMSEvaluator` (both `shift.c` and Python reference) maintains exact policy-order invariance, zero future leakage beyond the 28-day release lag, hard `PermissionError` sealing all 2024 confirmation origins, and zero truth-panel sharing across independent replays.
3. **P0.1–P0.6 Protocol Compliance**:
   - Stage-1 calibration (`4x4`/`8x4`/`16x4`, `k_S <= 1/2/4`, greedy log-det `1e-3 I`, ridge `0.1` on standardized slopes, unpenalized intercept, `q=2`, clamp variance >= 0 before sqrt, `m_safe=1` protected incumbent).
   - Size-biased EMS all-patient RU CVaR (`1/N` per trace weight, fixed exogenous `N` denominator) vs scalar tagged-patient variance decoder.
   - Split-half scale-invariant projection score `Q_j` (zero-denominator handling, menu centering, RMS normalization, feature-ID tie break).
   - `NominalSeededResidualRiskRace` (top-64 proxy + 64 greedy farthest diverse, `.25/.50/0` screening fractions, scenario-group cross-fitting, RU ES pseudo-response, scaling cleanly to `C_H` at `H=1,4,16,64,256,inf`).
   - `RecursiveR1Grammar` (strict Build=16 inner folds `8->4 / 12->4`, 4 operators, max 3 rounds / 12 additions / 120 cols / 4 active, ZERO Gate=8 feedback into proposal synthesis!).
4. **C99 Engine & Cluster Scale-Safety**: Audit `shift.c` for memory leaks, out-of-bounds array indexing, integer overflow, NaN propagation, wall-clock timeout handling, and whether 16/80 replays on `node001–node006` will hit disk/RAM/runtime issues.
5. **Output Format**: Start with `VERDICT: PASS` or `VERDICT: FAIL (P0=<n>, P1=<m>)`, followed by numbered findings sorted by severity (`P0` blocking bugs vs `P1` substantive issues vs `P2` minor notes), each with exact `file:line`, minimal proof/repro, and concrete surgical fix. Ignore off-roadmap pedantry.
