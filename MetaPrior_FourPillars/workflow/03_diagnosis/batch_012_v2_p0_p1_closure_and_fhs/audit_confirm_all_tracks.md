# Tier-L Read-Only Confirmation Audit — Wave 3 Closure (Core `metaprior_sivar`, Track 1 `metaprior_ems`, Track 2 `metaprior_hedging`)

You are serving as an independent `read-only` forensic code and statistical auditor (`gpt-6.3-astra @ ultra`) for **Paper 4 v2 (`MetaPrior_FourPillars`)**. Respond strictly in **English**.

## Scope (Read-Only Inspection ONLY — Zero File Writes)
1. **Verify P0/P1 Closure** on ALL 14 findings from `MetaPrior_FourPillars/workflow/03_diagnosis/batch_011_v2_g0_integration_and_audit/workerB_audit_sivar_ems.md` (P0 #1–#4, P1 #5–#13, P2 #14) across `src/metaprior_sivar/**`, `src/metaprior_ems/**`, `scripts/run_ems_*.py`, `tests/test_sivar_core.py`, `tests/test_ems_g0.py`.
2. **Full Forensic Audit of Track 2 Hedging & Shared Phase-0 Bridge**:
   - Inspect `MetaPrior_FourPillars/src/metaprior_hedging/**`, `MetaPrior_FourPillars/src/metaprior_sivar/phase0.py`, `MetaPrior_FourPillars/src/metaprior_sivar/protocol.py`, `MetaPrior_FourPillars/scripts/run_hedging_*.py`, `MetaPrior_FourPillars/tests/test_hedging_g0.py`, `MetaPrior_FourPillars/tests/test_sivar_hedging_bridge.py`.
   - Verify:
     a. **Zero Confirmation Leakage**: `2024` EMS and `2018–2025` Hedging confirmation origins are unconditionally blocked with `PermissionError` (no public override kwargs).
     b. **Hull–White (1998) RiskMetrics (`lambda=0.94`) FHS Causality**: Strictly uses past-only `<= s - 1 - 5` embargo window, fixed causal `1%` initial daily vol prior (ZERO tuning to 1998!), unit-variance standardized residuals, RF unscaled, zero lookahead into the 60 forward days.
     c. **Accounting & Execution Integrity (`hedge.c` & Python reference)**: `<= 1e-12` conservation, exact daily sequence (mark -> cash/carry/RF -> contractual margin closeout -> voluntary drawdown stop -> band rebalance -> terminal unwind), zero day `t+1` leakage, CRN order invariance (`0.0` diff), checked C99 array bounds and finite-input guards.
     d. **Call Conservation & Protocol Manifest**: Every Tier-1, Tier-2, G3, and timed competitor charges exact policy-scenario calls; `OptDesignLinearRace`, `NominalSeededResidualRiskRace`, `cold_var_only`, `H=4` & `H=64` advance gates, and immutable full manifest checks are all enforced; Stage-1 Sherman–Morrison vectorization is mathematically equivalent to the exact regularized log-det design (`1e-3 I + sum phi phi^T`).
     e. **Frozen v1 Integrity**: Zero diff in `src/metaprior_var/`, `src/metaprior_mmlib/`, `src/metaprior_study3/`, `paper/` vs tag `paper4-v1-or-ready-20261214`.

## Output Format
Start with `VERDICT: PASS (P0=0, P1=<m>)` or `VERDICT: FAIL (P0=<n>, P1=<m>)`, followed by a concise verification table of findings #1–#14 plus any newly discovered concrete P0/P1 bugs (with exact `file:line` and proof). Ignore off-roadmap pedantry.
