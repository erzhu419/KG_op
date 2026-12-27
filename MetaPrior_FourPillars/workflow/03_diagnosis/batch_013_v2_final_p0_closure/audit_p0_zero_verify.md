# Fast Tier-L Read-Only Verification — Confirm `P0=0` Closure (`P0-A`, `P0-B`, `P1-A`–`P1-D`)

You are performing a focused `read-only` verification audit (`gpt-6.3-astra @ ultra`) on branch `paper4/v2-sivar-race` in `/home/erzhu419/.local/state/kg-op/paper4-v2-sivar-race`. Respond strictly in **English**.

Verify ONLY closure of the 2 P0s + 4 P1s from `MetaPrior_FourPillars/workflow/03_diagnosis/batch_012_v2_p0_p1_closure_and_fhs/confirm_audit_all_tracks_report.md`:
1. **P0-A**: Independent full decision roster validation + exact archive/online/truth call reconciliation + contrast gain reconstruction from `decisions` and `panel_risks` BEFORE stripping detailed ledgers; confirm zero-work and missing-`opt_design` checkpoints are rejected on both EMS and Hedging.
2. **P0-B**: `TimedHistoricalEnumeration` (`hist_enum`) wired into Hedging timed G1 (`timed_delayed`, `timed_advance_H4`, `timed_advance_H64` at 128 and 256) with exact deadline enforcement and call accounting.
3. **P1-A**: Partial completed call accounting preserved on exceptions in archive & truth purchases.
4. **P1-B**: Hedging `proxy_scores` expressed in basis-point CVaR units matching `scalar_losses` so `NominalSeededResidualRiskRace` subtracts `bp` from `bp`.
5. **P1-C**: EMS G3 `high_load` reuses base primary decisions and truth panels; `permuted` shares cached base truth panels for identical base-law policies.
6. **P1-D**: Untouched 1999–2000 held-forward source calibration check (`<= 25%` vol/MAD) + defensive C99 bounds/finite checks in `hedge.c` + frozen v1 diff empty.

Output ONLY `VERDICT: PASS (P0=0, P1=0)` (or `VERDICT: FAIL (P0=<n>, P1=<m>)`) + a 6-row verification table with exact `file:line` evidence. Keep read-only (zero file writes).
