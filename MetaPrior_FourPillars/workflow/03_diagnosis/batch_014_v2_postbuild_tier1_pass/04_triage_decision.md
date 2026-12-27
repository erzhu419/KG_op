# Batch 014 Neon Triage Decision — Unanimous Stop-Loss on Paper 4 v2 (`SIVAR-Race`) Upgrade

- **Date**: 2026-12-28
- **Active Branch**: `paper4/v2-sivar-race` (audited code/results at `67449e3ddb1935149ead2b92e6742bdb0af694a8`)
- **Frozen v1 Fallback**: `paper4-v1-or-ready-20261214` (`62310b4ba4e88292cceeeedd88841d703304b42c`) — verified **0 bytes diff** across `src/metaprior_var`, `src/metaprior_mmlib`, `src/metaprior_study3`, and `paper/`.
- **Web Ruling Reviewed**: `03_web_diagnosis.md` + `attachments/Paper4_Batch014_Milestone_Ruling.md` + `attachments/Paper4_Batch014_Checks.py` (ChatGPT Web `6.3 Astra Pro` max effort, `621.7 s`, zero downgrade, all SHA-1 pins and numerical assertions independently executed and verified `PASS` locally).

---

## 1. Independent Verification of `6.3 Astra Pro` Claims

Every analytical and empirical point in `Paper4_Batch014_Milestone_Ruling.md` was verified locally via `Paper4_Batch014_Checks.py` (exit code 0, `PASS`):

1. **Track 1 (NYC EMS) — Confirmed RETIRE**:
   - Registered `U=264` fails Q4 calibration decisively (`median +59.6%`, `p90 +231.7%`, `p95 +303.1%`), yields only `+4.016 s` mean conservative headroom across 4 source origins (`recommend_futility = True`), and shows zero physical-graph ranking lift near the proxy leaders (`physical` Spearman `0.0477`, top-quartile precision `0.2031` vs `main_effects` `0.0546` / `0.2656`).
   - Only `U=440` and `U=480` pass all four Q4 tolerances (`<=15%/15%/20%/25%`), and at those calibrated fleets source headroom collapses to `+1.61 s` and `+0.09 s` (far below `15 s`).
   - `2023` dev and `2024` confirmation remain strictly untouched and sealed.

2. **Track 2 (Kenneth French 49-Ind Hedging) — Confirmed STOP Registered v2**:
   - `futility16` stops decisively even excluding all timed cells: `45/74` untimed G1 upper limits fall below margin (`108/160` overall), including `primary vs cold` at `B=256`: delayed `-7.59 bp` (u99 `+1.89 < 6.25`), `H64` `-12.05 bp` (u99 `-5.27 < 5.00`), `H4` `-28.54 bp` (u99 `-20.51 < 5.00`).
   - Source G0 headroom (`+24.12 bp` mean) is heavily skewed by crisis regimes: median `-3.27 bp`, 6 high-vol origins `+148.22 bp`, 18 normal-vol origins `-17.24 bp`, leave-2009-out `+0.77 bp`, excluding 2009–2010 `-12.62 bp`; only 10/24 origins positive; fixed policy ID `1600` accounts for the largest crisis wins.
   - **Decisive New Adversarial Catch**: Granting direct `delayed_es-25` the exact same causal trailing-volatility abstention gate (run in high-vol, keep `nominal` in normal-vol) yields `+13.81 bp` on the 3-fold source OOF mix vs ungated `B1` `+12.07 bp` and gated `B1` `+13.88 bp` — collapsing `B1`'s apparent advantage to **`+0.07 bp`** (vs `6.25 bp` required margin). Moreover, `B1 - B5` (`+9.94 bp`) was confounded by differing `z` (`0` vs `0.5`), and at `r=4` or `r=8` empirical 95%-CVaR is simply `max(Y)`, severing any direct link to the Gaussian variance-support theorem.
   - `2018–2025` confirmation (32 origins) remains strictly untouched and sealed; `dev80`, `R1`, and `R2` are NOT launched.

3. **Unanimous Convergence (`direction_refuted` on the Registered v2 Operational Upgrade)**:
   - Empirical results across three real-data operational benchmarks (`MMLIB100` in v1 Study 2, `NYC EMS` G0, and `Kenneth French 49-Ind Hedging` `futility16`), `6.3 Astra Pro` (max), and Neon independently converge on the same conclusion: **STOP the registered v2 `SIVAR-Race` upgrade and do NOT delay submission of the already-reviewed, OR-ready frozen v1 manuscript (`paper4-v1-or-ready-20261214`, `62310b4b`)**.

---

## 2. Three Stop-Loss Options Presented for PI Sign-Off

Per `research-relay-workflow` §0.5 Rule #4 (Unanimous Direction-Refuted Stop-Loss Brake), Neon closes Round 10 with `--verdict direction_refuted --strategic-fork` and pauses for PI decision among:

- **Option 1 (Recommended by Both Neon & `6.3 Astra Pro`): Submit Frozen v1 (`paper4-v1-or-ready-20261214` at `62310b4b`) to *Operations Research* Immediately**
  - Keep `67449e3d` archived on `paper4/v2-sivar-race` as the clean, stopped v2 research record (with optional 4-sentence scope disclosure if desired in production copy, without claiming Theorem 3 validation).
  - Run `loop_controller.py stop` on the v2 code upgrade branch and proceed directly to final v1 submission packaging / journal upload.
- **Option 2: Run One Tightly Bounded, Source-Only `B1` Falsification Screen on Hedging (Separate Future Research Investment, No Delay to v1)**
  - Execute the exact source-only expanding-window protocol (`8/12/16/20 -> next 4`, 40 paired replays, matched `z=0` random/proxy-only controls, volatility-gated `ES-25`/`cold` + filtered-moment proxy) ONLY if a credible high-frequency buyer contract is defined first; stop immediately on any margin miss.
- **Option 3: Pivot to a Separate Future Operational Paper on SNDlib Abilene Traffic Engineering (Pre-Build Cut-Bound Ceiling Test First)**
  - Before writing any simulator, compute the cheap directed-cut / fractional MCF LP upper bound $1 - \mathrm{CVaR}_{.95}(L)/P$ on public SNDlib Abilene 5-minute traffic matrices (`64` 15-min epochs = 16 hours); proceed ONLY if the optimistic ceiling clears `15%` and a feasible policy beats `0.85 P` on fresh source data.
