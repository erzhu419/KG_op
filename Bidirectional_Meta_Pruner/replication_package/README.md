# Double-Anonymous Reviewer Replication Package

Standalone, double-anonymous verification package accompanying the manuscript
**"Set-Level Conformal Localization in Repeated Mixed-Integer Optimization: Guarantees, Mechanisms, and Limits"**.
All host paths, account identifiers, source-repository commit hashes, and internal scheduler metadata have been stripped.

## 1. Quickstart (Single Fail-Closed Command)

Requirements: Python `>= 3.10`, `numpy`, `scipy`, `matplotlib`.

```bash
python3 reproduce_all_tables_and_figures.py
```

(Pass `--verify-only` in strictly read-only environments to run every assertion in memory without creating `output_tables/` or `output_figures/`.)

Running this command from any clean copy of `replication_package/` executes strictly package-relative, fail-closed checks (exiting non-zero if any required input file is missing, duplicated, or numerically inconsistent):

1. Verifies all 19 required data files, the pinned SHA-256 digest of `data/study2_execution_SHA256SUMS.txt`, and **2,131** unique valid SHA-256 manifest entries.
2. Recomputes **Table 2** directly from the 48-target Study 2 ID vectors, asserting all **13/13** primary component estimates, $t$-statistics, and one-sided $p$-values (using relative tolerance for tiny $p$-values), all **4** global Holm-adjusted $p$-values, the 10,000-resample target-level bootstrap floor (`4/10,001 = 0.0004`), Welch interaction degrees of freedom and 95% CIs, and all **4/4** prespecified secondary contrasts.
3. Recomputes **Table 3** and **Tables EC.9–EC.10** across all 288 Study 2 evaluation blocks, asserting all **20/20** archive-specific ID $Y_{\mathrm{primary}}$ means, all per-archive ID ($n=48$) and OOD ($n=12$) exact two-sided 95% Clopper–Pearson intervals, fixing intensity means, and `OptSet-Coord-EB+B0` total (`191 GOOD, 0 BAD, 0 AMBIGUOUS, 97 uncertified`).
4. Audits **Table EC.8** directly against all **6/6** offline calibration diagnostics (`data/stage2_diag/{mmcn_p1,mcnf_b}_archive_{0,1,2}_diag.json`), including offline Archive 2 (`MMCN_P1` Archive 2: `34/60` EB probe improvements).
5. Recomputes **Table EC.11** (both 50% and 100% training attribution for `OptSet-Coord-EB` and `CS-WarmLocPred`, plus `OptSet-Coord-Equiv`, `Witness-Coord-EB`, and `OptSet-EB` probes vs. `Witness` `25.4 / 55.3` targets) from unrounded IEEE-754 per-archive ID means and exact offline cost scalars (`data/study2_per_archive_id_means.json` + `stage2_diag/*.json`).
6. Independently sums all **229** sanitized individual compute receipts (`data/study2_receipts_229.json`), cross-checks them against both embedded family receipt arrays and `data/study2_receipt_summary.json` (`28.09552 h` pre-gate, `16.83051 h` post-gate, `44.92603 h` paid total, `35.32481 h` completed item-wall, and every stage subtotal).
7. Audits **Study 1** (**Table 1** and **Tables EC.3–EC.7**), explicitly labeled `[COPIED SEALED SUMMARY CHECK]` for archived CFLP summaries (including all 10-arm Primary/Mixed cells of EC.3, all 8 archives of EC.4, all gap counts of EC.5, all 8 epoch-scheduling/node rows of EC.6, and all 4 CFLP grids of EC.7) alongside direct recomputation of the 144-target Welch–Satterthwaite `Agg-Loc (YA)` vs. `Nearest-Context` contrast ($p = 0.4419$).
8. Writes **8** reproduced CSV tables to `output_tables/` and invokes `generate_figures.py` to generate all **6** vector PDF and PNG figure files (`fig1_localization_vs_stopping`, `fig2_study2_contrasts_and_arms`, `fig3_three_regime_and_safety`) in `output_figures/`.

## 2. Package Contents

```text
replication_package/
├── README.md
├── reproduce_all_tables_and_figures.py      # Fail-closed verification, table emission & figure generation
├── generate_figures.py                      # Package-relative vector PDF/PNG generator (Figures 1-3)
└── data/
    ├── optionc_study2_global_holm_summary.json
    ├── optionc_study2b_mmcn_confirmation_summary.json
    ├── optionc_study2a_mcnf_confirmation_summary.json
    ├── optionc_study2_breakeven_audit.json
    ├── optionc_study2_confirmation_gate.json
    ├── study2_per_archive_id_means.json     # Unrounded IEEE-754 per-archive x split x 10-arm stats + exact EC.11 cost scalars
    ├── study2_receipts_229.json             # All 229 sanitized individual Study 2 compute receipts
    ├── study2_receipt_summary.json          # Reconciled stage & gate compute subtotals
    ├── study2_execution_SHA256SUMS.txt      # Pinned 2,131-file SHA-256 manifest of sealed Study 2 mirror
    ├── stage2_diag/                         # All 6 offline calibration diagnostics (Archives 0, 1, 2 x 2 networks)
    │   ├── mmcn_p1_archive_{0,1,2}_diag.json
    │   └── mcnf_b_archive_{0,1,2}_diag.json
    ├── phase1b_tracka_confirmation_summary.json
    ├── phase1b_tracka_v2_diagnostics.json
    ├── phase1b_tracka_v2_reporting_addendum.json
    └── path2a_dev_gate_summary.json
```

## 3. Transparent Four-Tier Audit Scope

Consistent with the manuscript's Data and Code Availability statement and Electronic Companion Section EC.7:

1. **Directly recomputed from archived vectors, per-archive block aggregates, diagnostics, and 229 receipts:** Table 2 (all 13 primary components, Holm tests, 10,000-resample bootstrap, and 4 secondary contrasts), Table 3, Tables EC.8–EC.10, the 229-receipt compute ledger, and Figures 2–3.
2. **Copied sealed Study 1 summaries:** Study 1 Table 1 and Tables EC.3–EC.7 are audited directly against packaged sealed CFLP summaries (clearly tagged `[COPIED SEALED SUMMARY CHECK]` in script output; the 144-target `Agg-Loc (YA)` vs. `Nearest-Context` contrast is recomputed from packaged per-target paired differences).
3. **Explicit cost-allocation scenarios:** Table EC.11 uses unrounded IEEE-754 per-archive ID savings, exact archive reference and calibration walls, and documented 3-archive-averaged neural/LSTM training times under both 50% and 100% joint-training attribution.
4. **Illustrative schematic & non-replayed callback histories:** Figure 1(a) plots illustrative schematic curves rather than empirical solver traces. Compact Study 2 block records retain discovery endpoints, certificate timestamps/objectives, $B_0$ forward-only trigger flags, and receipts; full intermediate MIP callback traces were not archived and cannot be replayed from summary files alone.

## 4. Negative-Control Verification

To confirm fail-closed behavior in any temporary copy of this directory:
- Removing any `data/stage2_diag/*.json` file or `data/study2_execution_SHA256SUMS.txt` exits non-zero.
- Replacing `data/study2_execution_SHA256SUMS.txt` with 2,131 repeated copies of its first valid line exits non-zero (digest and unique-path checks).
- Perturbing `data/study2_receipt_summary.json` (`n_receipts = 1`, `total_eff_h = 999.0`) exits non-zero.
- Adding `+1.0 s` to `MMCN_P1` `CS-WarmLocPred` discovery times in `data/optionc_study2b_mmcn_confirmation_summary.json` exits non-zero (13-component check).
