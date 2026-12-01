# Double-Anonymous Reviewer Replication Package

**Manuscript**: *Set-Level Conformal Localization in Repeated Mixed-Integer Optimization: Guarantees, Mechanisms, and Limits*  
**Package Version**: `1.0-or-submission` (strictly double-anonymous; zero author names, host paths, or account identifiers)

---

## 1. Quick Verification (Zero Cluster Required, < 5 Seconds)

From this `replication_package/` directory (Python >= 3.10 with `numpy`, `scipy`, `matplotlib`):

```bash
python3 reproduce_all_tables_and_figures.py
```

This single command:
1. Recomputes **Table 2** (all four primary Holm hypotheses $H_{\mathrm{III},1}, H_{\mathrm{III},2}, H_{\mathrm{III},3}, H_{\mathrm{cross}}$ and all four prespecified secondary contrasts) directly from the 48-target ID vectors in `data/optionc_study2b_mmcn_confirmation_summary.json` and `data/optionc_study2a_mcnf_confirmation_summary.json`, verifying exact agreement against `data/optionc_study2_global_holm_summary.json`.
2. Recomputes **Table 3** and **Tables EC.8–EC.10** (delivery, fixing intensity, archive-specific Clopper–Pearson 95% intervals for ID $n=48$ and OOD $n=12$, and all six pre-gate/deployed archive calibration diagnostics from `data/stage2_diag/`).
3. Recomputes **Table EC.11** (full-precision comparator-specific projected service-score crossovers $N_{a:b} = (C_a - C_b)/(\bar{Y}_b - \bar{Y}_a)$ under both 50% and 100% training attribution scenarios for `OptSet-Coord-EB` and `CS-WarmLocPred`, plus probe payback over `Witness-Coord-EB`).
4. Verifies **Table 1** and **Tables EC.3–EC.7** from Study 1 archived summaries (`data/phase1b_tracka_*.json`, `data/path2a_dev_gate_summary.json`).
5. Verifies the 229-receipt compute ledger subtotals (`44.9260 h` paid allocated, `35.3248 h` item-wall) from `data/study2_receipt_summary.json`.

---

## 2. Explicit Audit Scope & Four Verification Tiers

To distinguish computational sealing from manuscript-level checks transparently:

1. **Directly Endpoint-Reproducible Statistics (Tables 1–3, EC.3–EC.10; Figures 2–3)**: Every reported mean, SE, $t$-statistic, Welch degrees of freedom, Holm-adjusted $p$-value, bootstrap floor, GOOD/BAD/AMBIGUOUS/uncertified count, Clopper–Pearson interval, fixing intensity, and calibration diagnostic is computed programmatically from the archived JSON files in `data/`.
2. **Explicit Cost-Allocation Scenarios (Table EC.11)**: Reference-solve and calibration walls are exact archive-level measurements; neural arc-predictor training ($764.2 / 3 = 254.73$\,s/archive) and LSTM training ($372.0 / 3 = 123.99$\,s/archive) ran across all three archives in single jobs, so both 50% single-arm and 100% joint-training attributions are explicitly computed and reported.
3. **Illustrative Schematic (Figure 1(a))**: Figure 1(a) plots synthetic conceptual trajectories illustrating pre-search domain restriction versus fixed-trajectory early stopping; it is not an empirical solver trace.
4. **Retained Execution Flags Without Raw Callback Replay**: Compact per-block records preserve discovery endpoints, certificate timestamps and objectives, $B_0$ forward-only trigger flags, and compute receipts (accompanied by the byte-for-byte SHA-256 manifest covering all 2,131 Study 2 execution artifacts). Full intermediate MIP callback histories were not stored in the compact blocks and cannot be independently replayed from the summary JSONs alone.
