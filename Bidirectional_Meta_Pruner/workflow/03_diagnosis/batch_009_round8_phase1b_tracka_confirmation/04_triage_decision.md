# Round-8 Triage Decision: Phase 1B Signed Off; Zero-Recompute Reporting Fixes Closed; Strategic OR Fork Paused for User Decision

- **Round**: 8 (`batch_009_round8_phase1b_tracka_confirmation`)
- **Tier-1 Codex Truth Audit**: `PASS_WITH_MINOR_NOTES` (`02_codex_audit.md`)
- **Tier-2 ChatGPT `6 Pro` Max Senior-Editor Audit**: `pass_with_reporting_fixes` (`03_web_diagnosis.md` / `reviews/20261129_1553_round8_phase1b_confirmation_gpt6pro_review.md`)
- **Phase 1B Confirmatory Cohort (`phase1b_tracka_v2`, `11,520/11,520` runs, `111.35977146 / 130.0 core-hours`)**: **EXECUTION, LEDGER, ROUND-7 P2 & MAIN HOLM VERDICTS OFFICIALLY VERIFIED (`phase1b_rerun_required: false`)**.
- **Pre-Registered Main Hypotheses (`H_1`, `H_2`, `H_3` for `Dynamic-RstarQ`)**: **NONE REJECTED** (`p_IUT = 0.9963, 1.0000, 0.9944`, Holm adj `p = 1.0`, `dynamic_superiority_confirmed: false`). All claims of dynamic or neural superiority on $T_{\mathrm{stat},2\%}$ are permanently stopped.

## 1. All 4 Zero-Recompute Reporting Corrections (`R8-P1-1..4`) Closed Immediately (`0` New Solver Calls)

Exported cleanly in `experiments/phase1b_tracka_v2_reporting_addendum.json` (plus corrected typo in `01_handoff.md`):
1. **`R8-P1-1`**: Benchmark dimensions corrected from `15/45/64` typo to exact frozen manifest **`24` facilities / `48` customers / `32` scenarios** (`F_primary` & `F_mixed`).
2. **`R8-P1-2`**: Direct exploratory paired sufficient statistics `(n, mean_D, s2_D, v_f, SE, T, df, p1, p2)` + all **144 target-level paired differences** for `YA-Cut-Only vs NearestContext-LPComp` (and key secondary pairs) permanently archived in `phase1b_tracka_v2_reporting_addendum.json`.
3. **`R8-P1-3`**: Exact per-cell `(total_denom, n_finite_gap, count_gap_le_0p01, count_gap_le_0p02, min_gap, mean_gap, p95_gap, max_gap)` across all 4 cells & 10 arms permanently archived, plus zero-recompute `execution_audit` epoch/MILP-wall/restart breakdown.
4. **`R8-P1-4`**: All 8 outer archives' real `stage2_receipt.json` calibration thresholds (`q_hat_Y`, `q_hat_YA`, `q_hat_YA_pac`, `scales`), `q_YP_le_q_YA_ok = True` (`8/8`), `q120_distinct_from_q60 = True` (`8/8`), and `.pkl` SHA-256 fingerprints permanently archived.

## 2. Strategic Fork (Paused Explicitly for User Decision — ZERO Unauthorized New Compute!)

- **Option 1 — Path 2A (GPT-6 Pro Recommended): Bounded Independent Same-Risk Mechanism Study (`<= 6 core-hours` Dev Gate -> Optional Separate Pre-Registered Confirmation -> Hard Stop to Path 2B if Negative)**:
  - **Step 2A-0 (Dev Gate, `<= 6 core-hours`, max 4 native grids × 12 dev targets)**: e.g. $(I, J, S) \in \{(30, 60, 32), (36, 72, 32)\} \times \xi \in \{0.01, 0.03\}$, selected strictly on native primal-dual separation (`>= 9/12` hit offline 2% in `<= 5s`, `<= 8/12` prove global 2% in `30s`, offline valid witnesses feasible so `n_cal=60` does not degenerate `q_(58) = +inf`), NEVER selected by `YA` win-rate over `NN` and NEVER filtering test sets by `NN` failure.
  - **Step 2A-1 (Pre-Registered 7-Arm Confirmation under a New Separate Budget — NOT squeezed into old `18.64h` remnant)**: 2×2 factorial (`Full-Cold`, `NN60 -> Full`, `YA-Cold`, `NN60 -> YA` single-solve no epoch restarts) + `NN60 -> Y` (aggregate vs coordinate ablation) + **`NN60 -> Full + Same-Risk Calibrated Statistical Stopping` ($\eta=2\%, \delta=0.05$, policy-independent lower bound $L_{\mathrm{meta}}(C)$ or strict train60/cal60 isolation)** + **`NN120` strong deterministic full-domain baseline**, paired with parallel OR theory on substitutable discrete structures ($4^m$ vs $2^m$ combinations + non-redundancy + proof-cost link).
  - **Hard Stop Rule**: If the 6h dev gate fails to find clean primal-dual separation + feasible offline witnesses, OR if Path 2A confirmation shows `NN -> YA` does not beat `NN -> Full + Same-Risk Stat Stop`, immediately pivot to Path 2B without hunting harder grids.
- **Option 2 — Path 2B (Narrower Computational / Methodological Paper Now — Zero New Compute)**:
  - Retain the full verified `11,520`-run Phase 1B cohort cleanly as a high-rigor computational/methodological & negative-mechanism paper (combinatorial geometry `YA >> Y`, service-separated certification contracts, epoch-scheduling confound, retrieval vs neural/dynamic falsification) positioned at a venue whose scope matches the verified evidence without chasing additional cluster compute.
- **Option 3 — Path 1 (Write for *Operations Research* Directly with Current `24/48/32` Evidence — Not Recommended by GPT-6 Pro)**:
  - High OR referee rejection risk because simple `NearestContext-LPComp` already achieves `100%` observed ID global 2% certification at `5.41s` vs `YA-Cut-Only`'s `5.14s` statistical certification and ICML 2026 Clarke–Stellato already covers conformal early stopping on CFLP-medium.
