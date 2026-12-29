# Independent Forensic Re-Audit Prompt — ArchiveSubspaceIS Phase 2 (`v2.1`, `P0 = 0` Verification)

You are conducting a focused, strict **read-only** forensic re-audit of `/home/erzhu419/.local/state/kg-op/paper8-archive-subspace-is` to verify whether **`P0-01`**, **`P1-01`**, **`P1-02`**, **`P1-03`**, and the G4 near-tie clarification from `ArchiveSubspaceIS/workflow/03_diagnosis/batch_003_phase2_dev_v21/02_codex_audit.md` are completely resolved, with ZERO regressions and ZERO files touched outside `ArchiveSubspaceIS/`.

Write your entire report strictly in **English**. Modify **ZERO** files. Access **ZERO** sealed confirmation data (`case300` or KF49 `>= 2011-01-01`).

## Verification Checklist
1. **`P0-01` (Manifest-Compliant 250-Replay Promotion Eligibility)**:
   - Verify `run_phase2_dev_study.py` requires `stratified_replays_per_k == manifest_stratified_replays_per_k` (`250`) and test that a manifest-compliant full configuration with passing gates returns `full_dev_design == True`, `promotion == True`, and selects a single winning rule.
2. **`P1-01` (Literal Published Deo & Murthy `arXiv:2106.10236` Algorithm 1 SSIS)**:
   - Verify `baselines.py` implements $T_i(x) = x_i r_\beta^{\kappa_i(x)}$ with $\kappa_i(x) = \log(1+|x_i|)/\|\log(1+|x|)\|_\infty$, exact closed-form Jacobian $J(x)$, exact inverse $T^{-1}(z)$, pilot calibration charged inside `B` (pilot excluded from integration), exact defensive mixture density evaluated on **every** integration row (including nominal rows), finite-difference log-Jacobian error `< 1e-8`, inverse round-trip error `< 1e-12`, and probability unbiasedness. Confirm `quadratic_ssis_variant` / `deo_murthy_ssis` alias remain preserved.
3. **`P1-02` (Strict Predictor Feature-vs-Label Independence)**:
   - Verify `run_phase2_dev_study.py` extracts pre-outcome pilot features from replay `0` exclusively and computes predictor evaluation labels exclusively from replays `1..R-1`, with zero shared simulation rows even on exact nulls under CRN, while primary scorecards retain all `0..R-1` replays.
4. **`P1-03` & G4 Near-Tie Clarification**:
   - Verify `ieee_corrective_opf.py` clarifies severe-blackout (`t > 0.05` or aggregate ramp-box violation) semantics, has zero missed positive-loss OMC events, and keeps `omc_structural_trigger_defensive` full-support.
   - Verify `decision_gate()` uses the 12-task `aligned` regime for promotion while preserving `near_tie_diagnostic`.
5. **Isolation & Python 3.10 Compatibility**:
   - Confirm `MetaPrior_FourPillars/` Git tree is `4c433236fa766b60d63370aa56afa02a8ca8219b`, zero changes outside `ArchiveSubspaceIS/`, no stray `.pytest_cache`, and clean Python 3.10 execution.

## Required Structured Footer
End your report with:
```text
P0_COUNT: <int>
P1_COUNT: <int>
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: <yes|no>
verdict: <milestone_passed|needs_targeted_fix>
```
