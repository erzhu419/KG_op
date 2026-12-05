# Batch 004 Triage Decision — Candidate 1 (`ECPF-SCBO`) Post-Build Tier-1 Audit

- **Round**: 4 (`batch_004_c1_ecpf_qual_probe_build`)
- **Audited Branch & Commit**: `paper3/ecpf-progressive-bo` @ `b475eb9253553e8adc92137d21694c3aadc29452`
- **Tier-1 Audit Source**: `02_codex_audit.md` (`Codex gpt-6.2-sol @ ultra`, `read-only`)
- **Audit Verdict**: `NEEDS_FIX` (`4` P0 blockers, `7` P1 material hardening items)
- **Triage Authority**: Gemini Neon (Coordinator)

## Triage Disposition (11/11 Accepted — Zero Overrules)

All 4 P0 blockers and all 7 P1 material hardening findings are genuine, concrete, and reproduced against the exact shipped code. Every item is accepted for a single surgical Round 5 hardening pass (`batch_005_c1_tier1_hardening`) delegated to `Codex gpt-6.2-sol @ ultra` (`workspace-write`) under a strict file-whitelisted Surgical Fix Contract, followed by independent local verification (`pytest -v -W error` + `--dry-run`) and a fresh `read-only` Tier-1 Codex confirmation pass before opening the 60-shard cluster pilot.

### Accepted P0 Blockers (`4`)
1. **`C1-P0-1` (Clip-Safe CRN Pathwise Envelope + ServiceNet Quotient Bound)**:
   - In `MultiEchelonInventory30D.crn_diff_bounds` and `StochasticServiceNetwork28D.crn_diff_bounds`, wrap raw difference bounds `[raw_lo, raw_hi]` with the exact 1-Lipschitz monotone clipping identity: `lo = max(-span, min(raw_lo, 0.0))`, `hi = min(span, max(raw_hi, 0.0))` (with tiny outward ULP safety slack when `bv > 0`, clamped to `[-span, span]`).
   - Also fix the algebraic quotient bound in `StochasticServiceNetwork28D.crn_diff_bounds` (`d_util = np.minimum(d_load / cmin_a + (load_max_b / (cmin_a * cmin_b)) * d_cap, d_load / cmin_b + (load_max_a / (cmin_a * cmin_b)) * d_cap)`) so the raw Lipschitz envelope is 100% pathwise exact everywhere on `[0, 1]^28`.
2. **`C1-P0-2` (Same-Stream CRN Paired Promotion Rule)**:
   - In `ecpf_arms.py`, remove historical-mean comparison (`f_m_list[active_inc_idx]`) from ALL `ECPF-SCBO` certified promotion fallbacks; require strictly positive **same-stream CRN paired mean** `mean(F_cat[:inc_r] - F_inc_cat) > 0.0` (with `inc_r > 0`) whenever `active_inc_x is not None` and `test_win.rejects(delta_feas)` has not yet fired (for `cur_r >= 256`, including `cur_r == R`). Align `docs/01_literature_and_theory_brief.md` verbatim with the `min(cur_r, 128)` bounded-rung pairing & same-stream paired promotion rule.
3. **`C1-P0-3` (Complete Deterministic Decision/Pairing/Certification/Event Replay in Aggregator)**:
   - In `run_c1_qual_probe.py`, bind shard `alpha_feas` and `alpha_prune` to manifest values, enforce arm-specific fidelity / fixed-low Phase-1+Phase-2 audit schedules and full budget consumption (`cum_reps == C_tot`), and deterministically replay EVERY arm's evaluation, incumbent pairing, Cert A/B/C stopping, promotion, `verify_records`, and `incumbent_events` timing directly from `X_obs` streams, failing closed on any forged decision, timing, or never-evaluated certified design.
4. **`C1-P0-4` (Strict `ROADMAP.md` Qualification Gate Predicates)**:
   - In `run_c1_qual_probe.py`:
     - **Gate 1 & Gate 2**: Strictly require **anytime true-feasible compute-AUC 95% LCB > 0** (never allowing terminal contrast to substitute for negative AUC LCB) AND non-inferior/superior final true feasible objective (`mean >= 0.0`), plus safer-or-equal trajectory false-certification & feasibility on Gate 2.
     - **Gate 3**: Gate `ECPF-SCBO` on **trajectory** false-certification rate (`any_false_certification_in_trajectory <= alpha_feas`) per domain AND overall, AND require `Uncertified-Progressive-SCBO` to strictly violate safety (`unc_any_fc_mean > alpha_feas`) with zero escape hatch via objective superiority.
     - **Gate 4**: Gate `ECPF-SCBO > midpoint_0p5` and `ECPF-SCBO > nominal_policy` with 95% LCB > 0 on **all 4 cells individually** AND both pooled domains.

### Accepted P1 Material Hardening Items (`7`)
5. **`C1-P1-1` (Strict Acquisition Margin & Shared Batch-Size Parity)**:
   - Share the exact same nominal certification reference delta `delta_ref = hurwitz_alpha_spending_delta(1, alpha_feas)` in `_analytical_cert_margins` across all 3 certified arms (so identical variance inputs yield bit-for-bit identical acquisition margins), share a single deterministic `_shared_batch_size(n_obs)` schedule across all 5 arms (`q=1` for `n_obs < 40`, scaling smoothly for larger `n_obs`), and document exact TR & Phase-2 audit-rank alpha-spending semantics transparently in `docs/01_literature_and_theory_brief.md`.
6. **`C1-P1-2` (Truthful Documentation of Heteroscedastic GP Numerical Safeguards)**:
   - Document verbatim in `docs/01_literature_and_theory_brief.md` and `workflow/ROADMAP.md` the exact variance floor (`1e-10`), standardized observation variance cap (`25.0`), and deterministic `256`-point precision-plus-locality training window when `N > 256` (`MAX_GP_TRAIN_POINTS = 256`).
7. **`C1-P1-3` (Strict Floor `f_infeas_floor = L_F - 1.0` & Contract-Capped Payoff Alignment)**:
   - Set `self.f_infeas_floor = float(self.F_bounds[0]) - 1.0` (`-66.0 < -65.0 = L_F`) in both benchmarks so `f_infeas_floor` is strictly below every attainable scenario payoff and expected objective; document clearly in `docs/01_literature_and_theory_brief.md` and `workflow/ROADMAP.md` that the operational objective is the contract-capped expected payoff `E[clip(F_raw, L_F, U_F)]` reported without secondary ceilings.
8. **`C1-P1-4` (Strict Checkpoint Numeric Validation & Clean Exit `2`)**:
   - Validate every field of cached `checkpoints` with `_is_strict_int`, `_is_strict_finite_num`, and exact `bool` checks inside `_verify_arm_receipt` so string `"nan"` and non-numeric types (e.g., lists) always raise `ValueError` and produce clean `INVALID_COHORT` / CLI exit `2`.
9. **`C1-P1-5` (Scheduled Pool Collection, Fast Reference Sanity Check & Retryable Publication)**:
   - Avoid unnecessary 80M Sobol design-scenario recomputation inside `aggregate_c1_qual_probe` (use lightweight `n_sobol_probe=256`, `< 1.5s` across all 4 cells, while keeping full 16 reference evaluations on `R_test = 10,000`).
   - Run remote aggregation in `collect_c1` through `scheduleurm` (`scheduler.py submit` across `node001..node006`, `vram=0`, single-threaded BLAS, `--ram-mb 8192`) + `dispatch` + `wait-for`, instead of hard-pinning compute directly on `node001` with a 300s SSH timeout.
   - Replace deadlocking `.collect_claimed` with unique per-attempt temp file + atomic exclusive POSIX hard link `ln "$pending" "$rem_summary"` + cleanup so retries after any crash succeed cleanly.
10. **`C1-P1-6` (Strict Atomic Exclusive Publication & Canonical 4-Root Disjointness)**:
    - Remove unsafe `EPERM`/`EXDEV` direct-write fallback in `_write_json_exclusive` (keep atomic `tmp` + `fsync` + `os.link` fail-closed only).
    - Replace remote `mv -T` with atomic exclusive `ln` + `rm -f` in `collect_c1`, and add remote `realpath -m` canonical disjointness + nanosecond `stat` verification against all 4 frozen roots in `dispatch_c1_cluster.py`.
11. **`C1-P1-7` (Paired Seed-Block Pooled Domain Bootstrap)**:
    - Compute domain-pooled paired contrasts via seed-level balanced regime means `0.5 * (Delta_RegimeA[s] + Delta_RegimeB[s])` resampled across `n_seeds = 15` seed blocks (`boot_idx_cell`), preserving the exact `15+15` regime balance and cross-regime seed pairing in every bootstrap replicate.

## Routing Decision for Round 5
- **Fixer**: `Codex gpt-6.2-sol @ ultra` (`sandbox = workspace-write`) — localized, high-precision mathematical, verification, and infrastructure fixes across 6 whitelisted files in `candidate1_progressive_fidelity/` (+ `ROADMAP.md` alignment by Neon).
- **Post-Fix Gate**: Independent `pytest -v -W error` + `dispatch_c1_cluster.py submit --dry-run` + push to `paper3/ecpf-progressive-bo` + separate `read-only` Tier-1 Codex confirmation audit (`0 P0 / 0 P1`).
