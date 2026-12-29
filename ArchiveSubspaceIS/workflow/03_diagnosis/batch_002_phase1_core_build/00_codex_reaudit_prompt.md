# Independent Re-Audit Prompt — ArchiveSubspaceIS Phase 1 (`P0 = 0` Verification)

You are conducting a strict **read-only** forensic re-audit of `/home/erzhu419/.local/state/kg-op/paper8-archive-subspace-is` to verify whether ALL **6 P0 blockers** and **7 high-impact P1 issues** from `ArchiveSubspaceIS/workflow/03_diagnosis/batch_002_phase1_core_build/02_codex_audit.md` are completely resolved, with ZERO regressions, ZERO cheating/leakage, and ZERO changes outside `ArchiveSubspaceIS/`.

Write your entire report strictly in **English**.

## Required Verification Checklist

1. **`P0-01` (Unconditional Sealed-Data Enforcement)**:
   - Verify `benchmarks/ieee_corrective_opf.py` and `benchmarks/kf49_nonlinear.py` have NO `allow_sealed_confirmation=True` override bypass in this dev build.
   - Verify IEEE rejects `case300` AND verifies the exact pinned dev SHA-256 **before** parsing bus/branch matrices (even if renamed).
   - Verify KF49 unconditionally enforces `19990101 <= start <= end <= 20101231` and stops streaming ZIP lines immediately at `key > 20101231` without reading sealed rows.
2. **`P0-02` (Realized Fitted-Subspace Orthogonality for ALL 3 Exact-Null Controls)**:
   - Verify `make_kf49_suite` and `make_supply80_suite` accept `archive_basis`, build exact-null events strictly in the orthogonal complement of `archive_basis`, and `run_phase1_dev_study.py` rebuilds all 3 suites with `archive_basis=U_m1` after archive fitting.
   - Independently check realized full-size archive fits on all 3 domains: verify `||D_null @ U_hat||_F < 1e-10` AND probe exact-null conditional probability under focused modes (must match nominal `p` within MC error, NOT the old `2.585%` vs `1.000%` leak!).
   - Verify population-disjoint stress controls remain labeled as empirical shifts (`is_exact_null=False`), NOT exact null.
3. **`P0-03` (Exact Pairwise Equal-Task Harmonic VRF)**:
   - Verify `run_phase1_dev_study.py` computes $H_{A:C} = [\frac{1}{T}\sum_t (\mathrm{MSE}_{A,t}/\mathrm{MSE}_{C,t})]^{-1}$ directly against every comparator `C`, returning `None` if any `MSE_{C,t} == 0`, with zero task dropping.
   - Reproduce the prior 2-task counterexample (`MC=[1,1]`, `Primary=[1,1]`, `ArchiveCE=[1,9]`) and verify the reported pairwise harmonic VRF is **1.8** (NOT 5.0).
4. **`P0-04` (Strict `v2` G5 Upper-95% CI Consistency)**:
   - Verify strict `v2` G5 enforces `mse_ratio_vs_mc_upper_95 <= 1.25` across ALL three metrics (`p_raw`, `p_cv`, `cvar_99`), alongside exact Clopper-Pearson one-sided 95% LCL `>= 0.95`.
   - Verify the two previously reproduced false passes (`IEEE-118 p=.020 B=256`, `Supply80 p=.010 B=512`) now FAIL strict G5 honestly.
5. **`P0-05` (Complete R&S Baseline Matrix for G4)**:
   - Verify `RS_ARMS` includes all 15 required arms (including `cold_projected_ce_is`, `naive_warm_is`, `zerosim_proxy_best_is`, `axis_aligned_tuned_rank`, `unimodal_single`, `unimodal_antipodal`) and G4 checks dominance over the complete comparator family.
6. **`P0-06` (Variance-Ratio & Target Mass-at-Zero Diagnostics)**:
   - Verify `variance_ratio == (M_2 - p^2) / (p * (1 - p))` (reproduce `Q=P, p=0.25 -> 1.0`, NOT `0.25`).
   - Verify target `P(L=0)` is reported separately from proposal `Q(L=0)` diagnostics.
7. **Bundled High-Impact P1s (`P1-01/02/03/06/07/08/09`)**:
   - `P1-01/02`: Physical R&S call ledger separated from allocated allowance; policy evaluation wall time tracked; paired Student-t CIs for exact & tolerance PCS and per-comparator regret.
   - `P1-03`: Analytical/quadrature exact CVaR truth for exact-null controls (verify IEEE `p=0.005 -> 60.0` exact, zero finite oracle-bank error).
   - `P1-06`: `fit_archive_modes` invariant to eigenvector sign flips AND orthogonal basis rotations (`U -> U Q`).
   - `P1-07`: KF49 archive vs target sign configurations strictly disjoint (zero sign-vector overlap across archive vs target).
   - `P1-08`: Source-code, manifest-content, and NPZ-content hashes included in prepared/shard provenance; `--use-kf49-fixture` forbidden outside `--smoke`.
   - `P1-09`: Single-thread HiGHS (`threads=1`) + IEEE replay-block sharding bit-exact with single-shard execution.
8. **Isolation & Hygiene**:
   - Confirm `MetaPrior_FourPillars/` Git tree is still bit-exact (`4c433236fa766b60d63370aa56afa02a8ca8219b`), zero tracked changes outside `ArchiveSubspaceIS/`, and no stray `.pytest_cache` outside `ArchiveSubspaceIS/`.
   - Note any remaining minor P1/P2 caveats honestly (e.g., `P1-04` IEEE off-trigger balance, `P1-05` SSIS quadratic-transform naming caveat for manuscript transparency) without artificially inflating non-blocking documentation caveats into P0s.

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
