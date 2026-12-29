# Independent Forensic Audit Prompt — ArchiveSubspaceIS Phase 2 (`v2.1`, Pre-Cluster Sweep)

You are conducting a strict **read-only** forensic audit of `/home/erzhu419/.local/state/kg-op/paper8-archive-subspace-is` (`paper8/archive-subspace-is`) for **Phase 2 (`v2.1`)** against `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2_1.json` BEFORE we execute the full 3-domain Phase 2 cluster sweep.

Write your entire report strictly in **English**. Modify **ZERO** files. Access **ZERO** sealed confirmation data (`case300` or KF49 dates `>= 2011-01-01`).

## Forensic Audit Checklist

1. **Sealed-Split & Sibling Isolation**:
   - Confirm `MetaPrior_FourPillars/` Git tree is still bit-exact (`4c433236fa766b60d63370aa56afa02a8ca8219b`), zero tracked changes outside `ArchiveSubspaceIS/`, and no stray `.pytest_cache` outside `ArchiveSubspaceIS/`.
   - Confirm `ieee_corrective_opf.py`, `kf49_nonlinear.py`, and `run_phase2_dev_study.py` unconditionally block `case300` and KF49 `>= 2011-01-01` (no bypass flag), verify SHA-256 before parsing, and run cleanly on **Python 3.10** (no `file_digest`, no 3.11-only `fromisoformat` failures).
   - Confirm `run_phase1_dev_study.py` is untouched and Phase 1 historical defaults (`h_min=3, alpha=0.10, alpha_rule="fixed"`, `deo_murthy_ssis`) remain intact.

2. **Phase 2 Core Estimators (`gates_and_estimators.py`)**:
   - Verify `default_h_min(B)` returns `(3, 4, 4)` at `B = (128, 256, 512)`.
   - Verify `G_C_sqrt` ($b'_j \propto \sqrt{b_j}$) and `G_C_adapt` ($b'_j = 0.5 b_j + 0.5 a_j$ with exposure-normalized smoothed pair hit rates) preserve valid normalized proposal weights summing to 1, keep `G_C` orientation probabilities `u_j`, and satisfy exact Theorem 1 probability unbiasedness.
   - Verify `alpha_rule == "adaptive_h"` ($\alpha(H) = 0.25$ for $h_{\min} \le H \le 5$, $0.10$ for $H \ge 6$) is strictly pilot-measurable, uses the exact same `alpha_eff` in both sampling and the mixture likelihood-ratio denominator, and satisfies exact Theorem 1 probability unbiasedness.
   - Verify RU CVaR tail diagnostics (`tail_fill_frac`, `tail_underfilled`, `pos_loss_max_weight`, `eff_tail_obs`) match the discrete RU top-tail allocation formula.

3. **Theorem 5 Safety Certificates & Stratified Verification (`safety_certificates.py`)**:
   - Independently verify `certify_all_27_exact_nulls` for `h=(3,4,4)`: confirm all 27 cells clear `1.25` (max `ru_upper <= 1.25`, `p_raw_upper <= 1.25`, `p_cv_upper <= 1.25`), confirm error enclosures (quadrature refinement + outer-tail chi-square envelope) conservatively maximize numerator and minimize denominator, and confirm old `h=(3,3,3)` fails 4/27 cells.
   - Verify `run_stratified_null_verification` samples exact uniform $k$-subsets conditional on `H=k`, uses the actual gate and fresh independent integration draws, recombines with exact $\mathrm{Bin}(n_0, p)$ weights + conservative upper-tail remainder, and has zero pilot-to-integration leakage.

4. **Faithful Published SSIS & Stronger KF49 OMC (`baselines.py`)**:
   - Audit `deo_murthy_ssis_published`: verify finite-difference Jacobian accuracy (`< 1e-7`), verify exact proposal density $q(z)$ is evaluated on **EVERY** integration row (including nominal defensive draws), verify exact unbiasedness ($\mathbb{E}_Q[W \mathbf{1}_E] \equiv p$), and verify honest budget charging (`n0 + n2 == B`, pilot excluded from integration). Also verify `quadratic_ssis_variant` is cleanly retained.
   - Audit `omc_kf49_pair_intersection`: verify exact bivariate normal pair probabilities $S_{ij}$, exact conditional 2D truncated normal sampling + independent orthogonal complement, exact overlap count $N_{\mathrm{pair}}(Z)$, and exact probability unbiasedness on a KF49 task.

5. **IEEE `P1-04` Off-Trigger Feasibility Repair (`ieee_corrective_opf.py`)**:
   - Verify off-trigger rows NEVER silently return `0.0` when aggregate ramp bounds (`lower.sum() <= total <= upper.sum()`) or balanced ramp-box thermal feasibility are violated across ALL 6 policies!
   - Verify certified feasible off-trigger rows still avoid unnecessary LP solves (fast vectorized witness) and verify OMC trigger support covers aggregate ramp-box violations cleanly.

6. **Phase 2 `v2.1` Runner, Fresh Dev Split & Promotion Scorecard (`run_phase2_dev_study.py`)**:
   - Confirm fresh independent dev split (`suite_seed=2027`, `seed=20261230`), exact fitted-subspace exact-null orthogonality (`< 1e-10`) on all 3 domains, exact pairwise equal-task harmonic VRF, ALL common arms exported in `all_domains`, nested paired task-cluster bootstrap 95% lower bounds with fail-closed zero-denominator handling, extended R&S with TOST operational equivalence margin (`0.15 * crude_mc_regret`) & physical vs allocated call ledger, separated static-proposal leakage vs per-pilot raw second moment, and **ZERO target-outcome leakage** in the pre-outcome transfer-benefit predictor!
   - Check sharding determinism (2-shard vs 1-shard bit-exactness), single-thread HiGHS (`threads=1`), and estimate full cluster runtime & memory on 24 workers.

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
