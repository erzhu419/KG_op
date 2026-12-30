# Independent Read-Only Forensic Audit — Isolated Study 2 (`v3`) Package

Please respond strictly in **English**.

You are an **independent, zero-context forensic auditor** (`sandbox: read-only`) inspecting the newly built isolated Study 2 package under **`ArchiveSubspaceIS/study2/`** against:
1. `ArchiveSubspaceIS/workflow/03_diagnosis/batch_006_study2_v3_prospective_plan/attachments/ArchiveSubspaceIS_R6_prebuild.md`
2. `ArchiveSubspaceIS/workflow/03_diagnosis/batch_006_study2_v3_prospective_plan/04_triage_decision.md`
3. `ArchiveSubspaceIS/study2/manifests/protocol_manifest_study2_v3.json`

Your sole job is to hunt ruthlessly for **real P0/P1 scientific, mathematical, statistical, leakage, solver, sharding, custody, or test-coverage defects** BEFORE we run cluster rehearsal or acquire `pglib_opf_case200_activ.m`. Do NOT invent stylistic nitpicks; flag ONLY concrete verifiable code/math facts with exact `file:line` citations!

## Mandatory Line-by-Line Forensic Checklist

1. **P0-1 Custody & Digest Isolation (`study2/src/study2_is/__init__.py`)**:
   - Confirm `git diff 14ac04dc8908cfb9348d144880ae72bc534d6a69 -- ArchiveSubspaceIS/src ArchiveSubspaceIS/scripts ArchiveSubspaceIS/tests` is empty (`0 bytes`) and `MetaPrior_FourPillars` tree equals `4c433236fa766b60d63370aa56afa02a8ca8219b`.
   - Verify `study2_source_provenance()` hashes ALL `.py` files under `study2/src` and `study2/scripts`, pins the exact transitive Study 1 / `v2.2` digests (`1b7fd67c...` and `ba6e4ccf...`), and cannot be bypassed.
   - Verify no forbidden Study 1 asset (`case300`, `49_Industry_Portfolios`) is referenced or reachable in Study 2 code.

2. **P0-2 Archive LOAO & Exact Antithetic-Pair U-Statistic (`study2/src/study2_is/loao_v3.py`)**:
   - Inspect the exact U-statistic formula $D = [(\sum_j z_j)^2 - \sum_j z_j^2] / [G(G-1)]$, $N_Q = \overline{W h^2} - D$, $N_P = \overline{h^2} - D$:
     - Does it keep antithetic pairs intact when splitting into `(1024, 1024)` halves?
     - Does it average **individual row squares** for $\overline{W h^2}$ and $\overline{h^2}$ (NEVER squared pair averages)?
     - Does it pool $N_{Q,12}+N_{Q,21}$ and $N_{P,12}+N_{P,21}$ BEFORE dividing?
     - Are training-half $\hat\eta_{0.99}$ and training-half slope $b$ computed strictly on the opposite half with ZERO eval-half leakage?
     - Verify `q_sym_sqrt` uses exact pair masses $\propto \sqrt{b_j}$ split 50/50 across $\pm \mu_j$, `comp_scale = 1.15`, and verifies disjoint archive group IDs across the 12 archive tasks.
     - Verify deterministic failure policy (`all_12_valid`, unresolved hinge -> default `R` with `selection_supported=False`, unresolved prob -> `mc_full`, rank-0 / empty-modes -> nominal branch).
     - Verify `fixed_50_50_ra_mixture` computes the exact full-space density ratio $dQ/dP(z) = \alpha + \frac{1-\alpha}{2}\exp(\log r_R(U_R^\top z)) + \frac{1-\alpha}{2}\exp(\log r_A(U_A^\top z))$ with exact weight identity $\mathbb{E}_Q[W] = 1$, and verify `v3_auto` reproduces the selected arm bit-for-bit on identical streams!
     - Verify free 64-vertex extreme-sign worst-case envelope does NOT alter primary selection.

3. **P0-3 Adaptive CV & Exact-Null Certification (`study2/src/study2_is/adaptive_cv.py`)**:
   - Verify exact two-fold cross-fitting: training half computes ridge-stabilized slope clipped strictly to $[0, \min(1, \bar X_{\mathrm{other}})]$ (zero for $\alpha=1$ or tiny variance), applied strictly to disjoint evaluation half; final estimate is NOT clipped; paired `(p_raw, p_cv_old001, p_cv_adaptive)` share identical integration draws.
   - Verify exact replacement bound $F(p, \ell, v_{\max}) = 1 + \frac{v_{\max}}{1-p}(1 + 2p + \frac{2(1+v_{\max}-p)}{\ell})$ and binomial tail calculation (`R_cv_upper < 1.209` for `h=(3,4,4), p<=0.02, alpha>=0.10`).
   - Verify `v3_joint` minimizes $\overline{R}_{\mathrm{hinge}}$ over `{0.10, 0.25, 0.50, 0.75, "mc_full"}` subject to $\overline{R}_{p,\mathrm{cv}} \le 1.15$ (ties toward larger $\alpha$, `"mc_full"` has exact `(1.0, 1.0)` zero-pilot score), and `v3_decoupled` routes `p` to `"mc_full"` unless $\overline{R}_{p,\mathrm{cv}}(U^\star, 0.10; B) < 1.0$.
   - Verify stratified exact-null verifier uses `adaptive_cv`, new unsampled-stratum factor, and checks both offline bypass and forced activation separately.

4. **P0-4 Domain 2A OPF & Domain 2B `Supply-120-NL` (`study2/src/study2_is/domains.py`)**:
   - Verify `load_study2_pglib_case` parses MATPOWER `.m` files accurately (including `branch[:, 9]` phase-shifter `f_shift`, generator bounds, ratings, connectivity, slack bus, SHA-256) and handles any valid PGLib-OPF case cleanly without silent traps.
   - Verify **ALL 6 policies are evaluated on EVERY scenario** (ZERO skipping when policy 0 has zero loss!) AND verify the 6 regional policies actually redistribute reserves/penalties across zones so distinct winners occur across calibration days.
   - Verify calibration days & shocks are strictly disjoint from the 12 LOAO archive tasks and target tasks, bisection reuses identical shocks without redrawing, and unreachable/non-monotone bands fail closed.
   - Verify solver fallback counters & max original-unit residuals are tracked and fail closed on unresolved classifications (never recoding solver failure as zero or positive loss).
   - Verify `Supply-120-NL` is a true convex piecewise-linear epigraph LP with nondecreasing slopes, complete recourse, calibrated zero-loss threshold $c_0$ outside policy premiums, oblique factor covariance (`d=120`), and exact equivalence to HiGHS `linprog`.

5. **P0-5 Augmented Gaussian Information-Loss Rotation & Within-Angle Inference (`study2/src/study2_is/angle_sweep.py`)**:
   - Verify $S$ spans $\mathrm{span}(U_R \cup U_A)$ (orthonormal columns via SVD), $X_0 = Z$ exactly, $X_{90^\circ}$ uses exact $\cos=0, \sin=1$ so it is strictly independent of $S^\top Z$, and paired nominal auxiliary $\xi \sim \mathcal{N}(0, I_r)$ are shared cleanly across arms without leaking between pilot and integration rows.
   - Verify `32` independent base tasks across `7` angles share identical nominal reference law at every angle, predictor `H / n0` at `B = 256` uses replay 0 features and replays `1..R-1` labels (NEVER includes $\theta$), and within-angle concordance reports `"inconclusive"` rather than silently dropping one-class strata!

6. **P0-6 Scoring, Sharding, Performance & Live Reservation (`study2/src/study2_is/scoring_v3.py`, `study2/scripts/run_study2_prospective.py`)**:
   - Inspect `S2-1..S2-5` scoring logic for any mismatch with `protocol_manifest_study2_v3.json` (paired bootstrap resampling units, family weights `(1/4, 1/4, 1/2)`, Holm adjustment, RU checks, weight identity checks, `rehearsal_eligible_for_live_unlock` gate — ensure mini/smoke runs CANNOT unlock live!).
   - Inspect sharding (`prepare -> shard -> reduce`), atomic `fsync` writes, reservation replay rejection, and runtime scalability on HPC `node001–node006` (check if any stage has an O(N^2) bottleneck or unbalanced shard that would stall HPC execution!).

Output a structured Markdown report with:
- Exact severity-tagged findings (`P0`, `P1`, `P2`) with exact `file:line` references and concrete fixes;
- Final verdict: `PASS_ZERO_P0_P1` or `FIX_REQUIRED`.
