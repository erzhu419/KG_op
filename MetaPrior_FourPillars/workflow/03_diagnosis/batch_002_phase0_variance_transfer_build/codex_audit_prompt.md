# Independent Forensic Code, Math & Leakage Audit (Read-Only) — Paper 4 Phase-0 Build

You are an independent **forensic auditor (`read-only`)** auditing the newly built Paper 4 Phase-0 codebase at:
`/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars`

Reference specification documents:
1. `workflow/ROADMAP.md`
2. `workflow/03_diagnosis/batch_001_idea_seed_four_metapriors_stress_test/attachments/Paper4_Ruling.md`
3. `workflow/03_diagnosis/batch_002_phase0_variance_transfer_build/neon_astra_harness_prompt.md`

Strictly inspect EVERY Python file under `src/metaprior_var/`, `scripts/`, and `tests/` and run read-only verification snippets (NO file writes!). Check for **concrete P0/P1 mathematical bugs, silent cheating, data/label leakage, crippled baselines, or cluster/disk hazards**:

1. **Exact Math & Gradient Audit (CRITICAL)**:
   - Independently finite-difference check `_laplace_gradient(K, y, r)` in `src/metaprior_var/baselines.py` (especially factor of 1/2 vs 1/4 on `alpha alpha^T - R` vs `v - w*(S@v)`!), AND finite-difference check `SKIMFA_Gamma._objective` and `DSP_Het_Gamma._objective` and `Isotropic_Gamma._objective`!
   - Check `likelihood.py`: exact Gamma NLL, gradient, Hessian, KL, Laplace log-evidence (no double-counting observation nugget, no double-division of $S^2$, exact trigamma `4.934802` / `0.934802`), exact $N=0$ behavior ($Z_b=1, w_b=\pi_b$), and `fit_joint_normal_gamma_1d`!
   - Check `kernels.py`: exact $L^2(\nu)$ zero-mean & unit integrated diagonal on `sign_cube` & `uniform_cube`, exact $O(Rd)$ pairwise kernel vs brute-force sum, exact equal integrated variance across `raw_oak`, `dct_flat`, `dct_decay`, `dct_permuted` (check whether `raw_oak` on `idct(scores)` genuinely uses its declared reference vs deployment variance!).
   - Check `archive.py`: `_screen` scale balance between `(signed/M)^2` and `energy/M`, `_random_effects` Schur complement & EM variance update, zero target leakage, behavior when $n_s = 1$ or empty screened basis!
   - Check `transfer.py`: 3×3 lattice construction (`Cold`, `Structure-Only`, `Signed Transfer`), exact separation of `predict_eb` vs `predict_protected_sequential` (never multiplied!), exact Theorem 3 learning rate $\eta = [2 e^L \max(1, a_{\max})]^{-1}$, exact strict prequentiality (step $i$ NEVER sees $y_i$!).
   - Check `theory.py`: exact match to Theorems 1, 2, 3 and Corollary 1B ($\sqrt{2B}$ allocation law).

2. **Leakage, Fairness & Experimental Validity Audit (`benchmarks.py`, `baselines.py`, `summary.py`)**:
   - **Exp 0.1 (`sign_reversal`)**: Is target polarity 100% hidden from archive, design, seeds, `L`, oracle mask, and all estimators? Do Target A and Target B receive byte-identical archives?
   - **Exp 0.2 (`partial_transfer`)**: Are `Signed1SlopeGamma`, `Signed2SlopeGamma`, `SKIMFA_Gamma`, `DSP_Het_Gamma`, `GlobalWarmCold`, `LogVarGaussian_OAK`, `BasisGammaRidge` ALL implemented fairly without artificial handicaps? Check `Signed1SlopeGamma` ridge (`1e-6` — is `1e-6` too weak when $N=16, r=2$, causing extreme slope variance on noise, OR is a realistic ridge/CV control fairer? Check empirically on a tiny 1-block Python probe!).
   - **Exp 0.3 (`allocation_sqrt2b`)**: Does it cleanly test $B=32, 64$ across $(n_s, r_s)$ for BOTH `signed` and `random_sign` without leaking `truth` or `tau` to deployable methods (`GammaEB`, `TargetOnlyOAK`)?
   - **Exp 0.4 (`spectral_and_contamination`)**: Check `_var_regret` (`basis(X)` uses `X[:, -2:]` — flag whether using oracle mean columns for the "fitted" mean is a fairness/realism issue vs a full-D ridge mean!), check `contamination` lambda closure capture (`surface` inside loop), and check whether `L` strictly bounds truth across all cells!
   - **Paper 1/2/3 Zero-Overlap Check**: Confirm zero imports/references to `SC-OLH-KG`, `Bidirectional_Meta_Pruner`, or `Paper3_Research_Program`.

3. **Cluster Scale & Efficiency Check (`AGENTS.md` + Scale-Safety)**:
   - Measure single-block wall-clock time for all 4 experiments (`sign_reversal`, `partial_transfer`, `allocation_sqrt2b`, `spectral_and_contamination`) on 1 CPU thread (`OMP/MKL/OpenBLAS=1`) using a quick read-only timing probe (`block=0` only!) and project total wall-clock and disk size for e.g. 24 or 32 independent blocks across `node001–node006`!
   - Check `shards.py` & `run_phase0_pilot.py` for atomic shard writes, idempotent resume, and zero race conditions when parallel workers share `--out-dir` on NFS!

Return a concise, concrete forensic audit report strictly classifying findings into:
- **P0 (MUST FIX before Phase-0 cluster launch)** — exact file, line, math/bug proof, and fix
- **P1 (Recommended hardening before launch)**
- **P2 (Minor notes)**
- **Verdict**: `PASS` or `FAIL_FIX_REQUIRED` + exact single-block timing & disk projection!
