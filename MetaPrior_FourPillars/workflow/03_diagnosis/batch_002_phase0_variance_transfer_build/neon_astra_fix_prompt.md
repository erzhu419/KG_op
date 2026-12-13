# Neon Surgical Fix Harness — Resolve ALL P0 & P1 Findings From Independent Forensic Audit

Worktree root: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors` (branch `paper4/four-meta-priors`)
Project root: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars`

Read `workflow/03_diagnosis/batch_002_phase0_variance_transfer_build/02_codex_audit.md` in full first.
Fix EVERY P0 (`P0-1`, `P0-2`, `P0-3`), EVERY P1 (`P1-1`..`P1-6`), and the minor P2 multi-start root defect cleanly inside `MetaPrior_FourPillars/` (`src/`, `scripts/`, `tests/`, `README.md`). NEVER edit `workflow/ROADMAP.md` or `workflow/loop_state_code.json`. Keep dependencies strictly to stdlib + `numpy` + `scipy` + `pytest`.

## REQUIRED SURGICAL FIXES

### P0-1 — Add Preregistered Regularized Signed Controls (`baselines.py`, `benchmarks.py`)
- Retain existing `Signed1SlopeGamma(ridge=1e-6)` and `Signed2SlopeGamma(ridge=1e-6)` verbatim for continuity.
- Add preregistered regularized signed controls with `ridge=0.5` (equivalent to a standard-normal slope prior $\beta \sim \mathcal{N}(0, 1)$):
  - `Signed1SlopeGammaReg(archive, ridge=0.5)`
  - `Signed2SlopeGammaReg(archive, ridge=0.5)`
- Include BOTH in `_predict()` across `sign_reversal`, `partial_transfer`, and `spectral_and_contamination`, and in `summary.py` paired tables!

### P0-2 — Equal Range Clipping (`[-L/2, L/2]`) & `FixedZeroBaseline` (`benchmarks.py`, `baselines.py`, `summary.py`)
- For EVERY comparator in `_evaluate()` (in `sign_reversal`, `partial_transfer`, and `spectral_and_contamination`), compute and record BOTH:
  - `mse`: original unclipped MSE on the fresh evaluation panel, AND
  - `mse_clipped`: MSE after applying the EXACT SAME `np.clip(pred, -L/2, L/2)` bound given to `Protected` and `GlobalProtected`!
- Add `FixedZeroBaseline` ($g(x) \equiv 0$) to `baselines.py` and evaluate it in `sign_reversal` (so Theorem 2's exact $R = b$ comparator is directly logged in both `mse` and `mse_clipped`!).

### P0-3 — Race-Free NFS Shard Publication & Complete Validation (`shards.py`, `run_phase0_pilot.py`, `summarize_phase0.py`)
- In `shards.py`:
  - Write temporary files in the SAME directory using globally unique names: `f".{path.name}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex}.tmp"`, `flush()` + `os.fsync()`, then `os.replace(tmp, path)` (cleaning up tmp on exception).
  - Embed a deterministic `config_fingerprint` (SHA-256 of canonical experiment schema: expected cell tuples, expected method names, expected key schema) in every shard!
  - Make `completed()` and `load_shards()` strictly validate: (1) valid JSON + checksum match, (2) matching `config_fingerprint`, (3) exact expected cell set (no missing or fabricated cells), and (4) complete expected method set in every row's `mse` (and `mse_clipped` where applicable)! Reject tampered/incomplete/stale shards explicitly.

### P1-1 — Spectral Deployment-Variance-Normalized Control (`kernels.py`, `benchmarks.py`, `summary.py`)
- In `benchmarks.py` (`_spectral`), alongside the 4 declared-reference controls (`raw_oak`, `dct_flat`, `dct_decay`, `dct_permuted`), add `raw_oak_depnorm` whose non-intercept kernel is divided by its exact empirical/quadrature deployment diagonal mean on the generating schedule law (scaling its deployment variance to match `1.0` of all DCT controls!) so the basis effect vs deployment-scale effect is cleanly separated.

### P1-2 — Source-Only Calibrated Archive Screening & Support-Recall Diagnostics (`archive.py`, `benchmarks.py`)
- In `archive.py` (`_screen`):
  - Keep ZERO target leakage (source data ONLY!).
  - Notice that `signed^2` and `energy` had a 5x null-dispersion mismatch (`0.0034` vs `0.0162`), causing active random-sign pairs to be drowned by null energy noise.
  - Fix cleanly using **source-only z-standardized screening OR separate source-only quotas**:
    - For each feature $u$, across the $M_{\mathrm{used}}$ source tasks with $n_s \ge 2$, compute per-task signed contribution $s_{su} = \mathrm{corr}_{su} / n_s$ and per-task U-statistic energy $e_{su} = (\mathrm{corr}_{su}^2 - \|w_s\|^2) / (n_s(n_s-1))$.
    - Estimate each feature's **within-archive standard error across the $M_{\mathrm{used}}$ source tasks** (using exact cross-task empirical SE `sd / sqrt(M_used)` floored by a robust median MAD across all candidate features of that block so high-signal features never inflate their own SE!) OR compute exact null-calibrated z-scores:
      - `z_signed = abs(mean(s_u)) / mad_se_signed`
      - `z_energy = max(0, mean(e_u)) / mad_se_energy`
      - Combine via `score = max(z_signed, z_energy)` (or split quota: top `k//2` by `z_signed` union top `k//2` by `z_energy` up to `k` — test on block 0 of `partial_transfer` `main_signed_pair_support_random_sign` that support recall improves cleanly without leaking anything!).
    - Specifically: check `mad_se = max(1.4826 * median(|v - median(v)|), 1e-12)` across the candidate dictionary (for pairs, $P = 4950$ or $11175$ gives an ultra-accurate null scale estimate with ZERO target data!), AND for mains ($d \ge 60$) gives an equally clean null scale estimate!
  - Record exact `screen_recall` (fraction of true active mains / pairs recovered in `src.main.indices` / `src.pair.indices`) and `screen_ranks` in `partial_transfer` and `contamination` rows!

### P1-3 — Empty Archive Basis Collapses BOTH `structure` AND `signed` to `cold` (`transfer.py`)
- In `transfer.py` (`_priors`): when `len(src.indices) == 0` (e.g., at $n_s = 1$ where zero source information exists), BOTH `states["structure"]` AND `states["signed"]` MUST collapse cleanly to `(zeros, K)` (identical to `cold`), so `GammaEB` matches `TargetOnlyOAK` identically when the archive carries zero identifiable information!

### P1-4 — Allocation-Law Labeling & Non-Vacuous Theorem-1 Regime (`theory.py`, `benchmarks.py`, `summary.py`)
- Rename `r_star` explicitly to `r_star_weak_random_sign` and report it clearly ONLY as the weak random-sign analytical optimum (NOT claimed as optimal for signed rows!).
- In `benchmarks.py` (`_allocation`), keep $B \in \{32, 64\}$ AND add a non-vacuous weak-to-moderate signal cell where Theorem 1 bounds lie strictly inside $(0, 1)$: specifically include $b \in (0.25, 0.45)$ at $B=32, 64$ AND add $B = 128$ with $(n_s, r_s) \in \{(64,2), (32,4), (16,8), (8,16), (4,32)\}$ at $b=0.25$ (check in Python that $r^\star(128) = 15.51 \implies r=16$ or $r=8$ shows the crisp interior peak AND check exact Theorem 1 lower/upper bounds are non-vacuous in that grid!). Also keep single-block runtime fast (`< 35s` total for all 4 experiments!).

### P1-5 — Full-D Ridge Mean Alongside Known-Support Mean in `_var_regret` (`benchmarks.py`, `summary.py`)
- In `_var_regret`, evaluate ALL three common mean models identically across all variance methods:
  - `fitted_full_d`: full $d$-dimensional ridge regression on `target.X` (`[1, X]`, L2 ridge on slopes) — primary realistic mean!
  - `fitted_known_support`: existing 2-coordinate mean fit, explicitly labeled `fitted_known_support`
  - `oracle`: exact noiseless $f(X)$.

### P1-6 — Complete Paired Comparator Reporting (`summary.py`)
- Include ALL comparators (including `Signed1SlopeGammaReg`, `Signed2SlopeGammaReg`, `FixedZeroBaseline`, `FPCA8`, `DCT8`, `Isotropic_Gamma`, `raw_oak_depnorm`, and equally-clipped `mse_clipped` paired contrasts) in `phase0_summary.json` and `phase0_report.md`!

### P2 Minor Fix — Multi-Start Profile Search in Optional Unknown-Mean Joint Solver (`likelihood.py`)
- In `likelihood.py:248-259`, run multi-start search over candidate profile stationary points and select the strictly lowest negative log posterior; add a regression test using the auditor's counterexample `Y = [[-1.3, -0.7], [1.99, 2.01]]`, `K = 4I` verifying it attains `<= 2.202` (not `2.903`)!

## VERIFICATION REQUIREMENTS
Add explicit unit/regression tests covering EVERY single P0, P1, and P2 fix above, then run:
```bash
cd /home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /usr/bin/python3.10 -m pytest -v tests/
```
Also measure single-block (`block=0`) runtime across all 4 experiments in memory (confirming total `< 40s` on 1 CPU thread). Return a concise receipt listing every resolved finding, updated test count, exact single-block timing, and block-0 screening recall on `partial_transfer`.
