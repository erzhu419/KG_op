# Neon Surgical Fix — Close Final P0-2 (Dual Unclipped/Clipped Panels in Exp 0.3 `_allocation`)

Worktree root: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors` (branch `paper4/four-meta-priors`)
Project root: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars`

Read `workflow/03_diagnosis/batch_002_phase0_variance_transfer_build/02b_codex_confirm_audit.md` first.
9 of 10 findings already PASSED. Close the SINGLE remaining finding (`P0-2` on Exp 0.3 `_allocation`):

1. **`src/metaprior_var/benchmarks.py` (`_allocation`)**:
   - Compute `DecodedLog` **unclipped** (`term(test, decoded) * (term(X, decoded) @ corrected_log_variance(y, 2)[0] / len(X))`) for `pred` so `mse` is genuinely unclipped for ALL 4 allocation comparators (`GammaEB`, `TargetOnlyOAK`, `DecodedGamma`, `DecodedLog`)!
   - Also compute `mse_clipped` by applying the exact same `np.clip(v, -b, b)` (`L = 2 * b`) to ALL 4 allocation comparators (`GammaEB`, `TargetOnlyOAK`, `DecodedGamma`, `DecodedLog`)! (Notice that `np.clip(DecodedLog, -b, b)` matches the exact clipped theorem estimator from `Paper4_Ruling.md` line 239!)
   - Emit both `mse` and `mse_clipped` in every `_allocation` row.
2. **`src/metaprior_var/shards.py`**:
   - Update the `allocation_sqrt2b` expected schema and `config_fingerprint` so `mse_clipped` is REQUIRED and validated identically to `mse` (all 4 methods present, finite floats, rejecting missing/tampered `mse_clipped`).
3. **`src/metaprior_var/summary.py`**:
   - Summarize BOTH `mse` and `mse_clipped` for `allocation_sqrt2b` in `phase0_summary.json` and `phase0_report.md` (including paired contrasts across all 4 allocation comparators!).
4. **`tests/test_benchmark_panels.py` & `tests/test_shards.py`**:
   - Add explicit regression tests verifying:
     - Every one of the 85 allocation cells emits both `mse` and `mse_clipped` with all 4 comparators;
     - `mse_clipped[m] <= mse[m] + 1e-12` for all 4 comparators on `[-b, b]` truth;
     - `DecodedLog` is genuinely unclipped in `mse` and `[-b, b]`-clipped in `mse_clipped`;
     - `shards.py` rejects allocation shards with missing/corrupted `mse_clipped`;
     - Update `tests/phase0_verification.txt` cleanly.

DO NOT touch `workflow/ROADMAP.md`, `workflow/loop_state_code.json`, or any already-passing modules outside this surgical scope.

Run:
```bash
cd /home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /usr/bin/python3.10 -m pytest -v tests/
```
Return a concise receipt with exact test count and diff summary.
