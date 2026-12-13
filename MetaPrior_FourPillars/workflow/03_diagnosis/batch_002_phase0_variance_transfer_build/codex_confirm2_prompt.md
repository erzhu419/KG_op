Verify ONLY the final P0-2 closure diff `ae9c39ea..HEAD` in `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars`:
1. Confirm `benchmarks.py` (`_allocation`) emits genuinely unclipped `mse` and uniformly `[-b, b]`-clipped `mse_clipped` for ALL 4 comparators (`GammaEB`, `TargetOnlyOAK`, `DecodedGamma`, `DecodedLog`).
2. Confirm `shards.py` enforces `mse_clipped` presence/validity and updated `config_fingerprint` for `allocation_sqrt2b`.
3. Confirm `summary.py` reports both `mse` and `mse_clipped` paired contrasts for `allocation_sqrt2b`.
4. Confirm `pytest -p no:cacheprovider -q tests/` passes (or read-only simulation of filesystem tests).
Return a brief 10-line confirmation receipt with explicit verdict **`PASS (P0=0)`** or **`FAIL`**.
