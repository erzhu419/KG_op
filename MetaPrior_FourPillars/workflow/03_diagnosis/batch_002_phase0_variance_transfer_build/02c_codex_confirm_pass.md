1. **PASS (P0=0)**
2. Verified only `ae9c39ea..be783e36` (HEAD).
3. `GammaEB` — raw and `[-b,b]`-clipped MSE confirmed.
4. `TargetOnlyOAK` — raw and `[-b,b]`-clipped MSE confirmed.
5. `DecodedGamma` — raw and `[-b,b]`-clipped MSE confirmed.
6. `DecodedLog` — genuine unclipped and clipped MSE confirmed.
7. All 340 loss pairs independently verified across 85 cells.
8. `shards.py` — validity enforcement and updated fingerprints confirmed.
9. `summary.py` — both metrics report all 12 directed paired contrasts.
10. `pytest -p no:cacheprovider -q tests/` — **114 passed in 19.51s**.