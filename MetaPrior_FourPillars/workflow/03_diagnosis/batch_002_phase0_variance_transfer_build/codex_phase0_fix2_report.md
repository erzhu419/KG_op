**P0-2 closed.** All 85 allocation cells now emit genuinely unclipped `mse` and uniformly clipped `mse_clipped` for all four comparators.

- Allocation schema and fingerprints updated. Missing or corrupted panels are rejected.
- JSON and Markdown verified across all 2,040 paired contrasts.
- `DecodedLog` verified inside and beyond both clipping boundaries.
- `tests/phase0_verification.txt` refreshed.

**Tests:** 114 passed in 20.48s. Zero failures.

**Diff:** 7 files changed, 215 insertions, 99 deletions. Includes one necessary fixture update in `tests/test_phase0_smoke.py`.

Protected workflow files and unrelated modules remain untouched.