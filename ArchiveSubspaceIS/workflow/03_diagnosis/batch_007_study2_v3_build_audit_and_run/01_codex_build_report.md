Implemented the isolated Study 2 (`v3`) package covering all six Round 6 P0 amendments.

### Changed files

Exactly eight new files under `study2/`:

- `src/study2_is/__init__.py`
- `src/study2_is/adaptive_cv.py`
- `src/study2_is/loao_v3.py`
- `src/study2_is/domains.py`
- `src/study2_is/angle_sweep.py`
- `src/study2_is/scoring_v3.py`
- `scripts/run_study2_prospective.py`
- `tests/test_study2_v3.py`

### Verification

| Check | Result |
|---|---|
| Study 2 deterministic tests | **30 passed** in 5.44s |
| Study 1 regression tests | **330 passed**, 41 warnings |
| Frozen v2.2 source digest | Exact match |
| Frozen Study 1 confirmation digest | Exact match |
| One-shard versus four-shard reduced JSON | Byte-identical |
| Adaptive-CV exact-null bound | Verified below 1.209 |
| OPF phase-shift and policy coverage | Passed |
| Supply epigraph LP equivalence | Passed |
| Gaussian rotation and monotonicity | Passed |

### Per-draw benchmarks

Median over five deterministic batches of 128 draws, excluding initialization.

| Simulator | Single policy | All six policies |
|---|---:|---:|
| Supply-120-NL | 0.963 µs | 2.065 µs |
| case57 | 0.874 µs | 3.647 µs |

The case57 timing batch required zero corrective LP solves. Solver fallback paths were tested separately.

### Isolation and release status

- Frozen source trees and manifests remain unchanged. Existing workspace changes were preserved.
- No case200 download, forbidden data access, live reservation, or large sweep occurred.
- The mini-rehearsal remains explicitly ineligible for live unlock.
- Exact-null CVaR certification uses freshly generated synthetic radial controls. The new LP shift and angle endpoint retain empirical safety checks.

**The package is ready for independent audit.** Full qualifying rehearsal and prospective scientific results remain unverified.