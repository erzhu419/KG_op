Implemented and committed Track 2 on `work/p8-confirm-prep`.

**Commit:** `f3aa5d38`

Exactly three files created:

- `src/archive_subspace_is/benchmarks/confirmation_domains.py` — custody guards, unlock verification, dynamic OPF and KF49 suites.
- `scripts/run_sealed_confirmation.py` — three-stage runner, frozen comparators, C1–C5 scoring and zero-shot predictor evaluation.
- `tests/test_confirmation_protocol.py` — 13 protocol and integration tests.

**Verification**

- Full `pytest -q` — **165 passed**, 26 SciPy warnings.
- Python 3.10.22 compatibility verified.
- Single-worker and two-shard results matched exactly.
- Fixture smoke completed all stages. C1 passed. C2–C5 failed on the reduced fixtures and were reported accordingly.

**Sealed custody preserved.** No IEEE-300 file or KF49 return row dated 2011 onward was accessed. The sealed CSV reader assumes the fixed-width layout verified on development records. Live execution remains untested and additionally requires matching dry-run evidence.

The worktree is clean.