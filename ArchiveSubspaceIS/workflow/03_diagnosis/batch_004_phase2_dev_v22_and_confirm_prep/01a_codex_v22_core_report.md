Implemented and committed Track 1 v2.2 on `work/p8-v22-core`.

**Commit** `8db2281e` — Freeze Phase 2 v2.2 development protocol and primary-only promotion gates

### Files changed

- `subspace.py` — Bit-exact legacy fitting and pre-shrinkage cluster radii.
- `gates_and_estimators.py` — Frozen pilot geometry, RU integrity helpers, and Gaussian TV bound.
- `baselines.py` — Explicit comparator geometry controls.
- `__init__.py` — New public exports.
- `run_phase2_v22_study.py` — Frozen runner, G1–G5 scorecard, balanced KF49 panel, and predictor export.
- `test_v22_protocol.py` — 22 new regression and integration tests.

### Verification

| Check | Result |
|---|---|
| Existing tests | 152/152 passed |
| New tests | 22/22 passed |
| Full `pytest -q` | **174 passed**, 22 HiGHS warnings |
| Python | 3.10.22 |
| Single-shard vs four-shard smoke | Identical statistical results |
| Frozen predictor files | Byte-identical |
| Git whitespace checks | Passed |

The separate KF49 R&S panel uses targets 16–63. The predictor pools budgets with task-cluster holdout.

Only the six whitelisted files changed. The tracked worktree is clean. The full prospective development sweep remains unexecuted, and sealed confirmation remains locked.