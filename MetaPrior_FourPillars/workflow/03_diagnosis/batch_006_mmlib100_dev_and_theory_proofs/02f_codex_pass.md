- HEAD `3168ef17`, `dev_gate.py:74–86` — manifest unreachable when `.git` exists in `ROOT` or any parent. Simulated `git status` timeouts confirmed zero manifest calls.
- Frozen `source_digest()` matches `320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972`.
- `tests/test_mmlib_summary.py` — 9 passed in 39.54s.

VERDICT: PASS (P0=0)