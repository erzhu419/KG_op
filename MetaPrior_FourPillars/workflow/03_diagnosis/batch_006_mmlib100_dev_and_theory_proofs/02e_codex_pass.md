- Frozen `source_digest()` matches exactly.
- `tests/test_mmlib_summary.py` — 9 passed.
- **P0:** `dev_gate.py:74–80` allows a `git status` timeout to discard a successful live HEAD lookup and accept manifest provenance in a Git checkout. Reproduced with a mocked timeout. Source-only fallback is not strictly enforced.

VERDICT: FAIL (P0=1)