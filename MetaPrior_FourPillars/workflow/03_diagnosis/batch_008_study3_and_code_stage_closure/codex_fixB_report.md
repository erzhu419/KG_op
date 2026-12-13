Implemented all six P0 and five P1 repairs within the Study 3 whitelist.

**Verification passed**

- `pytest -p no:cacheprovider -q tests/test_study3.py` — **137 passed**
- End-to-end smoke execution, summary generation and read-only verification passed. Temporary directory removed.
- Zero frozen-package imports and zero official draws evaluated.
- The continuous crossing regression returns `unresolved` with the conservatively rounded gain cutoff `0.06843509085574637`.
- Decimal payback regression returns weak payback 10 and strict payback 11.

### Updated fingerprints

| Digest | SHA-256 |
|---|---|
| `protocol_sha256()` | `7343ee428fee5b50ec65966ad396efae1229393da4a50069aa4ed5baf8d37424` |
| `study3_producer_digest()` | `15b14845226b69ad470b77c4548238c2c9bddd7798dfc7b631e8128f86a8c322` |

### Frozen digests verified unchanged

| Package | SHA-256 |
|---|---|
| Phase-0.5 | `320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972` |
| MMLIB | `92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce` |

**Release status:** The checkout remains dirty with untracked Study 3 files. The new freeze gate correctly rejected it. Official production and replay success paths were verified using synthetic provenance and mocked evaluators. No official manifest was created or cluster execution launched.