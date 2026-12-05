Both fixes verified. All 14 tracked Candidate 1 files and `workflow/ROADMAP.md` byte-match pushed commit `41e73a86123175f40b37b13702806df77d541ec1`. [Verified GitHub commit](https://github.com/erzhu419/KG_op/commit/41e73a86123175f40b37b13702806df77d541ec1)

- `workflow/ROADMAP.md:39–40` now describes benchmark comparisons under shared certified acquisition margins and batch scheduling, specifies Phase-2 audit ranks `1..10`, and no longer claims pure isolation.
- `run_c1_qual_probe.py:410–411` requires both per-arm alpha labels to match the manifest within `1e-15`. Both read-only `test_shard_alpha_bound_to_manifest` cases passed, confirming that deleting either label fails closed.

No P0 or P1 findings remain in scope.

TIER1_VERDICT: PASS