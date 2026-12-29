Implemented `confirm_v1.1b` in exactly the three whitelisted files.

- Added the five-step scaled HiGHS fallback with original-unit primal feasibility checks.
- Preserved the unscaled primary solver and blackout formulas.
- Added deterministic day-ahead retries while preserving genuine infeasibility handling.
- Pinned all four confirmation manifests, both failed receipts, and the new reservation registry.

### Verification

| Check | Result |
|---|---|
| Full pytest suite | **330 passed**, 41 warnings |
| 288 randomized LP equivalence tests | Passed within `1e-10` |
| Simulated Status 15 recovery | Passed |
| Case57 blackout bitwise equivalence | Passed |
| Real v2.2 non-live unlock verification | Passed |
| Manifest and receipt authentication | Passed |
| Three-file whitelist | Passed |

The frozen v2.2 `source_code_sha` remains exactly:

```text
1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360
```

The warnings concern SciPy forwarding `threads=1` to HiGHS. No sealed execution occurred.

**Git custody note:** The v1.1b manifest and preserved shard-0088 receipt were already untracked in this checkout. Both remain untouched, with their supplied SHA-256 digests verified. Pre-existing workflow modifications are unchanged.