**Round 8 Part A is complete.** All proof amendments, Theorem 3, Appendix A, the expanded prior-art matrix, and deterministic verification functions are implemented in the three whitelisted files.

### Verification results

| Check | Result |
|---|---|
| Theory suite | **110 passed in 3.56s** |
| Full suite | **329 passed in 113.67s (0:01:53)** |
| Theory tests collected | 110 |
| Full tests collected | 329 |
| Proof ledger | 969 lines |
| Existing functions and tests | Preserved |
| `git diff --check` | Clean |

**Verification caveat.** The initial in-worktree full run encountered missing MMLIB development fixtures (`6 failed, 316 passed, 6 errors`). The successful full run used a byte-identical temporary copy with three SHA-256-verified development fixtures from the ROADMAP checkout. The worktree’s `data/` remained untouched.

### Mathematical results

- Exact Gaussian winning depths are **8, 8, 16**.
- Exact Laplace winning depths are **4, 8, 8**.
- Theorem 3 establishes crossing brackets **[2, 156]** for menu-only selection and **[27, 220]** for unrestricted cube probes.
- The matched \(L=2\) zero-value result holds for every inheritance probability and horizon.
- Two-world minimax regret is **0.0970228339202552**.

All 15 required prior-art URLs are preserved. The matrix distinguishes submission and revision dates from publication dates for [Li, Liu & Ying](https://doi.org/10.1214/16-AOS1532) and [Keslin et al.](https://doi.org/10.1287/opre.2023.0378).

### Frozen digests

Both assertions passed with exact matches.

```text
source_digest = 320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972
producer_digest = 92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce
```

### Final `git status --short`

```text
 M docs/theory_proofs_v1.md
 M src/metaprior_mmlib/theory_ext.py
 M tests/test_theory_proofs.py
 M workflow/loop_active.json
 M workflow/loop_state_code.json
```

The two workflow modifications predated this task and remain untouched. No Study 3 files were created.