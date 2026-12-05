All 13 Candidate 3 files and `workflow/ROADMAP.md` match commit `9674ff17ef04e13073380e61b3de7216cefc8a50` byte for byte. No files were written, no SSH hosts were contacted, and no cluster jobs ran.

- **`C3-P1-2` closed.** The roadmap states the conditional-mean null, the `36,864` simulation budget, and the separate `R_test = 20,000` and `R_pop = 200,000` counts. Every executed episode is billed, whether it switches or holds.
- **`C3-P1-3` closed.** Gate 4 now requires every static reference to be infeasible in at least one held-out epoch in every cell. The KS criterion is an empirical trigger rate `>= 0.90` over 20 fixed pairs.
- **`C3-P1-4` partially closed.** An in-memory CLI test confirmed that a changed post-stat value now prints both the isolation error and `INVALID_COHORT`. But if the post-stat read itself raises at `dispatch_c3_cluster.py:395`, the CLI still prints only the stat error and drops `INVALID_COHORT`. That case was also reproduced.

**0 P0, 1 P1 remains.**

TIER1_VERDICT: NEEDS_FIX