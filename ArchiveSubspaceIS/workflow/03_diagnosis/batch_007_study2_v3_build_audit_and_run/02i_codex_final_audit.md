**`FIX_REQUIRED` — 1 P0 remaining.**

- **P0 — Denominator floor bypass.** `scoring_v3.py:211,229–232` rounds an MSE of `9.999999999999997e-25` to `1.0000000000000008e-24`. Repeating `test_study2_v3.py:1048` with 80 replays at index 63 produces false passes for S2-2, S2-3 and S2-5. The original 409 exact-zero fixture passes correctly.
- **P1 — Bootstrap PASS.** Independent cluster/conditional variance ratios were `0.958/0.971` for regret and `0.932/0.918` for MSE ratio. Both degenerate fixtures failed closed.
- **P1 — Preparation custody PASS.** All 2,176 prior evaluations and exact failure coordinates were preserved.
- **Custody PASS.** Frozen source diff was zero bytes. MetaPrior tree, historical digests and requested executable SHA-256 matched exactly.

All 58 existing tests passed, including eight using in-memory storage substitutes. No files were modified.