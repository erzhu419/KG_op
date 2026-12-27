Implemented the source-only B1 screen in exactly the three authorized new files.

**Verification passed — 95 tests.**

- 14 new B1 tests and 81 existing regression tests.
- Four-replay, two-shard synthetic smoke with 100% nominee coverage and zero NaN/Inf.
- Concurrent shard restart and atomic aggregation verified.
- Real source calendar validated through 2010, covering all 24 origins and 78 features.

The implementation includes all **23 explicitly named arms** (16 base and 7 gated), resolving the prompt’s inconsistent arm counts. Historical transfer uses the best recurring policy ID by average within-half CVaR rank.

The full 40-replay real-data experiment remains unexecuted. No scientific pass/stop conclusion has been drawn.

**Git custody verified.** Exactly three untracked files, zero existing-file modifications, no commit or push. The legacy G0 hash scan will include the new filenames in this isolated worktree.