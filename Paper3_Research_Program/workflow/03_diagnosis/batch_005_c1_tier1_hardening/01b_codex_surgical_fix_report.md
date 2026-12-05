Round 5 hardening is complete across all 11 items. `PYTHONPATH=. pytest -v -W error` passed **53/53 in 34.59s with zero warnings**. The dispatcher dry-run exited **0** without contacting SSH. No cluster sweep ran and no Git state changed.

The scope check against audited commit `b475eb9` found exactly the six whitelisted files changed, with 1,030 insertions and 351 deletions. Candidate 1 is untracked on the current checkout, so the `git diff --stat` comparison used `--no-index`.

```text
src/benchmarks/stochastic_ops_benchmarks.py
src/optimizers/ecpf_arms.py
experiments/run_c1_qual_probe.py
experiments/dispatch_c1_cluster.py
docs/01_literature_and_theory_brief.md
tests/test_c1_wiring_and_contracts.py
```

- **C1-P0-1** — Inventory A scenario 9679 and ServiceNet quotient and clipping edge cases stayed inside the CRN bounds and passed betting updates.
- **C1-P0-2** — Promotion uses same-stream pairs. Zero pairs or a nonpositive current paired mean veto promotion, even after an earlier betting rejection.
- **C1-P0-3** — All five arms replay decisions and events from `X_obs`, enforce exact budget use, and reject truncated receipts, forged events, and mismatched alphas.
- **C1-P0-4** — Gate regressions reject terminal-only wins, unsafe trajectories, and pooled results that mask a failing cell.
- **C1-P1-1** — Verified identical certified acquisition margins and one shared batch-size schedule across all five arms.
- **C1-P1-2** — Documented and tested the variance floor, standardized cap, and deterministic 256-point training window.
- **C1-P1-3** — Both domains use `-66.0`, strictly below the `-65.0` capped payoff minimum.
- **C1-P1-4** — Malformed checkpoint values, including `"nan"` and lists, return `INVALID_COHORT` with CLI exit `2`.
- **C1-P1-5** — Mocked collection verified six-node CPU scheduling, retry, and hard-link publication. Reference diagnostics use 256 Sobol probes without reducing held-out reference fidelity.
- **C1-P1-6** — Verified fail-closed local publication and canonical disjointness against all four frozen roots.
- **C1-P1-7** — Verified pooled bootstrap resampling preserves both regime balance and cross-regime seed pairing.