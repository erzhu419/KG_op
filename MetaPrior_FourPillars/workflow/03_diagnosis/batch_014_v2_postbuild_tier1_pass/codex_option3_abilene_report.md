**Recommendation: Retire Abilene before building a simulator.** Both capacity models pass the requested optimistic LP ceiling gate, but a tighter unsplittable-routing bound rules out the required 15% improvement on the observed source data.

## 1. Exact ceiling results

| Metric | Directed — primary | Undirected — sensitivity |
|---|---:|---:|
| Best causal proxy CVaR | 0.541140874 | 0.569769926 |
| Cut lower-bound CVaR | 0.310000690 | 0.310000690 |
| LP lower-bound CVaR | 0.310000690 | 0.354703160 |
| Fixed-routing LP CVaR | 0.310000690 | 0.354703160 |
| Cut ceiling | 42.713496% | 45.591953% |
| LP ceiling | 42.713496% | 37.746248% |
| **Fixed-routing LP ceiling** | **42.713496%** | **37.746248%** |
| LP ceiling 95% upper limit | 43.413696% | 38.873456% |
| **Unsplittable ceiling** | **2.668154%** | **7.547544%** |
| Unsplittable ceiling 95% upper limit | 3.533079% | 9.051038% |

The strongest of all eight causal proxies was `causal_trailing_cvar_greedy_chg16` in both models.

The JSON preserves the requested `PASS_CEILING_15PCT` verdict for both models.

## 2. Decisive feasibility finding

I added an analytical bound specific to unsplittable routing. Every individual OD demand must traverse at least one link carrying its full traffic volume. Consequently,

\[
L_{\mathrm{unsplit}}(e)=
\max\left\{L_{\mathrm{LP-const}}(e),
\frac{\max_{k,s,t}D_{e,k,s,t}}{9920}\right\}.
\]

This rules out a 15% improvement even for a clairvoyant unsplittable policy on the observed source law.

The actual feasible-policy evaluation independently failed.

| Held-forward result | Directed | Undirected |
|---|---:|---:|
| Best proxy CVaR | 0.498699 | 0.530950 |
| Selected policy CVaR | 0.499781 | 0.535702 |
| Actual relative improvement | −0.217042% | −0.894943% |
| Unsplittable ceiling | 2.651942% | 8.564649% |
| Ceiling 95% upper limit | 4.687489% | 12.088697% |
| **Feasibility gate** | **FAIL** | **FAIL** |

I used the first 56 complete blocks to select between two change-constrained policies and froze the winner, `last_p95_blend_chg16`, for the remaining 57 blocks. Confidence limits use 2,000 paired block-bootstrap replicates.

## 3. Execution and verification

- **19 tests passed**, including independent 132-OD LP equivalence checks.
- All 48,096 archive timestamps accounted for. All four documented outages verified.
- 23,040 source matrices, 7,680 source epochs, 7,296 eligible epochs and 113 eligible 16-hour blocks.
- Full single-thread execution took **391.13 seconds**, exceeding the estimated runtime. No LP sampling or truncation was used.
- Cache reload took **0.074 seconds**.
- Future reserve demand values remained sealed.
- Git status contains exactly the four authorized new files. No commit or push.

**[Complete JSON report]( /tmp/abilene_ceiling_report.json )** is saved at `/tmp/abilene_ceiling_report.json`, including every proxy, block-level result, utilization distribution, bootstrap limit and gate decision.