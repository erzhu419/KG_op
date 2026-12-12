# Paper 3, empirical qualification only

Three bounded screens were run on public benchmarks. None establishes a solver improvement. The theory manuscript and the earlier failed candidates are excluded from this review. This review is retrospective. The screens, outcomes and stopping rules are fixed.

## 1. RCPSP/max

Source DOI 10.4230/LIPIcs.CP.2026.50, Table 4 and Zenodo DOI 10.5281/zenodo.20044686. Purposive selection of all five UBO200 instances, the first two UBO500 by ID and the only non-unit UBO1000 case in that table. Predeclared metric equals the best slice lower bound minus the largest of Table 4, critical path, resource cliques, lag cliques and associated window bounds. The threshold was valid certificates for all, at least two strictly positive increments spanning two sizes and strictly positive median across eight. The other published lower bound was added after the screen and was never part of the primary contrast.

| Case | Table 4 | Resource | Lag clique | Window | Slices | Primary Δ | Other published LB |
|---|---:|---:|---:|---:|---:|---:|---:|
| UBO200 #3 |531|614|625|625|625|0|542|
| UBO200 #4 |583|583|600|600|600|0|605|
| UBO200 #5 |533|550|562|562|562|0|559|
| UBO200 #6 |558|558|569|569|570|1|569|
| UBO200 #8 |559|587|615|615|621|6|583|
| UBO500 #3 |1260|1260|1319|1319|1319|0|1260|
| UBO500 #4 |1259|1311|1420|1420|1438|18|—|
| UBO1000 #6 |2315|2368|2420|2420|2420|0|2329|

The slice improvement sums to 557 versus Table 4 and 25 versus the primary control. Three positive and five tied, median zero, so we stopped this approach. The weighted reference checker must inspect all relevant feasible prefixes, not only size rhs+1. The weighted row itself was validated. All six scheduler records remained failed with exit code unknown, after a missing completion marker. Each of the eight child processes returned 0 with a matching proof digest. Child CPU sum was 6.436273 s. Only artifact-level evidence exists for these cases. Wrapper success, search speed and new records are unproved.

## 2. Direct support on cubic knapsack instances

Source DOI 10.17632/y28j8mgf8k.1. Twelve DKS instances, eight of size 80 and four size 40 sentinels. Rescoring reproduced 28 objectives and all four sentinel bounds. Comparing published FH values to DP at alpha zero on the eight large instances gave four wins, two ties and two losses. This checked scoring, without running either solver. Each tensor was checked against the full triangle product in both orientations. For a complete binary line family of 2^a-1 points on positive triples, every pair lies in a positive triple and should be adjacent. Only a support larger than k can strengthen the trivial product bound by cardinality alone. The table uses the smallest eligible order. The hard row needed a partition beyond root coloring.

| Density | ID | k | Required points | Root colors | Verified upper bound | Leaves |
|---|---:|---:|---:|---:|---:|---:|
|25|1|35|63|9|9|1|
|25|2|72|127|9|9|1|
|50|1|66|127|15|15|1|
|50|2|39|63|15|15|1|
|75|1|41|63|25|25|1|
|75|2|48|63|26|26|1|
|90|1|77|127|34|34|1|
|90|2|28|31|36|30|269|

The verified upper bounds are certificate bounds, not exact clique sizes. All eight fail this direct mechanism. Six scheduler tasks completed with matching proof digests. The structural checks consumed 0.444109 worker CPU seconds. Other extended formulations, lifted inequalities and performance against strong controls remain untested.

## 3. Classical weighted instances

Same public data source. In the article grid of 320 distinct instances, 1,280 published reports were checked for consistent capacities, counts and total weights. Results below give the number excluded from using a candidate set that cannot fit any six of its items, using successively stronger assumptions. The columns are cumulative and cannot be added. The extra 160 instances are a separate grid with missing reports and incompatible weight ranges. No pooling was performed.

| Candidate size | Nonnegative weights and feasibility | Plus upper limit 50 | Plus lower limit 10 | Unresolved under both limits |
|---|---:|---:|---:|---:|
| At least 6 | 1 | 250 | 250 | 70 |
| At least 15, required by the original construction | 128 | 255 | 260 | 60 |
| All items | 317 | 317 | 317 | 3 |

Let n be the number of items, b the capacity, t the largest cardinality of any reported feasible solution and m the candidate set size. Put a=max(0,t+m-n). If a>=6, a feasible six-set exists. With weights at most 50, b>=300 suffices. With integer weights between 10 and 50, when a<6, t+4a>=30 suffices by removing t-a outside items and filling to six. Otherwise a countermodel for these aggregates uses t-a items of weight 10 outside, a items inside totaling min(50a,b-10(t-a)), and remaining items inside of weight 50. This gives a limit on inference from summaries, not verification of actual item weights. The unresolved rows do not establish applicability.

## Scope limitations

The code snapshot includes the scheduled methods and weighted screen logic. It omits raw benchmark archives, solution vectors, color trees, server logs, identifying information and deployment files. Treat explicit aggregates as reported results and distinguish what can be reconstructed from this packet from facts that require the omitted artifacts. Do not infer or grant live experiment authorization.
