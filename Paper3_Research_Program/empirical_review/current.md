# Cross-check of the empirical fallback

This addendum and comparisons.md take precedence over the earlier paper-only comparison in the earlier section reproduced below. A distinct extension now checks 144 static source rows and both released search data files. For the first eight keys the signed margin against the full defined control union is −5. The original +25 and intermediate +20 are not estimates against that union. The original two decisions remain negative. All original failures stay on record. The differences in the second group cannot be interpreted as a solver speed comparison.

## Every size stratum in the classical weighted grid

Use the guarantees.csv records for the original 320 keys only, four densities 25/50/75/100 with ten IDs per size and density. Conditioning assumptions and the proof of the lower guarantee g appear below. In every row minimum15_total equals minimum15_count. An exclusion is g ≥ 6, contradicting an at-most-five premise on any fifteen candidate items. A guarantee of 15 is included in that count. Each column below is counted from the original single-report guarantees maximized per instance. The columns do not characterize feasibility of the unresolved cases.

|n|Keys|Excluded|Including g=15|Unresolved|
|---|---|---|---|---|
|20|40|32|6|8|
|25|40|27|7|13|
|30|40|30|7|10|
|40|40|30|16|10|
|50|40|38|26|2|
|60|40|34|24|6|
|70|40|34|26|6|
|80|40|35|25|5|
|Total|320|260|137|60|

At n=80 all eight keys with ID 1 or 2 fit any fifteen by capacity ≥750, assuming the upper weight 50. The other 32 are not covered by this eight-key statement. The five unresolved density/ID pairs are 25/3, 25/10, 50/5, 100/3 and 100/10. The corrected count for all forty is 35. In the overlap argument, keep any a common items, even if more are common, and remove all other selected items. In the separate unit-weight benchmark, four sentinel feasible scores match reported upper-bound fields. This does not independently validate those upper bounds. No tensor-level conclusion for the weighted grid and no method comparison is claimed.

# Paper 3, empirical qualification only

Three bounded screens were run on public benchmarks. None establishes a solver improvement. The theory manuscript and the earlier failed candidates are excluded from this review. This review is retrospective. The screens, outcomes and stopping rules are fixed.

## 1. RCPSP/max

Source DOI 10.4230/LIPIcs.CP.2026.50, Table 4 and Zenodo DOI 10.5281/zenodo.20044686. Purposive selection of all five UBO200 instances, the first two UBO500 by ID and the only non-unit UBO1000 case in that table. Predeclared metric equals the best slice lower bound minus the largest of Table 4, critical path, resource cliques, lag cliques and associated window bounds. The threshold was valid certificates for all, at least two strictly positive increments spanning two sizes and strictly positive median across eight. The secondary published comparison including Table 6 was added after the screen and was never part of the primary contrast.

| Case | Table 4 | Path | Resource | Lag clique | Window | Slices | Primary Δ | Secondary published LB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UBO200 #3 |531|290|614|625|625|625|0|542|
| UBO200 #4 |583|377|583|600|600|600|0|605|
| UBO200 #5 |533|344|550|562|562|562|0|559|
| UBO200 #6 |558|412|558|569|569|570|1|569|
| UBO200 #8 |559|404|587|615|615|621|6|583|
| UBO500 #3 |1260|842|1260|1319|1319|1319|0|1260|
| UBO500 #4 |1259|812|1311|1420|1420|1438|18|1260|
| UBO1000 #6 |2315|1354|2368|2420|2420|2420|0|2329|

The slice improvement sums to 557 versus Table 4 and 25 versus the primary control. Three positive and five tied, median zero, so we stopped this approach. The weighted reference checker must inspect all relevant feasible prefixes, not only size rhs+1. The weighted row itself was validated. All six scheduler records remained failed with exit code unknown, after a missing completion marker. Each of the eight child processes returned 0 with a matching proof digest. Child CPU sum was 6.436273 s. Only artifact-level evidence exists for these cases. Wrapper success, search speed and new records are unproved.

## 2. Direct support on cubic knapsack instances

Source DOI 10.17632/y28j8mgf8k.1. Twelve DKS instances, eight of size 80 and four size 40 sentinels. Rescoring matched 28 reported feasible objective values. Four sentinel scores agreed with the reported upper-bound fields. The upper bounds themselves were not independently proved. Comparing published FH values to DP at alpha zero on the eight large instances gave four wins, two ties and two losses. This checked scoring, without running either solver. R22 checked the full triangle product in every orientation on the eight size-80 tensors only. The four smaller sentinels had scoring checks only. For a complete binary line family of 2^a-1 points on positive triples, every pair lies in a positive triple and should be adjacent. Only a support larger than k can strengthen the trivial product bound by cardinality alone. The table uses the smallest eligible order. The hard row needed a partition beyond root coloring.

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

Let n be the number of items, b the capacity, t the largest cardinality of any reported feasible solution and m the candidate set size. Put a=max(0,t+m-n). If a>=6, a feasible six-set exists. With weights at most 50, b>=300 suffices. With integer weights between 10 and 50, when a<6, t+4a>=30 suffices by retaining any a common items, discarding the other t-a selected items and filling the remaining places to six within the candidate set. Otherwise a countermodel for these aggregates uses t-a items of weight 10 outside, a items inside totaling min(50a,b-10(t-a)), and remaining items inside of weight 50. This gives a limit on inference from summaries, not verification of actual item weights. The unresolved rows do not establish applicability.

## Scope limitations

The code snapshot includes the scheduled methods and weighted screen logic. It omits raw benchmark archives, solution vectors, color trees, server logs, identifying information and deployment files. Treat explicit aggregates as reported results and distinguish what can be reconstructed from this packet from facts that require the omitted artifacts. Do not infer or grant live experiment authorization.

## Corrections and evidence limitations


The updated table restores the eight critical paths from R12, in original order. No path exceeds the former matched comparison. The signed sum remains 25 with three gains and median zero. Keep six failed outer statuses, eight child return codes of zero and matching digests. A clean launch is unproven.

For context, add the best value among [Tables 2, 3 and 4](https://arxiv.org/pdf/2602.15635#page=15) and [the budgeted Table 6](https://drops.dagstuhl.de/storage/00lipics/lipics-vol379-cp2026/html/LIPIcs.CP.2026.50/LIPIcs.CP.2026.50.html). In particular UBO200 #4 has 605, UBO500 #4 has 1260. Slices exceed the eight published values in sum by 448. Adding these rows to the original primary maximum gives 0, −5, 0, 1, 6, 0, 18, 0. This secondary comparison sums to 20 and also fails. It must not replace the frozen test or establish records.

## Independent check of the actual stored coloring trees

All four scheduler jobs finished done. Exactly eight retained proofs, using the graph P only, supplied bounds 9, 9, 15, 15, 25, 26, 34, 30. Each is strictly below its threshold. In particular, all 269 leaves in the stored tree for 90/2 were checked. Its 36-color heuristic at the root is not in the tree and was not reconstructed. The replay checked original digest, symmetry, branch completeness, suffix neighbors, monochromatic edges and leaf counts. No new coloring or clique search. It uses the R22 orientation result, without recomputing D. No claim of this full identity on all twelve inputs. A cap of 30 does not imply existence of a 30-clique.

The independent checker was separately reviewed on d14514fe49951e8ba6efda97b8c9c208e7f4b676, PASS with zero P0/P1. The isolated, 129-line, read-only checker cleared the controller check. Nodes 001–006 verified the input hashes. Scheduler picked four available nodes with two single-thread workers per shard and zero VRAM. The receipt diagnostics are summarized below. Worker time sums to 0.07657918 CPU seconds, excluding startup. This is proof verification, charged separately from any solver pilot.

## Weight metadata and bounds

Source is the [authors' version 1 report bundle](https://doi.org/10.17632/y28j8mgf8k.1), 779104 bytes. The 128 article-grid report files match all previous digests. Count t from a selected vector and reported total weight W are checked in all 1280 reports. No full cubic tensor or individual weight vector is read. The 160 supplementary identifiers remain outside the grid.

Suppose n items have weights between 10 and 50 inclusive. Consider an arbitrary m-set S. Let T be a reported feasible selection of t items, total W and capacity b. At least a = max(0,t+m−n) items are common. Any a of them weigh at most W−10(t−a). Adding q−a items from S therefore fits whenever q≥a and W−10(t−a)+50(q−a)≤b. All q≤a also fit as subsets of the a common items. Thus S has a feasible subset of at least

    g = min(m, max(floor(b/50), a + floor((b−W+10(t−a))/50)))

items. Replacing W by b gives the count-only guarantee along with the weight limits. The expression is sharp for a single report specified only through n,m,b,t,W. Choose exactly a items of T in S and allocate weight min(50a,W−10(t−a)) to them. Allocate the remaining weight to T outside S. Both assignments lie within the bounds since 10t≤W≤50t. Give every other item weight 50. The cheapest q>a items in S now weigh min(50q,W−10(t−a)+50(q−a)). This witness need not reproduce several reported supports jointly.

| Guaranteed event | Only b and upper weight | Also count and lower weight | Also each W, best single report |
|---|---:|---:|---:|
| All six fit on any six | 250 | 250 | 250 |
| At least six fit on any fifteen | 250 | 260 | 260 |
| All fifteen fit on any fifteen | 125 | 137 | 137 |
| Some six fit among all n | 250 | 317 | 317 |

audit_totals.py explicitly forbids optimized Python, validates the archived exclusion labels and uses every one of the four reports separately. No extra guarantee on the 15-set follows from W on this grid beyond the count test. No assertion that these summaries certify actual item weights. The 137 nested exclusions include twelve beyond the trivial capacity threshold. One has t=n. There are still 60 unresolved cases for the five-item premise. These are neither successes nor validated candidates. At n=80 the five-item premise is excluded on 35 of 40 cases. The remaining five (density, ID) are (25,3), (25,10), (50,5), (100,3) and (100,10). All eight illustrative cases with ID 1 or 2 across the four densities permit any fifteen by capacity alone under the upper weight assumption. Those eight do not represent the entire stratum. Preserve R24 unchanged.

The derived guarantees.csv gives per-key lower bounds, no selected vectors. The count columns already assume weight bounds. The total columns additionally use each individual reported weight. The additional check_stratum.py reads only guarantees.csv. The accompanying audit_totals.py uses the original compact inputs in its original directory structure. This export is for static review without these inputs.

|Density|ID|Required|Bound|Leaves|Tree SHA-256|
|---|---|---|---|---|---|
|25|1|63|9|1|b15363b5a270bc81d5a656ee9aab4551c312a7cdc2e50e99844e412a768c3e3d|
|25|2|127|9|1|4ec5b51b82916dcf6d14098b66087ae9b580e5acc72754d65607a2ca89a7806e|
|50|1|127|15|1|2bdecfb630e9354554935dc8ccf769ad28e094ce834aacd6c8e117e607bbbc30|
|50|2|63|15|1|7b33ffcb5be92455493919879b6f2d0f0a4c15656e68fc70ce2a7d1dde3461a1|
|75|1|63|25|1|6541f82f658978892d8b71138b9f1491d5a7ab25aa43f6c42774a5b3c94a899b|
|75|2|63|26|1|3f2549f5c59056db99f4bca05988a681bcaedac697b2cae5de6aac9cf84c2f82|
|90|1|127|34|1|3aed4ff88e367aef200a62c6ebc9d3c7e16a2a61b8ac23bdefa986fd4c89659e|
|90|2|31|30|269|f79a90d8a40da0bc62f440a20813b08ad248ddcfa7243311ac65ab1421faca1d|
