# Do finer units account for any of the reported gain?

**No on this diagnostic sample.** Across the fixed pairs of families, taking whole retained blocks already attains every one of the eight unit bounds. The word “retained” matters. A block on the first side may itself be a subinterval of an activity. This finding does not transfer to a clique of entire activities or a claim about solve time.

## Argument

Use the compatibility graph on the unit offsets of the two families. Within either side all units are pairwise disjoint. Blocks i,j on opposite sides are adjacent at block level precisely when at least one unit offset pair may coincide under the tested resource and lag conditions. Complete every such pair to a full bipartite graph on its units. This preserves the original matching. For a binary unit cover U, expand every partially covered block to cover the full block. At least one endpoint of an original edge was in U, so every edge of the completed pair is now covered. A cover of the same size as the original matching proves optimality for both graphs.

An independent unit set in the enlarged graph can be completed to a union of whole blocks since all units of a block have identical neighbors there. The complement of the stored cover is already such a union here. Its size equals total length less matching size. This gives a certifiably pairwise-disjoint union of blocks of the same length as the unit bound. At most one activity piece is retained per activity on each side. No new schedules were computed.

The usual bipartite block flow with pair overlap capacities gives the same answer here. For lengths d and e and allowed range l ≤ p−q ≤ h of unit offsets, all matched units on the left have p ≥ max(0,l) and those on the right have q ≥ max(0,−h). Hence the original matching respects the pair cap min(d,e,d−l,e+h). Its aggregation is feasible in the capped flow, whose value is no larger than the completed block matching. The two endpoints coincide, including for fractional flow. This is a deduction, not a separate flow run.

## Compact witness summary

C and D columns give covered / partially covered / uncovered **block counts**. Covered means every unit in the block belongs to the vertex cover. Values in the last three columns use time units.

|Key|C|D|Match|Whole-block bound|Unit bound|Earlier slices|
|---|---|---|---:|---:|---:|---:|
|500-6|15/0/230|33/0/24|262|1417|1417|1370|
|500-8|27/0/217|31/0/30|278|1386|1386|1348|
|500-38|23/0/244|33/0/32|287|1639|1639|1585|
|1000-2|38/0/428|53/0/50|429|2714|2714|2644|
|1000-9|24/0/414|50/0/35|299|2594|2594|2537|
|1000-10|18/0/424|67/0/26|418|2610|2610|2568|
|1000-35|36/0/451|37/0/37|347|2852|2852|2769|
|1000-68|33/0/491|63/0/34|466|3026|3026|2932|

The matching totals 2786. The block and unit bounds each total 18238, an increase of 485 over the original slices. The improvement is obtainable by selecting a better set of existing blocks from the two families. The observed contributions of unit resolution and of the subsequent diagonal price certificate are both zero. On seven cases the fractional primal witness still permits at most one more integer unit from exact diagonal pricing. No conclusion on the general equality of these relaxations follows.

The read-only check uses the eight retained proof payloads once. It verifies the stored outcomes and proof hashes, matching/cover accounting, block identities, raw prices, packing lengths, scaling and ceiling. Original graph validity, coverage on all original edges and lag feasibility were checked in the earlier run and are premises of this audit. No new instance sampling, resource closure, matching or optimization took place. No wall-clock speed or independent runtime replication is implied. The numerical answer comes from the zero upper endpoint on the excess. Merely failing to find extra matched edges would not prove equality.
