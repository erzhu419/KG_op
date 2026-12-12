# Whole contact between two disjoint families

Frozen on 12 December 2026 before any evaluation on this panel. This is a separate deterministic diagnostic. The older selection rule, directions and verdict in README.md are unchanged.

## Cohort and comparison

Use the same [archived checker ZIP](https://doi.org/10.5281/zenodo.20044686) with SHA256 dfca470d6fcb6190beee944a1fc2dee0822755cc587399c270201ae9afe82159. Of the sixteen [published Table 4 keys](https://drops.dagstuhl.de/storage/00lipics/lipics-vol379-cp2026/LIPIcs.CP.2026.50/LIPIcs.CP.2026.50.pdf#page=21), use all eight outside R12. No key in that completed cohort may run here. The columns below give size, ID, search-free bound, Table 3 lower bound and reported feasible objective.

|Size|ID|Table 4|Table 3|UB|
|---:|---:|---:|---:|---:|
|500|6|1345|1350|2035|
|500|8|1328|1208|2212|
|500|38|1448|1398|2575|
|1000|2|2515|2518|5479|
|1000|9|2418|2414|4231|
|1000|10|2482|2441|3702|
|1000|35|2568|2563|4737|
|1000|68|2536|2550|4688|

Run the unchanged certificate.screen exactly once per new key. Take its longest disjoint slice family C, keeping its fixed first-on-tie convention. Among positive-duration tasks absent from C, build a second family D of whole jobs. Sort by increasing sum of cross-pair overlap caps divided by own duration, then decreasing duration and increasing input index. Accept a task if its overlap cap with each accepted D task is zero. Do not generate alternative D sets from scores.

The primary baseline is the maximum of both published bounds, critical path, resource, lag, all head-tail windows, the old slice bound and the optimal unit-matching bound for this same C,D. The endpoint is the certified contact-only bound minus this maximum, **including signed losses**. Keep also the raw LP-derived bound before the fallback to a common unit cover, and the best combined value. Require all eight verified, a strictly positive conventional median (mean of central values) of the signed endpoints, and positive increments in both sizes. Any incomplete case, invalid certificate, solver failure, time or size limit or unpriced dual blocks promotion. A restricted price source can certify a bound but cannot pass this gate. No changes after observing outcomes, no repeated item. This is a bound diagnostic on eight purposive instances under a common total time allowance. No claims about CP runtime, current records, full lifting, new feasible solutions or an independent confirmation.

## Checkable bound

Integer starts and half-open blocks give unit offsets. For left and right blocks [a,b) and [c,d) within tasks i,j, allow the difference of block starts t in [Lij+c−a,−Lji+c−a] when the pair is resource compatible. Retain only offsets of positive contact. At t, the entire overlap consists of unit pairs (p,p−t) within the two lengths. All units of a side are disjoint by certificate. Thus the true overlap between the families is bounded by a packing of full diagonals, with at most one use per unit and at most one diagonal per task pair. The sum of block lengths less this upper bound is a makespan lower bound.

Allowing each unit pair independently gives a bipartite matching. Every fractional diagonal packing projects to a fractional unit matching. Integrality of bipartite matching makes this a strong control. Its complement is the largest set of units in the union that are pairwise disjoint based on these contradictions. Matching also respects the pairwise task-level overlap caps from the two lag ends. Check a primal matching and a vertex cover of equal size.

Use the continuous diagonal LP to propose nonnegative unit prices. Evaluate at integer scale Q=1000000. For each task pair charge the largest positive residual, or zero, over all its possible offsets. A residual is Q times overlap length less all prices on the covered units. This constructs a feasible dual even if some columns were omitted. Select the cheaper of this price certificate and the unit cover. Reconstruct every offset from the original starts and check all prices again. Divide total price by Q and round down since actual overlap is integral. Retain the signed price result even when the unit cover wins. Also round the LP primal coefficients to integer counts and normalize by at least Q and the maximum actual unit and pair load. A feasible fractional packing of mass m shows the projection alone cannot certify a bound above total length minus floor(m). This does not construct a schedule.

## Computational budget

Run contact_worker.py start end workers in a new exclusive shared snapshot via scheduleurm submit-cpu-batch, node001 through node006, vram=0, live free physical cores, with OMP, MKL, OpenBLAS, NumExpr and HiGHS all single threaded. The inputs are certificate.py, contact.py, contact_lp.py, contact_worker.py and checker.zip. Python 3.10, NumPy and SciPy from the project environment. Eight separate child budgets of 30 CPU seconds with 45 seconds wall limit. Plan 240 CPU seconds maximum, independent of wrapper time. No requeue, separate from the weighted screen. Solver price proposal ends near process CPU second 20. Budget at most 80,000 columns and 1,600,000 conservatively estimated nonzeros by keeping whole right jobs in order of fewest partners, fewest offsets and right index. Price any omitted right job at Q per unit when marginals are available. Keep these outcomes distinct from full optimal solves. Verification has its own remaining time within the hard child limit. Permanent case claims and result digests precede the success marker. Leave proof payloads on the server.

Before launch, run python3 -B -m unittest -v test_certificate test_contact on deterministic toy fixtures only. No solver is invoked by the tests. The two strict witness schedules and reviewed dual formulas are documented in R26 of the primary ledger.
