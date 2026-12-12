# Reconciliation of two fixed scheduling screens

The primary decisions are both negative. We checked the following finite collection of releases as of 12 December 2026. These were selected cases with previously observed improvements. They cannot estimate generalization. No solver was run in this audit.

## Data and definitions

* [CP 2026 paper](https://drops.dagstuhl.de/storage/00lipics/lipics-vol379-cp2026/html/LIPIcs.CP.2026.50/LIPIcs.CP.2026.50.html), Tables 2, 3, 4 and 6. The paper column takes the largest reported lower bound in those tables. Only the first group gets a further increase relative to Tables 3 and 4. Table 2's 605 for UBO200-4 is a bound. Its 838 is a feasible objective. The tables do not give a common discovery cost per constraint. Their one-hour comparisons include preprocessing per solver configuration. A static certificate can require many optimization subproblems to discover.
* TU Clausthal snapshots dated 6 March 2026 [200](https://www.imel.tu-clausthal.de/fileadmin/Sites/IMEL/Documents/BWL_Produktion_und_Logistik/Benchmark/RCPSP/benchmarks_ubo200_asof_2026-03-06.txt), [500](https://www.imel.tu-clausthal.de/fileadmin/Sites/IMEL/Documents/BWL_Produktion_und_Logistik/Benchmark/RCPSP/benchmarks_ubo500_asof_2026-03-06.txt), [1000](https://www.imel.tu-clausthal.de/fileadmin/Sites/IMEL/Documents/BWL_Produktion_und_Logistik/Benchmark/RCPSP/benchmarks_ubo1000_asof_2026-03-06.txt). All 16 TU lower bounds lie below or at the paper column. All bounds in our comparisons respect the listed feasible upper bounds.
* [Public CP records](https://doi.org/10.5281/zenodo.18663551). Check the MD5s in the pinned scripts before use. Filter rcpsp-max, exact converted UBO collection, exact PSP number, case-insensitive. For each solver, direction, lifting flag, status and exit group take the maximum numeric bound. Retain OK, exit 0. All 4,359 matching rows in scheduling.csv (51 instance-configuration groups) and 1,858 in unl.csv (5 groups) qualify. These are trajectory entries. Blank means no matching observation. The status in the solution field need not certify optimality. The public column is the maximum of the five preceding columns. It cannot establish a world record or compare equal-time performance. There was no scan of the separate main log archive.
* Static is the maximum over 80 logged lifting rows and 64 scheduling-cuts.csv rows, checked on the [released DZN instances](https://doi.org/10.5281/zenodo.20044686). The DZN digests agree with both original screens. All 16 keys have exactly five stderr rows and four main cut records. The 144 distinct source positions may repeat inequalities. There are 140 rows with rhs 1 and four with rhs 3. Traverse every resource-feasible prefix in canonical order, checking for an overweight prefix at every size. Nonnegative demands allow pruning infeasible branches. The 6,368,370 prefix visits include singletons and infeasible attempted extensions. No violation. All annotated elastic values agree with recalculated volume/rhs within 0.001. Round the exact rational volume/rhs up to an integer. The four weighted records all give ceil(6943/3) = 2315 on UBO1000-6.
* The companion archive named unl-logs.tar.xz has gzip magic. The initial XZ decoder failed before reading a member. Only the archive index was retried, using format detection. Both successful CSV extractions used the extract function in the pinned public_records.py. For reproduction call extract(root, filename) separately for each CSV, as in the first revision. The latest CLI is restricted to the archive. Run verify_lifting.py on this index, stderr files, scheduling-cuts.csv and the frozen checker archive. No private payload or full trajectory accompanies this report.

## Signed comparison in time units

|case|result|original|paper|TU|static|mainCSV|unlCSV|public|primary|paperDelta|expandedDelta|versusPublic|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|UBO200-3|625|625|542|542|531|542||542|0|0|0|83|
|UBO200-4|600|600|605|583|583|605|595|605|0|-5|-5|-5|
|UBO200-5|562|562|559|559|533|559|558|559|0|0|0|3|
|UBO200-6|570|569|569|569|558|569|594|594|1|1|-24|-24|
|UBO200-8|621|615|583|583|590|583|605|605|6|6|6|16|
|UBO500-3|1319|1319|1260|1260|1260|1260||1260|0|0|0|59|
|UBO500-4|1438|1420|1260|1259|1322|1235||1322|18|18|18|116|
|UBO1000-6|2420|2420|2329|2329|2315|2329|2393|2393|0|0|0|27|
|UBO500-6|1417|1417|1350|1350|1345|1350||1350|0|0|0|67|
|UBO500-8|1386|1386|1328|1328|1328|1208||1328|0|0|0|58|
|UBO500-38|1639|1639|1448|1448|1448|1398||1448|0|0|0|191|
|UBO1000-2|2714|2714|2518|2518|2515|2518||2518|0|0|0|196|
|UBO1000-9|2594|2594|2418|2418|2418|2414||2418|0|0|0|176|
|UBO1000-10|2610|2610|2482|2482|2482|2441||2482|0|0|0|128|
|UBO1000-35|2852|2852|2568|2568|2568|2563||2568|0|0|0|284|
|UBO1000-68|3026|3026|2550|2550|2536|2550||2550|0|0|0|476|

In the first eight cases result means slice bound and original is the maximum of Table 4, critical path, resource clique, lag clique and window controls. For the last eight result is the reported contact certificate and original includes the unit matching bound. Primary = result minus original. PaperDelta also includes the paper column in the control maximum. ExpandedDelta includes the entire public column in that maximum. VersusPublic uses only the public column. These are signed differences. Higher improves a lower bound.

The first eight primary differences sum to +25, three positive and five ties. The paper extension gives +20. The public extension gives −5 with two improvements, four ties, two losses. All medians are zero. Replacing 1260 by 1322 on UBO500-4 does not change the gain of 18 because the original control is already 1420. Only UBO200-6 changes from the paper extension (+1 to −24). Directly comparing against just the public column gives +275 and median 21.5. In this group six outer tasks failed with unknown exit status even though all eight child outputs returned zero with matching proof hashes. Evidence is limited to the retained artifacts.

The second group ties the strongest control in all eight cases with all four outer tasks completed. Relative to just the public column the sum is +1576 with median 183.5. All of the +485 from slices to the unit bound is attainable by whole retained blocks of the two fixed families, conditional on valid original matchings and covers. These may be partial intervals of activities. No incremental gain from the contact certificate or from finer resolution was established. Neither primary decision is changed. Neither group is an independent replication panel for follow-up work.

## Falsifiable records

The manifests map 32 stderr/stdout pairs, two programs per case. Static UBO500-4 comes from run 181, stderr line 34, 239 jobs and 28,441 incompatible pairs yielding 1322. UBO200-8 comes from run 336 line 32, 101 jobs and 5,050 incompatible pairs yielding 590. The verification checks the constraints regardless of solver behavior. The generic checker in the public software is unsafe for arbitrary weights. Under x1+x2+x3 ≤ 2 the proposed 2x1+x2+x3 ≤ 2 fails on (1,1,0) even though the only triple is infeasible. The specific released rows were checked with the stronger prefix rule.

In scheduling.csv UBO200-4 has 605 at line 980437 and 595 at 974957, both above the starred 583. In unl.csv lines 102547 and 137992 report 594 and 605, also objectiveBound in runs 310 and 336 at stdout lines 2775 and 3041. Line 3200 reports 2393 for UBO1000-6. Run 1188 line 60323 shows an attempted threshold at 2393. The value used comes from the CSV. No independent search proof is claimed for any of these records.
