# No incremental gain from the contact certificate

The fixed population is exactly the eight unused keys from Tables 3 and 4 in [Sidorov, CP 2026, pp. 20–21](https://drops.dagstuhl.de/storage/00lipics/lipics-vol379-cp2026/LIPIcs.CP.2026.50/LIPIcs.CP.2026.50.pdf#page=20). The [input archive](https://doi.org/10.5281/zenodo.20044686) and all [frozen pilot criteria](CONTACT.md) were kept. The original eight R12 cases did not run.

The unrestricted unit matching control gives the largest baseline on every row. It raises the slice bound by a total of 485, and the larger of the two published bounds by 1,576. Adding nonpreemptive contact constraints returns exactly the control's bound on every row. Eight ties, no wins in either size, signed median zero. The primary gate fails. These are makespan lower bounds in time units. Higher is stronger. There was no incumbent search, comparison of solve speed, formal determination of current records or independent confirmation.

| Key | Table 4 | Table 3 | Frozen slices | Unit control | Full contact | Increment | Ceiling from packing |
|---|---:|---:|---:|---:|---:|---:|---:|
| UBO500-6 |1345|1350|1370|1417|1417|0|1417|
| UBO500-8 |1328|1208|1348|1386|1386|0|1387|
| UBO500-38 |1448|1398|1585|1639|1639|0|1640|
| UBO1000-2 |2515|2518|2644|2714|2714|0|2715|
| UBO1000-9 |2418|2414|2537|2594|2594|0|2595|
| UBO1000-10 |2482|2441|2568|2610|2610|0|2611|
| UBO1000-35 |2568|2563|2769|2852|2852|0|2853|
| UBO1000-68 |2536|2550|2932|3026|3026|0|3027|

All eight full column sets were solved with HiGHS reporting optimal. In each case the proposed integer dual numerator exactly equals 1,000,000 times the matching cardinality. The cover is selected on ties, after independent verification of both. The certificate produced by the method therefore has no increment even before fallback. The integer-normalized feasible fractional packings imply that the exact best certificate within this LP could exceed the reported one by at most one time unit on seven keys and by none on the first. The fractional differences between the matching and these packings are all below 0.001. The ceiling is a limit on a particular proof method, not an upper bound on true makespan. Exact fractional LP equality has only been pinned on one key.

All cases were charged their full 30 CPU second cap, 240 total. Observed child CPU total 45.025689 s. No job was repeated. No individual certified schedules or author raw inputs are included. This packet concerns method and evidence quality, not independent reproduction of the remote executions.

## Component controls and integer witnesses

R denotes maximum resource bound, L maximum lag clique and W maximum of all windows. Non-primary controls use the same algorithm on each key. Lengths c and d are the two disjoint-family sums. M denotes matching cardinality, P is total raw price with scale 1000000 and N/q denotes a certified feasible mass, not the LP optimum. Each row used the full column set.

|Key|Critical path|R|L|W|c|d|M|P|N|q|columns|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|UBO500-6|910|1345|1370|1370|1370|309|262|262000000|262000000|1000000|4308|
|UBO500-8|693|1328|1348|1348|1348|316|278|278000000|277999997|1000001|3016|
|UBO500-38|909|1448|1584|1584|1585|341|287|287000000|287000002|1000002|2118|
|UBO1000-2|1616|2515|2644|2644|2644|499|429|429000000|428999986|1000000|2893|
|UBO1000-9|1310|2418|2537|2537|2537|356|299|299000000|298999999|1000000|1896|
|UBO1000-10|1501|2482|2568|2568|2568|460|418|418000000|418000007|1000002|3041|
|UBO1000-35|1606|2568|2769|2769|2769|430|347|347000000|347000000|1000001|2063|
|UBO1000-68|2081|2536|2925|2925|2932|560|466|466000000|465999985|1000001|2572|

## Matched source digests

- certificate.py 721ccb7f695cbac9159a70cbce66e933551d802250eb91d597d914da765f9329
- contact.py 4a9196c40b9821a1178daeabda25e3e9772f596bfb154153619de57783ee1d54
- contact_lp.py afe010c0b60b21e4eb795e1998ed0700edca9e6da2995bab0088f04452b1831b
- contact_worker.py 68e5b0e383b77e6bf9516c64b8401ea50eb59cd8aa8fd61ed372ce9d9df30ebc
- test_certificate.py 888b07aa5118475322e6123b10d0443935cea19e2440373879df79051bbac539
- test_contact.py 2915415ddbb8c57e69b28447997545950f6a1d63fd79a426e91af67b7973be59
