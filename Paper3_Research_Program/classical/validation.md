# Weighted cubic knapsack input audit

We checked the [version 1 data deposit](https://doi.org/10.17632/y28j8mgf8k.1) by Dan Dije, Fomeni and Coelho. This report covers the fixed classical subset of the data, with two 80-item instances and one 40-item wiring check per density. Instance selection and exclusions are as in [the input contract](contract.md). No optimizer ran. The source reports were available during design, so these rows cannot serve as an unseen confirmation of a hypothesis derived from them.

## Results

Given positive weights, K is the length of the longest prefix of the increasing weight order with total at most the capacity. Every selection of K+1 items is too heavy by the definition of this prefix. K was computed from original W by score.py on the server. DP denotes the reported three-space heuristic at alpha zero. The four families are FH, CAH, SA and DP. A best report is the largest of those four recorded values for one instance.

| Density | n | ID | Capacity | Weight of all | Cheapest 15 | K | Best reported | Best families at K | Other reports at K |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 25 | 40 | 1 | 431 | 1116 | 258 | 22 | 130820 | DP | CAH, FH |
| 25 | 80 | 1 | 887 | 2296 | 205 | 44 | 1058853 | DP | CAH, FH |
| 25 | 80 | 2 | 2332 | 2556 | 234 | 75 | 5251602 | DP, FH | CAH |
| 50 | 40 | 1 | 107 | 1359 | 339 | 6 | 5985 | DP, FH | CAH |
| 50 | 80 | 1 | 2074 | 2380 | 209 | 73 | 9600479 | FH | CAH, DP |
| 50 | 80 | 2 | 1275 | 2066 | 178 | 62 | 5838154 | DP | CAH, FH |
| 75 | 40 | 1 | 245 | 1224 | 276 | 13 | 83950 | DP | CAH, FH |
| 75 | 80 | 1 | 1343 | 2375 | 186 | 57 | 6832744 | DP | CAH, FH |
| 75 | 80 | 2 | 1830 | 2485 | 217 | 66 | 10585159 | DP, FH | none |
| 100 | 40 | 1 | 133 | 1152 | 279 | 8 | 23401 | DP | CAH, FH |
| 100 | 80 | 1 | 1532 | 2340 | 195 | 61 | 11167012 | DP | CAH, FH |
| 100 | 80 | 2 | 1230 | 2502 | 226 | 50 | 6104616 | DP | CAH, FH |

All 48 reports match in capacity, selected weight and profit. Each direct sum uses all ordered tuples of distinct indices. A second calculation combines orders at increasing indices and agrees separately for pair and triple profit. For all 12 cases the ordered nonzero counts are exactly twice the number of unordered pairs and six times the number of unordered triples, with zero nonzero entries on repeated indices. Thus each supported tuple has every orientation present. These counts alone do not imply equal coefficients across orientations. Four size-40 files with unkeyed bit strings cannot provide labeled optimality certificates.

On the eight diagnostic instances, 23 of 32 report entries reach K. FH and DP both reach K on every instance. DP scores higher on five, lower on one and ties on two. Each tie represents one bit vector reported twice. The 32 entries give 30 distinct vectors when grouped by instance. Ten best reports reduce to eight distinct best vectors. They all reach K, but only six exhaust capacity. The other two leave 4 and 1 units. This describes reported solutions. A better solution could select fewer items. As a counterexample to the general inference, at weights (1,1,2) and capacity 2, linear profits (1,1,10) favor a single item despite K=2.

Three K values can also be proved from the aggregate table and maximum item weight 50 in the corresponding inputs. With total weight W and capacity b at least ceil((W−b)/50) items must be left out. This gives K ≤ 75, 73 and 66 on (25,2), (50,1) and (75,2) at size 80. The reported solutions meet these bounds. For every size-80 case even the heaviest 15 items fit, since 15 times 50 is less than the smallest capacity 887. The earlier barrier based on fitting at most five of 15 items is therefore unavailable at the original root. No result is transferred to the other 32 size-80 keys.

## What was verified

The two stages used the code at 5733d5b9 on one shared filesystem. One serial task validated all 80 transit digests, the ZIP member size and CRC 4305e18e, gzip end and tar structure, then recorded 60 file digests. After successful terminal status, the independently read seal matched the digest on the task log. Four three-worker CPU tasks used that seal and accounted for all 12 disjoint keys. The scheduler reported normal exit and no retries for all five tasks. The server inventory of 12 output digests was collected separately. No tensor or raw report is included here.

| Quantity | Value |
|---|---|
| Extraction CPU / wall, seconds inside stage | 109.054 / 112.051 |
| Sum of CPU seconds inside 12 case workers | 6.880 |
| SHA256 of the seal | 7db342e96129558e08632285d78b3416cf25491e7a244ddaff15a01b93da607b |
| SHA256 of the compact job export | 8e0495b508a0ebb8fb506b7394d9e7eb2bb40894543c9f6c2e8ad859a823dd2a |
| SHA256 of the server output inventory | 98f6a6cafa6864fa7964e364360d52b166b4175bb5a798303820575b75b843d5 |

The times exclude queue delays and interpreter startup. Worker totals also exclude the parent and its report parsing. Neither timing measures solving. The join checks compact records against each other and against the pinned report archive. Its inputs include the trusted terminal export with only the task's application log after omitting the cluster login banner. The join cannot independently authenticate a scheduler or prove what is in an array from its hash. A live replay requires the correct input version, an independent server inventory and trusted job records. Run the synthetic tests with `python3 -B -m unittest test_join` and use `python3 -B join.py DIRECTORY --reports All_Results.tar.xz --jobs-sha256 JOB_DIGEST --canonical-sha256 INVENTORY_DIGEST` for the compact evidence. The table script reads its output saved as 08_join.json.

The next discriminating question is whether a certificate can actually remove all smaller cardinalities on these instances under the full strong controls. No solution-quality advantage, speed gain or independent confirmation follows here.
