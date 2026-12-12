# What survives a larger complete binary labeling?

## Scope

Study a single valid unweighted line inequality for a complete labeling of m items by all nonzero vectors in a binary space of size 2P, so m=2P−1. Put T=sum of the selected bits on this support. Suppose the original weighted constraint implies T≤k, with the integer cap clipped at m. Take the same k in both the line row and the comparison. The cap must be valid for the original knapsack at the root, without conditioning on other choices. No equality of the selected count is imposed.

For a labeling, L is the sum of the products over all triples of distinct nonzero points with zero sum. The comparison includes a variable for every line. L is a polynomial, and E denotes the linear functional on multilinear monomials, normalized at 1. Products use Boolean reduction. Call I(K) the integer maximum of L on T=K−1. Padding gives the same upper bound for T≤K−1. For K≥2, writing H as the largest power of two at most K, the maximum is

    I(K) = (H² + 3(K−H)² − 3K + 2) / 6.

This follows by counting ordered additive triples and including zero, using [Huczynska, Rakhmonov and Yip, Proposition 5.2](https://arxiv.org/pdf/2609.07855#page=15) for nonpowers. At powers a subspace attains the pair count. We ask what extra strength the scalar row E[L]≤I(k+1) can have when certain comparison constraints are explicitly imposed. We do not assume a solver already generates those constraints.

## Every possible complete size on the fixed weighted keys

The [version 1 reports](https://doi.org/10.17632/y28j8mgf8k.1) supplied four feasible-selection reports per key. The eight previously inspected n=80 keys use IDs 1 and 2 at each of four densities. We assume the reported selections really are feasible on the same instance and each weight lies in [10,50]. The weights and tensor are not recovered from the reports. The table gives the largest reported count t and a lower guarantee g on how many items can fit within **any** m-subset. The last two columns concern 31 and 63 items.

| Density | ID | Capacity b | t | g31 | g63 |
|---|---|---|---|---|---|
|25|1|887|44|17|30|
|25|2|2332|75|31|61|
|50|1|2074|73|31|59|
|50|2|1275|62|25|48|
|75|1|1343|57|26|43|
|75|2|1830|66|31|52|
|100|1|1532|61|30|47|
|100|2|1230|50|24|36|

Let a=max(0,t+m−80). Keep any a common items of the reported selection and the chosen support. Discarding the other t−a frees at least 10(t−a). Fill with previously unretained support items at cost at most 50 each. Along with the direct capacity bound this gives

    g = min(m, max(floor(b/50), a+floor((t−a)/5))).

Thus every valid cap satisfies k≥g. For m=3,7,15 the full m fits. Size one has no lines. Size 127 exceeds 80. There are 40 key-size pairs, which share eight source keys. These are deterministic implications of the reports. No new independent trials are counted.

## One split always suffices on these keys

Here k≥P−2. Assume nonnegative atoms on all triples and their marginals. On each branch with upper bound u on T also impose E[T(u−T)]≥0, the sum of the positive single-bit capacity products. A pair product dominates its line product, so 3E[L]≤E[binom(T,2)]≤(u−1)E[T]/2. We use E[T]≤u as well.

* When k=P−2 (only P=32 here), fix an item i to one. The remaining items are paired by difference i. At most floor((k−1)/2) pairs can be fully selected. Impose the resulting valid integer row bounding the sum of incident triple products by floor((k−1)/2) times the bit of i. Sum over i and divide by three. The bound is k(k−2)/6=I(P−1). Exact quadratic conditional distributions on the positive events with T≤k also imply these rows.
* When k=P−1 the pair bound itself gives I(P).
* For k≥P split once into T≤P−1 and P≤T≤k. The lower branch gives at most I(P). In the upper branch include the explicit secant E[(T−P)(k−T)]≥0. This product of two affine slacks need not be provided by multiplying a row by a single bit.

Let C be the sum of the products of the missing bits on lines. Expansion gives

    L+C=F(T),   F(s)=m(m−1)/6−(P−1)s+s(s−1)/2.

On the high branch C has nonnegative expectation. Moreover

    2(F(k)−F(T)) = (T−P)(k−T) + (k−P+1)(k−T).

Both terms have nonnegative expectation. Now F(k)=I(k+1), and F(k)−I(P)=binom(k−P+1,2)≥0. The two branches prove the row. Their convex hull inherits it. The split depends on the support. This does not prove that a single split handles every possible support simultaneously or that an unsplit LP satisfies the row.

## A sufficient comparison without splitting

Take k≥P and put q=m−k, v=(3q−1)/4. For every absent i require a nonnegative measure of mass E[1−x_i] supported on sets with i absent and T≤k, matching all first and second moments multiplied by 1−x_i. Also impose

    E[(k−T)(T−v)²] ≥ 0,     E[k−T] ≥ 0.

These use cubic or lower moments. The first is a specific capacity localization. In a sample of the missing-i measure the P−1 pairs of difference i, outside zero and i, contain at least max(P−1−T,0) completely missing pairs. This is at least (k−T)(P−1−T)/k since 0≤T≤k. Integrate and sum over missing i. Each missing line occurs three times. The result is

    3k E[C] ≥ E[(m−T)(k−T)(P−1−T)].

Since 2(F(T)−F(k))=(k−T)(q−T), we obtain

    3k (F(k)−E[L]) ≥ E[(k−T)((T−v)²+r)],
    r=m(P−1)−3kq/2−v².

This certifies the row when r≥0. On 0≤q≤P−1 the derivative dr/dq=(15q+3−12m)/8 is negative. At m=31,k=17, r=47/16. At m=63,k=34, r=47/4, while at k=33 it is −433/16. These conditions cover all possible caps on 39 of the 40 key-size pairs. For the remaining (25,1), m=63 the possibilities k=30 and 31 have the elementary certificates above. At k=32 and 33 the split still works. We do not know the actual effective cap there.

## Coupling the negative-anchor measures

One can instead add one linear constraint in the space of the actual conditional measures. For P≤k<m let μ_i be the unnormalized missing-i measure just defined and require

    sum_i integral 1/(m−T) dμ_i ≥ 1.

This is a new requirement on the choice of witnesses. It is exact for any actual capped distribution with its induced measures, since each sample is counted m−T times. The reciprocal is a fixed coefficient on each possible set. It cannot in general be read from just the conditional quadratic moments. No claim about efficient separation or automatic enforcement is made.

Pointwise, the number of missing lines through i is at least

    max(P−1−T,0) ≥ 3(k−T)(q−T)/(2(m−T)).

For T>q the right side is nonpositive. When T≤q the slack after clearing the denominator equals q(q−1)−T(T−1)+2k(k−P)≥0 for integer T. Write the fraction without 3/2 as −T+kq/(m−T). Summing the integrals counts each missing line three times and yields

    2E[C] ≥ −E[(m−T)T]+kq sum_i integral 1/(m−T) dμ_i
          ≥ E[(k−T)(q−T)].

This gives the same upper bound without the square test or the split. For k=m the total number of lines suffices. Combined with the two elementary sparse cases, this explicitly strengthened comparison covers all 40 key-size pairs.

## Why the controls matter

Two exact examples below are abstract capacity tests. Neither asserts that the corresponding patterns occur on the reported weighted instances.

**At k=P.** Take P=32, c=P−1, m=2c+1, D=8c+1. Use unnormalized mass D. For each anchor i the remaining points fall into c pairs of difference i. Choose double and single pairs uniformly without replacement and each single endpoint uniformly and independently.

| Bit of i | Number of doubles | Singles | Mass |
|---|---|---|---|
|1|(c−1)/2|1|4c|
|1|0|0|1|
|0|1|c−1|2c|
|0|0|c|2c|

All samples have T≤P. The point, pair, line and independent triple moments in these units are 4c+1, 2c, 2(c−1), c−1. For d doubles and s singles the orbit probabilities for an outside bit, a same-pair product and a different-pair product are (2d+s)/(2c), d/c and (binom(2d+s,2)−d)/(4 binom(c,2)). The positive masses give the last three moments. The negatives give the point-minus-pair, pair-minus-line and pair-minus-independent-triple differences. This supplies common moments through degree three and all signed single-anchor measures. Smaller events follow by marginalization.

Add mass 2m of a uniform hyperplane with zero removed, and mass 2 of the empty set. Normalize by D+2m+2. In the basis 1,T, the capacity form E[(P−T)f²] times this denominator has matrix

    [[3c+2m+2P, 3mc], [3mc, m²c]].

Its determinant is 4m²c>0. On linear contrasts of the bits the original form has diagonal c and off-diagonal zero, since only the positive anchor type of size one contributes to the slack. The added measures contribute positive semidefinite matrices. The cross terms between contrasts and 1,T vanish by point and pair symmetry. Thus capacity localization even by all affine squares holds. Still E[L]=I(P+1)(1+1/(D+2m+2)). The split certificate does not follow from these unsplit conditions alone.

**Without the square condition.** At m=63,k=35 take the true moments of the nonzero kernel points of a uniform linear form on the six-dimensional binary space, including the zero form. This unrestricted law exceeds the cap on the zero form. Its line moments equal 1/4. For any fixing of at most two bits involving a negative, use the actual conditional law (zero mass for an impossible fixing). It has T=31. With only positive pins let W be their span of rank h, including h=0 for no pins, and put a=64/2^h−1. Include W minus zero. With probability a/(a+1) take (a+1)/2 uniformly chosen whole outside cosets, otherwise take none. This always has T≤32+2^h−1≤35. Each outside coset has probability 1/2, two distinct ones have joint probability 1/4. These are exactly the conditional quadratic moments, since distinct nonzero vectors in the quotient are independent. The original moments therefore admit all these capped conditional measures. Yet E[L]=651/4>161=I(36). In fact the first two conditional count moments at each missing bit are 31 and 31². Thus every admissible missing-bit witness is supported at T=31. The reciprocal sum must equal 63/64. With q=28 and v=83/4 the square test gives −11753/32, by mixing the counts 31 and 63 with probabilities 63/64 and 1/64. Both extra requirements genuinely fail.

## Decision

Larger complete unweighted systems have no incremental bound over the explicit split comparison on these eight keys, conditional on the assumptions. The unsplit results rely on explicit additional conditions, including a cross-anchor normalization for the all-size alternative. The examples rule out erasing important hypotheses. We have not assessed runtime or the strength of a native solver or the published reordered formulation, partial labelings in a larger ambient space, extra cuts with nonuniform weights, or inequalities at a branch node. An original instance may not contain a positive coefficient for every line. This result supplies a negative applicability test only.
