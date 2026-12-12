# Bounding a cubic objective using sampled subsets of a completion

## The question

How much can be lost when two prefixes of a decision diagram are represented by one upper bound on future profit? Here the graph represents feasibility exactly. Only the representation of profit changes. Subsets below are finite indices of a deterministic computation. No random trials enter the bound.

This question arose because the best available heuristic vectors on eight classical inputs all reached the maximum feasible count. That observation does not permit fixing the count at its maximum.

### Which graphs?

Take nonnegative weights and capacity. Order items by increasing weight w, resolving ties by original index. Write W_t for the sum of the t lightest weights. At capacity b a candidate cardinality t is feasible exactly when W_t ≤ b. For each such t, write a selection as the t lightest items with r deletions and r additions. Its cheapest possible weight at fixed (t,r) is

    W_{t−r} + W_{t+r} − W_t,       0 ≤ r ≤ min(t,n−t).

Indeed the t−r survivors must come from the first t positions, and additions from the rest. With w_t ≤ τ ≤ w_{t+1}, the cost of a flip is |w_i−τ|. The two counts cancel the threshold, so that the sum of flip costs must be at most b−W_t. At t=0,n there are no flips. The reference change x_i=1−y_i inside the prefix, x_i=y_i outside it, gives a signed cubic objective even for nonnegative original coefficients. One can either treat these exchange layers or use the original variables at fixed t. Maximizing across all feasible layers is essential.

Fix any ordered, layered binary decision diagram on the chosen coordinates. Each arc either skips or selects the next coordinate. Require every feasible vector to have a path, every root-to-terminal path to be feasible, and the number q of selected suffix coordinates to be fixed at a node. Delete nodes that belong to no complete path. The root count is k. An example records the decision index, two remaining quotas and the exact cost spent. Different weights need not have the same terminal. Variables may be processed in any fixed order after defining the groups.

Consider constant f, singleton profits g_i, unordered pair profits h_ij and unordered triple profits d_ijk. Every term is counted once. Denote the maximum by OPT.

## A hierarchy on one graph

Let l≥2 be an integer. Entries at a node of remaining count q are indexed by m=min(l,q) distinct later indices S. The value at every root entry is f. Skipping i leaves the entry unchanged. For an arc selecting i, write q for the remaining count **after** selection. At the child entry S, add the reward

    g_i + (q/m) Σ_{j in S} h_ij
        + [binom(q,2)/binom(m,2)] Σ_{j<j' in S} d_ijj'.

Terms with a zero denominator are omitted. To this reward add the following average of parent entries.

* For q<l take the parent entry at S∪{i}.
* Otherwise, retain S with probability 1−l/(q+1). For each j in S replace j by i with probability 1/(q+1).

Take the maximum over incoming arcs separately at each entry. Let H_l be the maximum terminal value at the empty set. It suffices to compute entries reached by following these recurrences backwards from terminals. On a graph with A arcs one direct implementation takes O(A l² n^l) arithmetic operations at fixed l. Keeping two layers suffices when propagating full tables forward. The complexity is for a given trimmed graph. The tiny reference in reservoir.py instead generates a forward graph with possible dead ends and memoizes the backwards recurrence across all layers. This is a bound on arithmetic work and says nothing about the number of states needed to represent feasibility.

The update is Waterman’s [Algorithm R as described by Vitter, p. 39](https://ittc.ku.edu/~jsv/Papers/Vit85.Reservoir.pdf#page=3), applied in reverse variable order. For a given S and a full reservoir, it is the only averaging kernel on predecessor l-subsets that carries **every** scaled singleton coordinate to its required new value. Coordinates outside S∪{i} must have zero probability, each old j must survive with probability q/(q+1), and i has probability l/(q+1). Each outcome drops exactly one member of S∪{i}, fixing the law. This uniqueness concerns this choice of coordinates and pointwise identities.

### Theorem 1. Comparison and sharpness

For signed coefficients,

    OPT ≤ H_{l+1} ≤ H_l.

For nonnegative nonconstant coefficients, write R_l=1 for k≤l+1 and R_l=binom(k−1,2)/binom(l,2) otherwise. Then

    H_l−f ≤ R_l (OPT−f).

The factor is attained even on a single fixed-cardinality weighted knapsack, with only unit triple profits on the support for k≥3. For k≤2 equality is automatic. For signed coefficients H_l is exact once l≥k−1.

**Proof.** Read the recurrence as a finite backwards control problem. At a terminal and then at each node, choose an incoming arc after seeing S and before drawing the parent subset. Its value is an expected sum of rewards plus f. The implementation enumerates every outcome.

Fix an optimal path before looking at any subsets. The subset of selected suffix positions is then uniform of size m at every step. Indeed inserting an item gives the stated retention probabilities, and all older indices are symmetric. The inclusion probabilities of an individual and a pair are m/q and binom(m,2)/binom(q,2) when defined. The expected reward therefore pays each nonconstant monomial exactly once at its first selected index. Optimizing the choices can only increase the value. A path chosen adaptively need not have conditionally uniform samples.

At each node compare an (l+1)-table entry at S with the average l-table entry on uniformly thinned subsets of S of size min(l,q). The larger-sample entry is at most this average. This holds at the root. On each arc the rewards match under thinning. Inserting i into the larger sample then thinning has the same distribution as thinning first then inserting it into the smaller sample. Both laws are symmetric on the old S and include i with probability min(l,q+1)/(q+1). This covers the step when the smaller sample first fills. The inductive comparison passes through each average. Maximizing after averaging is bounded by averaging the pointwise maxima. The terminal proves monotonicity.

Every realized backwards history still describes a feasible path. The sample is always a subset of its selected suffix. Each pair or triple can be credited at most once, with a multiplier at most R_l, since q≤k−1. Singletons have multiplier one. Nonnegativity gives the stated upper bound pathwise and hence in expectation. At l≥k−1 there is no subsampling at any reward, so equality holds regardless of signs.

For sharpness take k≥4 and k suffix items of weight one. Put one earlier selector of weight two for each suffix pair. Give a triple profit one precisely when it consists of a selector and its designated pair. Require exactly k items and capacity k+1. Merge on index, selected count and spent weight. Feasibility permits at most one selector, so OPT=1. Choose a terminal with one selector. In reverse take k−1 suffix items. At the boundary all possible selectors have a common state. Given the sample, choose the selector of any pair it contains, by skipping later selectors and selecting that one. The reward is exactly R_l. No other reward is needed. Thus consecutive levels are strictly different up to exactness on the very same graph. This is a statement for fixed k. On an unrestricted ≤k row several selectors might fit. □

### Signed and centered objectives

The multiplicative statement fails for signed coefficients, even when all feasible values are positive. Fix k≥l+2. Use k−1 suffix items, one selector per pair and capacity k+1 at fixed k. Then exactly one selector and the entire suffix are mandatory. Change every supported triple profit to N and give each selector linear profit 1−N. All feasible objectives are 1, but the bound is 1+N(R_l−1).

There is a shift-invariant estimate. For order j=1,2,3 subtract the smallest j-term coefficient a_j across all j-subsets, treating missing coefficients as zero and dropping orders with j>k. Write A=Σ_j a_j binom(k,j). The shift changes every path reward sum by precisely A, since selecting i with q selected later contributes a_j binom(q,j−1) to that shift, irrespective of S. Consequently

    H_l−f−A ≤ R_l (OPT−f−A).

Large negative outliers can make this estimate weak.

## Why the pair table improves a coefficientwise merge

The quadratic-knapsack relaxed diagram of [Fennich, Coelho and Djeumou Fomeni, G–2024–56, pp. 10–12](https://www.gerad.ca/fr/papers/G-2024-56.pdf#page=13) uses componentwise maxima and also considers which nodes can pack the same maximum count. Our comparison keeps the feasibility graph and all incoming arcs identical. It does not benchmark their full algorithm.

Write an incoming residual polynomial as a constant F, linear vector G, pair coefficients H and the original suffix-only cubic terms d. Setting the next bit i to one sends

    F → F + G_i,   G_j → G_j + H_ij,   H_jk → H_jk + d_ijk.

A skip simply restricts the suffix. The raw scheme merges by separate maxima for F, every G and every H. The remaining monomials are nonnegative on the binary cube, so the result is an upper bound even for signed coefficients.

For q≥2 represent all terms of degree at most two on a q-set using the entries

    M_jk = 2F + q(G_j+G_k) + q(q−1)H_jk.

On the selected q-set the average of its pair entries divided by two is exactly the low-degree part. With one remaining selection use M_j=2(F+G_j), and with none use M_empty=2F. On selecting i from a parent of count q≥3 the child entries satisfy

    M'_jk = ((q−2)M_jk + M_ij + M_ik)/q + (q−1)(q−2)d_ijk.

At q=2 take M'_j=M_ij, and at q=1 take M'_empty=M_i. All formulas follow by substitution. Skips restrict indices. Merge by a coordinatewise maximum of M instead of merging F,G,H. The only division in the recurrence is a convex average.

**Theorem 2.** The exact terminal maximum of M/2 is H_2. It never exceeds the raw bound, nor the result of transforming to pair coefficients only at the root followed by raw merges.

**Proof.** For equivalence subtract from M/2 at each node the common contribution

    f + (q/m) Σ_{j in S} g_j + [binom(q,2)/binom(m,2)] Σ_{j<j' in S} h_jj',

where m=min(2,q) and g,h are the original singleton and pair coefficients restricted to the suffix. Calling this common expression B, the precise identity for the reverse table is V₂=M/2−B+f. At the root the difference M/2−B vanishes. On a skip this contribution restricts. On a take, its conditional expectation at the parent minus the child contribution is g_i plus the scaled sum of h_ij on the child sample. This follows by counting the old sample indices and pairs retained under the insertion rule. The remaining cubic increment divided by two is exactly the scaled triple reward. The transformation commutes with maxima because the same contribution is subtracted from every incoming arc. Restoring f at the terminal proves the first assertion.

The map from raw coefficients to M is nonnegative and linear. Applying it to componentwise maxima gives at least the maxima of its images. Since the take and skip maps commute with the conversion and have nonnegative linear parts, induction gives domination at every node. For the one-time transformation with root count k≥2 use F=0, G=0 and H=M/[k(k−1)], retaining d. It starts with the same M. For k=1 encode each F+G_j as a singleton and for k=0 keep the constant. The same induction applies. This does not optimize over all possible static coefficient shifts. □

**Integer implementation.** For a positive integer L multiply M and the cubic increment by L, round each convex average up and divide the terminal by 2L before flooring for an integral objective. With integer inputs, L=1 still gives domination of the raw scheme. At L=max(1,k(k−1)) both raw comparators have integer scaled M entries throughout. Ceiling cannot cross either integer upper bound. Furthermore the scaled version cannot exceed the unit version, by comparison to the unit-rounded table multiplied by L. Without merging the exact transitions remain integral. Along any path at most max(0,k−2) averages are rounded. Convexity and the maximum operation are nonexpansive in the sup norm, so the loss before the final floor is at most max(0,k−2)/(2L). The implementation uses unbounded integers.

**Small strict comparison.** Take two groups of three in the displayed order, both quotas two, costs (0,2,2,0,0,0) and budget 3. With one-based indices use

    3x₂ + 3x₁x₂ + 3x₃(x₄+x₅+x₆).

Exactly one of items 2,3 accompanies item 1. Either choice gives 6. The raw merge takes a prefix value 6 and also the second branch's three increments, reaching 12. Lifting the linear term only at the root gives pair coefficients 1 on the pairs involving item 2 in addition to the original pairs. The merge takes the first branch's constant 4 and the second branch's three increments of 3. It reaches 10. With q=2 the table stores exact values for each completion and returns 6. More generally if all nontrivial merges occur with at most l selections left, H_l is exact. A sample then reveals every later selected position before a choice of predecessors is needed.

The sharp family of Theorem 1 is an important reverse comparison. On its fixed-count layer, capacity implies at most one selector. Bounding each paid triple by its selector immediately proves the upper bound one. Enlarging the sample does not substitute for testing inexpensive competing bounds.

## A weighted separation from specified linear controls

Here and only here take 18 items. Seven light items have weight 20. Eleven heavy items of weight 22 consist of a carrier u and five disjoint endpoint pairs. Capacity is 152. The only profits are 6 for each triple consisting of u and the two endpoints of a pair. Seven light items fit, eight items are too heavy, and at most six heavy items fit. The integer optimum is 12 since selecting u leaves space for at most five endpoints, and two complete pairs are attainable.

**Diagram bound.** Take the t=7 exchange layer with six deletions and six additions. At threshold 21 all flip costs equal one. Process the light deletions, u, and then the endpoints in consecutive pairs. Merge exactly at equal decision index, remaining group quotas and spent cost throughout this section, including the unit variant. The light choices have no profit. Conditional on u selected, this reduces to five selected endpoints and profit 6 per complete pair. A skipped u gives zero. If a zero history merges into a paying one its zero entries do not raise any value. The raw scheme reaches at least 18. After the first pair and the first endpoint of the second pair, merge the history selecting the first pair with one selecting a single endpoint there and the next endpoint. This retains 6 and also the increment 6 for completing the second pair. Select its other endpoint and both endpoints of the third pair. Root-only conversion changes nothing on a pure cubic.

For clarity divide profits by two. For a processed whole-pair boundary with t endpoints selected use the upper allowances

    t = 0  1  2  3  4  5
    F = 0  0  3  4  6  7.

These are bounds on the earned part in the M/2 table after subtracting the common unprocessed terms. After the first endpoint of the next pair, at count t with q=5−t≥2 remaining, the two possible residuals are bounded by F_t and F_{t−1}+3x_v with v the mate. For t=0 only the first is available. Entries omitting v are bounded by F_t. Entries containing v are bounded by max(F_t,F_{t−1}+3q/2). Skipping v leaves the old allowance. Taking it gives at most

    F_t + (2/q) max(0,F_{t−1}+3q/2−F_t).

For t=1,2,3 this is 3,4,6 respectively. At t=0 the result is zero, and at t=4 the sole remaining bit gives max(6,4+3)=7. Infeasible arcs can only lower the bounds. The value 4 after selecting three endpoints is attained by the first two pairs using the displayed merge at t=2. Taking a third pair then gives 7. All M bounds in this induction are integral, so upward rounding preserves them. Restoring the original profits proves H_2=14. For a full split, fix the two original selected counts (light, heavy) on each layer. Six heavy and zero or one light give the same value 14. With fewer heavy items, taking u leaves at most four endpoints. In the recurrence the increment is max(0,3−2(F_t−F_{t−1})/q), nondecreasing in q for q≥2. For q=1 the increment is max(0,3−(F_t−F_{t−1})), equal to the q=2 expression. Thus the same allowances apply, giving at most 12 on those layers. With no feasible u the value is zero. These arguments use the indicated order. They give no order-independent guarantee of strictness.

**Third moments.** Keep one uniformly chosen light item independently. Take u with certainty, and make both endpoints of pair j identical to a formal Boolean variable X_j. For distinct pair labels prescribe the expectation of a pattern with a positive and b negative literals by

    (5/2)_{a} (5/2)_{b} / (5)_{a+b},     a+b≤3,

with falling factorials. Conflicts have zero mass and repetitions collapse. These probabilities are consistent by adding over one literal and are nonnegative to order three. Conditional on any positive-mass signed pattern on at most two actual bits, the expected number of endpoint pairs is still 5/2. After fixing a ones and b zeros in distinct pair labels the remaining label means are (5/2−a)/(5−a−b). Thus all signed capacity, count and exchange equalities of the stated orders hold. The formal third-degree objective is 15, even after flooring.

The remaining endpoint means lie in a box with integer total after subtracting endpoints already forced individually. The equality of a pair here is a moment assignment, not a problem constraint on integer feasible solutions. The box with a fixed integer sum is the convex hull of binary vectors of that count, since two fractional components can be perturbed and exactly one cannot be fractional. Use the analogous light simplex independently. This realizes every such conditional **linear** vector by true feasible completions, including the fixed bits. It gives ordinary conditional covers and even all valid linear inequalities on these fixed-bit completions. Zero-mass patterns give zero columns by nonnegative atoms. It does not give a joint conditional quadratic representation.

The ordinary linear AND constraints and the standard flower inequalities on these nonnegative original products hold. For a center of size at most three, replace each intersecting petal product by its intersection with the center, increasing that positive term by monotonicity. The resulting inequality is the union bound in the center's true local distribution. Positive one- and two-anchor capacity rows ensure projection into each [Forrester–Waddell ordered continuous envelope](https://doi.org/10.1007/s10878-021-00840-z) with fractional residual bounds on this nonnegative objective. Indeed normalize triple moments by a positive pair moment to get a feasible residual vector. Sum its weighted profits on the order tail and apply the fractional pair bound. Normalize pairs by the first singleton moment and repeat with pair profits plus these bounds. At zero mass the subordinate products vanish. No integer residual knapsack is used in that projection. This is only a feasible-point comparison for the continuous models on the original coordinates. It does not extend to a signed reformulation, branched models or solver times.

**Two simple ways to defeat this witness.**

1. Let z_uv denote a pair product and y_ue the carrier triple on pair e. The count bound of six heavy items times u gives 2Σ_e y_ue ≤ Σ_v z_uv ≤ 5x_u, summing over endpoints v. This also follows by using the conditional integral capacity hull. Since the sum of triple products is integral on the lift, one Chvátal–Gomory rounding gives Σ_e y_ue ≤ 2. The weighted objective is then at most 12.
2. Partition endpoints into A and B by putting one of each pair in each, and let C consist of u and all light items. Use the same letters for the three selected counts. Formal moments act as if A=B=5/2 and C=2 for products through degree three. Then E[AB+BC+CA]=65/4 and E[ABC]=25/2. The balanced integer maxima for seven items are 16 and 12. Both are violated. The [Goodarzi projection](https://arxiv.org/pdf/1210.8390#page=3) 4E[ABC] ≤ 3E[AB+BC+CA] is also violated. Thus the weighted example does not separate those controls.

### What changes at total six

Remove the light items, use unit weights and capacity six. The six-item face of the carrier example has the same pair recursion and pseudo-value. Consider three disjoint groups of items whose union has size m. Let A,B,C denote their selected counts, T=A+B+C, P=AB+BC+CA and R=ABC. Put r=min(m,6). Let P_r and R_r be P and R at three nonnegative integer counts summing to r and differing by at most one. For every such grouping the pseudo-point satisfies **the following three unconditioned balanced inequalities**.

    E[P] ≤ P_r,     E[R] ≤ R_r,     P_r E[R] ≤ R_r E[P].

The third is the normalized Goodarzi bound. No claim is made for the complete projection. First suppose m≥6. For every positive singleton, the conditioned degree-two matrix is positive semidefinite. Indeed after conditioning zero or one distinct pair labels to one, the remaining N labels have common formal count r. Their covariance equals

    r(N−r) / [N(N−1)] · (Id − 11ᵀ/N).

Duplicating endpoints and adding constants preserves nonnegativity on squares. Expanding the cyclic sum of A(B−C)² therefore yields 9E[R] ≤ E[TP]. Since the total count is formally six through these moments and all omitted cross terms are nonnegative, E[TP] ≤ 6E[P]. Also 3E[P] ≤ E[T²] ≤ 6E[T] ≤ 36 by the unconditioned square and the same total count. These are the balanced six bounds.

When 3≤m<6 with positive group sizes a,b,c, monotonicity gives E[R] ≤ c E[AB] and its cyclic versions. Hence E[R] ≤ E[P]/(1/a+1/b+1/c). The denominator is smallest at balanced integer sizes by pairwise smoothing. E[P] is at most ab+bc+ca, also largest at balance. An empty group or fewer than three items makes the triple product zero, and P still has the indicated bound by balancing. The matching cut still closes the gap.

**Two asymmetric counterexamples.** Take one endpoint per pair in A, the other in B and just the carrier in C. For any nonnegative integer counts of total at most six,

    5ABC ≤ 6C(A+B),             A(B+C) ≤ A+6.

For C positive, a=A+B≤5. At a=5 the integer product AB is at most six. For a≤4 one has AB≤a²/4≤a. This proves the first inequality, including the trivial C=0 case. For the second use A(B+C)≤A(6−A) and (A−2)(A−3)≥0. Neither inequality requires conditioning. The pseudo-point acts on these products as if A=B=5/2 and C=1, so the violations are 125/4−30=5/4 and 35/4−34/4=1/4. The second already cuts the point using only degrees one and two.

### Relation to earlier constructions

The control followed by a random transition is a standard [stochastic decision diagram recursion](https://johnhooker.tepper.cmu.edu/SDD-CPAIOR2022-proc.pdf#page=4). The static redistribution on a fixed count is a [weak-sum equivalent representation](https://arxiv.org/pdf/1802.00897#page=6). The falling factorial assignment is the knapsack pseudo-expectation in [Potechin, Example 18](https://drops.dagstuhl.de/storage/00lipics/lipics-vol124-itcs2019/LIPIcs.ITCS.2019.61/LIPIcs.ITCS.2019.61.pdf#page=8), with repeated endpoints identified. The claims here concern the specified payment and merge rule, its comparison and its loss.

## Interpretation

Neither count grouping nor coordinated averaging is a general replacement for known integer bounds. The comparison concerns a deterministic objective relaxation on a common exact feasibility graph. Cardinality, exchange costs, conditional covers, the continuous ordered model and matching cuts have different roles. A full external comparison still needs the actual ordered LPs, native formulation and a matched, strengthened control. Exact subset enumeration on a tiny layer can dominate all of these methods. No novelty priority or speed conclusion follows from the examples.
