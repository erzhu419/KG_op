# Conditional knapsack bounds in ordered cubic linearizations

## Objects and scope

Take nonnegative singleton, pair and triple profits p, C, D. Each unordered term is counted once. Write w for strictly positive weights and b for capacity. Discard individually impossible items. Let F(S;r;v) maximize v·u on the box [0,1]^S with w·u≤r. This is a continuous knapsack, even for integer weights. Index by any chosen permutation, with later variables written to the right. For each i<j put

    Uij = F({k>j}; b−wi−wj; (Dijk)_k)
    Vi  = F({j>i}; b−wi; (Cij+Uij)_j).

Use zero for Uij on an infeasible pair. Put Uin=0. For clarity, a zero bound at an infeasible pair is a convention. The outer continuous knapsack may still allocate fractional weight to its quadratic profit.

Use the following explicit upper envelope E. Its continuous variables are x in the original knapsack box, and nonnegative Yij, Zi. Its maximand is p·x+Σ Zi. Require

    Yij ≤ Uij xj,           Yij ≤ Σ_{k>j} Dijk xk,
    Zi  ≤ Vi xi,            Zi  ≤ Σ_{j>i} (Cij xj + Yij).

An empty sum is zero. Results below refer to exactly these rows. The definitions of the bounds are motivated by equations (18)–(19) in the [Forrester–Waddell manuscript](https://digitalcommons.bucknell.edu/fac_journ/1869/), as read in an earlier source audit. The complete reduced row list on p. 10 and the interpretation of the order score must be checked directly before a timed reproduction. In particular gating Yij only by xi in the first row would be invalid here. With unit weights, capacity 3, order 1234, D123=p4=1 and everything else zero, the wrong version obtains 2 at x=(1,0,1,1), Y12=Z1=1. The integer maximum is 1.

## What is enough to dominate E?

In the full product formulation let z_ij and y_ijk be symmetric variables for distinct pairs and triples. Impose the original continuous capacity, 0≤y_ijk≤z_ij≤xi≤1 for every ordering and

    Σ_{j≠i} wj zij ≤ (b−wi) xi,                            (S)
    Σ_{k∉{i,j}} wk yijk ≤ (b−wi−wj) zij.                  (P)

These are positive-anchor reformulation-linearization (RLT) inequalities. No integrality of the products or lower McCormick inequalities are needed for the following implication.

**Claim.** Every such point extends at identical objective value to E simultaneously for every variable order, with a common x and separate aggregate variables. Thus the strongest ordered E linear programming upper bound is at least the full product upper bound with (S),(P).

For one order let

    Yij=Σ_{k>j} Dijk yijk,       Zi=Σ_{j>i}(Cij zij + Yij).

An infeasible pair has z=0 by (P), also when the sum on its left is empty. Zero mass forces all subordinate products to vanish. At positive pair mass, yijk/zij on the tail is feasible in the inner continuous knapsack by (P) and monotonicity. Therefore Yij≤Uij zij≤Uij xj, and the other Y bound follows from yijk≤xk. Normalize zij by xi at positive xi. This is a feasible vector for the outer knapsack by (S), giving Zi≤Vi xi. The other Z row follows from zij≤xj. Every monomial is represented once. This even allows the two extra bounds Yij≤Uij xi and Yij≤Σ Dijk zjk at the projected point.

All signed pair-capacity multipliers imply (S) by adding the multipliers xi xj and xi(1−xj) for fixed j≠i. The positive-pair row alone has no such implication.

## A strict separation in both directions on one fixed instance

Take ten items of weight 25 and capacity 75. Set all C=10, all D=1 and p=0.

* Without (S), take x=3/10, z=3/20 and y=0 uniformly. Every specified three-bit atom is nonnegative. The masses of each pattern with three, two, one and zero ones are 0, 3/20, 0 and 11/20. Row (P) holds, along with each ordinary positive-pair conditional cover on the remaining items. The objective is 135/2. But (S) would require 9·25·3/20≤50·3/10. This is false. We make no claim that this point satisfies other strengthened controls.
* For every order Uij≤1 and Vi≤22, whence E is at most 66. Conversely set all x=3/10, all Y=0 and Z=(6,6,6,6,6,6,6,6,3,0) in permutation order. The first eight V are at least 20 and the ninth is 10. All recursive rows hold, so E is at least 51. This also gives a feasible common x for all orders.
* With (S) and (P), summing gives Σ z≤Σ x≤3 and 3Σ y≤Σ z. A real three-set attains 31. Hence the full upper bound is exactly 31, strictly better than every E, whereas using only (P) and local products can be strictly worse.

The strict example identifies a required control, without asserting that the full formulation solves faster. Integer residual knapsacks are different. With four items of weight 2, b=7, order 1234 and D123=D124=1, use independent Bernoulli(3/4) product moments. Both positive levels hold. Then Y12=27/32 exceeds the integer inner bound times x2, namely 3/4. This contradicts the same aggregate mapping after integer strengthening, without proving an optimal-value separation.

## Order test and limits

The [publisher's Figure 1](https://link.springer.com/article/10.1007/s10878-021-00840-z/figures/1) considers each first item. With I the ordered prefix and J its complement, the updated score on an item j in J equals

    Gj = Σ_{p∈J−j} (Cjp + Σ_{q∈I} Dqjp).

Moving r from J to I removes Cjr and the previous-prefix terms containing r, then adds Drjp for remaining p. This proves the recurrence. Append an item minimizing Gj/wj. The order tests use exact cross-products and the smallest original item index as a documented tie choice. They do not select the best of the resulting LP scores. The preparatory score, LPs for selecting the final order, primal heuristic, presolve and solver time must all be counted in a timed study. No favorable ordering may be picked using test outcomes.

A comparator which keeps all positive anchors in its full product relaxation need not also enumerate reorderings to prove this particular LP implication. A runtime comparison still requires the actual compact ordered method. No claim of novelty for the implication, strict improvement over lifted covers or integer subproblem bounds, or a standalone computational contribution follows.
