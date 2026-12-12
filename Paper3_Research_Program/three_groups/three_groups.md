# A sharp threshold for three-group cubic bounds

## The comparison

Partition the support into three groups, each of size at most n. Use A,B,C for the three counts of selected items. Let T=A+B+C, P=AB+BC+CA and R=ABC. Assume T≤k is valid for an integer k≥0. The intended objective R has a unit coefficient on each triple meeting every group. It is a sum of products, evaluated with Boolean reduction. No product of separate expectations is intended.

Consider a normalized linear functional E through degree three. For every bit i and either sign require a nonnegative measure of mass E[x_i] or E[1−x_i] on actual subsets with that sign and T≤k. It integrates every polynomial of degree at most two to the prescribed moment multiplied inside E by the corresponding literal. Measures agree only through these entries. For the fixed-count version require T=k on each such subset. The unconditional comparison is vacuous on an empty support, where the result is immediate. There is no global third-order distribution assumption.

Summing either pair of signed measures gives an unconditional law for all quadratic moments. Restricting one signed measure to another fixed bit gives actual conditional first moments for two fixed bits. Hence all three-bit atoms are nonnegative and the signed capacity products through two bits hold. The comparison includes, on this unit-weight family, both levels of positive capacity inequalities used in the ordered-envelope argument. It is an ideal mathematical comparison. It need not be cheap to implement.

For k=3a+s with s in {−1,1}, a≥2, put

    M=3a²+2as,   I=a²(a+s),   D=2n−5a−s.

The balanced triple (a+s,a,a) gives the integer maxima P=M and R=I whenever each group can accommodate its share. Moving one unit from a larger count to a smaller count differing by at least two proves both upper bounds. In particular EP≤M.

**Fixed-count theorem.** When all groups have size n≥ceil(k/3), the exact maximum of ER on the fixed-count comparison is I+δ*, where

    m=min(n,k),   d=max(0,2m−5a−s),   δ*=2a d / [3(k+3d)].

**At-most theorem.** For groups of size at most 27, under the at-most comparison, ER is always strictly below I+1. This flooring conclusion includes multiples of three and the small capacities treated below. The common group-size threshold 27 is sharp. At size 28 and capacity 28 a feasible functional reaches I+30/29. This is a threshold for the pure objective after flooring, in terms of the largest permitted group, without any assertion about arbitrary group sizes with a given sum.

## Upper certificates

Write r=M−EP≥0, δ=ER−I, and ℓ=E[k−T]≥0. Use cyclic sums over the groups. Each inequality involving a positive factor A follows by summing the conditional quadratic tests for the selected bits of that group. Each factor n−A uses the corresponding negative bits, with extra copies of the unconditional law if needed.

1. The identity Σ A(B−C)²=TP−9R and E[(k−T)P]≥0 give
   9δ≤2a−kr.
2. Put g(z)=[z²+(2a+s−z)²−1]/4. For integer z the correction to z²/4 is nonnegative if z is even, and at least −1/4 otherwise. Thus BC≤g(B+C). Expansion gives

       2Σ A(g(B+C)−BC)
          = (a+s)(M−P)−3(R−I)−(k−T)(P+2a(a+s)).

   Taking expectations gives 3δ≤(a+s)r−2a(a+s)ℓ. Combined with step 1 this gives δ≤a(a+s)/[3(3a+2s)] independently of n.
3. Put F(A)=(A−a)(A−a−s). The adjacent roots give F≥0 at integer points. The identity

       3(R−I) = D(M−P) − Σ (n−A)F(A) − (k−T)H,
       H = Σ A(n−A) + P − aT + a(n−4a−2s)

   gives 3δ≤D r on the fixed-count face. The last term vanishes by the signed measures. If D≤0 the integer maximum follows. Otherwise combining with step 1 gives 2aD/[3(k+3D)] as an upper bound on δ. Step 2 caps this bound at its value for n=k.

For the at-most claim, the first two steps suffice when s=1 and a≤8 or s=−1 and a≤9. For larger a use n=27 throughout step 3, including smaller or unequal groups. Each E[(k−T)A(n−A)]≥0, by a positive and a negative bit or by one positive bit for unused positions. Also E[(k−T)T]≤kℓ by unconditional square positivity. Consequently

    3δ≤D r + Jℓ,   J=a(7a+3s−27)>0.

Eliminate ℓ with step 2 to obtain 3δ≤αr where

    α=(a+s)(81+s−3a)/(9a+5s−27).

If α≤0 we are done. Otherwise δ≤2aα/[3(k+3α)]<1. After clearing the positive denominator, strictness reduces respectively to

* 6u³+58u²−38u+6>0 for u=a−9≥0, s=1.
* 6u³+68u²+152u+96>0 for u=a−10≥0, s=−1.

The first holds at zero and at every positive integer. No count equality or branch split was imposed here.

If k=3a, step 1 in its original form 9ER≤k EP and EP≤3a² already give ER≤a³. For k≤2, every triple is absent in each relevant positive-anchor measure. For k=4, BC≤z(z+1)/6 for z=B+C=0,1,2,3 after fixing a positive bit in A. Sum to get 18ER≤E[TP+3R+2P]≤6EP+3ER. As EP≤5, ER≤2. This closes the small cases.

## Attainment at fixed count

If d=0 use an integer solution. If n>k, use a witness on k positions per group, append zero bits and use the unconditional quadratic law when an appended bit is absent. We can thus assume n≤k, D>0. Put

    r=2a/(k+3D),    δ=Dr/3,    q=δ+ar.

Define symmetric moments by a signed mixture of the following deviations from (a,a,a). For each row permute the groups uniformly. Conditional on counts, select uniformly and independently inside the three groups.

| Deviations | Signed mass |
|---|---|
| (s,0,0) | 1+(sq−r)/2 |
| (s,s,−s) | −sq |
| (2s,−s,0) | (r+sq)/2 |

The losses in P are 0,1,2 and the losses in R are 0,a+s,2a. This gives EP=M−r and ER=I+δ. For a genuine unconditional quadratic representation take just the first two patterns with masses 1−r,r. Symmetry and T=k reduce these moments to EP. The signed mixture is only a device for specifying common moments.

Fix one particular bit in group A. Its mass is k/(3n). Below all counts include that bit when present. Conditional on counts and the fixed bit, select uniformly as before. Interchange B and C with equal probability.

**Positive sign.** With h=A−a, use

    Pr(h=3)=u=(k−n)r/(2k),
    Pr(h=−s)=v=nr/k−3(3−s)u/2,
    Pr(h=s)=1−u−v.

Always set B=C=(k−A)/2. **Negative sign.** Use h=s with probability p=(n−a−s−2sr)/(3n−k) and h=0 otherwise. For h=0 set (B,C)=(a,a+s). For h=s set B=C=a, except that total probability r/4 is assigned to (a−2,a+2) instead.

Here 0<r<2/3 and 5n≥3k, 4n≥3k since D>0. The value v equals (5n−3k)r/(2k) for s=1 or (4n−3k)r/k for s=−1. Hence 0≤u+v≤r. Put b=n−a. For s=1, p≥r/4 is equivalent to 4(b−1)≥(3b+7)r, which holds for b≥5. The only smaller case is a=2,n=6 with r=2/5, p=1/5. For s=−1, p>1/3. The displayed probabilities also give p≤1 since b≥3. The count bounds hold since n≥a+3 and a≥2. All positive samples have A≥1 and negative samples have A≤n−1.

To verify all moment entries, note that within each conditioned law only the expectations of h, F(A) and P are needed. They determine A and A², then BC via P=A(k−A)+BC. Exchange of B,C and the fixed sum give the remaining quadratic count moments. Uniform selection from free positions converts factorial count moments into individual probabilities. Terms involving the pinned bit reduce by its sign.

The signed mixture demands the following conditional expectations, with columns for the two signs.

| Quantity | Positive | Negative |
|---|---|---|
| h | (sa+1+2r)/k | (sn−sa−1−2r)/(3n−k) |
| F(A) | 2nr/k | 0 |
| P | M−r | M−r |

Indeed, conditioning weights the signed counts by A or n−A. Use EA=k/3, EA²=(k²−2EP)/3, EF(A)=2r/3 and E[AP]=k EP/3. Step 3 at equality gives E[(n−A)F(A)]=0 by symmetry. In the positive construction, 3u−sv+s(1−u−v) and 3(3−s)u+2v give the first two entries. Since B=C one has P=(k−A)(k+3A)/4. The negative construction gives sp, zero and M−4(r/4). This proves the table and attainment.

For a=2, s=1 and n=k=7 the maximum is 49/4 versus 12. For a=9, s=1 and n=k=28 the excess is 30/29. In the other residue class at a=10, s=−1 and n=k=29 the excess is 15/14. These are exact LP comparisons with the specified conditional moment set, without a claim about any solver.

## A stronger comparator and a mixed objective

Let l=floor(k/3), u=ceil(k/3), v=k−l−u for k≥3. The balanced bounds are I=luv and M=lu+v(l+u)=v(3(l+u)−k). Consider a *stronger* comparison with common fourth-order entries. For each cross pair in the second and third groups impose the adjacent-integer inequality (A−l)(A−u)≥0 after fixing both bits positive and multiplying by their mass. Impose the cyclic counterparts. Also require E[(k−T)R]≥0. These rows are implied by exact conditional quadratic laws after fixing two positive bits, or can be explicitly added. Summing gives

    0 ≤ E[Σ BC(A−l)(A−u)]
      = E[(T−3(l+u))R]+lu EP
      ≤ lu EP−(3(l+u)−k)ER.

Thus ER≤(I/M)EP≤I. Only the aggregate cubic row needs to be stored after projection. The bound rules out a strength claim against that augmented control. At k divisible by three use the square with identical roots.

There is a distinction between flooring the pure objective and handling all objectives even on 75 items. Take a=8, s=1, n=k=25. Here I=576, M=208. Denote the within-group pair sum by W=binom(T,2)−P. For 0≤ρ≤I/M the same projected bound implies

    ER+ρ EW ≤ I+ρ(binom(k,2)−M),

because the quadratic law ensures E[binom(T,2)]≤binom(k,2). This is valid for integer solutions and balanced solutions attain equality. Set ρ=2. The integer maximum is 760.

The fixed-count witness above has (EP,ER)=(2700/13,7500/13). Mix it with the uniform choice of one entire group, with weights 299/300 and 1/300 respectively. Mixtures preserve each unnormalized conditional measure. This gives (207,575) and a mixed score of **761**. It satisfies ER≤576, and simple flooring of the mixed objective cannot resolve the discrepancy.

**A cheaper obstruction.** Even this mixed example fails a short sequence of ordinary Chvátal–Gomory cuts on the integer cubic lift. Start with the signed one-bit tests and ER≤576. For i in the first group and j in the second, put z=E[x_i x_j], t=E[x_i x_j C], g_i=E[x_i(B−C)²] and g_j=E[x_j(A−C)²]. The inequalities x_j(C−B)≤(C−B)² and x_i(C−A)≤(C−A)² hold on integer samples. Apply the appropriate one-bit tests, add the double-anchor capacity product, and get 3t≤25z+g_i+g_j. Therefore t−8z−g_i−g_j≤1/3. The left side has integer coefficients on the lift, so its rounded upper bound is zero. In the mixed example all g vanish and 9ER=25EP, so these cuts cannot all hold.

Summing them on all cross pairs gives 3ER−8EP≤50(25EP−9ER), using step 1. In the same first cut round, 9ER≤25EP and ER≤576 yield E[R−P]≤368.64, rounded to 368. If E[R−2P]≥161, then EP≤207. The summed pair cuts imply ER≤(1258/453)EP with 1258/453<25/9, so E[R−2P]<161 for EP>0. At EP=0 the contradiction is immediate. A further rounding gives E[R−2P]≤160, recovering 760 without fourth-order variables. The count of rounds starts after adding the pure cap.

**Dense interpretation.** On three groups of size 25 and T=50 use missing bits, with primed counts and objectives. Then R′+2W′ equals

    25³+6 binom(25,2) − (25²+48)T + 25P − R + 2W.

Thus the nonnegative-coefficient objective binom(T,3)−R+25P+2W has the same gap on this face, up to an additive constant. For its integer optimum with T≤50 one may pad to 50 by monotonicity. The complemented moment witness obeys all signed one-bit tests at T=50. The upper argument on missing bits applies directly on that face. It cannot be inferred from T≤50 alone, which yields T′≥25. This is a constructed unit-weight example.

## Consequence for external tests

The most even partition of 80 items has sizes 27,27,26. For every valid total count cap, the pure product row then follows from the stated single-anchor comparison plus flooring. The mixed row survives a narrower test yet has the stronger obstructions above. The single-anchor tests may be expensive. These facts establish neither automatic enforcement by a solver nor a time improvement. Unequal partitions, nonuniform coefficients, actual weights and the cost of generating the projected rows would require separate tests. These mathematical results do not count as external observations.
