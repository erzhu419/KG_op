# Reconstructing an ordered control for cubic knapsack

This is a model reconstruction and a tiny verification suite. There is no benchmark result here. The input is a nonnegative cubic profit on Boolean items with integer data. Each pair and each triple is stored once, at strictly increasing indices. Prices W are positive. Capacity B permits each singleton. The orchestration requires at least two items. Retain all otherwise eligible items even when some pairs cannot fit.

The source is Forrester and Waddell, [Strengthening a Linear Reformulation of the 0-1 Cubic Knapsack Problem via Variable Reordering](https://digitalcommons.bucknell.edu/fac_journ/1869/), [DOI](https://doi.org/10.1007/s10878-021-00840-z). The models, [Figure 1](https://link.springer.com/article/10.1007/s10878-021-00840-z/figures/1) and Section 4 inform this implementation. The accepted manuscript uses CPLEX. We reconstruct the equations with HiGHS for the order LPs and SCIP for the final MIP. Results obtained here cannot be called a replay of the authors' software or timings.

## What is actually solved

Use one candidate per first index. At every subsequent step J is the remaining set and I the prefix. Minimize over j in J

    [Σ_{p in J except j} (P_jp + Σ_{q in I} D_qjp)] / W_j.

Break ratio ties by original index. The sum first loses the pair with the removed item and all its contributions with the old prefix, then gains that item's contribution with each other remaining item. The update in order_bounds.py maintains this expression using symmetric access to unordered terms.

For each candidate permute every array. Write F(v,r) for a fractional knapsack with prices W on the specified indices and residual budget r, taking zero on an empty set or negative budget. For i<j use

    U_ij = F((D_ijk)_{k>j}, B−W_i−W_j)
    V_i  = F((P_ij+U_ij)_{j>i}, B−W_i).

Zero on an infeasible pair is our boundary convention. The coefficient P_ij remains available in the second fractional problem. With L the least common multiple of the weights, the first denominator divides L and the second divides L². This follows by sorting densities and filling at most one item partially. For integer values, unequal densities are separated by at least 1/max(W)². Scale the outer values by L before using this observation.

Solve the reduced LP in each order. In this description n denotes the last one-based index. Variables v_ij for i<j<n and s_i for i<n are nonnegative. Only the n variables x in [0,1] become binary in the last solve. Take U_in and V_n to be zero.

    maximize Σ_i (C_i+V_i)x_i − Σ_{i<n} s_i
    subject to
        Σ_i W_i x_i ≤ B
        U_ij x_j − Σ_{k>j} D_ijk x_k − v_ij ≤ 0
        V_i x_i − Σ_{j>i} (P_ij+U_ij)x_j + Σ_{i<j<n} v_ij − s_i ≤ 0.

Use the order with the smallest numerical LP objective, keeping the earliest start in an exact numerical tie. An interrupted LP, bad bracket or contradiction of the numerical choice invalidates the full evaluation. There is no fallback to whichever starts happened to finish. The possible starts and certified minimization flag are kept separately. The final integer model uses the selected LP matrix.

**Binary64 assembly.** Each input magnitude and combined coefficient must be strictly below 2^52. Given a nonnegative integer a and a fractional gate q, round q up, then round the sum a+q up to z. Use z−a for the corresponding gate. The two summands of the rounded sum are compared through subtracting the larger one, which is exact by Sterbenz's lemma. Since the spacing at z divides one, the difference z−a is representable exactly. The combined coefficient and gate then agree. Increasing either gate can only increase the projected continuous objective for fixed x. At binary feasible x the exact U,V already suffice, so even the increased gates give the original cubic value after minimizing the slacks. The solver itself still operates in floating point.

## Arithmetic audit of an order

The order LP has fractional optimal value ν. Use X for a feasible fractional vector. Evaluating the unrounded ideal envelope at X gives a lower bound on ν.

    Y_ij = min(U_ij X_j, Σ_{k>j} D_ijk X_k)
    Z_i  = min(V_i X_i, Σ_{j>i} (P_ij X_j+Y_ij))
    lower = C·X + Σ_i Z_i.

This need not be a feasible integer profit. For any α≥0, 0≤γ_i≤1 and 0≤β_ij≤γ_i, take the capacity, inner and outer row multipliers to be α, β and γ, respectively. Set absent multipliers to zero. Subtracting the weighted inequalities from the objective gives nonpositive coefficients on all unbounded slack variables. Maximizing the remaining linear expression on the unit box gives

    r_j = C_j − α W_j + (1−γ_j)V_j
          + Σ_{i<j} [γ_i P_ij + (γ_i−β_ij) U_ij]
          + Σ_{i<h<j} β_ih D_ihj
    upper = α B + Σ_j max(0,r_j).

Thus lower ≤ ν ≤ upper for the ideal LP regardless of the solver's suggested primal vector and multipliers. Use exact fractions from bounds_exact. Round the suggestions to a grid with denominator 2^36, clip to the indicated ranges and remove any excess weight from X in descending weight order, one index at a time. Wide intervals trigger a second check with a power-of-two denominator representing every original binary64 suggestion exactly. Intersect the two intervals. Integer dot products revert to arbitrary precision if necessary. Reject intervals wider than one part in a million of max(1,upper), and reported values outside the bracket by more than that tolerance. The tolerance never enters an arithmetic upper bound.

To certify the numerical minimizer, require its upper endpoint to be at most every competing lower endpoint. Otherwise the selected order can remain numerically plausible with overlapping intervals. A rigorous integer upper bound is the floor of the smallest upper endpoint across all starts. The bound and the nominal order can come from different starts. The checkpoint callback receives all primal and dual suggestions used for the arithmetic replay. When run on external data these events belong in the server-side log.

**Example.** On the three-item CKP₂ example from p. 11 in its displayed order, the strong bounds give U₁₂=63/5 and V=(2077/25,19,0). The feasible X=(1,4/5,1) attains 3202/25. The multipliers α=1113/800, β=0, γ=(1/4,0,0) give the same upper endpoint. Hence the strong LP value is 128.08. The example's 176.7 cannot be used as a target for these equations.

## Warm start and accounting

Start with every item, removing the lowest current marginal profit per weight until feasible. Ties use the lowest original index. Recalculate gains, applying the best strictly improving feasible addition or one-out, one-in swap until none remains. For swap i in, j out, subtract their pair term and every triple containing both with its third item currently selected from the difference of their marginals. Equal gains prefer the lexicographically smaller (incoming,) or (incoming,outgoing) tuple. Build and check a full lifted MIP start. A rejected start invalidates the run.

The caller owns a hard single-thread process budget including imports, input loading, the warm heuristic, every order, matrix construction, LP selection and audits, presolve, solving, callbacks and final original-coordinate integer rescoring. The API receives one absolute process CPU deadline. Its soft limit for the final optimization leaves 0.25 CPU seconds by default for final checks. This is inside the budget, and the interaction with actual solver shutdown still needs a process guard. An internal wall limit on each HiGHS call is capped by the remaining CPU allowance. An early stop is possible. A returned SCIP time limit is identified separately and leaves mip_finished false. Errors, timeouts, invalid values and missing events must be preserved. Never classify a truncated order list as a successful control.

Original bits are checked for weight and rescored using Python integers. The numerical MIP objective must agree within a quarter unit. An optimal status must have a consistent finite numerical dual. These checks do not prove optimality. The independent flag arithmetic_closure requires equality between an actual integer score and the arithmetic integer upper bound.

## Recheck

Use Python with NumPy, SciPy, highspy 1.15.1 and PySCIPOpt 6.2.1. From this directory, run `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -m unittest discover`. The fixtures exercise one through six items in preprocessing and warm starts and two through four items in the integrated solves. No data, timings on public instances, speed conclusion or permission for new runs is included.
