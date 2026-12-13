# Round 8 Part A — Independent audit

**The mathematical amendments pass. The numerical implementation fails eight reproducible edge-case checks.** None of the eight failures changes the published Theorem 3 numerical witnesses.

I audited the working-tree changes against `a550d081348aa40a641a5eb7cf53deb3b7d67baf` and the specified Round 7 ruling. No files were modified.

| Audit area | Result |
|---|---|
| Frozen digests and producer isolation | PASS |
| Sections 2–4 | PASS |
| Section 5, including expected-bias proof | PASS |
| Section 6 | PASS |
| Section 7, Theorem 3 | PASS |
| Section 8, prior-art requirements | PASS |
| Appendix A | PASS |
| Numerical implementation | **FAIL — 8 P0** |
| Existing pytest suite | 110 passed |
| Additional findings | 3 P1, 1 P2 |

## 1. P0 defects requiring correction

All eight occur in [`src/metaprior_mmlib/theory_ext.py`](src/metaprior_mmlib/theory_ext.py). Each was reproduced independently. The severity follows the requested classification of real numerical and implementation errors as P0, including extreme but accepted inputs.

### P0-01 — Premature underflow in the one-degree-of-freedom comparison

**Lines 519–526, 528, 551.**

```python
theorem3_acquisition_bounds(b=355., B_t=2, L=2)
```

| Quantity | Returned | Correct |
|---|---:|---:|
| `e` | 0 | 4.259308012845735e-155 |
| `R_A_ub` | 0 | 4.259308012845735e-155 |
| `genie_lb` | 4.476286225675145e-309 | Positive |

The reported transfer upper bound is below its universal lower bound.

`expit(-710)` underflows before the beta CDF is evaluated. The actual probability is comfortably representable.

**Fix.** For one residual degree of freedom, use the exact tail expression

\[
F_{1,1}(e^{-2b})=\frac2\pi\arctan(e^{-b}).
\]

Apply this to both the transfer and one-use direct comparison paths.

### P0-02 — Comparison probability exceeds one for large degrees of freedom

**Lines 519–526.**

```python
theorem3_acquisition_bounds(b=1e-9, B_t=10**18)
```

Observed with SciPy 1.15.3.

| Quantity | Returned | Independent reference |
|---|---:|---:|
| `e` | 60.13076534161861 | 0.2397500610934767 |
| `s_ub` | −58.69903463315582 | 0.2561835336111089 |
| `R_A_lb` | 60.13076534161861 | 0.2397500610934767 |

The current branch selects the symmetric beta CDF at an enormous shape parameter. Its result violates the probability axioms.

**Fix.** Extend the stable central-region calculation using `0.5 * betaincc(0.5, shape, tanh(b)**2)`. Retain a separate stable tail calculation. Validate the resulting probability range.

### P0-03 — Weak-signal cancellation destroys the inheritance slope

**Lines 524–525, 537–542.**

```python
theorem3_acquisition_bounds(b=1e-20)
```

The function returns `s_ub=0.0` and `s_lb=-0.0`. The independently calculated values are

\[
s_{\rm ub}=1.4958338707378134\times10^{-20},
\qquad
s_{\rm lb}=-1.1778219454628452\times10^{-22}.
\]

The beta calculation retains the comparison advantage, but converting it to `e` and subsequently evaluating `.5-e` destroys it.

**Fix.** Compute and retain the advantage directly,

\[
\tfrac12-e
=\tfrac12 I_{\tanh^2 b}(1/2,k/2),
\]

and use it for `cost`, `s_lb` and `s_ub`. For exceptionally small arguments, preserve the linear term before squaring underflows.

### P0-04 — Genie lower bound rounds above an attainable risk

**Lines 548–549.**

```python
theorem3_acquisition_bounds(b=1e-16, B_t=2, L=2)
```

The function returns

```text
genie_lb = 0.5
R_A_ub   = 0.49999999999999994
```

The exact genie expression is approximately `0.49999999999999995`. The rationalized expression loses precision near affinity one.

This is a one-ulp discrepancy, but it reverses the required inequality.

**Fix.** Near `log_c2=0`, evaluate the direct expression

```python
0.5 * (1 - sqrt(-expm1(log_c2)))
```

Retain the rationalized expression for small affinities.

### P0-05 — Positive CVaR gap silently becomes zero

**Lines 508–510, 529–535.**

```python
theorem3_acquisition_bounds(b=5e-324)
```

The returned `cvar_gap_delta` is zero. The correctly rounded gap is approximately `1e-323`.

The calculation underflows at `b/2`, despite the final product being representable. Positive rational inputs that convert to floating-point zero also bypass the amplitude validation.

**Fix.** Revalidate positivity after conversion. Replace the small-amplitude gap factor with `exp(b/2) * (-expm1(-b))`, or its controlled small-\(b\) expansion.

### P0-06 — Rounded \(A_0\) corrupts the reported archive factor

**Lines 515–517, 569.**

```python
theorem3_acquisition_bounds(
    b=1e-8, B_s=2*10**18, r_s=2,
    M=1, H=10**18
)
```

| Quantity | Returned | Independent reference |
|---|---:|---:|
| `A0` | 1.0 | Rounds to 1 in binary64 |
| `per_task` | 34.31657511631762 | 0.000127885973512101 |
| `Pe_ub` | 0.016241518636036796 | 0.016241518636036829 |

The returned archive factor contradicts the error bound calculated by the same function.

**Fix.** Compute the per-task factor from its log directly.

```python
log_per_task = log(KT) - n * _information(_rate(b) * (r_s - 1))
per_task = exp(log_per_task)
```

This also avoids premature underflow of `A0**n` before multiplication by `KT`.

### P0-07 — Cube MAP upper bound underflows before multiplication

**Line 566.**

```python
theorem3_acquisition_bounds(M=151, H=1)
```

Here \(C=38{,}688\) with the published amplitude \(b=0.4\).

The function returns `cube_map_ub=0.0`. Independent high-precision evaluation of (33) gives

\[
1.4189885279910688\times10^{-322},
\]

which is representable in binary64.

The exponential underflows before multiplication by 254.

**Fix.** Include the multiplicity inside the exponential.

```python
exp(-rate*C_H) + exp(log(2*(D-1)) - _information(rate)*C_H)
```

Expose the logarithmic bound as well if probabilities outside floating-point range must be supported.

### P0-08 — Exact rational table depends on an overflowing floating-point check

**Lines 288–289, through line 180.**

```python
exact_rational_lemma4_table(
    budgets=(10**155,), depths=(2,)
)
```

This raises `OverflowError: integer division result too large for a float`.

The exact normalized Gaussian score is finite and rounds to `0.25`. The failure occurs because the ancillary floating-point calculation forms \(n(n-1)/2\) even though its signal argument is zero.

**Fix.** Separate rational evaluation from the floating-point diagnostic. The diagnostic can evaluate the normalized expression directly without constructing the unnormalized SNR. Alternatively, short-circuit the zero-signal SNR before forming the overflowing factor.

## 2. P1 and P2 findings

| ID | Location | Finding and required improvement |
|---|---|---|
| P1-01 | `theory_ext.py:217–248` | Impossible moment sequences can silently produce impossible kurtoses. `(1,0,1,0,3,0,0,0,0)` at `r=3` returns excess kurtosis \(-7/3<-2\). Document moment feasibility as an unchecked precondition or reject inconsistent moments using exact necessary moment inequalities. |
| P1-02 | `theory_ext.py:478–483, 512` | Testing `H == inf` before scalar-type validation accepts `complex(inf,0)` and zero-dimensional arrays containing infinity. Validate the horizon as an integer or positive real infinity first. |
| P1-03 | `tests/test_theory_proofs.py:262–295, 711–751, 764–771` | Some checks reproduce implementation identities or establish only partial properties. The weak-signal test explicitly accepts the erased slope. The two-group test checks orientations without exercising the cube-probe simulation. Add independent reference values, extreme-input regressions and a finite coupling enumeration. |
| P2-01 | `docs/theory_proofs_v1.md:865–890` | \(a_0\) is introduced for \(L=128\) and reused at \(L=2\). Define \(a_0(L)=e+(1/2-e)(L-2)/L\) once to make the change of geometry explicit. |

## 3. Frozen digests and scope isolation — PASS

The requested `git diff a550d081 -- src/metaprior_var/` produced **zero bytes**. No untracked files were found in that package.

Both digest functions were imported from this checkout and executed directly.

| Function | Actual digest |
|---|---|
| `metaprior_var.shards.source_digest()` | `320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972` |
| `metaprior_mmlib.dev_gate.producer_digest()` | `92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce` |

Both match verbatim.

The surrounding working tree contains additional workflow and Study 3 changes. They were outside this Part A audit. The frozen producer packages remain isolated.

The three audited files had identical SHA-256 hashes before and after verification.

## 4. Sections 2–4 — PASS

The required amendments are present in [`docs/theory_proofs_v1.md`](docs/theory_proofs_v1.md).

| Requirement | Lines | Result |
|---|---:|---|
| Equal-depth experiment, support and polarity laws | 28–43 | PASS |
| Restricted invariant observation qualification | 43 | PASS |
| Weak signal first, budget second | 54–56 | PASS |
| Integer-grid qualification | 149–151 | PASS |
| Main-text balanced-column counterexample | 54, 155–164 | PASS |
| Theorem 1C “averaged over random designs” | 168 | PASS |
| Common-overlap sharpness qualification | 234–243 | PASS |
| Finite MAP and CVaR limitations | 291 | PASS |
| Lemma 4 true-column-only criterion | 336 | PASS |
| Exact rational verification | 367–382 | PASS |

Independent optimization also reproduces the two Theorem 1C roots.

| \(b\) | Continuous optimum | Integer optimum |
|---:|---:|---:|
| 0.25 | 16.16665508487767 | 16 |
| 0.40 | 10.25660093348208 | 10 |

### Independent rational calculation

I recomputed the sample-variance moments by expanding the quadratic form \(W^\top PW/(r-1)\) and enumerating index-coincidence partitions through degree eight. This gives an independent calculation of the moments used by the repository's polynomial convolution.

**All 30 rational scores matched exactly.**

| Replicate law | \(B=64\) | \(B=128\) | \(B=256\) |
|---|---:|---:|---:|
| Gaussian | 8 | 8 | 16 |
| Standardized Laplace | 4 | 8 | 8 |

At \(B=128\), the independent Laplace results are exactly

\[
\mathcal S(4)=\frac{1613742975}{2379481984},
\qquad
\mathcal S(8)=\frac{1642412625}{2419153808}.
\]

The reported six-decimal scores and their ordering are correct.

## 5. Section 5 — PASS

### Uniform integrability and expected bias

Lines 525–553 withstand the requested step-by-step check.

| Proof step | Finding |
|---|---|
| Flat-root lower bound | Averaging \(\log(w_i/a)\) cancels \(t(a-\bar w)\). Jensen gives \(\overline{\log Q}\le c_m^0\). |
| Flat-root upper bound | \(w_i\le aQ_i e^{-c_m^0+ta}\) gives \(c_m^0\le ta+\log\bar Q\). |
| Uniform integrability | Both positive and negative parts admit uniform second-moment bounds. |
| Penalized sandwich | The score is decreasing and has opposite weak signs at the flat root and penalty center. |
| Inverse curvature | \(J_m\ge S/(1+tS)\) gives \(J_m^{-1}\le t+1/S\). |
| Fitted total | Monotonicity gives \(S\ge\min\{ma,S_m(c_p)\}\). |
| AM–GM | The reciprocal bound using the first \(\ell\) observations is correct. |
| Lambert-W bound | \(W(x)\ge\min(x/e,1)\) holds on the entire positive half-line. |
| Negative moments | \(\ell>1/a\) gives \(ER^{-1/\ell}<\infty\). Independence makes the product integrable. |
| Both update terms | The first is at most \(t/2\), the second at most \(1/(2J_m)\). |

The common integrable dominating variable is indeed

\[
t+\frac1{2\ell a}
+\frac1{2\ell}\prod_{i=1}^{\ell}w_i(c_p)^{-1/\ell}.
\]

The argument establishes convergence in mean. The order of the site limit and the small-\(t\) expansion is correct. I also verified the Schur complement, Lambert-W remainder, and cubic cancellation in (21)–(23).

### Non-Gaussian second-order example

At line 599, writing \(W=SU\), the independent scale mixture gives

\[
EW^2=1,\quad EW^4=3,\quad EW^6=81/7.
\]

For \(r=2\),

\[
ER^3=\frac{2EW^6+30\kappa}{8}
=\frac{99}{7},
\]

compared with 15 under Gaussian replication. The resulting difference in the corrected second-order coefficient is \(-9/28\). The counterexample is valid.

### Decision claims

The \(\alpha=0\) infimum qualification at line 620 is correct, including nonattainment for losses unbounded below.

The independently calculated two-world minimax solution is

\[
p^\star=0.0297716607974481864,
\qquad
R^\star=0.0970228339202551814.
\]

The stated lower bound `0.09702283` is valid. `two_world_minimax_regret()` returns the correct solution.

## 6. Section 6 — PASS

- **Lines 647–671.** The adaptive path-affinity argument correctly distinguishes raw batches from histories restricted to variance contrasts. Cauchy–Schwarz gives the stated equal-prior sign lower bound.
- **Lines 673–680.** The full-dictionary residual is exactly \(b^2(q_{\rm pair}-\|v_S\|^2/\|v\|^2)\) for nonzero \(v\). The zero-direction case is handled separately.
- **Lines 688–694.** Both competitors are explicitly prohibited from sharing target histories. The direction \(D_K(C)\le R_{\rm race}(C)\) and its asymmetric implications are correct.
- **Lines 696–745.** The common budget, ex ante remainder, strict versus weak crossing thresholds, unattained frontier, Gaussian location example and delayed-access pricing all hold.

## 7. Theorem 3 — PASS

I independently evaluated the numerical witnesses at 90-digit precision. The F probabilities were also evaluated through a hyperbolic-secant integral, independently of the implementation's beta-CDF path.

### Numerical ledger

| Quantity | Independent result | Result |
|---|---:|---|
| \(T\) | 112 | PASS |
| \(A_0\) | 0.880608352245502159 | PASS |
| \(K_T\) | 21.4536825402608106 | PASS |
| \(K_T A_0^{32}\) | 0.366903165246110219 | PASS |
| \(127(K_T A_0^{32})^{48}\) | \(1.59321256945099\times10^{-19}\) | PASS |
| Comparison error \(e\) | 0.06624852258881858 | PASS |
| Genie lower bound (30) | 0.02107849235964062 | PASS |
| \(64F_{95,95}(e^{-0.8})\) | 0.003960497781337214 | PASS |
| Menu LB, \(H=256,C=80\) | 0.18359375 | PASS |
| Menu LB, \(H=156,C=110\) | 0.06640625 | PASS |
| Cube Fano LB, \(H=256,C=80\) | 0.09881256208252265 | PASS |
| Cube Fano LB, \(H=220,C=87\) | 0.06995866126474338 | PASS |
| Cube MAP UB, \(H=26,C=504\) | 0.01515989222707827 | PASS |
| Menu inheritance cutoff | 0.7251701578517119 | PASS |
| Cube inheritance cutoff | 0.9237329882841700 | PASS |
| Delayed four-use net lower bound | 0.2193809096447257 | PASS |
| \(M=12\) archive error UB | 0.0007558249460471151 | PASS |
| \(M=12\) transfer risk UB | 0.06657378135703537 | PASS |

The conservative rounded \(M=12\) archive error of `0.000756` also gives transfer risk below `0.066574`.

### Proof verification

**Equation (29), lines 780–799.** The three mutually exclusive cases have the correct probabilities and conditional losses. The event of missing both groups is independent of the target sign. Independent enumeration of grouped risks confirmed the expression.

**Equation (30), lines 803–822.** Revealing the support leaves a fresh sign decision. The adaptive affinity exponent is 16, and the squared affinity exponent is 32. The direct rule uses 12,288 of its 12,320 calls. Its fair-sign union-bound multiplier is correctly \((127+1)/2=64\).

**Equation (31), lines 826–831.** The all-high auxiliary path is independent of the hidden group. Including the final guess yields the necessary \(C+1\) term.

**Equation (32), lines 835–853.** The conditional entropy argument is sound. Under exponential tilting, \(Z^2=b^2\) bounds the tilted variance by \(b^2\), hence

\[
I(J';Y_t\mid\mathcal H_{t-1},X_t)
\le\frac12(\log Ee^Z-EZ)
\le\frac{b^2}{4}.
\]

The independent action kernel contributes zero conditional mutual information. The chain rule, Fano argument, grouped-menu extension and restoration of the positive-sign probability are correct.

**Equation (33), lines 855–861.** There is one opposite-sign rival and 254 different-support signed rivals. The affinity multiplication and MAP union bound are valid.

Consequently both strict-crossing brackets are established:

\[
2\le H^\star_{\rm menu}\le156,\qquad
27\le H^\star_{\rm cube}\le220.
\]

### Matched \(L=2\) falsifier

Lines 884–890 are correct, including the unrestricted-probe argument.

The fresh fair polarity makes \(U=\sigma\chi_{J'}(x_1)\) independent of the archive and target support jointly. The synthetic support must be drawn jointly with the synthetic archive, as the manuscript specifies. Mapping each requested probe according to the product of its synthetic character and the first-group character reproduces the correct conditional response kernel with exactly one real call.

I checked 2,048 finite probe/support/orientation combinations in a reduced disjoint-pair construction. All matched.

The resulting optimal incremental information value at equal online capacity is exactly zero.

## 8. Prior-art matrix — PASS

All **15 explicitly specified URLs** in ruling §14 occur verbatim in Section 8. The retained precedent families and added economics row are present.

I also checked bibliographic identities against public source records, including [Chow's scaled Dirichlet equations](https://arxiv.org/pdf/2201.11013#page=5), [Lee and Nelder](https://academic.oup.com/jrsssb/article/58/4/619/7027935), [Ning, Hui and Welsh](https://www3.stat.sinica.edu.tw/statistica/fp/SS-2023-0343.html), [Keslin et al.](https://doi.org/10.1287/opre.2023.0378), [Yang et al.](https://proceedings.mlr.press/v286/yang25b.html) and [the ISPOR value-of-information report](https://www.sciencedirect.com/science/article/pii/S109830152030036X).

Several publisher URLs could not be opened directly through the browsing interface. Their bibliographic identities were cross-checked through indexed publisher or repository records. No missing mandated precedent was found.

The profiling argument at lines 896–900 is correct. Maximization gives

\[
\widehat\lambda_\epsilon
=\frac1n\sum_i y_i e^{-\epsilon bv_i}.
\]

Substitution recovers the invariant likelihood up to common factors. Distinct component maximizers give strict inequality between the profile of the mixture and the average of the component maxima.

## 9. Appendix A — PASS

The conditional-design proof at lines 920–969 is rigorous under its stated fixed-\(b,r,M,D\) assumptions.

### Lower bound

The finite intersection of strong-law events correctly handles every task, competing support pair and sign orientation.

Revealing the **same actual sign** under the two support hypotheses is valid because the sign law is common. At a mismatch, the two Gamma rates are \(ae^{-b}\) and \(ae^b\). Multiplying the density roots and normalizing gives

\[
Y\sim\operatorname{Gamma}(a,a\cosh b).
\]

The log ratio and moments are exactly

\[
\ell=\pm2a(Y\sinh b-b),
\]

\[
E_Q\ell=\pm2a(\tanh b-b),\qquad
\operatorname{Var}_Q\ell=4a\tanh^2 b.
\]

Independent numerical integration confirmed these identities, including \(a=1/2\).

The mismatch-orientation imbalance is \(o(n)\), so

\[
E_QL=o(n),\qquad
\operatorname{Var}_Q L=O(n),\qquad
E_Q|L|=o(n).
\]

Jensen's inequality therefore costs only a subexponential factor in the overlap lower bound. The ordering inequality and finite averaging over revealed signs preserve the exponent.

### Upper bound

The fixed-sign product affinity at lines 946–951 has the correct scale-shift argument. The limiting function is

\[
f(z)=-\frac a2\log\cosh(z/2)
-\frac a4\log\cosh(z/2+b)
-\frac a4\log\cosh(z/2-b).
\]

Uniform convergence follows from the four empirical frequencies multiplying bounded continuous functions on the stated compact interval. Strict concavity and symmetry give the unique maximum

\[
f(0)=-\frac a2\log\cosh b.
\]

The conditional scale integral uses the correct interval, conditional Gamma rates and factor \(e^{1/8}(1+2b\sqrt T)\). I independently integrated the fixed-design identity for \(r=2,4,9\), obtaining maximum discrepancies below \(4\times10^{-16}\).

The scale, mixture and union factors contribute \(o(n)\) in log units. Both bounds consequently establish

\[
\boxed{\lim_{n\to\infty}
\frac{-\log P_e(X)}{Mnr}
=\frac{r-1}{4r}\log\cosh b}
\quad\text{almost surely}.
\]

The final rare-design argument and the exclusion of growing-depth optimization are also correct.

## 10. Test execution and disposition

The sandbox had no writable temporary directory for pytest's default file-descriptor capture. I used in-memory capture while retaining the requested test selection and disabling bytecode and pytest cache writes.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
PYTEST_ADDOPTS=--capture=sys \
pytest -p no:cacheprovider -q tests/test_theory_proofs.py
```

```text
110 passed in 3.21s
```

The file contains 45 test functions, compared with 30 at the baseline. I additionally exercised 17,820 acquisition parameter combinations, invalid arguments, rational moment inputs, independent mathematical references and reduced-model enumerations.

The existing tests provide substantial coverage, particularly the asymmetric exact moment enumeration and independent F-CDF comparisons. They miss the eight numerical failures above.

**Required disposition:** retain the mathematical amendments, correct P0-01 through P0-08, and add corresponding regression cases to `tests/test_theory_proofs.py:399–412, 669–781`. For representable tiny probabilities, use relative comparisons with `abs=0` so that zero cannot pass accidentally. Recheck both frozen digests after correction.

**VERDICT: FAIL (P0=8)**