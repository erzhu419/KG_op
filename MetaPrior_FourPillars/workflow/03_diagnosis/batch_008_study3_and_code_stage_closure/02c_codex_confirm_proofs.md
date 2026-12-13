# Round 8 Part A — Independent confirmation audit

**All 12 original reproducers pass. Nine P0 numerical defects remain under additional independent testing.**

Audited commit `92410a71f594647be72bc62bdd25d703ef2e1ec1` against `02a_codex_audit_proofs.md`. The audited files match the requested commit exactly. No files were modified.

| Audit area | Result |
|---|---|
| Original eight P0 reproducers | PASS 8/8 |
| Original three P1 findings | PASS 3/3 |
| Original P2 finding | PASS 1/1 |
| Mathematical proofs and published witnesses | PASS |
| Frozen digests | PASS 2/2 |
| Requested pytest suite | PASS 132/132 |
| Additional numerical regression testing | **FAIL — 9 P0** |

## 1. Original findings

I executed every specified reproducer independently in Python, using high-precision mathematical references and exact rational arithmetic.

| Finding | Reproducer | Actual result | Status |
|---|---|---|---|
| P0-01 | `b=355., B_t=2, L=2` | `e=R_A_ub=4.259308012845735e-155` | PASS |
| P0-02 | `b=1e-9, B_t=10**18` | `e=0.2397500610934767`, `s_ub=0.2561835336111089` | PASS |
| P0-03 | `b=1e-20` | `s_ub=1.4958338707378135e-20`, `s_lb=-1.1778219454628454e-22` | PASS |
| P0-04 | `b=1e-16, B_t=2, L=2` | `genie_lb=R_A_ub=0.49999999999999994` | PASS |
| P0-05 | `b=5e-324` | `cvar_gap_delta=1e-323` | PASS |
| P0-06 | `b=1e-8, B_s=2*10**18, r_s=2, M=1, H=10**18` | `per_task=0.00012788597351210077` | PASS |
| P0-07 | `M=151, H=1` | `cube_map_ub=1.43e-322`, correctly rounded | PASS |
| P0-08 | `budgets=(10**155,), depths=(2,)` | Exact Gaussian fraction verified, float `0.25` | PASS |
| P1-01 | `(1,0,1,0,3,0,0,0,0)` | Raises `ValueError` | PASS |
| P1-02 | Complex infinity and zero-dimensional NumPy infinity | Both rejected by both public functions | PASS |
| P1-03 | Regression tests and finite cube coupling | Independent references and enumeration present | PASS |
| P2-01 | Explicit \(a_0(L)\) definition | Correctly defined and reused | PASS |

The positive rational amplitude `Fraction(1,10**400)` is also correctly rejected after floating-point conversion.

## 2. Remaining P0 defects

All nine occur in [theory_ext.py](src/metaprior_mmlib/theory_ext.py). I applied the original audit's severity convention covering genuine numerical errors on accepted extreme inputs.

### P0-R1 — Archive calculation falsely certifies acquisition

**Lines 596–603, 609–614, 634–637.**

```python
theorem3_acquisition_bounds(
    b=.2914693464019803,
    B_s=328, M=10**17, H=math.inf
)
```

| Quantity | Returned | Independent reference |
|---|---:|---:|
| `Pe_ub` | 3.39394702147766e-37 | 1 |
| `R_A_ub` | 0.13509382296175404 | 0.4971267230154469 |
| `rho_sufficient_menu` | 0.3429928767661647 | Infinity |
| `rho_sufficient_cube` | 0.3779547740687315 | Infinity |

The high-precision per-task log factor is **positive**, approximately `1.422827496752443e-16`. Floating-point subtraction reverses its sign before multiplication by \(M\).

The untruncated archive error bound is approximately \(1.919\times10^8\). Consequently equation (7) supplies only the trivial upper bound of one.

**Required fix.** Recompute the log factor at higher precision when cancellation can materially affect the aggregate bound.

### P0-R2 — Large-menu cancellation creates a false strict win

**Lines 606–614, 631–637.**

```python
theorem3_acquisition_bounds(
    K=10**18, D=10**18, L=10**18,
    rho=0, H=math.inf
)
```

| Quantity | Returned | Independent reference |
|---|---:|---:|
| `R_A_ub` | 0.49999999999999994 | 0.4999999999999999991325 |
| `menu_lb` | 0.5 | 0.4999999999999999835 |
| `rho_sufficient_menu` | −1.2813991474388634e-16 | +3.608548542360555e-17 |

The checker incorrectly certifies a strict transfer advantage at zero inheritance. A direct policy can reproduce the archive-independent decision rule in this case.

With the same geometry and `M=1`, the reported `s_lb=0` also loses the representable value `-4.337514774111814e-19`.

**Required fix.** Compute the slope using `(1-Pe_ub)-1/L` and evaluate crossing differences algebraically before rounding the individual risks.

### P0-R3 — Converting inheritance to float erases noninheritance

**Lines 572–582, 613–614.**

```python
theorem3_acquisition_bounds(
    B_t=2000,
    rho=Fraction(10**18-1, 10**18)
)
```

| Quantity | Returned | Independent reference |
|---|---:|---:|
| `R_A_lb` | 4.987064546053875e-36 | 4.921875e-19 |
| `R_A_ub` | 7.903337942945099e-20 | 5.712208794294571e-19 |

The returned upper bound falls below the mathematical lower bound.

The accepted rational inheritance probability rounds to `1.0` before its complement is calculated.

**Required fix.** Preserve `1-rho` before converting the rational input to binary64.

### P0-R4 — Direct comparison underflows before multiplicity

**Lines 505–549, 625–629.**

```python
theorem3_acquisition_bounds(b=745., B_t=2, M=1)
```

Two calls per group give one residual degree of freedom.

- Returned `direct_h1_ub = 0.0`.
- High-precision reference \(128\arctan(e^{-745})/\pi=1.149929138927694\times10^{-322}\).
- Correct binary64 result `1.14e-322`.

The same failure occurs with `M=4749` at the published amplitude `b=.4`, producing zero instead of `2.08e-322`.

**Required fix.** Include the direct multiplicity in the tail calculation before rounding to binary64.

### P0-R5 — Balanced comparison still loses a representable probability

**Lines 533–546.**

```python
theorem3_acquisition_bounds(B_t=18994, L=2)
```

The function returns `e=R_A_ub=0.0`.

Independent high-precision integration gives

\[
F_{9496,9496}(e^{-0.8})
=3.525739992324739\times10^{-324},
\]

which rounds to `5e-324`.

The multiplication by one-half occurs after the incomplete beta evaluation has already rounded into the subnormal range. The existing fallback covers only the other branch.

**Required fix.** Extend the scaled or logarithmic tail calculation to the central-beta branch.

### P0-R6 — Genie probability suffers double rounding

**Lines 618–624.**

```python
theorem3_acquisition_bounds(b=372.5, B_t=2, L=2)
```

- Returned `genie_lb = 0.0`.
- Exact reference \(1/(1+e^{745})=2.822350730471937\times10^{-324}\).
- Correct binary64 result `5e-324`.

The result remains conservative, but the correctly rounded positive lower bound is lost.

**Required fix.** Combine the rationalized expression's factors before the final subnormal rounding.

### P0-R7 — Subnormal inheritance slopes remain inaccurate

**Lines 527–532, 607–609.**

```python
theorem3_acquisition_bounds(b=5e-324)
```

The CVaR gap is repaired. The same input still produces an inaccurate inheritance slope.

| Quantity | Returned | Correct binary64 |
|---|---:|---:|
| `s_ub` | 1e-323 | 5e-324 |

The independent value is approximately `7.390401274172895e-324`, or 1.49583387 minimum-subnormal units.

A second reproducer, `b=1e-323, L=4`, returns `s_lb=-0.0` instead of `-5e-324`.

**Required fix.** Apply the geometry factors to the weak-signal coefficient before multiplying by the subnormal amplitude.

### P0-R8 — Large valid acquisition budgets overflow intermediate conversions

**Lines 602, 618–622, 642–644.**

```python
theorem3_acquisition_bounds(b=1e-155, B_t=10**310)
```

The function raises:

```text
OverflowError: integer division result too large for a float
```

The calculation fails at `sqrt(B_t / 2)`, although the relevant final quantities are representable.

| Quantity | Independent reference |
|---|---:|
| `e` | 0.2397500610934767 |
| `genie_lb` | 0.18636432748833937 |
| `cube_map_ub` | 224.93301403955863 |

Related conversion failures occur at lines 602, 622 and 642 with other accepted integer inputs.

**Required fix.** Scale integer products before conversion or implement explicit, consistent supported-range validation.

### P0-R9 — Exact rational table still depends on an overflowing float diagnostic

**Lines 163, 174, 306–307.**

```python
r = 10**309
exact_rational_lemma4_table(
    budgets=(2*r,), depths=(r,)
)
```

The result is:

```text
OverflowError: int too large to convert to float
```

This is the remaining form of original P0-08. The zero-signal shortcut repairs excessive site counts, while an excessive depth still aborts the exact calculation.

For this valid two-site Gaussian case, equation (14) gives exactly

\[
\mathcal S=\frac{(r-1)^3}{6r^2(r+1)},
\]

which rounds to `0.16666666666666666`.

**Required fix.** Decouple the exact rational calculation from the floating-point diagnostic.

## 3. Mathematical and regression verification

No mathematical regression was identified in [theory_proofs_v1.md](docs/theory_proofs_v1.md).

| Area | Result |
|---|---|
| Sections 2–4 and allocation qualifications | PASS |
| All 30 exact rational scores | PASS |
| Section 5 expected-bias and correction arguments | PASS |
| Section 6 sign and acquisition comparisons | PASS |
| Theorem 3 published numerical witnesses | PASS |
| Section 7.7 two-group coupling | PASS |
| Section 8 mandated precedent URLs | PASS 15/15 |
| Appendix A conditional-design argument | PASS |

The independent rational calculation recovered both winner sequences and both exact Laplace fractions at \(B=128\).

For P1-03, I additionally verified 64 exact weighted coupling distributions across all 256 reduced-cube vertices, including inheritance probabilities \(0,1/3,1/2,1\).

For P2-01, [lines 865–869](docs/theory_proofs_v1.md#L865-L869) correctly define

\[
a_0(L)=e+\left(\frac12-e\right)\frac{L-2}{L},
\]

and [line 894](docs/theory_proofs_v1.md#L894) explicitly uses \(a_0(2)=e\).

**The published Theorem 3 numerical conclusions remain intact.** The nine failures concern additional accepted parameter settings.

The original pre-repair audit examined an uncommitted working tree. The available Git history combines the amendments and repairs in `92c7620e`, so exact attribution of each residual defect to the repair itself is unavailable.

## 4. Requested pytest execution

Executed the exact command twice.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
PYTEST_ADDOPTS=--capture=sys \
pytest -p no:cacheprovider -q tests/test_theory_proofs.py
```

Final result:

```text
132 passed in 3.32s
```

Environment: Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, mpmath 1.3.0.

## 5. Frozen digests and read-only integrity

Both functions were imported from the requested checkout and executed directly before and after verification.

| Function | Actual digest | Result |
|---|---|---|
| `metaprior_var.shards.source_digest()` | `320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972` | PASS |
| `metaprior_mmlib.dev_gate.producer_digest()` | `92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce` | PASS |

Both match **100% verbatim**.

The `src/metaprior_var/` diff against `a550d081` is empty. The SHA-256 hashes of all three audited files remained identical throughout verification.

## Final disposition

All twelve original examples clear their specified checks. The mathematical amendments and frozen producer integrity pass. Numerical clearance remains blocked by the nine independently reproduced defects above, particularly the false acquisition certifications in P0-R1 and P0-R2 and the invalid risk upper bound in P0-R3.

VERDICT: FAIL (P0=9)