# Round 6 independent audit — Paper 4

**Deployment decision — HOLD `node001–node006`.** I identified five P0 findings affecting menu construction, estimator fidelity, unconditional budget isolation, wall-time fairness and joint-gate validity.

Audited commit `980efed9df56c6efdad402f01839fd77184152e0`. The audit remained read-only. No repository files were changed.

## 1. Track A Mathematical & Proof Audit Findings

**No P0 mathematical error identified in Sections 1–6.** The principal derivations withstand independent scrutiny, subject to the qualifications below.

| Result | Finding |
|---|---|
| Theorem 1 | Correct \(b^4/8\) coefficient, known-scale moment calculation, derivative envelope and localization. |
| Theorem 1B | Correct scaled-Dirichlet likelihood, polynomial reduction, uniform remainder and \(\sqrt{2B/3}\) optimum. |
| Theorem 1C | Correct affinity bounds, sign-mixture factor two, \(e^{1/8}\) constant, all-pairs lower multiplier \((D-1)/D\), uniform exponent and integer qualifications. |
| Lemma 4 | Correct \(A_n,D_n,V,\gamma\) calculations, positivity bound, effective task count and kurtosis-dependent optimum. |
| Proposition 1 | Correct strict negative joint-mode shift, Lambert-W remainder, Hessian correction and cubic residual \((a+1)t^3/6\). |
| Non-Gaussian extension | Correct corrected slope \(-(r-1)(\kappa-3)/(2r)\) and covariance \(\mu_3/r\). |
| Decision boundaries | Location cancellation and tail reversal are correct. Independent reproduction gives \(101\) versus \(104.2588989435\). |
| Theorem 2 | Adaptive affinity factorization, degrees of freedom and rank-one floor are correct under the specified observation experiment. |
| Proposition 2 | Common-budget horizons, equality boundaries and delayed-menu pricing are correct. The leftover-call extension needs an additional allocation assumption. |

The \(n=1,r=2,b=0\), discrete \(R=0\), aliasing and tie cases are substantially covered. Section 5 explicitly requires strictly positive \(R\). Its conclusions cannot automatically be extended to discrete zero-variance batches.

**Numerical verification is imperfect.** `theory_ext.py` reproduces the principal formulas, but I reproduced an incorrect adjacent-integer optimum near a tie and a severely inaccurate small-\(t\) population root. Details appear in the ledger.

### Prior-art matrix

The ten rows are materially accurate at the level of the cited claims. I found no unsupported priority claim. The distinctions involving [Breslow and Lin](https://academic.oup.com/biomet/article-abstract/82/1/81/255361), [Katsevich](https://arxiv.org/abs/2306.07262), [Chow](https://arxiv.org/pdf/2201.11013#page=5), [Wang and Chen](https://www.informs-sim.org/wsc16papers/029.pdf), [Binois et al.](https://arxiv.org/abs/1710.03206), [Hong et al.](https://link.springer.com/article/10.1007/s42524-021-0152-6), [Goh and Hall](https://doi.org/10.1287/mnsc.1120.1653), [Bertsimas et al.](https://dspace.mit.edu/entities/publication/f9fcc1eb-1296-45e0-a2d9-99a4ee47880e), [Peng and Chen](https://www.sciencedirect.com/science/article/abs/pii/S0926580526001986) and [two-step ES regression](https://academic.oup.com/jrsssb/article/85/4/1223/7198207) are defensible.

Several checks relied on publisher abstracts or indexed records. The matrix is incomplete relative to the decision memo's closest-neighbor literature.

## 2. Track B Engineering, Leakage, Fairness & Physics Audit Findings

### Manifest and frozen producer

| Check | Independently verified result |
|---|---|
| Manifest SHA-256 | Matches pinned `3772db37…466a0ffe` |
| Raw template SHA-256 and sizes | **540/540 match** |
| Dev / confirmation templates | 150 / 390 |
| Dev / confirmation classes | 30 / 78 |
| Dev / confirmation DAG components | 8 / 25 |
| Cross-split filenames and file hashes | 0 |
| Cross-split resource tables | 0 |
| Cross-split exact DAGs | 0 |
| Cross-split directed degree signatures | 0, including after dummy removal |
| Original proposed split DAG collisions | 26 reproduced |
| Confirmation CLI refusals | **390/390** |
| Forbidden project imports | 0 |
| Frozen producer staged and unstaged diff | Empty |

The independently recomputed directed degree signatures establish cross-split nonisomorphism. Confirmation access was limited to structural and byte-integrity verification. No confirmation outcomes were generated.

The original release ZIP files were unavailable for independent archive-level rehashing.

**Frozen source digest matches exactly.**

```text
320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972
```

### Scheduler and feasible pool

- All 150 development templates parsed successfully.
- **20,400 exact C/Python makespan comparisons passed**, using the existing source-keyed shared library. Coverage included nominal, common-shock, independent-shock and tie cases.
- Priority ordering, simultaneous releases, nonpreemption, nonanticipativity, exposure weights, variance compensation, jump factor and all source/target regimes agree with the specification.
- No reachable buffer overflow or uninitialized-array defect was identified for validated benchmark inputs.
- The shared-library build uses locking and atomic publication. Actual 64-worker NFS contention remains untested.
- `J1001_1.mm` reproduced 2,048 feasible assignments, total-duration optimum 533, critical-path optimum 28, 64 menu actions and \(D_i=33\).

**The pool generator nevertheless fails on other development instances.** The duplicated-objective handling changes actual menus, as demonstrated below.

### Transfer, controls and evaluation

Helmert products, pool whitening, relative eigenvalue cutoff, generalized diagonal subtraction, group counts, MAD scaling, four EM updates, cold-block normalization, primary odds, intercept variance, cold floor and evidence-before-skew ordering check out.

The signed screening reduction and `DiagRE_Gamma_Skew` definition do not preserve their frozen counterparts.

| Policy | Paid-call arithmetic |
|---|---:|
| Transfer and balanced design | \(12B_s+(3584-12B_s)+512=4096\) |
| Full-budget cold, quantile and direct ES | \(3584+512=4096\) |
| Direct SAA | \(64\times64=4096\) |
| Direct adaptive race | \(64\times32+8\times256=4096\) |
| Incremental cold | \(4096-12B_s\) |
| Nominal and precedence | 0 |

The direct adaptive race uses fresh Stage 2 observations exclusively. I reproduced 288 distinct scenario vectors across its two stages. Finalist and truth namespaces are separate.

Four-fold site grouping and mean/variance refitting are correct **conditional on fixed penalties**. The global tuning mechanism introduces a separate dependency described in P0-03.

The swapped split-panel CVaR calculation, fractional tail boundary, identical-choice zero, \(D_i\) normalization, class averaging, component averaging, Holm arithmetic and 17 margin definitions are correct.

The 78-class noncentral-\(t\) calculations reproduce **0.284045** for marginal 80% power and **0.446635** for the sufficient joint-power target. Their independence assumption remains scientifically consequential.

The reuse budgets are correct. At \(B_s=64,H=64\), the direct race spends 3,336 of 3,340 available calls because only complete rounds are retained.

### Test execution

The requested pytest command was run with capture, bytecode and pytest cache writes disabled.

```text
64 passed, 1 warning, 6 errors in 8.30s
Wall time 12.025s
```

All six errors arose during `tmp_path` setup because the strict sandbox provides no writable temporary directory. The warning concerned Python scheduler fallback.

- Standalone Track A suite — **54 passed in 4.93s**.
- Additional read-only checks exercised the cached C library, pool, whitening, mixture, RNG prefixes and an in-memory smoke study successfully.
- Full filesystem-dependent test cleanliness and concurrent compilation remain unverified.

## 3. Prioritized Issue Ledger

Paths below are relative to `src/metaprior_mmlib/` unless otherwise specified.

### P0 — Deployment blockers

| ID | Exact location | Impact and concrete fix |
|---|---|---|
| **P0-01** | `feasible_pool.py:124–146` | **Duplicate optima skip the intended objective.** On `J10011_1.mm`, objectives 0 and 1 both select all zeros. The next emitted assignment has CP 40. The lexicographically next feasible assignment has CP 28 and nominal 38, inside the actual menu cutoff of 51. It is missing from the full pool. At least 19 dev templates admit this common-optimum situation. Re-solve the same indexed objective under exclusion cuts, including the 401-variable CP model. Invalidate existing pools. |
| **P0-02** | `categorical_transfer.py:222–236` | **Signed screening loses polarity cancellation.** The implementation averages taskwise RMS correlations. The frozen screen averages signed correlations first. A reproduced four-site example with correlations \((+.2,.1)\) and \((-.2,.1)\), both energies negative, selects the cancelling feature with approximately zero activity. Compute group RMS from the across-task signed average, then apply MAD scaling. |
| **P0-03** | `dev_gate.py:145–181,202–215,257–263` | **Unconditional dev budget isolation fails.** Tuning reuses the identical target realization. At \(B_s=256,r_t=4\), the penalty selection includes the 512 paid fit paths and 3,072 additional target paths, including held-out-fold information. The global lock is truth-free, but development comparisons depend on these extra observations. Use independent tuning streams or outer held-out components. Account for tuning separately. |
| **P0-04** | `dev_gate.py:238–252,334–335` and `scripts/summarize_mmlib_dev.py:189–196` | **Gate 14 measures the wrong experiment.** The primary always runs first, uncapped. Its realized elapsed time sets the rival's allowance. The prescribed p95 is calculated afterward. Lock a single development-derived cap before comparison, randomize policy order, include setup costs and enforce deadlines and nominal fallback for both. |
| **P0-05** | `scripts/run_mmlib_dev_gate.py:52`, `dev_gate.py:133`, `scripts/summarize_mmlib_dev.py:34–64,223–234,280–301` | **False joint clearance is possible.** Default `fast_gate` considers five constant pairs instead of 15. In-memory synthetic records covering 150 templates with one paid call, one truth scenario, \(D=0\) and stale producer identity still produced `all_points=True` and `all_uppers=True`. Require full-grid coverage and validate actual budgets, menu, truth sizes, timing eligibility and producer identity before joint clearance. |

### P1 — Material scientific and reproducibility defects

| ID | Exact location | Impact and concrete fix |
|---|---|---|
| P1-01 | `categorical_transfer.py:464–466` | `DiagRE` uses signed mean and diagonal \(V\) plus cold floor. Frozen `src/metaprior_var/baselines.py:201–206,239–246` uses zero mean and diagonal \(V+\mu^2\) second moments. Restore the frozen definition or explicitly rename the changed comparator. |
| P1-02 | `categorical_transfer.py:304,377–388,451` | The port retains cross-block uncertainty that frozen `src/metaprior_var/archive.py:237–244` discards. This changes the primary. Explicitly freeze the covariance convention and add a differential regression test. |
| P1-03 | `feasible_pool.py:154–182`, `categorical_transfer.py:141–151` | Cache identity omits implementation and solver provenance. Cached CP and nominal values are trusted. A nominal shift of +100 passes validation and changes \(D_i\). Version caches, authenticate contents and recompute deterministic schedules. |
| P1-04 | `scripts/summarize_mmlib_dev.py:89–111,132–165,320–333` | The power model assumes 78 independent classes despite 25 connected components. Development component sizes include 18 and 6 classes. Equal-component sensitivity changes the estimand. Add component-resampled uncertainty preserving class weights and require credible power before release. |
| P1-05 | `dev_gate.py:293–317` | The oracle diagnostic selects and evaluates on the same truth panels. Its reported contrast lacks the locked-choice conservatism guarantee. Use a separate oracle-selection panel or explicitly exclude it from conservative interpretations. |
| P1-06 | `scheduler.py:38–56`, `dev_gate.py:32–42` | Silent Python fallback permits heterogeneous execution backends in timing comparisons. Record and enforce compiler, backend, numerical-library and hardware identity. Stress-test simultaneous cold starts on the actual NFS mount. |
| P1-07 | `controls.py:236–250` | ES tuning minimizes squared pseudo-response loss at fitted quantiles. This differs from population CVaR squared error when quantiles are misspecified. Declare the surrogate explicitly or use independent development-only validation panels. |

### P2 — Proof qualifications, numerical edges and reporting

| ID | Exact location | Impact and concrete fix |
|---|---|---|
| P2-01 | `docs/theory_proofs_v1.md:35,153–162,585–595` | Explicitly specify innovation independence, restrict the balanced-column formula to invariant observations and exclude raw means from the contrast-only adaptive history. |
| P2-02 | `docs/theory_proofs_v1.md:609–626` | The leftover-call weighted risk formula requires ex ante assignment independent of revealed menu difficulty. Adaptive assignment can improve it. State that restriction. |
| P2-03 | `theory_ext.py:54–65,97–107` | At \(b=1.4462429780959922\), the implementation returns depth 4. A 90-digit calculation gives \(g(4)-g(3)=-7.1086\times10^{-19}\). Add high-precision fallback near ties. |
| P2-04 | `theory_ext.py:221,306–310` | At \(r=3,t=10^{-40},\kappa=3\), the raw root is approximately \(-7.13\times10^{-28}\) versus the expected \(-5\times10^{-41}\). Extreme location shifts also overflow. Solve for \(c/t\) and stabilize exponential rescaling. |
| P2-05 | `scripts/summarize_mmlib_dev.py:242–245,356–359` | The first favorable tested horizon is a noisy empirical crossing. It does not establish the monotone economic frontier in Proposition 2. Delayed menu access also needs its own information constraint. |
| P2-06 | `docs/theory_proofs_v1.md:664–679` | Extend the matrix with [heteroscedasticity discrimination](https://academic.oup.com/jrsssb/article/85/2/315/7056753), [GP-based OCBA](https://doi.org/10.1016/j.ejor.2024.11.049), [CVaR kriging](https://doi.org/10.1007/s11750-025-00702-5) and [CVaR best-arm selection](https://doi.org/10.3390/jrfm15040172). |
| P2-07 | `tests/test_mmlib_dev.py:177–199,201–240,334–370`, `tests/test_theory_proofs.py:344–361` | Add regression tests for duplicate CP optima, cancelling source signs, frozen diagonal/calibrated controls, malformed full summaries, adaptive Theorem 2 and priced horizon endpoints. |

**Release recommendation — retain Track A with corrections. Block the Track B cluster deployment until all five P0 findings are resolved and the complete test suite passes in a controlled writable test environment. Keep confirmation sealed.**

VERDICT: FAIL (P0=5)