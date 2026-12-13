## Phase-0 build receipt — PASS

Implemented all five modules, all required comparators, four experiment suites, and the sharded execution and reporting CLIs.

**57/57 tests passed.** Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, single-threaded execution.

### 1. Verification

```text
============================== 57 passed in 5.71s ==============================
```

Total process wall-clock time was **7.815 seconds**.

[Exact verbose pytest output](tests/phase0_verification.txt) · [Implementation and execution guide](README.md)

### 2. Laplace versus quadrature

Scalar fixture using \(S^2=1.3\), \(g\sim N(0,1)\), and 96-node adaptive Gauss–Hermite quadrature.

| Absolute discrepancy | r = 2 | r = 4 |
|---|---:|---:|
| Log evidence | 0.010054054641969068 | 0.000838588350358549 |
| Evidence | 0.004166958227844131 | 0.00007582117955934331 |
| Mode versus posterior mean | 0.11205516615435328 | 0.11338042507826859 |

Independent numerical integration verified the quadrature reference within \(2\times10^{-14}\).

### 3. End-to-end smoke

| Check | Result |
|---|---|
| Experiment | `sign_reversal` |
| Configuration | \(d=150,\ M=24,\ N=16,\ r=2,\ b=0.40\) |
| Independent blocks | 1 |
| Hidden target worlds | 2 |
| Methods evaluated | 21 |
| Fresh evaluation sites | 256 |
| Archive hash equality | PASS |
| JSON and Markdown summary | PASS |
| NaN / Inf | None |
| **Elapsed time** | **3.310 s < 15 s** |

### 4. Created files

| File | Lines |
|---|---:|
| `src/metaprior_var/__init__.py` | 1 |
| `src/metaprior_var/likelihood.py` | 393 |
| `src/metaprior_var/kernels.py` | 173 |
| `src/metaprior_var/archive.py` | 214 |
| `src/metaprior_var/transfer.py` | 210 |
| `src/metaprior_var/baselines.py` | 289 |
| `src/metaprior_var/theory.py` | 112 |
| `src/metaprior_var/benchmarks.py` | 351 |
| `src/metaprior_var/shards.py` | 63 |
| `src/metaprior_var/summary.py` | 227 |
| `scripts/run_phase0_pilot.py` | 41 |
| `scripts/summarize_phase0.py` | 32 |
| `tests/conftest.py` | 5 |
| `tests/test_likelihood_and_laplace.py` | 176 |
| `tests/test_oak_kernels_and_spectral.py` | 121 |
| `tests/test_transfer_and_theorem3.py` | 175 |
| `tests/test_baselines.py` | 114 |
| `tests/test_theory.py` | 97 |
| `tests/test_phase0_smoke.py` | 98 |
| `tests/phase0_verification.txt` | 86 |
| `README.md` | 128 |
| **Total** | **3,106** |

### 5. Scope and statistical safeguards

- All implementation changes stayed within the whitelist. Pre-existing workflow changes remain untouched.
- Source fitting uses the compact top-K option, retaining up to six mains and eight pairs.
- All 50 deterministic adversarial sequences passed the Theorem 3 checks. The reporting code preserves its expectation-level interpretation.
- Noninferiority defaults to a zero relative harm margin and accepts a configurable prespecified margin.
- No local multi-block sweeps or cluster submissions were performed.

**Phase-0 implementation is ready for cluster dispatch.** Empirical superiority, support-recovery rates, and the GO/PIVOT decision remain subject to the independent multi-block experiments.