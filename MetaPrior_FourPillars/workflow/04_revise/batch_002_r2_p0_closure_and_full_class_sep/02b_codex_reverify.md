# Round 2 Track B Re-verification — FAIL

**19 of 21 findings fully closed.** One P0 specification error and one P1 numerical-precision issue remain. The stronger mathematical separation and materiality certificate are valid.

All checks were performed read-only. No files were modified, experiments launched, or held-out templates accessed.

## 1. P0 verification matrix

| Finding | Status | Verification |
|---|---|---|
| P0-R2-01 | PASS | All 50 finite grid cells have \(C_H\ge44\). General extra-call condition correctly restricted to \(H\le A_{\rm off}\). Matched ties, optimal equivalence and zero-mean risk \(0.059943\) distinguished. |
| P0-R2-02 | **FAIL** | Pool, menu, source regimes and total budgets corrected. EC.5 still confuses off-menu **calls** with **sites**. |
| P0-R2-03 | **P1 residual** | False sub-materiality claim removed. Stronger mixture certificate verified. Main-text Fano lower bound remains rounded upward. |
| P0-R2-04 | PASS | Structural preprocessing, permanent exclusion, no confirmation evaluation and no held-out cluster upload accurately disclosed. |
| P0-R2-05 | PASS | **183 TeXcount words, 192 whitespace tokens**, 10 inline expressions, one paragraph, no displays or citations. |

### Remaining P0 — Study 2 experimental specification

[EC.5, line 353](paper/sections/09_electronic_companion.tex#L353), compiled PDF p. 52 (ec19), states that QR and ES regression use **3,328 off-menu sites**.

The [frozen implementation](src/metaprior_mmlib/dev_gate.py#L292) establishes the following allocation.

| Quantity | Verified value |
|---|---:|
| Feasible candidate pool | 2,048 schedules |
| Decision menu | 64 schedules |
| Fitting calls | 3,584 |
| Replications per fitting site | 4 |
| Total fitting sites | 896 |
| Off-menu fitting sites | **832** |
| Off-menu fitting calls | **3,328** |
| Finalist calls | 512 |
| Total paid calls | 4,096 |

The quoted site count exceeds the entire feasible pool.

**Required correction:** Replace “3,328 off-menu sites” with “3,328 calls at 832 off-menu sites.” S07, T4 and GEN otherwise agree with the frozen specification.

### Remaining P1 — Proposition 4(b) precision

[S06, line 44](paper/sections/06_study3_acquisition_interior.tex#L44), compiled PDF p. 21, attributes \(d^\star_{\rm cube}(80)\ge0.114884\) to the original binary-entropy inversion.

Independent high-precision inversion gives

\[
\frac{p_+^{\min}}2
=0.11488360554897605727\ldots
\]

The displayed lower bound rounds upward by \(3.94451\times10^{-7}\).

**Required correction:** Use \(\ge0.11488360\) in S06. In [EC.2, line 242](paper/sections/09_electronic_companion.tex#L242), use \(p_+^{\min}/2>0.11488360\) instead of exact equality.

The stronger certificate independently establishes material superiority, so this residual is P1.

## 2. Independent Gaussian mixture certificate

For \(Q=0.45P_++0.55P_-\), numerical quadrature and directed interval integration using 4,096 half-normal bins, 40-digit precision and a Mills-ratio tail bound give:

| Quantity | Independent result | Status |
|---|---:|---|
| \(D_{\rm KL}(P_+\Vert Q)\) | 0.036120124706 | PASS |
| \(D_{\rm KL}(P_-\Vert Q)\) | 0.036131176316 | PASS |
| Certified upper bound, \(P_+\) | 0.036744265680 | PASS |
| Certified upper bound, \(P_-\) | 0.036495560661 | PASS |
| \(I(J';\mathcal H_{80})\) | \(<2.96\) | PASS |
| \(\log128-2.96\) | 1.892030263920 | PASS |
| \(h(0.27)+0.27\log127\) | 1.891189353472 | PASS |

The conditional mixture decomposition, adaptive chain rule and Fano inversion are mathematically sound.

\[
\boxed{d^\star_{\rm cube}(80)>0.135}
\]

\[
\boxed{d^\star_{\rm cube}(80)-r_A(0.9)
>0.025761>0.02}
\]

Both specified unrestricted wins are materially certified.

## 3. P1 verification matrix

| Finding | Status | Verified correction |
|---|---|---|
| P1-01 | PASS | All 51 EC.3 upper limits ceiling-rounded correctly. All 27 corrections verified, comprising 10 class, 8 DAG and 9 bootstrap limits. |
| P1-02 | PASS | Lattice upper endpoints \(0.10965,\ 0.14216\). |
| P1-03 | PASS | Four \(\phi_{\rm cont}=1\) lattice vetoes and separate standalone spectral diagnostic. |
| P1-04 | PASS | Recovery agreement qualified at \(B_s=128,r_s=8\). Fair, biased and deterministic regimes distinguished. |
| P1-05 | PASS | Development 30/8 separated from confirmation planning 78/25. Both joint-power lower bounds zero against 80% target. |
| P1-06 | PASS | Ordinary/conservative gaps verified for SAA \(0.07200/0.07255\), QR \(0.06584/0.06630\), ES \(0.05456/0.05505\). |
| P1-07 | PASS | Independent fair-sign null, reconstructible menu, reused sunk draws and Figure 1 sunk-budget qualification verified. |
| P1-08 | PASS | Probability tolerance \(10^{-14}\), greedy tolerance \(10^{-15}\), actual \(d_j\) retained. |
| P1-09 | PASS | \([0.10894593,0.10894594]\) encloses the independently calculated risk. |
| P1-10 | PASS | \(M=12\) upper bound correctly identified. Recomputed \(0.109238666538\). |
| P1-11 | PASS | Outward endpoints \(0.2193,\ 0.6428,\ 0.0117\) verified. |
| P1-12 | PASS | Exact \(0.18359375\) and conservative \(2.41\times10^{-3}\) verified. |
| P1-13 | PASS | One-based Paley indexing correct. All 8,128 column pairs balanced and orthogonal. |
| P1-14 | PASS | Reverse-sign KL \(0.03116612<0.03768338\) establishes exact three-deployment individual-policy payback. |
| P1-15 | PASS | High inheritance necessity removed. Payback by \(H=89\) at \(\rho=0.1\) and corrected \(H=26\) attribution verified. |
| P1-16 | PASS | S01 correctly scopes kurtosis, Gamma-model bias and single-replication information. |

Minor editorial observation for P1-04: S07:12 describes recovery as peaking at depths 4 and 8, although its explicitly reported counts establish a unique observed maximum at 4, with depth 8 one block behind.

## 4. Governance, compilation and regression checks

| Check | Result | Evidence |
|---|---|---|
| Protected Git diff against `fceb0cc16f372409a094aada56deffe818d939b8` | PASS | Empty, exit 0 |
| Modified/untracked protected files | PASS | 0 |
| Frozen summary ledger hashes | PASS | All three unchanged |
| Generated tables | PASS | 7/7 reproduced byte-for-byte in memory |
| Study 3 advance classification | PASS | \(48/77/115\), decomposition \(90+90+60\) |
| Study 3 stochastic evaluation | PASS | 29 risks, 163,053,568 calls, zero failed draws |
| Anonymity leaks | PASS | 0, PDF Author empty |
| Bibliography reconciliation | PASS | 38 cited, 38 compiled, 38 BibTeX entries |
| Undefined references/citations | PASS | 0/0 |
| Duplicate labels | PASS | 0 across 95 labels |
| BibTeX warnings | PASS | 0 |
| Overfull hboxes \(>5\) pt | PASS | 0, maximum 0.70654 pt |
| Main body | PASS | **30 pages**, pp. 1–30 |
| References | PASS | pp. 31–33 |
| Electronic Companion | PASS | **20 pages**, pp. 34–53 |
| PDF snapshot identity | PASS | Current PDF and Round 2 snapshot identical |
| Repair-pass regression | **FAIL** | EC.5 introduces the off-menu site-count error |

The central full-class separation remains independently verified at \(C=224\), including the constructive cube upper bound \(0.059594005343\), menu lower bound \(0.330899971562\), and tightened full-inheritance brackets \([2,11]\) and \([65,193]\).

**Final disposition:** Submission remains blocked by the EC.5 experimental-unit error. The Fano rounding discrepancy also requires correction. Neither repair requires changing frozen science or reopening confirmation evaluation.

```text
P0_COUNT: 1
P1_COUNT: 1
VERDICT: FAIL
```