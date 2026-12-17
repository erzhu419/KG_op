# Final submission audit — **FAIL**

| Severity | Outstanding |
|---|---:|
| P0 | **0** |
| P1 | **1** |
| P2 | **1** |

All requested numerical checks passed. One additional theorem-to-code discrepancy and one indexing ambiguity remain.

## 1. Round 3 closure

| ID | Status | Verification |
|---|---|---|
| R3-01 | PASS | Zero sampling at \(U_{\rm tilt}\ge x\), conditional guarantees restricted to executed inspection, and \(\min\{x,U_{\rm tilt}\}\) verified. |
| R3-02 | PASS* | Successful completion of test \(Q\) and fallback upon requesting \(Q+1\) verified deterministically. Correct-fit conditioning restored. |
| R3-03 | PASS | Gaps 0.05/0.35, Wald moments, sampling expectations, SEs, mistake counts and conditional FWER independently reproduced. |
| R3-04 | PASS | \(L^W=37.703,\ L^C=2.414,\ w=35.289\). Corollary 3 and bilateral abstention versus active zero-switch algebra correct. |
| R3-05 | PASS | Gross and total profitability distinguished, counterexample and sufficient conditions valid. Fees +403 to +3,225 and tranche-2 reversal +20,597 → −4,456/−17,883 verified. |
| R3-06 | PASS | Compact review materials and separately deposited raw replay records clearly distinguished. |
| R3-07 | PASS | Deterministic or independent tie-breaking matches frozen implementation. |
| R3-08 | PASS | Incumbent initialization inequality verified across 64 networks and 576 stores. |
| R3-09 | **PARTIAL** | Demand rounding, crossdock, separate FEFO rotation and fast-control parameters verified. Indexing ambiguity remains. |
| R3-10 | PASS | Both lower endpoints equal 784.197. Omission probability 4.630108%. Appropriate bootstrap qualification retained. |
| R3-11 | PASS | Operating shares independently reproduced as 94.58574% and 98.76162%. |
| R3-12 | PASS | Tripled charges −21,992.346 without controller CPU and −22,240.672 including controller CPU. |
| R3-13 | PASS | First-listed winner counts 20/14/9/4/4/3/0 and all 13 tied cells reproduced. |

### Outstanding findings

**P1 — Theorem EC.2 omits the frozen solver's preliminary sampling decision.**

[EC.3.4, line 56](paper/sections/ec_03_extensions.tex#L56) specifies the localization cost guard, while [two_stage_solver.py, lines 91–103](src/shared_rule_simopt/discovery/two_stage_solver.py#L91) additionally requires `solver.plan.sample`. The solver returns immediately when that decision is false.

I verified the following deterministic counterexample against the frozen implementation.

- \(M=6,\ r=1,\ x=40,\ \Delta=0.2,\ \alpha_F=0.05,\ \gamma=1\), opposite prototypes, one two-site cell containing the sole exception.
- \(y=10/9,\ Q=4,\ n_g=11\). The manuscript guard passes since \(1.76<4.4833\).
- The frozen linear-plan bound is \(44.1931>40\), so the solver takes zero samples.
- With the true prototype second and one aligned exception, actual scaled risk is **33.3333**, exceeding the displayed aligned bound of **23.7461**.

Restrict the guarded bound to executions passing the preliminary sampling decision and state the zero-sampling bound \(x\) separately. All 18 archived Panel F cells pass that preliminary decision, so their empirical results remain unaffected.

**P2 — FEFO loading index convention.**

[EC.5.1, lines 9–14](paper/sections/ec_05_study2_details.tex#L9) uses one-based periods with \(i=(t+\mathrm{offset})\bmod S\), whereas the frozen simulator uses zero-based periods and stores. For one-based manuscript indices, specify
\[
i=1+((t-1+\mathrm{offset})\bmod S).
\]
This removes the undefined store-zero interpretation.

## 2. Independent numerical verification — PASS

### Panel D

| Quantity | Independent result |
|---|---:|
| Weak/strong expected visits | 212.614702 / 34.285714 |
| Clean expected sampling / SE | 342.632533 / 2.235815 |
| Clean observed sampling | 342.647734 |
| Conditional one-flip expected sampling / SE | 346.927152 / 2.245790 |
| One-flip observed sampling | 342.260391 |
| Weak/strong flipped roots | 265 / 247 |
| Strong-site mistakes | 0 |
| Conditional FWER, 32/31 weak sites | 64.4974% / 63.3297% |

### Table EC.3

- **27/27 expanded cells** independently matched the printed table.
- **54/54 decompositions** matched the numerical verification ledger.
- **25/27 original cells** had zero residuals. The two exceptions were original E, \(H=365,\ b=1,4\), with inspected differences +762.902 and +762.316.
- Maximum numerical identity discrepancy was below \(5\times10^{-8}\).

| Portfolio | \(H\) | \(b\) | Independently calculated \(J\) range |
|---|---:|---:|---:|
| Primary B, Bonferroni | 3,650 | 4 | [−2,395.348, +2,116.920] |
| Expanded P, descriptive | 3,650 | 4 | [+577,881, +659,181] |
| Expanded P, descriptive | 3,650 | 16 | [+576,853, +631,665] |
| Expanded P, descriptive | 36,500 | 4 | [+5,793,721, +6,603,574] |
| Expanded P, descriptive | 36,500 | 16 | [+5,789,073, +6,333,980] |

All five ranges and their coverage qualifications match.

### Byte determinism

| Check | Result |
|---|---|
| Two independent in-memory `build_tables` calls | PASS |
| Generated TeX fragments | **8/8 byte-identical** |
| `verify_numbers.json` | **Byte-identical** |
| Study 1 cell SHA-256 checks | 150/150 |
| Study 2 source, development and decision digests | PASS |
| Embedded figure streams | 5/5 matched |

## 3. Compilation, hygiene and freeze — PASS

| Check | Result |
|---|---:|
| Total PDF pages | **56** |
| Section 8.2 finishes | **Page 32/32** |
| References begin | **Page 33** |
| Electronic Companion begins | **Page 35** |
| Table EC.3 | Page 55 |
| Undefined references/citations | 0 |
| BibTeX warnings | 0 |
| Bibliography entries resolved | 22/22 |
| Overfull boxes | 0 |
| Unresolved hyperlink targets | 0 |
| Double-blind/OOD/code-agent/currency leaks | 0 |
| Local build-input fingerprints | 34/34 matched |
| `main.pdf` versus `main_round4.pdf` | Byte-identical |
| `git diff --stat 17f64152 -- src/` | Empty |

Existing compilation artifacts were inspected without recompilation. Routine font substitutions and two underfull-box diagnostics remain. The raw production replay was verified through archived provenance and historical replay receipts because the compact archive excludes the raw production records.

**Final disposition — FAIL · P0 = 0 · P1 = 1 · P2 = 1.**

No simulation rerun or frozen-code modification is indicated. Both outstanding corrections are manuscript-only. No files were created or modified.