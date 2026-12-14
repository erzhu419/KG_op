VERDICT: FAIL
P0_COUNT: 0
P1_COUNT: 5
P2_COUNT: 3

**Closure summary — 11 CLOSED, 7 PARTIAL, 0 OPEN.** Four prior P1 findings remain partially resolved, alongside one newly identified P1 anonymity risk. No new P0 discrepancy was found.

The audit was strictly read-only. No files were modified.

## 1. Closure checklist

S1–S6 denote the active manuscript sections, E1–E5 the Electronic Companion sections, GT the table generator and GF the figure generator.

| Finding | Status | Verification |
|---|---|---|
| P1-R1 | CLOSED | S3:120, E1:123 explicitly define \(m^\dagger:=F\) when \(a<1\). |
| P1-R2 | CLOSED | S3:81, E1:49, E3:29 match both DeferDF phases. Independent replay reproduced 236/228/230 calls. |
| P1-R3 | CLOSED | E3:32–33 restores exhausted eligibility and contradiction-triggered fallback with retained charges. Both safeguards passed deterministic tests. |
| P1-R4 | PARTIAL | Mask scope, PDH's 66 global certificates, grading precedence and UB-CRC global proof are correct. S2:30 retains an invalid binary-branch implication. |
| P1-R5 | PARTIAL | Clipped brackets round outward correctly. Three unclipped severity bounds are false, and the missing-CS-prediction denominator is incorrect. |
| P1-R6 | PARTIAL | Several empirical counts, forensic groups and outcome annotations remain hardcoded. |
| P1-R7 | PARTIAL | Both archives are rebuilt and regeneration succeeds. The verifier still cannot substantiate all advertised reproduction claims. |
| P2-R1 | CLOSED | S3:73, E1:41 distinguish \(j<F\) from the identically-one CDF at \(F\). |
| P2-R2 | PARTIAL | Valid 16-level counterexample restored. S3:122 and E2:7 present rounded \(0.05168\) as exact. |
| P2-R3 | CLOSED | S1:12 qualifies Markov strictness. Both bounds equal one at \(s=0.001\). |
| P2-R4 | CLOSED | Ledger:14,12524–12525 correctly records eight fits and Abilene's infinite threshold. |
| P2-R5 | PARTIAL | Revised pre-recovery ceiling and GF:101 are safe. S1:14 still calls a rounded fee unrounded, and the binary coverage cap rounds inward. |
| P2-R6 | PARTIAL | Block 6 and ambiguous-target attribution corrected. E2:38 still labels a rounded boundary exact. |
| P2-R7 | CLOSED | E5:36 correctly limits retained runtime witnesses to node003. Version enforcement independently confirmed. |
| P2-R8 | CLOSED | S5:77 explicitly acknowledges the warm-start protocol difference. |
| P2-R9 | CLOSED | E3:59 correctly distinguishes historical timestamp grouping from confirmation event-by-event testing. |
| P2-R10 | CLOSED | All four previously identified editorial/workflow scars removed. |
| P2-R11 | CLOSED | E1:69–73 explicitly orders queries by next virtual completion time. |

## 2. Remaining P1 findings

### P1-R4 — Binary global-branch proof

S2:30 still asserts \(U\le d z_m^\star\) without restricting this step to fixed masks.

Take an unfixed instance with \(L=z^\star=z_m^\star=100\) and \(U=101\). The global predicate passes, but

\[
101>100(102/101)=100.990099\ldots
\]

The final 2% guarantee survives. Its global branch must use \(U\le1.02L\le1.02z^\star\) directly.

### P1-R5 — Severity bounds and diagnostic population

S5:81 and E4:60 contain three independently falsified upper bounds.

| Quantity | Printed upper | Sealed maximum | Safe upper |
|---|---:|---:|---:|
| R08 first severity | 0.01572 | 0.01572428354 | 0.01573 |
| R08 terminal severity | 0.04549 | 0.04549289400 | 0.04550 |
| Sioux terminal severity | 0.15997 | 0.15997410152 | 0.15998 |

Additionally, `experiments/run_or_upgrade_suite.py:417–448,643` establishes that `cs_no_prediction` counts **590 calibration runs**, not 320 target runs. S5:81 and E4:108 therefore misattribute the observed zero. The other three zero diagnostics reconcile across 3,072 evaluations.

### P1-R6 — Generator integrity

| Location | Remaining defect |
|---|---|
| GT:83–86 | Hardcoded evaluation counts 2,560, 512 and 3,072. |
| GT:330,351 | Infers restricted scope from arm names despite available `bound_scope` evidence. |
| GF:204–210 | Hardcodes the five observed forensic backend–graph groups. |
| GF:399–415 | Hardcodes fallback, stability, directional changes and sawtooth interpretation. |

An in-memory negative control changing a forensic receipt's scope left the generated “Restricted only” attribution unchanged.

### P1-R7 — Replication coverage

The bundled verifier executed successfully in memory, including both generators. However, `main.tex:85`, E5:39 and the package README overstate its coverage.

- Lines 33–83 check scenario signs, aggregate grades and three first-loss upper means.
- Lines 85–92 never require a positive inversion or verify ULP counts.
- Lines 94–101 sum ledger values without independently reconciling the stage seals.
- Lines 103–123 check only two theoretical examples.
- Lines 125–132 count generated artifacts without comparing their contents.

Exact rational certification replay, independent DiD and prefix verification, and historical eight-block sensitivity reproduction remain absent. The historical inputs are missing.

A synthetic in-memory negative control containing an incorrect DiD, prefix cutoff, scenario mean and zero-ULP receipt still produced `ALL REPLICATION CHECKS PASSED` after updating the synthetic manifest consistently.

### NEW P1 — Anonymous-package linkability

`replication_package.zip/data/paper_truth_ledger.json:4` retains the full `source_commit` Git identifier. It resolves locally to the repository author's real name and email. Public accessibility remains unverified.

No direct manuscript-author name, personal email, affiliation or absolute-home-path leak was found in either archive. Nevertheless, the retained commit identifier prevents a clean zero-linkability verdict.

## 3. Remaining P2 precision findings

| Finding | Correct full-precision evidence |
|---|---|
| P2-R2 | Discrete miss probability \(0.05167801457316126\ldots>0.05\). |
| P2-R5 | Nine-graph fee \(7996.551955752075\). Binary coverage ceiling \(0.14553100437042304\), requiring \(\approx0.1455\) or \(\le0.1456\). |
| P2-R6 | Historical simultaneous-mean upper boundary \(0.05317974622919314\), rather than exactly \(0.05317975\). |

## 4. Independent verification results

| Check | Result |
|---|---|
| Frozen implementation code hash | PASS |
| All 93 original sealed-manifest entries | PASS |
| All 3,072 recorded grades and 96 service cells | PASS |
| All 240 economic cells and 24 scenario means | PASS |
| All 16 paired DiDs and 32 prefix records | PASS |
| All 88 EC.5C displayed endpoints and EC.6 clipped brackets | PASS |
| All 37 forensic inversions, 1–18 ULPs, matched by target | PASS |
| PDH global certificates below \(F\) | PASS — 32 + 32 + 2 |
| Six stage charges and 18 shard bills | PASS — 86,324 core-seconds |
| Replication ZIP integrity | PASS — 16 members, 15 manifest hashes |
| Manuscript ZIP completeness | PASS — 37 members matching active files |
| In-memory table regeneration | PASS — 17/17 byte-identical |
| In-memory figure regeneration | PASS — 4/4 identical after excluding PDF creation timestamps |
| Active TeX inputs, labels and citation keys | PASS |

The two backend source files named under `src/stalactite/` in the request actually reside under `src/benchmarks/`. Those hash-matched implementations were inspected.

**Final assessment — FAIL.** The primary empirical result of \(-7.8683771253\) s/job and the forensic arithmetic remain sound. Complete closure requires correcting the remaining proof implication, severity and diagnostic reporting, generator integrity, replication coverage, precision statements and anonymous-package linkability.