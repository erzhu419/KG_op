VERDICT: FAIL
P0_COUNT: 0
P1_COUNT: 7
P2_COUNT: 11

**Prior audit closure — 21 CLOSED, 13 PARTIAL, 0 OPEN.** The original P0 counterexample has been addressed, but Theorem 5 retains a boundary-case defect classified below as P1.

I inspected all 29 active TeX files and both generators. I independently reconciled the sealed numerical evidence, supplemented by the archived implementation and historical records where the named summaries were insufficient. The implementation's recomputed SHA-256 matches the sealed code hash. No files were modified.

## 1. Complete Track B1 closure checklist

References `S1–S6` denote the corresponding main sections, `E1–E5` the Electronic Companion sections, `GT` the table generator, and `GF` the figure generator.

| Prior ID | Status | Evidence |
|---|---|---|
| P0-1 | PARTIAL | S3:117–122, E1:123 now distinguish \(m^\circ\) and \(m^\dagger\). The original counterexample is excluded, but \(m^\dagger\) is undefined when \(a<1\). |
| P1-1 | CLOSED | S3:27 explicitly requires nonincreasing terminal observable curves. E1:19–27 correctly applies that hypothesis. |
| P1-2 | PARTIAL | S3:73 requires conditionally i.i.d. indices, fixing the dependence counterexample. The CDF identity still fails at \(h=0,j=F\). |
| P1-3 | PARTIAL | Independent replay confirms 236/228/230 calls. E1:49 and E3:29 still misdescribe the phase transition and Phase 2 population. |
| P1-4 | CLOSED | E1:106–119 correctly counts saturated clipped losses, uses exchangeability of clipped indicators, and repairs the equality construction. |
| P1-5 | PARTIAL | Independently confirmed \(3,559,597/62,739,600=0.05673604868\). E2:7 uses continuous scores outside the finite-index formulation. |
| P1-6 | CLOSED | E1:69–73 requires \(h'\ge1\), \(u_{(k')}=F\), and \(s'\ge h'\). The previously negative head start is excluded. |
| P1-7 | CLOSED | E1:77–81 correctly separates both boundary cases. All 11,444 small-instance erasure checks passed. |
| P1-8 | CLOSED | E3:26 uses \(\lfloor(l_i+u_i-1)/2\rfloor\), matching preregistration:52 and the frozen implementation. |
| P1-9 | PARTIAL | E3:25–33 restores wide-bracket initialization, negative-budget fallback and three-probe selection, but omits two CRC stopping safeguards. |
| P1-10 | CLOSED | E3:10 restores strong forcing. Together with aggregate capacity and nonnegativity it is equivalent to the implemented forcing constraint. |
| P1-11 | CLOSED | E3:44 starts charging before retrieval, inference, LP completion and model construction. |
| P1-12 | PARTIAL | Primal tolerances and historical one-ULP treatment are corrected. The cutoff-based scope rule contradicts 66 PDH certificates. |
| P1-13 | CLOSED | S4:19 and E3:61–65 restore the three checkpoints and sunk charges. All 240 recorded selector decisions reconcile. |
| P1-14 | PARTIAL | EC.5C and EC.6 restore clipped-loss reporting. Unclipped severity and several registered diagnostics remain absent, and some intervals round inward. |
| P1-15 | CLOSED | S5:34 correctly uses Geant Retrieval \(2.9631500264\), minus \(1.8764899941\), yielding \(+1.0866600323\). |
| P1-16 | CLOSED | S5:77 correctly states the single-failure floor \(30/32=0.9375\) seconds. |
| P1-17 | CLOSED | S4:10 and E2:34 correctly distinguish 79/40 fallback calls from 123/127 overall. Historical metrics confirm both timing denominators. |
| P1-18 | PARTIAL | Both generators use relative paths and the numerical plotting inputs reconcile. Hardcoded empirical annotations remain in both generators. |
| P2-1 | CLOSED | S3:50 correctly attributes factorization to the gross-value upper bound. |
| P2-2 | CLOSED | S3:60,119 and E1:41,123 repair tooth edges, \(h=n\) Chernoff treatment and binary \(h=0\) fallback. |
| P2-3 | CLOSED | E2:9 gives \(0.09823\). Independent calculation gives \(0.09822814560572787\). |
| P2-4 | CLOSED | E1:47 explicitly distinguishes hit-priced completion calls from physical hits. All 80 enumerated conditional pricing cases agree. |
| P2-5 | PARTIAL | S1:12 removes the saturated-endpoint strictness claim. Strict improvement still fails for sufficiently small \(s\) against probability-capped Markov. |
| P2-6 | PARTIAL | S4:39–42, E5:21 and EC.10 correctly attribute the failed shard. The truth ledger still labels 6,085 seconds as nine fits. |
| P2-7 | CLOSED | S5:74–75, E5:5 and EC.9 total use safe upper bounds \(2.92\times10^{-11}\), \(5.97\times10^{-8}\), and \(4.01\times10^{-11}\). |
| P2-8 | PARTIAL | S1:14 calls \(-0.998276\) exact. The true conditional ceiling is \(-0.9982759778760375\). |
| P2-9 | CLOSED | Abstract, S1:16 and S5:77 correctly distinguish ten HiGHS Screened-Whole inversions, one R07 ambiguity and 37 total inversions. |
| P2-10 | CLOSED | S5:69,74 and E5:5 now identify solver status and zero excess beyond the 2% tolerance without asserting exact global optimality. |
| P2-11 | CLOSED | S5:117 correctly gives score errors \(-0.4811013,+0.0104112\) and gross-gain underestimation \(+0.4915125\). |
| P2-12 | CLOSED | Abstract, S1:16 and S6:5 explicitly attribute 42.5% to HiGHS with training-and-calibration ownership. |
| P2-13 | CLOSED | EC.8:6 correctly displays PDH \(2.07\times10^{-16}>0\). Raw value is \(2.072177056724771\times10^{-16}\). |
| P2-14 | PARTIAL | Additional historical records support the main claims, but reveal an incorrect Block 6 total, ambiguous-target attribution and rounded boundary problems. |
| P2-15 | PARTIAL | All stage charges, topology dimensions and scheduler arithmetic reconcile. Four SCIP version witnesses cover only one physical shard. |

## 2. Remaining and new P0 findings

**NONE.** The previous invalid sharp-tail implication has been removed for the regime in which the revised benchmark is defined.

## 3. Remaining and new P1 findings

### P1-R1 — Theorem 5 has an undefined sharp-tail benchmark

**S3:120, E1:123.** For \(n=18,\alpha=0.05\), \(a=0.95\). Every nonnegative loss vector satisfies

\[
\sum_i L_i(m)-\max_jL_j(m)\ge0>-0.05=a-1.
\]

Consequently the defining set for \(m^\dagger\) is empty, including at \(F\). The claim that every add-one procedure automatically dominates this benchmark is undefined.

The necessary repair is \(m^\dagger:=F\) whenever \(a<1\). Theorem 4 already handles this regime correctly.

### P1-R2 — DeferDF pseudocode remains inconsistent with execution

**E1:49, E3:29.** The frozen implementation `src/stalactite/or_upgrade.py:407–425` leaves Phase 1 when the upper rank falls below \(F\), then processes **all unresolved intervals** in descending upper-endpoint order.

After the first 57 hits in the counterexample, \(u_{(57)}=7<15\), so collapse is already impossible. The trailing eight probes occur in Phase 2.

The sealed report supplies a stronger empirical contradiction.

| Graph | Phase 1 calls | Total DeferDF calls | Grid → final cutoff |
|---|---:|---:|---:|
| R02 | 0 | 49 | 10 → 1 |
| France | 0 | 24 | 12 → 10 |
| PDH | 0 | 58 | 14 → 9 |

Resuming only previously paused full-width rows cannot reproduce these results. The numerical counterexample and collapse-path dominance theorem survive.

### P1-R3 — CRC acquisition lacks two registered termination rules

**E3:33, preregistration:52,65.** The CRC loop omits explicit termination when no eligible untried pair remains and schedule invalidation with fallback \(F\) when a verified probe contradicts its reference lower bound.

For example, 59 invalid references give a positive cutoff with no valid candidate. The written selection instruction is undefined. The frozen implementation handles both cases in `first_delivery_runner.py:469–478`.

### P1-R4 — Certification scope contradicts actual PDH receipts

**S2:28–30, S4:16, E3:47–48,59.** The manuscript equates \(m<F\) with active fixing. The sealed PDH results contradict that equivalence.

| HiGHS arm | Cutoff | Global certificates | Restricted certificates |
|---|---:|---:|---:|
| Grid | 14 | 32 | 0 |
| UB-CRC-Grid | 14 | 32 | 0 |
| UB-CRC-Probed | 13 | 2 | 30 |

All **66 global certificates** occurred below \(F=15\). The implementation determines scope from actual per-instance fixing masks in `first_delivery_runner.py:329–337`.

The deployed UB-CRC proof also needs an explicit global-certificate branch, where the delivery excess is zero. S2:39 should explicitly prioritize reference-consistency checks before GOOD/BAD classification.

### P1-R5 — Expected-loss reporting remains incomplete

**S5:81, E4:60,72, GT:213–236.** Independent recomputation gives the following pooled brackets.

| Arm | First loss | Terminal loss |
|---|---|---|
| HiGHS UB-CRC-Grid | [0, 0.0126282802] | [0.0040959790, 0.1021636527] |
| HiGHS UB-CRC-Probed | [0, 0.0126282802] | [0.0039065375, 0.1021636527] |
| SCIP UB-CRC-Grid | [0, 0.0235286771] | [0, 0.0241100324] |

The displayed values agree under ordinary nearest rounding. However, E4:60 calls the intervals exact. R07's raw upper endpoint is \(0.03125\), displayed as \(0.0312\) in EC.5C and \(0.0313\) in S5:81.

Preregistration:32,40 additionally requires unclipped first and terminal severity, missing terminal vectors, solver failures, rejected hints and missing CS predictions. These are absent. The four missing-count diagnostics independently reconcile to zero.

### P1-R6 — Zero-hardcoding claims remain false

The absolute workspace paths have been removed. The following empirical results remain embedded directly in source.

| Location | Hardcoded empirical content |
|---|---|
| GF:88,180–181 | Geant uniqueness and ranking direction |
| GF:193,200–204,237 | 320 denominator, arm counts and zero clipped loss |
| GT:67–71,92 | 7/3 outside-arm split, zero positive LOO means, −11 GOOD |
| GT:303 | Seven positive thresholds, three zero, zero statistical certificates |
| GT:323,335–337 | Optimal status and restricted-only attribution |
| GT:348–365 | 38,739 parent carry, 47,585 new spend and zero residuals |

The embedded values currently agree with the evidence. The generators would silently preserve some incorrect annotations if their inputs changed.

### P1-R7 — Current replication-package claim is unsupported

**main.tex:85, E5:39.** The supplied `paper/replication_package.zip` contains 47 legacy members. Its README identifies the preceding manuscript. It lacks the current campaign's report, forensic summary, truth ledger, stage seals and active generators.

The supplied archive cannot perform the claimed flagship reproduction of all current tables, figures, 24 scenarios, 16 DiDs and physical-ledger checks.

## 4. Remaining and new P2 findings

| ID | Finding and evidence |
|---|---|
| P2-R1 | **Theorem 2(ii) boundary.** S3:73, E1:41. At \(h=0,j=F\), fallback gives CDF 1 while \(\Pr(\mathrm{Bin}(n,1)\ge n+1)=0\). Restrict the identity to \(j<F\) or handle fallback separately. |
| P2-R2 | **Cross-size counterexample domain.** E2:7 uses continuous indices. A valid 16-level i.i.d. example assigns probability 0.85 to index 0 and 0.01 to each index 1–15. Exact enumeration gives \(0.05167801457316>0.05\). The continuous enumeration is correct for its own model. |
| P2-R3 | **Markov strictness.** S1:12. At \(s=0.001,M_{\rm sev}=0.10,\alpha=0.05,n=59\), the sharp bound and \(\min(1,\alpha/b)\) both equal one. |
| P2-R4 | **Stale ledger metadata.** `paper_truth_ledger.json:13,11365–11366` labels eight successful fits as nine and records Abilene `cs_kappa="+inf"` alongside `cs_kappa_is_inf=false`. |
| P2-R5 | **Unsafe rounding of ceilings.** S1:14, S4:44 and ledger:95 use the rounded nine-graph fee sum. GF:102 displays \(\le-2.34\), although the calculated ex-post ceiling is \(-2.33882044018\). Use approximation signs or outward rounding. |
| P2-R6 | **Historical table and attribution errors.** E2:54 Block 6 Grid total should round to \(-2.6126\) from \(-2.6126496472\), confirmed by `batch_012_r12_code/metrics.json:711–714`. E2:34's four ambiguous deliveries occur across Blocks 0, 3 and 7. Only the BAD target is shared. E2:38's exact upper mean boundary is \(0.053179746229\), so \(0.053180\) is approximate. |
| P2-R7 | **SCIP witness coverage.** E5:36. All four `scip_runtime_witnesses/*_000.json` records identify node003. The four stage-start receipts identify node003/005/002/001. The code enforces 6.2.1, but the retained independent witnesses cover one shard. |
| P2-R8 | **Theorem-to-experiment scope.** S5:77 calls Screened-Whole versus Cold a direct realization of Theorem 1(iv-c). The comparison changes warm-start protocol, whereas the theorem fixes \(\omega_0\). It illustrates the penalty mechanism. |
| P2-R9 | **Equal-timestamp claim.** E3:59 extends simultaneous-event aggregation to both studies. The hash-matched confirmation implementation `solver_backends.py:445–480` evaluates the predicate after each recorded event. It does not explicitly group an entire equal-timestamp batch before testing. |
| P2-R10 | **Internal workflow scars.** E1:52 mentions a “prior review cycle,” E2:29 mentions “legacy internal crosswalk tables,” GT:185–186 contains editorial deliberation, and GF:3 retains revision commentary. |
| P2-R11 | **Virtual-clock specification.** E1:69–73 should specify ordering by the next virtual completion time. Ordering by accrued time alone can execute a 100-unit query before a competing one-unit terminating query, violating the stated bound. The archived verifier uses the correct completion-time convention. |

## 5. Independent verification results

| Check | Result |
|---|---|
| Sealed report SHA-256 and forensic ledger equality | PASS |
| All 93 manifest entries | PASS |
| All 3,072 grades and 96 service cells | PASS |
| All 240 economic cells and 24 scenario means | PASS |
| All 16 paired DiDs and 32 prefix diagnostics | PASS |
| EC.5C and EC.6 normalized loss arithmetic | PASS, subject to rounding/reporting findings |
| EC.8 PDH threshold | PASS |
| EC.9 upward-rounded total | PASS |
| EC.10 six stage charges and 18 shard bills | PASS |
| Scheduler attempt reconciliation \(33+18=51\) | PASS using supplemental scheduler records |
| Theorem 3 collapse-path enumeration | PASS across 2,570 cases |
| Theorem 4 clipped-tail enumeration | PASS across 9,120 cases |
| Active TeX inputs and cross-references | PASS |
| Direct username, affiliation, author-identity or absolute-home-path leaks | NONE |

The physical ledger independently reconciles to

\[
38,739+11,358+12,328+448+19,300+4,084+67
=86,324\text{ core-seconds}.
\]

**Final assessment — FAIL.** The primary empirical verdict, aggregate economics and forensic arithmetic are sound. The remaining publication blockers concern mathematical boundary definitions, protocol fidelity, reporting completeness, generator integrity and replication coverage.