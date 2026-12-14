# Round 2 ground-truth audit

**P0 = 1 · P1 = 3 · P2 = 9**

The sealed empirical results reproduce successfully. The submission nevertheless fails the mathematical, replication-coverage, and rendered-evidence checks.

All repository files remained read-only. Verification used `/tmp/codex_r2_rep` and independent mutation copies under `/tmp`. No scientific cohort was rerun.

Paths below are relative to `Bidirectional_Meta_Pruner/paper/`. The raw report, forensic receipts, and stage seals were read from `replication_package.zip!/data/`, since they are absent from the unpackaged repository `paper/data/` directory.

| Check | Result |
|---|---|
| 1. Mathematical and proof soundness | **FAIL** |
| 2. Numerical reconciliation and symbol hygiene | **PASS with qualifications** |
| 3. Citation and attribution accuracy | **FAIL — P2 defects** |
| 4. Replication and adversarial mutations | **FAIL** |
| 5. Anonymity, source integrity and PDF compliance | **FAIL — rendered evidence missing** |

## 1. Mathematical and proof soundness

### Theorem 1 — FAIL

**P0-1. The middle inequality in equation (7) is false.**

Affected locations:

- `sections/sec3_theory.tex:7,15–22`
- `sections/ec1_proofs.tex:25–35`
- `sections/sec1_intro_lit.tex:10`
- `sections/sec6_conclusion.tex:3`

The conditional-expectation identity is correct. The menu-minimum bound and decision-change bound independently upper-bound continuing value. Their displayed ordering does not follow.

Consider the admissible configuration

\[
N=1,\quad C_\sigma=0,\quad m_0=2,\quad
\mathcal A_\tau=\{1,2\},\quad
\mu_1=1,\quad\mu_2=2,\quad m_\sigma=2.
\]

The actual continuing value is zero. The menu bound is one. The decision-change probability is zero. Equation (7) therefore asserts

\[
0\le 1\le 0,
\]

which is false.

The EC proof establishes the two bounds separately and never establishes the invalid intervening inequality.

The associated claim that positive continuing value arises exclusively through newly unlocked smaller cutoffs also requires initial-menu optimality and downward-only action changes. Part (i) imposes neither condition. Monotone tightening first appears in part (ii).

**P2-1.** `sections/sec3_theory.tex:7` defines \(\mu_0\) simultaneously as the expected service cost at cutoff zero and the baseline cost \(\mu_{m_0}\). These can differ, including in the sharpness construction at `ec1_proofs.tex:51`.

### Remaining Theorem 1 components — PASS

| Component | Finding |
|---|---|
| Independence-free bound | Valid directly from paired improvement being bounded by both \(Y(a_0)\) and \(T\mathbf1_{B_\sigma}\). |
| Locked-row equivalence | Correct because \(\lvert S_{\mathrm{elig}}\rvert<R_t\iff n_{\mathrm{floor}}>h-1\iff n_{\mathrm{floor}}\ge h\). |
| Binary/UB-CRC threshold | Correct for fractional and integer \((n+1)\delta\), including \(h=0\). |
| UB-CRC deficit | Correct. Matching binary losses give deficit \(R_t-f\), whose ceiling is \(R_t\). |
| Stage-1 immutable indicators | Correct under the plan-uniform conditional i.i.d. assumption and terminal-rank constraint. |
| Sharpness and reversals | Both threshold constructions and both reversal examples are valid under their stated assumptions. |

Sources: `sections/sec3_theory.tex:24–43`, `sections/ec1_proofs.tex:37–53`.

**Midpoint-tree verification.** Independently enumerated all 2,176 triples \(0\le l\le u\le15,\ 0\le m_0\le15\). Zero discrepancies against actual shortest bisection paths.

- \(u<m_0\) requires zero queries.
- \(l\ge m_0\) makes the drop impossible.
- A straddling interval with midpoint below \(m_0\) permits a one-query hit.
- Otherwise both children retain upper endpoints at least \(m_0\), requiring the recursive minimum plus one query.

For every nonterminal interval, \(l\le\mathrm{mid}(l,u)<u\). Both children strictly reduce width. Termination and the lower-bound property follow by induction.

### Theorem 2(ii) and endogenous probing — FAIL in the counterexample

**P1-1.** `sections/sec3_theory.tex:68`, `sections/ec2_counterexamples_prior.tex:9`.

The separable reference-only tooth-edge theorem is sound. Exact Python `Fraction` arithmetic gives the following endogenous-probing expenses.

| \(n\) | Reference cost | Expected fallback penalty | Expected probe cost | Total |
|---:|---:|---:|---:|---:|
| 0 | 0 | 1 | 0 | **1.000000** |
| 19 | 1.52 | 0.954401 | 0.866390 | 3.340790 |
| 20 | 1.60 | 0.961240 | 0.775191 | **3.336431** |
| 21 | 1.68 | 0.967054 | 0.691858 | 3.338912 |

The printed arithmetic for \(\{19,20,21\}\) is correct. **The requested comparison against abstention fails.** The example establishes only a restricted positive-size optimum. At \(n=0\), the contract forces fallback with expense \(1\).

The finite-sample KL example passes independently:

\[
P_{38}=0.0373053626842,\qquad
e^{-38D(0.05\Vert0.001)}=0.003634535924,
\]
\[
e^{-38D(1/38\Vert0.001)}=0.098228145606.
\]

### Theorem 3 and marginal-price counterexample — PASS

`sections/sec3_theory.tex:79–82`, `sections/ec1_proofs.tex:67–69`, `sections/ec2_counterexamples_prior.tex:10`.

The reply-array-, visitation-, and class-conditional expectation assumption is sufficient. The proof correctly applies iterated expectations.

Independent exact enumeration:

| Conditional quantity | Whole | Partial |
|---|---:|---:|
| Expected hit-class steps | \(12/7\) | \(6/7\) |
| Expected miss-class steps | \(4\) | \(31/7\) |
| Expected calls | \(40/7\) | \(37/7\) |
| Expected wall time | \(274/175\) | \(262/175\) |

The three collapse configurations have conditional probabilities \(3/7,3/7,1/7\). Thus

\[
a=6/7,\quad b=3/7,\quad a/b=2,
\]
\[
\mu_{\rm miss}^{\rm marginal}=0.31,\qquad
E[T_P-T_W]=-12/175=-0.48/7.
\]

The counterexample is correct. The noncollapse example also reproduces **228 / 230 / 236** calls.

### Theorem 4 and online attainability — PASS

`sections/sec3_theory.tex:90–107`, `sections/ec1_proofs.tex:107–139`.

The symmetric leave-maximum-out argument, strict exceedance handling, and clipping cases are sound.

| Parameter regime | Attainable event count |
|---|---:|
| \(a<1\) | \(0\) |
| \(a\ge1,\ 0<b<1\) | \(\min\{T_{\rm ex},\max(1,\lceil(a-1)/b\rceil)\}\) |
| \(a\ge1,\ b\ge1\) | \(\lfloor a\rfloor\) |

The three-solution construction works. With costs \(\{1,r,dr\}\), the restricted optimum is \(r\), and the delivered incumbent \(dr\) satisfies

\[
101U=102L_R,\qquad
U/z^\star=1+r_{\rm target}+de.
\]

The high-task clipped loss is \(b+\varepsilon\) or \(1\), respectively. Holding out any high task gives an admissible calibration sum and both strict tail events. Low tasks contribute neither event.

Independent exact-rational testing across 352 parameter configurations, including \(a=1\), \(b=1\), and saturation at \(K=T_{\rm ex}\), produced zero discrepancies for either event.

The reported tail values \(1/3,\ 1/15,\ 1/20\) pass. The \(100\%\) binary-error example at `ec2_counterexamples_prior.tex:6` also passes, including the exact comparison \(10322.2\le10332.6\).

### Proposition 1 and EC Propositions — PASS

`sections/sec3_theory.tex:111–117`, `sections/ec1_proofs.tex:74–101,142–143`, `sections/ec2_counterexamples_prior.tex:7–8`.

- Fixed-contract simultaneous domination preserves the marginal guarantees.
- The archive-dependent purchase/deployment example gives conditional miss probability \(0.20\) and unconditional miss probability \(0.2(0.8)^{59}=3.8312388522\times10^{-7}\). This example concerns an archive-dependent decision. A Stage-1 purchase measurable solely in \(\mathcal H_{\rm trn}\) retains the conditional guarantee.
- Discrete cross-size miss probability is **0.05167801457316126**.
- Continuous cross-size miss probability is exactly **\(3559597/62739600=0.05673604868376592\)**.
- EC.1's depth-\(D\) identities and sharp ratios pass all 5,851 enumerated collapse configurations.
- EC.2's \(2T-H\) argument and \(n=2,k=1\) tightness construction pass. [Allen et al., Algorithm 1](https://www.cs.umd.edu/projects/reucaar/monotonednf.pdf#page=10) supports the next-completion-time rule.
- EC.3 consistently uses \(m_{\rm alg}\) and correctly distinguishes algorithmic cursors from mathematical infeasibility evidence.

## 2. Numerical and symbol audit

### Frozen numerical results — PASS

Independently reconciled all 3,072 individual grades, 96 graph-arm cells, 5,725 available exact loss/severity records, 240 scenario cells, 24 portfolio means, 16 solver DiDs, 32 prefixes, 37 forensic receipts, and six physical stage seals.

All 17 generated table fragments reproduce byte-for-byte. All four regenerated figure PDFs match after excluding PDF creation timestamps.

| Claim | Independent recomputation | Source |
|---|---:|---|
| OOF simulation | 21,238.484651 s | `sections/sec5_empirical_results.tex:30` |
| Outside simulation | 6,163.242263 s | Same |
| Differential | 15,075.242388 s | Same |
| Validation contribution | 7.5376212, 95.79639% | Same |
| Remaining fitting contribution | 0.3307559, 4.20361% | Same |
| Primary saving | −7.8683771 | `:7–23` |
| Gross setup | 10.9500113 | `:36` |
| Ex-post ceiling | −2.3388204 | `:32–36` |
| Required incremental/gross cuts | 32.90158% / 23.64217% | `:36` |
| Grid / SW pooled | 6.3187811 / 6.3195621 | `:38` |
| SW probing wall | 28.2375537 s | `:38` |
| Matched net, \(N=200\) | −0.0148997 | `:38` |
| France Grid / SW | 0.7976149 / 0.4376955 | `:118` |
| France gross / probing wall | 0.3599194 / 4.7639630 s | `:118` |
| France matched net | +0.3551554 | `:118` |

The nine-graph prerecovery sum is \(7996.551956\) s, giving the claimed \(-0.998276\) ceiling. All 24 portfolio means are negative, ranging from \(-32.784905\) to \(-1.429417\).

### France purchase gate — PASS

`sections/sec5_empirical_results.tex:118–123`, `data/paper_truth_ledger.json:13166–13199,13354–13386`.

\[
1.8825943532-1.2794077038=0.6031866495,
\]

\[
0.3606108851-4.6820335025/1000
=0.3559288516>0.25,
\]

\[
0.6031866495+0.3559288516-0.7637052845
=0.1954102165<0.25.
\]

Actual-minus-predicted errors are \(-0.4811012984\) for SW and \(+0.0104112107\) for Retrieval.

| \(N\) | Price ceiling | Realized reference price | Forced-switch net |
|---:|---:|---:|---:|
| 500 | 53.156984 | 422.493952 | −0.488674 |
| 1,000 | 655.812005 | 422.493952 | +0.483318 |

Binary and UB-CRC continuous break-even horizons are 377.581424 and 387.104350. Strict integer break-even horizons are **378 and 388**.

### Grading, ULP forensics and fragility — PASS with qualification

`sections/sec5_empirical_results.tex:43–86,118–133`, `sections/ec5_provenance.tex:5–16`.

| | Unissued | Issued |
|---|---:|---:|
| Overtime | 300 | 0 |
| In-budget | 37 | 2,735 |

This reconciliation uses the exhaustive forensic inventory alongside the report's cell-level overtime counts.

- Grades reproduce **2,674 GOOD / 0 BAD / 61 AMBIGUOUS / 337 UNCERTIFIED**.
- All 37 forensic keys are unique, spanning 14 backend–graph–target combinations.
- All 37 have terminal loss `[0,0]`, 6 have repaired witnesses, and 0 have raw outsourcing.
- Exact inversion range is 1–18 ULPs. Maximum return is 0.36560931 s, maximum residual \(4.00178\times10^{-11}\).
- The penalty crossover is \(P^*=8.23532071\) s.
- The ten HiGHS SW return times sum to 0.4690971002 s.

| Rescued SW cases | Mean score difference | Result |
|---:|---:|---|
| 7 | +0.0929370 | Cold ahead |
| 8 | −0.0006664 | SW ahead |
| 10 | −0.1878732 | SW ahead |

The ten-case result is **5.38352799 versus 5.57140121**, matching `tables_gen/tab3b_reversal_rows.tex:7`.

The remaining fragility results also pass:

- \(0/32\) one-sided 95% upper endpoint is 8.93682%.
- France single-observation penalty is at least 0.9238220, exceeding 0.9058120.
- R05 predicted fixing is 12.69444%, below 15%.
- Four-graph SW DiD is −0.0476392. Dropping R05 gives **+0.8129132**.
- Screening concentration on R08 and Sioux is 99.24614%.

### Remaining numerical findings

**P2-2.** `sections/sec4_policies_protocol.tex:17` reports an average of 19.03 distinct bootstrap records. This is the theoretical expectation \(20(1-0.95^{59})\). Deterministic replay of the frozen index draws using `../src/benchmarks/first_delivery_runner.py:535–569,583` gives an empirical average of **11,381/600 = 18.96833**.

**P2-3.** `sections/sec5_empirical_results.tex:30,120` attributes full-precision sums and forecast errors to EC.8B. The displayed columns in `tables_gen/ec7b_training_rows.tex:1–10` sum to 21,238.4 and 6,163.2. The table also omits the Retrieval error. The underlying JSON supports the manuscript's numbers.

**P2-4.** `sections/sec5_empirical_results.tex:80` presents unique differences for partial ULP rescue without specifying the rescued subset. Exhaustive enumeration gives:

- \(k=7\): \([0.0928521,0.0929866]\).
- \(k=8\): \([-0.0007303,-0.0006315]\).

The quoted values are subset averages. The ranking conclusions hold for every subset.

**P2-5.** `main.tex:65`, `sections/sec6_conclusion.tex:5` conflate denominators. The same-arm result holds on all ten primary graphs, while 8/240 repriced cells switch. Only 10 of the 37 forensic receipts enter the pooled HiGHS SW reversal.

**P2-6.** `sections/ec5_provenance.tex:36` attributes 51 dispatch increments and 18 launches to Stages 2–6. `data/R13_P2_AND_P2A_TRACKER.md:28–34` establishes these totals across **all six stages**. Stages 2–6 contain 17 shards, 33 waits and 50 increments.

### Physical ledger and prior studies — PASS

The six stage increments are \(11358,12328,448,19300,4084,67\) core-seconds. All internal seal hashes and parent links reconcile.

\[
38739+47585=86324,
\qquad 86324/100800=85.63889\%.
\]

The gate projections reproduce 102,717.79602 and 89,636.19735 core-seconds. The source for the failed-shard duration, `../experiments/OR_UPGRADE_PREREGISTRATION.md:174`, records 8,502.995277 s and exit 137.

The prior studies at `sections/ec2_counterexamples_prior.tex:33–60` also reconcile against the separate sibling `../replication_package/data/` archives. The eight-block means are −0.46739378 and −0.72755514. The simultaneous sensitivity interval is \((0.00536401992,0.01510098710)\), with mean boundary 0.05317974623.

### Symbols and cross-references

The active manuscript passes the requested symbol checks apart from P2-1.

- Bare \(F\) denotes the full-domain index. Subscripted \(F_j,F_{\rm lead},F_{\rm trn}\) remain separately defined.
- \(S_{\rm inc}\), \(c_e^{\rm fix}\), \(\rho\), and \(\bar d_{\rm miss}\) have distinct uses.
- All **154 references resolve to 65 unique labels**.
- All **321 internal PDF links resolve**.
- Tables 1–4, Figures 1–4, and EC Tables EC.1–EC.12 have consistent active labels.

The literal repository-wide scan contains 41 `.tex` files. Twelve inactive numbered draft files introduce ten undefined citation keys and eight duplicate labels. These drafts are excluded from `main.tex:74–79,95–99` and the submitted source ZIP. They do not break the active compilation.

## 3. Citation and attribution audit

**47/47 cited · 0 uncited · 0 undefined · 47 bibliography entries.**

| Attribution | Finding |
|---|---|
| `felli1998` | The decision-change decomposition at `sec1_intro_lit.tex:55` is supported by [Felli and Hazen](https://pubmed.ncbi.nlm.nih.gov/9456214/). |
| `allen2017` | The cumulative-plus-next-price interleaving attribution is accurate. [Original algorithm](https://www.cs.umd.edu/projects/reucaar/monotonednf.pdf#page=10). |
| `neumaier2004` | Safe numerical bounding attribution is accurate. [Published article](https://link.springer.com/article/10.1007/s10107-003-0433-3). |
| `cauchois2024weak` | The minimum weak-set score supports the ideal retention construction. [Algorithm 1, equation 5](https://jmlr.org/papers/volume25/23-0253/23-0253.pdf#page=9). |
| `yu2026partial` | Exact rank stopping, adaptive coverage, and amortization are supported. The 58.93% to 0.088% figures concern query savings. [Paper and Table 9](https://arxiv.org/pdf/2610.10829#page=39). |
| `cvf2026` | The 5,500–20,000 label-only payback range is supported by the [mirrored public author responses](https://acceptodds.com/papers/iclr2027-45523). Direct OpenReview access returned a browser verification challenge. |

**P2-7.** `sections/sec1_intro_lit.tex:47` groups Felli and Hazen under fixed-price queries, known step prices, and query-cost optimization. Their paper analyzes expected value of perfect information through decision changes and payoff gains. The fixed-price query characterization overextends that attribution.

**P2-8.** `references.bib:85` gives the fourth author of `han2023` as Xiangyi Zhou. The [original author list](https://arxiv.org/abs/2302.05636) gives **Xiang Zhou**.

## 4. Replication and adversarial mutation audit

### Clean verification — PASS

Executed `python3 verify_replication.py` in `/tmp/codex_r2_rep`.

**Exit code 0.** All 15 manifest-covered files, 17 generated table fragments and four generated PDFs passed the supplied verifier.

The actual manifest is `SHA256_MANIFEST.json`. For report mutations, I also refreshed the ledger's `source_report_sha256` and its manifest digest. This was necessary to reach semantic assertions beyond `verify_replication.py:43`.

### Six principal mutations — FAIL

| Single-field mutation | Exit | Result |
|---|---:|---|
| First receipt `ulps_l_over_u` 2 → 3 | 1 | PASS |
| First receipt `overtime` false → true | 1 | PASS |
| Individual grade GOOD → BAD | 1 | PASS |
| One graph scenario difference +0.01 | 1 | PASS |
| Remove `%%EOF` from generated Figure 1 | **0** | **FAIL** |
| Table 3B value 5.3835 → 5.3836 | **0** | **FAIL** |

The final two mutations are silently overwritten during regeneration at `verify_replication.py:277–279`. Injecting the same corruptions immediately **after** regeneration correctly produces exit 1 at lines 284 and 289.

Additional independent mutations establish the exact semantic coverage.

| Additional mutation | Exit |
|---|---:|
| Duplicate forensic key | 1 |
| Individual `first.loss` upper endpoint | 1 |
| Individual `terminal.loss` upper endpoint | 1 |
| Duplicated `terminal_loss_bracket` endpoint | **0** |
| Individual `service_sec` +0.1 | **0** |
| Individual `loss_exact` endpoint | **0** |
| Double one `l_minus_u_verified` value | **0** |
| Change `outsource_total` from 0 to 1 | **0** |

**P1-2. Replication coverage is materially overstated.**

`sections/ec5_provenance.tex:39` claims verification of all supplied summary and forensic receipt fields. The successful semantic mutations disprove that claim.

Further, `main.tex:85`, `README.md:7,26` and `verify_replication.py:199–275` overstate theoretical coverage. The verifier omits the new endogenous-probing and marginal-price counterexamples, along with the 100%-binary-error construction.

The clean archive's values independently reconcile. These defects concern what the verifier certifies and detects.

## 5. Anonymity, source ZIP and PDF compliance

### Archive integrity — PASS with one qualification

Scanned all 16 replication ZIP entries and all 37 manuscript-source ZIP entries, including archive comments, JSON strings, Python sources, PDF metadata and embedded text.

- No submitting-author name, username, `/home/` path, `966bc6a9`, `source_commit`, or project Git commit SHA was found in either archive.
- The repository ledger contains `source_commit` at `data/paper_truth_ledger.json:4`. The packaged ledger correctly removes that field and otherwise matches.
- The manuscript ZIP contains no auxiliary compilation files, draft manuscripts, raw ledgers or temporary files.
- The Sioux Falls version identifier in `references.bib:271` is a third-party dataset citation.

**P2-9.** `replication_package.zip!/data/stage_seals/v2_import_manifest.json:1`, at `recovery_graph_evidence.claim_text`, retains `node001`, a precise Unix timestamp and a 64-character claim digest. This is residual infrastructure linkability, although it does not directly identify the submitting authors.

### Page split — PASS

| Document | Physical pages | Limit |
|---|---:|---:|
| Main, including references | **28** | 29 |
| Electronic Companion | **19** | 24 |
| Total | **47** | — |

EC begins on physical page 29. The final page is `ec19`.

### Rendered evidence completeness — FAIL

**P1-3. Four tables lose substantive information outside the PDF page boundary.**

| PDF page | Table | Missing evidence |
|---:|---|---|
| 20 | 3 | Backend identifiers and metric labels |
| 22 | 4 | Contract identifiers and every graph identifier in Panel B |
| 44 | EC.6 | Graph identifiers and **50 of 80 Panel A score cells**, with corresponding grade columns affected |
| 45 | EC.8 | Leading characters of graph identifiers |

Sources:

- `sections/sec5_empirical_results.tex:45–67,93–115`
- `sections/ec4_full_tables.tex:29–61,75–97`
- `informs4.cls:2449–2476`

This is measurable evidence loss. On page 44, the R02 label occupies horizontal coordinates approximately \(-214.5\) to \(-201.2\) points, while its Cold score occupies \(-178.3\) to \(-160.3\). The visible page spans \(0\) to \(612\) points.

The generated numerical fragments are correct. Their rendered presentation omits those values from the visible submission.

## Final defect inventory

| Severity | Count | Items |
|---|---:|---|
| **P0** | **1** | False Theorem 1 inequality and unsupported exclusive menu-expansion conclusion |
| **P1** | **3** | Interior-size counterexample fails against abstention, incomplete semantic replication verification, substantive PDF table clipping |
| **P2** | **9** | Baseline notation collision, bootstrap mean, EC.8B evidence mismatch, rescue-subset precision, denominator conflation, dispatch-stage totals, Felli attribution, Han author metadata, residual infrastructure linkability |

The sealed 3,072-evaluation cohort and its principal economic conclusions survive independent reconciliation. The mathematical and submission-artifact defects prevent a passing decision.

**VERDICT: FAIL**