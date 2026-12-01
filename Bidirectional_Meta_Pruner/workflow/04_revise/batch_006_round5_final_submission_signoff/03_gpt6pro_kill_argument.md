YAML

`p0_count: 0
p1_count: 3
submission_ready: false
or_desk_reject_risk: medium
new_experiments_required: false`

| Round-4 gate | Status | Verification at 031e04f0 |
| --- | --- | --- |
| **P1-1 · Theorem 4(b), p. 13** | **OPEN** | The first-hit fallback now matches the calibration scan. The post-theorem remark still claims a guarantee at $\epsilon+10^{-12}$ for the implemented rule. A terminal branch can issue the primary deterministic certificate at $\epsilon+10^{-9}$. |
| **P1-4 · Eqs. (8)–(9), Theorem 2(a), pp. 10–11** | **CLOSED** | Eq. (8) uses $10^{-12}$ coordinate padding and includes the nearest binary set. Eq. (9) uses $10^{-9}$ for pair and total bounds. Theorem 2(a) uses $(u,v)$. These match the pinned implementation. [Coordinate and aggregate predicates](https://github.com/erzhu419/KG_op/blob/031e04f0efcd734c949079c738947ef53df932d0/Bidirectional_Meta_Pruner/src/stalactite/explicit_cuts.py#L1390-L1425) |
| **P1-6 · Theorem 3(c), p. 12** | **CLOSED** | The text correctly labels $L_R(t)>(1+r_{\rm cut})U_{\rm full}(B_0)$ sufficient. Since $U_{\rm full}(B_0)\ge z^\star$, every feasible solution remaining in the restricted region then exceeds $(1+r_{\rm cut})z^\star$. |
| **P1-7 · Table EC.11, p. 42** | **CLOSED** | All 34 finite allocation crossovers, both dashes, and both probes-versus-Witness crossovers reproduce. At 100% training allocation, Archive 0 gives **2,135.1** incremental and **5,688.8** full versus Cold. Archive 1 gives **3,797.8** net versus NN. |
| **P1-8 · Abstract, §§1, 7.1, 7.3** | **CLOSED** | Pages 1–2 condition the single-witness claim on a lower-scoring alternative. Page 24 confines zero observed BAD certificates to the tested blocks. Page 27 weighs the realized $B_0$ guarantee against latency and nonissuance. |
| **P1-9 · Reviewer package, pp. 28, 43** | **OPEN** | The clean command emitted eight CSVs and six figure files, checked all six diagnostics, and reconciled 229 receipts to **44.92602643 h**. Removing a diagnostic or corrupting the receipt total caused failure. Changing a primary Table 2 result or replacing the manifest with duplicate entries still produced a successful exit. |

**Hold submission at this commit.** Four of the six prior gates close. The third P1 is a separate numerical defect in Tables EC.9–EC.10 that predates Round 5 and is now directly verifiable from the packaged archive means. I matched the attached PDF and all 12 bundled manuscript sources to the pinned commit. The 43-page PDF has 30 counted main pages and 11 EC pages, within the journal’s regular-manuscript limits. I found no identifying username, host path, or public commit SHA in the reviewer package or PDF. main_round5.pdf 01_manuscript_r5_bundle.txt [Operations Research](https://pubsonline.informs.org/page/opre/submission-guidelines?utm_source=chatgpt.com)

### Three blocking corrections

**1. Scope the executable guarantee to the actual stopping branches.** On p. 13, the calibration checks and live callback use $10^{-12}$. The terminal deterministic check uses $10^{-9}$, and the Study 2 runner accepts its receipt as primary. For example, with $\epsilon=0.02$, $L=z^\star=100$, and $U=102.00000005$, the terminal check accepts a true gap of $0.0200000005$, above the claimed $0.020000000001$. This is a counterexample to the implementation remark. The exact-predicate theorem itself survives. **Minimal fix:** give the callback guarantee at $\epsilon+10^{-12}$ and the combined in-budget guarantee at $\epsilon+10^{-9}$, under the stated exchangeability and common-prefix premises. [Terminal receipt and primary selection](https://github.com/erzhu419/KG_op/blob/031e04f0efcd734c949079c738947ef53df932d0/Bidirectional_Meta_Pruner/src/baselines/conformal_early_stopping.py#L1161-L1206) · [Study 2 receipt consumption](https://github.com/erzhu419/KG_op/blob/031e04f0efcd734c949079c738947ef53df932d0/Bidirectional_Meta_Pruner/experiments/run_optionc_study2_confirmation.py#L1840-L1856)

**2. Make the reviewer command check what it reports.** In a disposable copy, adding one second to the 48 MMCN CS-WarmLocPred discovery values changed the emitted Table 2 discovery saving from **5.590533 to 6.590533 s** and $t$ from **7.580100 to 8.935981**. The command still reported that all 13 primary checks passed. It computes the components but checks only their aggregate Holm results and selected Welch quantities. A second copy containing 2,131 repetitions of the manifest’s first valid line also passed. The pristine manifest does contain the correct 2,131 entries.

**Minimal fix:** compare all 13 component estimates, test statistics, and $p$-values against the sealed component records, using relative precision for small $p$-values. Pin the digest of the supplied manifest and reject duplicate paths. In EC.7 and README §1 item 7, narrow the Study 1 audit claim to the quantities actually checked, or add the missing EC.3 and EC.6 comparisons. The 144-target recomputation of $p=0.4419$ passes. reproduce_all_tables_and_figures.py README(4).md

**3. Correct the archive-specific ID means in Tables EC.9–EC.10, p. 41 (ec9).** Of 320 numeric entries checked in these two tables, **13 disagree**, all in the archive-specific ID $Y_{\rm primary}$ columns. The largest discrepancy reverses the archive ordering for MCNF CS-Cold. Generate these columns from the packaged unrounded means and round once for display. [Pinned archive means](https://github.com/erzhu419/KG_op/blob/031e04f0efcd734c949079c738947ef53df932d0/Bidirectional_Meta_Pruner/replication_package/data/study2_per_archive_id_means.json)

| Table | Arm | Printed Arch 0 / Arch 1 (s) | Correct Arch 0 / Arch 1 (s) |
| --- | --- | --- | --- |
| EC.9 · MMCN | LP-Thresh-1e-4 | 8.27 / 8.27 | **8.26 / 8.28** |
| EC.9 · MMCN | OptSet-LPThresh | 20.95 / 20.98 | **20.94 / 20.99** |
| EC.9 · MMCN | CS-Cold | 21.21 / 21.24 | **21.17 / 21.29** |
| EC.10 · MCNF | LP-Thresh-1e-4 | 17.37 / 17.37 | **17.34 / 17.40** |
| EC.10 · MCNF | OptSet-LPThresh | 23.30 / 23.38 | 23.30 / **23.39** |
| EC.10 · MCNF | CS-Cold | 23.35 / 23.38 | **23.88 / 22.84** |
| EC.10 · MCNF | OptSet-Coord-EB+B0 | 28.71 / 28.74 | **28.55 / 28.89** |

The pristine inputs reproduce all 13 primary components, all four secondary contrasts, all four Holm rejections, and the protected arm’s **191 GOOD, 0 BAD, 0 AMBIGUOUS, 97 uncertified**. All three corrections can be completed from the sealed evidence.
