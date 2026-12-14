VERDICT: **FAIL**  
P0_COUNT: **1**  
P1_COUNT: **2**

**54 of 55 original findings are closed.** B1 Finding 39 remains open. Two additional reporting defects were identified, one P0 and one P1.

All 63 previously inward-rounded endpoints are corrected. The bibliography, specified anonymity checks, Table 5 column separation and protected Git diff pass.

## 1. Mode B1 — individual verification

`S01`–`S09` denote numbered manuscript sections, `T` denotes tables, `EC` denotes companion tables, and `GEN` denotes `generate_figures_and_tables.py`.

| ID | Severity | Status | Current verification evidence |
|---|---|---|---|
| 01 | P0 | CLOSED | S07:15, S09:294 — 21 Holm contrasts, primary challenger, five adverse groups, four vetoes and numerical guard restored. |
| 02 | P0 | CLOSED | main.tex:64, S01:29, S07:39 — 0/17 Student passes and three favorable class estimates distinguished. See N1 below. |
| 03 | P0 | CLOSED | S07:29, S09:295 — zero joint-power lower bounds correctly reported. |
| 04 | P0 | CLOSED | S07:32 — exposure-dependent log-duration drift restored. |
| 05 | P0 | CLOSED | S07:32 — regression allocations correctly separated into 3,584 fitting and 512 finalist calls. |
| 06 | P0 | CLOSED | T4:22,28, EC3:24,31, GEN:646,679,784,816 — timed-primary exception restored. |
| 07 | P0 | CLOSED | S07:38,51 — independently reproduced 50,504.87 evaluations/s. |
| 08 | P0 | CLOSED | S07:38, S08:15 — setup overhead and fallbacks reported separately. |
| 09 | P0 | CLOSED | S07:45, S08:15 — fitting and total-online denominators distinguished. New policy-attribution defect N1 remains. |
| 10 | P0 | CLOSED | S07:47,51, S08:15 — development-grid and population-frontier distinction restored. |
| 11 | P0 | CLOSED | S03:100, S06:32–36 — expected named risk, empirical estimate and simultaneous event distinguished. |
| 12 | P0 | CLOSED | S01:27, S02:9, S06:36, S08:12 — causal attribution to geometry alone disclaimed. |
| 13 | P0 | CLOSED | S03:127, S06:36, S08:12 — full-inheritance bracket separated from partial-inheritance sensitivity. |
| 14 | P0 | CLOSED | S08:13 — \(M=48\) qualification and unresolved \(M=12,H=64\) cells restored. |
| 15 | P0 | CLOSED | S06:44, S08:14 — primary parameters, price and named/analytical payback brackets restored. |
| 16 | P0 | CLOSED | T5:7–19 — three outcome measures occupy separate columns in source and PDF. |
| 17 | P0 | CLOSED | S06:9 — cyclic allocation with at most one call difference. |
| 18 | P0 | CLOSED | T2, EC1, EC2 — all 63 original endpoints corrected. |
| 19 | P0 | CLOSED | T2:11,16, GEN:532–533,564,569 — opposite endpoints and conservative gain \(0.282385\) verified. |
| 20 | P0 | CLOSED | T5:15, S06:26,33, GEN:331 — supported loss \(0.055697\), conservative figure label \(0.0556\). |
| 21 | P0 | CLOSED | GEN:334 and Figure 3 PDF — upward-rounded cutoff \(0.2043\). |
| 22 | P0 | CLOSED | S09:285, EC2:3,23 — nine selected rows identified within 240 delayed rows. |
| 23 | P0 | CLOSED | S06:11, S09:296 — 32 draft outcomes per risk, 256 decoder outcomes per archive size, zero official exposure. |
| 24 | P0 | CLOSED | GEN:146 and Figure 1 PDF — inheritance probability correctly labeled. |
| 25 | P0 | CLOSED | S03:76, GEN:178,764, EC2:23 — positive-gain condition and impossible-payback branch restored. |
| 26 | P0 | CLOSED | S03:46,57,75, S09:172 — integrability and independence from all task information restored. |
| 27 | P0 | CLOSED | S04:34 — normalized depth \(r^\star/\sqrt B\) restored. |
| 28 | P0 | CLOSED | S04:75–78, S09:137 — full admissible divisor grid specified. |
| 29 | P0 | CLOSED | S05:26–31, S09:239 — iid ratios, independence and fixed working shape restored. |
| 30 | P0 | CLOSED | S09:184 — double-miss independence and variance \(e^{\sigma b}\) corrected. |
| 31 | P0 | CLOSED | S09:198 — 254 signed rivals across 127 other supports. |
| 32 | P0 | CLOSED | S09:200,272 — normalized net value and \(c=O(t)\) localization restored. |
| 33 | P1 | CLOSED | S07:15 — calibrated and signed states distinguished. |
| 34 | P1 | CLOSED | S07:15 — unsupported exploratory comparison removed. |
| 35 | P1 | CLOSED | S07:32 — 1,350 calibration observations and 1,350 randomized comparisons separated. |
| 36 | P1 | CLOSED | EC3:31, GEN:816 — class, DAG and bootstrap statistics distinguished. |
| 37 | P1 | CLOSED | S03:9,15,102, S04:22 — observed designs, hypothesis-common scales and fixed MAP ties. |
| 38 | P1 | CLOSED | S04:3,34,86–92, S08:15 — signal, feasibility, conditional-design and moment-score qualifications restored. |
| 39 | P1 | **OPEN** | S05:3 — replication-design theorems still incorrectly assigned a binary-variance CVaR requirement. |
| 40 | P1 | CLOSED | S06:9,32, S09:200 — matched test, \(a_0(L)\) and optimistic crossing convention defined. |
| 41 | P1 | CLOSED | S03:76,96, S06:9, S09:184,234 — identified symbol collisions resolved. |
| 42 | P1 | CLOSED | S09:196,260 — conditional error and normalized score defined. |
| 43 | P1 | CLOSED | S04:15, S09:306 — common likelihood normalization restored. |
| 44 | P1 | CLOSED | S06:47, S09:296 — zero-based indexing and fixed-grid certification scope restored. Original utility limitations remain documented in the release manifest. |

## 2. Mode B2 — citation verification

All eleven findings were checked against the current BibTeX entries, manuscript citation contexts and compiled bibliography.

| ID | Citation key | Status | `.bib` lines | TeX locations | `.bbl` lines |
|---|---|---|---:|---|---:|
| P0-1 | `binois2018` | CLOSED | 23–32 | S02:6, S09:330 | 42–54 |
| P0-2 | `sun2011` | CLOSED | 12–21 | S02:6, S09:330 | 187–190 |
| P0-3 | `keslin2025` | CLOSED | 155–164 | S02:9, S09:336 | 114–118 |
| P0-4 | `bertsimas2006persist` | CLOSED | 188–197 | S02:15, S09:340 | 28–40 |
| P0-5 | `vanpeteghem2014` | CLOSED | 307–316 | S02:15, S07:26 | 198–203 |
| P1-1 | `wang2016wsc` | CLOSED | 297–305 | S02:6, S09:328 | 205–209 |
| P1-2 | `ning2025` | CLOSED | 78–87 | S02:12, S09:322 | 156–160 |
| P1-3 | `lee1996` | CLOSED | 67–76 | S02:12, S09:322 | 134–137 |
| P1-4 | `barendse2020` | CLOSED | 275–284 | S02:15, S09:348 | 23–26 |
| P1-5 | `rothery2020` | CLOSED | 253–262 | S02:15, S09:350 | 179–185 |
| P1-6 | `agrawal2023` | CLOSED | 328–336 | S02:12, Lu alone at S07:7 | 6–9,149–154 |

**Bibliography integrity passes.**

| Check | Result |
|---|---:|
| Unique cited keys | 36 |
| Unique BibTeX keys | 36 |
| Compiled bibliography entries | 36 |
| Citation commands / key occurrences | 70 / 76 |
| Missing / uncited / duplicate keys | 0 / 0 / 0 |
| Stale compiled entries | **0** |
| Superseded `heath2020` / `vanhoucke2016` keys | 0 |

The previously stale Cohen DOI, Katsevich journal publication and Yang proceedings pagination are corrected in `main.bbl` and `main.pdf`. All 26 checked build-input hashes match `main.fdb_latexmk`.

## 3. Exact Decimal interval verification

I parsed the frozen JSON numbers directly into `Decimal`, reconstructed the original inward-rounding inventory, and compared every displayed risk, gain and net-value endpoint against directed `ROUND_FLOOR` and `ROUND_CEILING` quantization.

| File / quantity | Endpoints checked | Originally inward | Remaining inward | Status |
|---|---:|---:|---:|---|
| T2 primary risks | 12 | 7 | 0 | CLOSED |
| EC1 stochastic risks | 58 | 29 | 0 | CLOSED |
| EC2 analytical gain | 18 | 5 | 0 | CLOSED |
| EC2 named gain | 18 | 3 | 0 | CLOSED |
| EC2 analytical net value | 18 | 10 | 0 | CLOSED |
| EC2 named net value | 18 | 9 | 0 | CLOSED |
| **Total** | **142** | **63** | **0** | **CLOSED** |

The reconstructed original inventory agrees exactly with all 26 lower and 37 upper endpoint locations in the initial audit. All 142 current endpoints match the required directed decimal values.

| Additional numerical verification | Result |
|---|---|
| Seven generated tables reproduced in memory | 7/7 byte-identical |
| Study 1 Table 3 numerical entries | 60/60 matched |
| Study 2 Table 4 and EC.3 rows | 12/12 and 17/17 matched |
| Study 2 Student upper limits | 34/34 reproduced |
| Study 3 stochastic risks | 29/29 matched |
| Study 3 charged calls | 163,053,568 |
| Advance decisions | 240/240 matched |
| Advance basis counts | 90 / 90 / 60 |
| Gain / loss / unresolved counts | 48 / 77 / 115 |
| Delayed economics | 240/240 matched, both comparator types |
| Exact rational moment scores | 30/30 matched |
| Winning depths | Gaussian (8,8,16), Laplace (4,8,8) |
| Minimum supported gain / loss | 0.282385 / 0.055697 |
| Primary named / analytical payback | [3,3] / [3,4] |

## 4. Anonymity, compilation and frozen-science integrity

| Check | Status | Evidence |
|---|---|---|
| Generator supplement path warning | CLOSED | GEN:29–50 uses relative manuscript and ledger paths. Zero `/home/` occurrences. |
| TeX double-blind anonymity | CLOSED | All 18 TeX files scanned. Only anonymous author placeholders identified. |
| Compiled PDF anonymity | CLOSED | Empty author metadata and blinded manuscript headers. |
| `main.bbl` freshness | CLOSED | All 36 compiled references reconciled with current source metadata. |
| Broken references or symbols | CLOSED | 90 unique labels, 248 references, zero unresolved references or missing-character diagnostics. |
| Table 5 `P0-W5` | CLOSED | Seven columns, including three distinct outcome columns, confirmed in source and PDF. |
| Protected Git status | CLOSED | All 59 protected tracked files clean. |
| Protected working-tree diff | CLOSED | Empty against `fceb0cc16f372409a094aada56deffe818d939b8`, exit 0. |
| Protected cached diff | CLOSED | Empty against the same commit, exit 0. |

**Packaging caution, outside the specified anonymity scan.** Local build records contain username paths at `paper/main.fls:1`, `paper/main.fdb_latexmk:11` and `paper/main.log:920`. Exclude these build records from any anonymous distribution.

## 5. Remaining and newly identified defects

### N1 — P0 — Fixed-call and wall-clock comparisons conflated

**Locations**

- `paper/sections/01_introduction.tex:29`
- `paper/sections/08_discussion_conclusion.tex:15`

The introduction extends the matched wall-clock comparison to direct regression and nominal schedules. Only `TimedPrimary` and `TimedRace` participated in that comparison.

The discussion assigns the fixed-call off-menu fractions to Wall-Clock Transfer. The timed policy experienced early termination and averaged 4,007.2533 calls, whereas the fixed-call allocation uses 4,096.

The frozen per-budget timed means are 3,875.2711, 4,050.4889 and 4,096.0000. Under the producer's batch-level stopping rules, the reported 85.7% and 66.7% cannot simultaneously describe realized timed execution.

**Ground truth**

- `workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/mmlib_dev_results/mmlib_dev_summary.json:7790,12997,18203,23409,46279–46293`
- `src/metaprior_mmlib/dev_gate.py:268–305,355–368,390–405,430–448`

**Required fix:** Restrict the regression and nominal results to the fixed-call evaluation. Report the timed comparison separately as TimedPrimary versus TimedRace. Attribute \(4,608/5,376=85.71\%\) and \(4,608/6,912=66.67\%\) explicitly to the planned fixed-call Primary Archive Transfer allocation.

This is counted once as a policy-attribution regression. The original denominator correction in Finding 09 is retained.

### B1-39 — P1 — Replication-design theorem scope remains incorrect

**Location:** `paper/sections/05_statistical_boundaries.tex:3`

The opening statement still assigns Gaussian replicates and binary-variance CVaR loss jointly to the crossover and Section 4 replication-design theorems.

The replication-design results concern Gaussian sample-variance experiments, Hellinger affinity and MAP support error. They do not require a CVaR objective.

**Ground truth:** `docs/theory_proofs_v1.md:35–43,168–174,291,613–627,684`

**Required fix:** Assign binary-variance CVaR loss exclusively to the constructive crossover environment. Retain the Gaussian sample-variance assumptions for Section 4 and general integrable-regret scope for Proposition 1.

The remaining components of Finding 39 are correctly resolved at lines 46 and 50.

### N2 — P1 — Incomplete cutoff-rounding specification

**Location:** `paper/sections/06_study3_acquisition_interior.tex:15`

The methodology states that crossing cutoffs round upward without specifying the opposite direction required for material-loss cutoffs.

The registered unrestricted loss threshold is \(0.9836053888137749\). Its displayed value at line 33 correctly rounds downward to \(0.9836\).

**Ground truth:** `docs/study3_preregistration.md:154`, `src/metaprior_study3/summary.py:175–179`, `study3_summary.json:36975–36976`.

**Required fix:** Specify that lower interval endpoints and material-loss cutoffs round downward, while upper interval endpoints, material-gain cutoffs and point crossings round upward. Preserve the existing numerical values.

---

**Final disposition:** One P0 and two P1 reporting defects remain. The frozen numerical results, primary reversal, economic brackets, citation corrections, Table 5 separation and protected science integrity all pass verification.

**Read-only compliance:** No files were edited, created, regenerated or deleted. All numerical reconstruction and table comparisons ran in memory. No simulations, confirmation evaluations or manuscript compilation were performed.