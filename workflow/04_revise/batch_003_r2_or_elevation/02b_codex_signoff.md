**10/13 defects closed. Remaining defects — P0 = 0 / P1 = 1 / P2 = 2.**

| ID | Result | Independent verification |
|---|---|---|
| P0-1 | PASS | Equations (7)–(8) establish independent bounds. Initial-menu optimality and downward tightening are correctly qualified. |
| P1-1 | PASS | Exact `Fraction` enumeration confirms \(n=20\) is the unique global minimizer. |
| P1-2 | **FAIL** | Clean verifier exits 0. All 14 requested mutations are rejected, but verification scope remains overstated. |
| P1-3 | PASS | Main **29** pages, EC **20** pages. All 29,377 words within margins. All 163 generated table rows recovered. |
| P2-1 | PASS | Baseline \(\mu_{m_0}\) and cutoff-zero \(\mu_0\) consistently distinguished. |
| P2-2 | PASS | Expectation 19.0301095. Frozen replay \(11,381/600=18.968333\). |
| P2-3 | **FAIL** | `sec5_empirical_results.tex:124` still attributes −0.4811 to EC.8B, which displays only −0.481. |
| P2-4 | PASS | All 120 seven-rescue and 45 eight-rescue subsets reproduce both stated ranges. |
| P2-5 | PASS | Correctly distinguishes 10/37 forensic cases, 10/10 primary identical arms and 8/240 repriced switches. |
| P2-6 | PASS | Six stages \(51=33+18\). Stages 2–6 \(50=33+17\). |
| P2-7 | PASS | [Felli and Hazen](https://pubmed.ncbi.nlm.nih.gov/9456214/) separately classified under decision-change EVPI. |
| P2-8 | PASS | Fourth author confirmed as [Xiang Zhou](https://arxiv.org/abs/2302.05636). |
| P2-9 | **FAIL** | Original claim identifiers removed. 47/47 bibliography entries, zero BibTeX warnings. Four persistent LaTeX font-warning messages remain. |

### Exact P1-1 verification

| \(n\) | Expected expense |
|---:|---:|
| 0 | 20.000000 |
| 19 | 3.340790 |
| **20** | **3.336431** |
| 21 | 3.338912 |
| 39 | 4.637228 |
| ≥42 | ≥3.360000 |

Every integer through 42 was checked using exact rational arithmetic. Reference cost alone excludes every larger size.

### Remaining blockers

- **P1-2** — `verify_replication.py:89–94` accepts deletion, nullification and a \(10^{-13}\) mutation of an existing exact-loss endpoint. All three supplemental tests exited 0 after checksum refresh. Only 5,725/6,144 loss records contain exact fields. Lines 289–315 also omit the binary-error violation check and substitute hard-coded totals for marginal-price verification. `ec5_provenance.tex:39`, `main.tex:85` and `README.md:7,26` consequently overstate coverage.
- **P2-3** — The full-precision archive supports −0.4811012984. The remaining Screened-Whole attribution needs the same precision qualification already applied to Retrieval.
- **P2-9** — Fresh isolated compilation reproduces three font substitutions and one summary warning (`main.log:855,859,863,1225`). The replication ZIP also retains the excluded recovery manifest's SHA-256 fingerprint, distinct from the removed claim digest.

All work was read-only on the repository. Replication and compilation tests ran in `/tmp`. No scientific cohort was rerun.

**VERDICT: FAIL**