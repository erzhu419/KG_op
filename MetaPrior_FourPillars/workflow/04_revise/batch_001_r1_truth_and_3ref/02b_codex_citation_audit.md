**VERDICT: FAIL**  
**P0_COUNT: 5**  
**P1_COUNT: 6**

All 36 references genuinely exist. The failure arises from substantive citation-attribution errors. The current bibliography contains no fabricated references, incorrect DOI-to-paper mappings, missing citation keys, or uncited entries.

The audit was strictly read-only. No files were modified or regenerated.

## 1. Coverage and integrity

| Check | Result |
|---|---:|
| BibTeX entries | 36 |
| Unique bibliography keys | 36 |
| Unique cited keys | 36 |
| Citation commands | 65 |
| Individual key occurrences | 74 |
| `\citet` / `\citep` commands | 45 / 20 |
| Missing / uncited / duplicate keys | 0 / 0 / 0 |
| DOI / publisher / arXiv verification records | 30 / 4 / 2 |
| Table EC.4 rows inspected | 15/15 |
| Incorrect BibTeX entry types | 0 |
| KEEP / FIX / REPLACE / REMOVE | 25 / 10 / 1 / 0 |

Counts use distinct affected references. Repeated occurrences of the same defect are counted once. P1 includes five metadata or key corrections and one minor citation-scope correction.

I compared the current `references.bib` against the JSON **`api` objects**, accounting for the older bibliography snapshots stored in its `bib` objects. I also checked §8 of `theory_proofs_v1.md`, publication records, original papers, and the existing compiled citation output.

## 2. Full 36-entry audit

In the following table, `L` denotes `02_literature.tex`, `S` denotes `07_studies1_and_2.tex`, and `EC` denotes `09_electronic_companion.tex`. Numbers identify source lines.

| Key | Layer1 (Exist) | Layer2 (Meta) | Layer3 (Context) | Action | Notes |
|---|---|---|---|---|---|
| `ankenman2010` | [PASS](https://doi.org/10.1287/opre.1090.0754) | PASS | PASS | KEEP | L6. Intrinsic and extrinsic uncertainty, replication allocation. |
| `sun2011` | [PASS](https://doi.org/10.1287/opre.1110.0932) | PASS | **P0** | FIX | L6. Bounded inner replication is correct. Subsequent fixed-sign prediction characterization is unsupported. EC328 correct. |
| `binois2018` | [PASS](https://doi.org/10.1080/10618600.2018.1458625) | PASS | **P0** | FIX | L6, EC328. Replicated heteroscedastic GP inference incorrectly credited with the 2019 lookahead method. |
| `binois2019` | [PASS](https://doi.org/10.1080/00401706.2018.1469433) | PASS | PASS | KEEP | L6, EC328. Correct source for replication-versus-exploration lookahead. |
| `goos2001` | [PASS](https://doi.org/10.1016/S0378-3758(00)00156-7) | PASS | PASS | KEEP | L6, EC326. Sample-variance design. Expanded author names verified. |
| `breslow1995` | [PASS](https://doi.org/10.1093/biomet/82.1.81) | PASS | PASS | KEEP | L12, EC320. Small-dispersion bias under canonical links. |
| `lee1996` | [PASS](https://doi.org/10.1111/j.2517-6161.1996.tb02105.x) | **P1** | PASS | FIX | L12, EC320. H-likelihood correct. Historical journal title differs from modern Crossref container. |
| `ning2025` | [PASS](https://www3.stat.sinica.edu.tw/statistica/J36N3/J36N311/j36N311.html) | **P1** | PASS | FIX | L12, EC320. Final issue, pagination and author initials available. Growing-cluster PQL asymptotics correct. |
| `lanteri2023` | [PASS](https://doi.org/10.1093/jrsssb/qkad004) | PASS | PASS | KEEP | L12, EC330. Local-power heteroscedasticity discrimination designs. |
| `li2018` | [PASS](https://doi.org/10.1214/16-AOS1532) | PASS | PASS | KEEP | L12, EC330. Composite Chernoff indices for separate families. |
| `hong2021` | [PASS](https://doi.org/10.1007/s42524-021-0152-6) | PASS | PASS | KEEP | L9, EC332. Fixed-precision and fixed-budget R&S classification. |
| `hong2019` | [PASS](https://doi.org/10.1142/S0217595919400153) | PASS | PASS | KEEP | L9, EC332. OSOA is the correct framework name. |
| `hu2025` | [PASS](https://doi.org/10.1016/j.ejor.2024.11.049) | PASS | PASS | KEEP | L9, EC334. GP-based OCBA. Correct 2025 issue year. |
| `liu2022` | [PASS](https://doi.org/10.1080/24725854.2021.2018739) | PASS | PASS | KEEP | L9, EC334. Offline mean prediction and constrained online sampling. |
| `keslin2025` | [PASS](https://doi.org/10.1287/opre.2023.0378) | PASS | **P0** | FIX | L9. Subsequent characterization incorrectly restricts R&CS to given archives or signed mean learning. EC334 correct. |
| `goh2013` | [PASS](https://doi.org/10.1287/mnsc.1120.1653) | PASS | PASS | KEEP | L15, EC336. Robust CVaR satisficing and project crashing. |
| `bertsimas2006order` | [PASS](https://doi.org/10.1017/S0269964806060414) | PASS | PASS | KEEP | L15, EC338. Expected order-statistic moment bounds. Correctly resolves as 2006b. |
| `bertsimas2006persist` | [PASS](https://doi.org/10.1007/s10107-006-0710-z) | PASS | **P0** | FIX | L15. Persistence model incorrectly described as deriving moment bounds on persistence. EC338 correct. |
| `peng2026` | [PASS](https://doi.org/10.1016/j.autcon.2026.106957) | PASS | PASS | KEEP | L15, EC340. Deep prediction, evolutionary search and makespan CVaR. |
| `khayyer2026` | [PASS](https://doi.org/10.1007/s11750-025-00702-5) | PASS | PASS | KEEP | L15, EC342. EVT-based CVaR kriging and intrinsic variance. Published author order correct. |
| `troop2022` | [PASS](https://doi.org/10.3390/jrfm15040172) | PASS | PASS | KEEP | L15, EC344. Fixed-budget CVaR identification and automated EVT thresholds. |
| `he2023` | [PASS](https://doi.org/10.1093/jrsssb/qkad063) | PASS | PASS | KEEP | L15, EC346. Robust two-stage ES estimation. |
| `dimitriadis2019` | [PASS](https://doi.org/10.1214/19-EJS1560) | PASS | PASS | KEEP | L15, EC346. Joint quantile–ES regression. |
| `heath2020` | [PASS](https://doi.org/10.1016/j.jval.2020.01.004) | **P1** | PASS | FIX | L15, EC348. Rothery is first author. All ten authors and ENBS attribution correct. Confusing key. |
| `rockafellar2000` | [PASS](https://doi.org/10.21314/JOR.2000.038) | PASS | PASS | KEEP | L15, §5 line 46, EC275. Original convex CVaR formulation. Discrete-law qualification below. |
| `barendse2020` | [PASS](https://doi.org/10.1093/jjfinec/nbag003) | **P1** | PASS | FIX | L15, EC346. Correct 2026 article and two-stage method. Missing electronic article locator. |
| `patton2019` | [PASS](https://doi.org/10.1016/j.jeconom.2018.10.008) | PASS | PASS | KEEP | L15, EC346. Dynamic joint VaR–ES modeling. |
| `wang2016wsc` | [PASS](https://www.informs-sim.org/wsc16papers/029.pdf) | **P1** | PASS | FIX | L6, EC326. First author is Wenjing Wang. Current entry incorrectly says Wenjia. |
| `vanhoucke2016` | [PASS](https://journalmodernpm.com/manuscript/index.php/jmpm/article/view/218) | **P1*** | **P0** | REPLACE | L15, S26. Genuine survey, incorrect benchmark provenance and version note. |
| `lu2022oak` | [PASS](https://proceedings.mlr.press/v162/lu22b.html) | PASS | PASS | KEEP | L12, S7. Correct original OAK attribution. |
| `agrawal2023` | [PASS](https://jmlr.org/papers/v24/21-1403.html) | PASS | **P1** | FIX | L12 correctly identifies SKIM-FA. S7 jointly associates it with Walsh/OAK without distinguishing its role. |
| `katsevich2023` | [PASS](https://doi.org/10.1214/26-AOS2669) | PASS | PASS | KEEP | L12, EC322. Current 2026 journal metadata correct. Cubic Gaussian skew correction verified. |
| `chow2022` | [PASS](https://arxiv.org/abs/2201.11013) | PASS | PASS | KEEP | L12, §4 line 11, EC26 and EC324. Equations (2.4)–(2.6) verified. |
| `offlinebai2023` | [PASS](https://arxiv.org/abs/2306.09048) | PASS | PASS | KEEP | L9, EC348. Offline-assisted sequential BAI. Still listed as a preprint by its first author. |
| `yang2025` | [PASS](https://proceedings.mlr.press/v286/yang25b.html) | PASS | PASS | KEEP | L9, EC348. Biased offline-data impossibility and sample-complexity bounds. PMLR pagination correct. |
| `cohen2015` | [PASS](https://doi.org/10.1109/TIT.2014.2387857) | PASS | PASS | KEEP | L15, EC348. Active anomaly detection with explicit sampling cost. Current DOI correct. |

\* The incorrect `vanhoucke2016` note is subsumed under its P0 replacement and is not counted again as P1.

## 3. P0 findings and exact corrections

### P0-1 — `binois2018` — Misattributed sequential lookahead

**Locations:** `02_literature.tex:6`, `09_electronic_companion.tex:328`.

The [2018 paper](https://doi.org/10.1080/10618600.2018.1458625) develops likelihood-based heteroscedastic GP inference exploiting replication. The [2019 paper with Huang](https://arxiv.org/abs/1710.03206) develops the sequential lookahead rule. The distinction is already correct in `theory_proofs_v1.md:912`.

**BibTeX:** No field changes.

**Correct attribution for both locations:**

```latex
\citet{binois2018} develop likelihood-based heteroscedastic GP
modeling with replication, and \citet{binois2019} develop
sequential lookahead rules for choosing between replication
and exploration.
```

### P0-2 — `sun2011` — Incorrect characterization of the statistical experiment

**Location:** `02_literature.tex:6`, final comparison following the individual citations.

The [original paper](https://users.iems.northwestern.edu/~apley/papers/2011%2C%20Efficient%20Nested%20Simulation.pdf) targets estimation of the scalar variance of a conditional expectation. Its optimal inner sample count remains bounded as the budget grows. The paragraph's collective characterization of the cited studies as prediction problems with fixed effect signs incorrectly imports a sign assumption into their statistical experiments.

**BibTeX:** No field changes.

**Correction:** Identify Sun et al.'s estimand separately and remove the claim that fixed effect signs are a shared assumption of these references. EC328 already identifies nested simulation appropriately.

### P0-3 — `keslin2025` — Incorrect R&CS learning mechanism

**Location:** `02_literature.tex:9`.

The [Operations Research article](https://pubsonline.informs.org/doi/abs/10.1287/opre.2023.0378) establishes the cited good-selection and gap guarantees. However, the subsequent generalization about existing R&CS archives overlooks the actual classification procedure.

The [authors' methodological description](https://www.informs-sim.org/wsc24papers/doc109.pdf#page=2) explains that offline R&S winners at designed covariate points form training labels for a nearest-neighbor classifier. The mean-response metamodel belongs to [Liu et al.](https://doi.org/10.1080/24725854.2021.2018739).

**BibTeX:** No field changes.

**Correct attribution:**

```latex
\citet{liu2022} learn conditional mean-performance mappings
from offline simulations, while \citet{keslin2025} construct
a classifier from offline ranking-and-selection decisions
at covariate design points.
```

EC334 requires no correction.

### P0-4 — `bertsimas2006persist` — Wrong bounded quantity

**Location:** `02_literature.tex:15`.

The [order-statistics paper](https://doi.org/10.1017/S0269964806060414) establishes moment bounds on expected order statistics. The [persistence paper, Definition 1 and Theorem 1](https://www.mit.edu/~dbertsim/papers/MomentProblems/Persistence-in-Discrete-Optimization-under-Data-Uncertainty-MP108.pdf) develops a marginal-moment model for computing variable persistency. Its tight objective bound concerns expected optimal value. The manuscript conflates that bound with bounds on persistence itself.

**BibTeX:** No field changes.

**Correct attribution:**

```latex
\citet{bertsimas2006order} derive moment bounds on expected
order statistics, and \citet{bertsimas2006persist} develop
a marginal-moment model for computing decision-variable
persistency under uncertainty.
```

EC338 and the §8 differentiation matrix correctly distinguish these contributions.

### P0-5 — `vanhoucke2016` — Incorrect MMLIB provenance

**Locations:** `references.bib:303–312`, `02_literature.tex:15`, `07_studies1_and_2.tex:26`.

The 2016 survey exists and describes MMLIB. Its [discussion of the benchmark](https://journalmodernpm.com/manuscript/index.php/jmpm/article/download/218/217#page=4) credits Van Peteghem and Vanhoucke (2014).

The [official MMLIB v2.1 repository](https://github.com/MarioVanhoucke/MMLIB-Multi-Mode-Resource-Constrained-Project-Library/tree/v2.1) explicitly requests citation of the 2014 article and dates v2.1 to July 2026. Attaching that release to the 2016 survey is incorrect.

The manuscript's **540 instances across 108 parameter classes** is supported.

**Replace the entire entry with:**

```bibtex
@article{vanpeteghem2014,
  author = {Van Peteghem, Vincent and Vanhoucke, Mario},
  title = {{An experimental investigation of metaheuristics
            for the multi-mode resource-constrained project
            scheduling problem on new dataset instances}},
  journal = {European Journal of Operational Research},
  year = {2014},
  volume = {235},
  number = {1},
  pages = {62--72},
  doi = {10.1016/j.ejor.2013.10.012}
}
```

[Published article metadata](https://doi.org/10.1016/j.ejor.2013.10.012).

Replace both citation keys with `vanpeteghem2014`. Identify the [v2.1 release](https://github.com/MarioVanhoucke/MMLIB-Multi-Mode-Resource-Constrained-Project-Library/releases/tag/v2.1) separately at the Study 2 citation. Remove the survey entry once both citations have been replaced.

## 4. P1 findings and exact corrections

### P1-1 — `wang2016wsc`

`references.bib:294`

The API and the [conference paper's first page](https://www.informs-sim.org/wsc16papers/029.pdf) both establish **Wenjing Wang**.

```bibtex
author = {Wang, Wenjing and Chen, Xi},
```

All other fields, including `@inproceedings`, are correct.

### P1-2 — `ning2025`

`references.bib:78–84`

The [final Statistica Sinica issue](https://www3.stat.sinica.edu.tw/statistica/J36N3/J36N311/j36N311.html) supersedes the incomplete API record and §8 preprint anchor.

```bibtex
author = {Ning, Xu and Hui, Francis K. C. and Welsh, A. H.},
year = {2026},
volume = {36},
number = {3},
pages = {1257--1278},
doi = {10.5705/ss.202023.0343}
```

The existing title, journal and article type are correct.

### P1-3 — `lee1996`

`references.bib:70`

The [1996 issue](https://academic.oup.com/jrsssb/article/58/4/619/7027935?searchresult=1) uses the historical Series B subtitle. Crossref supplies the modern container name.

```bibtex
journal = {Journal of the Royal Statistical Society:
           Series B (Methodological)},
```

### P1-4 — `barendse2020`

`references.bib:272–280`

The [published article](https://academic.oup.com/jfec/article/24/2/nbag003/8530607) has electronic locator `nbag003`. The supplied `informs2014.bst` explicitly supports `eid` at lines 769–800.

Add:

```bibtex
eid = {nbag003},
```

Retain `year = {2026}`, `volume = {24}`, `number = {2}` and the current DOI.

### P1-5 — `heath2020`

`references.bib:250`, `02_literature.tex:15`, `09_electronic_companion.tex:348`.

The [ISPOR report](https://www.ispor.org/heor-resources/good-practices/article/value-of-information-analytical-methods-report-2) is authored by Rothery and colleagues. Heath is absent from its ten-author list.

Rename:

```bibtex
@article{rothery2020,
```

Update both citation sites:

```latex
\citep{rothery2020}
\citet{rothery2020}
```

**Retain the entire existing author field.** Its spelling, ordering, and compound surname `Sanders Schmidler` are correct.

### P1-6 — `agrawal2023`

`07_studies1_and_2.tex:7`.

[Lu et al.](https://proceedings.mlr.press/v162/lu22b.html) introduced OAK. [Agrawal and Broderick](https://jmlr.org/papers/v24/21-1403.html) developed SKIM-FA and sparse functional-ANOVA interaction modeling.

Their joint citation after the Walsh/OAK benchmark description creates an attribution ambiguity.

**BibTeX:** No field changes.

Use the following citation specifically for OAK at S7:

```latex
\citep{lu2022oak}
```

Retain `agrawal2023` at L12 for sparse kernel interaction modeling. This preserves bibliography coverage.

## 5. Additional attribution checks

These qualifications do not add to the defect counts.

- **PQL and hierarchical likelihood.** EC320 correctly separates Breslow–Lin's small-dispersion bias analysis, Lee–Nelder's hierarchical likelihood, and Ning et al.'s growing-cluster asymptotics. The grouped citation at L12 is defensible collectively. The specific results should remain associated with their respective papers.
- **Discrete CVaR.** The [2000 formulation, Theorem 1](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf#page=4) assumes continuous loss distributions. EC275 provides its own discrete derivative calculation. The [2002 general-loss extension, Theorem 10](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf#page=14) is the direct reference for ties and atoms. The existing attribution to the original optimization formulation is valid.
- **Scaled Dirichlet.** [Chow's equations (2.4)–(2.6)](https://arxiv.org/pdf/2201.11013#page=5) support the cited distribution, scaling invariance and normalized Gamma construction. The manuscript derives the conditional-total and polarity-mixture results independently.
- **Offline BAI.** The [first author's publication list](https://sites.google.com/view/shubhada-agrawal/publications) still classifies `offlinebai2023` as a preprint. Its `@misc` type remains appropriate.
- **Legacy year keys.** `ning2025`, `barendse2020`, and `katsevich2023` currently identify 2026 publications. These internal year suffixes do not alter rendered author–year citations. I have not counted them separately as defects.

## 6. `informs2014.bst` and compiled-output verification

**Citation-command usage passes.** All 45 textual and 20 parenthetical citation commands use the appropriate author–year form. EC.4's textual citations are valid.

The existing bibliography correctly disambiguates:

| Key | Rendered attribution |
|---|---|
| `bertsimas2006persist` | Bertsimas et al. (2006a) |
| `bertsimas2006order` | Bertsimas et al. (2006b) |
| `heath2020` | Rothery et al. (2020) |
| `agrawal2023` | Agrawal and Broderick (2023) |
| `offlinebai2023` | Agrawal et al. (2023) |

**Separate submission warning — the existing `main.bbl` and `main.pdf` are stale.**

| Key | Existing compiled output | Current `references.bib` |
|---|---|---|
| `cohen2015` | Incorrect `10.1109/TIT.2015.2391285` | Correct `10.1109/TIT.2014.2387857` |
| `katsevich2023` | 2023 arXiv preprint | 2026, *Annals of Statistics* 54(6), 2869–2894 |
| `yang2025` | arXiv note without proceedings pages | PMLR 286, 4715–4730 |

These discrepancies occur at `main.bbl:68`, `109–111`, and `212–215` and are independently visible in the PDF. They are excluded from the source-level defect counts because the current `.bib` already corrects all three.

**Final disposition:** Resolve the five P0 findings and six P1 items, then regenerate the bibliography and PDF before submission. No standalone `REMOVE` actions are necessary.