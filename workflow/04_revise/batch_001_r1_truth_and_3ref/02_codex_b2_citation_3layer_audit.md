VERDICT: WARN  
P0_COUNT: 0  
P1_COUNT: 11  
P2_COUNT: 4

**Track B2 — 3-Layer Citation & Attribution Audit**

| Verdict | Entries |
|---|---:|
| KEEP | 29 |
| FIX | 4 |
| REPLACE | 11 |
| REMOVE | 0 |
| **Total** | **44** |

P0 denotes confirmed fatal bibliographic errors. P1 denotes attribution risks requiring correction or direct substantiation. P2 denotes metadata corrections. Counts are per entry.

**Evidence limitation:** The supplied JSON contains bibliographic metadata, without abstracts or full papers. Consequently, specific theorem statements and empirical comparisons cannot be independently certified. REPLACE below means replacing or narrowing the offending attribution while retaining valid uses of the reference.

## 1. Existence and citation integrity

| Check | Result |
|---|---:|
| BibTeX entries | 44 |
| Corresponding JSON records | 44 |
| Matching Crossref DOI lookups | 27 |
| Matching Crossref title lookups | 2 |
| Matching arXiv records | 6 |
| Unresolved ordinary references | 7 |
| Special non-Crossref sources | 2 |
| Citation commands inspected | 38 |
| Individual key appearances inspected | 59 |
| Citing sentences inspected | 15 |
| **Uncited keys** | **0** |
| **Undefined keys** | **0** |

### Unresolved existence checks

The following Crossref searches returned unrelated works. None of their returned DOIs should be adopted.

| Key | `references.bib` lines | Incorrect search result |
|---|---:|---|
| `huang2024conpas` | 74–82 | Zhang and Peng, Monte Carlo tree search |
| `han2023` | 84–89 | Warwicker and Rebennack, support vector machines |
| `angelopoulos2024crc` | 102–107 | Yeh et al., Conformal Risk Training |
| `romano2019` | 120–126 | Kim and Jung, composite quantile regression |
| `sambharya2024` | 136–144 | Unrelated fixed-point optimization book |
| `holm1979` | 195–203 | 1987 correction in *Biometrics* |
| `cauchois2024weak` | 249–254 | Zhou, information extraction |

Two special sources require separate treatment.

- `cvf2026`, lines 256–262, is an anonymous ICLR 2027 OpenReview submission identified as submission 45523. Its public abstract and responses are outside the supplied evidence.
- `siouxfalls`, lines 264–269, is a public GitHub dataset identified by version `92e7aa5`. The URL points to `master`, so the specified revision remains independently unverified.

These nine unresolved identities are evidence gaps. The snapshot establishes no fabrication.

## 2. Metadata corrections — FIX

| Key | Exact BibTeX line | Mismatch | Exact fix |
|---|---:|---|---|
| `vovk2005` | 133 | Matching title/year record supplies a missing DOI | Append `, doi = {10.1007/b106715}` |
| `scavuzzo2024` | 151 | Crossref supplies issue 1–2 | Insert `number = {1--2},` after volume |
| `patel2022neur2sp` | 174 | Matching proceedings record supplies a missing DOI | Append `, doi = {10.52202/068431-1742}` |
| `erlebach2023round` | 290 | Crossref supplies issue 2 | Insert `number = {2},` after volume |

### Additional metadata observations

- **`scavuzzo2024`** correctly uses publication year 2026. Retain the existing key and online-publication note.
- **`patel2022neur2sp`**, line 169, has Rahul M. versus Rahul Mihir and Elias B. versus Elias in Crossref. Author order agrees. These are compatible name variants.
- **`danna2005`**, line 217, has `Le Pape, Claude` versus Crossref's `Pape, Claude Le`. Retain the existing surname treatment.
- **`nair2020`**, line 178, lists 19 authors. The arXiv extract contains only the first eight, all matching in order. The remaining eleven cannot be checked.
- **`clarke2026`, `cheng2026`, `gao2025`** have matching arXiv identities. Their ICML proceedings volumes and pagination at lines 37–40, 55–58 and 66–69 remain unverified.
- `bates2021rcps` article number 43, `weitzman1979` ending page 654, and `maher2016pyscipopt` ICMS volume 9725 exceed the detail returned by the snapshot.

No confirmed incorrect DOI, reversed author order, incorrect publication year or stale preprint was established.

## 3. Context and attribution — REPLACE

All locations below refer to `sections/sec1_intro_lit.tex`.

| Key | BibTeX line | TeX line | Attribution problem | Exact recommended correction |
|---|---:|---:|---|---|
| `bertsimas2021` | 23 | 27 | Unsupported general claim that inexpensive retrieval matches complex neural predictors | Remove the comparative cost claim. Cite this work as background on learning for optimization. |
| `sambharya2024` | 136 | 27 | Learned fixed-point warm starts are cited for general MILP retrieval competitiveness | Use “learned warm starts for fixed-point optimization algorithms `\citep{sambharya2024}`.” |
| `cheng2026` | 52 | 27 | Specific geometric-score versus branch-and-bound theorem is unverified | Use “`\citet{cheng2026}` study theoretical challenges in learning for branch-and-cut.” |
| `magnanti1984` | 227 | 27 | Network-design methodology is attached directly to the ten-topology provenance claim | Move citation to background on network-design models and algorithms. |
| `chouman2017` | 238 | 27 | Formulation and cut-set inequalities are attached to topology provenance | Move citation to the FC-MCNF formulation discussion. |
| `bates2021rcps` | 91 | 31 | RCPS and CRC guarantees are collectively attributed to exchangeability alone | Replace “under exchangeability” with “under their respective sampling and calibration assumptions.” |
| `cauchois2024weak` | 249 | 31 | Specific upper-bound-witness retention overlap is unverified | Attribute weak supervision explicitly and remove the unsupported shared-mechanism assertion. |
| `yu2026partial` | 294 | 31 | Partial verification is equated with the manuscript's specific retention construction | Attribute conformal prediction under partial verification explicitly. |
| `cvf2026` | 256 | 31 | Detailed methodological overlap exceeds the accessible evidence for the anonymous submission | Restrict attribution to conformal variable fixing. |
| `charikar2002priced` | 301 | 35 | The second citation attributes a specific tight two-order sharing bound without supporting evidence | Retain the priced-information citation. Replace the second citation with `EC Proposition~\ref{prop:ec_shared}`. |
| `singla2018` | 353 | 35 | The Price of Information framework is grouped indistinguishably with stochastic probing | Use `stochastic probing \citep{gupta2016probing}, the price of information in combinatorial optimization \citep{singla2018}`. |

### Particularly important corrections

**Line 27 — empirical comparison.** The manuscript's own prior-study results support a narrower observation in `sec4_policies_protocol.tex:9` and `ec2_counterexamples_prior.tex:32`. They do not establish that inexpensive retrieval generally matches complex neural predictors.

**Line 31 — methodological overlap.** A defensible replacement is:

> Our static retention problem relates to predictive inference with weak supervision `\citep{cauchois2024weak}`, conformal prediction under partial verification `\citep{yu2026partial}`, and conformal variable fixing `\citep{cvf2026}`.

Also change “three recent works” to “four recent papers from three research groups.”

**Line 35 — factor-two bound.** The exact shared-query proposition and proof already appear in `ec1_proofs.tex:68–73`. A defensible replacement is:

> Under fixed replies and known positive query prices, our two-order interleaving procedure achieves the bound \(2T-H\), with factor two tight in general (EC Proposition `\ref{prop:ec_shared}`).

## 4. Requested attribution spot checks

| Attribution | Finding |
|---|---|
| ConPaS | Correctly described as **Contrastive** Predict-and-Search. Its specific variable-fixing characterization remains unverified. |
| Clarke & Stellato 2025 | Hierarchical MIO matches the arXiv title. |
| Clarke & Stellato 2026 | Conformal early stopping matches the arXiv title. Identify the strict tie rule as the manuscript's implementation. |
| Ovalle et al. 2025 | C-MICL feasibility attribution matches Crossref. |
| Yeh et al. 2025 | Conformal Risk Training attribution matches Crossref. |
| Aouad et al. 2026 | Pandora's box with sequential inspections matches Crossref. |
| Singla 2018 | Price of Information requires the separate attribution above. |
| Gupta et al. 2016 | Stochastic probing attribution matches Crossref. |
| Holm 1979 | Appropriate methodological attribution for multiple-testing adjustment. The reported empirical \(p\)-value belongs to the manuscript's study. |

## 5. KEEP confirmation — 29 entries

**Matching Crossref DOI records (19)**

`maragno2025`, `bertsimas2022`, `lei2018`, `bengio2021`, `huangfu2018highs`, `fischetti2003`, `danna2005`, `feder2003median`, `khanna2001functions`, `crainic2001`, `orlowski2010`, `weitzman1979`, `aouad2026`, `gupta2016probing`, `ovalle2025cmicl`, `yeh2025crt`, `maher2016pyscipopt`, `bestuzheva2025scip8`, `abbas2025voi`.

**Matching arXiv records (4)**

`clarke2026`, `clarke2025`, `gao2025`, `nair2020`.

**Provisional KEEP pending independent existence confirmation (6)**

`huang2024conpas`, `han2023`, `angelopoulos2024crc`, `romano2019`, `holm1979`, `siouxfalls`.

---

**Final assessment — WARN.** Citation-key integrity passes completely. Four metadata additions are supported directly by the supplied records. Eleven entries warrant attribution revisions or stronger source evidence. Nine identities remain independently unresolved within the authorized evidence.

All 44 entries received exactly one verdict. No files were modified.