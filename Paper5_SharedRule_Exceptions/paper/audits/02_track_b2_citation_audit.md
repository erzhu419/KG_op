# Track B2 — Three-Layer Citation & Attribution Audit

**Paper 5 — *The Price of Finding Exceptions to Shared Decision Rules in Simulation Optimization***

## 1. Overall Track B2 Verdict

# CONDITIONAL PASS

| Severity | Count | Assessment |
|---|---:|---|
| **P0** | **0** | No nonexistent references, incorrect bibliographic identifiers, incorrect publication coordinates, or wrong theorem numbers. |
| **P1** | **5** | Manuscript attribution and methodological precision corrections required. |
| **P2** | **3** | One attribution refinement and two optional literature additions. |

**All 20 existing bibliography entries should be retained.** The required corrections concern the manuscript’s characterization of the cited research.

### Audit coverage

| Verification item | Result |
|---|---:|
| Bibliographic entries examined | 20/20 |
| Live Crossref DOI records verified | 17/17 |
| Live DataCite and arXiv records verified | 2/2 |
| JMLR publisher records verified | 1/1 |
| Manuscript section files inspected | 13/13 |
| Citation commands inspected | 17/17 |
| Individual citation-key occurrences | 25 |
| Unique cited keys | 20 |
| Uncited bibliography entries | **0** |
| Undefined citation keys | **0** |
| Duplicate bibliography keys | **0** |
| Existing BibTeX warnings | **0** |

I checked the live metadata against the supplied BibTeX, examined the relevant published results and accessible primary texts, and inspected the existing `main.aux`, `main.bbl`, `main.blg`, `main.log`, and rendered PDF. I repeated the citation inventory after concurrent manuscript revisions.

**Verification limitation.** Some publisher full texts were inaccessible, particularly Haijema and Minner (2019). For those records I used publisher metadata, accessible article extracts, institutional records, and author manuscripts where available. I have distinguished confirmed discrepancies from potentially misleading citation placement.

No files were edited or generated.

---

## 2. Entry-by-entry verification table

`KEEP` refers to the bibliographic record. A `KEEP` entry can still require a manuscript attribution correction.

The metadata examination covered author names in published order, titles, publication venues, years, volumes, issues, pagination, and identifiers. Ordinary title-case differences are normalized by the bibliography style.

| Key | Verdict | Metadata verified against | Exact discrepancies & semantic attribution check |
|---|---|---|---|
| `ChenPangPan2014` | **KEEP** | [10.1287/opre.2014.1261](https://doi.org/10.1287/opre.2014.1261) · *Operations Research* 62(2), 284–300 | Xin Chen, Zhan Pang, Limeng Pan. All fields match. Joint inventory, pricing and disposal model. FIFO issuance is discussed under specific assumptions. **P1-4** concerns the scope of the inventory citation. |
| `ChickFrazier2012` | **KEEP** | [10.1287/mnsc.1110.1425](https://doi.org/10.1287/mnsc.1110.1425) · *Management Science* 58(3), 550–569 | Stephen E. Chick, Peter Frazier. Correct published byline, including the absence of a middle initial for Frazier. Economic stopping and sequential sampling are supported. |
| `ChickGans2009` | **KEEP** | [10.1287/mnsc.1080.0949](https://doi.org/10.1287/mnsc.1080.0949) · *Management Science* 55(3), 421–437 | Stephen E. Chick, Noah Gans. Correct issue year despite 2008 online publication. Expected net present value, simulation costs and discounting are central. **P1-1.** |
| `ChickLiHong2026` | **KEEP** | [arXiv:2611.13451](https://arxiv.org/abs/2611.13451) · [DataCite DOI](https://doi.org/10.48550/arXiv.2611.13451) | Stephen E. Chick, Zaile Li, L. Jeff Hong. Submitted November 10, 2026. Title, order, `stat.ME`, year and identifiers confirmed. Explicitly identifies economics of selection as a third category. **P1-1.** |
| `FrazierPowellDayanik2008` | **KEEP** | [10.1137/070693424](https://doi.org/10.1137/070693424) · *SIAM Journal on Control and Optimization* 47(5), 2410–2439 | Peter I. Frazier, Warren B. Powell, Savas Dayanik. All fields match. Correct source for the analysis of a Bayesian knowledge-gradient policy. The paper studies a previously proposed policy. |
| `GrunwaldDeHeideKoolen2024` | **KEEP** | [10.1093/jrsssb/qkae011](https://academic.oup.com/jrsssb/article/86/5/1091/7623686) · JRSS B 86(5), 1091–1128 | Peter Grünwald, Rianne de Heide, Wouter Koolen. Correct names and accents. Supports safe testing, conditional e-variables and threshold crossing. The specific five-component betting mixture is Paper 5’s implementation choice. **P1-5.** |
| `HaijemaMinner2019` | **KEEP** | [10.1016/j.ijpe.2018.03.008](https://www.sciencedirect.com/science/article/pii/S0925527318301257) · *International Journal of Production Economics* 209, 316–324 | René Haijema, Stefan Minner. All fields match. No numbered issue required. The 2019 publication year is correct. Supports simulation-based stock-age-dependent ordering. **P1-4.** |
| `HauptCastroNowak2011` | **KEEP** | [10.1109/TIT.2011.2162269](https://doi.org/10.1109/TIT.2011.2162269) · IEEE TIT 57(9), 6222–6235 | Jarvis Haupt, Rui M. Castro, Robert Nowak. Published byline matches. Distilled sensing establishes improved detection and localization at a given sensing budget. **P2-1.** |
| `HongFanLuo2021` | **KEEP** | [10.1007/s42524-021-0152-6](https://link.springer.com/article/10.1007/s42524-021-0152-6) · *Frontiers of Engineering Management* 8(3), 321–343 | L. Jeff Hong, Weiwei Fan, Jun Luo. All fields match. Correct source for the fixed-precision/fixed-budget taxonomy. **P1-1.** |
| `HowardEtAl2021` | **KEEP** | [10.1214/20-AOS1991](https://doi.org/10.1214/20-AOS1991) · *The Annals of Statistics* 49(2), 1055–1080 | Steven R. Howard, Aaditya Ramdas, Jon McAuliffe, Jasjeet Sekhon. Correct metadata. [Theorem 4](https://arxiv.org/pdf/1810.08240) supports time-uniform empirical-Bernstein inference. The introduction’s broad attribution is defensible. |
| `KaufmannCappeGarivier2016` | **KEEP** | [Official JMLR record](https://www.jmlr.org/papers/v17/kaufman16a.html) · 17(1), 1–42 | Emilie Kaufmann, Olivier Cappé, Aurélien Garivier. Exact metadata, including the unusual `kaufman16a` URL spelling. Lemma 1 supplies a bandit change-of-measure inequality. Pure-exploration attribution is correct. **P1-3** concerns its grouping with Lai and Robbins. |
| `KeslinEtAl2025` | **KEEP** | [10.1287/opre.2023.0378](https://doi.org/10.1287/opre.2023.0378) · *Operations Research* 73(5), 2695–2707 | Gregory Keslin, Barry L. Nelson, Bernardo Pagnoncelli, Matthew Plumlee, Hamed Rahimian. Correct issue year and author order. Offline R&S decisions form labels for subsequent classification. **P1-2.** |
| `LaiRobbins1985` | **KEEP** | [10.1016/0196-8858(85)90002-8](https://doi.org/10.1016/0196-8858%2885%2990002-8) · *Advances in Applied Mathematics* 6(1), 4–22 | T. L. Lai (Tze Leung Lai), Herbert Robbins. All fields match. The paper establishes asymptotic cumulative-regret results for adaptive allocation. The manuscript incorrectly categorizes it as a pure-exploration lower bound. **P1-3.** |
| `MalloyNowak2014` | **KEEP** | [10.1109/TIT.2014.2363846](https://ieeexplore.ieee.org/document/6928429) · IEEE TIT 60(12), 7862–7873 | Matthew L. Malloy, Robert D. Nowak. Correct metadata. Supports sequential sample-complexity reductions for exact sparse-support recovery. |
| `Nahmias2011` | **KEEP** | [10.1007/978-1-4419-7999-5](https://link.springer.com/book/10.1007/978-1-4419-7999-5) · Springer, series volume 160 | Steven Nahmias. Publisher confirms 2011, New York, XII + 80 pages, series and volume. Chapter 6 addresses depletion management. **P1-4.** |
| `SandovalWaudbySmithJordan2026` | **KEEP** | [arXiv:2603.17925](https://arxiv.org/abs/2603.17925) · [DataCite DOI](https://doi.org/10.48550/arXiv.2603.17925) | Ricardo J. Sandoval, Ian Waudby-Smith, Michael I. Jordan. Submitted March 18, 2026, revised June 4, 2026. `stat.ME` confirmed. Studies betting against a multi-armed global null. Appropriate general background for anytime-valid testing. |
| `ShenHongZhang2021` | **KEEP** | [10.1287/ijoc.2020.1009](https://doi.org/10.1287/ijoc.2020.1009) · *INFORMS Journal on Computing* 33(4), 1500–1519 | Haihui Shen, L. Jeff Hong, Xiaowei Zhang. [Published article](https://shenhaihui.github.io/research/papers/RSC2021.pdf) confirms pagination missing from the returned Crossref record. Linear covariate model and two-stage selection procedures are correctly identified. **P1-2.** |
| `Tsybakov2009` | **KEEP** | [10.1007/b13794](https://link.springer.com/book/10.1007/b13794) · Springer Series in Statistics | Alexandre B. Tsybakov. Correct 2009 edition, New York, X + 214 pages. [Chapter 2](https://link.springer.com/chapter/10.1007/978-0-387-79052-7_2), Lemma 2.6, p. 89, equations (2.24)–(2.25), supports both Bretagnolle–Huber applications. |
| `Wald1945` | **KEEP** | [10.1214/aoms/1177731118](https://doi.org/10.1214/aoms/1177731118) · *The Annals of Mathematical Statistics* 16(2), 117–186 | A. Wald (Abraham Wald). Exact published byline and metadata. Classical sequential hypothesis testing attribution is correct. |
| `WaudbySmithRamdas2024` | **KEEP** | [10.1093/jrsssb/qkad009](https://academic.oup.com/jrsssb/article/86/1/1/7043257) · JRSS B 86(1), 1–27 | Ian Waudby-Smith, Aaditya Ramdas. All fields match. **Published Theorem 2 is correct**, including the recommended cap \(c=1/2\). Section 4 supports betting constructions. **P1-5** concerns the manuscript’s mixture terminology. |

**Disposition — 20 KEEP, 0 FIX, 0 REPLACE, 0 REMOVE.**

### Metadata ambiguities resolved

- **Chick et al. (2026)** is a genuine, identifiable preprint. Its November 2026 identifier is valid.
- **Sandoval et al. (2026)** is independently verified through both arXiv and DataCite.
- **Nahmias (2011)** has a Crossref publisher-location field indicating Boston. Springer’s own [book record](https://link.springer.com/book/10.1007/978-1-4419-7999-5) explicitly identifies New York, NY. The existing bibliography should retain New York.
- **Kaufmann et al. (2016)** uses the canonical JMLR article numbering and pagination. Do not substitute alternative continuous pagination from secondary databases.
- Earlier online publication dates for Chick and Gans, Chick and Frazier, Keslin et al., and Waudby-Smith and Ramdas do not invalidate their cited journal issue years.

---

## 3. Layer 2 — Semantic attribution findings

### P1-1 — Economics-of-selection taxonomy

**Location:** `paper/sections/01_introduction.tex:37`

The phrase “bridging fixed-precision and fixed-budget” mischaracterizes the central distinction made by the newly cited 2026 preprint.

[Chick, Li, and Hong (2026)](https://arxiv.org/abs/2611.13451) explicitly identify economics of selection as a distinct third category. [Hong, Fan, and Luo (2021)](https://link.springer.com/article/10.1007/s42524-021-0152-6) provide the earlier two-category classification.

Additionally, [Chick and Gans (2009)](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.1080.0949) formulate their economic problem using expected net present value. The manuscript should distinguish that formulation from the undiscounted opportunity-loss objective.

**Required correction:** Separate the economic formulations and explicitly describe the third-category contribution.

### P1-2 — Contextual R&S methods and benchmark provenance

**Location:** `paper/sections/01_introduction.tex:37`

The joint description of Shen et al. and Keslin et al. as pooling observations across covariates obscures an important methodological distinction.

- [Shen et al. (2021)](https://shenhaihui.github.io/research/papers/RSC2021.pdf) fit linear performance models using covariate information.
- [Keslin et al. (2025)](https://doi.org/10.1287/opre.2023.0378) perform selection at offline design points and subsequently classify new contexts. [Keslin’s methodological overview](https://www.informs-sim.org/wsc24papers/doc109.pdf) explains the nearest-neighbor classification construction.

Neither citation directly specifies Paper 5’s hierarchical Bayesian sparse-flip benchmark.

**Required correction:** Distinguish the two published procedures and identify the Bayesian benchmark as a construction developed for Paper 5.

### P1-3 — Lai and Robbins incorrectly classified as pure exploration

**Location:** `paper/sections/01_introduction.tex:37`

This is the clearest attribution error.

The current manuscript groups `LaiRobbins1985` and `KaufmannCappeGarivier2016` under pure-exploration lower bounds.

Lai and Robbins analyze cumulative regret under adaptive allocation. Kaufmann et al. analyze best-arm identification. The latter explicitly distinguish these two objectives in their [published paper, pp. 3–4](https://www.jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf).

The surrounding sentence also implies that betting martingales and e-processes extend these lower bounds, which is an unnecessarily strong historical and mathematical connection.

**Required correction:** Give cumulative-regret and pure-exploration results separate attribution.

### P1-4 — Inventory citations overstate the provenance of the simulator

**Location:** `paper/sections/06_unknown_gaps_certification.tex:7`

The three references are currently attached to a sentence describing the complete two-echelon, lost-sales inventory network, including supplier structure, store counts, shelf-life restrictions and FEFO issuance.

The literature supports different parts of the background.

| Source | Supported contribution |
|---|---|
| [Nahmias (2011), Chapter 6](https://link.springer.com/chapter/10.1007/978-1-4419-7999-5_6) | Inventory depletion policies, including oldest-first and newest-first issuance. |
| [Chen et al. (2014), Section 3 and Remark 1](https://publish.illinois.edu/xinchen/files/2014/09/perishableinventory.pdf#page=7) | Fixed-lifetime inventory, pricing, disposal and conditions governing FIFO issuance. |
| [Haijema and Minner (2019)](https://www.sciencedirect.com/science/article/pii/S0925527318301257) | Simulation-based evaluation and optimization of stock-age-dependent replenishment policies. |

The current citation placement could imply that these papers establish Paper 5’s precise operating law. The particular network and parameterization should be identified as experimental design choices.

I found no basis for attributing a general FEFO optimality result for this network to these three references.

### P1-5 — Betting martingale terminology under the composite null

**Location:** `paper/sections/06_unknown_gaps_certification.tex:92`

The manuscript describes an equal-weight betting martingale mixture under the null \(\mathbb E[Z_s]\leq0\).

For each predictable nonnegative betting fraction \(\lambda_t\), the implemented wealth update is

\[
W_t=W_{t-1}(1+\lambda_t X_t),
\qquad X_t=Z_{s,t}/B_s.
\]

Consequently,

\[
\mathbb E[W_t\mid\mathcal F_{t-1}]
=
W_{t-1}\left(1+
\lambda_t\mathbb E[X_t\mid\mathcal F_{t-1}]\right)
\leq W_{t-1}.
\]

The mixture is therefore a **nonnegative supermartingale** throughout the composite null, with martingale equality at conditional mean zero.

[Grünwald et al. (2024)](https://academic.oup.com/jrsssb/article/86/5/1091/7623686) use broader test-martingale terminology that encompasses conditional e-variable products. Paper 5 would benefit from stating the precise probabilistic property, consistent with its own other proofs.

The exact five betting fractions should also be identified as Paper 5’s chosen construction.

**This terminology correction does not invalidate the stated Ville-based error guarantee.**

---

## 4. High-priority theorem verification

### 4.1 Waudby-Smith and Ramdas (2024) — PASS

**Locations**

- `01_introduction.tex:37`
- `06_unknown_gaps_certification.tex:92`, twice
- `ec_05_study2_details.tex:39`

The [published JRSS B article](https://academic.oup.com/jrsssb/article/86/1/1/7043257) confirms the following.

| Checked attribution | Finding |
|---|---|
| Predictable plug-in empirical-Bernstein CS | Correct |
| Theorem number | **Theorem 2** |
| Two-sided confidence sequence | Correct |
| Time-uniform validity | Correct |
| Predictable betting parameters | Correct |
| Cap \(c=1/2\) | Explicitly recommended |
| Terminal evaluation of the CS | Valid |
| Equation reference for recommended plug-in | Equation (15) |

The theorem permits predictable \(\lambda_t\in(0,1)\). The recommended plug-in is

\[
\lambda_t=
\min\left\{
c,\sqrt{\frac{2\log(2/\alpha)}
{\widehat{\sigma}_{t-1}^{\,2}\,t\log(1+t)}}
\right\}.
\]

I also inspected the corresponding implementation in `src/shared_rule_simopt/discovery/des_evidence.py:225–297`. Its normalization, predictable variance, residual penalty, two-sided logarithmic term and cap agree with the cited construction.

The evaluation procedure in `src/shared_rule_simopt/experiments/study2_inference.py:422–432` correctly allocates half of each directional error budget to the empirical-Bernstein construction and half to Hoeffding.

**No theorem-number or formula correction is required.**

### 4.2 Tsybakov (2009) — PASS

**Locations**

- `03_minimax_theory.tex:30`
- `ec_01_minimax_proofs.tex:16`

Tsybakov’s [Chapter 2](https://link.springer.com/chapter/10.1007/978-0-387-79052-7_2), Lemma 2.6, page 89, gives the overlap bound underlying the manuscript’s inequality.

\[
P(A)+Q(A^c)
\geq 1-\operatorname{TV}(P,Q)
\geq \frac12 e^{-\operatorname{KL}(P\|Q)}.
\]

The corresponding equal-prior testing-error lower bound is

\[
p_e\geq\frac14e^{-\operatorname{KL}(P\|Q)}.
\]

Combining it with the manuscript’s separation factor \(\eta x/2\) yields the asserted coefficient \(\eta x/8\).

**The attribution, inequality direction and constants are correct.** The book explicitly credits Bretagnolle and Huber.

### 4.3 Other sensitive methodological references

| Reference | Verification |
|---|---|
| [Howard et al. (2021)](https://arxiv.org/pdf/1810.08240) | Time-uniform nonparametric inference and empirical-Bernstein confidence sequences are supported. |
| [Grünwald et al. (2024)](https://academic.oup.com/jrsssb/article/86/5/1091/7623686) | Safe threshold testing and optional continuation are supported. |
| [Sandoval et al. (2026), Sections 2.1 and 2.4](https://arxiv.org/pdf/2603.17925) | E-processes with adaptively selected arms and global-null testing are supported. Paper 5’s per-site Bonferroni FWER construction remains its own application. |
| [Chick et al. (2026)](https://arxiv.org/pdf/2611.13451) | Economic sampling versus terminal selection loss is supported. The taxonomy needs P1-1. |
| [Kaufmann et al. (2016), Lemma 1](https://www.jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf) | Correct supporting reference for adaptive change-of-measure arguments and best-arm identification lower bounds. |

---

## 5. Exact replacement BibTeX and manuscript corrections

### 5.1 Mandatory replacement BibTeX

**None.** No existing BibTeX record requires correction or replacement.

The following manuscript replacements address all five P1 findings while preserving all 20 existing citation keys.

### 5.2 Replace the literature paragraph in `01_introduction.tex:37`

This replacement covers P1-1, P1-2, P1-3 and P2-1.

```latex
Our analysis connects three literatures while defining a distinct
economic portfolio experiment. In the \emph{economics of simulation
selection}, \citet{ChickGans2009} incorporate simulation costs and
discounting into expected net present value, and
\citet{ChickFrazier2012} develop sequential sampling and stopping
procedures under an economic objective.
\citet{ChickLiHong2026} distinguish economics of selection as a
third class alongside the fixed-precision and fixed-budget
procedures reviewed by \citet{HongFanLuo2021}.
A related approach uses knowledge-gradient policies to maximize
the expected one-step value of information
\citep{FrazierPowellDayanik2008}.
We extend the economic selection objective to $M$ coupled contexts
governed by a finite public rule library with sparse local exceptions.

In \emph{contextual ranking and selection},
\citet{ShenHongZhang2021} model mean performance through linear
regression on covariates, while \citet{KeslinEtAl2025} perform
selection at offline design points and use the resulting decisions
to classify new contexts.
We study explicit sparse departures from a finite rule library
and construct Bayesian contextual R\&S benchmarks for our
computational experiments.

In \emph{sequential sparse recovery and anytime-valid testing},
adaptive sensing can detect and localize weaker sparse signals
at a given sensing budget \citep{HauptCastroNowak2011}, and
sequential testing can reduce the sample size required for exact
support recovery \citep{MalloyNowak2014}.
Classical sequential testing \citep{Wald1945} provides a foundation
for modern time-uniform confidence sequences
\citep{HowardEtAl2021,WaudbySmithRamdas2024} and safe tests based
on $e$-values \citep{GrunwaldDeHeideKoolen2024}.
\citet{SandovalWaudbySmithJordan2026} study betting against a
global null across adaptively sampled arms.
Related information-theoretic lower bounds characterize cumulative
regret in adaptive allocation \citep{LaiRobbins1985} and
pure-exploration complexity in best-arm identification
\citep{KaufmannCappeGarivier2016}.
We embed anytime-valid $e$-processes inside a finite-exposure
economic loss objective, separate practical heuristics from
formally certified switches, and derive a sharp support-bounded
necessary condition linking statistical certification directly
to economic profitability.
```

### 5.3 Replace the opening sentence in `06_unknown_gaps_certification.tex:7`

Addresses P1-4. Preserve the subsequent warm-up and measurement specifications.

```latex
The perishable inventory literature studies inventory depletion
and issuing policies \citep{Nahmias2011}, coordinated inventory
and pricing decisions \citep{ChenPangPan2014}, and the value of
stock-age information in replenishment
\citep{HaijemaMinner2019}.
For our simulation experiment, we specify a two-echelon
lost-sales network consisting of one supplier, one central
distribution center (DC), and
$S_{\mathrm{store}} \in \{6,12\}$ retail stores.
The product has a fixed shelf life of $L \le 12$ periods.
We adopt first-expired-first-out (FEFO) issuance, serving demand
from available lots with the shortest remaining shelf life.
```

### 5.4 Replace the Certified Betting and Certified EB-CS descriptions in `06_unknown_gaps_certification.tex:92`

Addresses P1-5. Retain the existing allocation, eligibility screen and diagnostic descriptions.

```latex
\emph{Certified Betting} uses the betting and safe-testing
framework \citep{WaudbySmithRamdas2024,GrunwaldDeHeideKoolen2024}.
We rescale $X_t = Z_{s,t}/B_s$ and construct an equal-weight
mixture of five wealth processes with predictable betting
fractions $\{0.1,0.5,0.9,0.99\}$ and $1/\sqrt{t+1}$.
Each component has multiplicative update $1+\lambda_t X_t$.
Under the conditional nonpositive-mean null, the mixture is a
nonnegative supermartingale, with martingale equality at
conditional mean zero.
We switch only when the mixture wealth reaches $1/\alpha_j$.

\emph{Certified EB-CS} uses the two-sided time-uniform
predictable plug-in empirical-Bernstein confidence sequence of
\citet[Theorem~2, Eq.~(15)]{WaudbySmithRamdas2024},
with cap $c=1/2$.
We normalize observations using the proved support endpoints
and transform the confidence limits back to the original
cost units, switching only when the lower limit exceeds zero.
```

### 5.5 Recommended pinpoint citations

These improve traceability of already correct theorem attributions.

**`03_minimax_theory.tex:30` and `ec_01_minimax_proofs.tex:16`**

```latex
\citep[Lemma~2.6, p.~89]{Tsybakov2009}
```

**`ec_05_study2_details.tex:39`**

```latex
\citet[Theorem~2]{WaudbySmithRamdas2024}
```

---

## 6. Layer 3 — Formatting, completeness and cross-reference hygiene

### Citation inventory

| Manuscript source | Citation commands | Key occurrences |
|---|---:|---:|
| `01_introduction.tex` | 11 | 16 |
| `03_minimax_theory.tex` | 1 | 1 |
| `06_unknown_gaps_certification.tex` | 3 | 6 |
| `ec_01_minimax_proofs.tex` | 1 | 1 |
| `ec_05_study2_details.tex` | 1 | 1 |
| `main.tex` and remaining sections | 0 | 0 |
| **Total** | **17** | **25** |

The manuscript contains seven `\citet` commands, ten `\citep` commands and zero plain `\cite` commands.

The sequence of citation keys in the source agrees exactly with `main.aux`. The bibliography contains precisely the same 20 keys as `main.bbl`.

### `informs2014.bst` rendering audit

| Check | Result | Observation |
|---|---|---|
| Author order | PASS | All rendered bylines preserve published order. |
| Author initials | PASS | Style intentionally suppresses periods and spaces between initials. |
| Diacritics | PASS | Grünwald, Haijema, Cappé and Aurélien are correctly encoded. |
| Name particles | PASS | `de Heide` renders correctly. |
| Hyphenated surnames | PASS | `Waudby-Smith` remains intact. |
| Article title capitalization | PASS | Sentence case is applied as intended. |
| `{arXiv}` protection | PASS | Both preprints retain the correct capitalization. |
| `{FEFO}` and `{KL}` protection | PASS | Neither acronym occurs in the existing bibliography titles. No missing protection exists. |
| DOI versus URL | PASS | DOI takes precedence in `format.url`, with one rendered link per reference. |
| Preprint fields | PASS | `howpublished` ensures the identifiers remain visible even though the style ignores `eprint` and `primaryClass`. |
| Page ranges | PASS | Correct BibTeX double hyphens and rendered en dashes. |
| PDF reference hyperlinks | PASS | All 20 distinct destination URLs are present. |
| Undefined citations | PASS | None. |
| BibTeX warnings | PASS | Zero. |

The local style at `paper/informs2014.bst:379–389` generates `http://dx.doi.org/` links. This is inherited style behavior. I would retain the journal-supplied style and existing DOI fields.

The existing LaTeX log contains unrelated font-size substitution warnings. I found no bibliography-related compilation warnings or broken citation rendering.

---

## 7. P2 — Optional improvements

### P2-1 — Distinguish detection sensitivity from sample complexity

The original combined sparse-recovery claim is broadly defensible, although [Haupt et al.](https://arxiv.org/abs/1001.5311) emphasize detectable signal strength under a sensing budget, whereas [Malloy and Nowak](https://ieeexplore.ieee.org/document/6928429) directly analyze sequential sample requirements.

The proposed introduction replacement already incorporates this distinction.

### P2-2 — Add a recent contextual Bayesian information-value reference

**Recommended addition.**

[Alban, Chick, and Zoumpoulis (2024)](https://informs-sim.org/wsc24papers/inv159.pdf) is particularly relevant to the Bayesian contextual EVSI benchmark in Study 1. The [DBLP record](https://dblp.uni-trier.de/rec/conf/wsc/AlbanCZ24.html) confirms the publication coordinates.

```bibtex
@inproceedings{AlbanChickZoumpoulis2024,
  author    = {Alban, Andres and Chick, Stephen E. and
               Zoumpoulis, Spyros I.},
  title     = {Estimating Value of Information Arm Allocation
               Indices in Contextual Ranking and Selection Problems},
  booktitle = {Proceedings of the 2024 Winter Simulation Conference},
  year      = {2024},
  pages     = {3602--3613},
  publisher = {IEEE},
  doi       = {10.1109/WSC63780.2024.10838768}
}
```

Suggested insertion in `05_study1_controlled.tex:11`:

```latex
For related Bayesian value-of-information allocation methods
in contextual ranking and selection, see
\citet{AlbanChickZoumpoulis2024}.
```

The published work supplies methodological context. Paper 5 retains ownership of its particular hierarchical prior and batch-selection implementation.

### P2-3 — Cite the classical CUSUM source

Study 1 explicitly evaluates a Tuned CUSUM benchmark without citing its classical origin.

[Page (1954), *Continuous Inspection Schemes*](https://academic.oup.com/biomet/article-abstract/41/1-2/100/456627) is the natural reference.

```bibtex
@article{Page1954,
  author  = {Page, E. S.},
  title   = {Continuous Inspection Schemes},
  journal = {Biometrika},
  year    = {1954},
  volume  = {41},
  number  = {1-2},
  pages   = {100--115},
  doi     = {10.1093/biomet/41.1-2.100}
}
```

Suggested insertion in `05_study1_controlled.tex:12`:

```latex
\emph{Tuned CUSUM}, adapted from the classical cumulative-sum
procedure \citep{Page1954}
```

I would limit optional expansion to these two references, producing a focused 22-entry bibliography.

---

## 8. Final disposition

| Audit layer | Verdict |
|---|---|
| Layer 1 — Existence and metadata | **PASS** |
| Layer 2 — Semantic attribution | **CONDITIONAL PASS** |
| Layer 3 — Formatting and completeness | **PASS** |
| **Overall Track B2** | **CONDITIONAL PASS** |

The bibliography is authentic and bibliographically sound. The published empirical-Bernstein theorem number and Bretagnolle–Huber inequality both survive detailed verification.

**Release condition:** Apply the five P1 manuscript corrections above. No mandatory bibliography replacement, additional simulation campaign, or mathematical rederivation is indicated by this audit.