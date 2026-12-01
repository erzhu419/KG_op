# Executive Summary

- `p0_count: 2`
- `p1_count: 2`
- `verdict: blocked`

Two theorem statements omit assumptions required for their claimed probability guarantees. The checked numerical comparisons agree with the permitted sealed summaries within their displayed precision, but **the requested 100% numeric audit is incomplete**. The zero-context restriction also prevents independent verification of bibliography metadata, source existence, citation-to-source claims, the LaTeX class, and rendered figures. The verdict therefore remains blocked even after the two identified proof defects are addressed.

The counts above are findings established in this audit, not a claim that no other defects exist. No files were changed.

# 1. Programmatic Numeric Verification Ledger

Maximum discrepancies below are absolute differences from the underlying values, before rounding.

| Checked block | Scope actually checked | Maximum discrepancy | Result |
|---|---|---:|---|
| Study 2 safety table: ID latency | All 20 arm/network means in [07_structural_diagnosis_and_boundaries.tex](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/sections/07_structural_diagnosis_and_boundaries.tex:22) | 0.004613 s | Within two-decimal rounding |
| Study 2 safety table: fixed arcs | All displayed numeric fixing means in the same rows | 0.0500 arcs | Within one-decimal rounding, including a tie |
| Study 2 safety table: outcomes | 140 displayed ID GOOD/BAD/uncertified and OOD GOOD/BAD integer values; AMBIGUOUS accounted for in the ID identity | 0 | Match |
| Global Holm family | Four displayed adjusted \(t\)-test \(p\)-values against the global Holm summary | \(7.22\times10^{-11}\) absolute, largest for \(H_{\mathrm{III},2}\) | Within displayed significant digits |
| Bootstrap Holm floor | Four identical adjusted values in the global summary | \(3.9996\times10^{-8}\) versus displayed 0.0004 | Within displayed precision |
| Clopper–Pearson intervals | Independently calculated two-sided 95% intervals for 0, 2, and 6 BAD out of 48 | 0.0040 percentage points | Within two-decimal percentage rounding |
| Study 2 archive calibration | Inspected six permitted archive diagnostics against the six displayed calibration rows, including accuracy, \(\gamma\), \(\theta\), probe counts, improvements, and stopping thresholds | Not calculated as a single aggregate maximum | Spot comparison consistent; not an exhaustive automated transcription check |
| Figure script | Checked data access and the safety-panel computations against the two Study 2 summaries | Not computed for every plotted value | Partial check only |
| Remaining main text, EC, figure values, economics, sensitivity and compute ledgers | Not exhaustively reconciled | **Not established** | Outstanding |

For example, the exact Holm-adjusted values are \(1.1167511\times10^{-11}\), \(1.3892789\times10^{-7}\), \(4.9482683\times10^{-12}\), and \(2.6730618\times10^{-20}\). The exact bootstrap adjusted value is \(0.0003999600\).

# 2. Exact Defects Found

## P0

1. **Theorem 4(b) claims conformal validity without exchangeability.**  
   **Manuscript:** [03_theory_and_contracts.tex:145](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/sections/03_theory_and_contracts.tex:145) concludes that false-stop probability is at most \(\alpha\), but does not assume exchangeability of calibration and test traces or their ideal scores.  
   **Proof ground truth:** [09_electronic_companion.tex:62](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/sections/09_electronic_companion.tex:62) explicitly invokes exchangeability of \(Z_1^\star,\ldots,Z_{n+1}^\star\). Without it, calibration scores can all exceed the threshold while a shifted test trace triggers an invalid stop with probability one.  
   **Minimal fix:** State the conditional exchangeability required by the proof, with the shared predictor and trace-generation assumptions needed to imply it. Also specify the valid range of \(\alpha\) and the monitored-score conventions. No JSON comparison applies to this mathematical defect.

2. **Theorem 3(d) asserts a verification-error bound from budget allocation alone.**  
   **Manuscript:** [03_theory_and_contracts.tex:127](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/sections/03_theory_and_contracts.tex:127) requires predictable budgets summing to at most \(\delta_{\mathrm{verify}}\), then concludes combined invalid-certificate risk is at most \(\delta_{\mathrm{cut}}+\delta_{\mathrm{verify}}\).  
   **Proof ground truth:** [09_electronic_companion.tex:46](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/sections/09_electronic_companion.tex:46) additionally assumes \(\Pr(E_{\mathrm{FC},j}\mid\mathcal F_{j-1})\le\delta_j\). Merely assigning a budget does not ensure a test meets it.  
   **Minimal fix:** Add that conditional error-control hypothesis for each adaptively selected verification test, define the filtration and error events, and retain the predictable summability condition. No JSON comparison applies.

## P1

1. **The coordinate-only radius \(r_Y\) is not defined.**  
   [03_theory_and_contracts.tex:96](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/sections/03_theory_and_contracts.tex:96) assumes \(r_Y\ge 1/2+\epsilon\), and the proof uses \(B_j(C;r_Y)\), but the preceding setup does not define \(r_Y\) as the radius of \(R_{Y,\mathrm{bin}}\). Define it explicitly and distinguish it from the joint radius \(q_{\mathrm{ind}}\).

2. **The figure script’s blanket grounding claim is inaccurate.**  
   [gen_study2_figures.py:4](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/figures/gen_study2_figures.py:4) says the figures are “100% grounded in sealed JSON ledgers,” while [lines 71–91](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/figures/gen_study2_figures.py:71) construct illustrative exponential trajectories and a synthetic stopping time. The panel is described in code as conceptual, so this does not establish an empirical numerical error. Change the blanket claim and identify the trajectories as illustrative in the figure caption as well.

## P2

- [references.bib:279](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/references.bib:279): `eriksson2019turbo` is unused by the scanned `\cite*` calls. Remove it if the bibliography is intended to contain cited works only.
- [gen_study2_figures.py:446](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/figures/gen_study2_figures.py:446): “0.0% across all 6 slices” is selected without reading MCNF ID in that condition. The permitted summaries show that the annotation happens to be true for the arms receiving it in this dataset, but the code does not establish the full six-slice claim. Include the omitted slice in the condition or narrow the annotation.
- The script contains internal JSON filenames and extensions. These are implementation references rather than a detected identity leak; whether to remove them depends on what accompanies the submission.

# 3. Theorem–Proof & Label Consistency Check

A programmatic scan found **no duplicate LaTeX labels and no unresolved `\ref`, `\eqref`, `\autoref`, `\cref`, or `\Cref` targets** in the permitted `.tex` files. The EC crosswalk points to existing labels. These checks do not establish rendered theorem numbering: the external LaTeX class and generated output were outside the permitted read set.

The witness-dominance proof explicitly uses coordinatewise domination and exchangeability; its PAC part additionally states and uses conditional IID sampling. The anytime proof uses the same ideal threshold across refinements. The constructive localization corollary has an inline proof. The aggregate enumeration, economic-margin, scoped-certification, discovery-floor, and first-hit-cost statements each have an identifiable proof, but the two P0 assumption gaps above prevent certifying the proof suite as consistent.

The figure script contains literal theorem numbers. Their agreement with the **rendered** numbering and a complete undefined-macro check remain unverified because the class and compiled artifacts could not be read.

# 4. 3-Layer Citation & Anonymity Audit

**Key integrity:** The scan found 32 bibliography entries, 31 distinct cited keys, no missing cited keys, and no duplicate bibliography keys. The one unused entry is identified above.

**Metadata and claim-to-source verification:** Blocked by the instruction to read only the named local files. The bibliography supplies titles, authors, venues and identifiers for the named recent works, but those fields—and whether each cited paper supports the manuscript’s characterization—cannot be independently validated from the bibliography itself. No citation is classified as hallucinated on the available evidence.

**Double-anonymous hygiene:** A text scan of the permitted `.tex`, `.bib`, and figure script found no literal GitHub URL, home-directory path, or username pattern. The manuscript uses blinded author placeholders and an anonymous companion citation. Bibliographic author names are ordinary third-party citation metadata; the available files do not establish whether any cited author is also a submission author. The scan also cannot establish anonymity of embedded figure metadata, compiled PDFs, or an eventual replication archive because those artifacts were not authorized for inspection.