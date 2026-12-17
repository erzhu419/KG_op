**Stage 2 complete.** All 21 requested files were created within the authorized paths. Both generators exited successfully, and a second run reproduced all 18 generated outputs byte-for-byte.

## 1. Publication figures

All PDFs are vector graphics with embedded TrueType fonts. All PNGs use 220 dpi. The smallest measured text, including mathematical subscripts, is 8.575 pt.

| Figure | PDF dimensions (in) | PNG dimensions (px) | PDF bytes | PNG bytes |
|---|---:|---:|---:|---:|
| `fig1_adaptation_frontier` | 6.5 × 3.50 | 1430 × 770 | 25,767 | 151,157 |
| `fig2_study1_reversals` | 6.5 × 3.65 | 1430 × 803 | 29,204 | 127,799 |
| `fig3_des_support_power` | 6.5 × 4.05 | 1430 × 891 | 45,281 | 173,602 |
| `fig4_study2_interaction_2x2` | 6.5 × 3.85 | 1430 × 847 | 29,795 | 125,996 |
| `fig5_study2_pricing_targets` | 6.5 × 4.40 | 1430 × 968 | 39,947 | 212,789 |

All ten files are under `paper/figures/`.

## 2. LaTeX tables and numerical verification

All seven `booktabs` fragments passed standalone pdfLaTeX compilation and fit within the requested print width.

| File under `paper/tables/` | Dimensions (in) | Bytes |
|---|---:|---:|
| `tab2_theory_benchmarks.tex` | 5.47 × 1.66 | 1,435 |
| `tab3_study1_primary.tex` | 5.23 × 2.34 | 1,359 |
| `tab4_study2_primary.tex` | 5.85 × 2.07 | 1,248 |
| `tab5_study2_interaction.tex` | 4.72 × 1.51 | 860 |
| `tab6_study2_comparators.tex` | 5.18 × 6.63 | 4,343 |
| `ec_tab_study1_panels.tex` | 5.13 × 6.55 | 3,316 |
| `ec_tab_study2_summary.tex` | 5.42 × 6.54 | 4,814 |
| `verify_numbers.json` | — | 107,449 |

The verification JSON includes unrounded calculations, input SHA-256 checksums, conditional analytical risks, primary contrasts, pricing differences, and companion statistics.

## 3. Scripts and bibliography

| File | Bytes |
|---|---:|
| `paper/scripts/generate_figures.py` | 34,459 |
| `paper/scripts/generate_tables.py` | 35,414 |
| `paper/references.bib` | 6,890 |

**Bibliography verification passed.** All 20 entries parsed successfully with unique citation keys. Zero `% [VERIFY]` entries remain.

Two metadata corrections were incorporated.

- Hong, Fan, and Luo (2021), *Review on Ranking and Selection: A New Perspective*, **Frontiers of Engineering Management** 8(3), 321–343. [Springer](https://link.springer.com/article/10.1007/s42524-021-0152-6)
- Shen, Hong, and Zhang (2021), *Ranking and Selection with Covariates for Personalized Decision Making*, **INFORMS Journal on Computing** 33(4), 1500–1519. [HKUST](https://researchportal.hkust.edu.hk/en/publications/ranking-and-selection-with-covariates-for-personalized-decision-m/)

Both 2026 preprints were verified against [arXiv:2611.13451](https://arxiv.org/abs/2611.13451) and [arXiv:2603.17925](https://arxiv.org/abs/2603.17925).

## 4. Scientific discrepancies resolved

- **Figure 2:** The supplied pooled-grid values were equal-weight averages. The figure uses the separately calculated clean and one-flip risks.
- **Figure 4:** Buffer's uninspected refitting interval is descriptive. The archive supplies no paired uninspected refitting intervals for Expediting or Priority, so none were invented.
- **Figure 5:** Local Betting has a gross operating loss of **13,407.59** and a simulation charge of **334,898.38** normalized units. Its negative gain is preserved, with an explicitly broken cost bar to maintain readability.

## 5. Execution and integrity checks

| Check | Result |
|---|---|
| Figure generator with bytecode disabled | PASS — exit 0 |
| Table generator with bytecode disabled | PASS — exit 0 |
| Standalone LaTeX compilation | PASS — 7/7 |
| Reproducibility | PASS — 18/18 byte-identical |
| PDF vector, font and page-boundary checks | PASS — 5/5 |
| Study 1 full-vector sensitivity | 0/4 passed |
| Fixed analytical pooled conditional wins | 8/8 |
| Study 2 combined economic criterion | Unsupported |
| Study 2 lowest-cost cells | 0/54 |
| `git diff --stat 17f64152 -- src/` | **Empty** |

No frozen source, tests, manuscript sections, documentation, or workflow files were modified. No simulations were rerun.