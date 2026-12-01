p0_count: 0
p1_count: 3
verdict: needs_targeted_fix

Audited commit `031e04f0efcd734c949079c738947ef53df932d0` with no project edits.

1. **P1 — Numerical reconciliation.** EC.9 and EC.10 contain 14 archive-specific ID latency discrepancies. The largest is EC.10 CS-Cold Archive 1, which prints **23.38 s** against **22.84 s** in the sealed blocks. EC.11 prints **4,771.7 s** against **4,771.6 s** for Archive 0’s 50% OptSet-EB full cost, and **5,688.8** against **5,688.9** for Archive 0’s 100% CS-Warm full-cost crossover. I used the original timing scalars for EC.11 because the packaged JSON rounds the cost inputs to hundredths. [EC.9](paper/sections/09_electronic_companion.tex#L312) · [EC.10](paper/sections/09_electronic_companion.tex#L342) · [EC.11](paper/sections/09_electronic_companion.tex#L376)
2. **P1 — Literal code–theorem alignment.** The first-hit fallback includes the hit tick, and both calibration paths and online deterministic stopping use the same `eps + 1e-12`. The claim of literal equivalence to an exact predicate still fails at the floating-point boundary. With `L = 7.588235294117647` and `U = 7.740000000007588`, the computed gap passes while the exact gap exceeds the represented threshold by about `1.66e-18`. Equations (8)–(9), Theorem 2(a)’s `(u, v)` notation, and Theorem 3(c)’s sufficient-test wording align with the inspected code. [Theorem 4 remark](paper/sections/03_theory_and_contracts.tex#L160) · [Online predicate](src/baselines/conformal_early_stopping.py#L916) · [Exporter](src/stalactite/explicit_cuts.py#L1390)
3. **P1 — Replication scope.** The README and EC.7 describe a broader Study 1 audit than the entry point performs. The code includes the `[COPIED SEALED SUMMARY CHECK]` tag and checks selected Study 1 results, with no EC.6 epoch-table check. Its manifest gate checks line count and syntax. Independently, I matched the packaged manifest to the sealed manifest and verified all 527 Study 2 JSONs used in the reconciliation against it. The clean-copy run, output counts, and three negative controls remain **unverified** because the read-only sandbox rejected creation of a directory under `/tmp`. [README](replication_package/README.md#L15) · [Replication code](replication_package/reproduce_all_tables_and_figures.py#L690) · [Data availability](paper/main.tex#L81) · [EC.7](paper/sections/09_electronic_companion.tex#L399)

| Table | Maximum absolute discrepancy at printed precision |
|---|---:|
| 1 | 0 |
| 2 | 0 |
| 3 | 0 |
| EC.8 | 0 |
| EC.9 | 0.05 s |
| EC.10 | 0.54 s |
| EC.11 | 0.1 |

**Receipts.** All 229 reconciled, including the charged failure and every stage subtotal. Paid core-hours were **28.09551875** pre-gate and **16.83050768** post-gate, totaling **44.92602643**. Completed item-wall core-hours were **35.32481333**.

**Anonymity and format passed.** Zero requested-pattern hits across 23 package files and 27 paper files, including PDF text, metadata, and binary scans. No `main.log` was present. The rendered abstract counted **183** whitespace-split and **197** hyphen-split words. Section 1 has zero `$`, all **31/31** bibliography keys are cited, the two final PDFs match by SHA-256, and page 1 contains Abstract, Keywords, and Area of Review. The PDF has **28 body + 2 references + 2 main-table + 11 EC pages**, yielding **30 counted main pages** with references excluded.