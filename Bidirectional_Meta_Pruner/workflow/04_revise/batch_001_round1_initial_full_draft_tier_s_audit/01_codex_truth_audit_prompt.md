# Zero-Context Ground-Truth Numeric, Citation & Proof Audit (Codex Read-Only)

You are conducting a **strictly `read-only` zero-context ground-truth audit** of an *Operations Research* (Tier-S) LaTeX manuscript. **Do NOT edit any files and do NOT rewrite or critique prose style.**

## Allowed Input Files (Inspect ONLY These — Zero Context Summaries)
- Manuscript LaTeX: `paper/main.tex`, `paper/sections/01_introduction.tex` through `09_electronic_companion.tex`, `paper/references.bib`, and `paper/figures/gen_all_figures.py`
- Raw sealed experiment ledgers:
  - `experiments/phase1b_tracka_confirmation_summary.json`
  - `experiments/phase1b_tracka_v2_diagnostics.json`
  - `experiments/phase1b_tracka_v2_reporting_addendum.json`
  - `experiments/phase1b_tracka_frozen_manifest.json`
  - `experiments/path2a_dev_gate_summary.json`
  - `experiments/round5_tracka_y_yp_ya_screen_summary.json`
  - `experiments/phase1a_tracka_ya_trial_summary.json`
  - `experiments/phase1a_trackb_residual_derived_v1p1.json`
  - `experiments/phase1a_trackc_gate_derived_v1p1.json`

## Mandatory Audit Checks (Execute with Python Verification Scripts — Zero Hand-Waving)

1. **Zero-Context Numeric Ledger Audit (100% of Numbers in Abstract, Tables 2–5, EC Tables EC.1–EC.3, Inline Claims, and `gen_all_figures.py`)**:
   - Extract EVERY number, mean, percentage, $\widehat{\Delta}$, SE, $T$-stat, $\nu$, $p$-value, delivery rate, max gap, node count, break-even $N_{\mathrm{BE}}$, core-hour figure, and Student-$t_7$ CI from the LaTeX files and `gen_all_figures.py`.
   - Independently cross-check each against the exact raw JSON files above.
   - Flag ANY discrepancy (even rounding slips, sign flips, swapped regimes, misquoted counts, or omitted scope qualifiers such as conditional-on-archive inference or `observed_wall_sec max = 31.460s`).

2. **3-Layer Citation Authenticity & Hygiene Audit (`paper/references.bib` + all `\cite` occurrences)**:
   - Verify exact bijection between `\cite*` keys in `.tex` and `@` entries in `paper/references.bib` (zero missing, zero uncited).
   - Check EVERY citation along three layers: (i) canonical author/title/year/venue metadata accuracy (e.g., verify ConPaS = *Contrastive* Predict-and-Search, Cheng & Basu ICML 2026, Clarke & Stellato ICML 2026 & arXiv 2025, Maragno et al. OR 2025, Sambharya et al. JMLR 2024, Scavuzzo et al. MP 2024, Welch 1947, Satterthwaite 1946, Berger 1982, Holm 1979); (ii) exact context appropriateness in each citing sentence. Output per-entry `KEEP / FIX / REPLACE / REMOVE`.

3. **Theorem Statement & Proof Consistency Audit (`03_theory_and_contracts.tex` vs `09_electronic_companion.tex`)**:
   - Verify Theorems 1–4 and their complete proofs in EC.1 for any circular assumptions, missing quantifiers, sign errors, measurability/attainability gaps, or mismatch between main-text statements and EC proofs.
   - Verify zero internal code-agent/OOD scars (`.py` filenames, JSON field names, internal version/round IDs like `v1/v2/R8-P1/Path 2A/Path 2B/batch_009`, SHA-256 hashes, or author-identifying leaks violating double-anonymous review).

## Required Output Format
Provide:
- **Overall Verdict**: `PASS | PASS_WITH_MINOR_NOTES | FAIL`
- **P0 Blockers** (numeric errors, proof bugs, citation errors, anonymization leaks — exact file:line + raw ledger value vs manuscript value)
- **P1 / Minor Notes** (exact file:line)
- **3-Layer Citation Table** (`key | verdict | note`)
