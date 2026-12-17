# Codex Stage-2 Engineering Task: Data-Driven Publication Figures, LaTeX Tables & Verified Bibliography

**Strict Scope & Guardrails**:
- You are an automated engineering worker operating under Neon's Paper 5 (*Operations Research*) harness.
- **ONLY write files under**:
  - `paper/scripts/generate_figures.py`
  - `paper/scripts/generate_tables.py`
  - `paper/figures/` (outputs of `generate_figures.py`)
  - `paper/tables/` (outputs of `generate_tables.py`)
  - `paper/references.bib`
- **NEVER touch** `src/shared_rule_simopt/`, `tests/`, `docs/`, `workflow/`, `paper/main.tex`, or `paper/sections/*.tex`.
- **ZERO hardcoded hand-typed result arrays** inside `generate_figures.py` or `generate_tables.py`: every plotted curve, bar, and table cell MUST be computed directly from archived JSON ledgers (passed via CLI flags with sensible default environment/relative resolution) or by importing frozen analytical routines from `src/shared_rule_simopt/`!
- **OOD Hygiene**: Every figure title, axis label, legend, and LaTeX table header MUST use clean *Operations Research* academic names (from `paper/TERMINOLOGY_AND_SYMBOLS.md`), NEVER code nicknames (`TwoStageGapTilt`, `v1`, `P5-113`), NEVER commit SHAs (`17f64152`), NEVER `$` currency signs on normalized cost units!
- Respond in **English**.

## Archived Input Ledgers (Read-Only)
- Study 1 eval archive: `/home/erzhu419/.local/state/kg-op/paper5-archive/study1_prod_1712dd6c/eval_summary/` (`study1_eval_report.json` + `P5-001.json..P5-150.json`)
- Study 2 dev archive: `/home/erzhu419/.local/state/kg-op/paper5-archive/study2_dev_17f64152/` (`study2_dev_power_audit_17f64152.json`, `study2_dev_freeze_manifest.json`)
- Study 2 confirm archive: `/home/erzhu419/.local/state/kg-op/paper5-archive/study2_confirm_17f64152/` (`study2_confirm_report.json`, `study2_enriched_report.json`, `study2_fast_control.json`)
- Frozen theory/analytical routines: `src/shared_rule_simopt/theory/` (read-only imports for exact Corollary 2.1 curves, $V_{\mathrm{loc}}$, exact Wald Tilt risks, exact pooled-grid analytical risks, and shortened-fit $M=16$ calculation).
- Read `paper/TERMINOLOGY_AND_SYMBOLS.md`, `docs/STUDY1_PRODUCTION_RESULTS_20261217.md`, `docs/STUDY2_CONFIRMATION_RESULTS_20261218.md`, and `docs/attachments/Paper5_Phase4_Manuscript_Handoff.md` for exact specifications.

## Deliverable 1: `paper/scripts/generate_figures.py` (All 5 Publication-Grade Vector Figures)
Use clean `matplotlib` (`pdf.fonttype=42`, serif/Times-compatible typography, colorblind-safe Okabe-Ito/muted OR palette, grayscale-distinguishable linestyles/markers, `>=8.5pt` legible fonts at print width `6.5in`, zero clipped labels or overlapping legends). Save BOTH `.pdf` (vector) and `.png` (`220 dpi`) into `paper/figures/`:

1. **`fig1_adaptation_frontier.{pdf,png}` — The Economic Price of Adaptation ($M=64, 128$, $x=M^3$, $\Delta=0.20$)**:
   - Two side-by-side panels: `(a) M = 64` and `(b) M = 128`.
   - Horizontal axis: Permitted clean-world scaled risk $R_0$.
   - Vertical axis: One-flip scaled risk $R_1$ (log scale).
   - Plot exact Corollary 2.1 lower envelope $R_1(R_0) = \frac{x}{M}\exp[-(\kappa R_0/M + h_2(R_0/x))/(1 - R_0/x)]$ AND Theorem 2 lower envelope, overlaid with exact points for:
     - Clean-budget vertical reference line ($R_0 = 25.96$ at $M=64$, $30.12$ at $M=128$) intersecting Corollary 2.1 at `1,797.8` / `10,166.2`,
     - Exact Local Minimax benchmark ($V_{\mathrm{loc}} = 316.56$ / $720.93$),
     - Exponential-tilt protected uniform upper bound (`232.93` / `479.17`) and exact binary `(clean, one-flip)` operating point (`(181.10, 216.39)` / `(389.44, 449.92)`),
     - Fixed-bet linear inspector binary `(clean, one-flip)` point (`(654.19, 662.45)` / `(1461.06, 1470.70)`).
2. **`fig2_study1_reversals.{pdf,png}` — Finite-Exposure Performance and Reversals (Study 1, $x=M^3$)**:
   - Two side-by-side panels: `(a) Clean world (r = 0)` and `(b) Single exception (r = 1)` across $M \in \{16, 32, 64, 128\}$ (log-y or normalized ratio to Local Minimax $V_{\mathrm{loc}}$ — actually plotting **Risk / Local Minimax ($V_{\mathrm{loc}}$)** with a clean dashed horizontal line at `1.0` makes $M=16,32,64,128$ immediately legible on ONE crisp linear scale AND highlights both the small-$M$ reversal AND the large-$M$ separation!).
   - Curves computed strictly from `study1_eval_report.json` + exact pooled-grid analytical formula:
     - `Tilt Inspector` (empirical + exact Wald markers),
     - `Linear Inspector` (empirical),
     - `Local Minimax` (`1.0` dashed reference),
     - `Pooled Override (dev-tuned)` (empirical),
     - `Pooled Override (fixed analytical grid)` (exact analytical calculation: `36.26/74.20/167.55/373.90` clean/one-flip!),
     - `Contextual R&S` (empirical).
3. **`fig3_des_support_power.{pdf,png}` — Support-Based Certification Feasibility (80 Development Inventory Sites)**:
   - Two side-by-side panels strictly implementing `M-P1-02`:
     - `(a)` Boxplots of original Lemma 3 (gray) vs. Lemma 3A tightened (color) **support radius / paired SD ($W / \hat\sigma_D$, where $W = \max(|D_{\min}|, |D_{\max}|)$)** on log scale for `Buffer (B, m=32)`, `Expedite (E, m=32)`, `Priority (P, m=16)`, annotated with median reductions `-65.5%`, `-61.6%`, `-75.4%`.
     - `(b)` Lemma 3B tightened planning power ceiling ($b=4$, larger of the two directional ceilings per site) across equivalent deployment exposure (`H = 365`, `H = 3,650 (primary)`, `H = 36,500`, explicitly labeled *Equivalent deployment exposure (periods)* — NO "100 yrs" or commit SHA in title!), showing median bars, 90th percentile triangles, max diamonds (with labels `0.25`, `0.13`, `0.49` at `H=3,650`), and dashed `0.50` feasibility screen line.
4. **`fig4_study2_interaction_2x2.{pdf,png}` — Marginal Value of Refitting Before and After Inspection (Study 2, Expanded Library, $b=4$, $H=3,650$)**:
   - Clean two-panel figure (so Buffer/Expedite on a zoomed scale and Priority on its large scale are BOTH crystal clear, zero scale crushing!):
     - `(a) Buffer (B) and Expediting (E)`: paired horizontal bars showing `Refit without inspection (F - T)` (`+1,534`, `+784`) vs. `Refit with matched inspection (FI - TI)` (`+1,334`, `+784`) around a vertical `0` line, with exact numeric annotations and nominal/simultaneous CI error bars where available.
     - `(b) Priority Allocation (P)`: paired horizontal bars showing `Refit without inspection (F - T) = -621,848` vs. `Refit with matched inspection (FI - TI) = -4,022` (with nominal 95% CI `[-14,094, +7,821]` crossing zero!), prominently annotating **"99.35% absorbed by matched inspection (J = +617,827)"**.
5. **`fig5_study2_pricing_targets.{pdf,png}` — Economic Consequences of Operational Targets and Simulation Pricing (`B-dev-b4-H3650`)**:
   - Two side-by-side panels strictly from `study2_confirm_report.json`:
     - `(a)` Gross operating savings vs. static Transfer ($G_a$, upward/positive bars) vs. paid simulation cost (contrasting bars/annotations) for `Transfer + VA`, `Refit + VA`, `Contextual R&S`, `Pooled Override`, `Local VA`, and `Local Betting`, with a horizontal dashed band marking the 3-site material ceiling (`29,229`) and 10-site total raw opportunity (`53,454`).
     - `(b)` Cost difference (`Refit + VA minus Comparator`, negative favors `Refit + VA`) under three pricing conventions: `Normalized cost`, `Normalized + Controller CPU`, and `Fixed-policy measured CPU repricing` for `Contextual R&S` (`+21,143 / +20,536 / +19,578`), `Pooled Override` (`+8,371 / +8,123 / -25,887`), and `Local VA` (`+348 / -201 / -55,430`), visually highlighting the sign reversal!

## Deliverable 2: `paper/scripts/generate_tables.py` (Publication LaTeX Tables)
Generate clean `booktabs` LaTeX table fragments (no outer `\begin{table}` wrapper or self-contained tabular fragments with clear macros — let's output clean `\begin{tabular}...\end{tabular}` files ready for `\input{tables/...}`) strictly from archived JSONs & frozen theory functions:
- `paper/tables/tab2_theory_benchmarks.tex` (Table 2: $M \in \{16, 32, 64, 128\}$, $x=M^3$: Clean cap $R_0$, Corollary 2.1 one-flip lower bound, Local Minimax $V_{\mathrm{loc}}$, Tilt uniform bound, Tilt binary clean/one-flip, Linear binary clean/one-flip, Analytical Fixed Pooled clean/one-flip)
- `paper/tables/tab3_study1_primary.tex` (Table 3: Study 1 primary contrasts C1–C4: empirical paired mean & 98.75% CI, exact-Tilt vs. empirical comparator CI, rare-error counts, and full-vector `x/M` & `x` sensitivity upper bounds showing `0/4` pass)
- `paper/tables/tab4_study2_primary.tex` (Table 4: Study 2 primary `B-dev-b4-H3650` contrasts `VA - Transfer`, `VA - FitOnly`, `VA - Transfer+VA`: point estimate, nominal 95% CI, 98.333% marginal Bonferroni CI, $\widehat V_{\mathrm{opt}}$, $\widehat V_{\mathrm{eval}}$, LOO range, and prespecified verdict)
- `paper/tables/tab5_study2_interaction.tex` (Table 5: Matched $2\times 2$ Transfer/Refit $\times$ Inspection table across `B`, `E`, `P` for both expanded and original libraries at $b=4, H=3,650$: $F-T$, $FI-F$, $TI-T$, $FI-TI$, $J$)
- `paper/tables/tab6_study2_comparators.tex` (Table 6: Strong comparators & certification methods on `B-dev-b4-H3650`: operational target, protection scope, paid pairs, gross operating gain $G_a$, total cost, all-in cost, measured-CPU cost, VA minus comparator normalized vs. measured-CPU)
- `paper/tables/ec_tab_study1_panels.tex` (EC compact summary of Study 1 Panels A–G: anchor risks, factorized ablation, Panel B conservative-fit cost, Panel C noise/CRN, Panel D boundary & stress controls incl. weak-gap non-termination cliff, Panel E LP ratios, Panel F localizers, Panel G 4/4 FWER screens)
- `paper/tables/ec_tab_study2_summary.tex` (EC compact summary of Study 2 across all 54 cells: `B/E/P x original/dev x b in {1,4,16} x H in {365,3650,36500}`, plus 160-way materiality adjudication counts, row-verified `SimultaneousReuse` overshoot summary, and development fast-control price sensitivity).
- Also write `paper/tables/verify_numbers.json` recording all key scalars computed by the scripts so Neon can cross-check prose citations cleanly!

## Deliverable 3: `paper/references.bib`
Create a clean, canonical BibTeX file covering all core references for the paper (Chick & Gans 2009 *MS*; Chick & Frazier 2012 *MS*; Chick, Li, & Hong 2026 `arXiv:2611.13451`; Frazier, Powell, & Dayanik 2008 *SIAM J. Control Optim.*; Hong, Fan, & Luo 2021 *Operations Research* — verify exact title/vol/pages!; Shen, Hong, & Zhang 2021 *INFORMS JOC*; Keslin, Nelson, Pagnoncelli, Plumlee, & Rahimian 2025 *Operations Research* 73(5):2695–2707; Waudby-Smith & Ramdas 2024 *JRSS-B* 86(1):1–27; Howard, Ramdas, McAuliffe, & Sekhon 2021 *Annals of Statistics* 49(2):1055–1080; Grünwald, de Heide, & Koolen 2024 *JRSS-B*; Sandoval, Waudby-Smith, & Jordan 2026 `arXiv:2603.17925`; Malloy & Nowak 2014 *IEEE TIT* 60(12):7862–7873; Haupt, Castro, & Nowak 2011 *IEEE TIT*; Kaufmann, Cappé, & Garivier 2016 *JMLR*; Wald 1945 *Annals of Math. Stat.*; Lai & Robbins 1985 *Adv. Appl. Math.*; Tsybakov 2009 *Introduction to Nonparametric Estimation*; Nahmias 2011 *Perishable Inventory Systems*; Haijema & Minner 2019 *IJPE*; Chen, Pang, & Pan 2014 *Operations Research*). Verify bibliographic metadata carefully; mark any unverified volume/page field with `% [VERIFY]` rather than guessing!

## Execution & Self-Check
1. Run BOTH `paper/scripts/generate_figures.py` and `paper/scripts/generate_tables.py` with `PYTHONDONTWRITEBYTECODE=1` and verify exit code `0`.
2. Confirm `git diff --stat 17f64152 -- src/` is **empty** (zero drift in frozen code!).
3. Report all generated files, dimensions/byte sizes, and any `% [VERIFY]` bib entries cleanly in English.
