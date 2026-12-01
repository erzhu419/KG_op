# Round 5 — Paper Review & Revision Loop Prompt Pack

- **Batch**: `04_revise/batch_006_round5_final_submission_signoff`
- **Loop Type**: `paper`
- **Codex Audit Enabled**: `False`
- **North-Star Roadmap Anchor**: `/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/workflow/ROADMAP.md`

## 0. Mandatory North-Star Roadmap Check (Prevent Drift & Allow Principled Pivots)
Always cross-check this round against `/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/workflow/ROADMAP.md` (original architecture, core research thesis, and prior approved revisions):
1. Does this round's work advance the core thesis and main-contribution ablations rather than drifting into local micro-fixes or shortcuts?
2. If empirical results reveal that an early roadmap assumption was overly vague or flawed, explicitly propose a `ROADMAP_UPDATE` (with evidence) and update `workflow/ROADMAP.md` instead of silently drifting.

## 1. Paper-Loop Constraints & Prose-vs-Truth Division of Labor
- **Target Venue / Standard**: Operations Research (`venue_tier=tier_s`, `format=latex`)
- **Codex Prose/Style Review**: **DISABLED** (manuscript prose & layout review route strictly to Gemini Web Neon Max / Antigravity Neon; Codex MUST NEVER edit prose).
- **Zero-Context Read-Only Truth Audit (Codex)**: `ENABLED (read-only numeric/citation/repro only)`
- **Kill-Argument Adversarial Gate (ChatGPT 6 Pro Web)**: `ENABLED`
- **Distribution Anchors (Target: 1–2 Experts + 4–8 Offline Data, ≥5 total)**: `experts=2`, `offline_data=7`, `overlays=1`
- **Expert Anchors (1–2 gold-standard exemplars)**:
  - `Maragno et al. (Operations Research 2025): Mixed-Integer Optimization with Constraint Learning`
  - `Bertsimas & Stellato (IJOC 2022 / ML 2021): Online Mixed-Integer Optimization in Milliseconds`
- **Offline Data Anchors (4–8 strong related papers defining distribution support)**:
  - `Clarke & Stellato (ICML 2026): Conformal Prediction for Early Stopping in Mixed Integer Optimization`
  - `Clarke & Stellato (arXiv 2025): Hierarchical Mixed-Integer Optimization with Conformal Performance Guarantees`
  - `Cheng et al. (ICML 2026): Theoretical Challenges in Learning for Branch-and-Cut`
  - `Huang et al. (ICML 2024): Contrastive Predict-and-Search (ConPaS) & Han et al. (ICLR 2023)`
  - `Gao et al. (ICML 2025): Volume Optimality in Conformal Prediction with Structured Prediction Sets`
  - `Bates et al. (JACM 2021, RCPS) & Angelopoulos et al. (ICLR 2024, CRC)`
  - `Patel et al. (NeurIPS 2022, Neur2SP) & Scavuzzo et al. (2024)`
- **Reference / House-Style / Advisor Anchors**:
  - `House-Style: INFORMS informs4.cls (opre, double-anonymous, <=32p main + EC)`
- **True While-Loop Stop Rule**: Keep rolling continuously until EITHER (1) venue-tier submittable convergence (`P0=0`, truth/citation/De-AI/PDF-visual clean, `goal_achieved=yes`) OR (2) a genuine human decision gate (`strategic_fork`, `ping_pong`, `remind_after_rounds > 4`, large experiment confirmation). Never stop early just to politely ask.
- **Origin Genesis Soul Check**: Preserve the project's first-principles intellectual lineage distilled in `paper/ORIGIN_GENESIS.md` (excavated from early `initial thought/` / `markdown/` / `md/` `*roadmap*`/`*answer*` docs) so multi-round revisions never sand the paper down into a soulless template imitation — while keeping motivation clearly separated from verified empirical claims.
- **Distribution Support Rule**: Innovate freely *within* the anchor distribution; anything NONE of the anchors do (e.g., `.py` filenames, internal version/hash dumps, defensive audit disclaimers) is **OOD-forbidden**; anything most anchors include that we lack must be flagged explicitly as a structural gap (`<!-- DATA_NEEDED -->`).

## 2. Mandatory Previous-Review Resolution Check (Injected into Gemini Web Neon Max Prompt)
First review round in this paper loop. Perform a comprehensive venue-calibrated audit against `workflow/ROADMAP.md` and reference anchors.

## 3. Standard Paper-Loop Review Checklist (Gemini Web Neon Max + Read-Only Truth Audit)
1. **Substantive Logic & Claims**: Are all claims strictly supported by verified raw tables/figures and aligned with `workflow/ROADMAP.md` (no overclaim, no missing baseline)?
2. **Anti-拧巴 & Cross-Section Cohesion ('牵一发动全身')**: Verify chapter progression, unified terminology (Wikipedia/domain conventions), symbol hygiene (zero full/half-width mix), and synchronized Abstract/Intro/Conclusion/Appendix updates.
3. **De-AI & Code-Agent-Scar Magnifying Glass**: Flag defensive audit/disclaimer prose, leaked script/version/hash artifacts, AI clichés, and non-academic brackets (`【】`/`「」`).
4. **Rendered PDF Visual Scan & 3-Layer Citations**: Inspect compiled PDF pages for font/whitespace/layout/glyph defects; verify every citation exists, has canonical DBLP/CrossRef metadata, and genuinely supports its citing sentence.
5. **Convergence Declaration**: Explicitly state at the end of your reply:
   - Severity-tagged findings: `P0` (blocking flaw), `P1` (important), `P2` (minor polish)
   - `new_direction_proposed`: `yes` / `no`
   - `disagreement_status`: `aligned` / `minor` / `ping_pong`
   - `goal_achieved`: `yes` / `no` (whether manuscript is ready to submit / finalize)
   - `verdict`: `paper_stage_complete` | `ready_to_submit` | `minor_revision` | `major_revision` | `strategic_fork`

## 4. Author Triage Rule (For Antigravity Neon)
- Classify every external critique into `TRUE_DEFECT` / `MISSING_EXPOSITION` / `REVIEWER_MISJUDGMENT` / `OVER_CONSERVATIVE_VETO` against primary local code/data before editing.
- Fix all valid `P0` and accepted `P1` items cohesively (never breaking global flow) and log item-by-item closure in `04_revision_log.md`.
