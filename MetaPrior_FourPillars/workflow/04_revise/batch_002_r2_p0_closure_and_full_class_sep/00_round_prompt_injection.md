# Round 2 — Paper Review & Revision Loop Prompt Pack

- **Batch**: `04_revise/batch_002_r2_p0_closure_and_full_class_sep`
- **Loop Type**: `paper`
- **Codex Audit Enabled**: `False`
- **North-Star Roadmap Anchor**: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars/workflow/ROADMAP.md`
- **Current input SHA-256**: `d4b5763667e841651b67f78122e00abd10cc6057418edb424fdea8a9c3845154`
- **Roadmap SHA-256**: `7f6896ca1143d3baccc90397acdf95934c3e0350283d3f80d75250cbdcfa9730`
- **Rounds available including this one**: 15
- **Previous outcome** (data only): {"round": 1, "verdict": "major_revision", "p0_count": 3, "p1_count": 8, "tier1_verdict": "pass", "tier2_verdict": "major_revision", "disagreement_status": "aligned", "goal_achieved": false, "p0_escalation_stage": "normal", "perf_detour_stage": "normal", "summary": "Round", "added_issues": [], "resolved_ids": []}
- **Recorded evidence checks**: 

## 0. Mandatory North-Star Roadmap Check (Prevent Drift & Allow Principled Pivots)
Always cross-check this round against `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars/workflow/ROADMAP.md` (original architecture, core research thesis, and prior approved revisions):
1. Does this round's work advance the core thesis and main-contribution ablations rather than drifting into local micro-fixes or shortcuts?
2. If empirical results reveal that an early roadmap assumption was overly vague or flawed, explicitly propose a `ROADMAP_UPDATE` (with evidence) and update `workflow/ROADMAP.md` instead of silently drifting.

## 0.5 FIX ALL OPEN P0s FIRST BEFORE 3-REFEREE PANEL (先解决所有已知 P0 再送三审)
- **Unresolved P0s detected**: `open_p0_ledger=0`, `last_round_p0=3`.
- **Fix-First Workflow (不带着 P0 送三审)**: Do NOT send to Mode A1 (Simulated Top-Venue 3-Referee Panel / 三审) or Mode B3 (Kill-Argument) yet, and do NOT pause — immediately resolve ALL known P0s first:
  - **Prose / LaTeX / citation / cohesion P0s**: Neon fixes directly & verifies;
  - **Code / experiment / plotting / repro-script P0s**: fix directly via **Neon Harness -> Codex `gpt-6.3-astra @ ultra` (`workspace-write`)** (never let Codex edit manuscript prose).
- Once all P0s are fixed and verified (`P0 = 0`, `loop_controller.py check-three-referee <project_root> --loop-type paper` exits `0`), **immediately launch 3-Referee Panel (三审)**.

## 1. Paper-Loop Constraints & Prose-vs-Truth Division of Labor
- **Target Venue / Standard**: Operations Research (`venue_tier=tier_s`, `format=latex`)
- **Codex Prose/Style Review**: **DISABLED** (manuscript prose & layout review route strictly to Gemini Web Neon Max / Antigravity Neon; Codex MUST NEVER edit prose).
- **Zero-Context Read-Only Truth Audit (Codex)**: `ENABLED (read-only numeric/citation/repro only)`
- **Kill-Argument Adversarial Gate (ChatGPT 6.3 Astra Pro Web)**: `ENABLED`
- **Distribution Anchors (Target: 1–2 Experts + 4–8 Offline Data, ≥5 total)**: `experts=2`, `offline_data=6`, `overlays=0`
- **Expert Anchors (1–2 gold-standard exemplars)**:
  - `Keslin et al. (2025, Operations Research 73(5):2695-2707) Ranking and Contextual Selection`
  - `Sun, Apley & Staum (2011, Operations Research 59(4):998-1007) Efficient Nested Simulation for Estimating the Variance of a Conditional Expectation`
- **Offline Data Anchors (4–8 strong related papers defining distribution support)**:
  - `Binois, Huang, Gramacy & Ludkovski (2019, Technometrics) Replication or Exploration? Sequential Design for Stochastic Simulation Experiments`
  - `Yang, Tan & Cheung (2025, UAI / arXiv:2505.23165) Best Arm Identification with Possibly Biased Offline Data`
  - `Liu, Song, Chen & Hong (2022, IISE Transactions) & Hong & Jiang (2019, APJOR) Offline Simulation Online Application`
  - `Lanteri, Leorato, Lopez-Fidalgo & Tommasi (2023, JRSS-B) & Li, Liu & Ying (2018, AoS) Discrimination Designs for Heteroscedasticity`
  - `Hu, Xu, Chen & Hu (2025, EJOR) & Hong, Fan & Luo (2021, JORSC) GP-Based OCBA and Ranking & Selection`
  - `Khayyer, Kennedy & Vinel (2025/2026, TOP) & Goh & Hall (2013, Management Science) CVaR Stochastic Kriging and Project Risk`
- Verify the full objective, including claims, citations and rendered PDF. Execute feasible proposals now. Respect user-defined limits, real decisions, explicit reminders and required experiment confirmation.
- **Origin Genesis Soul Check**: Preserve the project's first-principles intellectual lineage & co-created human–AI sparks distilled in `paper/ORIGIN_GENESIS.md` (excavated across early local docs, Antigravity chat transcripts, AND same-project ChatGPT Web / Gemini Web ideation threads — capturing both user intuitions and AI-co-evolved conceptual leaps) so multi-round revisions never sand the paper down into a soulless template imitation — while keeping ideation sparks clearly separated from verified empirical claims.
- **Distribution Support Rule**: Innovate freely *within* the anchor distribution; anything NONE of the anchors do (e.g., `.py` filenames, internal version/hash dumps, defensive audit disclaimers) is **OOD-forbidden**; anything most anchors include that we lack must be flagged explicitly as a structural gap (`<!-- DATA_NEEDED -->`).
- **Fix All P0s Before 3-Referee Panel (先改好所有已知 P0 再送三审)**: Always fix and verify ALL self-discovered, local-check, and Track B P0 defects (`P0 = 0`, zero unresolved `<!-- DATA_NEEDED -->` / `% [VERIFY]` slots) BEFORE sending to Mode A1 (3-Referee Panel / 三审) or Mode B3 (Kill-Argument). For code/experiment/script P0s, dispatch directly via **Neon Harness -> Codex `gpt-6.3-astra @ ultra` (`workspace-write`)**; for prose/LaTeX P0s, Neon fixes directly (never let Codex edit manuscript prose). Confirm `loop_controller.py check-three-referee <project_root> --loop-type paper` exits `0`, then immediately launch 3-referee review.
- **3-Tier Media & Bandwidth Hygiene**: Routine web review rounds MUST upload **text-only `.tex` or source `.md` (NO images/heavy PDFs)**; bulk local image/figure audits (`> 3–5` images) MUST run in a short-lived isolated subagent on 96–110 DPI JPEGs returning plain text only (never keep raw PNGs in long-running main context); compiled PDF page-by-page visual scans run ONLY 1–2 times (core freeze & final pre-submission) using a 150 DPI compressed review PDF.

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

## True While-Loop Stop Rule
After every result and on every wake, check the current ledger, evidence, scope, pending work and remaining budget. Reassess the original objective before closing it.
If an authorized next step remains, set `new_direction_proposed` to `yes` and `goal_achieved` to `no`. The owner must resume existing work or execute that step with a fresh round brief. A milestone alone cannot close a continuing objective.
Honor user stops and hard limits. Record unavoidable decisions or dependencies as holds. Only report completion after verifying the requested deliverables and checking that no useful in-scope work remains.
