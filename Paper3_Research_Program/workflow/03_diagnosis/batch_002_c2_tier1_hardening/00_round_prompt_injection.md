# Round 2 — Code & Experiment Loop Prompt Pack

- **Batch**: `03_diagnosis/batch_002_c2_tier1_hardening`
- **Loop Type**: `code`
- **Codex Audit Enabled**: `True`
- **North-Star Roadmap Anchor**: `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/workflow/ROADMAP.md`
- **Routed Codex Account**: `erzhu419-gmail` (`erzhu419@gmail.com`, used=6.0%, rem=93.5%, CODEX_HOME=`/home/erzhu419/.codex-accounts/erzhu419-gmail`)

## 0. Mandatory North-Star Roadmap Check (Prevent Drift & Allow Principled Pivots)
Always cross-check this round against `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/workflow/ROADMAP.md` (original architecture, core research thesis, and prior approved revisions):
1. Does this round's work advance the core thesis and main-contribution ablations rather than drifting into local micro-fixes or shortcuts?
2. If empirical results reveal that an early roadmap assumption was overly vague or flawed, explicitly propose a `ROADMAP_UPDATE` (with evidence) and update `workflow/ROADMAP.md` instead of silently drifting.

## 1. Mandatory Previous-Issue Resolution Check (Injected into Codex & Web Pro Prompts)
Verify **each** open item from the previous round and mark it `RESOLVED`, `PARTIAL`, or `UNRESOLVED` (explicitly catch premature closure claims, cheating/shortcuts, or newly introduced regressions/leaks):

- **[C2-P0-1 | P0 | audit]** Enforce frozen qualification contract in aggregator; reject duplicate seeds and custom cohorts from qualification verdicts
- **[C2-P0-2 | P0 | audit]** Reject nonfinite/null/bool arrays in receipts and re-evaluate simulator Y/f/g_exp/g_cheap to <1e-12
- **[C2-P0-3 | P0 | audit]** Reject var_obs<=0 in student_t_log_predictive_density; enforce (M,3) shapes, n_train==step_idx, and cached slack parity
- **[C2-P0-4 | P0 | audit]** Stage cluster snapshots via git archive of committed tree and hash all .py files under candidate2_causal_blanket
- **[C2-P1-1 | P1 | audit]** Fix cd; grouping under set -e, trap claim_dir, retryable download, nonzero exit on INVALID_COHORT
- **[C2-P1-2 | P1 | audit]** Remove unsafe os.replace fallback in _write_json_exclusive and remove --use-total-cores
- **[C2-P1-3 | P1 | audit]** Align Theorem B slack tolerance to -1e-10 and fix 60/60 Safe-CB-FNSCBO scope in docs
- **[C2-P1-4 | P1 | audit]** Tighten Theorem 2(2) hybrid advantage and Theorem 2(3)(a) clean-node insulation wording in docs

## 2. Standard Code-Loop Audit Questions (Tier-1 Codex & Tier-2 ChatGPT 6 Pro)
1. **Previous-Issue Closure**: Are all defects/counterexamples from the previous audit genuinely resolved in code and verified on fresh runs (no shortcuts or narrative-only patches)?
2. **Convergence & Main-Contribution Ablation**: Do experimental metrics show convergence, and does the core mechanism's ablation beat bare baselines and previous milestones without alternative explanations or leakage?
3. **Roadmap Alignment & Next Direction**: Relative to `workflow/ROADMAP.md`, is there any remaining high-leverage next direction or necessary experiment — OR can we declare the code stage complete?
4. **Dual-Model Convergence Declaration**: Explicitly state at the end of your reply:
   - Severity-tagged issues: `P0` (blocking bug/leak/ledger flaw), `P1` (important), `P2` (minor)
   - `new_direction_proposed`: `yes` / `no`
   - `disagreement_status`: `aligned` / `minor` / `ping_pong` (flag if asking to revert something the other model intentionally changed)
   - `goal_achieved`: `yes` / `no` (whether code stage can be considered complete)
   - `verdict`: `code_stage_complete` | `ready_for_paper` | `milestone_passed` | `needs_targeted_fix` | `strategic_fork`

## 3. PI Triage Constitution (For Antigravity Neon)
- **MUST FIX** all verified `P0` code bugs, data/eval leaks, cheating/shortcuts, numerical mismatches, and premature closures.
- **PI FINAL AUTHORITY**: Antigravity (Gemini) owns breakthrough direction and final triage decisions; GPT's overly conservative scope-shrink suggestions may be overruled with written rationale in `04_triage_decision.md`.
- Only escalate to Tier-2 ChatGPT Web Pro AFTER Tier-1 Codex clears local code/ledger defects.

## 4. Pre-Live-Experiment & Post-Build Mandatory Audit Gate (Hard Anti-Bypass Rule)
- **Plan Review != Code Review**: A prior blueprint/plan review NEVER waives post-build code audit once implementation is written.
- **Quantified Anti-Skip Line**: NEVER skip external review when changed code lines >= `300` (or >= `150` touching core/runner/eval files), even when unit tests pass 100%.
- **Mandatory Gate Before Launching Paid/Large Live Experiments**: Run `loop_controller.py check-pre-experiment <project_root> --experiment-tier <pilot|confirmation|large_sweep>` before burning live LLM/CLI/GPU runs (requires post-build external audit on current `HEAD` for `pilot`, and BOTH Codex `tier1` + ChatGPT Web `6 Pro` `tier2` post-build audits on frozen `HEAD` for `confirmation`/`large_sweep`).
