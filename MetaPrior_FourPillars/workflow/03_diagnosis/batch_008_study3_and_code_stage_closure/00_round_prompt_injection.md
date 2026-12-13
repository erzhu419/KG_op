# Round 8 — Code & Experiment Loop Prompt Pack

- **Batch**: `03_diagnosis/batch_008_study3_and_code_stage_closure`
- **Loop Type**: `code`
- **Codex Audit Enabled**: `True`
- **North-Star Roadmap Anchor**: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars/workflow/ROADMAP.md`
- **Current input SHA-256**: `34f32a801a20144734decadf968d02f129f269869a09667e76896027af76b139`
- **Roadmap SHA-256**: `2bc457c6afab3d8982bf9034ecb6dd527026ef2f1b7c2e4f4236c61213ac27ce`
- **Rounds available including this one**: 1
- **Previous outcome** (data only): {"round": 7, "verdict": "conditional_go_final_study3_close_mmlib100", "p0_count": 0, "p1_count": 0, "tests_verified": true, "tier1_verdict": "PASS", "tier2_verdict": "CONDITIONAL_GO_STUDY3_CLOSE_MMLIB100", "disagreement_status": "aligned", "goal_achieved": false, "p0_escalation_stage": "normal", "perf_detour_stage": "normal", "summary": "Round 7 closed: clean 150/150 MMLIB100 dev gate (ELIGIBLE=True, 0/17 passed, 78 confirmation classes permanently sealed) + Astra Pro R7 proof audit (existing Theorems 1/1B/1C/2, Lemma 4, Prop 1/2 passed with 0 fatal errors) + independent verification of new Theorem 3 constructive two-sided acquisition boundary (27<=H*_cube<=220, matched L=2 zero-value falsifier) & exact rational Lemma 4 table. Advancing to final Round 8 (proof amendments + bounded Study 3 + release manifest -> code_stage_complete).", "added_issues": [], "resolved_ids": []}
- **Recorded evidence checks**: verified, verified, verified, verified, verified, verified, verified

## 0. Mandatory North-Star Roadmap Check (Prevent Drift & Allow Principled Pivots)
Always cross-check this round against `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars/workflow/ROADMAP.md` (original architecture, core research thesis, and prior approved revisions):
1. Does this round's work advance the core thesis and main-contribution ablations rather than drifting into local micro-fixes or shortcuts?
2. If empirical results reveal that an early roadmap assumption was overly vague or flawed, explicitly propose a `ROADMAP_UPDATE` (with evidence) and update `workflow/ROADMAP.md` instead of silently drifting.

## 1. Mandatory Previous-Issue Resolution Check (Injected into Codex & Web Pro Prompts)
Previous round (`round 7`, verdict=`conditional_go_final_study3_close_mmlib100`) closed all tracked issues. Verify zero regression, zero leakage, and clean ablation validity.

## 2. Standard Code-Loop Audit Questions (Tier-1 Codex & Tier-2 ChatGPT 6.3 Astra Pro)
1. **Previous-Issue Closure**: Are all defects/counterexamples from the previous audit genuinely resolved in code and verified on fresh runs (no shortcuts or narrative-only patches)?
2. **Convergence & Main-Contribution Ablation**: Do experimental metrics show convergence, and does the core mechanism's ablation beat bare baselines and previous milestones without alternative explanations or leakage?
3. **Roadmap Alignment & Next Direction**: Relative to `workflow/ROADMAP.md`, is there any remaining high-leverage next direction or necessary experiment — OR can we declare the code stage complete?
4. **Dual-Model Convergence Declaration**: Explicitly state at the end of your reply:
   - Severity-tagged issues: `P0` (blocking bug/leak/ledger flaw), `P1` (important), `P2` (minor)
   - `new_direction_proposed`: `yes` / `no`
   - `disagreement_status`: `aligned` / `minor` / `ping_pong` (flag if asking to revert something the other model intentionally changed)
   - `goal_achieved`: `yes` / `no` (whether code stage can be considered complete)
   - `verdict`: `code_stage_complete` | `ready_for_paper` | `milestone_passed` | `needs_targeted_fix` | `strategic_fork` | `direction_refuted`

## 3. PI Triage Constitution (For Antigravity Neon)
- **MUST FIX** all verified `P0` code bugs, data/eval leaks, cheating/shortcuts, numerical mismatches, and premature closures.
- **PI FINAL AUTHORITY**: Antigravity (Gemini) owns breakthrough direction and final triage decisions; GPT's overly conservative scope-shrink suggestions may be overruled with written rationale in `04_triage_decision.md`.
- **Fix All P0s First Before 3-Referee / Tier-2 Review (先解决所有 P0 再送三审)**: Whenever any local/self-discovered/Codex `P0` is open (`P0 > 0`), do NOT send to Tier-2 `6.3 Astra Pro` / 3-Referee Panel yet — actively fix all P0s first directly via **Neon Harness -> Codex `gpt-6.3-astra @ ultra` (`workspace-write`)** (max 2 cycles before Stage-2 architectural escalation), re-verify to `P0 = 0`, and then immediately send to Tier-2 / 3-Referee (only exception: Stage-2 `architectural_escalation` after 2 failed Astra cycles).

## 4. Pre-Live-Experiment & Post-Build Mandatory Audit Gate (Hard Anti-Bypass Rule)
- **Plan Review != Code Review**: A prior blueprint/plan review NEVER waives post-build code audit once implementation is written.
- **Quantified Anti-Skip Line**: NEVER skip external review when changed code lines >= `300` (or >= `150` touching core/runner/eval files), even when unit tests pass 100%.
- **Mandatory Gate Before Launching Paid/Large Live Experiments**: Run `loop_controller.py check-pre-experiment <project_root> --experiment-tier <pilot|confirmation|large_sweep>` before burning live LLM/CLI/GPU runs (requires post-build external audit on current `HEAD` for `pilot`, and BOTH Codex `tier1` + ChatGPT Web `6.3 Astra Pro` `tier2` post-build audits on frozen `HEAD` for `confirmation`/`large_sweep`).
- **Mandatory Pre-Launch Scale-Safety Tri-Audit (`> 1` Account OR `>= 2` CLI Threads)**: Before launching ANY large-scale task using `> 1` account or `>= 2` concurrent CLI threads, ALWAYS audit **(1) Code Efficiency** (hot loops/cProfile/idempotent resume), **(2) Network Traffic Leakage** (prompt/context bloat, base64/image blobs, uncapped retries/missing timeouts, per-worker redundant fetches), and **(3) Disk Space Abuse** (free disk >= 15 GB, no per-run repo/data duplication, bounded log/checkpoint size), then run `loop_controller.py check-scale-safety` -> `record-scale-audit` -> `check-pre-experiment --accounts <A> --cli-threads <T>`.

## True While-Loop Stop Rule
After every result and on every wake, check the current ledger, evidence, scope, pending work and remaining budget. Reassess the original objective before closing it.
If an authorized next step remains, set `new_direction_proposed` to `yes` and `goal_achieved` to `no`. The owner must resume existing work or execute that step with a fresh round brief. A milestone alone cannot close a continuing objective.
Honor user stops and hard limits. Record unavoidable decisions or dependencies as holds. Only report completion after verifying the requested deliverables and checking that no useful in-scope work remains.
