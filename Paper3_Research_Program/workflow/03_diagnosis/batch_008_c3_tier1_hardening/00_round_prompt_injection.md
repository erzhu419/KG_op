# Round 8 — Code & Experiment Loop Prompt Pack

- **Batch**: `03_diagnosis/batch_008_c3_tier1_hardening`
- **Loop Type**: `code`
- **Codex Audit Enabled**: `True`
- **North-Star Roadmap Anchor**: `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/workflow/ROADMAP.md`
- **Routed Codex Account**: `erzhu419-gmail` (`erzhu419@gmail.com`, used=14.0%, rem=86.0%, CODEX_HOME=`/home/erzhu419/.codex-accounts/erzhu419-gmail`)
- **Codex Quota Advisory (`erzhu419-me`)**: REDEEM_NOW_FULL: 100% used, voucher expires 12-13 06:43 (7d05h)
- **Codex Quota Advisory (`erzhu419-me`)**: FREE_EXHAUSTED_REDEEM_VOUCHER_BEFORE_CREDITS

## 0. Mandatory North-Star Roadmap Check (Prevent Drift & Allow Principled Pivots)
Always cross-check this round against `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/workflow/ROADMAP.md` (original architecture, core research thesis, and prior approved revisions):
1. Does this round's work advance the core thesis and main-contribution ablations rather than drifting into local micro-fixes or shortcuts?
2. If empirical results reveal that an early roadmap assumption was overly vague or flawed, explicitly propose a `ROADMAP_UPDATE` (with evidence) and update `workflow/ROADMAP.md` instead of silently drifting.

## 0.5 MANDATORY P0 ANTI-STUCK ESCALATION — Neon Harness -> Codex `gpt-6.2-astra` (`ultra`)
- **Escalation Triggered**: `reopened_or_cyclic_p0` (Carbon exceeded `2` failed P0 repair cycles; Astra cycles used so far: `0/2`; stop looping Carbon on this P0!).
- **Stuck / Cyclic P0 IDs**: `C3-P0-1`
- **Strict Division of Labor**: **Neon STILL owns the full plan, diagnosis, architectural guardrails, and harness** — NEVER surrender strategy to Codex. Neon writes a tight Surgical Harness Prompt containing: (1) exact stuck/cyclic P0 IDs & reproduction commands, (2) summary of what Carbon already tried and why it failed/cycled, (3) exact Neon-approved design & allowed file whitelist, (4) hard ban on drifting from `workflow/ROADMAP.md` or deleting tests/features, (5) exact verification tests Astra must pass before returning diff + proof to Neon.
- **Harness Execution Command (`gpt-6.2-astra` @ `ultra`, `workspace-write`)**:
  ```bash
  python3 "$HOME/.aris/relay-dir/loop_controller.py" run-codex "/home/erzhu419/mine_code/KG_op/Paper3_Research_Program" --loop-type code --sandbox workspace-write --model gpt-6.2-astra --effort ultra --prompt-file "<neon_astra_harness_prompt.md>" -o "<codex_astra_fix_report.md>"
  ```

## 1. Mandatory Previous-Issue Resolution Check (Injected into Codex & Web Pro Prompts)
Verify **each** open item from the previous round and mark it `RESOLVED`, `PARTIAL`, or `UNRESOLVED` (explicitly catch premature closure claims, cheating/shortcuts, or newly introduced regressions/leaks):

- **[C3-P0-1 | P0 | audit]** Regenerate and verify exact optimizer proposal provenance in replay_c3_arm
- **[C3-P0-2 | P0 | audit]** Enforce pre-opt R_pop=200000 Gate 4 in submit, pin R_pop in frozen aggregate, verify every static ref fails Regime2A itself
- **[C3-P0-3 | P0 | audit]** Eliminate stale SR alarm latch in update_epoch and require actionable post-onset trigger (triggered and episode_ran) for delay
- **[C3-P0-4 | P0 | audit]** Strictly validate preexisting SUMMARY_EXISTS JSON against manifest and schema before local publication in collect_c3
- **[C3-P1-1 | P1 | audit]** Emit and bind per-arm R_test, n_epochs, n_obs_live and check manifest bootstrap_seed/n_resamples
- **[C3-P1-2 | P1 | audit]** Align ROADMAP and theory brief verbatim with mixture SR, empirical profit hurdle, post-episode reset, and conditional i.i.d. Cert C
- **[C3-P1-3 | P1 | audit]** Use simultaneous familywise >=99.9% Hoeffding radius in population gate and align Gate 1-4 thresholds verbatim in ROADMAP
- **[C3-P1-4 | P1 | audit]** Recheck 5-root isolation before chmod in collect_c3 and surface remote INVALID_COHORT diagnostics on exit 2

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
- **Mandatory Pre-Launch Scale-Safety Tri-Audit (`> 1` Account OR `>= 2` CLI Threads)**: Before launching ANY large-scale task using `> 1` account or `>= 2` concurrent CLI threads, ALWAYS audit **(1) Code Efficiency** (hot loops/cProfile/idempotent resume), **(2) Network Traffic Leakage** (prompt/context bloat, base64/image blobs, uncapped retries/missing timeouts, per-worker redundant fetches), and **(3) Disk Space Abuse** (free disk >= 15 GB, no per-run repo/data duplication, bounded log/checkpoint size), then run `loop_controller.py check-scale-safety` -> `record-scale-audit` -> `check-pre-experiment --accounts <A> --cli-threads <T>`.
