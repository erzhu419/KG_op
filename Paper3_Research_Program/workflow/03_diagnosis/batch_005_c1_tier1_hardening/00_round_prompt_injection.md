# Round 5 — Code & Experiment Loop Prompt Pack

- **Batch**: `03_diagnosis/batch_005_c1_tier1_hardening`
- **Loop Type**: `code`
- **Codex Audit Enabled**: `True`
- **North-Star Roadmap Anchor**: `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/workflow/ROADMAP.md`
- **Routed Codex Account**: `erzhu419-gmail` (`erzhu419@gmail.com`, used=10.0%, rem=90.0%, CODEX_HOME=`/home/erzhu419/.codex-accounts/erzhu419-gmail`)
- **Codex Quota Advisory (`erzhu419-me`)**: REDEEM_NOW_FULL: 100% used, voucher expires 12-13 06:43 (7d07h)
- **Codex Quota Advisory (`erzhu419-me`)**: FREE_EXHAUSTED_REDEEM_VOUCHER_BEFORE_CREDITS

## 0. Mandatory North-Star Roadmap Check (Prevent Drift & Allow Principled Pivots)
Always cross-check this round against `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/workflow/ROADMAP.md` (original architecture, core research thesis, and prior approved revisions):
1. Does this round's work advance the core thesis and main-contribution ablations rather than drifting into local micro-fixes or shortcuts?
2. If empirical results reveal that an early roadmap assumption was overly vague or flawed, explicitly propose a `ROADMAP_UPDATE` (with evidence) and update `workflow/ROADMAP.md` instead of silently drifting.

## 1. Mandatory Previous-Issue Resolution Check (Injected into Codex & Web Pro Prompts)
Verify **each** open item from the previous round and mark it `RESOLVED`, `PARTIAL`, or `UNRESOLVED` (explicitly catch premature closure claims, cheating/shortcuts, or newly introduced regressions/leaks):

- **[C1-P0-1 | P0 | audit]** Make crn_diff_bounds clip-safe ([min(lo,0), max(hi,0)] clamped to [-span,span]) and fix ServiceNet quotient bound
- **[C1-P0-2 | P0 | audit]** Require same-stream CRN paired mean > 0 on all ECPF certified promotion fallbacks and align docs
- **[C1-P0-3 | P0 | audit]** Replay full arm decisions, incumbent pairings, Cert A/B/C, promotions, verify schedule, alphas, and incumbent_events in aggregator
- **[C1-P0-4 | P0 | audit]** Enforce strict ROADMAP Gates 1-4 predicates (strict AUC LCB>0, trajectory false-cert<=alpha + uncertified failure, all 4 cells on Gate 4)
- **[C1-P1-1 | P1 | audit]** Unify certified analytical acquisition margin reference delta and shared batch-size schedule across arms and document TR/audit parity
- **[C1-P1-2 | P1 | audit]** Align docs and ROADMAP explicitly with variance floor 1e-10, standardized obs_var cap 25, and MAX_GP_TRAIN_POINTS=256
- **[C1-P1-3 | P1 | audit]** Set f_infeas_floor = L_F - 1.0 (-66.0 < -65.0) and clarify contract-capped operational payoff in docs and ROADMAP
- **[C1-P1-4 | P1 | audit]** Validate all cached checkpoint numeric/bool fields strictly inside receipt verification so malformed checkpoints exit 2
- **[C1-P1-5 | P1 | audit]** Run collect_c1 aggregation via scheduleurm node001-node006 CPU pool, avoid 80M Sobol recomputation, and make collection crash-retryable
- **[C1-P1-6 | P1 | audit]** Remove non-atomic EPERM/EXDEV fallback in _write_json_exclusive, use atomic exclusive remote ln, and enforce realpath 4-root disjointness
- **[C1-P1-7 | P1 | audit]** Use balanced seed-block paired bootstrap across Regime A and Regime B for pooled domain contrasts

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
