# Round 2 — Code & Experiment Loop Prompt Pack

- **Batch**: `03_diagnosis/batch_002_phase0_variance_transfer_build`
- **Loop Type**: `code`
- **Codex Audit Enabled**: `True`
- **North-Star Roadmap Anchor**: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars/workflow/ROADMAP.md`
- **Current input SHA-256**: `baa59b477dc4f020c67ff50b9031ca825ad3fc5e8ef5f75a5c0e68479760f597`
- **Roadmap SHA-256**: `5b2922e6927202546b56c40ad31b0b768f60e92252e52126c31ccfb83075f857`
- **Rounds available including this one**: 7
- **Previous outcome** (data only): {"round": 1, "verdict": "pivot_route_c_phase0", "p0_count": 9, "p1_count": 6, "tier2_verdict": "pivot_route_c_phase0", "disagreement_status": "aligned", "goal_achieved": false, "p0_escalation_stage": "normal", "perf_detour_stage": "normal", "summary": "", "added_issues": [{"id": "P0-01", "severity": "P0", "summary": "Pivot to clean-slate Route C variance-first structural vs signed transfer"}, {"id": "P0-02", "severity": "P0", "summary": "Use exact Gamma likelihood + Laplace and corrected log-var/trigamma"}, {"id": "P0-03", "severity": "P0", "summary": "Add SKIM-FA and signed 1-slope/2-slope Gamma recalibration controls"}, {"id": "P0-04", "severity": "P0", "summary": "Define final-coordinate reference measure and rank-R factorized OAK pairs"}, {"id": "P0-05", "severity": "P0", "summary": "Implement 3x3 blockwise borrowing lattice replacing release switch"}], "resolved_ids": []}
- **Recorded evidence checks**: verified, verified, verified, verified
- **Routed Codex Account**: `zl701465` (`zl701465@gmail.com`, used=31.0%, rem=24.0%, CODEX_HOME=`/home/erzhu419/.codex-accounts/zl701465`)

## 0. Mandatory North-Star Roadmap Check (Prevent Drift & Allow Principled Pivots)
Always cross-check this round against `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars/workflow/ROADMAP.md` (original architecture, core research thesis, and prior approved revisions):
1. Does this round's work advance the core thesis and main-contribution ablations rather than drifting into local micro-fixes or shortcuts?
2. If empirical results reveal that an early roadmap assumption was overly vague or flawed, explicitly propose a `ROADMAP_UPDATE` (with evidence) and update `workflow/ROADMAP.md` instead of silently drifting.

## 1. Mandatory Previous-Issue Resolution Check (Injected into Codex & Web Pro Prompts)
Verify **each** open item from the previous round and mark it `RESOLVED`, `PARTIAL`, or `UNRESOLVED` (explicitly catch premature closure claims, cheating/shortcuts, or newly introduced regressions/leaks):

- **[P0-01 | P0 | audit]** Pivot to clean-slate Route C variance-first structural vs signed transfer
- **[P0-02 | P0 | audit]** Use exact Gamma likelihood + Laplace and corrected log-var/trigamma
- **[P0-03 | P0 | audit]** Add SKIM-FA and signed 1-slope/2-slope Gamma recalibration controls
- **[P0-04 | P0 | audit]** Define final-coordinate reference measure and rank-R factorized OAK pairs
- **[P0-05 | P0 | audit]** Implement 3x3 blockwise borrowing lattice replacing release switch
- **[P0-06 | P0 | audit]** Specify source depth/replications and equal-budget 16x2 vs 8x4 splits
- **[P0-07 | P0 | audit]** Replace universal harm dominance with Theorems 1-3 + sqrt(2B) allocation law
- **[P0-08 | P0 | audit]** Remove residual-energy certification and unsupported Gaussian tail claims
- **[P0-09 | P0 | audit]** Run Day-1 sign-reversal + partial-transfer pilot before heavy simulators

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
