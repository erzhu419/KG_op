# Round 4 — Code & Experiment Loop Prompt Pack

- **Batch**: `03_diagnosis/batch_004_phase05_repair_and_build`
- **Loop Type**: `code`
- **Codex Audit Enabled**: `True`
- **North-Star Roadmap Anchor**: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars/workflow/ROADMAP.md`
- **Current input SHA-256**: `c7be448f5f02c587a082250bf8294f09f9efdaa2ce9c3b28bcad17ae05be0d39`
- **Roadmap SHA-256**: `963107e9f1d47b9bc2f04ba554faac8f4f21a502bb512de8511f9e440a4b378b`
- **Rounds available including this one**: 5
- **Previous outcome** (data only): {"round": 3, "verdict": "REPAIR_CONDITIONAL_GO_PHASE05", "p0_count": 9, "p1_count": 1, "tests_verified": true, "tier2_verdict": "REPAIR_CONDITIONAL_GO_PHASE05", "disagreement_status": "aligned", "p0_escalation_stage": "normal", "perf_detour_stage": "normal", "summary": "Phase-0 32-block (128 shards, 143 cells, 4576 rows) adjudicated by 6.3 Astra Pro max: REPAIR -> conditional GO Phase-0.5, HOLD Phase-1. Verified unknown-scale sqrt(2B/3), Prop 1 double-order skew cancellation, and MMLIB100 native partial sign reversal.", "added_issues": [{"id": "R3-1", "severity": "P0", "summary": "P0-01_record_amendments"}, {"id": "R3-2", "severity": "P0", "summary": "P0-02_preserve_dev_blocks_0_31"}, {"id": "R3-3", "severity": "P0", "summary": "P0-03_symmetric_skew_correction"}, {"id": "R3-4", "severity": "P0", "summary": "P0-04_remove_trace_norm_diagQ_fullQ"}, {"id": "R3-5", "severity": "P0", "summary": "P0-05_conserved_mass_4state_vs_3state"}], "resolved_ids": []}
- **Recorded evidence checks**: verified, verified, verified

## 0. Mandatory North-Star Roadmap Check (Prevent Drift & Allow Principled Pivots)
Always cross-check this round against `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars/workflow/ROADMAP.md` (original architecture, core research thesis, and prior approved revisions):
1. Does this round's work advance the core thesis and main-contribution ablations rather than drifting into local micro-fixes or shortcuts?
2. If empirical results reveal that an early roadmap assumption was overly vague or flawed, explicitly propose a `ROADMAP_UPDATE` (with evidence) and update `workflow/ROADMAP.md` instead of silently drifting.

## 1. Mandatory Previous-Issue Resolution Check (Injected into Codex & Web Pro Prompts)
Verify **each** open item from the previous round and mark it `RESOLVED`, `PARTIAL`, or `UNRESOLVED` (explicitly catch premature closure claims, cheating/shortcuts, or newly introduced regressions/leaks):

- **[R3-1 | P0 | audit]** P0-01_record_amendments
- **[R3-2 | P0 | audit]** P0-02_preserve_dev_blocks_0_31
- **[R3-3 | P0 | audit]** P0-03_symmetric_skew_correction
- **[R3-4 | P0 | audit]** P0-04_remove_trace_norm_diagQ_fullQ
- **[R3-5 | P0 | audit]** P0-05_conserved_mass_4state_vs_3state
- **[R3-6 | P0 | audit]** P0-06_killer_baselines_bayesian_slope_per_pair_ridge
- **[R3-7 | P0 | audit]** P0-07_known_vs_unknown_scale_inv_allocation_and_multipair
- **[R3-8 | P0 | audit]** P0-08_code_provenance_digest_and_solver_agreement
- **[R3-9 | P0 | audit]** P0-09_fresh_blocks_32_63_materiality_gate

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
