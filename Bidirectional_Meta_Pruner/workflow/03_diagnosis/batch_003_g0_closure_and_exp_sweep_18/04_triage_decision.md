# Round 3 Triage & Execution Decision (`batch_003_g0_closure_and_exp_sweep_18`)

- **Trigger**: ChatGPT `6 Pro` Max Round-2 direct source-code audit of commit `7d12f6ceea30fbd9448bd73580b8c638c1f682d7` (`reviews/20261129_0243_round2_g0_signoff_and_pilot_gpt6pro_review.md`).
- **Routing Decision**:
  - **G0 Final Closure (DONE)**: Neon direct surgical fixes + 40/40 pytest (`9.73s`) + Codex `read-only` **`PASS`** (0 P0, 0 P1). Per GPT-6 Pro Round-2 clearance (*"修复该处并补确定性回归测试后，当前 Track A 默认路径可以结束 G0；无需重跑现有 48 实例，无需重跑 12 设施 profiling"*), **G0 is officially closed** without opening a redundant pre-Phase-1A Web review loop.
  - **Option-B 18-Instance Paired Expansion Sweep + 48-Raw Backfill (RUNNING via `carbon-exp-sweep-18`)**:
    1. Backfill exact $T_{\mathrm{gap},r}, T_{\mathrm{cert},r}, T_{K_r}$ (plus $[H((1+r)U_{\mathrm{ref}}), H((1+r)L_{\mathrm{ref}})]$), `root_bound_gap_to_final_incumbent`, and per-facility $r_i = e_i / \bar{e}_i$ ($f_{\mathrm{low}}, f_{\mathrm{int}}, f_{\mathrm{high}}$ + `1e-6` exact boundary fractions) from existing remote 48 raw JSONs (`pilot_48_run_v1`) with ZERO re-solving.
    2. Execute fixed paired 18-instance sweep on `node001–node006` (`I=24, J=48, S=32, gamma=1.35, lambda_F=2.5, xi=0.03, e_bar=0.40 K_i`, 6 new dev base seeds × `lambda_E in {2.5, 4.0, 5.5}`, immutable `run_id = pilot18_exp_sweep_v1`, `threads=1, vram=0, time_limit=60s, mip_rel_gap=1e-4`), plus paired LP Verification vs Fixed-$y$ LP Completion timing (§5.2).
  - **Pre-Registered Family Freeze Rules (§3.5 — Strictly Pre-Algorithmic)**:
    1. Valid solver receipts & controlled solve cost: median solve ~5–30s, at least 5/6 closed within 60s.
    2. Non-degenerate binary opening: median `open_facility_fraction` in `[0.60, 0.85]`.
    3. Genuine interior continuous expansion: prefer cell with at least 4/6 instances satisfying `f_int >= 0.20` (mean utilization in `[0.30, 0.75]` auxiliary only).
    4. Discovery vs proof honesty: inspect true $T_{K_{0.02}}$ (not just $T_{\mathrm{gap},0.02}$); if no sweep cell yields interior continuous expansion, accept the structural result and lock the discrete-dominant family (`g1p35_lF2p5_xi0p03`) + Fixed-$y$ LP Completion framing rather than tuning indefinitely.
    5. Retain existing saturated cell `g1p35_lF2p5_xi0p03` as the discrete-dominant contrast regardless of whether an interior-expansion cell wins!
- **Next Stage (Immediate Anti-Polite-Stop Transition after `#8`)**:
  - Inspect `phase1a_tracka_pilot_48_backfill_metrics.json` & `phase1a_tracka_exp_sweep_18_summary.json`, freeze the Track A Phase 1A native family per §3.5, commit & push the clean G0-closed + 18-sweep checkpoint on `paper2/bidirectional-meta-pruner`, and launch **Phase 1A Track A** on `node001–node006` (capped well inside 180 core-hrs) including:
    - 9 core diagnostic arms across $M_{\mathrm{src}} \in \{8, 20, 50, 120\}$ (`4/4, 10/10, 25/25, 60/60`) × ID + Demand-Stress OOD (`1.25x` frozen network);
    - Early `Full-Domain + Stalagmite Warm-Start` (`L1, L2-Analytic, L2-Neural` on $M_{\mathrm{src}} \in \{20, 120\}$ ID, paired CRN);
    - Structural **Fixed-$y$ LP Completion** control (§5.2, explicitly billed as subsolve vs Verification LP);
    - **Pool-only** vs **Pool + 2.0s Short-MIP** (and quantile-adaptive refinement) under $K_{0.02}(C)$ with marginal break-even $N_{\mathrm{BE}}^W$;
    - Fixed-$N$ unbiased `estimate_region_mass` ($N=256$, key cells $N=1024$) and full projection-failure / full-call `c_R` ledgers.
