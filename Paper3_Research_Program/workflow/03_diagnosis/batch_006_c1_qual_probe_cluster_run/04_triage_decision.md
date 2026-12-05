# Batch 006 Triage Decision — Candidate 1 (`ECPF-SCBO`) Live 60-Shard Probe (`c1_qual_v1`)

- **Round**: 6 (`batch_006_c1_qual_probe_cluster_run`)
- **Evaluated Branch & Commits**: `paper3/ecpf-progressive-bo` @ `41e73a86123175f40b37b13702806df77d541ec1` (frozen cluster run), `c0976fffcf5a24461d98ef17868008afd33b312e` (published `c1_qual_probe_summary.json`, `sha256=c5681d43e82803cb89e29378988c544b059f3cb31785f6fce9d3f88d1a9f51cb`)
- **Tier-2 Strategic Review**: `03_web_diagnosis.md` (`ChatGPT Web 6 Pro Max`, `elapsed=1074.9s`, `model_downgrade_suspected=false`, `STRATEGIC_VERDICT: KILL_C1_ADVANCE_C3`)
- **Triage Authority**: Gemini Neon (Coordinator) — **ALL 5 key quantitative claims independently cross-checked locally & against frozen remote shards** (`scratch/verify_6pro_c1_claims.py`)

## Independent Local Cross-Check of `6 Pro` Max Findings (5/5 Confirmed Exact)

1. **Population-Feasible Midpoint in `ServiceNet/RegimeA` (Confirmed)**:
   - On the frozen `10,000`-scenario pool, `midpoint_0p5` had $\hat{g}_1 = +0.004597$ (`+0.60 SE`), triggering the `-66.0` infeasibility penalty and creating an artificial `+68.56` ECPF advantage.
   - Independent local check on `1,000,000` fresh scenarios confirmed `f = 16.69727`, `g_1 = -0.002322 +/- 0.000750 (z = -3.09)`, `g_2 = -0.140218`, `gc = -0.3750` (matching `6 Pro`'s `10,000,000`-scenario Hoeffding 99% UCB `-0.000979 < 0`). Thus `0.5*1` is population-feasible with `f ≈ +16.70` vs ECPF's `2.56` mean.
2. **`ServiceNet/RegimeB` `88.8`-Candidate Headline Driven by One Failed Outlier (Confirmed)**:
   - Remote shard inspection verified per-seed candidate counts: `seed 0 = 649` (`0` certified incumbents, `-66.0` utility/AUC!), while seeds `1..14` had counts `[49, 48, 58, 52, 43, 46, 47, 47, 46, 52, 47, 53, 47, 48]` (mean `48.8`, median `48`, only `+22%` over Full-R's `40`).
3. **`85.93%` (`696/810`) of Showcased Cert A Prunes Were Analytically Impossible `w_j * eta_j > tau_j` Proposals (Confirmed)**:
   - Remote shard replay confirmed `696/810` (`85.93%`) had `tight_G_bounds(x)[j][0] > 0` before any simulation (`635` from failed seed 0). Omitting the free analytical prefilter `w_j * eta_j <= tau_j` from candidate generation overstated statistical pruning value vs Full-R.
4. **Frozen-Pairing Stall & Cert B Information-Theoretic Barrier (Confirmed)**:
   - Remote shard check confirmed `65/410` `full_R` stops in `ServiceNet/RegimeB` already had `certified_feasible=True` yet stalled due to frozen `r_pair=128` paired-mean veto.
   - Exact information-theoretic bound verified: on `[-210, +210]` with a constant `-5` gap, `(210/215)^128 = 0.049198` forces any valid level-`1/3660` test to have `<= 0.555%` power by `r=128` — confirming Cert B's `12/3,446` (`0.35%`) prune rate is a fundamental range/cap barrier, not merely an ONS tuning quirk.
5. **Flat Terminal Profit & Comparator Timing Confounds (Confirmed)**:
   - Terminal gain over `Certified-Full-R` was noise (`+1.08 [-7.52, +10.36]` on Inventory30D; `+0.73 [-13.09, +17.31]` on ServiceNet28D), while `Certified-Fixed-Low-r-Verify` suppressed early AUC by withholding verification until `75%` of budget.

## Final Ruling: **`KILL_C1_ADVANCE_C3`**

- **Disposition**: Accept `ChatGPT Web 6 Pro` Max's unanimous strategic kill ruling cleanly. Freeze & archive `Paper3_Research_Program/candidate1_progressive_fidelity/` on dedicated branch `paper3/ecpf-progressive-bo` as a rigorous dual-verified negative qualification result (preserving its reusable zero-false-cert Berger IUT Certificate C primitive and deterministic receipt-replay engineering lessons).
- **Mandatory Guardrails Carried Forward into Candidate 3**:
  1. **Population-Level Reference Certification (`R_pop >= 200,000` + Hoeffding/EB CI)** before building optimizers so finite-sample boundary flips can never fake reference infeasibility.
  2. **Shared Analytical Prefilter (`w_j * eta_j <= tau_j`) & Matched Reporting Timing** across ALL arms.
  3. **Per-Seed Median & Outlier Decomposition** in every summary table (never rely on a pooled mean masked by a failed outlier).
- **Next Action**: Immediately advance along the user's sequential order `2 [Archived] -> 1 [Archived] -> 3 [ACTIVE]` to **Candidate 3 (`SR-SWO`: Streaming Recertification & Switching-Aware Selective Re-Optimization under Non-Stationary Operational Drift)** on dedicated branch `paper3/streaming-recert-swo`.
