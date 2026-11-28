# Round 2 Triage Decision — `batch_002_g0_hardening_and_tracka_pilot`

- **Date**: 2026-11-29
- **Hub Coordinator**: Gemini Neon
- **Triggered By**: ChatGPT `6 Pro` Max direct source-code audit of pushed commit `207204934274c33734d3e78a5a854b2da1c7ea74` ([`reviews/20261129_0214_phase0_g0_and_profiling_gpt6pro_review.md`](../../reviews/20261129_0214_phase0_g0_and_profiling_gpt6pro_review.md)).
- **Verdict from GPT-6 Pro**:
  - **ACCEPTED**: 12-facility MILP, LP recourse, `setSolution` telemetry, and failure-preservation evidence;
  - **GO IMMEDIATELY**: Standalone full-domain cold HiGHS native hardness pilot (48 instances = 8 cells × 6 instances, $24/48/32$);
  - **HOLD**: G0 formal sign-off & Phase 1A 9-arm matrix until surgical defects A1–G, §1.3–1.4, and §2.1 are closed and verified;
  - **MAJOR THEORETICAL UPGRADE (§3.2)**: Proxy upper bounds $\overline{s}_i \ge s_i^\star$ do **NOT** need exchangeability among themselves (only ideal $s^\star(C_i)$ requires exchangeability $\implies$ Pool-only, 2s Short-MIP, and adaptive witness budget prioritization onto quantile-controlling calibration tasks are 100% valid for both marginal split-conformal and PAC!).

## 1. Triage Table

| ID | GPT-6 Pro Audit Finding | Severity | Neon Verdict | Assigned Owner |
|---|---|---|---|---|
| A1 | `find_epsilon_opt_witness` missing `instance_hash` & `scenario_hash` binding + witness receipt + relative $K_r(C)$ + HiGHS callback pool | P0 | **ACCEPT** | Codex CLI `workspace-write` |
| A2 | `VerificationResult.authorizes_hard_exclusion` enum rank lets `REGION` exclude whole `BINARY_CONFIGURATION` | P0 | **ACCEPT** | Codex CLI `workspace-write` |
| B | `is_superset_domain` polytope `np.allclose` accepts shrinking normal-vector tilts | P0 | **ACCEPT** | Codex CLI `workspace-write` |
| C | `L1ParametricLaw.predict_marginal_stats` returns canonical coordinates as native when custom `encode_fn` is active | P0 | **ACCEPT** | Codex CLI `workspace-write` |
| D | `L2NeuralCFM._integrate_ode` online adaptation uses batch mean $\bar{Z}_k$, making law depend on batch size $k$ | P0 | **ACCEPT** | Codex CLI `workspace-write` |
| E | Double-counting in `generation_sec`/`wall_sec`/`oracle_calls`; inconsistent `sample()` timing boundaries; `auto_compare_cold=True` default | P0 | **ACCEPT** | Codex CLI `workspace-write` |
| F | `low_rank_manifold_theorem_applicable` & `nu_positive` conflate implementation flags with theorem assumptions | P0 | **ACCEPT** | Codex CLI `workspace-write` |
| G | `audit_witness_set_score` allows positive `tol` silently widening quality set | P0 | **ACCEPT** | Codex CLI `workspace-write` |
| §1.3 | Sequential batch-scan rejection ratio still has stopping bias; add fixed-$N$ `estimate_region_mass` & realized `c_R` | P1 | **ACCEPT** | Codex CLI `workspace-write` |
| §1.4 | Continuous full-domain fallback binary reset; projection failure preservation; `repair_candidate` reference-point consistency | P1 | **ACCEPT** | Codex CLI `workspace-write` |
| §2.1–2.3 | Separate frozen-capacity OOD demand stress; run 48-instance $24/48/32$ cold HiGHS native hardness pilot on `node001–node006` | P1 / Pilot | **ACCEPT** | Carbon `/swarm` (`carbon-cluster-pilot`) |
| §1.5 & §3.2 | Update docs (`README`, `02`, `03`, `05`, `ROADMAP`) to v1.2.2: "至少保留一个近优解", §3.2 upper-bound dominance proof, §3.5 $K_r(C)$, §2.5 early Phase 1A full-domain warm-start | Doc Sync | **ACCEPT** | Neon Direct Edit |

## 2. Parallel Execution Routing (Decision 2B)
- **Neon Direct Edit**: Sync `README.md`, `02`, `03`, `05`, `workflow/ROADMAP.md` to v1.2.2.
- **Codex CLI (`workspace-write`, `gpt-6.2-sol`, background `run_command` to avoid 3-min MCP timeout)**: Surgical fixes A1–G + §1.3–1.4 + §2.1 + deterministic counterexample regression tests + refreshed affected 12-fac micro-profiling.
- **Carbon `/swarm` (`carbon-cluster-pilot`, `gemini-4-carbon-high`, disjoint new files)**: Isolated cluster venv `bmp-py310-20261129` + 48-instance $24/48/32$ cold HiGHS hardness pilot via `scheduleurm submit-cpu-batch` on `node001–node006`.
