# Round 1 Triage Decision — `batch_001_phase0_v1_2_1_contracts_and_profiling`

- **Date**: 2026-11-29
- **Hub Coordinator**: Gemini Neon
- **Entry State**: `REVIEW_RETURNED` $\to$ `PLAN_READY` (ChatGPT 6 Pro Round-2 review granted **GO for Phase 0** while flagging 7 surgical v1.2.1 contract/doc patches P0-1..P0-7 and 7 Paper 1 honest-inheritance red lines).
- **Web Thread**: `KG_op-bmp-review-gpt` (ChatGPT 6 Pro Max, reused).

## 1. Triage of GPT-6 Pro Round-2 Critique

| Critique Item | Severity | Neon Verdict | Action in Round 1 |
|---|---|---|---|
| Paper 1 honest inheritance (delete `+0.012` static-archive claim, "strictly orthogonal", "only reusing verifier", "$N_{\mathrm{BE}}$ is new") | High (OR ethics / novelty) | **ACCEPT** | Direct Neon doc rewrite across `README.md`, `01`, `03`, `04` (7 Red Lines). |
| P0-1 Set-score numerical inner subset $K_i(\varepsilon_{\mathrm{opt}})$ + verified witness upper bound $\overline{S}_i$ | High (Math correctness) | **ACCEPT** | Frozen in `02`, implemented & tested in `stalactite/calibration.py` + `track_a_2sp_cflp.py`. |
| P0-2 Joint score threshold mapping ($q_b = a_b \hat{q}, q_c = a_c \hat{q}$) & non-colliding symbols ($\varepsilon_{\mathrm{opt}}, \kappa, \eta_B$) | High (Code/Math bug risk) | **ACCEPT** | Frozen in `src/core/interfaces.py` & `02`, implemented in `stalactite/`. |
| P0-3 Rejection-sampling strict speedup condition ($\kappa > \rho$ AND $c_V/c_G > (1-\kappa)/(\kappa-\rho)$) + general $\overline{c}_{V\mid R}$ ratio | High (Math correctness) | **ACCEPT** | Frozen in `02`, implemented in `rendezvous/budget_guard.py`. |
| P0-4 Distinguish $Q(x\mid C)$ (`base_generator`) vs $Q(x\mid C, x\in R)$ (`exact_conditional_rejection`) & 7 `SamplingSemantics` | High (Interface honesty) | **ACCEPT** | Frozen in `src/core/interfaces.py`, enforced across `stalactite/` & `stalagmite/`. |
| P0-5/P0-6 False-certification $E_{\mathrm{FC}}$, 4 deployment outcomes, shared $\sum_{b,j}\delta_{b,j}\le\delta_{\mathrm{verify}}$, deterministic scope for $B_0$ | High (Risk ledger) | **ACCEPT** | Frozen in `src/core/interfaces.py` & `02`, enforced in `budget_guard.py`. |
| P0-7 Discrete Lipschitz scope, zero-measure manifold reachability, repair units, `MetricAvailability`, $p_R \in \{0,1\}$ hit-count boundary | Medium-High | **ACCEPT** | Frozen in `interfaces.py`, tested via 6 unified Track S counterexamples. |
| 6 unified Track S counterexample IDs + 7-item 12-facility `highspy` profiling | High (G0 Gate) | **ACCEPT** | Dispatched to parallel Carbon `/swarm` workers. |
| "Do not drop Track B/C prematurely; let real profiling & Phase 1A guide Phase II convergence" | Strategic | **ACCEPT** | Preserves user's locked multi-track + 3-stalagmite + 4-$M$ sweep plan. |

## 2. Execution Routing (Decision 2B)

- **Neon Direct Edits**: Sync all 6 plan docs (`README.md`, `01`–`05`) to v1.2.1; freeze `src/core/interfaces.py`; maintain `workflow/ROADMAP.md`.
- **Carbon `/swarm` Worker 1 (`carbon-core-g0`, `gemini-4-carbon-high`, `workspace="inherit"`)**: Implement `src/core/config.py`, `src/stalactite/*`, `src/rendezvous/*`, `src/benchmarks/track_s_counterexamples.py`, `tests/test_g0_contracts.py` (strictly disjoint files).
- **Carbon `/swarm` Worker 2 (`carbon-tracka-highspy`, `gemini-4-carbon-high`, `workspace="inherit"`)**: Create isolated `.venv_bmp/` with pinned `highspy`, implement `src/stalagmite/*` (`L1`, `L2-Analytic`, `L2-Neural`), `src/benchmarks/track_a_2sp_cflp.py`, `tests/test_tracka_highspy.py`, and run deterministic 12-facility 8/32-scenario micro-profiling (`experiments/phase0_tracka_12fac_profile.json`).

## 3. Planned Post-Build Review Routing (Decision 2A)

- Once both Carbon workers finish and local G0 + Track A wiring tests pass 100%, Neon will:
  1. Independently verify all test outputs and inspect `phase0_tracka_12fac_profile.json`;
  2. Run a targeted Codex (`read-only`) local forensic check if any subtle contract/leakage/numerical residual anomaly appears;
  3. Send the concise Phase 0 G0 verification + 12-facility profiling summary to ChatGPT `6 Pro` Max on reused thread `KG_op-bmp-review-gpt` to confirm G0 clearance and calibrate Track A facility/scenario scale before Phase 1A cluster submission (`scheduleurm` `node001–node006`).
