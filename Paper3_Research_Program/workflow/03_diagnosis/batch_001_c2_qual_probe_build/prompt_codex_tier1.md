# Tier-1 Codex Forensic Code & Contract Audit (`Candidate 2: Safe-CB-FNSCBO`)

You are conducting a strict **READ-ONLY** forensic audit of the newly implemented **Candidate 2 (`Safe-CB-FNSCBO`) Qualification Probe** before we launch the 60-shard cluster pilot on `node001–node006`.

## Audit Scope (ONLY inspect files under `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/`)
- `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/workflow/ROADMAP.md`
- `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/docs/01_literature_and_theory_brief.md`
- `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/src/benchmarks/network_benchmarks.py`
- `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/src/models/causal_blanket_gp.py`
- `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/src/optimizers/fnbo_arms.py`
- `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/experiments/run_c2_qual_probe.py`
- `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/experiments/dispatch_c2_cluster.py`
- `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/tests/test_c2_wiring_and_contracts.py`

**Strict Rule**: Stick strictly to concrete code/math/fairness/leakage/dispatcher facts against `ROADMAP.md` and `docs/01_literature_and_theory_brief.md`. Do NOT propose off-roadmap feature creep or invent arbitrary extra experiments.

## Exact Forensic Checklist
1. **4-Arm Fairness & Zero-Cheating Audit (`fnbo_arms.py`, `causal_blanket_gp.py`)**:
   - Verify all 4 arms (`SAAS-MAP-SCBO`, `Composite-Global-SAAS`, `Naive-FN-SCBO`, `Safe-CB-FNSCBO`) receive exact equal budget `B=50`, `n_init=15`, bit-identical `X_init`, identical cheap constraint filter `g_cheap(x) <= 0`, identical SCBO TR controller, identical `n_cand=384`, identical zero-jitter `sample_exact_psd`, and identical `SAASMatern52GP` class/priors/bounds/`max_iter` (especially comparing `Composite-Global-SAAS` vs `Safe-CB-FNSCBO` Expert 2).
   - Check RNG stream usage, anchor selection, candidate generation fallback, and tie-breaking for any asymmetry or subtle bias.
2. **Causal Leakage & Theorem B Mathematical Integrity (`causal_blanket_gp.py`, `fnbo_arms.py`, `run_c2_qual_probe.py`)**:
   - Verify `CausalParentScaler`, GP fits, target normalization, and `predict_obs_moments` use strictly prefix data `0..s-1` during both warmup (`s = 10..14`) and BO (`t = 15..49`) — ZERO look-ahead leakage.
   - Verify Expert 2 (`Full-Ambient SAAS`) uses ONLY `x` (never `y_{<v}`), and `expanded_parent_nodes` enforces strict `topo_pos[u] < topo_pos[v]` acyclicity across all 6 cells.
   - Verify `student_t_log_predictive_density(df=5.0)`, `PrequentialExpertWeights`, and `run_c2_qual_probe.py` raw-receipt recomputation of `A`, `Phi`, and Theorem B slacks.
   - Check `ExactMatern52GP` / `SAASMatern52GP` analytical gradients, Dubrule LOO, and `predict_obs_moments` variance consistency (`v_y = v_f + y_std^2 * (noise_var + jitter + extra_jit)`).
3. **Benchmark & Regime Integrity (`network_benchmarks.py`)**:
   - Verify `Phi(x, y_nodes) == (f_obj, g_exp)` to `< 1e-12` (scalar and batch) and zero extra oracle cost (`c_aux = 0`).
   - Verify `R2_HiddenSpillover` has clean nodes matching `R1` exactly, 2–3 expanded-blanket spillover nodes, AND `>= 1` genuine long-range ambient spillover node whose true spillover variables lie STRICTLY OUTSIDE `expanded_x_idx` and `expanded_parent_nodes`!
   - Verify `R3_ScrambledGraph` truly deranges variable blocks and parent edges while keeping underlying physics identical to `R1`.
4. **Cluster Dispatcher & Fail-Closed Aggregator (`dispatch_c2_cluster.py`, `run_c2_qual_probe.py`)**:
   - Check `stage_and_submit_c2` and `collect_c2` for race conditions, staging/immutability gaps, digest verification bugs, `cd <snap_dir>` before `find`, Paper 1/2/`Latent_Stalactite_BO` isolation, and fail-closed shard/manifest/provenance checks.
   - Verify `aggregate_c2_qual_probe` implements the exact `ROADMAP.md` qualification pass bar without silent fallbacks or missing gates.
5. **Run deterministic verification**: Run `cd /home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket && PYTHONPATH=. pytest -v -W error` (read-only verification; NEVER run multi-seed sweeps or live cluster submits).

## Required Output Structure
- **Findings grouped strictly by severity**:
  - `P0` (blocking bug / leakage / fairness violation / math error / cluster failure) — cite exact file + line + reproduction/impact
  - `P1` (material non-blocking defect worth hardening before pilot)
  - `P2` (minor polish / informational)
- **Verification commands run & exact results**
- **Final line**: `TIER1_VERDICT: PASS` (if `P0 == 0`) or `TIER1_VERDICT: NEEDS_FIX` (if `P0 > 0`).
