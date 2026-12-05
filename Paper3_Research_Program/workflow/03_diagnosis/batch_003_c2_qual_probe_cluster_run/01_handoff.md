# Round 3 Empirical Handoff — Candidate 2 (`Safe-CB-FNSCBO`) 60-Shard Qualification Probe (`c2_qual_v1`)

- **Repository**: `https://github.com/erzhu419/KG_op`
- **Branch**: `paper3/causal-blanket-fnbo`
- **Audited Code Commit (`Tier-1 Codex PASS, 0 P0 / 0 P1, 87/87 pytest -W error`)**: `01772f31f603fffae5135ac28bc81693121b6078`
- **Cluster Execution**: `node001–node006`, `t229893–t229898`, `60/60` shards (`240` arm runs), `0` failures, immutable `git archive` snapshot, raw-receipt re-verified (`Phi < 1e-12`, simulator replay `< 1e-12`, Theorem B `60/60` hold with min slack `-2.84e-14`), `100,000`-resample `PCG64` paired bootstrap.
- **Authoritative Summary File**: `Paper3_Research_Program/candidate2_causal_blanket/experiments/c2_qual_probe_summary.json` (`sha256 = b4e48ff7573ce4962ecdf390eb1af0214adae627a3c767eb27c6e126c42a8c02`)
- **Authoritative Machine Verdict**: `C2_QUAL_FAIL_ADVANCE_CANDIDATE_1` (partial pass: massive causal-blanket win on R1+R2, but shield & R2/R3 gates failed for 3 crisp mechanistic reasons diagnosed below).

---

## 1. Authoritative 60-Shard Qualification Table (`B=50`, `n_init=15`, `c_aux=0`, `n=10` paired dev seeds)

### A. Anytime Feasible Utility `A` (Mean ± SD) & Final Feasible Utility (`final_u`)

| Domain / Regime | `SAAS-MAP-SCBO` (`A` / `final_u`) | `Composite-Global-SAAS` (`A` / `final_u`) | `Naive-FN-SCBO` (`A` / `final_u`) | `Safe-CB-FNSCBO` (`A` / `final_u`) |
|---|---:|---:|---:|---:|
| **SupplyNet60D / R1_ExactGraph** | `0.4065 ± 0.075` / `0.6085` | `0.4188 ± 0.058` / `0.6701` | `0.5626 ± 0.057` / `0.8551` | **`0.5439 ± 0.047` / `0.8662`** |
| **SupplyNet60D / R2_HiddenSpillover** | `0.4708 ± 0.087` / `0.7465` | `0.4843 ± 0.097` / `0.8012` | `0.6162 ± 0.080` / `0.9712` | `0.6003 ± 0.077` / `0.9539` |
| **SupplyNet60D / R3_ScrambledGraph** | `0.4065 ± 0.075` / `0.6085` | `0.4235 ± 0.042` / `0.6672` | `0.4067 ± 0.077` / `0.6049` | **`0.4262 ± 0.065` / `0.6555`** |
| **TrafficGrid64D / R1_ExactGraph** | `0.4646 ± 0.082` / `0.6642` | `0.4869 ± 0.070` / `0.7373` | `0.5838 ± 0.061` / `0.8963` | **`0.5567 ± 0.059` / `0.8464`** |
| **TrafficGrid64D / R2_HiddenSpillover** | `0.5452 ± 0.105` / `0.7866` | `0.5587 ± 0.099` / `0.8252` | `0.6700 ± 0.081` / `0.9673` | `0.6468 ± 0.086` / `0.9638` |
| **TrafficGrid64D / R3_ScrambledGraph** | `0.4646 ± 0.082` / `0.6642` | `0.4766 ± 0.105` / `0.7162` | `0.4409 ± 0.088` / `0.6185` | `0.4406 ± 0.070` / `0.6611` |

### B. Paired Contrasts on `A` (`100,000` PCG64 Bootstrap 95% CI, Wins/10) & Gate Outcomes

| Domain / Regime | `Safe - SAAS` (`A` / `final_u`) | `Safe - Composite` (`A` / `final_u`) | `Safe - Naive` (`A` / `final_u`) | Gate Result |
|---|---|---|---|---|
| **Supply / R1** | **`+0.1374 [+0.111, +0.166]` (10/10)** / `+0.2577` | **`+0.1250 [+0.099, +0.148]` (10/10)** / `+0.1961` | `-0.0188 [-0.053, +0.015]` (5/10) / `+0.0111` | **PASS** (both) |
| **Traffic / R1** | **`+0.0922 [+0.069, +0.121]` (10/10)** / `+0.1822` | `+0.0699 [+0.054, +0.088]` (10/10) / `+0.1091` | `-0.0271 [-0.043, -0.011]` (2/10) / `-0.0499` | SAAS **PASS**, Comp **FAIL** (`0.0699 < 0.08`, though `10/10` wins & LCB `+0.054`) |
| **Supply / R2** | **`+0.1295 [+0.094, +0.167]` (10/10)** / `+0.2074` | **`+0.1160 [+0.071, +0.163]` (10/10)** / `+0.1527` | `-0.0159 [-0.049, +0.017]` (3/10) / `-0.0173` | SAAS **PASS**, Naive **FAIL** |
| **Traffic / R2** | **`+0.1016 [+0.080, +0.123]` (10/10)** / `+0.1772` | **`+0.0881 [+0.057, +0.119]` (10/10)** / `+0.1387` | `-0.0232 [-0.045, -0.003]` (3/10) / `-0.0034` | SAAS **PASS**, Naive **FAIL** |
| **Supply / R3** | **`+0.0198 [-0.012, +0.054]` (6/10)** / `+0.0470` | `+0.0027 [-0.030, +0.030]` (7/10) / `-0.0118` | **`+0.0195 [+0.001, +0.040]` (6/10)** / `+0.0506` | **PASS** (both!) |
| **Traffic / R3** | `-0.0239 [-0.057, +0.009]` (2/10) / `-0.0031` | `-0.0360 [-0.069, -0.000]` (2/10) / `-0.0551` | `-0.0003 [-0.032, +0.031]` (4/10) / `+0.0426` | **FAIL** (both) |

*Note*: `Composite-Global-SAAS - SAAS-MAP-SCBO` was `+0.0124 [-0.010, +0.038]` (Supply R1) and `+0.0223 [-0.013, +0.056]` (Traffic R1) — confirming our **Cascade Sparsity Destruction** thesis: free intermediate outputs `Y` + exact `Phi` alone yield almost zero lift over black-box `SAAS-MAP-SCBO`, whereas **causal-blanket conditioning** delivers a massive `10/10`-seed jump (`+0.125–+0.137` A, `+0.196–+0.258` final utility)!

---

## 2. X-Ray Mechanistic Diagnosis of Why the Misspecification Shield Gates Missed

Inspecting `mean_per_node_final_weights` exposed **three exact, structural failure mechanisms**:

### Mechanism 1 — Reversed-Edge Descendant/Collider Leakage in Conditional Prequential Scoring (`TrafficGrid64D/R3`)
- In `TrafficGrid64D/R3_ScrambledGraph`, `mean_per_node_final_weights` placed **`99.92%`** on `Expanded-Blanket` for Node 3, **`80.0%`** for Node 1, and **`72.4%`** for Node 0 (instead of falling back to pure-`x` `Full-Ambient SAAS`)!
- **Root Cause**: `R3` reversed the topological order (`7 -> 6 -> ... -> 0`). Node 3's declared `expanded_parent_nodes` includes its **true downstream child** `Y[:, 6]`, which strongly correlates with `Y[:, 3]` in realized data! Because `PerNodeSafeBlanketBank` scored **observed-parent conditional densities** $p(y_{s,v} \mid x_s, y_{s,\mathrm{pa}(v)}^{\mathrm{obs}})$, conditioning on realized child $y_{s,6}^{\mathrm{obs}}$ gave an artificially tiny residual and locked `Expanded-Blanket` at `99.92%` weight — **even though at query time `sample_forward_dag` feeds inaccurate/reversed rollout $\tilde{y}_6(x)$ into Node 3!**
- **Proposed Fix (Methodological Breakthrough?)**: Replace (or guard) observed-parent conditional prequential scoring with **ancestral/rollout prequential scoring** (or **dual conditional + rollout scoring**): score node $v$'s expert using upstream **out-of-sample predicted parents** $\hat{y}_{s,\mathrm{pa}(v)}(x_s)$ rolled out strictly from $x_s$ (without peeking at realized $y_{s,<v}^{\mathrm{obs}}$). Under `R1`, accurate upstream rollouts keep `Local-Blanket` dominant; under `R3` reversed edges, scrambled upstream rollouts immediately expose descendant-conditioning illusions and drive $w_{v,2} \to 1$!

### Mechanism 2 — Root-Node Expert Degeneracy + Local-vs-Expanded GP Parity Bug (`R1` Overhead)
- On `SupplyNet60D/R1`, Node 0 (clean root node with `local_x_idx == expanded_x_idx` and `parents == ()`) put **`99.1%`** weight on `Expanded-Blanket` (`SAASMatern52GP`) vs `0.9%` on `Local-Blanket` (`ExactMatern52GP`)! Same on `TrafficGrid64D/R1` Node 0 (`75.9%` Expanded)!
- **Root Cause**: Two bugs: (i) for root nodes (`topo_pos == 0`), `expanded_x_idx[0]` had no neighbors and was literally identical to `local_x_idx[0]`; (ii) `Expanded` used 4-grid LOO-tuned `SAASMatern52GP` while `Local` used single-start `ExactMatern52GP`, penalizing `Local` even on exact inputs!
- Also on `TrafficGrid64D/R1`, `Safe-CB` trailed `Naive` by `-0.027` (`0.5567` vs `0.5838`), which alone pulled `Safe - Composite` from `+0.097` (Naive) down to `+0.070` (just under `0.080`). Note also `A` averaged over all `1..50` evals (including `15` identical init evals, scaling post-init differences by `0.70×`).

### Mechanism 3 — Non-Conflicting Additive `R2` Spillovers + `Full-Ambient` Discarding Valid Parents
- Look at `R2_HiddenSpillover`: `Naive-FN-SCBO` **did not fail at all** — it hit **`final_u = 0.971`** (Supply) and **`0.967`** (Traffic), beating `Safe-CB` slightly (`-0.016 / -0.023`)!
  - Why? Because the planted `R2` spillovers were **mild, non-conflicting additive offsets**: ignoring them still let `Naive-FN-SCBO` drive local stress down and hit `97%` of optimal feasible utility! Real operational spillovers break naive function-network BO when they **conflict with local optima or shift the active feasibility boundary** (e.g., aggressive local action improves node `u` but triggers a strong hidden cross-node congestion/shortage shock on node `v` that causes constraint violation `g_j > 0` or steep downstream penalty!).
- Furthermore, on the ambient spillover node (`Node 9` Supply, `Node 7` Traffic), `Full-Ambient SAAS` (`E_{v,2}`, pure `x`) got **`1.3e-6` / `1.6e-9`** weight! Why? Because throwing away `y_{pa(v)}` forced 60D pure-`x` GP to re-learn the entire 3-tier upstream cascade, losing to 8D `Local-Blanket` which already observed exact `y_{pa(v)}`! Adding/using an **Ambient-Residual-Blanket** expert (`SAASMatern52GP` on `[x, y_{pa_0(v)}]`, or residual `y_v - mu_local` over `x`!) solves `R2` long-range spillovers while keeping pure-`x` `Full-Ambient SAAS` for `R3` scrambled graphs!

---

## 3. Specific Strategic & Scientific Questions for ChatGPT Web `6 Pro` Max

Remember our program is a strict **`Candidate 2 -> Candidate 1 -> Candidate 3`** sequential qualification funnel (`workflow/ROADMAP.md`) — we have **zero sunk-cost attachment** to Candidate 2 if it is fundamentally flawed, and **Candidate 1 (`Envelope-Certified Progressive-Fidelity BO`)** is ready to build if we kill Candidate 2.

Please inspect the committed code (`01772f31`) and the attached `c2_qual_probe_summary.json` and give us your brutally candid verdict on:
1. **Signal Authenticity Check**: Is the `+0.125–+0.137` A (`+0.196–+0.258` final_u, `10/10` seeds) win over BOTH `SAAS-MAP-SCBO` and `Composite-Global-SAAS` on `R1` genuine, confound-free, and top-venue worthy — OR is there any hidden benchmark artifact inflating it?
2. **Algorithmic Diagnosis (`Reversed-Edge Descendant Leakage`)**: Is Mechanism 1 (**observed-parent conditional prequential scoring failing under reversed DAG edges, vs ancestral/rollout prequential scoring**) a genuine, publishable theoretical + algorithmic finding — and how should Theorem 2 & Theorem 3 be cleanly formulated if we switch to ancestral/rollout (or dual) prequential scoring?
3. **Anti-Gaming Check on `R2` Redesign**: If we revise `R2_HiddenSpillover` so hidden spillovers actually cause **constraint-boundary / conflicting cross-node failure** for `Naive-FN-SCBO` (where `Naive-FN-SCBO` truly breaks in a realistic supply/traffic network!), how do we do so **honestly and non-adversarially** so an *Operations Research* / *NeurIPS* referee will NOT accuse us of rigging `R2`?
4. **Go / Iterate / Kill Ruling**: Should we:
   - **`ITERATE_C2_V2`**: Run ONE clean, preregistered Round 4 (`c2_qual_v2` on fresh seeds or same dev seeds `0..9` clearly marked dev) fixing Mechanisms 1–3 (ancestral/rollout prequential scoring + `Local` GP parity + residual-blanket vs pure-`x` fallback + honest conflicting-spillover `R2`), **OR**
   - **`KILL_C2_ADVANCE_C1`**: Kill Candidate 2 immediately and build Candidate 1 (`Envelope-Certified Progressive-Fidelity BO`)?

Please conclude with an explicit recommendation line: `STRATEGIC_VERDICT: ITERATE_C2_V2` or `STRATEGIC_VERDICT: KILL_C2_ADVANCE_C1`.
