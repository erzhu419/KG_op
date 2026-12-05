# Paper 3 (`KG_op`) — Sequential High-Advantage Research Program (`Candidate 2 -> 1 -> 3`)

- **Workspace**: `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program`
- **Hard Isolation Boundaries (ZERO TOUCH)**:
  - Paper 1 (`../SC-OLH-KG/`, `../OR_Submission_GP_FTA_Final_20261120/`): **FROZEN**
  - Paper 2 (`../Bidirectional_Meta_Pruner/`): **FROZEN**
  - Archived Paper 3 v1/v2 (`../Latent_Stalactite_BO/`): **FROZEN** (archived negative result `STAGE_P_KILL_DO_NOT_PROMOTE_PHASE1`)
- **Compute Policy (`AGENTS.md`)**: All multi-seed experiments run strictly on `node001–node006` via `scheduleurm` `submit-cpu-batch` (`vram=0`, single-threaded `OMP/OPENBLAS/MKL/NUMEXPR=1`, live free physical cores only). Local work limited to editing, small inspections, deterministic wiring tests, and reading compact results.
- **Core Design Rules (Learned from `Latent_Stalactite_BO` Kill + `Asumption Agent` U5 Success)**:
  1. **Zero upfront sunk-cost tax** (`c_aux = 0` free structural/intermediate simulator states, or zero-upfront selective per-candidate screening).
  2. **Irreplaceable structural capability gap** vs strong `SAAS-MAP-SCBO` AND matched information controls under identical total cost & equal cheap constraints.
  3. **Decision/cost/certification-aligned theory** (not predictive log-loss regret masquerading as optimization gain).
  4. **Sequential Qualification Funnel (`2 -> 1 -> 3`)**: Qualify Candidate 2 first with a brutal, confound-free Qualification Probe on `node001–node006`; promote ONLY on an overwhelming, audit-clean structural win; otherwise fail-fast to Candidate 1 -> Candidate 3.

---

## Active Stage: Candidate 2 — Misspecification-Safe Causal-Blanket Function-Network Constrained BO (`Safe-CB-FNSCBO`)

- **Directory**: `Paper3_Research_Program/candidate2_causal_blanket/`
- **Core Hypothesis**:
  > In high-dimensional constrained network simulation optimization ($d = 60\text{–}100$), high-fidelity simulators emit subsystem intermediate states $Y = (y_1, \dots, y_K)$ at **zero extra oracle cost** (`c_aux = 0`). Modeling each subsystem via its low-dimensional local causal blanket $\text{pa}(v)$ ($d_v \ll d$) combined with a **zero-oracle-cost per-node prequential misspecification shield** (`{Local-Blanket GP, Expanded-Blanket GP, Full-Ambient SAAS GP}`) delivers:
  > 1. **R1 (`ExactGraph`)**: Overwhelming equal-budget feasible utility $A$ & early-feasibility dominance over BOTH black-box `SAAS-MAP-SCBO` AND matched `Composite-Global-SAAS` (isolating the causal-blanket topology lift!).
  > 2. **R2 (`HiddenSpillover`)**: Decisive win over BOTH rigid `Naive-FN-SCBO` (which breaks on unmodeled spillovers) AND `SAAS-MAP-SCBO` / `Composite-Global-SAAS`, while preserving **local noninterference** on unaffected nodes.
  > 3. **R3 (`ScrambledGraph`)**: Strict non-inferiority vs `SAAS-MAP-SCBO` (zero negative transfer!) while crushing rigid `Naive-FN-SCBO`.

- **Qualification Pass Bar (Before Full Paper Commit)**:
  - Complete `60`-shard paired dev qualification probe (`10` seeds `0..9` × `2` domains `SupplyNet60D` & `TrafficGrid64D` × `3` regimes `R1/R2/R3` × `4` arms = `240` arm runs on `node001–node006`), audited by Codex `read-only` + ChatGPT Web `6 Pro` Max:
    - **R1**: `Safe-CB-FNSCBO` beats `SAAS-MAP-SCBO` AND `Composite-Global-SAAS` cleanly (mean $\Delta A \ge +0.08$, 95% LCB $> 0$) on BOTH domains.
    - **R2**: `Safe-CB-FNSCBO` beats BOTH `Naive-FN-SCBO` AND `SAAS-MAP-SCBO` (95% LCB $> 0$).
    - **R3**: `Safe-CB-FNSCBO` maintains non-inferiority vs `SAAS-MAP-SCBO` (95% LCB $> -0.02$) and crushes `Naive-FN-SCBO`.
  - If Candidate 2 fails this bar -> immediately archive and advance to **Candidate 1 (`Envelope-Certified Progressive-Fidelity BO`)** -> **Candidate 3 (`Streaming Recertification & Switching-Aware Re-Optimization`)**.
