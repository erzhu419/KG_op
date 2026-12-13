# Four Structural Meta-Priors (`MetaPrior_FourPillars`) — Research ROADMAP

> **Workspace**: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars`  
> **Git Isolation**: Dedicated branch `paper4/four-meta-priors` (branched cleanly from `main`, **ZERO edits** to Paper 1 `SC-OLH-KG/`, Paper 2 `Bidirectional_Meta_Pruner/`, or Paper 3 `Paper3_Research_Program/`).  
> **Cluster Policy (`AGENTS.md`)**: Local WSL strictly for editing, unit/wiring checks, and compact summaries; all multi-seed / multi-domain compute runs on remote `scheduleurm` (`node001–node006`, `vram=0`, `OMP/MKL/OpenBLAS_NUM_THREADS=1`).  
> **Orchestration**: Adaptive Neon-Hub (`Neon` Harness + `Codex gpt-6.3-astra @ ultra` coder/auditor + ChatGPT Web `6.3 Astra Pro` max analyst; **ZERO `/swarm` workers**).  
> **Web Alias**: `MetaPrior-FourPillars-code-gpt` (ChatGPT Web `6.3 Astra Pro` max).

---

## 1. Strict Zero-Overlap Isolation Against Existing `KG_op` Portfolio

| Paper | Branch / Directory | Problem & Core Mechanism | Isolation Boundary vs. This Paper |
| :--- | :--- | :--- | :--- |
| **Paper 1** | `auto/paper1-or-integration` (`SC-OLH-KG/`) | Certification-aligned search (`CA-TS` / `Cascade KG`) + 3-slot binomial cascade verification given a **hand-crafted 12D physical exposure summary $\psi(x)$**. | **FROZEN (OR submission ready).** Paper 4 MUST NOT use Paper 1's 12D $\psi(x)$, 3-slot verification cascade, EC-KG, or Paper 1's theorems/tables. |
| **Paper 2** | `paper2/or-flagship-upgrade` (`Bidirectional_Meta_Pruner/`) | Distribution-free set-level conformal localization (`OptSet-Loc`) in repeated MILPs. | **FROZEN / DISJOINT.** Discrete MILP conformal sets vs. continuous high-D stochastic simulation surrogates. |
| **Paper 3** | `Paper3_Research_Program/` | Binary moments / empirical exclusions (and archived `Latent_Stalactite_BO`). | **FROZEN / DISJOINT.** |
| **Paper 4 (This Project)** | `paper4/four-meta-priors` (`MetaPrior_FourPillars/`) | **Structural Meta-Priors for High-Dimensional Heteroscedastic Simulation Surrogates & Transfer** (no hand-crafted 12D $\psi(x)$). | Brand-new standalone theory, estimator, benchmarks, and codebase. |

---

## 2. First-Principles North Star & Negative-Result Memory (NEVER Repeat!)

**Original Problem (July 2026 `GPT_meta_assumption.md`)**: High-dimensional stochastic simulation has **too many degrees of freedom ($d \in [48, 300]$) and too few target evaluations ($N \in [12, 32]$, $r \in [2, 4]$ reps/point)** — especially when BOTH the mean response AND heteroscedastic simulation variance $v(x) = \mathrm{Var}(C(x))$ must be learned accurately for risk-aware optimization / chance constraints.

**Permanent Negative-Result Memory (Nov 22 Claude R14 + Dec 13 Stage-5 Post-Mortem — DO NOT REPEAT!)**:
1. **NEVER apply 4 high-D structural priors AFTER hand-compressing $x$ into a 12D summary $\psi(x)$** (`v2_or` inflated 12D → 52D only to squash back to 8D while putting a full 12D Matérn GP on top; cold 12D GP already had enough data at $N=68$).
2. **NEVER use unregularized full-spectrum PCA whitening (`1/sqrt(evals)` down to `1e-5 * max_eval`) before sparse selection**: amplifies noise up to $316\times$ and scrambles additive/interaction coordinates (`NoWhitening` tied `+0.0032` SD, $p=0.966$).
3. **NEVER hard-prune 40+ features or fit a $9\times 9$ covariance from $M_{\mathrm{src}}=6$ source tasks** ($\mathrm{df}=5$, rank-deficient; `NoPruning` beat pruned by `-0.1015` SD).
4. **NEVER gate transfer by dividing nonlinear residuals solely by 2-rep `obs_var` with constant `m` instead of `m-2`**: triggered `>= 0.65` suicide-release at $n=0$ on `145/172` (84%) runs!
5. **NEVER chop the top 25% of graph-Laplacian Rayleigh quotients on an already-smooth polynomial dictionary** (`NoLowpass = -0.0011` SD, $p=0.988$).
6. **NEVER leave the heteroscedastic variance model (HVD) disconnected as unregularized NNLS** (produced `173–199×` variance overprediction on shifted Queue/OPSD).

---

## 3. Current Phase: `IDEA_SEED` — Competing Routes & Hostile `6.3 Astra Pro` Stress-Test

Three explicitly competing candidate routes are documented in `workflow/01_brainstorm/02_competing_routes_and_pilot.md`:
- **Route A (Clean-Slate Restart — Unified LF-OAK-HVD)**: High-D raw/functional space ($d \in [48, 256]$, NO manual 12D $\psi$), unifying Low-Order ANOVA + $L^2(\nu)$ OAK Orthogonality + Low-Frequency Spectral Decay + Cross-Task Hierarchical Horseshoe / Calibrated EB Transfer across BOTH mean AND log-within-policy variance ($\log s^2(x)$), with $M_{\mathrm{src}} \ge 20$ (including 25–50% negative-transfer tasks).
- **Route B (Uncompressed Trajectory-Field LF-OAK)**: Raw multi-period operational trajectory fields $\mathcal{T}_{\mathrm{nom}}(x) \in \mathbb{R}^{C \times H}$ ($d_{\mathrm{traj}} \in [100, 600]$) without 12D compression — strong physical motivation for temporal low-frequency, but higher Paper 1 overlap risk to evaluate rigorously.
- **Route C (Minimal Variance-First Spectral-Orthogonal EB)**: Ablation-minimalist rival — focuses theory & method squarely on **high-D heteroscedastic variance / tail-risk surrogate modeling + negative-transfer-safe EB** (pruning any pillar that fails to deliver non-redundant gain against Hvarfner's $\sqrt{d}$-scaled VanillaBO and `hetGP`/`bhetGP`).

## 4. Phase-0 Falsification Kill-Gate (Mandatory Before Full Paper Commitment)
1. **Beat Modern 2024–2026 Baselines Head-to-Head** under identical seeds & budgets ($d \in \{60, 150\}$, $N_{\mathrm{target}} \in \{12, 24\}$, $r \in \{2, 4\}$, $M_{\mathrm{src}} \ge 24$):
   - Hvarfner VanillaBO ($\sqrt{d}$-scaled GP prior, ICML 2024),
   - `SAASBO` (sparse axis-aligned HMC GP),
   - `hetGP` / `hetGPy` (heteroscedastic GP),
   - Cold `OAK-GP` (Lu et al. ICML 2022),
   - `RGPE` / `SHGP` (multi-task transfer baselines).
2. **Strict Single-Factor Ablation**: Every retained pillar MUST demonstrate statistically verifiable marginal value (or be honestly pruned under Discipline 0.5!).
3. **Negative-Transfer Safety**: With 25%–50% adversarial/shifted source tasks, retain $>60\%$ effective prior weight under positive transfer (ZERO $n=0$ suicide-release!) while smoothly matching cold baseline under 100% adversarial sources.
