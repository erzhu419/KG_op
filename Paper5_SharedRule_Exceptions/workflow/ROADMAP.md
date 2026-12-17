# Paper 5 Master Research Roadmap — The Price of Finding Exceptions to Shared Decision Rules in Simulation Optimization

**Branch / Worktree**: `paper5/shared-rule-exceptions` (`/home/erzhu419/.local/state/kg-op/paper5-shared-rule-exceptions/Paper5_SharedRule_Exceptions`)  
**Durable Out-of-Worktree Archive**: `/home/erzhu419/.local/state/kg-op/paper5-archive/`  
**Target Primary Venue**: *Operations Research* (Simulation Area)  
**Canonical Web Review Alias**: `KG_op-paper5-review-gpt` (`6.3 Astra Pro` max, bound to `https://chatgpt.com/c/6b2398f2-be2c-83e8-bf74-7d2f9ba5a636`)  
**Orchestration Protocol**: Scheme A ONLY — Neon Harness + `Codex gpt-6.3-astra @ ultra` CLI (`workspace-write` for coding/proofs, fresh `read-only` for forensic audits); `6.3 Astra Pro` (Web max) at milestones; ZERO `/swarm` workers of any model; ZERO `gpt-6.2-astra`.

---

## 1. Core Scientific Thesis (Locked v3.0 After Pre-Phase-0 Referee Redesign)
> **Sharing structural decision rules across simulation-optimization contexts creates an economic opportunity and an unavoidable verification liability. We characterize the finite-exposure minimax cost of learning shared decision patterns and locating consequential local exceptions, prove that free adaptation to unknown structural reliability is impossible, extend the analysis to coupled multi-context diagnostics and covariate-localized exception repair, and validate both favorable and unfavorable regimes on an independently constructed multi-echelon perishable inventory DES.**

### Locked Scope & Non-Overlap Guardrails
- **Standalone OR Package**: Zero runtime imports from `SC-OLH-KG`, `MetaPrior_FourPillars`, or `Assumption-Agent`.
- **Frozen Sibling Protection**: 0 bytes modified in Paper 1–4 directories or MMLIB100 reserved 78 classes; 0 bytes modified in `Hegel-2D-Hybrid` (`21613ce22`) or `BPRR-2D` (`ebff6555f`).
- **Zero-LLM Core**: Phases 0–2 spend `$0` live LLM calls. Optional Phase 3 proposer study is locked behind independent completion of Phases 0–2 and demonstrated proposer bottleneck.
- **Inherited Engineering Invariants (Adopted Self-Contained)**: Immutable `IndependentTrialLedger`, monotone rollback transactions (no cost/alpha/revocation refunds), pre-dispatch exposure/admission guards, separated structural vs. economic accounting, three-tier certification reporting, and `Z1–Z3` SHA-256 archival.

---

## 2. Theory Hierarchy (Target for Phase 0 Proof Verification)
1. **Proposition 1 (Mandatory High-D Hidden-Violation Obstruction)**: Binary cube $\{0,1\}^d$ noiseless single-vertex flip forces, for each evaluation budget $n$, **some** hidden vertex $v \in \{0,1\}^d \setminus \{0\}$ with $\Pr_{f_v}(\text{reject by }n)\le \alpha + n/(2^d-1)$, and uniform $\epsilon$-optimality ($\epsilon < \Delta$) forces $\mathbb{E}_{f_0}[N_{\text{distinct}}] \ge (1-\delta)(2^d-1)-1$.
2. **Lemma 1 (Lifetime Strong FWER of Registered Structural Falsification E-Processes)**: Predictable oriented witness contrasts $Z_{w,t} = a_w^\top Y_t - b_w$ ($|Z|\le L$), bounded betting supermartingales, pathwise summable birth allocations $\sum_h \alpha_h \le \alpha_F$, sealed-block CRN filtration audit, and conditional-on-access power bound $O(L^2/(q_w \Delta_w^2)\log(1/(\alpha_h\pi_w)))$. (e-FDR intentionally omitted.)
3. **Theorem 1 (Main Economic Theorem — Price of Shared Rules & Sparse Exceptions)**: Over $M$ contexts, $K \ge 2$ prototypes ($\ge \eta M$ Hamming separation), $\le r < \eta M/4$ unknown exceptions, block cost $c$, exposure $H$, $x = H\Delta^3/c$:
   $$R_r^* \asymp_\eta \min\{x, \log K + \log(1+x)\} + M\log\!\left(1 + \frac{xr}{M^2}\right),$$
   with matching Fano/Bretagnolle–Huber/grouped-KL lower bound and asymmetric two-stage prototype + sequential e-process inspection upper bound (plus optional strong false-patch FWER control).
4. **Theorem 2 (Impossibility of Free Adaptation to Unknown Structural Reliability)**: Clean-class risk $R_0$ forces single-exception risk
   $$R_1 \ge \frac{x}{M}\left[\frac{1}{2}\exp\!\left(-\frac{\kappa R_0}{M}\right) - \frac{R_0}{x}\right]_+,$$
   yielding verified finite separation (e.g. $M=64, K=2, \Delta=0.20, x=64^3$: clean $\le 25.96 \implies R_1 > 899.49$ vs. protected inspection $< 754.39$) and uniform-correctness lower bound $\mathbb{E}_s N \ge M\,\mathrm{kl}(1-\delta,\delta)/D$.
5. **Theorem 3 Candidate (OR Simulation Extensions — Neon Strengthening)**:
   - *(3A) Coupled Multi-Context Diagnostic Information LP*: Necessary bound $\min_{n_u\ge 0} \sum c_u n_u$ s.t. $\sum n_u D_{\mathrm{KL}}(P_\theta^u\|P_{\theta'}^u) \ge \mathrm{kl}(1-\delta,\delta)$ for joint DES experiments $u$ + constructive matching regime where shared diagnostics strictly beat single-context local probes.
   - *(3B) Covariate-Localized Guarded Exception Search*: When $r$ exceptions align with an observable covariate/bottleneck guard family of size $G_{\text{cov}}$, guarded hierarchical search reduces exception-localization complexity from $O(M)$ toward $O(r\log G_{\text{cov}})$ while falling back safely under misalignment.
6. **Proposition 2 (Budgeted Protection Against Negative Transfer)**: Relative to an isolated reference policy $D$ with simultaneous upper confidence bound $U_t$ ($1-\beta$), excess expenditure $\le \tau$ and $\sum h_t [U_t]_+ \le \Gamma$ imply expected excess $\le \tau + \Gamma + \beta BH$ (accounting explicitly for budget displacement).
7. **Lemma 2 (Assumption-Independent Conditional Evidence Reuse)**: Using assumption-independent simultaneous region $C_t$ on primitive means, retain action $a$ when $\min_{b\neq a, b\in A'_j} \inf_{\theta\in C_t}[\mu'_j(b;\theta)-\mu'_j(a;\theta)] > 0$ (verified on weight-shift fixture $w \in \{0.2, 0.5, 0.8\}$ and global-refit invalidation).

---

## 3. Milestones & Hard Kill-Gates

### Phase 0 — Proofs, Contracts, 18 Adversarial Fixtures & DES Observability Pilot (`$0` LLM, COMPLETED & DUAL-SIGNED @ `2c127815`)
- **All 7 Gates (`P0-A` through `P0-G`) PASSED** (`138/138` `-W error` tests, Tier-1 independent read-only Codex `PASS` `P0=0`, Tier-2 `6.3 Astra Pro` max independent GitHub audit & DES replay `PASS` `0` new mathematical P0s, verified durable archive `/home/erzhu419/.local/state/kg-op/paper5-archive/phase0_2c127815/manifest.json` `894555e2...`).
- **Key Phase 0 Audit Discoveries Incorporated Into Phase 1**:
  - Exact coordinatewise local minimax comparator `DirectBinaryMinimax` ($V_{\text{loc}}$: `57.11 / 136.27 / 316.56 / 720.93` at $M \in \{16,32,64,128\}$) showing frozen linear `TwoStageExceptionSolver-v1` is suboptimal at $M=64$ (`344.04 > 316.56`) — preserved honestly as an empirical/analytical baseline!
  - Known-gap exponential-tilt inspector `TwoStageGapTilt` achieving strict finite-sample separation over $V_{\text{loc}}$ at $M=32, 64, 128$ (`119.06 < 136.27`, `232.93 < 316.56`, `479.17 < 720.93`) + sharper Theorem 2 adaptation corollary (`26.38 / 255.67 / 1797.84 / 10166.20`).
  - Exact bounded centered-cost DES bridge ($C'_a = C_a - B(\omega)$) eliminating unbounded Poisson demand cancellation for Phase 2.

### Phase 1 — Study 1 Controlled Structural Economics (`$0` LLM, `node001–node006` Cluster, CURRENT — Preflight Authorized)
- **Preregistration Contract**: `docs/PHASE1_STUDY1_PREREGISTRATION.md` (`150` unique cells across Panels A–G, `125,952` cell-root pairs, canonical SHA-256 `911ad42d0a54f2649f8c5cc9e8e5ce35866704e505f09069a1e52e29cfc8fc98`).
- **Pre-Production Mandatory Conditions**:
  1. Close `P1-14` (`clopper_pearson_upper` exact rational complement) & proof clarifications `P1-15..P1-20` in `docs/theory_proofs_v1.md`.
  2. Implement & independently verify `DirectBinaryMinimax`, `TwoStageGapTilt`, Sharper Theorem 2 Corollary, and exact survivor-recursion / Wald-absorption rare-loss checkers (keeping frozen `TwoStageExceptionSolver-v1` untouched!).
  3. Implement full Study 1 baseline suite (`ZeroSample`, `BestDevFixed`, `DirectBinaryMinimax`, `DirectAdaptiveRaceCRN`, `TwoStageExceptionSolver-v1`, `TwoStageGapTilt`, `FitOnly`, `PooledPlusLocalOverride`, `ContextualRS`, `TunedCUSUM`, Panel E/F/G comparators, static fixtures).
  4. Execute 8-root/cell dry preflight (separate dry seed namespace) verifying exact v1 branch counts (Panel A: `8/24/16`, Panel B: `2/22/12`, Panel F: `11/7`), CPU profile, and `Tier-1 PASS` before launching the 125,952 cell-root `scheduleurm` cluster campaign on `node001–node006`.

### Phase 2 — Study 2 Flagship Multi-Echelon Perishable Inventory DES (`$0` LLM, `node001–node006` Cluster)
- Disjoint dev/confirmation networks frozen before grammar calibration; no artificial slowness; fast-instance negative control included; full computational & wall-clock accounting; expand to a 2nd DES only if a distinct theoretical mechanism requires it.

### Phase 3 — Optional Proposer Ablation (`gpt-6.3-astra` ONLY, PERMANENT `HOLD` Until Phases 0–2 Stand Alone)
- 6-arm proposer study (deterministic grammar / random valid / domain numerical / `gpt-6.3-astra` full / reduced / adversarial misleading), randomized dispatch, all-root inference, fixed-trajectory + actual rerun tariff break-even $p^*$.

### Phase 4 — Paper Loop (`paper-writing-relay` -> *Operations Research*)
- Neon prose + read-only Codex truth/citation audit + blind 3-referee + Kill-Argument.

---

## 4. Falsified-Route & Anti-Overclaim Memory (DO NOT REPEAT)
1. Never equate unrejected structural null (`E_t < 1/\alpha`) with deployment safety or truth.
2. Never claim $O(\log|\mathcal{G}|)$ discovery cost without explicit witness-access / prototype-separation assumptions (disproved by Proposition 1 binary-cube counterexample).
3. Never claim diagnostic budget cap $\tau_{\text{gate}}$ alone bounds negative-transfer deployment regret $H\Delta$.
4. Never claim local margin renewal survives an uncalibrated global surrogate refit or claim graph storage beats `Flat-Signed-Exact` / `Flat-FIFO-Margin` when traces tie.
5. Never claim novelty as "first adaptive e-process tree for scientific agents" (`EvidenceTree`, `POPPER`, `SERPANT`, `Lin et al.`) or "first evidence-gated LLM BO" (`CALIPER`, `LIMBO`).
6. Never pad DES simulation runtimes or hide fast-instance negative controls.
