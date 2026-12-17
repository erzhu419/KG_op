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

### Phase 0 — Proofs, Contracts, 18 Adversarial Fixtures & DES Observability Pilot (`$0` LLM, CURRENT)
- **Gates (`P0-A` through `P0-G`)**:
  - `P0-A`: Frozen information rights, observation model, and 12-field `StructuralRuleContract` + lifecycle (`PROPOSED/SCREENED/PROVISIONAL/FALSIFIED/DECISION_CERTIFIED/RETIRED`).
  - `P0-B`: Verified proof & implementation of Lemma 1 (sealed CRN filtration + lifetime FWER).
  - `P0-C`: Verified proof & implementation of Proposition 1 + Theorem 1 + Theorem 2 + finite separation certificate + Theorem 3A/3B extensions.
  - `P0-D`: Independent Codex `read-only` audit (`P0 = 0`) + `6.3 Astra Pro` review of proofs & numerical certificates.
  - `P0-E`: All **18 mandatory adversarial acceptance fixtures** pass under `pytest -W error` (`tests/test_phase0_contract.py`), including global-refit invalidation, parity-guard attack, CRN cherry-picking rejection, informative timeout refusal, and upgraded G1–G3 operational gates.
  - `P0-F`: Independently constructed **Multi-Echelon Perishable Inventory DES** passes conservation, event-ordering, and analytical single-echelon validation tests, plus a lightweight Phase 0 structural-observability & unpadded timing pilot confirming natural emergence of shared intervention rules + sparse local exceptions.
  - `P0-G`: Verified 2025–2026 closest-literature priority matrix (`docs/P0_G_LITERATURE_PRIORITY_MATRIX.md`).

### Phase 1 — Study 1 Controlled Structural Economics (`$0` LLM, `node001–node006` Cluster)
- Fractional design over $(M, d, K, \eta, r, x, xr/M^2, \text{witness access}, \text{CRN}, \text{noise})$ testing BOTH positive and negative theoretical regions + separate all-true / boundary-null FWER check + mandatory strong baselines (`Direct-Adaptive-Race`, `Contextual R&S`, `Pooled + Local Override`, `Best Dev Fixed`, `Tuned-CUSUM`, `ScopeVeto-Only`, `Flat-FIFO-Margin`, `Flat-Signed-Exact`).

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
