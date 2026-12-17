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
  - Exact coordinatewise local minimax comparator `DirectBinaryMinimax` ($V_{\text{loc}}$: `57.11 / 136.27 / 316.56 / 720.93` at $M \in \{16,32,64,128\}$) showing frozen linear `TwoStageExceptionSolver-v1` is suboptimal at $M=64$ (definitive registered high-exposure binary anchor risks `654.187` clean / `662.448` 1-flip vs. `316.557`) — preserved honestly as an empirical/analytical baseline!
  - Known-gap exponential-tilt inspector `TwoStageGapTilt` achieving strict finite-sample separation over $V_{\text{loc}}$ at $M=32, 64, 128$ (`119.06 < 136.27`, `232.93 < 316.56`, `479.17 < 720.93`) + sharper Theorem 2 adaptation corollary (`26.38 / 255.67 / 1797.84 / 10166.20`).
  - Exact bounded centered-cost DES bridge ($C'_a = C_a - B(\omega)$) eliminating unbounded Poisson demand cancellation for Phase 2.

### Phase 1 — Study 1 Controlled Structural Economics (`$0` LLM, `node001–node006` Cluster, COMPLETED & DUAL-SIGNED `PASS` @ `1712dd6c` / `44e762da`)
- **Preregistration & Amendment**: `docs/PHASE1_STUDY1_PREREGISTRATION.md` + `docs/PHASE1_STUDY1_PREREGISTRATION_AMENDMENT_V1_1.md` (`150` unique cells across Panels A–G, `125,952` cell-root pairs, canonical SHA-256 `911ad42d0a54f2649f8c5cc9e8e5ce35866704e505f09069a1e52e29cfc8fc98`).
- **Completed & Dual-Audited Deliverables (`1712dd6c` / `44e762da`, Tier-1 Codex `PASS` `P0=0` + Tier-2 `6.3 Astra Pro` `PASS`)**:
  1. Closed `P1-14`..`P1-20` + added Proposition 3, Corollary 2.1, Theorem 1B, Proposition 3B (Fixed-Bet Linear E-Process Non-Termination Cliff $\Delta_{\text{crit}}(1/5) \approx 0.10068$), Lemma 3, exact pooled-grid analytical sensitivity (8/8 wins over Tilt), shortened-fit `M=16` existence corollary (`40.54` / `49.58 < 57.11`), and `P5-113` weak-site Tilt false-change calibration (`64.50%`) in `docs/theory_proofs_v1.md` & `docs/STUDY1_PRODUCTION_RESULTS_20261217.md`.
  2. Completed 43-owner `--mode dev` freeze (`freeze_digest = 7ea6bec4...`, `8.21B` offline blocks) and full **150-cell, 125,952-root `--mode eval` campaign** (`0` failures, `59m53s` wall clock on `node001–node005`, 100% raw NFS ledgers stream-verified, supplementary checksum manifest `docs/study1_report_checksums_1712dd6c.json`).
  3. **Core Verified Findings**: `C1–C4` strictly favor `TwoStageGapTilt` on Bonferroni 98.75% paired CIs (`-24.83`, `-139.22`, `-109.37`, `-267.84`); binary equal-weight risk reductions vs. $V_{\text{loc}}$ are `37.2%` (`M=64`) and `41.8%` (`M=128`), and 1-flip reductions are `31.6%` (`M=64`) and `37.6%` (`M=128`); `0/4` pass the preregistered full-vector empirical rare-loss sensitivity gate (`+1,239` to `+9,734`); Panel E reaches `1.19×` LP lower bound; Panel G passes `4/4` lifetime FWER screens; and all honest negative calibrations (`M=16,32`, Panel B, Panel D 32-flip, Panel F scalar Tilt, fixed pooled-grid analytical beat) are explicitly preserved.

### Phase 2 — Study 2 Flagship Multi-Echelon Perishable Inventory DES (`$0` LLM, `node001–node006` Cluster, COMPLETED & DUAL-SIGNED `PASS` @ `17f64152` / `9164de63`, `code_stage_complete`)
- **Preregistration & Pre-Confirmation Closure**: `docs/PHASE2_DES_PREREGISTRATION_AMENDMENT_V1_1.md` + `docs/PHASE2_DES_PREREGISTRATION_CLARIFICATION_V1_2.md` + `docs/STUDY2_DEV_POWER_AUDIT_17f64152.md` + `docs/figures/study2_dev_power_ceilings_17f64152.{pdf,png}`.
- **Completed & Dual-Audited Deliverables (`17f64152` / `9164de63`, `389/389` `-W error` tests, `0` source drift `source_sha256 = 6b78d9c7...`, Tier-1 Codex `P0=0` + all 4 `P1`s closed + Tier-2 `6.3 Astra Pro` `PASS` -> `code_stage_complete`)**:
  1. Direct per-period centered-cost DES + Lemma 3A tightened arm-specific finite-horizon bounds (median $W/\hat\sigma_D$ cut `65.5% / 61.6% / 75.4%`) + Lemma 3B support-bounded power ceiling (`docs/theory_proofs_v1.md`), 3-way evidence taxonomy (`CertifiedMixtureBetting`, Waudby-Smith–Ramdas `EmpiricalBernsteinCS`, practical `VA` with explicit `formal_fwer_guarantee = False`), `SimultaneousReuseCertified`, `DirectLocal`, `PooledPlusLocalOverrideDES`, `ContextualRS-DES`, and 50,000-draw crossed paired bootstrap + 160-way materiality adjudication.
  2. Completed 4-stage development calibration (`11.04M` physical dev pairs, `278.2M` counterfactual blocks, `dev_freeze_digest = 87a48ecc...`, `R_opt = 64, N_eval = 4,096`, worst dev precision ratio `0.1227`) + 4-stage locked confirmation campaign (`task-12772`, `53m21s`, `16/16` shards `0` failures, `11,042,816` physical confirmation pairs / `22,085,632` trajectories, `decision_digest = 7cc92447...`, `study2_confirm_report.json = 1a3a8bbe...`).
  3. **Tier-1 Audit, Byte-Exact NFS Replay & Tier-2 Sign-Off (`04_tier1_study2_confirm_audit.md` -> `t235130` -> `docs/GPT63_PHASE2_SIGNOFF_AND_OR_PAPER_GATE_20261218.md`)**: Independent read-only NFS replay (`t235130` on `node004`) verified `3,456/3,456` decision-row SHA-256s, `opt_seeds.bin`, and `96/96` eval `.npz` SHA-256s, reproduced `study2_confirm_report.{json,md}` **byte-for-byte identically**, and ran schema-v3 `scripts/study2_enriched_report.py --require-complete-rows` (`0` fit crossings / `0` mandatory fit tail across all `1,615` `SimultaneousReuse` crossings, `4,760` pure within-batch overshoot). Tier-2 `6.3 Astra Pro` granted **unconditional `PASS`** (`P0=0, P1=0` campaign-level) and authorized `code_stage_complete -> Phase 4` (`docs/attachments/Paper5_Phase4_Manuscript_Handoff.md`).
  4. **Core Verified Findings (`docs/STUDY2_CONFIRMATION_RESULTS_20261218.md`, checksums `docs/study2_report_checksums_17f64152.json`)**:
     - **Primary combined economic claim (`B-dev-b4-H3650`) = `UNSUPPORTED`**: `SharedRule-Inspect-VA` beats `BestDevRule` (`-25,800.83`, 6.44 bps) and `FitOnly` (`-27,334.50`), but loses to `BestDevRule-Inspect-VA` (`+1,333.79`, 98.333% marginal Bonferroni CI `[+784.20, +2,263.91]`) because transferred `B1` already achieves the lowest estimated cost among the evaluated public static rules (`784.20` fitting fee + `3/64` roots selecting `B2`, giving bootstrap probability mass `(61/64)^64 = 4.63%` at `784.20`).
     - **Formal certification cost (Lemma 3B)**: Screened `Certified` and `EB-CS` abstain in `42/54` cells (`64/64` at `H=365, 3,650`, saving `199,058` cost units over ungated diagnostics on primary `B`), inspect without patching in `12/54` long-exposure cells, and produce `0` standard patches across all 54 cells; `SimultaneousReuse-Certified` produces `1,615` crossings across 20 `E-original`/`P` cells (`0` contradicted).
     - **Matched $2\times2$ Transfer/Refit $\times$ Inspection Interaction & Comparators**: On `P-dev-b4-H3650`, static refitting saves `-621,848.30`, yet matching VA inspection absorbs **99.35%** of that gap (`FI - TI = -4,021.68`, nominal CI spanning zero; interaction $J = +617,826.63$). On `B-dev-b4-H3650`, `ContextualRS-DES` (`+21,143`) and `PooledPlusLocalOverride-DES` (`+8,371`, reversing to `-25,887` under fixed-policy measured-CPU repricing) capture $\ge 85.9\%$ / $\ge 95.7\%$ of the seven submaterial negative-$\bar D$ opportunities while differing simultaneously in hurdle, cap, reuse, prior, and allocation; `E-dev` has `0` patches across all 9 cells; fitted `VA` has `0` `CONTRADICTED` patches and wins lowest mean cost in `0/54` cells (`6/54` vs. matched `BestDevRule-Inspect-VA`).

### Phase 3 — Optional Proposer Ablation (`CLOSED — DECLINED, $0 LIVE LLM SPEND`)
- Formally declined per `6.3 Astra Pro`'s Phase 1 & Phase 2 sign-off recommendations and Paper 5's standalone zero-LLM *Operations Research* focus.

### Phase 4 — Paper Loop (`paper-writing-relay` -> *Operations Research*, ACTIVE)
- Neon prose + read-only Codex truth/citation audit + Gemini Web Neon Max visual/narrative audit + final `6.3 Astra Pro` blind 3-referee & Kill-Argument. Incorporates manuscript-level refinements `M-P1-01`..`M-P1-05` and the two Lemma 3B analytical corollaries (pointwise sharpness + economic necessity $F_H d > c_j \log(p/\alpha)/\log(1+g/B)$) from `docs/attachments/Paper5_Phase4_Manuscript_Handoff.md`.

---

## 4. Falsified-Route & Anti-Overclaim Memory (DO NOT REPEAT)
1. Never equate unrejected structural null (`E_t < 1/\alpha`) with deployment safety or truth.
2. Never claim $O(\log|\mathcal{G}|)$ discovery cost without explicit witness-access / prototype-separation assumptions (disproved by Proposition 1 binary-cube counterexample).
3. Never claim diagnostic budget cap $\tau_{\text{gate}}$ alone bounds negative-transfer deployment regret $H\Delta$.
4. Never claim local margin renewal survives an uncalibrated global surrogate refit or claim graph storage beats `Flat-Signed-Exact` / `Flat-FIFO-Margin` when traces tie.
5. Never claim novelty as "first adaptive e-process tree for scientific agents" (`EvidenceTree`, `POPPER`, `SERPANT`, `Lin et al.`) or "first evidence-gated LLM BO" (`CALIPER`, `LIMBO`).
6. Never pad DES simulation runtimes or hide fast-instance negative controls.
7. Never claim unqualified empirical tail-robust superiority when full-vector Monte Carlo CP allowances (`* x`) do not preserve sign — report exact-Wald vs. empirical comparator sensitivity alongside the explicit finite-MC limitation.
8. Never claim broad multi-prototype or low-exposure dominance for `TwoStageGapTilt` — honestly report `M=16,32` reversals, Panel B conservative-fit blowup (`0/36` vs `Pooled`/`ContextualRS`/`DirectBinaryMinimax`), and Panel D 32-flip reversal.
9. Never transfer known-gap exponential-tilt stopping formulas (`TwoStageGapTilt`) to heterogeneous unknown-gap DES contrasts in Study 2, and never silently truncate unbounded stopping rules.
10. Never misstate Study 2's primary preregistered combined claim: on `B-dev-b4-H3650`, `combined_claim_supported = False` because `BestDevRule-Inspect-VA` beats `SharedRule-Inspect-VA` by `$1,333.79` (`[784.20, 2,263.91]`).
11. Never attribute finite-sample FWER validity to `SharedRule-Inspect-VA` or `BestDevRule-Inspect-VA` (zero formal FWER guarantee; zero observed `CONTRADICTED` patches does not prove zero false-patch probability).
12. Never conflate 1%-materiality targets ($Z_s > 0$) with unhurdled raw-gain targets ($D$ or $-sD$), and never claim general algorithmic superiority for fitted `VA` (`0/54` lowest-mean-cost cells).
13. Never aggregate `B`, `E`, `P` confirmation savings as 96 independent networks or treat `study2_fast_control.json` (`split = dev`) as confirmation evidence.
14. Never equate Study 2's repeated 56-period window multiplier ($F = H/56$) with a continuous century-long steady-state trajectory, and always disclose measured-CPU repricing sensitivity (including the `Pooled` reversal on `B-dev-b4-H3650`).
