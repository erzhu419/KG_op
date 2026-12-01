# Option C Pre-Registration Protocol: Three-Regime Theory & Study 2 Confirmation (Strong-Forcing FC-MCNF & MMCN vs. Clarke & Stellato ICML 2026)

> **Target Venue**: *Operations Research* (Tier-S Regular Paper, $\le 30$ pages excluding references + Electronic Companion)  
> **Status**: Pre-Confirmation Go/No-Go Review Packet for ChatGPT `6 Pro` Max (`KG_op-bmp-review-gpt`)  
> **Sealed Baseline**: All Study 1 CFLP Phase 1B (`11,520` runs) & Round-9 (`48` instances) results from `main_round2.pdf` (`64e17c7b`) are preserved permanently untouched (zero reruns).  
> **Compute Hard Cap**: **`60.0 core-hours`** total across Study 2A + Study 2B confirmation on `node001–node006` (`vram=0`, single-threaded HiGHS 1.16.0).

---

## 1. Strategic Motivation & Direct Answer to the Round-2 Kill-Argument

In Paper Loop Round 2 (`verdict: strategic_fork`, `p0_count = 0`), GPT-6 Pro confirmed that all mathematical theorems, proofs, numbers, and citations in `main_round2.pdf` are sound, while flagging high *Operations Research* originality risk because:
1. On the tight-LP CFLP family (`LP gap <= 1.30%`), simple `Nearest-Context` matched `Agg-Loc (YA)` (`5.41 s` vs `5.14 s`) while issuing stronger deterministic global 2% certificates;
2. A matched-risk full-domain conformal early-stopping comparator (Clarke & Stellato, ICML 2026, `arXiv:2602.01476v2`) had not been executed head-to-head.

Option C resolves BOTH gaps simultaneously—not by cherry-picking one domain where localization wins, but by establishing a **unified theoretical and empirical Three-Regime Structural Taxonomy** across recurring MILPs, backed by two new theoretical results (**Theorem 2(b)** and **Theorem 4**) and two preregistered strong-forcing network design confirmation studies (**Study 2A: Regime II** and **Study 2B: Regime III**) alongside our sealed **Study 1: Regime I (CFLP)**.

---

## 2. Two New Theoretical Contributions (For Section 3 & EC.1)

### 2.1 Theorem 2(b) — Single-Row Conformal Log-Odds Local-Branching Cut & Exact Chernoff Saddlepoint Cardinality Bound
Let $\hat{p}(C) \in (0,1)^{d_b}$ be frozen marginal probabilities, $\hat{y}_j(C) = \mathbb{I}[\hat{p}_j(C) \ge 1/2]$, and $w_j(C) = \big|\log\frac{\hat{p}_j(C)}{1-\hat{p}_j(C)}\big| \ge 0$. Define the **likelihood-ratio / log-odds local-branching nonconformity score**:
$$S_{\mathrm{LR}}(C, y) \;\coloneqq\; \sum_{j=1}^{d_b} w_j(C)\,|y_j - \hat{y}_j(C)| \;=\; \sum_{j=1}^{d_b} \log\!\left(\frac{1-\hat{p}_j(C)}{\hat{p}_j(C)}\right) y_j \;+\; \sum_{j : \hat{y}_j(C)=1} w_j(C).$$
For any calibrated threshold $\tau \ge 0$ (via Theorem 1 witness upper bounds), the level set $R_{\mathrm{LR}}(C; \tau) = \{y \in \{0,1\}^{d_b} : S_{\mathrm{LR}}(C, y) \le \tau\}$ satisfies:
1. **Exact Single-Row Linearity & Universal Non-Emptiness**: $R_{\mathrm{LR}}(C; \tau)$ is represented by **one exact linear MILP inequality** on $y \in [0,1]^{d_b}$ (with outward floating-point padding $\varepsilon_{\mathrm{fp}} = 10^{-9}$) and is guaranteed nonempty for every $C$ and every $\tau \ge 0$ because $S_{\mathrm{LR}}(C, \hat{y}(C)) = 0 \le \tau$ (eliminating raw NLL empty-set anomalies under heteroskedastic or OOD entropy inflation).
2. **Exact Implied Coordinate Fixing**: Whenever $w_j(C) > \tau$, every $y \in R_{\mathrm{LR}}(C; \tau)$ satisfies $y_j = \hat{y}_j(C)$.
3. **Distribution-Free Deterministic Chernoff Saddlepoint Cardinality Bound**: Without assuming $\hat{p}(C)$ is calibrated or coordinates are independent, for every $\lambda \ge 0$,
   $$|R_{\mathrm{LR}}(C; \tau)| \;=\; \sum_{y \in \{0,1\}^{d_b}} \mathbb{I}\{S_{\mathrm{LR}}(C, y) \le \tau\} \;\le\; \sum_{y \in \{0,1\}^{d_b}} e^{\lambda(\tau - S_{\mathrm{LR}}(C, y))} \;=\; e^{\lambda \tau} \prod_{j=1}^{d_b}\bigl(1 + e^{-\lambda w_j(C)}\bigr),$$
   hence
   $$\bigl|R_{\mathrm{LR}}(C; \tau)\bigr| \;\le\; \min\!\left(2^{d_b},\; \left\lfloor \inf_{\lambda \ge 0}\; e^{\lambda \tau} \prod_{j=1}^{d_b}\bigl(1 + e^{-\lambda w_j(C)}\bigr) \right\rfloor\right).$$
*(Verified numerically in `tests/test_optionc_study2_modules.py` against exact brute-force enumeration over $\{0,1\}^{10}$ across 150 random $(p, \tau)$ pairs with zero violations.)*

### 2.2 Theorem 4 — Universal Primal-Discovery Floor for Full-Domain Conformal Early Stopping & Three-Regime Structural Taxonomy
Consider any unmodified full-domain MILP solver (cold-started or warm-started by retrieval/generation) generating a nonincreasing incumbent trajectory $U(t; C)$ with true relative suboptimality $g(t; C) = (U(t; C) - z^\star(C)) / z^\star(C)$ and primal discovery time $T_{\mathrm{disc}}^{\mathrm{full}}(C; \epsilon) \coloneqq \inf\{t \ge 0 : g(t; C) \le \epsilon\}$. Let $\hat{\tau}(C) \in [0, \infty]$ be **any** measurable early-stopping rule (including Clarke & Stellato, ICML 2026) satisfying $\Prob\{g(\hat{\tau}(C); C) \le \epsilon \mid \cH_{\mathrm{trn}}\} \ge 1 - \alpha$.
1. **Universal Primal-Discovery Floor**: Because $t \mapsto g(t; C)$ is nonincreasing and right-continuous at improvements, $g(\hat{\tau}(C); C) \le \epsilon \implies \hat{\tau}(C) \ge T_{\mathrm{disc}}^{\mathrm{full}}(C; \epsilon)$. Consequently:
   - $\Prob\{\hat{\tau}(C) \ge T_{\mathrm{disc}}^{\mathrm{full}}(C; \epsilon) \mid \cH_{\mathrm{trn}}\} \ge 1 - \alpha$;
   - For any online budget $B > 0$, $\Prob\{\hat{\tau}(C) \le B \text{ and } g(\hat{\tau}(C); C) \le \epsilon \mid \cH_{\mathrm{trn}}\} \le \Prob\{T_{\mathrm{disc}}^{\mathrm{full}}(C; \epsilon) \le B \mid \cH_{\mathrm{trn}}\}$;
   - $\E[\hat{\tau}(C) \mid \cH_{\mathrm{trn}}] \ge \int_0^\infty \bigl[\Prob\{T_{\mathrm{disc}}^{\mathrm{full}}(C; \epsilon) > t \mid \cH_{\mathrm{trn}}\} - \alpha\bigr]_+\, dt$.
2. **Conservative Offline-Reference Validity of Clarke & Stellato (ICML 2026) Theorem 4.1**: When offline calibration solves provide valid full-domain dual lower bounds $L_{\mathrm{ref},i} \le z^\star(C_i)$ (possibly inexact), defining $g^{\mathrm{cons}}_i(t) = (U_i(t) - L_{\mathrm{ref},i}) / L_{\mathrm{ref},i} \ge g_i(t)$ yields $t_i^{\mathrm{cons}}(\epsilon) \ge g_i^{-1}(\epsilon)$, hence $\bar{g}_i(t_i^{\mathrm{cons}}(\epsilon)) \le \bar{g}_i(g_i^{-1}(\epsilon))$ by monotonicity of the rolling minimum $\bar{g}_i$, and setting $Z_i = 0$ whenever offline discovery fails preserves $\kappa_{\mathrm{cons}} \le \kappa_{\mathrm{exact}}$ and exact marginal validity $\Prob\{g(\hat{\tau}_{\kappa_{\mathrm{cons}}}(C); C) \le \epsilon\} \ge n/(c+1)$ without dropping hard calibration instances.
3. **Three-Regime Partition**: Combining Eq. (52) (tight-LP certification margin), Theorem 2(b) (binary conditional entropy / $d_b$-dimensional conformal inflation), and Theorem 4 (primal-discovery floor) partitions recurring MILPs into three distinct operational regimes:
   - **Regime I (Tight Post-Root LP Gap $\le r_{\mathrm{target}}$)**: Full-domain retrieval (`Nearest-Context`) certifies deterministically without needing conformal localization or early stopping (**Study 1: Two-Stage CFLP**, sealed `11,520` runs).
   - **Regime II (Loose Post-Root LP Gap $> r_{\mathrm{target}}$, High Binary Conditional Entropy, Moderate Full-Domain Discovery)**: Deterministic retrieval stalls, pre-search binary localization suffers $d_b$-dimensional conformal uncertainty, and **full-domain conformal early stopping** (`CS-EarlyStop`) dominates on ID by calibrating a 1D scalar gap trajectory (**Study 2A: Dense Symmetric Strong-Forcing FC-MCNF**).
   - **Regime III (Loose Post-Root LP Gap $> r_{\mathrm{target}}$, Structured Consolidation Backbone + Tactical Frontier, Slow Full-Domain Discovery)**: Both retrieval and full-domain conformal early stopping stall (trapped by loose LP + Theorem 4's primal-discovery floor), whereas **pre-search set-level conformal localization** compresses the active binary space before node 0, breaking Theorem 4's floor on BOTH primal discovery and certification (**Study 2B: Middle-Mile Consolidation Network Design `MMCN`**).

---

## 3. Complete Development Micro-Test Evidence (Disjoint Dev Seeds; Never Reused)

Both Study 2 families use standard **strong-forcing** FC-MCNF formulations ($x_{ek} \le \min(u_e, d_k) y_e$ on every arc-commodity pair—zero artificial weak big-$M$, complete continuous LP recourse via outsourcing slack, single-threaded HiGHS 1.16.0). Every pre-solve step (continuous LP relaxation, neural/ridge inference, 3-NN fixed-$y$ LP completion, live LSTM callback steps) is strictly metered inside the unified 30 s budget.

### 3.1 Study 2A Dev Micro-Test (Regime II — Dense Symmetric `MCNF_B_15n_60e_26k_fr12_ct2p4`)
- `15` nodes, `60` arcs, `26` commodities (`1,646` cols, `2,010` rows); `60 trn + 60 cal` (`60/60` verified 1% witnesses), `24 ID + 12 OOD-demand + 12 OOD-cost` targets (`experiments/optionc_study2_dev_micro_summary.json`).
- Pure LP gap = `12.31%` ID (`10.15%` OOD-dem, `13.16%` OOD-cost); HiGHS post-root-cut gap = `5.78%` ID (`5.39%` / `6.39%`).
- Pre-search arc predictability is low (`78.4%` equivariant / `82.2%` per-arc backbone -> only `~1.2–2.4 / 60` arcs fixed at $\delta=0.05$).
- **Key ID Results ($n=24$, $B=30\,$s)**:
  - `Cold-Start`: `T_disc = 11.60 s`, `T_cert = 28.65 s`, `D30 = 8.3%`, `FC30 = 0.0%`.
  - `Nearest-Context`: `T_disc = 10.05 s`, `T_cert = 28.79 s`, `D30 = 8.3%`, `FC30 = 0.0%`.
  - **`CS-EarlyStop-WarmNN` (WINNER ON ID)**: `T_disc = 10.88 s`, `T_cert = 18.61 s`, **`D30 = 91.7%`** (`D15 = 37.5%`), `FC30 = 4.2%` ($\le 5\%$).
  - `CS-EarlyStop-Cold`: `T_disc = 12.44 s`, `T_cert = 24.71 s`, `D30 = 41.7%`, `FC30 = 4.2%` — **AND on OOD-demand shift suffers `FC30 = 33.3%` false certification** (stopping at `6.90 s`!).
  - `Coord-Loc` / `LR-Loc` / `Agg-LR-Loc`: `T_cert = 27.03–27.76 s`, `D30 = 25.0%–33.3%`, `FC30 = 0.0%`, `ret = 95.8%–100%`. (Supplemental diagnostic: single-row conformal fixed-charge lower bound `f^T y >= LB_FC` lifts LP `+7.49` pct pts, `100%` ID retention, `0%` false certs, yet `T_cert = 27.95 s`, `D30 = 20.8%`—nearly identical to static `Conf-ObjLB-Stop` at `27.86 s`, `16.7%`.)

### 3.2 Study 2B Dev Micro-Test (Regime III — Middle-Mile Consolidation `MMCN_P1_5h_13s_38dir_fr9p5`)
- `5` regional hubs + `13` spoke terminals, `110` candidate directed lanes (hub trunks + spoke-hub feeders + `38` direct express lanes), `38` OD commodities (`4,328` cols, `4,974` rows, full strong forcing); `60 trn + 60 cal` (`60/60` verified 1% witnesses), `24 ID + 12 OOD-surge + 12 OOD-cost` targets (`experiments/optionc_mmcn_dev_micro_summary.json`).
- Pure LP gap = `9.03%` ID (`6.57%` OOD-surge, `6.22%` OOD-cost); HiGHS post-root-cut gap = `3.51%` ID.
- Pre-search arc predictability is high: **even 100% pure permutation-equivariant MLP (zero arc-IDs!) hits `93.80%` OOF accuracy and fixes `68.2 / 110` (`62.0%`) arcs**; Empirical-Bayes backbone + LP MLP hits `94.24%` OOF accuracy and fixes `76.9 / 110` (`69.9%`) arcs (`+1.37%` cal LP lift; single-row `LR-Loc` compresses $\log_2|R|$ from `110` to `28.85`!).
- **Key ID Results ($n=24$, $B=30\,$s)**:
  - `Cold-Start`: `T_disc = 6.21 s`, `T_cert = 24.15 s`, `D10 = 16.7%`, `D15 = 29.2%`, `D30 = 29.2%`, `FC30 = 0.0%`, `gap10 = 0.82%`.
  - `Nearest-Context`: `T_disc = 5.36 s`, `T_cert = 25.82 s`, `D10 = 12.5%`, `D15 = 16.7%`, `D30 = 20.8%`, `FC30 = 0.0%`, `gap10 = 0.40%`.
  - `CS-EarlyStop-Cold`: `T_disc = 6.54 s`, `T_cert = 20.38 s`, `D10 = 25.0%`, `D15 = 45.8%`, `D30 = 58.3%`, `FC30 = 0.0%`, `gap10 = 0.82%`.
  - `Naive-LPZero` (zero-archive heuristic fixing $y_e^{\mathrm{LP}} = 0$): `T_disc = 2.94 s`, `T_cert = 4.81 s`, `D10 = 91.7%`, **`ret = 54.2%` (drops reference optimum on 45.8% of instances!)**, `FC30 = 4.2%` ID / `8.3%` OOD-cost, `gap10 = 0.63%`.
  - `LR-Loc` (single-row Theorem 2(b) cut only, 0 fixed binaries): `T_disc = 5.23 s`, `T_cert = 16.09 s`, `D30 = 87.5%`, `FC30 = 0.0%`, `ret = 95.8%`.
  - **`Coord-Loc`**: `T_disc = 1.76 s`, `T_cert = 5.46 s`, `D10 = 95.8%`, **`D15 = 100.0%`**, `D30 = 100.0%`, `FC30 = 0.0%`, `gap10 = 0.12%`, `ret = 91.7%`.
  - **`Coord+LR-Loc` (JOINT WINNER — SHATTERS THEOREM 4 FLOOR)**: **`T_disc = 1.68 s` (`3.9×` faster than `CS-EarlyStop-Cold`!)**, **`T_cert = 5.38 s` (`3.8×` faster than `CS-EarlyStop-Cold`, `4.5×` faster than `Cold-Start`, `4.8×` faster than `Nearest-Context`!)**, **`D5 = 54.2%`**, **`D10 = 100.0%`**, **`D30 = 100.0%`**, **`FC30 = 0.0%`**, **`gap10 = 0.10%`** (`6.3×` tighter than `Naive-LPZero`!).
  - **`Coord-Loc+B0`** (5 s cold branch + localized + deterministic OOD detector `L_R > U_b0`): `T_cert = 10.51 s` ID (`95.8%` @ 15 s, `100%` @ 30 s, `0.0%` false certs) and `0.0%` false certs across ALL OOD slices (`gap10 = 0.12%` OOD-surge, `0.00%` OOD-cost).

---

## 4. Preregistered Confirmation Design (Frozen Before Launch)

### 4.1 Disjoint Confirmation Cohorts (Zero Dev Seed Overlap)
For **each** of the two confirmation families (**Study 2A: `MCNF_B` Regime II** and **Study 2B: `MMCN_P1` Regime III**):
- **Outer Archives**: `4` independent outer archives × `120` source instances (`60 trn + 60 cal`) = `480` unique source seeds per family (`MCNF_B`: `41000000..41003119`; `MMCN_P1`: `42000000..42003119`).
- **Fresh Targets**: `48` fresh ID targets + `24` fresh OOD targets (`12` demand/corridor surge + `12` cost shift) = `72` unique target seeds per family (`MCNF_B`: `41100000..41100071`; `MMCN_P1`: `42100000..42100071`), each evaluated across all `4` outer archives (`288` target-archive blocks per family).
- **Zero-Bias Fairness Upgrade for `CS-EarlyStop-WarmNN`**: In dev MMCN, Stage 1B used a shorter 90 s trace cap, causing `3/60` warm calibration traces to time out (`kappa_warm = 0`). In Confirmation, **Stage 1B receives the exact same `150.0 s` trace cap as Stage 1** so `CS-EarlyStop-WarmNN` has complete `60/60` calibration traces and positive $\kappa_{\mathrm{warm}} > 0$ on BOTH families!
- **Zero-Arc-ID Permutation-Equivariant Arm**: Confirmation explicitly includes **`Coord-Loc (Equiv)`** (`include_backbone_prior=False`) alongside **`Coord+LR-Loc`** (`include_backbone_prior=True`) to separate pure equivariant LP+graph generalization from recurring-backbone empirical-Bayes priors.

### 4.2 Nine Controlled Arms (Randomized Order, Single-Threaded HiGHS 1.16.0, $B = 30.0\,$s, Atomic Snapshots)
1. `Cold-Start` (deterministic global 2%)
2. `Nearest-Context` (3-NN retrieval + metered fixed-$y$ LP completion + full-domain HiGHS; deterministic global 2%)
3. `Naive-LPZero` (zero-archive heuristic fixing $y_e = 0$ when $y_e^{\mathrm{LP}} \le 10^{-4}$; uncalibrated)
4. `CS-EarlyStop-Cold` (faithful Clarke & Stellato ICML 2026 on cold full-domain HiGHS, $\alpha = 0.05, \epsilon = 0.02$, `150 s` cal traces)
5. `CS-EarlyStop-WarmNN` (faithful Clarke & Stellato ICML 2026 on NN-warm-started full-domain HiGHS, $\alpha = 0.05, \epsilon = 0.02$, `150 s` cal traces)
6. `Coord-Loc (Equiv)` (purely permutation-equivariant LP+graph MLP, zero arc-ID memory, $\delta_{\mathrm{cut}} = 0.05, r_{\mathrm{cut}} = 0.01$)
7. `LR-Loc` (single-row Conformal Log-Odds Local-Branching Cut only, Theorem 2(b), $\delta_{\mathrm{cut}} = 0.05, r_{\mathrm{cut}} = 0.01$)
8. `Coord+LR-Loc` (Empirical-Bayes backbone + equivariant LP MLP + joint Coordinate & Log-Odds Cut, $\delta_{\mathrm{cut}} = 0.05, r_{\mathrm{cut}} = 0.01$)
9. `Coord+LR-Loc+B0` (protected $B_0 = 5.0\,$s full-domain branch + deterministic OOD detector `L_R > U_b0`, Theorem 3)

*(Total confirmation runs: `2` families × `288` target-archive blocks × `9` arms = **`5,184` single-threaded solver runs**; atomic deadline snapshots at `B in {3, 5, 10, 15, 20, 30} s`; strict zero-post-deadline leak censoring.)*

### 4.3 Pre-Registered Confirmatory Hypotheses (Target-Level Paired Welch–Satterthwaite, Holm FWER $\alpha = 0.05$)
Statistical unit: independent target instance ($n = 48$ ID targets per family), averaging each arm's metric over the `4` realized outer archives (inference conditional on the realized outer archives, identical to Study 1 Eq. (41)). Primary endpoint: capped ID 2% certification time $Y = \min(T_{\mathrm{cert},2\%}, 30.0)$ (where certification requires **both** stopping with a valid certificate AND true relative gap $\le 2\%$ vs. $U_{\mathrm{ref}}$—false certificates are penalized to $30.0\,$s on a secondary penalized endpoint $Y_{\mathrm{pen}}$ reported alongside exact false-certification rates!).
- **Family III (Study 2B — `MMCN_P1`, Holm FWER $\alpha = 0.05$)**:
  - `H_III_1`: `Coord+LR-Loc` strictly faster than BOTH `Cold-Start` AND `Nearest-Context` (IUT, $\ge 25\%$ speedup) on ID $Y$.
  - `H_III_2`: `Coord+LR-Loc` strictly faster than BOTH `CS-EarlyStop-Cold` AND `CS-EarlyStop-WarmNN` (IUT, $\ge 25\%$ speedup) on ID $Y$, **and** strictly faster on primal discovery $T_{K,2\%}$ (confirming breakage of Theorem 4's discovery floor).
  - `H_III_3`: `Coord-Loc (Equiv)` (zero arc-ID memory) strictly faster than BOTH `Nearest-Context` AND `CS-EarlyStop-Cold` (IUT, $\ge 25\%$ speedup) on ID $Y$.
- **Family II (Study 2A — `MCNF_B`, Holm FWER $\alpha = 0.05$)**:
  - `H_II_1`: `CS-EarlyStop-WarmNN` strictly faster than BOTH `Nearest-Context` AND pre-search `Coord+LR-Loc` (IUT, $\ge 15\%$ speedup) on ID $Y$ (confirming the Regime II crossover!).
- **Safety & Integrity Gates (Mandatory Audit)**:
  - Observed ID false-certification rate vs. $L_{\mathrm{ref}}$ and $U_{\mathrm{ref}}$ reported explicitly for every arm alongside 95% Clopper–Pearson intervals;
  - Explicit OOD audit (reporting OOD false certification of `CS-EarlyStop` vs. `Coord+LR-Loc+B0` protection);
  - Explicit full-archive ($N_{\mathrm{BE}}^{\mathrm{full}}$) and sunk-archive ($N_{\mathrm{BE}}^{\mathrm{inc}}$) break-even accounting for all arms;
  - Hard compute cap: **`60.0 core-hours`** total across Study 2A + Study 2B (`~20 h` Study 2B + `~29 h` Study 2A $\approx 49\,$h expected).

---

## 5. Questions for ChatGPT `6 Pro` Max Review Before Confirmation Launch

1. **Theory Soundness Check**: Are **Theorem 2(b)** (Conformal Log-Odds Local-Branching Cut + exact Chernoff saddlepoint bound) and **Theorem 4** (Universal Primal-Discovery Floor for Full-Domain Conformal Early Stopping + conservative offline-reference validity of Clarke & Stellato Theorem 4.1) completely rigorous as stated, or are there edge cases/hypotheses we must tighten before formalizing in Section 3?
2. **Fairness & Referee-Proofing of Study 2A & 2B**:
   - Does pairing **Study 1 (Regime I: CFLP)** + **Study 2A (Regime II: Dense Symmetric `MCNF_B`, where Clarke & Stellato wins ID)** + **Study 2B (Regime III: Middle-Mile Consolidation `MMCN_P1`, where Conformal Localization shatters Theorem 4's floor)** fully neutralize the Round-2 *Operations Research* originality kill-argument?
   - Are there ANY remaining fairness loopholes in our Clarke & Stellato (ICML 2026) implementation, `Naive-LPZero` comparator, `Coord-Loc (Equiv)` zero-arc-ID control, or `H_III_1..3` / `H_II_1` confirmatory family before we freeze seeds and execute the `<= 60 core-hour` confirmation?
3. **Go / No-Go Verdict**: Authorize launching Study 2A + Study 2B confirmation (`study2_confirmation_go: true/false`), or specify exact pre-launch fixes first?
