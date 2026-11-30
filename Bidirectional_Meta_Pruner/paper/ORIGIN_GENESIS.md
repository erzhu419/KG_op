# Origin Genesis — First-Principles Intellectual Spine

> **Purpose**: Preserve the original conceptual and mathematical motivation excavated from the earliest project documents (`README.md`, `01_literature_survey.md`, `02_problem_formulation_and_theory.md`, `03_research_plan_and_experiments.md`, `04_open_questions_and_decisions.md`) while keeping an airtight boundary between *guiding conceptual motivation* and *empirically verified claims*.

---

## 1. Original First-Principles Motivation (The "Stalactite–Stalagmite" Intuition)

Recurring operational optimization problems—two-stage stochastic network design, capacity planning, resource allocation, and chance-constrained simulation optimization—share a structural asymmetry: **solving a new instance from scratch is expensive, whereas verifying or completing a candidate solution is comparatively cheap** (*hard to solve, tractable to verify*).

Historically, learning-to-optimize research split into two disconnected halves:
1. **Top-down search-space pruning ("stalactite")**: Learn a context-dependent reduced domain $R(C) \subseteq \mathcal{X}(C)$ (variable fixings, trust balls, bounding boxes) to shrink the search space before calling an optimizer.
2. **Bottom-up conditional solution generation ("stalagmite")**: Learn a conditional distribution $Q(\cdot \mid C)$ (or retrieval map) directly over high-quality solutions to propose warm starts or candidate points without scanning the ambient space.

The founding insight of this project was to treat the cross-instance learning object as the **paired map** $C \mapsto (R(C), Q(\cdot \mid C))$ governed by **four strictly separated guarantee accounts** that prior literature routinely conflates:
- **Retention** ($\delta_{\mathrm{cut}}$, plus $\beta_{\mathrm{cal}}$ for PAC tolerance): does $R(C)$ preserve at least one $\varepsilon_{\mathrm{opt}}$-near-optimal solution—not merely a single arbitrary tie-broken optimizer—when near-symmetric discrete substitutes exist?
- **Discovery**: does the finite-budget online algorithm actually find a near-optimal feasible solution?
- **Certification** ($\delta_{\mathrm{verify}}$ / service-separated global vs.\ statistical quality certificates): what mathematical guarantee accompanies the returned solution, and at what risk?
- **Recovery** (global exploration kernel + protected baseline budget $B_0 = \lfloor \eta_B B \rfloor$): what verifiable safety floor survives prior mismatch or distribution shift?

From that first-principles decomposition came four load-bearing theoretical ideas:
1. **Set-Level Upper-Bound Witness Dominance**: In discrete problems with near-substitute optima, pointwise prediction fails because different ties yield incompatible labels, whereas minimizing a frozen conformity score over the near-optimal set $X_r(C)$ restores exchangeability—and any verified feasible witness in the inner subset $K_r(C) = \{x \in \mathcal{F}(C) : J(x; C) \le (1+r)L(C)\}$ yields a valid conservative upper bound $\overline{S}_i \ge S_i^\star$ without requiring witness solvers to be exchangeable or run at test time.
2. **Pair-Aggregate vs.\ Coordinate-Wise Geometry under Substitutable Decisions**: When $m$ near-substitute facility pairs satisfy $y_{2k-1} + y_{2k} = 1$ in near-optimal solutions, coordinate-wise uncertainty sets must leave both facilities free ($4^m$ configurations), whereas jointly calibrated pair-aggregate inequalities shrink the binary space exponentially to $2^m$ configurations while preserving near-optimal retention.
3. **Exact Conditional Verification Cost Ratio**: Restricting a generator $Q$ to $R$ reduces expected time-to-hit if and only if $\frac{\rho(c_R + \overline{c}_{V\mid R})}{\kappa(c_G + \overline{c}_V)} < 1$; under ideal rejection sampling ($c_R = c_G/\rho$), acceleration requires *both* positive quality concentration ($\kappa > \rho$) and high enough verification-to-generation cost ratio ($c_V/c_G > (1-\kappa)/(\kappa-\rho)$).
4. **Honest Separation of Services & Costs**: A restricted-domain certificate is only a *statistical* quality certificate contingent on exchangeability, strictly weaker than a full-domain *deterministic* global certificate; and online wall-clock savings must be weighed against full offline archive, witness, training, and calibration costs ($N_{\mathrm{BE}}$).

---

## 2. Soul-vs-Claim Honesty Boundary (Non-Negotiable Separation)

| Conceptual Origin (Motivation / Mechanism) | Empirically Verified Reality (Sealed Ledgers) | How the Paper Frames It |
|---|---|---|
| Bidirectional closed-loop coupling $R(C) \leftrightarrow Q(\cdot \mid C)$ might strictly outperform both single legs and static baselines. | **NOT CONFIRMED** in preregistered 11,520-run Phase 1B trial (`H1/H2/H3` all not rejected, Holm $p=1.0$). | Present transparently as a **preregistered confirmatory negative result** alongside exact mechanism attribution (pre-update certification, 3-epoch scheduling confound, $B_0$ fragmentation). |
| Set-level aggregate conformal localization (`YA`) should dramatically outperform coordinate-wise localization (`Y`) under near-substitute discrete choices. | **STRONGLY SUPPORTED** (`5.14s` vs.\ `11.73s`, `-56.1%`, exploratory $p=9.8\times 10^{-32}$, consistent across all 8/8 outer archives, `1,152/1,152` runs within `1%` of $L_{\mathrm{ref}}$). | Lead methodological + structural geometry contribution, explicitly marked as exploratory relative to the original Holm family. |
| Neural conditional flow matching (`Q120`/`Q60`) should beat simple baselines. | **OUTPERFORMED BY RETRIEVAL**: Equivariant `NearestContext-LPComp` (`5.41s`, `100%` ID global 2% certs, `T_K=0.71s`) decisively beats neural `Q120` (`7.18s`, `T_K=1.96s`) with zero neural training. | Highlight as a sharp OR practitioner insight: equivariant retrieval + exact LP completion is an essential, often unbeatable baseline. |
| Scaling up CFLP or raising fixed costs might create a 2% primal-dual separation where `YA` beats `NearestContext` on certification speed. | **DISPROVED BY 48-INSTANCE STRUCTURAL DIAGNOSTIC**: Pure continuous LP relaxation gap stays $\le 1.30\%$ across all 48 instances up to `(36,72,32)`, $\gamma=2.20$, $\lambda_F=5.0$, $\xi=0.01$; global 2% proofs close at root (`47/48` cold). | Present as a deep **OR structural explanation** linking formulation tightness to when retrieval suffices vs.\ when localization/early stopping matters. |
| Generalization to noisy chance-constrained simulation (Track B) and high-D black-box continuous planning (Track C). | **BOUNDED APPLICABILITY**: Track B residual over warm single-slot KG / archive-TS is `INCONCLUSIVE` (all $t_7$ CIs cross zero); Track C 56D rover micro-gate `FAILED` (`37.5%` contextual feas vs.\ `100%` SCBO+unconditional). | Present cleanly in a dedicated Boundary-of-Validity section (with honest Paper 1 demarcation), avoiding any false claim of universal black-box dominance. |
