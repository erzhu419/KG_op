# Canonical Terminology and Symbol Lock

> **Rule**: Every symbol and concept MUST use one identical name across Abstract, Main Body, Figures, Tables, and Electronic Companion. Zero synonym drift; zero internal repository nicknames.

## 1. Canonical Method & Regime Names (Human-Readable OR Terminology)

| Internal Ledger ID | Canonical Manuscript Name | Short Table Label |
|---|---|---|
| `Online-Cold` | Cold-Start Full-Domain MILP | `Cold-Start` |
| `Y-Cut-Only-Baseline` | Coordinate-Wise Conformal Localization | `Coord-Loc (Y)` |
| `Rstar-Cut-Only` (`YA`) | Pair-Aggregate Conformal Localization | `Agg-Loc (YA)` |
| `FullDom-Q60-LPComp` | Neural Flow Warm-Start (60-task) | `Neural-60` |
| `FullDom-Q120-LPComp` | Neural Flow Warm-Start (120-task) | `Neural-120` |
| `NearestContext-LPComp` | Equivariant Nearest-Context Retrieval | `Nearest-Context` |
| `Monolithic-Static-RstarQ` | Monolithic Static Coupled Localization | `Monolithic-Static` |
| `EpochMatched-Static-RstarQ` | Epoch-Matched Static Coupled Localization | `EpochMatched-Static` |
| `Dynamic-RstarQ` | Dynamic Bidirectional Coupled Localization | `Dynamic-Coupled` |
| `CutGen-Portfolio` | Fixed-Split Localization–Generation Portfolio | `Fixed-Portfolio` |
| `F_primary` | Tight-Expansion Regime ($\bar{e}_i = 0.20 K_i$, $\lambda_E = 1.0$) | `Primary` |
| `F_mixed` | Flexible-Expansion Regime ($\bar{e}_i = 0.40 K_i$, $\lambda_E = 2.5$) | `Mixed` |
| `Spatial_OOD` | Active Spatial-Redistribution Shift | `Spatial OOD` |

## 2. Canonical Mathematical Symbols (Zero Collisions)

- $C \sim P$: parameterized optimization instance drawn from distribution $P$; $\phi(C)$: pre-decision equivariant context encoding.
- $\mathcal{X}(C) \subseteq \{0,1\}^{d_b} \times \mathbb{R}^{d_c}$: decision space ($d_b = I$ binary openings $y_i$, $d_c = I$ continuous expansions $u_i$); $\mathcal{F}(C)$: feasible set; $J(x; C)$: objective value; $z^\star(C) = \inf_{x\in\mathcal{F}(C)} J(x; C)$: optimal value.
- $X_r(C) = \{x \in \mathcal{F}(C) : J(x; C) \le (1+r) z^\star(C)\}$: relative $r$-near-optimal solution set (and additive form $X_{\varepsilon_{\mathrm{opt}}}(C)$ when needed).
- $K_r(C) = \{x \in \mathcal{F}(C) : J(x; C) \le (1+r) L(C)\} \subseteq X_r(C)$: verified inner near-optimal subset using valid full-domain dual lower bound $L(C) \le z^\star(C)$.
- $r_{\mathrm{cut}} = 0.01$: localization retention tolerance; $r_{\mathrm{target}} = 0.02$: target certification tolerance; implied restricted-domain statistical gap threshold $\tau_{\mathrm{stat}} = 1 - (1+r_{\mathrm{cut}})/(1+r_{\mathrm{target}}) \approx 0.009804$ (i.e., $U_R \le \frac{1+r_{\mathrm{target}}}{1+r_{\mathrm{cut}}} L_R \approx 1.009901 L_R$).
- $\delta_{\mathrm{cut}} = 0.05$: marginal retention failure probability; $\beta_{\mathrm{cal}} = 0.05$: PAC archive-sampling confidence failure probability; $\delta_{\mathrm{verify}}$: false-certification risk budget for event $E_{\mathrm{FC}}$.
- $S(C, x)$: frozen nonconformity score; $S_i^\star = \min_{x \in X_r(C_i)} S(C_i, x)$: ideal set score; $\overline{S}_i = S(C_i, x_i) \ge S_i^\star$: verified witness upper bound; $\hat{q} = \overline{S}_{(k)}$: split-conformal quantile ($k = \lceil (n_{\mathrm{cal}}+1)(1-\delta_{\mathrm{cut}})\rceil$).
- $R(C) = R_{\hat{q}}(C)$: calibrated localization domain; $R_Y(C)$ (coordinate-wise), $R_{YP}(C)$ (coordinate + pair sums), $R_{YA}(C)$ (coordinate + pair sums + total cardinality).
- $Q(\cdot \mid C)$: base conditional solution generator; $p = Q(A_\varepsilon)$, $\rho = Q(R)$, $\kappa = Q(A_\varepsilon \cap R)/Q(A_\varepsilon)$ (good-mass retention); $c_G, c_R$: generation costs; $\overline{c}_V, \overline{c}_{V\mid R}$: expected verification costs.
- $\tau = 30\,\mathrm{s}$: unified online wall-clock horizon; $B_0 = \lfloor \eta_B B \rfloor$ ($6.0\,\mathrm{s}$ in CFLP): independent protected baseline budget ($\eta_B = 0.20$).
- $Y = \min(T_{\mathrm{stat},2\%}, 30)$: primary capped statistical certification time; $T_{\mathrm{global},2\%}$: deterministic full-domain 2\% certification time; $T_{K,2\%} = \inf\{t : U_t \le 1.02 L_{\mathrm{ref}}\}$: ex-post discovery time.
- $N_{\mathrm{BE}}$: service-separated offline archive break-even task count.
- CFLP parameters: $I$ facilities, $J$ customers, $S$ scenarios, $G$ spatial regions, capacity-to-demand ratio $\gamma$, fixed-cost multiplier $\lambda_F$, within-pair perturbation $\xi$, expansion-capacity ratio $\bar{e}/K$, expansion-cost multiplier $\lambda_E$.
