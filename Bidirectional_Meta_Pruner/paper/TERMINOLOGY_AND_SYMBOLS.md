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
| `MCNF_B` | General Fixed-Charge Multicommodity Network Design (Study 2A, 15n/60e/26k) | `MCNF_B` |
| `MMCN_P1` | Multi-Tier Hub-and-Spoke Consolidation Network (Study 2B, 5h/13s/99e/38k) | `MMCN_P1` |
| `OptSet-Coord-EB` | Constructive Optimality-Set Coordinate Localization (Empirical-Bayes) | `OptSet-EB` |
| `OptSet-Coord-Equiv` | Zero-Arc-ID Equivariant Optimality-Set Coordinate Localization | `OptSet-Equiv` |
| `OptSet-Coord-EB+B0` | $B_0$-Protected Optimality-Set Coordinate Localization | `OptSet-EB+B0` |
| `Witness-Coord-EB` | Matched Single-Witness Coordinate Localization | `Witness-EB` |
| `OptSet-LPThresh` | Calibrated LP Zero-Thresholding Localization | `OptSet-LP` |
| `LP-Thresh-1e-4` | Uncalibrated LP Zero-Thresholding ($10^{-4}$) | `LP-Thresh-1e-4` |
| `CS-Cold` / `CS-WarmLocPred` | Tie-Safe Conformal Early Stopping (Cold / Warm-Started) | `CS-Cold` / `CS-Warm` |

## 2. Canonical Mathematical Symbols (Zero Collisions)

- $C \sim P$: parameterized optimization instance drawn from distribution $P$; $\phi(C)$: pre-decision equivariant context encoding.
- $\mathcal{X}(C) \subseteq \{0,1\}^{d_b} \times \mathbb{R}^{d_c}$: decision space ($d_b = I$ binary openings $y_i$ in CFLP, $|E|$ binary arc installations $y_e$ in Study 2); $\mathcal{F}(C)$: feasible set; $J(x; C)$: objective value; $z^\star(C) = \inf_{x\in\mathcal{F}(C)} J(x; C)$: optimal value.
- $X_r(C) = \{x \in \mathcal{F}(C) : J(x; C) \le (1+r) z^\star(C)\}$: relative $r$-near-optimal solution set (and additive form $X_{\varepsilon_{\mathrm{opt}}}(C)$ when needed).
- $K_r(C) = \{x \in \mathcal{F}(C) : J(x; C) \le (1+r) L(C)\} \subseteq X_r(C)$: verified inner near-optimal subset using valid full-domain dual lower bound $L(C) \le z^\star(C)$.
- $r_{\mathrm{cut}} = 0.01$: localization retention tolerance; $r_{\mathrm{target}} = 0.02$: target certification tolerance; implied restricted-domain statistical gap tolerance $\varepsilon_R = 1 - (1+r_{\mathrm{cut}})/(1+r_{\mathrm{target}}) = 1/102 \approx 0.009804$ (i.e., $U_R \le \frac{1+r_{\mathrm{target}}}{1+r_{\mathrm{cut}}} L_R \approx 1.009901 L_R$).
- $\delta_{\mathrm{cut}} = 0.05$: marginal retention failure probability; $\beta_{\mathrm{cal}} = 0.05$: PAC archive-sampling confidence failure probability; $\delta_{\mathrm{verify}}$: false-certification risk budget for event $E_{\mathrm{FC}}$.
- $S(C, x)$: frozen nonconformity score; $S_i^\star = \min_{x \in X_r(C_i)} S(C_i, x)$: ideal set score; $\overline{S}_i = S(C_i, x_i) \ge S_i^\star$: verified witness upper bound; $\hat{q} = \overline{S}_{(k)}$: split-conformal quantile ($k = \lceil (n_{\mathrm{cal}}+1)(1-\delta_{\mathrm{cut}})\rceil$).
- $\{R_m(C)\}_{m=0}^{M-1}$: frozen nested localization domains with $R_{M-1}(C) = \mathcal{X}(C)$; $m_i^\star$: ideal set-level retention index; $\bar{m}_i = \min(m_i^{\mathrm{probe}}, m_i^{\mathrm{wit}}) \ge m_i^\star$: verified upper-bound index; $\hat{m} = \bar{m}_{(k)}$: calibrated `OptSet-Loc` index.
- $\kappa_{\mathrm{cons}} = Z_{(r)}^{\mathrm{cons}}$: tie-safe conservative-reference conformal stopping threshold ($r = \lfloor (n_{\mathrm{cal}}+1)\alpha \rfloor$, strict crossing $\kappa_{\mathrm{cons}} > 0 \wedge \hat{g}(t) < \kappa_{\mathrm{cons}}$).
- $R(C) = R_{\hat{q}}(C)$ or $R_{\hat{m}}(C)$: calibrated localization domain; $R_Y(C)$ (coordinate-wise), $R_{YP}(C)$ (coordinate + pair sums), $R_{YA}(C)$ (coordinate + pair sums + total cardinality).
- $Q(\cdot \mid C)$: base conditional solution generator; $p = Q(A_\varepsilon)$, $\rho = Q(R)$, $\kappa = Q(A_\varepsilon \cap R)/Q(A_\varepsilon)$ (good-mass retention); $c_G, c_R$: generation costs; $\overline{c}_V, \overline{c}_{V\mid R}$: expected verification costs.
- $\tau = 30\,\mathrm{s}$: unified online wall-clock horizon; $B_0$ ($6.0\,\mathrm{s}$ in CFLP, $5.0\,\mathrm{s}$ in Study 2): independent protected baseline budget.
- $Y_{\mathrm{primary}}$: capped time to a GOOD $2\%$ certificate (uncertified or BAD penalized at $30\,\mathrm{s}$); $T_{\mathrm{disc}}^L, T_{\mathrm{disc}}^U$: lower/upper discovery-time brackets ($U(t) \le 1.02 L_{\mathrm{ref}}$ vs.\ $1.02 U_{\mathrm{ref}}$); $T_{\mathrm{global},2\%}$: deterministic full-domain 2\% certification time.
- $N_{a:b} = (C_a - C_b)/(\bar{Y}_b - \bar{Y}_a)$: comparator-specific projected service-score crossover in target equivalents.
- CFLP parameters: $I$ facilities, $J$ customers, $S$ scenarios, $G$ spatial regions, capacity-to-demand ratio $\gamma$, fixed-cost multiplier $\lambda_F$, within-pair perturbation $\xi$, expansion-capacity ratio $\bar{e}/K$, expansion-cost multiplier $\lambda_E$.
- Study 2 parameters: directed graph $G=(V,E)$, commodities $K$, fixed costs $F_e$, capacities $u_e$, variable costs $c_e^k$, demands $q_k$, outsourcing penalties $M_k$, log-odds grid $\Gamma$ ($M=16$), LP-threshold grid $\Theta$ ($M=11$).
