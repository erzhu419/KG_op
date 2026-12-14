# Canonical Terminology and Symbol Lock (*Operations Research* Flagship Upgrade)

> **Rule**: Every symbol and concept uses one identical name across Abstract, Main Text, Figures, Tables, and Electronic Companion. Zero synonym drift; zero internal repo/code nicknames.

## 1. Canonical Method, Contract & Regime Names

| Internal Key | Canonical Manuscript Name | Short Table Label |
|---|---|---|
| `Cold` | Cold-Start Full-Domain Solver | `Cold` |
| `Retrieval` | Equivariant Nearest-Context Retrieval Warm Start | `Retrieval` |
| `WarmFullDomain` | Predictor-Guided Full-Domain Warm Start | `Warm-Full` |
| `CS-Warm-Fixed` | Warm-Started Tie-Safe Conformal Early Stopping | `CS-Warm` |
| `Grid` | Witness-Only Binary Conformal Localization | `Grid` |
| `Whole` | Record-Completion Binary Probing | `Whole` |
| `Partial` | Stepwise-Rank Binary Probing | `Partial` |
| `DeferDF` | Deferred-Hit Depth-First Binary Probing | `DeferDF` |
| `Screened-Whole` | Reachability-Screened Record-Completion Probing | `Screened-Whole` |
| `UB-CRC-Grid` | Witness-Only Upper-Bound Conformal Risk Control | `UB-CRC-Grid` |
| `UB-CRC-Probed` | Probed Upper-Bound Conformal Risk Control | `UB-CRC-Probed` |
| `binary_marginal` | Binary Marginal Contract ($2\%$ gap, $5\%$ marginal risk) | `Binary` |
| `ub_crc_expected` | Expected Clipped Delivery-Loss Contract (`UB-CRC`) | `UB-CRC` |
| `none` / `train_only` / `train_and_cal` | Zero-Asset / Training-Owned / Training-and-Calibration-Owned | `None` / `Train` / `Train+Cal` |
| `canad_r02.1`, `sndlib_abilene`, `sndlib_polska` | Easy / Tight-LP Stratum (preregistered) | `R02`, `Abilene`, `Polska` |
| `canad_r05.5`, `canad_r07.5`, `sndlib_pdh`, `sndlib_geant`, `sndlib_france` | Medium / Consolidatable Stratum (preregistered) | `R05`, `R07`, `PDH`, `Geant`, `France` |
| `canad_r08.9`, `siouxfalls_hop_scaled` | Hard Stratum (preregistered) | `R08`, `Sioux` |

## 2. Canonical Mathematical Symbols (Zero Collisions)

- $C \sim P$: recurring MILP instance; $\mathcal{X}(C)$, $\mathcal{F}(C)$, $J(x; C)$, $z^\star(C) = \inf_{x\in\mathcal{F}(C)} J(x; C)$ (assumed attained on finite bounded MILPs); $L(C) \le z^\star(C)$: valid full-domain dual lower bound.
- $\{R_m(C)\}_{m=0}^{F}$ ($F := M - 1$, $M = 16$): frozen nested localization domains with $R_F(C) = \mathcal{X}(C)$.
- $r_{\mathrm{cut}} = 0.01$, $r_{\mathrm{target}} = 0.02$, $d := (1+r_{\mathrm{target}})/(1+r_{\mathrm{cut}}) = 102/101$; restricted certification threshold $U \le d L_R$ ($101 U \le 102 L_R$); global certification threshold $U \le (1+r_{\mathrm{target}}) L$ ($100 U \le 102 L$).
- $T = 30$\,s: online delivery wall-clock budget and uncertified/BAD penalty cap; $Y(a; C) \in [0, T]$: primary graded delivery score ($t_{\mathrm{issue}}$ if GOOD, $T$ otherwise).
- $N \in \{48, 200, 500, 1000\}$: deployment horizon ($N = 200$ primary); $n_{\mathrm{cal}}$ ($n = 59$ primary): calibration archive size; $n_{\mathrm{target}} = 32$: paired test targets per graph.
- $\delta = 0.05$: Binary marginal failure level; $h := \lfloor (n+1)\delta \rfloor$ ($h = 3$ at $n=59$); $k := n + 1 - h$ ($k = 57$ at $n=59$).
- $\alpha = 0.05$, $M_{\mathrm{sev}} = 0.10$: UB-CRC expected clipped-loss parameters; $A_{\mathrm{bud}} := (n+1)\alpha - 1$ ($A_{\mathrm{bud}} = 2$ at $n=59$); clipped excess loss $\ell(C, m) = \min\{1, [z_m^\star(C) - (1+r_{\mathrm{cut}})z^\star(C)]_+ / (M_{\mathrm{sev}} z^\star(C))\}$; conservative upper-bound envelope $\tilde{\ell}_i(m) \ge \ell(C_i, m)$.
- $\mathcal{H}_{\mathrm{trn}}$: training filtration; $\mathcal{H}_t$: pre-purchase filtration at calibration decision step $t$; $\mathcal{E}_t$: observable calibration evidence state; $\mathcal{P}_t$: policy-frozen rows; $Q_t$: remaining query budget; $\Sigma(\mathcal{H}_t)$: admissible continuation-plan class; $a_0 = (m_0, \omega_0)$: stopping action; $a_\sigma = (m_\sigma, \omega_0)$: terminal action; $C_\sigma \ge 0$: strictly forward continuation cost; $B_\sigma := \{a_\sigma \ne a_0\}$: decision-change event; $V(\sigma \mid \mathcal{H}_t)$: conditional continuing value.
- $n_{\mathrm{low}}$, $n_{\mathrm{floor}}$, $R_t = k - n_{\mathrm{low}}$, $S_{\mathrm{elig}}$, $c_i^{\mathrm{drop}}$, $C_{\min}^{\mathrm{change}}(\mathcal{E}_t)$: Binary reachability invariants; $\underline{\ell}_i^{(t)}(m_0-1)$, $\Delta_{\mathrm{def}}$, $r_i$, $q_{\min}^{\mathrm{UB}}(\mathcal{E}_t)$: UB-CRC reachability invariants.
- $D_g$: incremental Stage-0 trial cost on graph $g$ (policy training/CV minus outside setup); $A_g$: incremental downstream calibration/probe/loading cost; $\Delta_g = \bar{Y}^O_g - \bar{Y}^\pi_g - (D_g + A_g)/N$: net per-job saving (positive favors policy).
- $\Phi_{\mathrm{low}}(n, h, p)$: Stage-1 lower-tail Chernoff-KL upper bound on $\mathbb{P}(\mathrm{Bin}(n, p) \le h - 1)$; $P_n(p) = \mathbb{P}(\mathrm{Bin}(n, p) \ge h)$: collapse probability.
- $D_{\mathrm{KL}}(q \| p) = q \ln(q/p) + (1-q)\ln((1-q)/(1-p))$: Bernoulli Kullback–Leibler divergence.
