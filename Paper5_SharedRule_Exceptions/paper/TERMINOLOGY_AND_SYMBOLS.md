# Canonical Terminology & Symbol Dictionary (`TERMINOLOGY_AND_SYMBOLS.md`)

## 1. Clean Academic Method Names (Ban Internal Code Nicknames in Prose!)

| Internal Ledger Name (NEVER use raw in prose) | Canonical Academic Name in Paper | Short Table Label |
|---|---|---|
| `DirectBinaryMinimax` | Exact coordinatewise minimax benchmark | Local Minimax ($V_{\mathrm{loc}}$) |
| `TwoStageGapTilt` | Exponential-tilt two-stage inspector | Tilt Inspector |
| `TwoStageExceptionSolver-v1` | Fixed-bet linear two-stage inspector | Linear Inspector |
| `PooledPlusLocalOverride` / `-DES` | Pooled-fit local override policy | Pooled Override |
| `ContextualRS` / `-DES` | Contextual Bayesian ranking and selection | Contextual R&S |
| `BestDevRule` | Static transferred development rule | Transfer ($T$) |
| `FitOnly` | Shared-rule refitting without inspection | Refit Only ($F$) |
| `BestDevRule-Inspect-VA` | Transferred rule with variance-adaptive inspection | Transfer + VA ($TI$) |
| `SharedRule-Inspect-VA` | Refitted rule with variance-adaptive inspection | Refit + VA ($FI$) |
| `SharedRule-Inspect-Certified` | Screened certified betting inspector | Certified Betting |
| `SharedRule-Inspect-EB-CS` | Screened empirical-Bernstein CS inspector | Certified EB-CS |
| `SharedRule-Inspect-Certified-Ungated` | Ungated capped certified betting diagnostic | Ungated Certified |
| `SharedRule-Inspect-Certified-OrigBound` | Ungated original-bound certified diagnostic | Orig.-Bound Certified |
| `SimultaneousReuse-Certified` | Unconditional two-sided certified reuse | Simultaneous Reuse |
| `DirectLocal-Betting` | Direct local betting from incumbent | Local Betting |
| `DirectLocal-VA` | Direct local variance-adaptive racing | Local VA |
| `CovariateGuardLocalizer` | Covariate-guarded hierarchical localizer | Guarded Localizer |
| `RandomPartitionLocalizer` | Random-partition hierarchical localizer | Random Localizer |
| `IncumbentOnly` / `AlwaysChange` | Static incumbent / universal change policy | Incumbent / Always-Change |

## 2. Canonical Mathematical Symbols (Strict 1-to-1 Mapping, Zero Overloading)

| Symbol | Meaning | Scope |
|---|---|---|
| $M$ | Number of decision contexts (or networks) in the portfolio | Global |
| $m_e$ | Number of eligible (non-tie) sites in an inventory portfolio ($32, 32, 16$) | Study 2 |
| $K$ | Number of candidate shared decision rules in the public library $\mathcal{G}$ | Global |
| $\eta$ | Normalized minimum pairwise Hamming separation ($\ge \eta M$) | Theory / Study 1 |
| $d_{\min}$ | Minimum pairwise Hamming distance among public rule action vectors | Study 2 |
| $r$ | Maximum number of local exceptions ($r < \eta M / 4$) | Theory / Study 1 |
| $H$ | Deployment exposure (horizon) | Global |
| $H_{\mathrm{meas}}$ | Single measured simulation window length ($56$ periods; $8$ in fast control) | Study 2 |
| $F_H$ | Equivalent deployment exposure multiplier $H / H_{\mathrm{meas}}$ | Study 2 |
| $c$, $c_j$ | Simulation cost per paired observation block (unit / site-$j$ normalized charge) | Global |
| $\Delta$ | Known scalar gap magnitude in the theoretical model ($\Delta \in (0, 1/2)$) | Theory / Study 1 |
| $x$ | Dimensionless effective exposure $H \Delta^3 / c$ | Theory / Study 1 |
| $y$ | Scaled exception-exposure parameter $xr / M^2$ | Theory / Study 1 |
| $R_r^*$ | Minimax scaled economic risk over the $r$-exception class | Theory |
| $V_{\mathrm{loc}}$ | Exact coordinatewise minimax scaled risk benchmark | Theory / Study 1 |
| $C'_k, C'_c$ | Centered finite-horizon operating cost under incumbent ($k$) and change ($c$) | Study 2 |
| $b_0$ | Known analytical expected shortage offset $b_0 = \mathbb{E}[B(\omega)]$ | Study 2 |
| $D$ | Paired centered cost contrast $D = C'_k - C'_c$ ($D > 0$ favors change) | Study 2 |
| $\gamma$ | Materiality threshold fraction ($\gamma = 0.01$, i.e., 1% of incumbent cost) | Study 2 |
| $s \in \{-1,+1\}$ | Fallback action orientation ($s = 2a_{\mathrm{fb}} - 1$: $+1$ change, $-1$ keep) | Study 2 |
| $Z_s$ | Oriented materiality contrast $Z_s = -sD - \gamma (C'_k + b_0)$ | Study 2 |
| $W$ | Support radius $\max(|D_{\min}|, |D_{\max}|)$ of paired contrast $D$ | Study 2 |
| $[-B_s, U_s]$ | Proved finite-horizon support interval of $Z_s$ (with $B_s > 0$) | Study 2 |
| $g, d$ | Materiality mean $g = \mathbb{E}[Z_s]$ and raw switching gain $d = -s\mathbb{E}[D]$ | Section 6 (Lemma 3B) |
| $\alpha, \alpha_j$ | Portfolio familywise error level ($\alpha = 0.05$) and per-site level | Global |
| $b$ | Complete parallel simulation batch size ($b \in \{1, 4, 16\}$) | Study 2 |
| $T, F, TI, FI$ | Matched $2\times 2$ policies: Transfer, Refit Only, Transfer+VA, Refit+VA | Study 2 |
| $J$ | Transfer/refit $\times$ inspection interaction $(C(FI)-C(TI)) - (C(F)-C(T))$ | Study 2 |
| $G_a, S_a$ | Gross operating saving vs. B1 ($G_a$) and share from 7 submaterial sites ($S_a$) | Study 2 |

## 3. Canonical Terminology Rules
- Always write **normalized cost units** (or **cost units**), NEVER dollars (`$`).
- Always write **equivalent deployment exposure** ($H$ periods, multiplier $F_H = H/56$), NEVER "100-year steady-state simulation".
- Always write **development-to-confirmation rule mismatch** for `P-dev`, NEVER "stale transfer" (no temporal drift was induced).
- Always write **98.333% marginal Bonferroni intervals targeting approximately 95% simultaneous family coverage** for the three primary Study 2 contrasts.
- Always write **terminal evaluation of a time-uniform empirical-Bernstein construction** for the EB component of the 160-way materiality audit.
- Always write **prespecified combined economic criterion was not met / is unsupported**, NEVER "formally rejected" as a universal impossibility.
