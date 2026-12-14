# Canonical Terminology and Symbol Table (`TERMINOLOGY_AND_SYMBOLS.md`)

> **Zero Symbol Overloading Rule**: Every symbol below has ONE unambiguous meaning in its declared scope. Note in particular that $\rho$ denotes **support inheritance probability** in the acquisition model (Sections 3 & 6) — so in Section 4's balanced-column design-aliasing remark we write **$\gamma_{\mathrm{col}} = v^\top w / n$** (not $\rho$) for column correlation, and in Theorem 1C's scale-shift affinity we write **$\eta(z)$** (not $\rho(z)$), completely eliminating the triple overload of $\rho$! Likewise, in Lemma 4 we write **$\gamma_R$** for the excess kurtosis of $R$ so it never collides with $\gamma_{\mathrm{col}}$, and in Section 3.3 we write **$L$** for the number of variance groups and **$\mathcal{L}_{\mathrm{loss}}$** or **$W_k$** for random action loss when $L$ is active in the same section!

---

## 1. Core Mathematical Symbols

| Symbol | Domain | Canonical Meaning | First Defined |
| :--- | :--- | :--- | :--- |
| $M, s$ | $\mathbb{N}, \{1,\dots,M\}$ | Number of independent source tasks in the archive and source index | Sec. 3.1 |
| $n, i, r, B_s$ | $\mathbb{N}, B_s = n r$ | Design sites per source task, site index, equal replication depth, calls per source task (written $B$ when source-only in Sec. 4) | Sec. 3.1 / 4.1 |
| $a, T$ | $a=(r-1)/2,\ T=na$ | Within-site Gamma shape parameter and per-task total shape | Sec. 4.1 |
| $d, D, J, J'$ | $d \ge 3, D \le \binom{d}{2}$ | Feature dimension, candidate pair dictionary size, source active pair, target active pair | Sec. 3.1 |
| $X_{si}, \chi_J$ | $\{-1,1\}^d, \{\pm 1\}$ | Observed sign row and pairwise Walsh character $\chi_{\{j,k\}}(x)=x_j x_k$ | Sec. 3.1 |
| $v, w$ | $\{\pm 1\}^n$ | Candidate Walsh columns evaluated on a task's design rows | Sec. 4.1 |
| $\lambda_s, \sigma_s, \sigma$ | $\lambda_s > 0, \sigma_s, \sigma \in \{\pm 1\}$ | Unknown positive task variance scale, source task polarity, fresh target polarity | Sec. 3.1 |
| $b, \tau$ | $b \ge 0, |\tau| \le 1$ | Log-variance amplitude and mean polarity $\Pr(\sigma_s=\epsilon)=(1+\epsilon\tau)/2$ | Sec. 3.1 |
| $\nu_{si}, S_{si}^2, R_{si}$ | $> 0$ | Population site variance, unbiased sample variance, normalized ratio $S_{si}^2/\nu_{si}$ | Sec. 4.1 |
| $p, S_{\mathrm{tot}}, P$ | $\Delta_{n-1}, >0, \mathbb{R}^{n\times n}$ | Within-task sample-variance proportions $S_{si}^2/S_{\mathrm{tot}}$, task variance sum, centering matrix $I - \mathbf{1}\mathbf{1}^\top/n$ | Sec. 4.1 |
| $h, q, u$ | $1/r, r/B, 1/T$ | Dimensionless allocation coordinates in weak-signal expansion | Sec. 4.2 |
| $\mathcal{A}(f,g)$ | $[0,1]$ | Hellinger affinity $\int \sqrt{fg}\,d\mu$ | Sec. 4.2 |
| $F_{\mathrm{known}}, F_{\mathrm{inv}}$ | $>0$ | Leading $b^4/8$ affinity-deficit coefficients (known-scale vs. scale-invariant) | Sec. 4.2 |
| $\gamma_{\mathrm{col}}$ | $[-1,1]$ | Normalized inner product $v^\top w / n$ of two fixed balanced columns (avoids $\rho$ collision) | Sec. 4.2 |
| $A_0, K_T, g_b(r)$ | $(1/2,1], >0, >0$ | Single-row affinity $(1+\cosh(b)^{-a})/2$, scale-elimination prefactor $2e^{1/8}(1+2b\sqrt{T})$, design-averaged fixed-signal error exponent | Sec. 4.3 |
| $\eta(z)$ | $(0,1]$ | Scale-shifted row affinity $\langle h, U_z h \rangle$ in Theorem 1C proof (avoids $\rho$ collision) | EC.1 |
| $\kappa, V, \gamma_R$ | $\kappa>1, V>0, \gamma_R \ge -2$ | Standardized replicate kurtosis $E W^4$, variance of $R$, and excess kurtosis of $R$ | Sec. 5.1 |
| $t, c_t, \Delta_t$ | $t > 0, \mathbb{R}$ | Known latent log-variance dispersion, persistent joint-mode intercept shift, one-step cubic skew update | Sec. 5.2 |
| $K, L, g^\star$ | $K \ge 2, 2 \le L \le K$ | Action menu size, number of equal-size variance groups, and special variance group $g^\star = g(J')$ (avoids colliding with delayed-access gain $G$) | Sec. 3.1 / 3.4 |
| $A_{\mathrm{off}}, B_t, H, C_H$ | $\mathbb{N}$ | Archive cost $M B_s$, online calls per deployment, deployment horizon, advance common direct budget $B_t + \lfloor A_{\mathrm{off}}/H \rfloor$ | Sec. 3.3 |
| $\rho$ | $[0,1]$ | Support inheritance probability $\Pr(J'=J)$ across archive and target deployment | Sec. 3.4 |
| $\Delta$ | $>0$ | High-minus-low 95%-CVaR gap $\frac{\phi(\Phi^{-1}(0.95))}{0.05}(e^{b/2}-e^{-b/2}) \approx 0.830597$ at $b=0.4$ | Sec. 3.4 |
| $R_A, r_A$ | $r_A = R_A/\Delta$ | Per-deployment expected regret of fixed archive policy and gap-normalized regret | Sec. 3.3 / 3.4 |
| $D_K(C), d^\star_{\mathcal{Q}}(C), d^{\mathrm{named}}_{\mathcal{Q}}(C), \widehat{d}^{\mathrm{named}}_{\mathcal{Q}}(C)$ | $\ge 0$ | Optimal direct regret in calls $C$, gap-normalized infimum over direct class $\mathcal{Q} \in \{\mathrm{menu}, \mathrm{cube}\}$, population minimum over named controls ($d^\star_{\mathcal{Q}} \le d^{\mathrm{named}}_{\mathcal{Q}}$), and its Monte Carlo estimate | Sec. 3.3 / 3.4 |
| $m_{\le}, m_{<}, H^\star(m)$ | $\mathbb{Z}_{\ge 0} \cup \{\infty\}$ | Additional direct calls to match/beat transfer and exact break-even horizon threshold | Sec. 3.3 |
| $p_{\mathrm{off}}$ | $\ge 0$ | Incremental price per offline call in delayed-access payback (avoids collision with simplex vector $p$!) | Sec. 3.3 |

---

## 2. Clean Scholarly Policy Names (Mapping Code Labels → Manuscript Names)

Never leak raw snake_case / underscore code labels into prose or tables:

| Internal Code Label (NEVER in prose) | Canonical Manuscript Name |
| :--- | :--- |
| `adaptive_likelihood` | Adaptive-Likelihood Menu Rule |
| `balanced_likelihood` | Balanced-Likelihood Menu Rule |
| `two_stage_race` | Two-Stage Menu Race |
| `matched_target_only` | Matched Two-Group Direct Test |
| `cube_iid_map` | IID Hypercube MAP Probe |
| `cube_greedy_sign_balance` | Sign-Balanced Hypercube Probe |
| `GlobalWarmCold_Skew` / `Primary` | Warm–Cold Skew-Corrected Transfer |
| `GlobalWarmCold_Raw` | Warm–Cold Raw-Mode Transfer |
| `GlobalCalibrated_Skew` | Calibrated Global Transfer |
| `DiagQ_4State_Skew` | 16-Mask Blockwise Lattice Transfer |
| `DiagQ_3State_Cal_Skew` | 9-Mask Calibrated Lattice Transfer |
| `Protected_4State_Skew` | Protected Lattice Transfer |
| `TargetOnlyOAK_Skew` / `Cold_OAK_Skew` | Cold-Start OAK Target Model |
| `FullBudgetCold` | Full-Budget Cold OAK Model |
| `DirectAdaptiveRace` | Direct Adaptive Race |
| `DirectSAA` | Direct Sample-Average Approximation (Direct SAA) |
| `DirectESRegression` | Direct Expected-Shortfall Regression |
| `QuantileRegression` | Direct Quantile Regression |
| `NominalSchedule` | Zero-Call Nominal Schedule |
| `TimedRace` / `TimedPrimary` | Wall-Clock Direct Race / Wall-Clock Transfer |
| `OracleMomentDiagnostic` | Finite-Panel Moment Benchmark |
