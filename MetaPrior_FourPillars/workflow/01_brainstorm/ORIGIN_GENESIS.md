# ORIGIN GENESIS & Forensic Post-Mortem (July 2026 -> December 2026)

## 1. Original First-Principles Genesis (`markdown/GPT_meta_assumption.md`, July 7, 2026; `markdown/GPT_plan.md`, July 3, 2026)
- **Core Diagnosis**: *"这问题本质就是自由度太多数据太少"* — High-dimensional stochastic simulation ($d \sim 10^2\text{–}10^3$, tiny target budget $N \sim 20\text{–}80$) fails under generic kernels because effective degrees of freedom dwarf sample size, **especially for heteroscedastic constraint variance $v(x) = \mathrm{Var}(C(x))$** where within-policy noise estimation has only $r-1$ degrees of freedom per policy.
- **Core Idea ("General Enough Yet Strong Enough" Structural Inductive Biases in $L^2(\nu)$)**:
  Instead of problem-specific heuristics (which do not generalize) or flat black-box GP priors (which fail at tiny $N$), impose **four coupled structural priors in function space $L^2(\nu)$**:
  1. **Low-Order Additive / Pairwise Interaction (Functional ANOVA)**: $f(x) = f_0 + \sum_i f_i + \sum_{i<j} f_{ij} + r_\perp$.
  2. **$L^2(\nu)$ Hierarchical Orthogonality (OAK, Lu et al. ICML 2022)**: $\langle f_i, 1 \rangle_\nu = 0$, $\langle f_{ij}, f_i \rangle_\nu = 0$, making components identifiable so variance terms do not trade off against one another.
  3. **Cross-Environment Invariant Sparsity (Causal-Invariance Pruning)**: keep components whose effects are stable across source tasks; shrink spurious task-specific artifacts to zero while bounding pruned energy $R_\perp(x)$ into a safety floor.
  4. **Low-Frequency Spectral Smoothness**: penalize/truncate high-frequency oscillations on the policy/trajectory manifold BEFORE sparse selection so small-sample noise does not trigger spurious high-frequency components.
- **Crucial Original Coupling**: Apply the SAME orthogonal sparse low-frequency structure to BOTH mean $(J, g)$ AND **Heteroscedastic Variance Decomposition (HVD)**, retaining pruned orthogonal energy $R_\perp(x)$ and high-frequency residual $\tau_{\mathrm{high}}(x)$ in the risk safety bound.

## 2. Forensic Post-Mortem of Nov 22 `v2_or` Failure (Why Claude R14 & Dec 13 Stage-5 Killed It)
Exact code audit of `SC-OLH-KG/v2_or/priors/debiased_spectral_prior.py` and `SC-OLH-KG/v2_or/models/tempered_hvd_posterior.py` revealed **six concrete implementation/math mutations** (not a refutation of the original high-D idea):

| # | Exact File & Lines | What `v2_or` Actually Did | Measured Damage (Claude R14 & Dec 13 Stage-5) |
|---|---|---|---|
| 1 | `debiased_spectral_prior.py:30–51` | Hand-compressed $d \in [44, 336]$ to 12D $\psi(x)$ FIRST (`+0.572` SD), then inflated 12D $\to$ 52D collinear poly/sin/product dictionary and squashed to 8D while putting a full 12D Matérn-5/2 GP on top. | Cold 12D GP (`CA-TS`) already had enough data at $N=68$ (`+0.012` SD, $p=0.830$). High-D regularization had no high-D problem left to solve. |
| 2 | `debiased_spectral_prior.py:315–329` | Full-spectrum unregularized PCA whitening (`1/sqrt(evals)` down to `1e-5 * max_eval`) **before** pruning. | Amplified near-nullspace noise up to $\sqrt{10^5}\approx 316\times$ and scrambled additive/interaction identity (`NoWhitening = +0.0032` SD, $p=0.966$). |
| 3 | `debiased_spectral_prior.py:368–410` | Ranked 40+ whitened eigenvectors by `mean^2/var` and fit $9\times 9$ `cov_0` from only **$M_{\mathrm{src}} = 6$** tasks ($\mathrm{df}=5$, rank-deficient!), hard-truncating at `r=8`. | High selection variance pruned useful directions: **`NoPruning` beat full prior by `-0.1015` SD** pooled (`-0.0400` native in Staffing). |
| 4 | `tempered_hvd_posterior.py:385–415, 731` | Divided nonlinear residuals $y - \bar{y} - X_c \mu_0$ ONLY by tiny 2-rep `obs_var` (ignoring nonlinearity variance $\sigma_{\mathrm{model}}^2$ and prior variance $\Sigma_0$) with dominated constant $m$ instead of $m-2$. | **`145/172` (84%) runs triggered `>= 0.65` release at $n=0$** — killing the prior before search even started! |
| 5 | `debiased_spectral_prior.py:289–305` | Dropped top 25% graph-Laplacian Rayleigh quotients on an already-smooth 12D polynomial dictionary. | Pure blind truncation of pairwise terms (`NoLowpass = -0.0011` SD, $p=0.988$). |
| 6 | `debiased_spectral_prior.py:423–445` | Left HVD as un-orthogonalized, un-pruned NNLS on 14 raw features. | Variance overprediction median ratio `198.7×` (Queue) and `172.9×` (OPSD) under $1.3\times$ shift. |

## 3. Core Lesson for Paper 4
- **Continuing by patching Nov 22 `v2_or` in-place on top of 12D $\psi(x)$ is a dead end** (wrong regime + high overlap with Paper 1).
- **The genuinely alive, high-value scientific core** lies in **uncompressed high-dimensional ($d \in [48, 256]$) heteroscedastic stochastic simulation with tiny target budgets ($N \in [12, 32]$) and rich multi-task archives ($M_{\mathrm{src}} \ge 20$)** — PROVIDED we beat 2024–2026 SOTA (`Hvarfner VanillaBO`, `SAASBO`, `hetGP`/`bhetGP`, `OAK`, `RGPE`/`SHGP`) and honestly prune any pillar that does not carry provable, empirically measurable marginal weight.
