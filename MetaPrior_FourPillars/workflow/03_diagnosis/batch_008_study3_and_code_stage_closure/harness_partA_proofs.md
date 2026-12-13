# Neon Surgical Harness Prompt — Round 8 Part A: OR Proof Amendments, Theorem 3, Conditional-Design Corollary & Exact Rational Lemma 4

## 1. Mission & Alignment with `workflow/ROADMAP.md`
You are executing **Round 8 Part A** for Paper 4 (`MetaPrior_FourPillars`), targeted at ***Operations Research*** under the title *When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty*.

The Round-7 external adjudication (`workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/Paper4_R7_Ruling.md`) gave a **qualified PASS** to existing Track A proofs (`Theorems 1, 1B, 1C, 2`, `Lemma 4`, `Proposition 1`, `Proposition 2`) and mandated targeted mathematical tightenings, **new Theorem 3** (constructive two-sided acquisition crossover + matched $L=2$ zero-value falsifier + unrestricted cube bracket), **Appendix A Conditional-Design Fixed-Signal Rate Corollary**, **exact rational degree-8 bivariate moment-convolution Lemma 4 checker**, and an **expanded Prior-Art Differentiation Matrix**.

Read `workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/Paper4_R7_Ruling.md` completely alongside `docs/theory_proofs_v1.md`, `src/metaprior_mmlib/theory_ext.py`, and `tests/test_theory_proofs.py` before making any edits.

## 2. Strict File Whitelist & Frozen-Digest Guardrails
- **ONLY edit these 3 files**:
  1. `MetaPrior_FourPillars/docs/theory_proofs_v1.md`
  2. `MetaPrior_FourPillars/src/metaprior_mmlib/theory_ext.py`
  3. `MetaPrior_FourPillars/tests/test_theory_proofs.py`
- **HARD ZERO-TOUCH BAN**:
  - Do NOT edit ANY file under `src/metaprior_var/` (frozen Phase-0.5 `source_digest` MUST remain `320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972`).
  - Do NOT edit ANY of the 11 hashed MMLIB producer files (`src/metaprior_mmlib/{__init__,manifest,parser,scheduler,scheduler_c.c,feasible_pool,categorical_transfer,controls,dev_gate}.py`, `scripts/run_mmlib_dev_gate.py`, `src/metaprior_var/likelihood.py`) — frozen MMLIB `producer_digest` MUST remain `92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce`.
  - Do NOT touch `workflow/`, `data/`, `scripts/`, or create Study 3 files (Part B owns Study 3 in a parallel worktree).
  - Do NOT delete any existing tests or weaken any existing assertions.

## 3. Exact Mathematical & Implementation Specification

### A. `docs/theory_proofs_v1.md` (Self-contained, publication-grade *Operations Research* proof ledger)
Update the header subtitle to `**Theory and verification, version 2 (Round-8 amendments, Theorem 3, and conditional-design corollary)**` and apply ALL of the following without breaking existing equation numbering (1)–(28):

1. **Section 2 (Theorems 1 & 1B tightenings)**:
   - State the experiment explicitly as equal-depth, iid observed Walsh rows under specified support and sign laws; explicitly state that removing a per-task total defines a restricted statistical experiment and that arbitrary unknown scales alone do not prove minimax optimality of that restriction.
   - Clarify the limit order is weak signal first ($b \downarrow 0$), budget second ($B \to \infty$), writing $\sqrt{2B}$ and $\sqrt{2B/3}$ as optima of the leading coefficients subject to the actual integer grid.
   - Note that the balanced orthogonal fixed-column counterexample (§2.4) belongs in the main text alongside Theorems 1–1B.
   - Explicitly warn that biased polarities ($\tau \ne 0$), growing dictionaries ($D \to \infty$), or simultaneous $b = b_B$ require rechecking leading terms and rates, and that the fixed-budget remainder $O_B(b^6)$ does not justify claiming a transition at a specific finite $b\sqrt{B}$.

2. **Section 3 (Theorem 1C tightenings)**:
   - Insert **"averaged over random designs"** explicitly in the **Theorem 1C** statement itself, with a forward pointer to **Appendix A** explaining that conditioning on a typical realized design can reverse the fixed-$r$ depth recommendation even under the stipulated iid design law.
   - Keep the qualification that $(D-1)/D$ is sharp *given only common pairwise overlap* (which matters for the Walsh family).
   - State explicitly that finite-budget MAP optimality and a CVaR optimum do not follow from the asymptotic pair-affinity / MAP exponent alone.

3. **Section 4 (Lemma 4 tightenings + Exact Rational Verification Table)**:
   - Clarify that the criterion is the squared alternative mean at the true column divided by its null variance, excluding competition among false columns (maximizing it need not maximize support recovery or improve a tail decision).
   - Add a compact subsection **4.4. Exact finite-depth rational verification** giving the exact rational-arithmetic winning depths on $\{2, 4, 8, 16, 32\}$:
     - Standard normal ($\kappa = 3$): $B = 64 \to 8$, $B = 128 \to 8$, $B = 256 \to 16$.
     - Standardized Laplace ($\kappa = 6$): $B = 64 \to 4$, $B = 128 \to 8$, $B = 256 \to 8$ (explicitly noting that at $B = 128$, $r=4$ scores $0.678191$ vs $r=8$ scoring $0.678920$, too close to make a noisy empirical argmax a pass condition).
     - State the exact verification contract: expand $R = (U - V^2/r)/(r-1)$ through degree 4 via bivariate exact rational moment convolution of $(W^2, W)$ through raw degree 8, retaining all grid values and cross-checking (11)–(14); note this verifies the finite criterion deterministically without testing field transfer or misspecified Gamma robustness.

4. **Section 5 (Proposition 1 + Non-Gaussian + Decision Boundaries)**:
   - In §5.1–§5.4, call $c_t$ a **persistent limiting intercept shift** (since the site limit $m \to \infty$ is taken first, then $t \downarrow 0$), and explicitly add the **Finite-sample expected-bias uniform-integrability proof** in the Gamma model:
     - Put $Q_i = R_i e^{\sqrt{t} Z_i}$. For the flat empirical root $c_m^0$, taking logs and levels of (16) and averaging gives $\overline{\log Q} \le c_m^0 \le ta + \log \bar Q$ (justify both steps rigorously via Jensen on $\overline{\log(w_i/a)} \le \log(\bar w/a) = 0$ and $w_i \le a Q_i e^{-c_m^0 + ta}$). Finite second moments of $Q$ and $\log Q$ give uniform integrability of $c_m^0$.
     - The penalized root $c_m$ lies between $c_m^0$ and $c_p = \alpha_p - \alpha_0$, hence is uniformly integrable.
     - For the one-step skew update: prove $J_m^{-1} \le t + 1/\sum_{i=1}^m w_i$ (using $1/(1+tw_i) \ge 1/(1+t\sum_j w_j)$); at the fitted root $c_m$, monotonicity gives $\sum_i w_i(c_m) \ge \min(ma, \sum_i w_i(c_p))$; for fixed integer $\ell > 1/a$ and $m \ge \ell$, AM–GM yields $(\sum_{i=1}^m w_i(c_p))^{-1} \le \ell^{-1} \prod_{i=1}^\ell w_i(c_p)^{-1/\ell}$, which is integrable by (16) near zero ($W(x) \ge \min(x/e, 1)$ and $E[R_i^{-1/\ell}] < \infty$ for $\ell > 1/a$) and independence. Combined with the uniform bound $t/2$ on the first term and $1/(2J_m)$ on the second term, both terms of the skew update are dominated by a fixed integrable random variable for $m \ge \ell$, yielding convergence in mean ($E[c_m] \to c_t$, $E[\Delta_m] \to \Delta_t$).
   - Note explicitly that the signed cubic update cancels two orders locally and does not establish an exact posterior mean, improved rankings, or an all-$t$ sign for the residual in a fitted correlated GP.
   - In §5.5 (Non-Gaussian extension): carry $R > 0$, $ER = 1$, $ER^3 < \infty$, and independence explicitly into the sample-variance specialization; note that a finite sixth raw moment and an atomless replicate law suffice after standardization; emphasize that a non-Gaussian law can still have $\kappa = 3$ with a different second-order coefficient.
   - In §5.6 (Decisions): at $\alpha = 0$ keep the infimum or qualify threshold attainment for losses unbounded below; add the **two-world moment-only minimax regret theorem**: any randomized moment-only rule selecting B with probability $p \in [0, 1]$ incurs worst-case regret at least $\max\{(99.9 + \sqrt{19} - 101)p,\, 0.1(1-p)\} = \max\{3.2588989435\,p,\, 0.1(1-p)\} \ge 0.09702283$ (attained at $p = 0.1 / 3.3588989435 \approx 0.02977166$), directly pricing the missing tail information.

5. **Section 6 (Theorem 2 & Proposition 2 tightenings)**:
   - In §6.1 (Theorem 2):
     - Add the equal-prior sign decision error lower bound $P_{\mathrm{err}} \ge (1 - \sqrt{1 - c^2})/2$ (from $\mathrm{TV} \le \sqrt{1 - c^2}$ via Cauchy–Schwarz, where $c = (\cosh b)^{-N q_{\mathrm{obs}}/2}$), explicitly distinguishing it from the exact balanced two-site variance comparison error $F_{k,k}(e^{-2b})$ with $k$ residual degrees of freedom per side.
     - Generalize the rank-one projection remark to a larger orthonormal dictionary with active set $S$ ($|S| = q_{\mathrm{pair}}$): for any independent nonzero frozen direction $v \ne 0$, the exact oracle residual is $b^2(q_{\mathrm{pair}} - \|v_S\|^2 / \|v\|^2) \ge (q_{\mathrm{pair}} - 1)b^2$.
   - In §6.2 (Proposition 2):
     - Explicitly impose **no sharing of online target histories across deployments** on BOTH transfer and direct competitors (noting that with sharing, a direct policy can learn the common support over time and $H D_K(C_H)$ need not price its best performance).
     - Add the explicit frontier asymmetry inequality $D_K(C) \le R_{\mathrm{race}}(C)$ for any feasible race: a genuine population loss to a feasible race at $B_t$ suffices to rule out strict transfer advantage at every horizon, whereas a win against that race alone cannot certify beating the infimum $D_K(C)$.
     - Note that if transfer optimizes over rules including "ignore archive," its online regret cannot exceed the online-only optimum, whereas a fixed fitted policy can lose.

6. **NEW Section 7: Theorem 3 — Constructive Two-Sided Acquisition Crossover and Matched Zero-Value Falsifier** (numbered cleanly as Section 7, shifting Prior-Art Matrix to Section 8 and adding Appendix A):
   Write a complete, rigorous, self-contained proof covering EVERY detail in `Paper4_R7_Ruling.md` §§9–11:
   - **Setup**: $K = D = 128$ prespecified disjoint Walsh pairs in $d = 256$; uniform archive support $J$; Theorem 1C archive with $b = 0.4, M = 48, B_s = 256, r_s = 8, n = 32, A_{\mathrm{off}} = 12,288$, arbitrary positive per-task scales, independent fair task signs; target budget $B_t = 32$ independent raw draws; both competitors know the model and receive no other deployments' target feedback. Equal-size partitions $g, h$ into $L$ groups; distinct menu rows $x_k \in \{-1, 1\}^{256}$ constructed with $\chi_j(x_k) = 1 - 2\mathbf{1}\{g(j) = h(k)\}$ by choosing the first bit of each pair freely (making all $K$ rows distinct) and setting the second bit to realize the required product. Target inherits $J$ with probability $\rho$ and otherwise redraws $J'$ uniformly (including possible coincidence), draws a fresh fair sign $\sigma \in \{-1, +1\}$, and returns $Y \sim N(0, \exp[\sigma b \chi_{J'}(x)])$. Exact CVaR gap $\Delta = \frac{\phi(\Phi^{-1}(0.95))}{0.05}(e^{b/2} - e^{-b/2})$.
   - **Fixed archive transfer policy & exact risk**: Decode one archive pair by scale-invariant MAP; sample 16 times in its predicted group and 16 times in a uniformly chosen distinct group; pick the smaller unbiased sample variance. Prove the exact normalized risk formula:
     $$\frac{R_A}{\Delta} = e + \left(\frac{1}{2} - e\right)\frac{L-2}{L-1}\left[\rho P_g + (1-\rho)\left(1 - \frac{1}{L}\right)\right], \qquad e = F_{15,15}(e^{-0.8}) \approx 0.066248523,$$
     covering all 3 cases (first group right, first wrong & second right, neither right).
   - **Two-sided strict crossing at $L = 128, \rho = 1$**:
     - Archive bound: $T = 112$, $K_T A_0^n \approx 0.366903166$, $P_g \le P_e \le 127 (0.366903166)^{48} < 1.60 \times 10^{-19}$, hence $R_A / \Delta \le 0.066249$.
     - **$H = 1$ (direct strictly dominates ANY archive rule)**: Even revealing $J'$ leaves a fresh fair polarity decision with adaptive raw affinity $c = \operatorname{sech}(0.4)^{16}$; by Theorem 2's equal-prior bound, every archive-assisted rule limited to 32 raw target calls satisfies $R_{\mathrm{any}} / \Delta \ge (1 - \sqrt{1 - \operatorname{sech}(0.4)^{32}})/2 > 0.021078$ (`0.02107849`). Meanwhile direct with $C_1 = 12,320$ calls allocates $96$ draws per action and picks the smallest sample variance: under $\sigma = +1$ (1 good, 127 bad) union bound gives $\le 127 F_{95,95}(e^{-0.8})$; under $\sigma = -1$ (1 bad, 127 good) error requires the bad action to beat a fixed good action, probability $\le F_{95,95}(e^{-0.8})$; averaging over fair $\sigma$ gives $\le 64 F_{95,95}(e^{-0.8}) = 0.00396050 < 0.021078$.
     - **Repeat deployments — menu-only direct lower bound**: Condition on $\sigma = +1$ (precisely one good group); couple any adaptive menu-only direct rule to an all-high-variance simulator until it visits the hidden good group; on the null path at most $C$ queries plus 1 final guess can hit the uniform hidden group, yielding $D_K(C)/\Delta \ge \frac{1}{2}[1 - (C+1)/L]_+$. At $H = 256$ ($C = 80$): $0.18359375 > 0.066249$. At $H = 156$ ($C = 110$): $0.06640625 > 0.066249$. Hence $2 \le H^\star_{\mathrm{menu}}(m_\le) \le 156$.
     - **Repeat deployments — unrestricted cube probes**: Prove step-by-step via Gaussian maximum entropy + Hoeffding's lemma on $Z = b\chi_{J'}(x) \in \{-b, b\}$ that $I(J'; Y \mid \text{history}, x) \le \frac{1}{2}(\log E e^Z - EZ) \le b^2/4$, chain rule ($I(J'; X_t \mid H_{t-1}) = 0$), and Fano's inequality that $D_K^{\mathrm{cube}}(C)/\Delta \ge \frac{1}{2}[1 - (C b^2/4 + \log 2)/\log K]_+$. At $H = 256$ ($C = 80$): $0.09881256 > 0.066249$; at $H = 220$ ($C = 87$): $0.06995866 > 0.066249$. For the upper bracket, on iid uniform cube probes with full signed-support MAP decoding and $u = \operatorname{sech}(0.4)^{1/2}$, prove $D_K^{\mathrm{cube}}(C)/\Delta \le u^C + 254[(1+u)/2]^C$; at $H = 26$ ($C = 504$), this is $\le 0.015160 < 0.021078$ (genie lower bound), establishing $27 \le H^\star_{\mathrm{cube}} \le 220$. Note caveats (shared random shocks across probes, online learning across clients, and target side information would require new bounds).
     - **Inheritance thresholds, delayed-access pricing, and cheaper archive witness**: Write $R_A(\rho)/\Delta = a_0 - s\rho$ with $a_0 = 0.4932226332$ and $s = (1/2 - e)(126/127)(127/128 - P_g)$; beats normalized direct risk $d$ iff $\rho > (a_0 - d)/s$, giving sufficient thresholds $\rho \ge 0.726$ (menu-only) and $\rho \ge 0.924$ (unrestricted cube) at $H = 256$. Delayed access illustration: at $p A_{\mathrm{off}} = \Delta$, one use cannot repay the price (random choice costs $0.5\Delta$), while $H = 4$ uses yield net value $\ge 0.21938\Delta$ from the $C = 32$ menu bound ($0.37109375$). Cheaper witness: $M = 12$ already gives $R_A/\Delta \le 0.066574 < 0.067005$ at $H = 64$ ($C = 80$).
     - **Matched $L = 2$ zero-value falsifier**: With the exact same $K = 128, B_t = 32, M = 48, B_s = 256, b = 0.4$ and ANY $\rho \in [0, 1]$, the two groups have opposite signs for every pair, so the fresh fair polarity $\sigma$ absorbs the group orientation; conditional on any archive the complete target menu response law is unchanged; a direct rule can simulate an independent archive as internal randomization, so its optimum at $B_t$ is at least as good as any archive-assisted rule at EVERY horizon $H$ and EVERY $\rho$.

7. **Section 8 (Expanded Prior-Art Differentiation Matrix)**:
   Keep all 14 existing rows and add ALL precedents mandated in `Paper4_R7_Ruling.md` §14 (preserving exact URLs from `Paper4_R7_Ruling.md` §14):
   - Rows 1–3: add **Lee & Nelder (1996, JRSS-B)** and **Ning, Hui & Welsh (2023, Statistica Sinica)**; position the fixed-shape Gamma log-link strict sign result and cubic remainder clearly.
   - Rows 4–6: add **Goos, Tack & Vandebroek (2001, JSPI)**, **Sun, Apley & Staum (2011, Operations Research)**, and **Li, Liu & Ying (2016, Annals of Statistics)**; explicitly note that profiling task scale coincides up to factors with the invariant likelihood for fixed polarity, whereas a sum of profile likelihoods need not equal the profile of the mixture.
   - Rows 7–8: add **Hong & Jiang (2019, APJOR)**, **Liu et al. (2022, IISE Transactions)**, and **Keslin et al. (2023, Operations Research)** on offline simulation, constrained online use, and contextual selection.
   - New **Acquisition Economics row**: add **Offline best-arm identification (2023)**, **Yang et al. (2025, biased offline data)**, **Active anomaly detection (2014)**, and **Expected Net Benefit of Sampling (ENBS, 2020)**; explicitly contrast coupling common-support recovery to a fresh polarity and a priced deployment frontier where a fixed policy's gain can be negative (distinct from optimally used value of information).

8. **Appendix A: Conditional-Design Fixed-Signal Rate Corollary**:
   Write the complete, rigorous proof of $\lim_{n\to\infty} \frac{-\log P_e(X)}{Mnr} = \frac{r-1}{4r}\log\cosh b$ a.s. (fixed $b > 0$, fixed integer $r \ge 2$, fixed $M, D$, nested iid design sequences, for either known-scale or scale-invariant experiment), verifying both lower bound ($n/2 + o(n)$ mismatches per task, symmetric mismatch orientations giving $E_Q L = o(n)$ and $\operatorname{Var}_Q(L) = O(n)$, hence $E_Q|L| = o(n)$) and upper bound (normalized fixed-sign log product affinity $-\frac{a}{n}\sum_i \log\cosh\!\left(\frac{z+b(\epsilon' w_i - \epsilon v_i)}{2}\right)$ converging uniformly on $[-2b-1, 2b+1]$ to the even strictly concave limit $-\frac{a}{2}\log\cosh(z/2) - \frac{a}{4}\log\cosh(z/2+b) - \frac{a}{4}\log\cosh(z/2-b)$ maximized at $z=0$ with value $-(a/2)\log\cosh b$, plus $O(\sqrt{T})$ and finite mixture/union costs $= o(n)$ in log units). State the editorial consequence: at fixed $r$ this increases with depth, isolating the role of rare poor designs in the design-averaged rate; gives no optimizer for growing $r$; buyer's actual design control must be stated.

---

### B. `src/metaprior_mmlib/theory_ext.py` & `tests/test_theory_proofs.py`
Add clean, well-documented, deterministic verification functions to `src/metaprior_mmlib/theory_ext.py` (keeping all existing public functions and signatures 100% intact):
1. `exact_rational_sample_variance_moments(raw_moments: Sequence[Fraction], r: int) -> tuple[Fraction, Fraction]`:
   - Exact bivariate polynomial moment convolution of $(W^2, W)$ through raw degree 8 using exponentiation by squaring for $r \ge 2$ iid standardized replicates (`raw_moments[0..8]`, checking $m_0=1, m_1=0, m_2=1, m_4>1$).
   - Expands $R = (U - V^2/r)/(r-1)$ through degree 4 in exact `Fraction` arithmetic and returns `(V, gamma_R)` (asserting $E[R] = 1$ and $V = (\kappa - 1 + 2/(r-1))/r$).
2. `exact_rational_lemma4_table(budgets=(64, 128, 256), depths=(2, 4, 8, 16, 32)) -> dict`:
   - Computes exact `Fraction` and `float` normalized Lemma 4 scores $\mathcal S$ for standard normal (`1,0,1,0,3,0,15,0,105`) and standardized Laplace (`1,0,1,0,6,0,90,0,2520`) across all `(B, r)` pairs where $r \mid B$, recording exact winning depths (`Gaussian: 8, 8, 16`; `Laplace: 4, 8, 8`), all exact rational grid values, and cross-checking against `moment_score_snr(...)`.
3. `two_world_minimax_regret() -> dict[str, float]`:
   - Computes exact worst-case regrets for the two oracle-moment worlds in §5.6 (`regret_if_B = 99.9 + sqrt(19) - 101`, `regret_if_A = 0.1`, minimax optimal probability `p_star`, minimax regret `>= 0.09702283`).
4. `theorem3_acquisition_bounds(K=128, D=128, L=128, b=0.4, M=48, B_s=256, r_s=8, B_t=32, rho=1.0, H=256) -> dict[str, float]`:
   - Computes ALL exact analytical Theorem 3 quantities: `A_off`, `n`, `a`, `T`, `A0`, `KT`, `per_task`, `Pe_ub`, `e` ($F_{15,15}(e^{-2b})$), `cvar_gap_delta`, `a0`, `s_lb`, `s_ub`, `R_A_lb`, `R_A_ub`, `genie_lb`, `direct_h1_ub` (when $H=1$ or always computed for $H=1$ reference), `C_H`, `menu_lb`, `cube_fano_lb`, `cube_map_ub`, `rho_sufficient_menu`, `rho_sufficient_cube`, `delayed_menu_lb_Bt`, `delayed_4use_net_lb` (at $p A_{\mathrm{off}} = \Delta$).
   - Also validate inputs cleanly (`L >= 2`, `K % L == 0`, `0 <= rho <= 1`, `B_s % r_s == 0`, `B_t >= 2` even, etc.).
5. Add comprehensive deterministic tests in `tests/test_theory_proofs.py` covering:
   - Exact rational Lemma 4 table (exact `Fraction` values, winning depths `8,8,16` and `4,8,8`, Laplace $B=128$ `0.678191` vs `0.678920`, exact match against `moment_score_snr`).
   - All Theorem 3 numbers (`T=112`, `KT*A0^n`, `Pe_ub < 1.60e-19`, `R_A_ub <= 0.066249`, `genie_lb > 0.021078`, `direct_h1_ub == 0.00396050`, `menu_lb` at $H=256$ `0.18359375` & $H=156$ `0.06640625`, `cube_fano_lb` at $H=256$ `0.09881256` & $H=220$ `0.06995866`, `cube_map_ub` at $H=26$ `<= 0.015160`, `a0 == 0.4932226332`, `rho_sufficient_menu <= 0.726`, `rho_sufficient_cube <= 0.924`, delayed 4-use net `>= 0.21938`, $M=12$ `R_A_ub < 0.067005`, and $L=2$ exact zero-value `R_A == a0 == e`).
   - Exact conditional-design fixed-sign empirical convergence check verifying the Appendix A limit $\frac{r-1}{4r}\log\cosh b$ and checking it strictly increases in $r$ at fixed $b$.
   - Proposition 1 uniform-integrability bounds check ($\overline{\log Q} \le c_m^0 \le ta + \log\bar Q$ and $J_m^{-1} \le t + 1/\sum w_i$) on finite Gamma samples.
   - Theorem 2 equal-prior sign decision lower bound $(1 - \sqrt{1-c^2})/2$ vs exact two-site $F_{k,k}(e^{-2b})$, and full-dictionary rank-one projection residual $b^2(q_{\mathrm{pair}} - \|v_S\|^2/\|v\|^2)$.
   - Two-world moment-only minimax regret check (`0.09702283`).

## 4. Mandatory Verification Before Returning
Run ALL of the following and report exact outputs:
1. `pytest -p no:cacheprovider -q tests/test_theory_proofs.py` and full `pytest -p no:cacheprovider -q tests/` (must be 100% PASS).
2. Verify BOTH frozen digests are 100% byte-identical:
   - `metaprior_var.shards.source_digest() == "320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972"`
   - `metaprior_mmlib.dev_gate.producer_digest() == "92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce"`
3. Print `git status --short`, exact line count of `docs/theory_proofs_v1.md`, and exact collected test count of `tests/test_theory_proofs.py` and full `tests/`.
