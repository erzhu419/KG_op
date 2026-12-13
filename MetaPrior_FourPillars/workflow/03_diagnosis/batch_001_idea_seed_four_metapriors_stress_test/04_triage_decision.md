# Round 1 Neon Triage Decision (`batch_001_idea_seed_four_metapriors_stress_test`)

- **Web Reviewer**: ChatGPT Web `6.3 Astra Pro` (`max`, 1078.2 s, `model_downgrade_suspected: false`, `actual_model: 6.3 Astra Pro`).
- **Artifacts Ingested**: `03_web_diagnosis.md` (26.8 KB) + `attachments/Paper4_Ruling.md` (30.5 KB, SHA256 `dd29efe4...`).
- **Overall Neon Triage Verdict**: **ACCEPT PIVOT (`strategic_fork` -> pause once for User Go/No-Go sign-off before Phase-0 coding)**.

## 1. Independent Mathematical Verification (Neon Local Checks)
Every quantitative claim in `6.3 Astra Pro`'s ruling was independently verified via Python (`scipy.special.polygamma`, `scipy.stats.f`):
- Exact trigamma variances: $\psi_1(1/2) = \pi^2/2 = 4.934802$ ($r=2$), $\psi_1(3/2) = \pi^2/2 - 4 = 0.934802$ ($r=4$). Confirms our earlier `1.64` endpoint and double-division by $r-1$ were genuine P0 bugs caught before coding.
- Theorem 1 numerical warning ($M=24, n=16, r=2, b=0.1, P=\binom{150}{2}=11{,}175$): $\rho = 0.997507$, $t_s \le 0.004985$, $J \le 0.1432 \implies$ minimax support error $\ge 0.9103$ (`> 91%`). **VERIFIED.**
- Theorem 2 adversarial deterioration floor ($b=0.05$, clean target $R_+ \le 0.75b$): minimum adversarial $R_-/b = 1.2104$ ($16\times 2$), $1.1716$ ($16\times 4$), $1.1812$ ($28\times 2$), $1.1148$ ($28\times 4$). **VERIFIED** — proves our draft `<= 0.05` SD universal harm criterion was mathematically impossible at $b=0.05$.
- Exact balanced contrast sign error $F_{k,k}(e^{-2b})$ with $k = N(r-1)/2$: $0.44549$ at $(16,2,0.05)$ and $0.13941$ at $(16,2,0.40)$. **VERIFIED.**
- Isotropic radial GP floor at $d=150, q=2, N=28$: $1 - 28/11175 = 0.997494$. **VERIFIED.**
- **Neon Added Operational Corollary (Bridging to *Operations Research*)**: Maximizing Theorem 1's weak-signal unknown-sign per-task information $n(n-1)a^2 = \frac{B(B-r)(r-1)^2}{4r^2}$ over $r \in [2, B]$ at fixed per-task simulation budget $B = n r$ yields an **exact closed-form square-root allocation law**:
  $$r^\star(B) = \frac{-1 + \sqrt{1 + 8B}}{2} \approx \sqrt{2B}, \qquad n^\star(B) = \frac{B}{r^\star(B)} \approx \sqrt{\frac{B}{2}},$$
  collapsing to **zero** at both $r=1$ (no within-site contrast) and $n=1$ (no within-task pair correlation), in stark contrast to signed transfer where $n a = \frac{B(r-1)}{2r}$ is monotonically increasing in $r$. This creates a crisp *Operations Research* simulation-experiment-design contribution on top of the *Technometrics* / *JMLR* statistical core!

## 2. Disposition of All 9 P0s (`P0-01` .. `P0-09`) — ALL ACCEPTED
- **P0-01 (KILL Nov 22 `v2_or` continuation & KILL 4-pillar flagship; PIVOT to Clean-Slate Route C + Restricted Route A Covariance)**: ACCEPTED. Prior-art audit uncovered `SKIM-FA` (Agrawal & Broderick, JMLR 2023) + `OAK` (Lu et al., ICML 2022) + `Boukouvalas` (2010) + `Wang & Chen` (WSC 2016) + `Schmidli` (Biometrics 2014). Bundling the 4 priors as a generic BO paper would be killed as an assembly of known methods. Pivoting to **"When Can Simulation Experiments Share a Variance Surface? Structural Transfer under Limited Replication"** isolates a genuinely original distinction: **Support-Only vs. Signed-Effect vs. Cold transfer**.
- **P0-02 (Exact Gamma likelihood + corrected log-variance/trigamma)**: ACCEPTED. Primary likelihood: $S_i^2 \mid g_i \sim \mathrm{Gamma}(a_i, a_i e^{-g_i})$ with Laplace posterior approximation (validated against quadrature/MCMC on a small panel), plus exact joint-likelihood challenger and moment-matched corrected log-variance control.
- **P0-03 (Add `SKIM-FA` + Signed 1-slope / 2-slope Gamma recalibration controls)**: ACCEPTED. Signed recalibration $g(x) = \alpha + \beta_M u_M(x) + \beta_I u_I(x)$ (allowing negative $\beta$) is our sharpest Phase-0 kill test.
- **P0-04 (Final-coordinate product reference measure & rank-$R$ factorized OAK interactions)**: ACCEPTED. Fixes the DCT dependence flaw; starts at $R=1$ with separate interaction loadings (no hard heredity).
- **P0-05 (3×3 Blockwise Borrowing Lattice replacing threshold release switch)**: ACCEPTED. Two blocks (Mains, Interactions) × 3 states (`Cold`, `Structure-Only`, `Signed Transfer`) = 9 masks; keep exact EB evidence weights and Theorem 3 protected Gamma-risk exponential aggregation cleanly separated (never multiplied).
- **P0-06 (Explicit source depth $n_s$, replications $r_s$, equal-budget $16\times 2$ vs $8\times 4$ / $r^\star(B)$ budget splits)**: ACCEPTED.
- **P0-07 (Replace universal negative-transfer dominance with Theorems 1, 2, 3)**: ACCEPTED.
- **P0-08 (Kill residual-energy pointwise certification & unsupported Gaussian VaR guarantees)**: ACCEPTED.
- **P0-09 (Run Day-1 Sign-Reversal + Partial-Transfer + Equal-Budget Allocation Pilot FIRST before heavy operational simulators)**: ACCEPTED.

## 3. Strategic Fork Gate
Because this pivot substantively reframes the project from *"Rescuing the 4 Meta-Priors flagship"* to ***"When Can Simulation Experiments Share a Variance Surface? Structural Transfer under Limited Replication"*** (recasting the 4 original priors as candidate mechanisms inside a variance-first statistical/OR paper targeting *Technometrics* / *JMLR* / *Operations Research*), Neon pauses ONCE per `IDEA_SEED` Step 4 & `strategic_fork` discipline to obtain user Go/No-Go sign-off before dispatching Codex `gpt-6.3-astra @ ultra` to build Phase-0!
