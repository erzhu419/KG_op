# Paper 4 — 1-Page Go/No-Go Decision Brief (`IDEA_SEED` Sign-Off)

> **Working Title (Proposed Pivot)**: ***When Can Simulation Experiments Share a Variance Surface? Structural Transfer under Limited Replication***  
> **Branch / Isolation**: `paper4/four-meta-priors` (`MetaPrior_FourPillars/`, 0% code/simulator/data/theorem overlap with Paper 1 `SC-OLH-KG`, Paper 2 `Bidirectional_Meta_Pruner`, or Paper 3).

---

## 1. Verdict Summary: Clean-Slate Restart + Strategic Pivot

| Option | Verdict | Reason |
|---|---|---|
| **Continue Nov 22 `v2_or`** | **KILL** | High overlap with Paper 1 (12D $\psi$, simulators, 3-slot cascade) + wrong battlefield (cold 12D GP already works at $N=68$). |
| **Route A (Generic "4-Pillar" BO Flagship)** | **KILL** | Missing competitor uncovered: **`SKIM-FA` (Agrawal & Broderick, JMLR 2023)** already derives sparse orthogonal functional ANOVA + $O(d)$ pairwise kernel, alongside `OAK` (ICML'22), `Boukouvalas` (2010), `Wang & Chen` (WSC'16), and `Schmidli` (2014). Bundling all 4 risks an instant "assembly of known methods" rejection. |
| **Route C + Restricted Route A Covariance (Recommended)** | **GO (Phase-0 Falsification First)** | Sharp, genuinely original problem: **separating *structural (support-only) variance transfer* from *signed-effect variance transfer* under limited replications ($r \in \{2,4\}$)**, backed by 3 non-trivial theorems + an exact $\sqrt{2B}$ replication-allocation design law. |

## 2. How Your Original "Four Meta-Priors" Evolve (Honest Reframing)
1. **P1 (Low-Order ANOVA) + P2 ($L^2(\nu)$ Orthogonality)** $\longrightarrow$ **Fused** into a single clean rank-$R$ factorized OAK covariance ($O(Rd)$) on the final coordinates.
2. **P3 (Cross-Task Invariant Sparsity)** $\longrightarrow$ **Upgraded to the Paper's Core Scientific Discovery**: splitting transfer into **3 states per block** (`Cold` / `Structure-Only` / `Signed Transfer`) across Mains & Interactions (9-mask exact Gamma-Laplace EB + Theorem 3 protected Gamma-risk aggregation — completely replacing the Nov 22 binary release switch).
3. **P4 (Low-Frequency Spectral Smoothness)** $\longrightarrow$ **Scoped Honestly** as an optional domain-specific prior for ordered time/graph inputs (disabled on unordered inputs; audited via 4-way Raw / DCT-flat / DCT-decay / DCT-permuted control).
4. **Dropped Early (Preventing R1 Rejection)**: Compulsory shared mean–variance structure & unprovable $L^2$-residual pointwise certification.

## 3. Core Theoretical Spine (3 Deep Theorems + Exact OR Allocation Law)
1. **Theorem 1 (Information Threshold for Structural vs. Signed Variance Transfer)**: Under Gamma contrast likelihoods ($S_i^2 \sim \mathrm{Gamma}(a_i, a_i e^{-g_i})$), minimax support recovery error is governed by $J = \sum_s \min\{n_s t_s, \tau_s^2 n_s t_s + n_s(n_s-1) t_s^2\}$:
   - Signed effects scale as **$M n a b^2$**;
   - **Shared support with unknown/random signs scales as $M n(n-1) a^2 b^4$** (strictly **zero** at $n=1$ site!).
   - **Neon OR Allocation Corollary**: At fixed per-task simulation budget $B = n r$, signed transfer favors deep $r$, whereas unknown-sign structural discovery uniquely maximizes at **$r^\star(B) = (-1 + \sqrt{1 + 8B})/2 \approx \sqrt{2B}$** and **$n^\star(B) \approx \sqrt{B/2}$**!
2. **Theorem 2 (Unavoidable Price of Negative-Transfer Protection)**: Even with known support and adaptive target design, $R_+ + R_- \ge 2b(\cosh b)^{-Nq/2}$ (immediately exposing impossible universal harm claims and giving an exact F-distribution oracle benchmark $F_{k,k}(e^{-2b})$).
3. **Theorem 3 (Protected Gamma-Risk Exponential Aggregation)**: Exact conditional Gamma KL divergence oracle inequality via Gamma MGF concavity holding even under **100% adversarial archives**.

## 4. Phase-0 Falsification Pilot (Low-Cost Cluster Check Before Full Build)
Before building any large operational simulator or manuscript:
1. **Day-1 Sign-Reversal & Partial-Transfer Test** ($d=150$, pure interaction $\phi=z_1z_2$, $b \in \{0.05, 0.40\}$, hidden sign + partial main-signed/pair-flipped shift + support shift) on `node001–node006`.
2. **Lethal Cheap Controls**: Signed 1-slope & 2-slope Gamma recalibration ($g = \alpha + \beta_M u_M + \beta_I u_I$, allowing $\beta < 0$), likelihood-matched `SKIM-FA` / `OAK`, pooled constant variance, global warm/cold mix, `hetGP`/`DSP`, and equal-budget splits ($16\times 2$ vs $8\times 4$, $28\times 2$ vs $14\times 4$).
3. **Decision Rule**:
   - **GO (Full Algorithm + Theory Paper)** if 9-mask Gamma-Laplace / protected aggregation beats signed 2-slope & global controls materially on partial shifts + an independent new operational simulator.
   - **PIVOT (Theory + Experimental-Design Paper)** if signed 2-slope ties on prediction while Theorems 1–3 + the $\sqrt{2B}$ replication-allocation law hold sharply — submit a razor-sharp theory + simulation-design paper to *Technometrics* / *Operations Research* without marketing an unnecessary complex algorithm!

## 5. Decision Needed From You (1-Line Sign-Off)
1. **Approve Pivot & Launch Phase-0?** (Yes → immediately update `ROADMAP.md`, dispatch Codex `gpt-6.3-astra @ ultra` to build Phase-0 clean prototype + unit/quadrature tests, run post-build `read-only` audit, and execute Phase-0 on `node001–node006`).
2. **Target Venue Preference** (optional):
   - **(A) *Operations Research* (Recommended if we include the $\sqrt{2B}$ replication-allocation + one brand-new non-Paper-1 operational decision problem)**;
   - **(B) *Technometrics* / *JMLR*** (pure statistical theory + high-D heteroscedastic variance transfer methodology).
