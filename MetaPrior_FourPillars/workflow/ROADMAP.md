# Paper 4: *When Can Simulation Experiments Share a Variance Surface? Structural Transfer under Limited Replication* — Research ROADMAP

> **Target Venue**: ***Operations Research*** (approved by PI on 2026-12-13; anchors Theorems 1–3 + the exact $\sqrt{2B}$ simulation replication-allocation design law + an independent operational decision study after Phase-0 falsification).  
> **Workspace**: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars`  
> **Git Isolation**: Dedicated branch `paper4/four-meta-priors` (branched cleanly from `main`, **ZERO edits or imports** from Paper 1 `SC-OLH-KG/`, Paper 2 `Bidirectional_Meta_Pruner/`, or Paper 3 `Paper3_Research_Program/`).  
> **Cluster Policy (`AGENTS.md`)**: Local WSL strictly for editing, deterministic unit/quadrature tests, and compact summaries; ALL multi-block / multi-seed experiments run on remote `scheduleurm` (`node001–node006`, `vram=0`, `OMP/MKL/OpenBLAS_NUM_THREADS=1`).  
> **Orchestration**: Adaptive Neon-Hub (`Neon` Harness + `Codex gpt-6.3-astra @ ultra` coder/auditor + ChatGPT Web `6.3 Astra Pro` max analyst; **ZERO `/swarm` workers**).  
> **Web Alias**: `MetaPrior-FourPillars-code-gpt` (ChatGPT Web `6.3 Astra Pro` max).

---

## 1. Approved Research Question & Complete Isolation From Papers 1–3

**Core Question**: *Given a fixed budget of historical and target simulation replications, when can simulation experiments share a variance surface $g(x) = \log \operatorname{Var}(Y \mid x)$, when can we trust its direction versus only its structural support, how should replications versus design sites be allocated, and what is the unavoidable price of protecting against misleading historical evidence?*

**Strict Editorial & Code Isolation**:
- **Paper 1 (`SC-OLH-KG`)**: **0% overlap.** Paper 4 excludes Paper 1's 12D $\psi(x)$, simulator families (`Inventory`, `Queueing`, `OPSD`, `Traffic`), historical data, 3-slot verification cascade, EC-KG, proofs, and code.
- **Paper 2 (`Bidirectional_Meta_Pruner`)** & **Paper 3 (`Paper3_Research_Program`)**: **0% overlap.**

**How the Original Four Meta-Priors Map Into the Approved Architecture**:
1. **P1 (Low-Order ANOVA) + P2 ($L^2(\nu)$ Orthogonality)** $\rightarrow$ Fused into a single centered rank-$R$ factorized OAK covariance ($O(Rd)$ per entry) on the final coordinates (with explicit product reference measure $\nu = \bigotimes_j \nu_j$, unit integrated diagonal per $q_j$, separate interaction loadings, no hard heredity, and explicit warning against assuming DCT preserves independence on uniform cubes).
2. **P3 (Cross-Task Sparsity / Transfer)** $\rightarrow$ Core discovery: **3×3 Blockwise Borrowing Lattice** over Mains & Interactions (`Cold` / `Structure-Only` / `Signed Transfer` = 9 joint masks) under **exact Gamma sample-variance likelihood** ($S_i^2 \mid g_i \sim \mathrm{Gamma}(a_i, a_i e^{-g_i})$) + **Theorem 3 Protected Gamma-Risk Exponential Aggregation** (cleanly separated from exact Laplace EB evidence weights; ZERO threshold release switches!).
3. **P4 (Spectral Low-Frequency)** $\rightarrow$ Scoped strictly as an optional domain-specific prior on physically ordered time/graph inputs (fixed spectral ratios $\lambda_j \propto (1+\omega_j^2)^{-s}$ or constrained residual scales; disabled on unordered inputs; identified via 4-way equal-trace control: `Raw OAK`, `DCT-flat`, `DCT-decay`, `DCT-permuted-decay`).
4. **Explicitly Pruned / Archived Negative Results (NEVER Re-Introduce)**:
   - Nov 22 `v2_or` 12D $\psi \to$ 52D collinear poly $\to$ unregularized PCA whitening ($316\times$ noise blowup) $\to$ $M=6$ hard pruning $\to$ `obs_var` release switch;
   - Compulsory shared mean–variance structure;
   - Unprovable $L^2$-residual pointwise chance-constraint certification and unsupported Gaussian tail/VaR claims on skewed heavy-traffic simulators;
   - Impossible universal harm bounds (`<= 0.05` SD at weak signal $b=0.05$, refuted by Theorem 2!).

---

## 2. Theoretical Spine (Targeted for *Operations Research*)
1. **Theorem 1 (Information Threshold for Structural vs. Signed Variance Transfer)**: Exact minimax upper & lower bounds $[1 - (J+\log 2)/\log P]_+ \le \inf_{\hat u}\sup_u P_u(\hat u \ne u) \le (P-1)e^{-J/128}$ with $J_s = \min\{n_s t_s,\ \tau_s^2 n_s t_s + n_s(n_s-1)t_s^2\}$ separating consistent-sign archives ($M n a b^2$) from support-only random-sign archives ($M n(n-1)a^2 b^4$, zero at $n=1$).
2. **Corollary 1B (Exact $\sqrt{2B}$ Simulation Replication-Allocation Law — OR Core Design Contribution)**: At fixed per-task budget $B = n r$, signed variance transfer favors deeper $r$, whereas unknown-sign structural discovery has a unique interior optimum at $r^\star(B) = (-1 + \sqrt{1+8B})/2 \approx \sqrt{2B}$, $n^\star(B) \approx \sqrt{B/2}$, collapsing to zero at both $r=1$ and $n=1$.
3. **Theorem 2 (Unavoidable Price of Negative-Transfer Protection)**: $R_+ + R_- \ge 2b(\cosh b)^{-Nq/2}$ even with known support & adaptive target design, paired with exact balanced contrast sign-error benchmark $F_{k,k}(e^{-2b})$.
4. **Theorem 3 (Protected Gamma-Risk Exponential Aggregation)**: Exact conditional Gamma KL oracle inequality $E\sum_i D_i(m_i) \le \min_b \{E\sum_i D_i(h_{bi}) + \log(1/\pi_b)/\eta\}$ via Gamma MGF concavity, holding even under 100% adversarial archives.

---

## 3. Active Stage: Phase-0 Falsification Pilot (Closing P0-01 .. P0-09 Before Phase-1 Operational Study)

### Phase-0 Experiments (Independent Archive-Target Blocks, `node001–node006`)
- **Exp 0.1 — Day-1 Sign-Reversal & Equal-Budget Check**: $d=150$, $\phi = z_1 z_2$, $b \in \{0.05, 0.40\}$, hidden target sign $g_\pm = \pm b\phi$, $(N,r) \in \{(16,2),(8,4),(28,2),(14,4),(16,4),(28,4)\}$. Verifies zero leakage against Theorem 2 & exact $F_{k,k}(e^{-2b})$ oracle, plus Laplace vs exact quadrature accuracy at $r=2,4$ and full-data joint-likelihood challenger!
- **Exp 0.2 — Partial-Transfer Decisive Test (vs. Lethal Cheap Controls)**:
  - `MainSigned_PairFlipped`, `MainFlipped_PairSigned`, `MainSigned_PairSupportRandomSign` (multi-component interaction support with task-specific signs so scalar $u_I(x)$ has near-zero target alignment while Structure-Only covariance retains the active subspace!), and `PartialSupportShift`.
  - Directly tests whether 9-mask Gamma-Laplace / Theorem-3 protected aggregation beats `Signed1SlopeGamma`, `Signed2SlopeGamma`, `GlobalWarmCold`, `SKIMFA_Gamma`, `LogVarGaussian_OAK`, `DSP_Het_Gamma`, `TargetOnlyOAK`, and `PooledConst`!
- **Exp 0.3 — Theorem 1 Archive Depth × Replication Allocation ($\sqrt{2B}$ Law)**:
  - Fixed per-task budget $B \in \{32, 64\}$ sweeping $(n_s, r_s) \in \{(16,2),(8,4),(4,8),(2,16),(1,32)\}$ (and $B=64$ grid) under consistent-sign vs random-sign archives to empirically confirm the interior $\sqrt{2B}$ optimum vs monotone signed curve!
- **Exp 0.4 — Pillar-4 4-Way Spectral Identifiability + Contamination Sweep ($\rho_{\mathrm{adv}} \in \{0\%, 25\%, 50\%, 100\%\}$) + Fixed-Candidate 95%-VaR Decision Check**:
  - `Raw OAK`, `DCT-flat`, `DCT-decay`, `DCT-permuted-decay` on schedules drawn from independent bounded spectral scores;
  - Contamination types separated: independent sign flips, coherent wrong tasks, wrong support, random outliers;
  - Fixed-candidate 95% VaR decision regret with identical mean model + oracle-mean diagnostic on an independent high-precision panel.

### Phase-0 Escalation Rule (Before Building Phase-1 Brand-New OR Operational System)
- **GO (Full Algorithm + Theory + OR Allocation Paper)**: 9-mask Gamma-Laplace / protected aggregation achieves statistically verified incremental gain over `Signed2SlopeGamma` and `GlobalWarmCold` on partial-transfer regimes AND stays within Theorem 3 / noninferiority harm bounds on adversarial regimes -> proceed to Phase-1 (brand-new non-Paper-1 operational simulator with replication-allocation + risk decision study).
- **PIVOT (Theory + Experimental-Design OR Paper)**: If `Signed2SlopeGamma` / matched additive regression ties on prediction while Theorems 1–3 + $\sqrt{2B}$ replication allocation hold sharply -> honestly pivot framing to an *Operations Research* Theory & Experimental-Design paper without overselling an unnecessary algorithmic layer.
