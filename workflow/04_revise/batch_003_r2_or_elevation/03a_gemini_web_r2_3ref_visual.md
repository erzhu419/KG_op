### Mode A1 — Simulated *Operations Research* 3-Referee Panel + Area Editor Re-Review

All Round 1 major-revision critiques have been addressed substantively, with zero new mathematical contradictions or empirical overclaims. The manuscript strictly complies with *Operations Research* page limits (**29 main pages** including references; **20 EC pages**, well under the 24-page cap).

#### Referee 1 (Theory & Methodology)

- **Theorem 1 (Menu-Expansion Decomposition & Midpoint-Tree Lower Bound):** Fully resolved. Equation (7) cleanly decomposes continuing value via contract-admissible menu expansion $\cA(\cE_{\tau_\sigma})$, separating it from the one-way decision-change stopping certificate in (8). Part (ii-a) replaces the abstract query minimum with the computable optimistic midpoint-tree lower bound $c^{\mathrm{tree}}(l,u;m_0)$ and explicitly notes that row-wise minima are necessary rather than sufficient under correlated replies. Part (iii) properly defines plan-uniform immutable indicators $I_i^{\mathrm{imm}}$, and the non-independence fallback bound $N\min\{\mu_{m_0}, T\Prob(B_\sigma\mid\cH_t)\} - \E[C_\sigma\mid\cH_t]$ is sound.
- **Theorem 2(ii) (Separable-Surrogate Scoping):** Cleanly scoped to the reference-only separable surrogate, paired with EC Counterexample 4 proving that endogenous probing with pin short-circuiting can make an interior sample size ($n = 20$, cost $3.3364 < 3.3408$ at $n=19$) the unique global minimizer over all $n \ge 0$.
- **Theorem 3(i) (Reply-Array-Conditional Pricing):** Conditioning expected step durations on the full reply array, visitation, and class closes the Round 1 gap, and EC Counterexample 5 ($m=2, r=1, D=4$) proves marginal class prices alone are insufficient.
- **Theorem 4 (Sharp Leave-Max-Out UB-CRC Tail Bound):** The proof in EC.1.4 now establishes exact attainability for *both* the latent excess event and the joint online delivered-incumbent event ($U = dr = dL_R$ exact) under exchangeability. This remains the paper's standout theoretical contribution.
- **Proposition 1 (Post-Selection & Conditioning Boundaries):** Appropriately positioned as a proposition, with a crisp counterexample (59 i.i.d. $\mathrm{Bernoulli}(0.20)$ indices) separating marginal inheritance from purchase-conditional validity. EC Propositions EC.1–EC.3 are tight, with EC.2 properly crediting Allen et al. (2017) for modified round-robin interleaving.

#### Referee 2 (Empirical Rigor, Experimental Design & Practical Impact)

- **Stage-0 Cost Bridge & Matched Probing Contrast:** The new Stage-0 validation-cost bridge (Section 6.1) resolves my core Round 1 concern: tracing $95.80\%$ ($7.5376$,s/job) of the $-7.8684$,s/job primary loss to six-arm CV simulation overhead makes clear that the primary loss reflects the implemented trial design rather than a universal lower bound on learning. Adding the matched fixed-arm probing contrast (\texttt{Screened-Whole} vs. \texttt{Grid}: $-0.0149$,s/job at $N=200$, $+0.3552$,s/job on \texttt{France} at $N=1{,}000$) cleanly isolates probing value.
- **ULP-Rescue & Penalty-Crossover Fragility:** Table 3 Panel B and Section 6.2 now provide the exact descriptive fragility diagnostics ($P^* \approx 8.24$,s; $k=8$ of 10 ULP rescues flips the ranking; $k=10$ yields $5.3835$ vs.\ $5.5714$,s) while keeping all frozen primary scores untouched.
- **Benchmark Adaptation & Scope Discipline:** The \texttt{SNDlib~1.0} and \texttt{SiouxFalls} adaptations are explicitly documented in Section 5.3 and EC Table EC.4, and the ten-family descriptive scope is maintained consistently without overclaiming population incidence.

#### Referee 3 (Positioning, Story Cohesion & Readability)

- **Prior-Art Positioning Matrix (Table 1):** Crisp, fair, and immediately scannable against Cauchois et al. (2024), Yu et al. (2026), Angelopoulos et al. (2024), Clarke & Stellato (2026), the anonymous CVF preprint, Felli & Hazen (1998), and Charikar et al. (2002) / Allen et al. (2017).
- **Title, Flow & Relocation of Cluster Minutiae:** The revised title (*The Cost of Certifying Search Restrictions in Repeated Mixed-Integer Optimization*) is sharp, and relocating Stage-2 seal telemetry and `exit code 137` details to EC Section EC.5.2 noticeably improves Main Paper readability. All Round 1 symbol collisions (`F` vs.\ $S_{\mathrm{inc}}$ vs.\ $c_e^{\mathrm{fix}}$, $p$ vs.\ $\rho$, $d$ vs.\ $\bar{d}_{\mathrm{miss}}$) are cleanly resolved.

#### Area Editor Synthesis

- **P0 (Blocking / Fatal):** 0 items.
- **P1 (Major Revision):** 0 items.
- **P2 (Minor Polish):** 3 items (detailed in Modes A2 and A3 below):
  1. **Duplicate `Note. Note:` prefix in Figures 1–4** (Main pp. 18, 20, 23, 24).
  2. **EC.4/EC.5 float spillover** (EC pp. ec14–ec18) and **single-reference orphan on Main p. 29**.
  3. **Residual cluster-ops phrasing** in EC Section EC.5.2 (p. ec19).

### Mode A2 — Final De-AI & Code-Agent-Scar Magnifying Glass

- **Double-Anonymous Check:** Clean. No author names, repository links, commit hashes, or hostnames (`node003` removed) remain.
- **Backticked Code Symbols & Symbol Drift:** Clean. All Round 1 backticked variables and overloaded symbols are resolved.
- **Remaining Minor Scars (P2):**
  - **Location:** EC Section EC.5.2, "Execution Provenance and Runtime Verification" (p. ec19).
    - **Quote:** *"Because those prerequisite waits raised attempt counters above 1, Stages 2--6 bypassed automated single-attempt auto-settlement and were settled through the frozen release finish interface after verifying single-launch logs, then re-certified by full physical ledger replay with zero billing residual while preserving all original counters verbatim."*
    - **OR Rewrite:** *"Because prerequisite waits incremented scheduler attempt counters above 1, Stages 2--6 were finalized via the release-completion interface after log verification confirmed single-launch execution, and ledger replay confirmed zero billing residual."*
  - **Location:** EC Section EC.5.2, "Offline Reproducibility Boundaries" (p. ec19).
    - **Quote:** *"and byte-identical regeneration of all 17 confirmation-cohort LaTeX tables and 4 validated vector PDF figures directly from the sealed archives"*
    - **OR Rewrite:** *"and deterministic regeneration of all confirmation-cohort tables and figures from the sealed summary archives"*

### Mode A3 — Full Rendered PDF Page-by-Page Visual & Layout Inspection (`main_review_150dpi_r2.pdf`)

- **Page Caps:** Main Paper = 29 pages (pp. 1–29); Electronic Companion = 20 pages (pp. ec1–ec20). Both strictly satisfy the $\le 29$ / $\le 24$ caps.
- **Figures 1–4 (pp. 18, 20, 23, 24):**
  - Plot typography, axis scaling, color contrast, legends, and callout annotations are crisp and legible at print scale with zero overlapping labels.
  - **Visual Defect (P2):** Every figure caption note renders as **`Note. Note:`** (`Note. Note: Panel (a)...`) because `informs4`'s `\FIGURE` macro automatically prepends `Note.` to its third argument. Remove the literal `Note: ` prefix from the third argument of `\FIGURE` in Figures 1–4.
- **Tables 1–4 (Main) and EC Tables EC.1–EC.12:**
  - All tables fit cleanly within the horizontal margins with proper alignment, readable font sizes, and zero clipped text or colliding headers. Multi-panel tables (Tables 3–4, EC Tables EC.6 and EC.8) stack cleanly inside `minipage` environments.
- **Page Flow & Float Placement (P2):**
  - **Main p. 29:** Only a single reference (`Yu Z, Gu Y...`) spills onto page 29. Reducing `\bibsep` from `1.2pt` to `1.0pt` (or tightening two lines in the Main Paper) will pull it onto page 28 for a clean final page.
  - **EC pp. ec14–ec18:** Because EC.4 has only a two-line text body before its seven tables, `EC.5.1` (p. ec14) and `EC.5.2` (p. ec15) appear before EC.4's `Tables EC.6–EC.10` (pp. ec16–ec18). Insert `\FloatBarrier` at the end of EC.4 so all EC.4 tables render before Section EC.5 begins.

```
P0_COUNT: 0
P1_COUNT: 0
P2_COUNT: 3
NEW_DIRECTION_PROPOSED: no
DISAGREEMENT_STATUS: aligned
GOAL_ACHIEVED: yes
VERDICT: minor_revision
```
