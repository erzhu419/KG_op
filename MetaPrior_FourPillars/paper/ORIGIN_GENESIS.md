# Origin Genesis & First-Principles Intellectual Sparks (`ORIGIN_GENESIS.md`)

> **Purpose**: Preserve the first-principles intellectual soul of Paper 4 across three channels (`local_doc`, `antigravity_chat`, `chatgpt_web`) so the manuscript carries genuine conceptual originality rather than reading like a sterile benchmark audit — while strictly separating *guiding conceptual sparks* from *mathematically and empirically verified claims* in the frozen release (`paper4-code-release-v1-20261214`).

---

## 1. Distilled First-Principles Sparks (Three-Channel Provenance)

1. **Spark 1 — Orthogonal Decomposition of Heteroscedastic Risk (`local_doc`: `markdown/GPT_roadmap.md:L1-L6`, `markdown/GPT_meta_assumption.md:L1-L3`)**:
   - *Core intuition*: High-dimensional simulation optimization under tail/chance constraints suffers from *"too many degrees of freedom and too few simulation calls."* Rather than modeling every state's noise independently, project cumulative heteroscedastic risk onto a low-dimensional orthogonal functional basis so shared structural components become identifiable from scarce replications.
   - *Manuscript role*: Opening motivation in Section 1 (Introduction) — why practitioners build historical simulation archives to discover shared variance structure across recurring operational tasks.

2. **Spark 2 — Grouped Variance Structure ("Bottled Drinks vs. Fresh Produce") (`local_doc`: `markdown/GPT_roadmap.md:L872-L874`)**:
   - *Core intuition*: Real operational alternatives do not necessarily have wholly unstructured, point-by-point distinct variances; often alternatives cluster into distinct variance regimes (low-variance standardized options vs. high-variance volatile options), determining where scarce simulation attention must concentrate.
   - *Manuscript role*: Conceptual intuition for the grouped-menu geometry $L \in \{2, 8, 32, 128\}$ in Section 3 (Theorem 3) and Study 3 — explaining intuitively why archive information value vanishes completely at $L=2$ (two symmetric groups with fair sign) yet becomes decisive when a buyer faces many variance groups ($L=128$) under menu-confined online probing.

3. **Spark 3 — Structural Meta-Priors Under Stress: Why Orthogonal + Invariant Support Survives While Signed/Spectral Priors Break (`local_doc`: `markdown/GPT_meta_assumption.md:L1105-L1111`; `chatgpt_web`: `workflow/00_origin/4_meta_prior_chatgpt_full.md:L2941-L3032`, `Paper4_R1..R5_Ruling.md`)**:
   - *Core intuition*: Four candidate structural priors were originally hypothesized (orthogonality, cross-task sparsity/invariance, low-order additivity, and low-frequency smoothness). Stress-testing revealed a deeper statistical phenomenon: across tasks, **signs can flip and baseline variance scales shift arbitrarily**, which turns naive signed or fixed-frequency transfer into negative transfer. What can genuinely survive cross-task transfer is the **scale-invariant, sign-agnostic variance support**.
   - *Manuscript role*: Central framing of Section 1–2 — directly explaining why we study *replication design under sign and scale uncertainty* rather than assuming signed mean/variance transfer works unconditionally.

4. **Spark 4 — The Square-Root Allocation Law & Non-Commuting Regime Split (`antigravity_chat`: `batch_001/04_triage_decision.md:L14-L16`; `chatgpt_web`: `Paper4_R1..R6_Ruling.md`)**:
   - *Core intuition*: Under unknown signs, single-site information vanishes ($n=1$ has no within-task contrast) and single-replicate information vanishes ($r=1$ has no sample variance), forcing an interior square-root allocation optimum $r^\star \sim \sqrt{2B}$ (known scale) and $r^\star \sim \sqrt{2B/3}$ (scale-invariant) in the weak-signal limit — yet taking the budget limit first at fixed signal yields a **bounded finite optimal depth** maximizing $g_b(r)$, while conditioning on a realized design reverses the fixed-depth preference!
   - *Manuscript role*: Theoretical engine of Section 4 (Theorems 1, 1B, 1C, and Appendix A) — an unmistakable *Operations Research* simulation-design insight that turns variance-support recovery into an explicit budget-allocation problem.

5. **Spark 5 — Pricing Information in Target Calls: From Statistical Recovery to Acquisition Economics (`antigravity_chat`: Round 5 Strategic Fork; `chatgpt_web`: `Paper4_R5..R8_Ruling.md`)**:
   - *Core intuition*: Recovering the right variance support statistically does **not** prove the historical archive was worth buying. Every simulator call spent offline has an opportunity cost in direct online screening calls (when menus arrive in advance) or direct monetary/capacity cost (when menus arrive after offline capacity expires). Furthermore, the **observation geometry** (menu-confined vs. unrestricted probing) and **simulator speed** (e.g., fast C99 scheduling in `MMLIB100`) can invert the buy-vs.-simulate-directly verdict completely.
   - *Manuscript role*: Headline centerpiece of the entire paper — Title (*When Is a Simulation Archive Worth Acquiring?*), Theorem 3, Study 3's 10× observation-geometry reversal, and Study 2's MMLIB100 negative operational boundary.

6. **Spark 6 — Long-Term Research Horizon: Recursive Meta-Prior Discovery (`chatgpt_web`: `4_meta_prior_chatgpt_full.md:L1536, L3013`; user dialogue 2026-12-14)**:
   - *Core intuition*: Paper 4 fixes a structural prior family and establishes how to design replications and price the archive against direct simulation. A natural frontier beyond this paper is an outer adaptive loop that proposes, falsifies, and recursively refines candidate structural priors while safeguarding against post-selection leakage.
   - *Manuscript role*: One concise, forward-looking paragraph in the Concluding Discussion (Section 9) — strictly labeled as open future research, with zero unverified claims in the main contributions.

---

## 2. Soul-vs-Claim Honesty Boundary

- **Guiding motivation (NOT claimed as universally solved)**: High-dimensional black-box optimization without structural assumptions, automated hypothesis discovery, and universal superiority of offline archives.
- **Verified claims ONLY**: Strictly bounded by Theorems 1, 1B, 1C, 2, 3, Lemma 4, Propositions 1–2, Appendix A (`docs/theory_proofs_v1.md`), Study 1 (`phase05_summary.json`), Study 2 (`mmlib_dev_summary.json`, dev-only negative boundary with 78 confirmation classes permanently excluded), and Study 3 (`study3_summary.json`), obeying `P0-W1..P0-W5` verbatim.
