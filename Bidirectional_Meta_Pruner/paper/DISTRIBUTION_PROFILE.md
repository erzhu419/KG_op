# Distribution Profile — *Operations Research* (Tier-S) Flagship Upgrade Anchor Calibration

> **Anchor Set**: **2 *OR*/INFORMS Experts + 8 Strong Offline Data + 1 Personal House-Style Anchor** (built via Dual-Source mining: repository/review history + fresh 2024–2026 4-subcategory web search across *OR*/*MOR* VOI & sequential inspections, conformal risk control in optimization, ML-augmented MILP variable fixing, and solver benchmarking). Used strictly for structural backbone, OOD hygiene, and canonical terminology—NEVER for prose copying and NEVER passed to zero-context Codex truth auditors.

---

## 1. Curated Anchor Set (`2 Experts + 8 Offline Data + 1 House-Style`)

### Expert Anchors (INFORMS / *Operations Research* Gold Standard)
1. **Maragno, Wiberg, Bertsimas, Birbil, den Hertog, & Fajemisin (*Operations Research*, 2025, 73(2):1011–1028)** — *Mixed-Integer Optimization with Constraint Learning*: canonical *OR* cadence pairing explicit optimization geometry, theoretical soundness, honest scope boundaries, and multi-regime computational evaluation.
2. **Aouad, Ji, & Shaposhnik (*Operations Research*, 2026, 74(4):2179–2195)** — *The Pandora's Box Problem with Sequential Inspections*: canonical *OR* structure for costly sequential information acquisition, ex-ante stopping certificates, and exact boundary/reversal characterizations.

### Strong Offline Data Anchors (Across All 4 Sub-Categories)
3. **Bertsimas & Stellato (*INFORMS Journal on Computing*, 2022, 34(4):2229–2248)** — *Online Mixed-Integer Optimization in Milliseconds*: gold standard for recurring parameterized MIO benchmarking, exact wall-clock runtime decomposition, and transparent offline-vs-online economics.
4. **Clarke & Stellato (*ICML*, 2026, PMLR 306:20968–20984; arXiv:2602.01476)** — *Conformal Prediction for Early Stopping in Mixed Integer Optimization*: direct 2026 neighbor applying conformal calibration to solver stopping on MIO; sharpens why our paper separates pre-search localization from solver early stopping and compares against a live conformal-stopping baseline (`CS-Warm-Fixed`).
5. **Ovalle, Biegler, Grossmann, Laird, & Dulce Rubio (*NeurIPS*, 2025, 38:89193–89229)** — *Conformal Mixed-Integer Constraint Learning with Feasibility Guarantees* (`C-MICL`): 2025 benchmark combining conformal guarantees with MILP; highlights how feasibility/constraint calibration differs from end-to-end priced calibration economics.
6. **Angelopoulos, Bates, Fisch, Lei, & Schuster (*ICLR*, 2024)** & **Yeh, Christianson, Wierman, & Yue (*NeurIPS*, 2025, 38:78067–78103)** — *Conformal Risk Control* & *Conformal Risk Training*: finite-sample expected-risk control foundations motivating our dominance-preserving `UB-CRC` contract and its strict separation from binary 2%/95% marginal certification.
7. **Charikar, Fagin, Guruswami, Kleinberg, Raghavan, & Sahai (*JCSS*, 2002, 64(4):785–819)** & **Singla (*SODA*, 2018)** — *Query Strategies for Priced Information* & *The Price of Information in Combinatorial Optimization*: classical priced-information and stochastic-probing foundations defining competitive bounds and showing why unknown prices and non-monotone MILP service scores require ex-ante reachability-based value bounds.
8. **Cheng & Basu (*ICML*, 2026, PMLR 306:18757–18781)** — *Theoretical Challenges in Learning for Branch-and-Cut*: proves geometric score improvements need not shrink B&B trees, motivating end-to-end certified delivery scoring.
9. **Huang et al. (*ICML*, 2024, ConPaS)** & **Han et al. (*ICLR*, 2023, Predict-and-Search)**: contrastive/GNN variable-fixing baselines for MILP (ConPaS = *Contrastive*, never *Conformal*).
10. **Crainic, Frangioni, & Gendron (*Discrete Applied Mathematics*, 2001)** & **Orlowski, Wessäly, Pióro, & Tomaszewski (*Networks*, 2010, SNDlib 1.0)**: canonical public fixed-charge multicommodity network design benchmarks (`Canad` and `SNDlib`).

### Personal House-Style Anchor (Read-Only Formatting Reference)
- **Paper 1** (`informs4.cls [opre,dblanonrev]`, `\OneAndAHalfSpacedXI`, `informs2014.bst`, double-anonymous review, crisp INFORMS typography). Never modify Paper 1; never copy prose.

---

## 2. Canonical *Operations Research* Page Budget (Strict Hard Caps)

- **Main Text (Title + Abstract + Body + Figures + Tables + References)**: **`<= 29` pages** (hard cap; strictly inside *OR*'s 30-page excl.-references limit).
  1. Abstract, Introduction, Literature & Contribution Boundaries (~4 pp)
  2. Decision Timing, Service Proof Contracts, and Separated Cost Accounts (~3 pp)
  3. Ex-Ante Value of Information, Reachability, Pricing, and Risk Contracts — Theorems 1–5 (~7 pp)
  4. Policies, Prior-Study Motivation (R13 14,400-Run Foundation), Preregistration & Timeline Disclosure (~4 pp)
  5. Primary Endpoint, Speed-Ranking Reversal & ULP Forensics, Conditional Gains (`France`, `R05`), Cross-Solver (`PySCIPOpt 6.2.1`) & Probe Concentration (~7 pp)
  6. Limitations & Concluding Remarks (~1 pp)
  7. References (~3 pp)
- **Electronic Companion (Standalone EC)**: **`<= 24` pages** (hard cap).
  - EC.1 Complete Proofs of Theorems 1–5 + Fixed-Reply Rank, Shared-Query, and Evidence-Erasure Propositions (~8 pp)
  - EC.2 Counterexamples, Prior R13 Studies (14,400 Runs + 8-Block Single-Factor Sensitivity & Joint Counterfactual) (~4 pp)
  - EC.3 Algorithmic, Exact Rational Certification, Equal-Timestamp Aggregation, and Billing Contracts (~3 pp)
  - EC.4 Full 10-Graph / 24-Scenario / 96-Cell / 16-DiD / 32-Row Prefix / Training-Error & Price-Sensitivity Tables (~7 pp)
  - EC.5 Recovery Accounting, `P2-A` First-Settlement Disclosure, Non-Overtime Uncertified ULP Forensics, and Reproducibility Scope (~2 pp)

---

## 3. Out-of-Distribution (OOD) Forbidden Zone (STRICTLY BANNED IN MANUSCRIPT)

NONE of the 10 anchor papers ever include the following — they are **strictly forbidden** in main text and EC prose (details belong strictly in the replication package README):
- Internal Python/shell filenames (`v21_stage_ops.py`, `run_or_upgrade_suite.py`, `settle_verified_p2a_stage.py`, `dispatch_*.py`), JSON schema keys, CLI flags, git commit SHAs, branch names, or SHA-256 hash tables in prose;
- Internal workflow/round/patch codes (`R13`, `v2.1-Single`, `batch_025`, `P0-1`, `P2-A` as raw code jargon — translate `P2-A` into natural scholarly English such as *"prerequisite-wait scheduler attempt increments verified to correspond to single scientific launches"* in EC.5, while preserving exact task/attempt counts in the replication package!);
- Internal protocol crosswalk tables (`Table EC.1` from R13 — explicitly deleted per R13-P2-8!);
- Defensive audit-report boilerplate (`评价合约`, `口径披露`, *"we honestly admit"*, *"per audit review"*) or AI clichés (`delve`, `pivotal`, `tapestry`, `landscape`, `underscores`, `testament`, `paramount`, `seamlessly`, `holistic`, `game-changing`, `It is worth noting that`).
