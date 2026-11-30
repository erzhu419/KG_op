# Distribution Profile — Operations Research (Tier-S) Anchor Calibration

> **Anchor Set**: **2 Experts + 7 Strong Offline Data + 1 Personal House-Style Anchor** (built via mandatory Dual-Source mining: repository/review history + fresh 4-subcategory 2024–2026 web search). Used strictly for structural backbone, OOD artifact hygiene, and canonical terminology—NEVER for prose copying and NEVER passed to zero-context Codex truth auditors.

---

## 1. Curated Anchor Set (`2 Experts + 7 Offline Data + 1 House-Style`)

### Expert Anchors (INFORMS / *Operations Research* Gold Standard)
1. **Maragno, Wiberg, Bertsimas, Birbil, den Hertog, & Fajemisin (*Operations Research*, 2025)** — *Mixed-Integer Optimization with Constraint Learning*: canonical *OR* cadence pairing explicit polyhedral/trust-region geometry, theoretical soundness, honest scope boundaries, and rigorous multi-regime computational evaluation.
2. **Bertsimas & Stellato (*INFORMS Journal on Computing*, 2022; *Machine Learning*, 2021)** — *Online Mixed-Integer Optimization in Milliseconds* / *The Voice of Optimization*: gold standard for recurring parameterized MIO benchmarking, exact wall-clock runtime decomposition, and transparent offline-vs-online framing.

### Strong Offline Data Anchors (Across All 4 Sub-Categories)
3. **Clarke & Stellato (*ICML*, 2026; arXiv:2602.01476)** — *Conformal Prediction for Early Stopping in Mixed Integer Optimization*: direct 2026 neighbor applying conformal calibration to solver stopping on MIO (including CFLP-medium); sharpens why our work separates *domain localization* from *early-stopping calibration* and exposes when tight LP relaxations let retrieval certify globally without statistical stopping.
4. **Clarke & Stellato (arXiv:2512.03547, 2025)** — *Hierarchical Mixed-Integer Optimization with Conformal Performance Guarantees*: conformal guarantees on hierarchical/facility-location MIO.
5. **Cheng, Balcan, Sandholm, & Vitercik (*ICML*, 2026; PMLR v306)** — *Theoretical Challenges in Learning for Branch-and-Cut*: proves geometric/local score improvements need not shrink branch-and-bound trees, validating our insistence on end-to-end wall-clock and node-count measurement.
6. **Huang et al. (*ICML*, 2024, ConPaS; PMLR v235)** & **Han et al. (*ICLR*, 2023, Predict-and-Search)**: contrastive/GNN variable-fixing and neighborhood localization baselines for MILP (explicitly note ConPaS = *Contrastive*, not *Conformal*).
7. **Gao et al. (*ICML*, 2025; PMLR v267)** — *Volume Optimality in Conformal Prediction with Structured Prediction Sets*: proves coverage alone does not ensure small volume, motivating our pair-aggregate geometry over coordinate boxes.
8. **Bates, Angelopoulos, Lei, Malik, & Jordan (*JACM*, 2021, RCPS)** & **Angelopoulos et al. (*ICLR*, 2024, CRC)**: finite-sample marginal split-conformal vs.\ $(\delta, \beta)$ PAC tolerance-region foundations.
9. **Patel, Dumouchelle, Khalil, & Bodur (*NeurIPS*, 2022, Neur2SP)** & **Scavuzzo et al. (2024/2026)**: two-stage stochastic programming ML surrogates and ML-augmented B&B benchmarking methodology.

### Personal House-Style Anchor (Read-Only Formatting Reference)
- **Paper 1** (`OR_Submission_GP_FTA_Final_20261120`, *Certification-Aligned Search for Chance-Constrained Simulation Optimization*, `informs4.cls` `[opre,dblanonrev]`, `\OneAndAHalfSpacedXI`, 30 pages main text + Electronic Companion, `informs2014.bst`, double-anonymous review, crisp table/figure typography). *Never modify Paper 1; never copy prose; explicitly demarcate technical inheritance vs.\ distinct core contribution.*

---

## 2. Canonical Community Backbone (*Operations Research*, $\le 32$ Pages Main Text + EC)

1. **Title, Double-Anonymous Abstract (200–250 words, Farquhar 5-part flow), Keywords, Subject Classification, Area of Review** (`Optimization`).
2. **Section 1: Introduction (3.5–4.5 pages)**: Sharp recurring-MIO hook → four conflated guarantees & structural gap under near-substitute discrete decisions → concise preview of the framework and key theoretical + preregistered empirical findings (4 bulleted contributions) → honest positioning vs.\ closest 2024–2026 literature and prior simulation-optimization work → roadmap.
3. **Section 2: Literature Review (2–2.5 pages)**: Synthesized by methodological mechanism (ML-augmented MILP & two-stage stochastic programming; Conformal prediction & risk-controlling sets in optimization; Retrieval/warm-starting vs.\ generative amortization; Benchmarking rigor & honest boundary demarcation).
4. **Section 3: Problem Formulation, Service Contracts, and Theoretical Foundations (5.5–6.5 pages)**:
   - Recurring parameterized mixed-integer framework & four separated guarantee accounts;
   - Theorem 1 (Set-Level Split-Conformal & PAC Retention via Upper-Bound Witness Dominance);
   - Theorem 2 (Substitutable-Pair Combinatorial Localization Gap: $4^m$ vs.\ $2^m$ configurations, non-redundancy, and polyhedral cut formulation);
   - Theorem 3 (Conditional Verification Cost Ratio & Necessary/Sufficient Rejection-Sampling Thresholds);
   - Theorem 4 (Service-Separated Quality Certificates, Monotone Domain Expansion, and Deterministic Protected Baseline $B_0$).
5. **Section 4: Algorithmic Instantiation for Two-Stage Stochastic Facility Location (3.5–4 pages)**:
   - Exact mathematical formulation of the two-stage stochastic CFLP with continuous capacity expansion and LP recourse;
   - Permutation-equivariant context encoding, frozen ridge scorer, pair-aggregate (`YA`) vs.\ coordinate (`Y`) vs.\ pair-only (`YP`) localization, conditional flow matching (`L2N`) with metered fixed-$y$ LP completion, equivariant nearest-context retrieval, and the epoch-scheduled dynamic protocol with protected $B_0$.
6. **Section 5: Preregistered Experimental Design and Execution Protocol (3–3.5 pages)**:
   - Two economic regimes (`24/48/32`, 4 independent outer archives of 120 sources each, 72 ID + 72 active spatial-redistribution OOD targets per regime, 10 arms = 11,520 runs);
   - Exact target-level Welch–Satterthwaite + intersection-union + Holm FWER testing;
   - Service-separated endpoints ($Y = \min(T_{\mathrm{stat},2\%}, 30)$, $T_{\mathrm{global},2\%}$, ex-post discovery $T_{K,2\%}$), wall-clock in-budget snapshot & $B_0$ reservation protocol, and offline amortization $N_{\mathrm{BE}}$.
7. **Section 6: Computational Results and Mechanism Attribution (6–7 pages)**:
   - Confirmatory Holm verdict (honest non-rejection of $H_1, H_2, H_3$);
   - Full 10-arm performance across ID & Spatial OOD + 8-archive consistency;
   - Aggregate vs.\ coordinate geometry (`YA` vs.\ `Y`), retrieval vs.\ neural generation (`NearestContext` vs.\ `Q120`), and direct `YA` vs.\ `NearestContext` comparison;
   - Epoch-scheduling confound (`Dynamic` vs.\ `Monolithic` vs.\ `EpochMatched`) and $B_0$/node-progression diagnostics;
   - Full offline cost accounting & service-separated break-even $N_{\mathrm{BE}}$ (distinguishing sunk vs.\ independent archives).
8. **Section 7: Structural Root Cause and Applicability Boundaries (3.5–4 pages)**:
   - Why retrieval certified globally at 2\%: 48-instance structural relaxation-tightness study across 4 higher-scale and high-fixed-charge grids (`(36,72,32)`, $\gamma=2.20$, $\lambda_F=5.0$, $\xi=0.01$): pure LP gap $\le 1.30\%$ everywhere while B&B hardness lives in $<1.0\%$;
   - Cross-domain boundary diagnostics: noisy chance-constrained simulation residual (inconclusive over warm single-slot KG / archive-TS) and 56D constrained black-box trajectory planning (high-dimensional contextual conditioning failure);
   - Concrete managerial and algorithmic guidance for OR practitioners.
9. **Section 8: Concluding Remarks (1–1.5 pages)**.
10. **Electronic Companion (Standalone EC Sections EC.1–EC.6)**: Complete proofs of Theorems 1–4 (using `\ECRepeatTheorems`), 6 counterexample constructions verifying contract necessity, full calibration/threshold tables across all 8 archives, exact per-cell gap distributions & maxima (`1,152/1,152` $\le 1\%$ for `YA`), detailed OOD & epoch audit breakdowns, Track B/C exact Student-$t_7$ tables, and anonymous reproducibility provenance.

---

## 3. Common-Support Gap Checklist

| Component Across Anchors | Status in Our Sealed Evidence | Action |
|---|---|---|
| Formal mathematical proofs in Appendix/EC | **Covered** (Theorems 1–4 + 6 counterexamples in `02_problem_formulation_and_theory.md` & `src/benchmarks/track_s_counterexamples.py`) | Write complete, self-contained, airtight proofs in EC.1–EC.2. |
| End-to-end wall-clock & node-count metrics (not just volume/gap) | **Covered** (`11,520` runs + `48`-instance relaxation study) | Present complete 10-arm tables + Figure 2/3/4. |
| Strong simple nonparametric baseline (retrieval / cold start) | **Covered** (`NearestContext-LPComp` + `Online-Cold` + `Y-Cut-Only`) | Feature prominently as central benchmark insight. |
| Offline-to-online break-even & full compute accounting | **Covered** (`111.36h` Phase 1B + `2.82h` structural study + exact $N_{\mathrm{BE}}$) | Report both sunk-archive and independent-archive break-even honestly. |
| Out-of-distribution / shift stress test | **Covered** (`144` paired active spatial-redistribution OOD targets, `5,760` OOD runs) | Report full 10-arm OOD performance + non-applicability of ID conformal certs on OOD. |
| Ablation isolating scheduling vs.\ feedback & aggregate vs.\ coordinate | **Covered** (`EpochMatched-Static` vs.\ `Monolithic` vs.\ `Dynamic`; `Y` vs.\ `YP` vs.\ `YA` screen + `YA` vs.\ `Y` Phase 1B) | Dedicated mechanism-attribution subsection + Figure 3. |
| Explicit positioning vs.\ Clarke & Stellato (ICML 2026) & ConPaS (ICML 2024) | **Covered** (verified via live web search & reviews) | Clear comparative table/discussion in Sections 1 & 2. |

---

## 4. Out-of-Distribution (OOD) Forbidden Zone (STRICTLY BANNED FROM MANUSCRIPT)

NONE of our 9 published anchor papers ever include the following — they are **strictly forbidden** in main text and EC prose:
- Internal Python filenames (`run_phase1b_tracka_cluster.py`, `tracka_dynamic_protocol.py`, `dispatch_*.py`), JSON keys (`budget_contract_failed`, `in_budget_state_snapshot`), CLI flags, or git commit hashes / branch names;
- Internal workflow/round/patch codes (`Round 7A`, `R5-1`, `R8-P1-2`, `Phase 1B`, `Path 2A`, `Path 2B`, `batch_009`, `v1`, `v2`, `M10.2`);
- SHA-256 hash tables or defensive code-audit boilerplate ("we honestly admit", "per audit review", "strictly audited under frozen ledger");
- Meta-revision confessions ("after our first attempt failed due to teardown jitter", "we stopped chasing harder grids");
- AI clichés (`delve`, `pivotal`, `tapestry`, `landscape`, `underscores`, `testament`, `paramount`, `seamlessly`, `holistic`, `game-changing`, `It is worth noting that`).

*(Note: The symmetric 2.0\,s teardown reservation buffer and the 31.46\,s maximum observed OS wall-clock return with strict 30.0\,s in-budget snapshot enforcement are stated cleanly and naturally as exact solver-clock protocol facts—never as "Round 7A bug-fix history"!)*
