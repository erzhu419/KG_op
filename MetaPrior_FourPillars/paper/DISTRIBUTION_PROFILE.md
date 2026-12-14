# Operations Research Distribution Profile (`DISTRIBUTION_PROFILE.md`)

> **Target Venue**: *Operations Research* (INFORMS, Simulation Area — Regular Manuscript, Tier-S).  
> **Format**: English LaTeX (`\documentclass[opre,dblanonrev]{informs4}`, double-blind anonymous, `informs2014.bst`, Abstract ≤ 200 words, main text ≤ 30 pages excluding References/EC, Electronic Companion ≤ main text length).

---

## 1. Distribution Anchor Set (`2 Experts + 6 Offline Data`)

### Expert Anchors (Target Venue: *Operations Research*, Simulation Area)
1. **Keslin, Nelson, Pagnoncelli, Plumlee & Rahimian (2025)**, *"Ranking and Contextual Selection,"* *Operations Research*, 73(5):2695–2707.
   - *Distribution role*: Gold-standard OR Simulation-Area template for framing offline-simulation-to-online-decision experimental design, crisp managerial motivation, clean problem setup, theorem-first main text with full proofs in the Electronic Companion, and disciplined empirical demonstrations.
2. **Sun, Apley & Staum (2011)**, *"Efficient Nested Simulation for Estimating the Variance of a Conditional Expectation,"* *Operations Research*, 59(4):998–1007.
   - *Distribution role*: Gold-standard OR Simulation-Area template for analytical replication-allocation laws balancing outer design points vs. inner replications under a fixed simulation budget.

### Offline Data Anchors (4 Fine-Grained Sub-Categories; History Mining + 2024–2026 Web Search)
1. **Heteroscedastic Replication Design**: Binois, Huang, Gramacy & Ludkovski (2019), *"Replication or Exploration? Sequential Design for Stochastic Simulation Experiments,"* *Technometrics*, 61(1):7–23; Ankenman, Nelson & Staum (2010), *Operations Research*, 58(2):371–382.
2. **Biased Offline Data & Impossibility**: Yang, Tan & Cheung (2025), *"Best Arm Identification with Possibly Biased Offline Data,"* *UAI 2025* / arXiv:2505.23165.
3. **Offline Simulation Online Application (OSOA)**: Liu, Song, Chen & Hong (2022), *IISE Transactions*, 54(9):839–854; Hong & Jiang (2019), *APJOR*, 36(6).
4. **Heteroscedastic Discrimination & Composite Chernoff Indices**: Lanteri, Leorato, López-Fidalgo & Tommasi (2023), *JRSS-B*, 85(2):315–334; Li, Liu & Ying (2018), *Annals of Statistics*, 46(3):1176–1204.
5. **GP-Based OCBA & Ranking-and-Selection Foundations**: Hu, Xu, Chen & Hu (2025), *EJOR*, 321(1):179–193; Hong, Fan & Luo (2021), *J. Operations Research Society of China*, 9:1–34.
6. **CVaR Simulation & Project Scheduling under Uncertainty**: Khayyer, Kennedy & Vinel (2026, online 2025), *TOP*; Goh & Hall (2013), *Management Science*, 59(11):2471–2489; Troop, Godin & Yu (2022), *JRFM*.

---

## 2. Canonical Community Backbone (In-Distribution Structure for *Operations Research*)

Across our 2 Experts and 6 Offline Data papers in OR Simulation:
- **Abstract (≤ 200 words, 1 paragraph, zero display math / zero citations)**: Opens directly with the operational buyer's question, states the core statistical and economic mechanisms, previews the key theoretical thresholds and headline empirical contrast, and closes with the boundary case.
- **Introduction (~2.5–3 pages, minimal notation, zero heavy equation blocks)**: Crisp motivating story for a broad OR reader → clear articulation of the gap between statistical recovery and economic acquisition value → 3–4 falsifiable contribution bullets ordered by OR impact (Theorem 3 acquisition economics → Theorems 1/1B/1C replication regimes → Study 3 geometry reversal & Study 2 real-world negative boundary → statistical foundations) → concise roadmap.
- **Related Literature (~2 pages, thematic synthesis — NEVER paper-by-paper bullet dumps)**: Organized into four clean streams (heteroscedastic simulation design & replication allocation; offline-simulation-online-decision & ranking-and-selection; variance-function estimation, GLMM/Laplace bias & heteroscedastic testing; CVaR simulation & acquisition economics), ending each paragraph with the sharp delta of our paper (with a concise comparative summary table in the Electronic Companion).
- **Model & Economic Framework → Main Theoretical Results → Empirical Evaluation → Discussion & Managerial Takeaways**:
  - Main text states assumptions, theorems, exact economic intuition, proof sketches where illuminating, and compact headline tables/figures (**target 27–29 pages** under `informs4.cls`).
  - Full step-by-step proofs, complete 240-row / 45-cell tables, exact rational checks, and supporting statistical derivations live in the **Electronic Companion** (**target 20–24 pages**, strictly ≤ main text length).

---

## 3. Common-Support Gap Checklist

| Recurring Element Across Anchor Set | Paper 4 Status | Mapping to Frozen Evidence |
| :--- | :---: | :--- |
| Explicit managerial decision problem & opportunity-cost accounting | `covered` | Proposition 2 (advance vs. delayed access, payback horizons) + Theorem 3 |
| Exact assumptions & scope boundaries stated adjacent to each theorem | `covered` | Every theorem/proposition in `docs/theory_proofs_v1.md` + `P0-W1..P0-W5` |
| Constructive impossibility / lower bounds alongside upper bounds | `covered` | Theorem 2 sign-reversal floor, Theorem 3 two-sided brackets & $L=2$ falsifier, two-world moment-only minimax regret `0.0970` |
| Finite-sample numerical validation of asymptotic design laws | `covered` | Study 1 (`exp05a` scale allocation, `exp05b/c` confirmation) + exact rational Lemma 4 table |
| Controlled interior empirical stress test with simultaneous confidence bounds | `covered` | Study 3 (`16,384` paired outer draws, 29 risks, simultaneous Hoeffding CI, observation-geometry reversal) |
| Real-world operational benchmark & honest negative boundary | `covered` | Study 2 (`MMLIB100 v2.1`, 150 dev templates, matched wall-clock C99 race, 390 confirmation templates permanently held out) |
| Complete proofs in Electronic Companion | `covered` | All proofs verbatim from `docs/theory_proofs_v1.md` §§2–7 + Appendix A |
| Public/anonymous reproducibility note | `covered` | Clean scholarly reproducibility note without leaking local paths/hashes |

**Zero `<!-- DATA_NEEDED -->` gaps**: Every single claim is backed by the frozen, dual-audited code release (`paper4-code-release-v1-20261214`).

---

## 4. Out-of-Distribution (OOD) Forbidden Zone (Strict Ban in Manuscript & EC Prose)

NONE of the 2 Experts or 6 Offline Data papers ever include the following — **strictly forbidden** anywhere in `paper/main.tex`, `paper/sections/*.tex`, `paper/tables/*.tex`, or captions:
1. Internal workflow/audit labels: `Round 1..8`, `R7`, `R8`, `batch_005`, `batch_007`, `batch_008`, `P0-09`, `P0-W1..P0-W5`, `P0-R1..P0-R9`, `Phase 0.5`, `Paper 4`, `MetaPrior_FourPillars`, `Astra Pro`, `Codex`, `Neon`, `02f`, `02h`, `code_stage_complete`.
2. Internal code/repo artifacts: `.py` filenames (`dev_gate.py`, `theory_ext.py`, `feasible_pool.py`, `summarize_study3.py`), function names (`_sign_rectangles`), JSON keys (`joint_gate_eligible`, `confirmation_release_ready`, `failed_draws`), CLI flags (`--verify-only`, `full_45cell`), git commit hashes (`fceb0cc1`, `4ce12e63`, `0665d06e`), SHA-256 digest tables, or local/cluster file paths (`/home/...`, `node001`).
3. Defensive audit-report tone: *"To avoid overclaiming, we strictly disclose..."*, *"As required by the previous audit..."*, *"This paper makes no claim of..."* stacked defensively across every paragraph. State scope cleanly, naturally, and affirmatively once at the point of use and consolidate broader boundaries in Section 8/9.
4. Code-agent jargon & AI clichés: `delve`, `pivotal`, `tapestry`, `landscape`, `underscores`, `testament`, `nuanced`, `paramount`, `meticulous`, `seamlessly`, `holistic`, `cutting-edge`, `game-changing`, `It is worth noting that`, `Importantly,`.
5. Non-academic formatting: raw Markdown artifacts, unrendered underscores in policy names (translate raw code tags like `GlobalWarmCold_Skew` / `DirectAdaptiveRace` / `adaptive_likelihood` / `cube_greedy_sign_balance` into clean scholarly names in text & tables, e.g., *Warm–Cold Transfer*, *Direct Adaptive Race*, *Adaptive-Likelihood Menu Rule*, *Sign-Balanced Cube Probe*!).

---

## 5. Canonical Operations Research Terminology Lock

- Use **simulation archive** (or **historical simulation archive**) consistently — never drift randomly across *legacy log / source dataset / offline bank / history database*.
- Use **replication depth** ($r$ or $r_s$) and **design breadth** ($n$ sites) consistently.
- Use **advance menu access** vs. **delayed menu access** (for Proposition 2 / Study 3 timing regimes).
- Use **menu-confined (menu-only) probing** vs. **unrestricted hypercube probing** (for observation geometry).
- Use **scale-invariant support recovery** (not "maximal-invariant normalized-simplex trick").
- Use **direct online selection** / **direct screening** consistently for target-only competitors.
- Use **gap-normalized CVaR regret** (Study 3), **normalized project makespan CVaR** (Study 2), and **Gaussian 95% VaR regret / log-variance RMSE** (Study 1) — keeping all three strictly distinct (`P0-W5`).
