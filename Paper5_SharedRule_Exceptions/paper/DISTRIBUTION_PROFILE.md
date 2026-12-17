# Target Venue Distribution Profile — *Operations Research* (Simulation Area)

## 1. Anchor Set (2 Expert + 7 Offline Data across 4 Sub-Categories)

| Role | Sub-Category | Anchor Paper | What It Calibrates |
|---|---|---|---|
| **Expert 1** | Economic Simulation Selection | Chick & Gans (2009), *Management Science* 55(3):421–437 | Economic framing balancing sampling expenditure against terminal opportunity loss; clean option-value intuition and managerial narrative. |
| **Expert 2** | Contextual Ranking & Selection | Keslin, Nelson, Pagnoncelli, Plumlee, & Rahimian (2025), *Operations Research* 73(5):2695–2707 | Exact modern *OR* Simulation Area style: crisp mathematical setup, clean main-text vs. Electronic Companion split, rigorous finite-sample guarantees, realistic application. |
| **Offline 1** | Economic R&S (2025–2026) | Chick, Li, & Hong (2026), *arXiv:2611.13451* (and Chick & Frazier 2012, *MS* 58(3):550–569) | Positions Economics of Selection (EoS) as a distinct third paradigm beyond fixed-precision and fixed-budget R&S. |
| **Offline 2** | Covariate R&S | Shen, Hong, & Zhang (2021), *INFORMS Journal on Computing* 33(4):1542–1560 | Standard R&S with covariates notation, two-stage vs. sequential baselines, personalized decision framing. |
| **Offline 3** | Anytime-Valid Betting | Waudby-Smith & Ramdas (2024), *JRSS-B* 86(1):1–27 | Canonical notation and assumptions for bounded-mean betting martingales and predictable plug-in empirical Bernstein CSs. |
| **Offline 4** | Time-Uniform CSs | Howard, Ramdas, McAuliffe, & Sekhon (2021), *Annals of Statistics* 49(2):1055–1080 | Standard terminology for time-uniform nonasymptotic bounds and exponential supermartingales. |
| **Offline 5** | Multi-Armed Betting (2026) | Sandoval, Waudby-Smith, & Jordan (2026), *arXiv:2603.17925* | Latest 2026 sequential multi-armed hypothesis testing by betting; distinguishes pure testing from terminal economic loss. |
| **Offline 6** | Sequential Sparse Recovery | Malloy & Nowak (2014), *IEEE Trans. Info. Theory* 60(12):7862–7873 | Closest sparse-signal sequential testing literature; sharpens our distinction (economic loss + terminal decision errors allowed). |
| **Offline 7** | Perishable Inventory DES | Nahmias (2011) / Haijema & Minner (2019, *IJPE*) / Chen, Pang, & Pan (2014, *OR*) | Standard multi-echelon perishable inventory terminology (FIFO issuance, fixed lifetime, lost sales, expediting, store-priority allocation). |

## 2. Canonical Community Backbone (*Operations Research* Simulation Area)
- **Format**: `\documentclass[opre,dblanonrev]{informs4}`, `\OneAndAHalfSpacedXI`, `natbib` author-year (`\citet`, `\citep`), `\bibliographystyle{informs2014}`.
- **Length Budget**: **28–31 main-text pages** (strictly $\le 32$ pages excluding References) + **Electronic Companion** (`\ECSwitch`, ~18–24 pages) holding long proofs, extended theoretical results (binary-cube obstruction, lifetime FWER e-process algebra, coupled diagnostic LP, covariate-localized group search, budget-displacement & renewal lemmas), complete 150-cell & 54-cell result summaries, and detailed experimental specifications.
- **Voice & Rhythm**: Crisp, understated, mathematically authoritative prose. Every theorem is stated with explicit hypotheses right next to it; every empirical claim cites exact uncertainty intervals and distinguishes preregistered confirmatory outcomes from descriptive diagnostics.

## 3. Common-Support Gap Checklist
- [x] Clear economic decision model & information-rights table (`Table 1` — covered).
- [x] Matching lower and upper minimax bounds with finite-sample calibration (`Theorems 1–2`, `Corollary 2.1`, `Proposition 3`, `Theorem 1B`, `Table 2`, `Figure 1` — covered).
- [x] Controlled computational benchmark probing favorable & unfavorable regimes + sensitivity (`Study 1`, `Table 3`, `Figure 2` — covered).
- [x] Practical unknown-gap simulation methodology with rigorous feasibility boundary (`Lemmas 3, 3A, 3B` + sharpness & economic necessity corollaries, `Figure 3` — covered).
- [x] Realistic multi-echelon OR application with preregistered confirmation, strong benchmarks, interaction decomposition, pricing sensitivity, and negative controls (`Study 2`, `Tables 4–6`, `Figures 4–5` — covered).
- [x] Complete Electronic Companion proofs & extended results — covered.
- **Unresolved Data Gaps**: **NONE** (`0` `<!-- DATA_NEEDED -->` slots).

## 4. Out-of-Distribution (OOD) Forbidden Zone (ZERO Tolerance)
Never include ANY of the following in the manuscript or Electronic Companion:
1. Internal repository/script filenames (`study2_runner.py`, `run_study1_eval.py`, `des_evidence.py`, `.json`, `.npz`), git commit SHAs (`17f64152`, `9164de63`), branch names, SHA-256 hash tables, or cluster hostnames (`node001–node005`, `t235130`, `task-12772`).
2. Internal workflow/project labels (`Phase 0/1/2/3/4`, `Paper 5`, `Study 1 cell P5-113` -> use clean academic descriptors like *weak-gap misspecification regime*, `Tier-1/Tier-2 audit`, `LLM`, `Code Hub`, `Amendment v1.1` -> write *prespecified protocol*).
3. Code nicknames in prose (`TwoStageExceptionSolver-v1`, `TwoStageGapTilt`, `PooledPlusLocalOverride-DES`, `ContextualRS-DES`, `SharedRule-Inspect-VA`) -> map to clean, self-explanatory academic method names (see `TERMINOLOGY_AND_SYMBOLS.md`)!
4. Defensive audit-report phrasing (*"we honestly disclose"*, *"to avoid overclaiming"*, *"zero source drift"*, *"wall-clock audit receipt"*). State scope, boundaries, and unsuccessful prespecified criteria cleanly and matter-of-factly.
5. Currency symbols (`$`) attached to normalized simulation cost units — always write **normalized cost units** (or *cost units*).
6. AI cliché words (`delve`, `pivotal`, `tapestry`, `landscape`, `underscores`, `testament`, `nuanced`, `realm`, `paramount`, `meticulous`, `seamlessly`, `holistic`, `cutting-edge`, `game-changing`).
