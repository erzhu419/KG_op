### PART I — Simulated *Operations Research* 3-Referee Panel + Associate Editor Synthesis

#### Referee 1 — Theory & Methodology

**Overall Assessment:** The theoretical framework (Theorems 1–5 and EC Propositions EC.1–EC.3) is mathematically sound, internally consistent, and unusually careful about boundary cases, exact rational predicates, and counterexamples. Every proof in EC Section 1 checks out. However, the theoretical results are uneven in depth, and the most prominent result (Theorem 1) sits awkwardly beside an empirical study that never executes it.

**Result-by-Result Stress Test:**

- **Theorem 1 (Ex-Ante Continuing-Value Bound & Unified Reachability Collapse):**
  - *Soundness:* Part (i) is clean and valid; the proof handles realizations where $Y(a_0; \xi^{\mathrm{new}}) < \underline{y}_{\min}$ properly, and conditional independence of $\xi^{\mathrm{new}}$ from $\cH_{\tau_\sigma}$ given $\cH_t$ justifies factoring $(\mu_0 - \underline{y}_{\min})\Prob(B_\sigma \mid \cH_t)$. Part (ii) is the real workhorse: unifying Binary and \texttt{UB-CRC} reachability collapse via the exact integer equivalence $n_{\mathrm{floor}} > (n+1)\delta - 1 \iff n_{\mathrm{floor}} \ge \lfloor(n+1)\delta\rfloor = h$ and bounding query budgets via $q_{\min}^{\mathrm{UB}}(\cE_t)$ is genuinely useful. Part (iii) (lower-tail Chernoff–KL Stage-1 entry bound) and Part (iv) (sharpness and two reversals) are correct.
  - *Non-triviality & Sharpness:* Part (i) is elementary (an indicator bound), and Part (iv-c) ($V \le N(\mu_0 - \eta T)$) is a one-line consequence of $Y \ge 0$ and the $T$-cap. Packaging them together with Part (ii) makes Theorem 1 look slightly bloated. More importantly, **Theorem 1 is explicitly disconnected from the frozen selector executed in Section 5** ("we do not back-attribute it as the frozen selector executed in Section 5"). While I respect the authors' candor, an *Operations Research* reader expects the headline theorem to either drive the empirical algorithm or be tested prospectively against it.
- **Lemma 1 & Theorem 2 (Inner-Set Emptiness & Sawtooth Sizing):** Clean, sharp, and directly validated by the empirical \texttt{France} prefix trajectory ($12 \to 11 \to 12 \to 11$ at $n = 79, 98, 99$). Highlighting the finite-sample failure of substituting the asymptotic KL rate $\DKL(\delta \Vert{} p)$ inside a tooth ($0.0373$ vs.\ $0.0036$ at $n=38$) is a sharp, practical insight.
- **Theorem 3 (Probe-Order Reversal & \texttt{DeferDF}) and EC Propositions EC.1–EC.3:** Mathematically sound. Part (i) relies on a stylized assumption that post-hit \texttt{Whole} calls retain hit pricing $\mu_{\mathrm{hit}}$, which the authors transparently state. Part (ii)'s conditional collapse-path dominance of \texttt{DeferDF} paired with the crisp non-collapse counterexample ($236$ vs.\ $228/230$) is well-executed. EC Propositions EC.1–EC.3 are tight and self-contained.
- **Theorem 4 (\texttt{UB-CRC} & Sharp Finite-Sample Exchangeable Tail Bound):** This is the **strongest theoretical contribution in the paper**. The symmetric leave-max-out ideal cutoff $m^\dagger$ and the resulting sharp finite-sample exchangeable tail bound (tightening Markov's inequality from $1/2$ to $1/3$ at $s=0.01$ and from $1/10$ to $1/15$ at $s=0.05$, with exact attainability) is non-trivial, clean, and directly advances conformal risk control in optimization.
- **Theorem 5 (Zero-Penalty Post-Selection):** Clean and practically important. Pairing it with exact discrete ($0.05168 > 0.05$) and continuous ($0.05674 > 0.05$) counterexamples for cross-$n$ tighter-cutoff selection ($n \in \{59, 99\}$) nails down the exact boundary of validity.

#### Referee 2 — Empirical Rigor, Experimental Design & Practical Impact

**Overall Assessment:** The empirical execution is extraordinarily disciplined: exact rational gap auditing, dual-solver confirmation (HiGHS + PySCIPOpt 6.2.1 across 3,072 evaluations), strict separation of deployment and physical compute ledgers, and radical transparency regarding the pre-recovery timeline. However, **two structural weaknesses currently make the paper read closer to a negative benchmark report than an *Operations Research* flagship article**:

1. **The Primary Negative Verdict (`-7.8684 s/job`) Partly Reflects a Naive Stage-0 Trial Design on Trivial and Impossible Graphs:**
  - Across the 10 public graphs (10–25 nodes, 30–90 arcs), `Cold` solves in $< 0.35$,s on four graphs (`R02`, `Abilene`, `Polska`, `R07`, `PDH` is $0.33$,s) and times out $100\%$ of the time on `Sioux` ($30.0$,s across all 8 arms).
  - Yet the frozen selector commits to full 6-fold CV simulation on all 10 graphs ($D_g$ averaging $1{,}573.68$,s, and $7{,}740.20$,s on `Sioux` alone) before ever checking whether `Cold` is already sub-second or whether the LP gap is negligible! Even a trivial 5-instance pre-screen would immediately abstain on `Abilene` ($0.049$,s, $0.01\%$ LP gap) and `Sioux` ($0/5$ certified), avoiding most of the $-7.8684$,s/job loss. The authors partially address this via the ex-post attainability bound ($-2.3388$,s/job) and the `France` conditional break-even ($N^* = 378$, $+0.9058$,s/job at $N=1{,}000$), which is helpful, but they should explicitly acknowledge that the Stage-0 trial cost $D_g$ is inflated by running unscreened 6-fold CV on easy/impossible graphs.
2. **The Speed-Ranking Reversal (`6.3196` vs.\ `5.5714 s`) Is Largely a Zero-Tolerance Floating-Point Artifact:**
  - The forensic discovery that **100% (37/37)** of non-overtime uncertified evaluations across both solvers terminated `Optimal` in $\le 0.366$,s with zero terminal delivery loss and failed solely due to 1–18 ULP ($\le 5.97 \times 10^{-8}$) dual-over-primal inversions is a genuinely valuable engineering insight.
  - However, because 10 of those 34 HiGHS ULP inversions landed on `Screened-Whole`, they account for $10/11$ of its extra non-GOOD penalties over `Cold`. Preserving the frozen primary scores untouched is the right scientific move, **but** the paper should also report a labeled post-hoc sensitivity line showing what the pooled HiGHS `Screened-Whole` vs.\ `Cold` score would be under safe outward dual rounding (e.g., $10^{-7}$ tolerance). Without that single number, readers cannot tell whether the pooled speed-ranking reversal disappears completely once the ULP bug is fixed.
3. **Pre-Recovery Timeline Disclosure & Cross-Solver Scope:**
  - The upfront disclosure that the 9-graph fee sum already bounded $\bar{\Delta} \le -0.9983$,s/job prior to `Sioux` recovery is commendable honesty.
  - On the 4-graph PySCIPOpt 6.2.1 slice (`R05`, `France`, `Geant`, `R08`), the `R05` ($3.32\times$, DiD $-2.6293$,s/job) and `France` ($4.57\times$) results are compelling evidence that localization speedups are solver-portable when loose-LP consolidation structure is present.

#### Referee 3 — Positioning, Story Cohesion & Readability

**Overall Assessment:** The title is sharp and memorable, and the literature positioning in Section 2 is thorough—cleanly differentiating the paper from Maragno et al. (2025), Bertsimas & Stellato (2022), Ovalle et al. (2025), Clarke & Stellato (2026), Angelopoulos et al. (2024), Charikar et al. (2002), and Aouad et al. (2026). However, **the manuscript's readability is weighed down by two issues**:

1. **Over-Compressed, Audit-Heavy Abstract:** The Abstract is ~350 words packed with 20+ decimals, parentheticals, and audit counts (`-7.8684`, `0/10`, `38.7010`, `-2.3388`, `0.1455`, `6.3196 vs 5.5714`, `10`, `37/37`, `34`, `3`, `1--18 ULP`, `4.77x`, `4.57x`, `+0.9058`, `42.5%`, `3.32x`, `-2.6293`). A busy *OR* reader wants the managerial takeaway in 200–250 clean words, not a ledger dump.
2. **Cluster-Engineering Provenance Cluttering the Main Paper:** Section 4.3 devotes two full paragraphs to Stage-2 seal telemetry (`62,873 core-seconds`, `681.33 s per round`, `16/16/1 worker ceilings`, `100,305` projection cap) and a failed parent shard (`exit code 137 after 8,503.0 s`, `17,036 core-seconds`). All of this belongs in EC Section 5. In the Main Paper, two crisp sentences disclosing the locked $n_{\mathrm{target}}=32$ gate and the pre-recovery $-0.9983$,s/job bound suffice.
3. **Bibliography Fragility:** `cvf2026` cites an anonymous ICLR 2027 OpenReview submission ("public abstract and author responses"). While current, citing an unrefereed anonymous submission in a flagship journal should be handled cautiously (or dropped if not essential).

#### Associate Editor Synthesis

This manuscript combines genuinely strong conformal-optimization theory (especially Theorems 2, 4, and 5) with an unusually transparent, cross-solver empirical study and a sharp forensic discovery (37/37 ULP inversions). There are **no fatal mathematical or data-integrity flaws (P0 = 0)**. However, to meet *Operations Research* flagship standards, the authors must elevate the manuscript from an "audit-compliant negative benchmark report" to a cohesive, readable OR paper.

- **P0 (Blocking / Fatal): 0 items.**
- **P1 (Major Revision Needed for *OR*): 4 items.**
  1. **Elevate Main Paper Narrative & Relocate Cluster-Engineering Minutiae (Abstract, Sec. 1, Sec. 4.3):** Trim the Abstract to ~220–250 words focused on the managerial/theoretical takeaways. Move the Stage-2 telemetry arithmetic, worker ceilings, and `exit code 137` shard post-mortem from Section 4.3 to EC Section 5, retaining only a concise 2-sentence disclosure of the locked $n_{\mathrm{target}}=32$ gate and pre-recovery bound in the Main Paper.
  2. **Bridge the Theory–Empirics Gap & Address Stage-0 Trial Design (Sec. 3.1, Sec. 5.1, Sec. 6):** Explicitly discuss why the frozen selector's unscreened 6-fold CV Stage-0 trial design inflates $D_g$ on trivial (`Abilene`, `R02`) and impossible (`Sioux`) graphs, and show (even as a brief post-hoc diagnostic) how Theorem 1's ex-ante screening / cheap pre-screen would alter Stage-0 entry.
  3. **Add Post-Hoc Numerical-Tolerance Sensitivity for the Speed-Ranking Reversal (Sec. 5.2, Table 3):** Alongside the untouched frozen primary scores, add one labeled post-hoc sensitivity row showing the pooled HiGHS `Screened-Whole` vs.\ `Cold` score if the 10 ULP inversions were resolved by safe outward dual rounding, cleanly separating the *numerical* reversal from any *statistical* reversal.
  4. **Eliminate Cross-Section Symbol Collisions (Sec. 2, Sec. 3, Sec. 5, EC 1–3):** Disambiguate heavily overloaded symbols: `F` (full-domain index $M-1$, France setup cost, portfolio mean fee $\bar{F}$, arc fixed cost $F_e$), `p` (fallback probability vs.\ switching fraction), `d` ($102/101$ vs.\ mean pre-hit misses), `a` (action vs.\ hit differential vs.\ $T_{\mathrm{ex}}\alpha$), and `Y` (service score vs.\ prior arm nickname `` `Y` ``).
- **P2 (Minor Polish): 4 items.**
  1. **Remove DevOps / Internal Wrapper Jargon in EC Section 5.2:** Rewrite the `initial-settlement wrapper`, `watcher logs`, and `node003` hostname details into concise, standard computational-reproducibility prose.
  2. **Replace Code-Style Backticks with Math Notation (Sec. 4.2, EC 2.2):** Replace `` `P=30` fit, `A=20` inner calibration, `V=10` validation `` and `` `YA` / `Y` `` with clean prose/notation.
  3. **Prune Redundant Raw-Decimal Parentheticals (Sec. 1, Sec. 4.3, Sec. 5.1, Sec. 5.2):** Remove audit-log clutter like `(raw 0.145531)`, `(unrounded 7,996.551956 s)`, and `(raw 0.012628)` from main prose.
  4. **Audit Anonymous Citation `cvf2026` (Sec. 2.2, `references_r1.txt`):** Verify whether citing an anonymous OpenReview submission is necessary; if kept, note its preprint/under-review status briefly.

### PART II — De-AI & Code-Agent-Scar Magnifying Glass

#### 1. Defensive Audit-Report / Disclaimer Phrasing

- **Location:** Section 1, Contribution 3
  - **Quote:** *"We disclose upfront that our pre-recovery preregistration amendment already bounded the 10-graph mean below $-0.998275$,s/job ($\approx -0.9983$,s/job from the nine-graph fee sum $7{,}996.552$,s, unrounded $7{,}996.551956$,s) under stated conditions."*
  - **OR Rewrite:** *"Because nine already-fitted graphs incurred $7{,}996.6$,s in cumulative setup fees prior to final target testing, our preregistered recovery amendment already bounded the ten-graph mean below $-0.998$,s/job under nonnegative downstream costs."*
- **Location:** Section 3.1, final sentence
  - **Quote:** *"We emphasize that Theorem~\ref{thm:voi_bound} is an ex-ante theoretical characterization developed alongside our analysis; we do not back-attribute it as the frozen selector executed in Section~\ref{sec:results}."*
  - **OR Rewrite:** *"Theorem~\ref{thm:voi_bound} characterizes ex-ante stopping analytically; it is distinct from the frozen cross-validation selector evaluated in Section~\ref{sec:results}."*
- **Location:** Section 5.2, first paragraph
  - **Quote:** *"Crucially, observing $0/3{,}072$ \texttt{BAD} deliveries across shared targets and fixed topologies neither certifies zero risk nor empirically confirms the $5\%$ nominal bound; moreover, this cohort is strictly separate from our prior eight-block study where three \texttt{BAD} claims occurred on a single target."*
  - **OR Rewrite:** *"Observing zero \texttt{BAD} deliveries across 3,072 evaluations on shared targets does not certify zero risk, and this cohort is distinct from our earlier eight-block study (which recorded three \texttt{BAD} deliveries on a single target)."*

#### 2. Code-Walkthrough / README-Style Prose & Internal Nicknames

- **Location:** Section 4.2, "Frozen Ex-Ante Selector"
  - **Quote:** *"the selector runs six-fold cross-validation (`P=30` fit, `A=20` inner calibration, `V=10` validation per fold)"*
  - **OR Rewrite:** *"the selector runs six-fold cross-validation, splitting the 60 training instances into 30 fitting, 20 inner-calibration, and 10 validation instances per fold"*
- **Location:** EC Section 2.2, first bullet
  - **Quote:** *"Pair-aggregate localization (`YA`, $5.144$,s) improved markedly over coordinate localization (`Y`, $11.727$,s)"*
  - **OR Rewrite:** *"Pair-aggregate localization ($5.144$,s) improved markedly over coordinate-wise localization ($11.727$,s)"*
- **Location:** EC Section 5.2, "Single-Launch Verification and Initial-Settlement Disclosure"
  - **Quote:** *"Because our automated initial-settlement wrapper required strict attempt count~$1$, Stages~2--6 were not auto-settled through that wrapper's initial path; instead, after confirming single-launch execution from watcher logs, those stages were settled through the frozen release finish interface... and the four retained per-graph runtime witness records capture the shard executed on \texttt{node003}."*
  - **OR Rewrite:** *"Across Stages~2--6, scheduler logs confirmed that elevated dispatch counters reflected prerequisite-file wait cycles rather than scientific retries ($33$ wait cycles plus $18$ single launches across $18$ shards), and ledger replay verified zero billing residual. The four retained per-graph runtime witnesses correspond to the primary execution shard."*

#### 3. Terminology or Symbol Drift Across Sections

- **Symbol `F`:** Denotes full-domain index $F := M - 1$ (Sections 2.1, 3.1, EC 1), incremental setup cost $F$ on \texttt{France} (Table 4 Panel A, Section 5.3), portfolio mean setup fee $\bar{F}$ (Section 5.1), and arc fixed cost $F_e$ (EC 3.1).
  - **Fix:** Keep $F := M - 1$ for the full-domain index; use $c_e^{\mathrm{fix}}$ for arc fixed costs, and $S_{\mathrm{inc}}$ / $\bar{S}_{\mathrm{inc}}$ (or $\Phi$ / $\bar{\Phi}$) for incremental setup fees.
- **Symbol `p`:** Denotes latent full-index probability $\mathrm{Bernoulli}(p)$ in Theorems 1–2, and fraction of switching graphs in Section 5.1.
  - **Fix:** Use $\rho \in [0,1]$ for the portfolio switching fraction in Section 5.1.
- **Symbol `d`:** Denotes $d := 102/101$ in Sections 2.2 and 3.4, and mean pre-hit misses $d$ in the proof of Theorem 3(i) (EC 1.3).
  - **Fix:** Use $\bar{d}_{\mathrm{miss}}$ for mean pre-hit misses in EC 1.3.

#### 4. Mechanical AI Clichés & Repetitive Parallelisms

- **Location:** Section 5.1, Item 2
  - **Quote:** *"capping equal-weighted portfolio gross savings at $\approx 0.1455$,s/job (Binary; raw $0.145531$) and $\approx 0.1413$,s/job (\texttt{UB-CRC})---still well below $+0.25$,s/job."*
  - **OR Rewrite:** *"capping equal-weighted portfolio gross savings at $0.1455$,s/job under Binary and $0.1413$,s/job under \texttt{UB-CRC}—well below the $+0.25$,s/job threshold."*
- **Pattern:** Overuse of `"Crucially,"` / `"Critically,"` / `"Conversely,"` as sentence-initial signposts (appears 10+ times across Sections 2, 4, 5, EC 2, EC 3).
  - **Fix:** Delete most of these adverbs and let the contrast carry itself directly.

### PART III — Mandatory Machine-Readable Convergence Block

```
P0_COUNT: 0
P1_COUNT: 4
P2_COUNT: 4
NEW_DIRECTION_PROPOSED: no
DISAGREEMENT_STATUS: minor_tension
GOAL_ACHIEVED: no
VERDICT: major_revision
```
