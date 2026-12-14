# Round 2 — Track B Scientific Truth Audit

**VERDICT: FAIL**  
**P0 findings: 5 · P1 findings: 16**

The central mathematical contribution of Proposition 4 is valid. Independent high-precision calculations confirm the full-class separation at \(C=224\), the three-deployment delayed payback against the optimal menu frontier, and the tightened full-inheritance brackets.

However, two Round-1 blockers remain incompletely resolved. I also established a stronger information-theoretic bound that contradicts Proposition 4(b)'s characterization of the unrestricted advantage as below \(0.02\).

**Read-only compliance:** No files were modified, no experiments were launched, and no held-out scheduling templates were accessed. The audit used the existing compiled artifacts, frozen source code, compact experimental ledgers, independent Python calculations, and bibliographic records.

---

## 1. Executive verification matrix

| Mandatory check | Result | Principal finding |
|---|---|---|
| 1. Frozen science, anonymity and governance | **FAIL** | Protected diff empty and anonymity clean. Custody wording and operational disclosures require correction. |
| 2. Round-1 P0 closure | **FAIL** | P0-01 closed. P0-02 and P0-03 partially closed. |
| 3. Proposition 4 | **FAIL** | Central separation verified. Part (b) makes a demonstrably false materiality claim. |
| 4. Other mathematical additions | **FAIL** | Core derivations verified. Posterior-policy implementation tolerances and several quantifiers disagree with the evidence. |
| 5. Tables and outward rounding | **FAIL** | All seven generated tables reproduce byte-for-byte. EC.3 contains 27 inward-rounded upper limits. |
| 6. Citations and bibliography | **PASS** | All 38 entries reconciled, no missing or orphan citations, all 15 EC.4 families accounted for. |
| 7. Compiled LaTeX and format | **FAIL** | Main and EC page limits pass. Abstract exceeds 200 words. |

### Artifact reconciliation

Several paths and numbering references in the audit request have changed. I inspected their actual Round-2 counterparts.

| Requested artifact | Actual artifact |
|---|---|
| `docs/Paper4_R8_Ruling.md` | `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/attachments/Paper4_R8_Ruling.md` |
| `tab3_study1_scale.tex` | `paper/tables/tab3_study1_summary.tex` |
| `tab4_study2_dev_gate.tex` | `paper/tables/tab4_study2_mmlib.tex` |
| `batch_010.../dev_gate_summary.json` | `workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/mmlib_dev_results/mmlib_dev_summary.json` |
| Acquisition Theorem 3(c) | Compiled Theorem **2(c)** |
| Historical Equation (32) | Compiled Equation **(13)** |
| Remark 1 in §4.1 | Compiled Remark 1 in **§4.2** |

The Study 2 ledger is the completed `full_45cell` evaluation, not a fast-gate-only diagnostic.

### File abbreviations used below

| ID | Exact file |
|---|---|
| S01 | `paper/sections/01_introduction.tex` |
| S03 | `paper/sections/03_acquisition_economics.tex` |
| S04 | `paper/sections/04_replication_design.tex` |
| S05 | `paper/sections/05_statistical_boundaries.tex` |
| S06 | `paper/sections/06_study3_acquisition_interior.tex` |
| S07 | `paper/sections/07_studies1_and_2.tex` |
| S08 | `paper/sections/08_discussion_conclusion.tex` |
| EC | `paper/sections/09_electronic_companion.tex` |
| GEN | `paper/scripts/generate_figures_and_tables.py` |
| T3 | `paper/tables/tab3_study1_summary.tex` |
| T4 | `paper/tables/tab4_study2_mmlib.tex` |
| T5 | `paper/tables/tab5_cross_study_synthesis.tex` |
| EC2 | `paper/tables/tab_ec2_study3_delayed.tex` |
| EC3 | `paper/tables/tab_ec3_study2_17checks.tex` |
| RELEASE | `docs/code_stage_release_manifest.md` |

---

# 2. P0 findings — Submission blockers

## P0-R2-01 — Two-group opportunity cost remains overgeneralized

**Locations:** S03:125, S06:58, S08:12.

**Round-1 predecessor:** P0-02.

The registered finite-grid calculation is correct.

\[
C_H\ge 32+\left\lfloor\frac{3072}{256}\right\rfloor=44.
\]

Independent evaluation gives

\[
\begin{aligned}
e&=0.06624852258881858159,\\
F_{21,21}(e^{-0.8})&=0.03686298738204688205,\\
e-F_{21,21}(e^{-0.8})
&=0.02938553520677169954>0.02.
\end{aligned}
\]

All 50 finite grid cells therefore admit the stated material direct advantage.

**Actual defect:** S03:125 claims that every finite horizon provides extra direct calls. S06:58 and S08:12 repeat the unrestricted finite-horizon conclusion.

The budget formula supplies immediate counterexamples.

| \(M\) | \(A_{\rm off}\) | Finite \(H\) | Actual \(C_H\) |
|---:|---:|---:|---:|
| 12 | 3,072 | 3,073 | 32 |
| 48 | 12,288 | 12,289 | 32 |

There is also a comparator distinction at \(H=\infty\). The ten sunk rows tie under the **registered matched sample-variance control**. The optimized direct rule can exploit the known-zero mean and achieve

\[
F_{16,16}(e^{-0.8})
=0.05994250270213489732<e.
\]

Thus the ten sunk rows do not establish equality between the fixed archive policy and the unrestricted direct optimum.

**Minimal fix:** Restrict the 44-call opportunity-cost result to the 50 finite registered grid cells. Explicitly distinguish matched-policy equality, optimized equal-capacity information equivalence, and fixed-archive versus optimal-direct comparison. Preserve the registered \(48/77/115\) classification.

---

## P0-R2-02 — EC.5 materially misstates the Study 2 experimental design

**Locations:** EC:349, T4:28, GEN:685.

**Frozen evidence:** `src/metaprior_mmlib/dev_gate.py:236–238,284–305,355–368`, `src/metaprior_mmlib/feasible_pool.py:225–245`, `src/metaprior_mmlib/controls.py:284–316`.

**Round-1 predecessor:** P0-03.

| Quantity | Actual manuscript disclosure | Expected frozen implementation |
|---|---|---|
| Source regimes | Random task scales and polarities | Twelve within-template regimes with deterministic drift \(0.04(s-6.5)\) and spike probability \(0.02\) |
| Candidate pool | 64-schedule candidate pool | 2,048 feasible candidate schedules |
| Decision menu | Conflated with pool | 64 shortest nominal schedules |
| Direct SAA and adaptive race | 3,584 calls directly on-menu | 4,096 on-menu calls |
| Direct QR and ES | 3,584 calls directly on-menu | 3,584 fitting calls, including 3,328 off-menu, plus 512 finalist calls |

The main §7.2 specification at S07:33 is substantially correct. EC.5 contradicts it.

The normalization denominator is the minimum nominal makespan over the feasible pool. Its value agrees with the menu minimum because the menu includes the shortest schedules.

**Minimal fix:** Synchronize EC:349 with S07:33 and the frozen code. Correct the candidate-pool size in T4:28 and GEN:685. Preserve the distinction between 3,584 fitting calls and 4,096 total paid calls.

---

## P0-R2-03 — Proposition 4(b)'s “sub-\(0.02\)” conclusion is mathematically false

**Location:** S06:44, supported by EC:242.

The manuscript's binary-entropy Fano inversion gives

\[
d^\star_{\rm cube}(80)
\ge 0.11488360554897605727.
\]

This establishes strict superiority of the fixed archive at both specified points. It supplies a lower bound on the advantage and cannot establish that the actual advantage is smaller than \(0.02\).

I independently established a stronger bound that **certifies material superiority at both points**.

### Independent countercertificate

Let

\[
P_+=N(0,e^{0.4}),\quad
P_-=N(0,e^{-0.4}),\quad
Q=0.45P_++0.55P_-.
\]

For any conditional posterior and adaptive probe,

\[
I(J';Y_t\mid\mathcal H_{t-1},X_t)
\le\max_{s\in\{+,-\}}D_{\rm KL}(P_s\Vert Q).
\]

This follows from the relative-entropy decomposition of the mixture, subtracting the nonnegative divergence of the output distribution from \(Q\).

Using directed interval arithmetic in Python with 4,096 half-normal integration bins on \([0,8]\), 40-digit precision and a Mills-ratio tail bound, I obtained

| Divergence | Certified upper bound |
|---|---:|
| \(D_{\rm KL}(P_+\Vert Q)\) | 0.036744265680 |
| \(D_{\rm KL}(P_-\Vert Q)\) | 0.036495560661 |

Both are strictly below \(0.037\). A separate conditional-Jensen calculation also certified this inequality.

Consequently,

\[
I(J';\mathcal H_{80})<80(0.037)=2.96.
\]

For the Fano inversion,

\[
\begin{aligned}
\log128-2.96&=1.892030263920,\\
h(0.27)+0.27\log127&=1.891189353472.
\end{aligned}
\]

Therefore \(p_+>0.27\), giving

\[
\boxed{d^\star_{\rm cube}(80)>0.135.}
\]

Since both relevant archive risks satisfy \(r_A(0.9)\le0.109239\),

\[
\boxed{d^\star_{\rm cube}(80)-r_A(0.9)>0.025761>0.02.}
\]

This is a post-study analytical result independent of the frozen simulation.

**Minimal fix:** Delete the claim that the actual wins are sub-\(0.02\). Retain the original strict-win proof using the conservative bound \(0.11488360\), or incorporate the stronger information certificate above as a separately identified analytical sharpening.

---

## P0-R2-04 — Confirmation custody wording violates the frozen governance boundary

**Locations:** S01:24, S07:45, S08:18, T5:15, EC:349.

**Evidence:** RELEASE:52–57 and the Round-8 ruling:22.

T5 describes the 390 held-out templates as “unopened.” The frozen custody record explicitly establishes that structural preprocessing inspected the complete corpus before splitting and outcome simulation.

The correct recorded facts are:

- 540 templates underwent structural preprocessing.
- 30 development classes contained 150 templates and eight DAG components.
- 78 confirmation classes contained 390 templates and 25 DAG components.
- There was zero structural overlap across the resulting split.
- Per custody records, there was no confirmation outcome evaluation and no held-out cluster upload.
- `confirmation_release_ready = false`, permanently.

**No evidence of a confirmation evaluation breach was found.** The defect concerns the manuscript's stronger historical assertion.

**Minimal fix:** Replace unconditional “unopened” and “before opening” claims with the precise outcome-evaluation and cluster-upload disclosure. Retain the structural-preprocessing chronology and permanent exclusion.

---

## P0-R2-05 — Abstract exceeds the mandatory word limit

**Location:** `paper/main.tex:64`.

**Requirement:** `paper/PAPER_ACCEPTANCE_CONTRACT.md:5`.

| Check | Result |
|---|---:|
| TeXcount text words | **206** |
| Inline mathematical expressions | 10 |
| Whitespace-separated tokens including mathematics | **215** |
| Maximum permitted | 200 |

The abstract is a single paragraph with no displayed mathematics and no citations. The word-limit gate fails even under TeXcount's exclusion of inline mathematics.

**Minimal fix:** Remove at least six TeXcount words. A reduction of at least 15 whitespace-counted tokens would satisfy both counting conventions.

---

# 3. P1 findings — Important corrections

The following findings are grouped by underlying defect. Repeated occurrences and multiple endpoints generated by the same formatting error count once.

| ID | Exact location | Actual versus expected | Minimal fix |
|---|---|---|---|
| P1-01 | EC3:11–27, GEN:815–816 | 27 of 51 upper confidence limits round inward | Apply `ROUND_CEILING` to all three upper-limit columns at five decimals. Detailed replacements below. |
| P1-02 | S07:17 | Lattice CI upper endpoints \(0.10964,\ 0.14215\) exclude raw \(0.109644863985,\ 0.142153299642\) | Use \(0.10965,\ 0.14216\). |
| P1-03 | EC:346 | Assigns \(\phi_{\rm cont}=1\) to the independent spectral experiment and labels the four contamination vetoes with \(\rho=1\) | Apply \(\phi_{\rm cont}=1\) to the four lattice vetoes. Remove contamination terminology from the standalone spectral diagnostic. |
| P1-04 | T5:13, S07:12 | Blanket agreement between invariant and unit-scale recovery is false. Exact agreement occurs in 2/10 cells. Full Study 1 also includes deterministic/biased sign regimes | Restrict agreement to specified cells, particularly \(B_s=128,r_s=8\). Scope fair signs to the appropriate experiment. |
| P1-05 | S07:48, EC:349 | Planning projections described as 30-class and eight-component models, or as a direct consequence of passing 0/17 checks | Distinguish development estimation on 30/8 from confirmation projections on **78/25**. State the independent 80% planning requirement and zero joint-power lower bounds. |
| P1-06 | S07:40,47 | Unmarked QR/ES gaps \(+0.06630,+0.05505\) are conservative, despite the preceding ordinary-gap convention | Label them conservative or report ordinary \(+0.06584,+0.05456\). SAA ordinary is \(+0.07200\). |
| P1-07 | S07:52, GEN:174–180 | Pure noise alone does not imply \(1-2^{-11}\). Scheduling timing disclosure omits reconstruction of the nominal menu and reuse of sunk draws | Specify independent fair nonzero signs for the illustrative null. Restore the coupled delayed-timing qualification required by RELEASE:65–68. |
| P1-08 | EC:341 | Uses \(10^{-12}\) throughout the posterior tie rules and zeroes greedy signed magnitudes | Use \(10^{-14}\) for probability comparisons and \(10^{-15}\) for greedy magnitude ordering and sign differences. Retain actual \(d_j\) in the running sum. |
| P1-09 | EC:208 | \(r_A(0.9)\in[0.10894592,0.10894593]\) excludes the actual \(0.10894593364648\ldots\) | Use \([0.10894593,0.10894594]\). |
| P1-10 | S06:57 | \(M=12\) archive risk presented as \(0.109239\), although this is an upper bound | Report \(r_A(0.9)\in[0.10894593,0.10923867]\), or simply \(r_A(0.9)\le0.109239\). |
| P1-11 | S06:59,62 | Delayed net-value lower endpoints \(0.2194,0.6429\) round inward. Decoder upper limit \(0.0116\) understates \(0.01163387616\) | Use \(0.2193,0.6428\) as in EC2:17. Report decoder limit approximately \(0.0116\), or conservatively \(0.0117\). |
| P1-12 | S03:113,127 | Menu lower-bound expression equals \(0.18359375\), printed as exact \(0.183594\). The \(M=12,r_s=16\) bound is \(0.002402352925\), printed \(0.00240\) | Print the exact menu value and an outward upper bound \(2.41\times10^{-3}\). |
| P1-13 | EC:222–224 | Paley construction uses rows \(0,\ldots,223\), columns \(0,\ldots,127\), then consumes one-based indices | Explicitly relabel rows and columns, or use \(Z_{r-1,j-1}\). |
| P1-14 | S06:43, EC:241 | The proof establishes exact first payback against the optimal frontier. Its upper bound \(d^\star\le a_0\) alone does not establish identical individual-policy payback times | State exact frontier payback and guaranteed payback by three against every policy, or add the reverse-sign KL argument below. |
| P1-15 | S08:11–12, S06:49 | High inheritance is asserted necessary. At \(\rho=0.1\), delayed menu transfer already has positive guaranteed gain. The \(H=26\) witness is attributed solely to Theorem 2(a), whose statement concerns \(H=1\) | Replace the necessity claim with sufficient conditions. Cite Theorem 2(b)'s cube witness together with the universal sign floor for \(H=26\). |
| P1-16 | S01:19,22 | Non-Gaussian kurtosis is stated to shift depth uniformly shallower and working-Gamma bias uniformly negative. Single replication is described as universally information-free | Restrict shallower depth to \(\kappa>3\), persistent negative bias to the stated Gamma model, and the \(r=1\) statement to the sample-variance experiment. |

### P1-14 — Independent repair verification

The stronger individual-policy payback statement is recoverable.

For \(\sigma=-1\), use the all-low null against the one-high alternative. The per-pull divergence is

\[
k_-=\frac{e^{-0.8}-1+0.8}{2}
=0.124664482059.
\]

At \(C=32\),

\[
\frac{32}{128}k_-
=0.031166120515
<\mathrm{kl}(1/128\Vert0.06)
=0.037683384277.
\]

Therefore every menu rule has conditional negative-sign error below \(0.06\), and unconditional risk below \(0.53\). Even two deployments cannot repay a unit price because

\[
2(0.53-0.10894593)<1.
\]

The existing positive-sign KL lower bound proves three deployments suffice. This closes the stronger quantifier if retained.

### P1-15 — Counterexample to necessary high inheritance

At \(M=48,L=128,\rho=0.1\),

\[
r_A(0.1)\le0.450525223
<0.46183408\le d^\star_{\rm menu}(32).
\]

Thus delayed access with \(p_{\rm off}A_{\rm off}=\Delta\) guarantees strict payback by deployment 89. High inheritance is not necessary.

---

# 4. Frozen-science and governance verification

## 4.1 Protected Git diff — PASS

I executed the exact requested command from the repository root.

```bash
git diff fceb0cc16f372409a094aada56deffe818d939b8 -- MetaPrior_FourPillars/src MetaPrior_FourPillars/scripts MetaPrior_FourPillars/tests MetaPrior_FourPillars/data MetaPrior_FourPillars/docs/theory_proofs_v1.md MetaPrior_FourPillars/docs/study3_preregistration.md
```

**Result: 0 output bytes, exit status 0.**

A supplementary protected-path status check also returned no modified or untracked protected files.

Current repository HEAD is `2e27f5d3d84ced4edcfccc96272a8b588fdf2318`.

### Ledger identity

| Ledger | SHA-256 |
|---|---|
| Study 1 `phase05_summary.json` | `9d2de0f9ececd633dbc1b88fddf01ae65eabf06737b1a5dc086ffd8710aa517d` |
| Study 2 `mmlib_dev_summary.json` | `85b70477288ae894fb11e8365909dbeaf3c68bf98df5be9075421dc967ee47fc` |
| Study 3 `study3_summary.json` | `428d581df44d2998df1d4687249e06e2c250ba575a17a524d862fca11916ad53` |

The Study 2 and Study 3 hashes match the release-manifest identifiers.

## 4.2 Double-blind anonymity — PASS

Scanned all 20 `.tex` and `.bib` files beneath the working directory, including the historical Round-1 source bundle, plus GEN and the compiled manuscript.

| Anonymity category | Leaks |
|---|---:|
| Manuscript author identities | 0 |
| Author affiliations | 0 |
| Emails | 0 |
| Identifying usernames | 0 |
| `/home/` or Windows user paths | 0 |
| Identifying repository URLs | 0 |
| PDF Author metadata | Empty |

Bibliographic author names are legitimate references. GEN:33 contains a generic `/tmp/paper4_fig_previews` default without identifying information.

## 4.3 Round-8 hard boundaries

| Boundary | Result | Evidence |
|---|---|---|
| P0-W1 | PASS | Full-inheritance brackets remain distinct from the \(\rho=0.9\) evaluation. The stronger result uses a new entropy inversion. |
| P0-W2 | PASS | S03:100 distinguishes normalized risk, optimal direct risk, named risk, and empirical estimates. Proposition 4 supplies independent analytical support for full-class separation. |
| P0-W3 | PASS with P0-R2-01 qualification | Registered \(90+90+60\) decomposition, descriptive totals and price-specific delayed accounting are preserved. The extrapolation beyond the finite grid requires correction. |
| P0-W4 | FAIL | Negative outcomes, stream history and utility limitations are retained. Custody wording, scheduling implementation and power-model disclosures remain defective. |
| P0-W5 | PASS | Study 1 VaR/RMSE, Study 2 normalized CVaR level and Study 3 gap-normalized regret remain separated. |

The four-field draft exposure and replacement five-field Philox streams are disclosed at S06:11 and EC:343. The auxiliary analytical utility's unresolved numerical limitations are also disclosed at EC:343, with certification confined to the fixed Study 3 grid.

---

# 5. Round-1 blocker closure audit

## P0-01 — Study 1 scale regimes and outcome distinction

**Closure: CLOSED for the original defect.**

I independently reconciled all 70 numerical statistics in T3 using the frozen ledger and analytical formulas.

### Table 3 recovery verification

The recovery entries below are exact successful-block counts out of 32, avoiding decimal rounding.

| \(B_s\) | \(r_s\) | Unit-scale reference | Assumed \(\lambda_s=1\) | Invariant | Screen recall | Invariant RMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2 | 5 | 1 | 5 | 5 | 0.392361 |
| 64 | 4 | 14 | 3 | 15 | 14 | 0.397377 |
| 64 | 8 | 19 | 1 | 14 | 19 | 0.402137 |
| 64 | 16 | 20 | 0 | 11 | 10 | 0.393245 |
| 64 | 32 | 11 | 0 | 3 | 0 | 0.416168 |
| 128 | 2 | 25 | 7 | 23 | 26 | 0.391468 |
| 128 | 4 | 32 | 8 | 31 | 31 | 0.351417 |
| 128 | 8 | 32 | 6 | 32 | 32 | 0.347909 |
| 128 | 16 | 32 | 2 | 31 | 31 | 0.353642 |
| 128 | 32 | 32 | 0 | 29 | 19 | 0.341664 |

Both analytical \(F\) columns match their formulas at displayed precision.

GEN:427–440 and GEN:607–628 correctly select the three distinct scale regimes. All 25 plotted Figure 4(a) points agree with the ledger within vector-coordinate reconstruction tolerance of \(10^{-7}\), including the compiled PDF page 25.

### Multi-pair VaR regret

At \(B_s=128,b=0.25\), with \(14\times4\) target sampling:

| \(r_s\) | Frozen fitted-mean Gaussian 95% VaR regret |
|---:|---:|
| 2 | 0.7035412283820184 |
| 4 | 0.6743549619818916 |
| 8 | **0.5650682012407231** |
| 16 | 0.7646615246477735 |
| 32 | **0.8975240973591421** |

The separate \(16\times2\) RMSE result \(0.3416639722937623\) is correctly distinguished from this regret comparison.

### Lattice experiment

| Comparison against global warm–cold | Frozen mean difference | Correct outward 95% CI |
|---|---:|---|
| 16-mask | +0.049049892762 | [0.01320, 0.08490] |
| 9-mask | +0.070724183529 | [0.03180, 0.10965] |
| Protected | +0.093557223380 | [0.04496, 0.14216] |

The 16-mask regret is \(0.8110225178881328\), versus \(0.7619726251258192\) for global warm–cold.

All three candidate gate decisions are false. The 21 Holm contrasts, five adverse groups, four full-contamination vetoes, \(10^{-12}\) numerical guard and formal primary challenger are verified against `src/metaprior_var/phase05_summary.py:176–214`.

### Spectral experiment

| Method | High-frequency RMSE | Low-frequency RMSE |
|---|---:|---:|
| DCT8_Skew | 0.595557285780 | 0.467341032669 |
| FPCA8_Skew | 0.404440540541 | 0.406375854352 |
| Fixed zero baseline | 0.344193566667 | 0.344175838902 |

The high-frequency DCT8 MSE difference is \(0.2362192693104907\), with raw CI \([0.1990115243054406,0.2734270143155408]\).

All displayed §7.1 spectral numerical values are correct. EC:346's contamination terminology remains a separate P1 finding.

---

## P0-02 — Two-group economics

**Closure: PARTIAL.**

| Check | Result |
|---|---|
| Theorem 2(c) equal-capacity equivalence | PASS |
| Figure 1 zero equal-capacity information value | PASS |
| 60 registered matched-control equalities | PASS |
| 50 finite grid cells have \(C_H\ge44\) | PASS |
| Exact finite-grid direct advantage exceeds 0.02 | PASS |
| Ten sunk matched-control ties | PASS |
| Universal finite-horizon extrapolation | FAIL |
| Fixed-policy versus optimized-policy distinction at sunk capacity | FAIL |

See P0-R2-01.

---

## P0-03 — Study 2 estimands and statistical disclosure

**Closure: PARTIAL.**

### Estimand verification

S07:35–40 agrees with `src/metaprior_mmlib/controls.py:18–44`.

\[
\ell_D(a,z)=z+\frac{20}{|D|}
\sum_{i\in D}(Y_{ai}-z)_+.
\]

\[
\delta_{\rm ord}
=\bar c(P)-\bar c(R).
\]

\[
\delta_{\rm cons}
=\frac{\ell_B(P,z_A(P))+\ell_A(P,z_B(P))}{2}
-\bar c(R).
\]

The identical-choice exception \(P=R\Rightarrow(0,0)\) is implemented. Independent numerical checks, including ties, confirmed the equations and \(\delta_{\rm cons}\ge\delta_{\rm ord}\).

### Budget reconstruction

| \(B_s\) | Archive calls \(12B_s\) | Target fitting | Finalists | Total online | Total paid |
|---:|---:|---:|---:|---:|---:|
| 64 | 768 | 2,816 | 512 | 3,328 | 4,096 |
| 128 | 1,536 | 2,048 | 512 | 2,560 | 4,096 |
| 256 | 3,072 | 512 | 512 | 1,024 | 4,096 |

The target fitting budget is \(3584-12B_s\). The complete online budget includes finalist calls.

The primary depth schedule \((8,8,16)\), alternative row-6 schedule \((8,16,16)\), and data-selected row-7 pair \((2,8)\) are correct.

### Principal numerical results

| Policy | CVaR level | Ordinary gap | Conservative gap |
|---|---:|---:|---:|
| Primary | 2.201399 | 0 | 0 |
| Direct adaptive race | 2.124316 | +0.077083 | +0.077637 |
| Direct SAA | 2.129403 | +0.071996 | +0.072554 |
| Quantile regression | 2.135563 | +0.065835 | +0.066297 |
| ES regression | 2.146843 | +0.054556 | +0.055048 |
| Nominal schedule | 2.165173 | +0.036225 | +0.036799 |
| Sunk direct race | 2.127317 | +0.074082 | +0.074655 |
| Timed direct race | 2.121530 | +0.074641 | +0.075142 |
| Finite-panel moment benchmark | 2.121943 | +0.079456 | +0.080026 |

The timed race comparison correctly uses timed transfer at \(2.1961711622654456\).

All 60 displayed T4 call-count and numerical statistics agree with the frozen ledger. All ten plotted Figure 4(b) labels agree at four decimals.

### Statistical stopping verification

| Quantity | Verified result |
|---|---:|
| Development templates | 150 |
| Development classes | 30 |
| Development DAG components | 8 |
| Negative conservative class estimates | 3/17 |
| Negative component estimates | 4/17 |
| Class Student upper-limit passes | **0/17** |
| Confirmation planning classes | 78 |
| Confirmation planning components | 25 |
| Joint-power lower bound, class model | 0 |
| Joint-power lower bound, component sensitivity | 0 |
| Confirmation release ready | **False** |

I verified all 34 Student upper limits, 17 paired class-bootstrap limits, 68 individual planning-power calculations and four aggregate power lower bounds.

The zero values concern projected **joint-power lower bounds**. They do not imply that actual statistical power is identically zero.

The principal stopping decision is supported. The experimental specification and disclosure defects listed above remain.

---

# 6. Proposition 4 — Independent mathematical verification

## 6.1 Step 1 — Adaptive KL lower bound

**Result: PASS.**

The directional Gaussian KL divergence is

\[
k_{\rm KL}(0.4)
=\frac{e^{0.8}-1-0.8}{2}
=0.21277046424623380229.
\]

The sequential change-of-measure argument uses the correct direction, with expected pull counts under the all-high null. The Gaussian laws are mutually absolutely continuous, and the bounded stopping rule meets the conditions of [Kaufmann, Cappé and Garivier (2016), Lemma 1, page 7](https://jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf#page=7).

For binary relative entropy, the Hessian determinant is

\[
\det\nabla^2\mathrm{kl}(p\Vert q)
=\frac{(p-q)^2}
{p(1-p)q^2(1-q)^2}\ge0.
\]

The diagonal curvature is positive. This establishes the joint convexity required by EC:215–217.

### Independent 80-digit inversion

| \(C\) | \(Ck_{\rm KL}/128\) | Maximum success probability | Menu-risk lower bound |
|---:|---:|---:|---:|
| 32 | 0.0531926160615585 | 0.0763318236181844 | **0.461834088190908** |
| 224 | 0.3723483124309092 | 0.3382000568755192 | **0.330899971562240** |
| 1,149 | 1.9099473704603331 | 0.8605224561356737 | **0.069738771932163** |

The independent non-inverted check also passes.

\[
\mathrm{kl}(1/128\Vert0.34)
=0.3750090409611999
>0.3723483124309092.
\]

---

## 6.2 Step 2 — Paley-224 construction and Gamma survival formula

**Result: PASS mathematically, with P1-13 indexing correction.**

Independent Python construction verified:

| Property | Result |
|---|---|
| \(223\) prime and \(223\bmod4=3\) | PASS |
| Matrix dimensions | \(224\times128\) |
| Positive entries per column | 112 |
| Negative entries per column | 112 |
| Column sums | All zero |
| Gram matrix | \(Z^\top Z=224I_{128}\) |
| Distinct column pairs | 8,128 |
| Pairs with counts \((56,56,56,56)\) | **8,128/8,128** |
| Walsh-coordinate realization in dimension 256 | PASS |

### Both polarity conventions

Under \(\sigma=+1\), the true target column produces a positive expected signed contrast, and its corresponding menu group is the unique low-variance group.

Under \(\sigma=-1\), the true column produces a negative expected signed contrast. Its corresponding menu group is the unique high-variance group. Selecting the maximum contrast is therefore consistent with the intended error event.

For each rival, agreement and disagreement partitions are disjoint. Their independent Gaussian observations establish independence of \(U_j\) and \(D_j\). Independence across different rivals is unnecessary for the union bound.

### Exact survival evaluation

I independently implemented the finite Gamma sum in EC:226 and evaluated the original conditional Gamma integral by numerical quadrature at 80-digit precision.

| Quantity | Independently reproduced value |
|---|---:|
| \(1-S_{112}(52)\) | 0.04515357497735283628 |
| \(S_{56}(52)\) | 0.34942511516722464301 |
| \(F_{56,56}(e^{-0.8})\) | 0.00163154136749901146 |
| Positive-polarity error upper bound | 0.11755646931763386088 |
| Averaged cube upper bound | **0.05959400534256643617** |

The finite-sum and quadrature evaluations agreed within \(6\times10^{-81}\).

Therefore,

\[
\boxed{
d^\star_{\rm cube}(224)
\le0.05959400534256644
<0.059595.
}
\]

The central analytical separation is confirmed.

\[
\boxed{
d^\star_{\rm cube}(224)
<0.059595
<r_A(0.9)
<0.330899
<d^\star_{\rm menu}(224).
}
\]

The guaranteed margins exceed \(0.0493\) and \(0.2219\), respectively.

---

## 6.3 Step 3 — Delayed payback, Fano and tightened brackets

### Part (a)

The independently calculated matched-control risk is

\[
a_0(128)=0.49322263316545029034.
\]

Consequently,

\[
0.3528881545444260
\le G/\Delta
\le0.3842766995189686.
\]

Both endpoint calculations give

\[
1+\left\lfloor\frac{1}{G/\Delta}\right\rfloor=3.
\]

**Result:** Exact optimal-frontier payback \([3,3]\) confirmed. See P1-14 for the individual-policy proof qualification.

### Part (b)

| \(C\) | Original simplified Fano bound | Exact binary-entropy Fano bound |
|---:|---:|---:|
| 80 | 0.098812562083 | **0.114883605549** |
| 87 | 0.069958661265 | 0.092260177541 |
| 95 | 0.036982774616 | **0.067670357027** |

Both \(C=80\) strict-win conclusions are correct. The stronger independently derived materiality result is documented in P0-R2-03.

### Part (c)

| Witness | Exact budget | Verified certificate |
|---|---:|---|
| \(H=11\) | 1,149 | \(d^\star_{\rm menu}\ge0.069738771932>0.066249\) |
| \(H=64\) | 224 | \(d^\star_{\rm cube}<0.059595<e\) |
| \(H=193\) | 95 | \(d^\star_{\rm cube}\ge0.067670357027>0.066249\) |

Monotonicity with respect to direct capacity correctly rules out cube victory for the fixed archive through \(H=64\).

**Verified full-inheritance brackets**

\[
\boxed{H^\star_{\rm menu}\in[2,11],\qquad
H^\star_{\rm cube}\in[65,193].}
\]

These tighten the original \([2,156]\) and \([27,220]\) brackets. Neither pair identifies the exact first-win horizon.

---

## 6.4 Transfer-risk sensitivity

| Quantity | Verified value |
|---|---:|
| \(F_{15,15}(e^{-0.8})\) | 0.06624852258881858 |
| \(F_{16,16}(e^{-0.8})\) | 0.05994250270213490 |
| Zero-mean \(r_A(0.9)\), \(M=48\) | 0.10326066259239349 |
| Original \(r_A(0.9)\), \(M=48\), lower | 0.10894593364648175246 |
| Original \(r_A(0.9)\), \(M=48\), upper | 0.10894593364648175252 |
| Analytical interval width | \(6.170552116619\times10^{-20}\) |
| \(r_A(0.9)\), \(M=12\), upper | 0.10923866653787686 |
| Gaussian CVaR gap \(\Delta\) | 0.83059670210772448 |

The zero-mean sensitivity in S06:31 is correct at the displayed precision.

---

## 6.5 Theorem 5 finite-budget depth calculation

Recomputed from

\[
A_0=\frac{1+\cosh(b)^{-a}}2,\qquad
K_T=2e^{1/8}(1+2b\sqrt T),
\]

and

\[
P_e\le\min\{1,127(K_TA_0^n)^M\}.
\]

| \(r_s\) | \(K_TA_0^n\) | \(M=12\) upper bound | \(M=48\) upper bound |
|---:|---:|---:|---:|
| 2 | 1.418246279 | 1 | 1 |
| 4 | 0.529830148 | 0.062150370868 | \(7.283896\times10^{-12}\) |
| 8 | **0.366903165** | **0.000755824946** | **\(1.593213\times10^{-19}\)** |
| 16 | 0.404019900 | 0.002402352925 | \(1.626058\times10^{-17}\) |
| 32 | 0.709874040 | 1 | \(9.130737\times10^{-6}\) |
| 64 | 1.964958602 | 1 | 1 |
| 128 | 5.755219296 | 1 | 1 |

The minimizing depth \(r_s=8\) is verified. The \(M=12,r_s=16\) printed precision defect is recorded in P1-12.

---

# 7. Other Round-2 mathematical additions

| Result | Verification |
|---|---|
| Remark 1 balanced orthogonal columns | PASS. Balance and orthogonality imply four equal sign counts, requiring \(4\mid n\). |
| Balanced-column rank restriction | PASS. All columns belong to \(\mathbf1^\perp\), dimension \(n-1=31\) at \(n=32\), precluding 128 mutually orthogonal columns. |
| Balanced fourth-moment expression | PASS. The cumulant calculation gives \(T^3(T+1)(1-\gamma_{\rm col}^2)/[(T+2)(T+3)]\). |
| Single-task agreement probabilities | PASS. Exact agreement \(2^{-n}\), agreement up to sign \(2^{1-n}\). |
| Corollary 1 conditional exponent | PASS. Both fixed-sign affinity and tilted-overlap arguments give \((r-1)\log\cosh(b)/(4r)\). |
| Corollary 1 rare-event proof | PASS. EC:154 correctly establishes that the complement contributes \(o(\mathbb E_XP_e(X))\). |
| Uniform innovation counterexample | PASS. At \(\kappa=9/5,r=6\), \(a=5/2,V=1/5,aV=1/2\). |
| Working-Gamma skew consequence | PASS. Raw coefficient vanishes and corrected bias begins at \(+t/2\). |
| Known-scale continuous optimum, \(B=256\) | PASS. Approximately 22.1. |
| Invariant continuous optimum, \(B=256\) | PASS. \(13.6873125393\). |
| Fixed-signal optimum, \(b=0.25\) | PASS. \(16.1666550849\), exponent \(0.006829759118\). |
| Fixed-signal optimum, \(b=0.40\) | PASS. \(10.2566009335\), exponent \(0.016010391690\). |
| Two-world minimax CVaR floor | PASS. \(0.09702283392025518\). |

### Study 3 posterior scoring

The following formulas agree with the actual likelihood implementation.

\[
\ell_{m,+}=n_mb-S_m\sinh b,
\]

\[
\ell_{m,-}=(N-n_m)b-(S_{\rm tot}-S_m)\sinh b,
\]

\[
q_m=\sum_kp_{k,-}+p_{m,+}-p_{m,-}.
\]

The unrestricted cube likelihood updates also agree with the Gaussian observation model. Independent checks against direct Gaussian log-density calculations confirmed the posterior formulas.

The constructive upper bound

\[
\min\left\{
a_0(L),\frac L2F_{\nu,\nu}(e^{-2b})
\right\},
\qquad
\nu=\lfloor C/L\rfloor-1,
\]

is correct when \(C\ge2L\), with the matched comparison available otherwise.

The implementation tolerances in EC:341 remain incorrect. The authoritative definitions are `src/metaprior_study3/controls.py:13–14,157–174,205–215,275–288` and `docs/study3_preregistration.md:103,127`.

---

# 8. Full regenerated-table and ledger audit

An in-memory evaluation of the table generator reproduced all seven generated `.tex` files byte-for-byte. Table 5 is separately maintained and was inspected directly.

| Table | Verified coverage | Result |
|---|---|---|
| T1 | 30 exact rational scores, six winners, tie-sensitive Laplace comparison | PASS |
| T2 | Six direct risks, confidence intervals, two crossings, archive enclosure width and minimum margins | PASS |
| T3 | Ten rows, 70 statistics, three scale regimes, recall and RMSE | PASS |
| T4 | Twelve rows, 60 displayed call-count and numerical statistics | Numerical PASS. Pool-label defect in P0-R2-02. |
| T5 | Study order 3 → 1 → 2, distinct outcome columns, budgets and summary claims | Structural PASS. P1-04 and P0-R2-04 remain. |
| EC.1 | All 29 stochastic risks, errors, calls, estimates and 58 CI endpoints | PASS |
| EC.2 | Nine selected rows, 36 real-valued intervals and 18 payback brackets | PASS |
| EC.3 | All 17 comparator rows, margins, estimates, standard deviations, limits and decisions | FAIL outward rounding. |

### EC.3 exact inward-rounding corrections

GEN:816 uses nearest rounding for one-sided upper limits. Each affected entry must increase by \(0.00001\).

| ID | EC3 line | Class Student \(U\) | DAG \(U\) | Bootstrap \(U\) |
|---:|---:|---|---|---|
| 1 | 11 | .00485 → .00486 | — | .00486 → .00487 |
| 2 | 12 | .00358 → .00359 | .00828 → .00829 | — |
| 3 | 13 | — | .00060 → .00061 | .00206 → .00207 |
| 4 | 14 | .00191 → .00192 | .00097 → .00098 | — |
| 6 | 16 | .00212 → .00213 | — | .00194 → .00195 |
| 7 | 17 | — | — | .02460 → .02461 |
| 9 | 19 | .08404 → .08405 | — | — |
| 10 | 20 | .08962 → .08963 | .11526 → .11527 | .08943 → .08944 |
| 12 | 22 | .06810 → .06811 | .10228 → .10229 | .06785 → .06786 |
| 13 | 23 | — | .09751 → .09752 | — |
| 14 | 24 | — | — | .08615 → .08616 |
| 15 | 25 | .12909 → .12910 | .20647 → .20648 | .12982 → .12983 |
| 16 | 26 | .08187 → .08188 | — | .08119 → .08120 |
| 17 | 27 | .00008 → .00009 | .00118 → .00119 | — |
| **Total** | | **10** | **8** | **9** |

The remaining 24 endpoints already round outward. No correction changes a pass/fail decision.

Row 6's `Depth Schedule (8,16,16)` label is correct. Row 7's data-selected status and row 14's timed-primary exception are correctly disclosed.

### Study 3 complete ledger replay

| Quantity | Verified |
|---|---:|
| Stochastic risks | 29 |
| Draws per risk | 16,384 |
| Total evaluated regret indicators | 475,136 |
| Charged target calls | 163,053,568 |
| Failed draws | 0 |
| Advance rows | 240 |
| Delayed rows | 240 |
| Named-policy advance rows | 90 |
| Analytical advance rows | 90 |
| Matched two-group rows | 60 |
| Gain / loss / unresolved | **48 / 77 / 115** |
| Exact Hoeffding half-width | 0.014674378368306725 |
| Primary minimum supported gain | 0.282385547360 |
| Sensitivity minimum supported loss | 0.055697336528 |
| IID cube minimum supported loss | 0.052401438091 |

The compact-count replay reproduced the official Study 3 summary and Markdown report. Protocol, producer, freeze and run digests agree.

**Reproducibility limitation:** The official raw cluster shards are absent from the local result directories. The audit independently verifies the compact-ledger calculations and published values. It cannot independently certify a new replay from those unavailable raw shards.

---

# 9. Citation and bibliography verification

**Result: PASS, with one metadata-source limitation disclosed below.**

## 9.1 Mechanical reconciliation

| Check | Result |
|---|---:|
| Unique BibTeX entries | 38 |
| Unique compiled bibliography entries | 38 |
| Unique cited keys | 38 |
| Citation-key occurrences | 84 |
| Missing entries | 0 |
| Orphan bibliography entries | 0 |
| Duplicate keys | 0 |
| EC.4 reference families | 15 |
| Distinct works cited in EC.4 | 33 |
| Additional works cited elsewhere | 5 |

The five references outside EC.4 are `ankenman2010`, `rockafellar2000`, `lu2022oak`, `agrawal2023`, and `vanpeteghem2014`.

## 9.2 Newly added references

### `kaufmann2016` — PASS

`paper/references.bib:390–398`, `paper/main.bbl:114–118`, EC:215.

- Emilie Kaufmann, Olivier Cappé and Aurélien Garivier.
- *Journal of Machine Learning Research* **17**(1), 1–42, 2016.
- The journal record does not display a journal DOI.
- Lemma 1 supports the adaptive change-of-measure inequality used in Proposition 4.

Verified against the [official JMLR publication record](https://jmlr.org/papers/v17/kaufman16a.html) and [original paper, page 7](https://jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf#page=7).

### `nitinawarat2013` — PASS

`paper/references.bib:400–409`, `paper/main.bbl:168–173`, `paper/sections/02_literature.tex:9`, EC:403.

- Sirin Nitinawarat, George K. Atia and Venugopal V. Veeravalli.
- *IEEE Transactions on Automatic Control* **58**(10), 2451–2464, 2013.
- DOI [10.1109/TAC.2013.2261188](https://doi.org/10.1109/TAC.2013.2261188).
- Controlled sensing and adaptive multihypothesis testing are accurately attributed.

Verified against the [University of Illinois publication record](https://experts.illinois.edu/en/publications/controlled-sensing-for-multihypothesis-testing/) and [original article](https://vvv.ece.illinois.edu/papers/journal/niti-atia-veer-tac-2013.pdf).

## 9.3 Table EC.4 — All 15 families

| EC line | Reference family | Attribution |
|---:|---|---|
| 375 | Breslow–Lin, Lee–Nelder, Ning et al. | PASS |
| 377 | Katsevich | PASS |
| 379 | Chow | PASS |
| 381 | Wang–Chen, Goos et al. | PASS |
| 383 | Binois et al. 2018/2019, Sun et al. | PASS |
| 385 | Lanteri et al., Li et al. | PASS |
| 387 | Hong et al., Hong–Jiang | PASS |
| 389 | Hu et al., Liu et al., Keslin et al. | PASS |
| 391 | Goh–Hall | PASS |
| 393 | Bertsimas et al., both 2006 works | PASS |
| 395 | Peng–Chen | PASS |
| 397 | Khayyer et al. | PASS |
| 399 | Troop et al. | PASS |
| 401 | Barendse, He et al., Patton et al., Dimitriadis–Bayer | PASS |
| 403 | Kaufmann et al., Nitinawarat et al., offline BAI, Cohen–Zhao, Rothery et al. | PASS |

The original scaled-Dirichlet attribution agrees with [Chow's equations (2.4)–(2.6)](https://arxiv.org/pdf/2201.11013#page=5). The scheduling benchmark attribution agrees with the [official Ghent University data catalogue](https://www.projectmanagement.ugent.be/research/data). The recent scheduling, PQL and ES references agree with the [Peng–Chen article](https://www.sciencedirect.com/science/article/abs/pii/S0926580526001986), [Statistica Sinica publication record](https://www3.stat.sinica.edu.tw/statistica/J36N3/J36N311/j36N311.html), and [Barendse journal record](https://academic.oup.com/jfec/article/24/2/nbag003/8530607).

**Metadata limitation:** The Katsevich journal DOI endpoint was inaccessible during the live check. The article's existence and skew-correction context are independently supported by its [preprint](https://arxiv.org/abs/2306.07262). Final journal pagination and DOI were reconciled against the archived Crossref response at `workflow/04_revise/batch_001_r1_truth_and_3ref/bib_api_verification.json:902–915`.

No fabricated citation or established substantive misattribution was identified.

---

# 10. Compiled LaTeX and OR format verification

The current `paper/main.pdf` and `paper/snapshots/main_round2.pdf` have identical SHA-256 hashes.

`cda71f60593ebd68f16e81c156c60dacc291cb7d0de5fb9c053974fd1cde28da`

| Requirement | Actual | Result |
|---|---:|---|
| `informs4`, `opre,dblanonrev` | Present | PASS |
| Main body ≤30 pages | 29 | PASS |
| References | Pages 30–32 | PASS |
| EC ≤ main body | 20 pages, physical pages 33–52 | PASS |
| Total PDF pages | 52 | PASS |
| Abstract ≤200 words | **206 TeXcount words** | **FAIL** |
| Abstract paragraphs | 1 | PASS |
| Abstract display equations | 0 | PASS |
| Abstract citations | 0 | PASS |
| Unique labels | 95 | PASS |
| Cross-reference occurrences | 270 | PASS |
| Undefined references | 0 | PASS |
| Undefined citations | 0 | PASS |
| Multiply defined labels | 0 | PASS |
| BibTeX warnings | 0 | PASS |
| Overfull boxes greater than 5 pt | 0 | PASS |
| Maximum overfull box | 0.70654 pt | PASS |

The existing `paper/main.log:1043` records the single minor overfull box. Lines 821–829 and 1078 record font-size substitutions. No severe overflows were found.

`paper/main.blg:43` records zero BibTeX warnings.

### Theorem and proposition numbering

| Compiled number | Result | `main.aux` line |
|---|---|---:|
| Theorem 1 | Sign-reversal floor | 68 |
| Theorem 2 | Acquisition crossover | 85 |
| Theorem 3 | Known-scale weak signal | 97 |
| Theorem 4 | Invariant weak signal | 99 |
| Theorem 5 | Fixed-signal error | 107 |
| Proposition 1 | Acquisition frontiers | 75 |
| Proposition 2 | Joint-mode bias | 124 |
| Proposition 3 | Decision boundary | 130 |
| Proposition 4 | Post-study full-class separation | 144 |

Sequential numbering is correct. Figure 1 correctly identifies Proposition 1 and Theorem 2. The \(H=26\) part-level attribution qualification is covered by P1-15.

The contract's historical theorem and equation numbers should be interpreted through the compiled labels. The historical references in GEN:288 and GEN:494 are source comments and do not appear in the rendered paper.

Because this was a strictly read-only audit, I inspected the existing production log, bibliography and PDF without invoking a compilation that would rewrite auxiliary files.

---

# 11. Final disposition

The following conclusions survive independent verification:

- The frozen scientific implementation remains unchanged.
- The Round-1 Study 1 scale-regime and VaR/RMSE corrections are numerically sound.
- Proposition 4's central deterministic separation is valid.
- The tightened full-inheritance brackets and delayed optimal-frontier payback are valid.
- All 50 finite registered two-group cells admit the reported material direct advantage.
- The Study 2 failure and permanent confirmation exclusion are supported by the frozen evaluation.
- The 38-reference bibliography and compiled cross-references reconcile.
- Main-body and Electronic Companion length limits pass.

**Submission readiness remains blocked.** The required corrections concern manuscript truth, mathematical quantifiers, numerical reporting, governance disclosures, and presentation-generator rounding. None requires modifying frozen scientific code, reopening confirmation classes, or extending experimental seeds.

```text
P0_COUNT: 5
P1_COUNT: 16
VERDICT: FAIL
```