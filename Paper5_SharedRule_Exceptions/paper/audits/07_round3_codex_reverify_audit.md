# Track B1 — Round 3 Final Verification Audit

## 1. Overall verdict

**FAIL — P0 = 0 | P1 = 6 | P2 = 7**

The principal numerical results reproduce successfully. Theorem 4's algebra is correct, and the new analytical bounds survive verification. However, several mathematical interpretations, experimental specifications, and reproducibility claims still require correction.

No files were modified. All computations were deterministic, read-only checks.

## 2. Prior P1 closure

### Track B1

**17/20 fully closed, 2 partially closed, 1 open.**

| Prior findings | Status | Verification |
|---|---|---|
| B1-01–02 | PASS | Rate interpretation, binary-submodel restriction, zero-exposure formula |
| B1-03 | PARTIAL | Fit-only branch repaired. Zero-sampling branch remains insufficiently qualified. |
| B1-04–06 | PASS | Drift loss, pooled summation, stopped-event inequality |
| B1-07–09 | PASS | Continued observation assumption, reference correctness, asymptotic proof, FWER surcharge and skipped branch |
| B1-10–13 | PASS | Misspecification qualifications, comparator descriptions, tuning grids, Walsh geometry |
| B1-14 | PARTIAL | Empirical counts distinguished from analytical probabilities, but conditioning remains incomplete |
| B1-15–19 | PASS | LP ratios, absorption percentage, CPU reversals, break-even conventions, comparator and patch disclosures |
| B1-20 | OPEN | Historical replay verified. Anonymized raw replay deposit remains unavailable for independent verification. |

### Track B2

**5/5 closed.**

| Prior finding | Status |
|---|---|
| P1-1 — [Economics-of-selection taxonomy](https://arxiv.org/abs/2611.13451) | PASS |
| P1-2 — [Contextual regression](https://shenhaihui.github.io/research/papers/RSC2021.pdf), classification and benchmark provenance | PASS |
| P1-3 — Cumulative regret versus [best-arm identification](https://www.jmlr.org/papers/v17/kaufman16a.html) | PASS |
| P1-4 — [Inventory literature](https://publish.illinois.edu/xinchen/files/2014/09/perishableinventory.pdf) versus experimental design | PASS |
| P1-5 — Composite-null supermartingale terminology | PASS |

## 3. Round 3 mathematical verification

### Theorem 4 — Core proof PASS

Writing \(R_C=c_jm_j^C+\alpha_j^Iv_j\) and \(R_W=c_jm_j^W+\beta_j^Iv_j\), direct conditioning gives

\[
w_j=R_W-R_C,
\]

\[
C(F)-C(T)=C_f+\sum_j\delta_jv_j,
\]

\[
C(FI)-C(TI)=C_f+\sum_j\delta_jw_j,
\qquad
J=\sum_j\delta_j(w_j-v_j).
\]

All three identities passed symbolic verification. Corollary 3's corrected stopping-time argument and its lower bound on \(R_W\) are valid. Submateriality implies \(p_j\le\alpha_j\).

**Binary anchor — all requested values verified.**

| Quantity | Independent calculation |
|---|---:|
| \(\alpha^I\) | \(3.44993376\times10^{-6}\) |
| \(\beta^I\) | 0.007707320 |
| \(m^C\) | 59.999258 |
| \(m^W\) | 153.342926 |
| \(v\) | 4,096 |
| \(w\) | 35.288799 |
| \(C_f\) | 26.60 |
| \(C_f/v\) | 0.006494141 |
| \(C_f/w\) | 0.753780265 |
| Hurdle multiplier | **116.070826×** |

### Other analytical additions

| Check | Result | Independent verification |
|---|---|---|
| EC.1.2 disagreement bound | PASS | At \(\lambda=\operatorname{atanh}(m)\), \(\cosh\lambda-m\sinh\lambda=\sqrt{1-m^2}\). The conditional MGF bound is 0.99614210834. |
| Walsh example | PASS | 35,284 → 2,853 blocks, cost 114.12, risk bound \(179.119756<182.578249\). |
| EC.1.5 pooled FWER | PASS | Conditional negative covariance and the uniform Ville bound establish selected-rule FWER. |
| Selected pooled exact risks | PASS | 216.923778 and 494.588189 by independent finite summation. |
| Proposition 2 equality case | PASS | Zero-drift oscillation gives almost-sure termination. The opposing exponential tail and optional stopping establish infinite expectation. |
| Theorem EC.2 skipped branch | PASS | Correctly separated from the guarded branch. A distinct cap-boundary defect remains. |
| EC.5.1 DES | PARTIAL | Main operating equations and intervention parameters agree across all 64 networks and 576 store parameters. Remaining details appear below. |

## 4. Numerical reconciliation

| Check | Result |
|---|---|
| Panel D clean | \(998.0+342.647734=1,340.647734\) ✓ |
| Panel D one-flip | \(1,122.0+342.260391=1,464.260391\) ✓ |
| Certified inspection | 42 inactive and 12 active cells ✓ |
| Active B cells | 14,336 post-fit, 14,848 or 14,464 total ✓ |
| Active P cells | 4,096 post-fit, 4,352 or 4,608 total ✓ |
| Discordant roots 27, 31, 44 | +17,135.85, +9,152.70, +11,237.94 ✓ |
| Conditional excess beyond fitting fee | +11,724.633923 ✓ |
| Bootstrap omission probability | \((61/64)^{64}=4.630108\%\) ✓ |
| CPU multipliers for FI, Pooled, Local VA | 3.095012×, 3.215880×, 3.285648× ✓ |
| Tripled-price contrast | −22,240.67 including controller CPU |
| Winner counts | 20, 14, 9, 4, 4, 3, 0 under first-minimum tie-breaking |
| Primary VA patch distribution | 199 patches, 9 oriented sites, 125/73/1 ✓ |
| Expanded-P absorption | 99.35327% at \(b=4\), 99.40767% at \(b=1\) ✓ |

## 5. Remaining issues

Locations use the manuscript's section filename prefixes and source line numbers.

### P1 — Material corrections

| ID | Location | Finding and required correction |
|---|---|---|
| R3-01 | 04:49–51 | Theorem 3's conditional guarantees require actual Stage 2 execution. At \(M=5,r=1,\Delta=.2,x=27.5,\alpha_F=.05\), \(y=1.1\) yet \(U_{\rm tilt}=28.229642>x\). Frozen code returns no fit and zero visits. |
| R3-02 | EC03:56–60 | Falling back upon *reaching* \(Q\) invalidates the aligned bound. An aligned two-site cell with \(Q=4\) gives literal-policy risk exceeding 352.75 against a bound of 33.089. Frozen code correctly permits \(Q\) tests and rejects a request for \(Q+1\). |
| R3-03 | 05:48, EC04:32 | Panel D's true gaps are **0.05 and 0.35**, as confirmed by `study1_prereg.py:290–291`. The manuscript incorrectly gives 0.20 for the stronger half. The 64.50% family probability requires 32 correctly fitted weak sites. With 31, it is 63.33%. |
| R3-04 | 06:104–108 | Corollary 3 bounds \(R_W\), whereas \(w=R_W-R_C\). At the anchor, \(R_W=37.7029\) and \(R_C=2.4141\). Wrong-side abstention alone gives \(w=v-R_C\). State the additional conditions for \(w=v\). |
| R3-05 | 07:62 | Best static transfer implies only \(\sum_j\delta_jv_j\ge0\). It does not imply sitewise \(\delta_j\ge0\) or inspected cost exceeding \(C_f\). Archived estimates give \(\hat\delta_j=-3/64\) at networks 11, 16, 20, 22 and 29. Present the inspected ordering as an empirical finding. |
| R3-06 | EC05:45–48 | B1-20 remains open. Historical cluster task `t235130` confirms byte-exact report replay. The accessible archive lacks the 150 production JSONL ledgers, sealed decision rows, seed index, and 96 evaluation arrays with required headers. Supply a verifiable anonymized deposit or qualify its availability. |

### P2 — Precision and reporting corrections

| ID | Location | Required correction |
|---|---|---|
| R3-07 | EC01:119 | Replace fair independent tie-breaking with fixed or independent tie-breaking. Frozen code uses first-row priority. |
| R3-08 | EC02:19 | Use \(I_{i,0}+P_{i,0}\le T_i\). The safety-buffer intervention starts with incumbent stock. |
| R3-09 | EC05:7–15 | Specify four-decimal demand-mean rounding, \(\text{crossdock}=[\text{shipped}-\text{usable}]_+\), separate rotating FEFO loading order, and fast-control parameters. |
| R3-10 | 07:35, EC05:41 | The omission atom is verified. The exact observed zero-below-fee bootstrap count is unavailable in the archived summaries. Retain the atom and qualify the stronger assertion. |
| R3-11 | 07:64 | Theorem 4 does not establish batching monotonicity. Operating-cost changes explain 94.59% of the expanded-P advantage increase from \(b=4\) to 16. |
| R3-12 | 07:100 | Tripling normalized simulation charges gives −21,992.35. Retaining controller CPU gives the reported −22,240.67. Specify the convention. |
| R3-13 | EC05:41 | Disclose the winner tie-breaking convention. Thirteen cells have exact ties, including all nine expanded-E cells. |

## 6. Compilation, hygiene and reproducibility

| Check | Result |
|---|---:|
| Main-text pages | **32/32 PASS** |
| References begin | Page 32 |
| Electronic Companion begins | Page 35 |
| Total PDF pages | 54 |
| Undefined references | 0 |
| Undefined citations | 0 |
| BibTeX warnings | 0 |
| Cited and resolved bibliography entries | 22/22 |
| Unresolved PDF hyperlink targets | 0 |
| Double-blind, OOD or currency leaks | 0 |
| Overfull boxes | 0 |
| Generated table fragments reproduced byte-for-byte | 7/7 |
| Numerical verification ledger reproduced byte-for-byte | PASS |
| Embedded figure streams matched | 5/5 |
| Archived report checksum checks | 14/14 |
| `git diff --stat 17f64152 -- src/` | Empty |

The existing build was verified without recompilation under the read-only restriction. All 31 checked build-input fingerprints match, and `main.pdf` is byte-identical to `main_round3.pdf`. Only routine LaTeX font-substitution warnings remain.

**Final disposition — FAIL pending six P1 corrections.** The central economic findings and requested anchor calculations survive. No new simulation campaign is indicated by these findings.