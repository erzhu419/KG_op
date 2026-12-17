paper_full_textonly(2).txt文档references(2).bib文档

Please respond strictly in English.

Thank you for an exceptionally rigorous blind *Operations Research* referee report (`OR_Blind_Referee_Report.md`). We have completed a comprehensive **Round 3 revision** addressing **all six `P0` blockers (`P0.1`–`P0.6`)**, every pure-mathematical and existing-ledger `P1` (`P1.1`–`P1.4`, `P1.6`, `P1.9`, `P1.10`, `P1.11`), and every `P2` item—without rerunning any locked confirmation simulations and while keeping the main body strictly within the 32-page *Operations Research* limit (31.x main-text pages excluding References).

Attached are the revised flattened LaTeX manuscript (`paper_full_textonly.txt`) and `references.bib`.

### Concise Delta Summary of Round 3 Revisions
1. **`P0.1` (Fixed 99.35% portfolio attribution)**: Abstract, §1.1, §7.3, and §8.1 now unambiguously attribute the `99.35%` point estimate to the **secondary expanded priority-allocation portfolio (`16` eligible sites, `b=4, H=3,650`)**, keep `99.41%` out of the abstract, explicitly state the primary safety-buffer combined test was unmet, and note that the nominal residual interval `[-14,094.4, +7,821.2]` does not establish practical equivalence.
2. **`P0.2` (Added Theorem 4 — Residual Economic Value of Refitting Under Matched Inspection, §6.4 & EC.2.4)**: Proved your exact closed-form residual-value identity $C(FI) - C(TI) = C_f + \sum_j \delta_j w_j$ with $w_j = v_j(\beta_j^I - \alpha_j^I) + c_j(m_j^W - m_j^C)$, interaction $J$, and Corollary 3 lower bound under support-bounded certification ($v_j(1-p_j) + c_j p_j[\log(p_j/\alpha_j)]_+/\log(1+g_j/B_{s,j})$, collapsing to $v_j$ when certification abstains and $p_j \le \alpha_j$ when $g_j \le 0$). Verified the $M=64$ binary-anchor calculation ($v = 4{,}096 \to w = 35.289$, raising the refitting hurdle $116.1\times$ from $0.00649$ to $0.754$ expected errors), directly connecting Sections 3–4, Section 6, and Study 2's B/E/P and coarse-batching ($b=16$) regimes, and revised §8.1 around this criterion.
3. **`P0.3` (Three-level FWER conditioning & binary pooled monotonicity proof, §2.3, Table 1, Theorem 3, §5.3, EC.1.5)**: Explicitly separated unconditional FWER, FWER conditional on $\sigma(\hat s)$, and FWER conditional on the full fitting transcript $\cF_{\mathrm{fit}}$; included the exact monotonicity/negative-covariance proof that the fixed binary pooled candidate achieves $\Prob(\text{any false change} \mid \hat s = s) \le M e^{-\ell l_{\mathrm{ov}}} \le M/(1+M^2)^2 < 0.05$ while forfeiting transcript-conditional FWER and Theorem 3's conditional miss bound.
4. **`P0.4` (Closed DES support-law equations against frozen implementation, §6.1–6.2, EC.2.2, EC.5.1)**: Documented the exact verified equations from the simulator: store regular order $q_{it} = [T_i - I_{it} - P_{it}]_+$, emergency rush $e_{it} = \min\{\bar e_i, [\theta_i^{\mathrm{em}} - I_{it}]_+\}$ (age-$0$, delivered at period close), DC production with cross-docking, largest-remainder proportional rationing with period-rotated tie-breaking, static once-only buffer increment, runtime support assertions (`0` violations across `22.09M` confirmation trajectories), and Lemma 1 coarse envelope on the $w=2$ fast control.
5. **`P0.5` (Reconciled both numerical mysteries, §5.3, EC.4.2, §7.4)**: (a) Explicitly documented Study 1 Panel D's true-gap-weighted loss $(x/M)(\Delta_j/\Delta) = 1{,}024$ per weak coordinate (`998.0 + 342.65 = 1,340.65` and `1,122.0 + 342.26 = 1,464.26`); (b) Reconciled all `12` active $H=36{,}500$ certified cells (`14,336` post-fit on all `6` B cells -> `14,848` total with $512$-pair fit in expanded B & original B $b=16$, `14,464` with $128$-pair fit in original B $b=1,4$; `4,096` post-fit on all `6` P cells -> `4,352` expanded / `4,608` original).
6. **`P0.6` (Calibrated certification economic scope, §6.2, §7.4, §8.1)**: Removed "futile" / universal-impossibility language and explicitly showed the $1.386\times$ cap-ratio calculation ($\log(0.5/\alpha)/\log(0.1003/\alpha) = 1.386 < 2$) distinguishing incompatibility with the chosen planning cap from universal unprofitability.
7. **`P1` & `P2` closures**: Integrated exact selected-pooled binary risks (`216.924`, `494.588` vs. fixed `167.552`, `373.900`, `P1.1`); added the disagreement-conditioned exponential-chord fitting bound (`35,284 -> 2,853`, `179.12 < 182.58`, `P1.2`); stated the CP stress formula (`0.003125`, zero-error floors `737.31 / 5,898.45`), both ablation orders (`51.164` interaction), and the affine known-null factor (`P1.3`); fixed Theorem EC.2's skipped-branch qualification and Theorem EC.1's LP wording (`P1.4`); reported the exact 3 discordant roots (`+17,135.85`, `+9,152.70`, `+11,237.94`, `0%` mass below `784.197`, unseen-outcome caveat, `P1.6`), `3.10x--3.29x` measured-CPU price scaling & exact `54`-cell winner breakdown (`P1.9`), sharper 4-tradition literature positioning (`P1.10`), first-order minimax constant remark (`P1.11`), Proposition 2's $|\mu|=\Delta_{\mathrm{crit}}$ boundary proof, Proposition 1's `h^*=0` & arbitrary-action inequality, and disambiguated symbols ($D_{\mathrm{KL}}, \theta_i^{\mathrm{em}}, f_{\mathrm{fit}}, f_{\mathrm{rush}}$).

### Focused Re-Review Request
1. Verify cleanly whether **every one of `P0.1`–`P0.6`** is now closed (and flag immediately if ANY mathematical flaw, inconsistency, or residual `P0` remains in Theorem 4 or any revised proof/claim!).
2. State your updated blind *Operations Research* editorial recommendation (`Accept`, `Minor Revision`, `Major Revision`, or `Reject & Resubmit`) and list ONLY remaining genuinely high-leverage items (distinguishing manuscript-only fixes from items that would require new simulation studies in a future revision).

**One P0 remains in §7.3, line 658.** Theorem 4’s identity is correct, but the best static rule need only satisfy $\sum_j\delta_jv_j\ge0$. It can still be wrong at individual sites, and $\sum_j\delta_jw_j$ can be negative. The claim that refitting must add at least the fitting fee does not follow. I’m checking whether the submitted tables give a direct counterexample and whether the same issue affects the batching claim.

**P0.5 needs one more check against the locked records.** The corrected weak-site loss adds up, but the stated binary design implies at least 375.55 expected clean sampling cost, versus 342.65 reported over 512 roots. I verified the discrepancy using the exit-time distribution. Please preserve the locked runs. The first check is the actual gap vector, barriers, and paid fitting and inspection counts.

# Round 3 — Focused Blind Re-Review

## 1. Executive verdict

**Updated editorial recommendation: Major Revision**, upgraded from **Reject & Resubmit**.

Round 3 materially improves the manuscript’s prospects at *Operations Research*. Theorem 4 supplies the missing mathematical connection between the theoretical and operational components. The revised treatment of pooled reuse, economic certification, and empirical attribution is considerably stronger.

However, **I cannot sign off on all six P0 closures.** Two substantive issues remain, including a newly identified numerical discrepancy in Study 1.

| Blocker | Verdict | Assessment |
| --- | --- | --- |
| P0.1 | **CLOSED** | Correct portfolio attribution and appropriately qualified inference |
| P0.2 | **OPEN** | Theorem 4 is algebraically correct, but its principal empirical application contains a false implication |
| P0.3 | **CLOSED** | Three conditioning levels and binary pooled-reuse argument are sound |
| P0.4 | **SUBSTANTIVELY CLOSED** | Support argument repaired, with a minor initialization correction remaining |
| P0.5 | **OPEN** | Certified-cell accounting reconciled, but Panel D sampling expenditure remains inconsistent with the stated design |
| P0.6 | **CLOSED** | Planning-cap incompatibility is correctly distinguished from universal unprofitability |

The assessment below is based on the revised manuscript, bibliography, and previous referee report. I independently checked the mathematical identities and numerical implications. The underlying simulation records and compiled page count were unavailable for independent verification.

---

## 2. Remaining P0 blockers

### P0.2 — Theorem 4 is correct. Its application in §7.3 is mathematically invalid.

**Locations:** §6.4, lines 525–540; §7.3, lines 656–660; §8.1, line 774; EC.2.4.

#### A. The theorem itself passes

I independently recover

$$
C(FI)-C(TI)=C_f+\sum_j\delta_jw_j,
$$

with

$$
w_j=v_j(\beta_j^I-\alpha_j^I)
+c_j(m_j^W-m_j^C).
$$

The interaction identity is also correct.

The binary-anchor calculation checks out.

| Quantity | Independently calculated |
| --- | --- |
| $\alpha^I$ | $3.449934\times10^{-6}$ |
| $\beta^I$ | 0.00770732 |
| $m^C$ | 59.99926 |
| $m^W$ | 153.34293 |
| $w$ | 35.28880 |
| Refitting hurdle multiplier | 116.0708 |

This is a worthwhile addition to the paper.

#### B. The fatal implication appears in §7.3, line 658

The manuscript states:

> Transfer already identifies the best static rule ($\delta_j\ge0$), so by [Theorem 4] refitting adds at least $C_f$.

This implication is false.

Static optimality establishes, at most,

$$
\sum_j\delta_jv_j\ge0.
$$

It establishes neither coordinatewise nonnegativity of $\delta_j$ nor

$$
\sum_j\delta_jw_j\ge0.
$$

**The manuscript’s own reported results disprove its coordinatewise premise.**

From §7.1, §7.2, §7.3 and EC.5.1:

- B1 and B2 disagree on 16 networks.
- Their respective Hamming distances from the evaluation-estimated optimal signs are 10 and 16.
- Refitting selects B2 on three of 64 roots.

Consequently, B2 corrects five B1 mistakes while introducing eleven others. The empirical $\delta_j$ is therefore negative on five networks.

The economic implication can fail even when every $w_j$ lies between zero and $v_j$. Consider

$$
v=(2,1),\qquad \delta=(1,-1),\qquad w=(0,1).
$$

Then

$$
C(F)-C(T)=C_f+1,
$$

whereas

$$
C(FI)-C(TI)=C_f-1.
$$

Refitting becomes profitable after inspection whenever $C_f<1$, despite transfer being statically optimal.

**Required fix — manuscript only.** Replace the claimed theorem implication with an empirical observation. Add a sufficient-condition corollary establishing when static rankings survive matched inspection, for example when $w_j=\lambda v_j$ for a common $\lambda\ge0$.

#### C. The certification interpretation conflates two distinct quantities

Define

$$
L_j^W=v_j\beta_j^I+c_jm_j^W,\qquad
L_j^C=v_j\alpha_j^I+c_jm_j^C.
$$

Then

$$
w_j=L_j^W-L_j^C.
$$

Corollary 3 lower-bounds $L_j^W$. It does not directly lower-bound $w_j$.

On the binary anchor, these quantities are respectively 37.7029, 2.4141, and 35.2888.

If certification declines a wrong fallback without sampling, then $L_j^W=v_j$, while

$$
w_j=v_j-L_j^C.
$$

Both orientations declining without sampling guarantees $w_j=v_j$.

**Required fix — manuscript only.** Define $w_j$ consistently as the *incremental expected cost of a wrong relative to a correct fallback*. Remove the unconditional suggestion that certification restores refitting value.

#### D. The batching mechanism remains unestablished

Line 660 claims Theorem 4 predicts that coarser batching increases $c_j(m_j^W-m_j^C)$.

The theorem contains no such comparative-statics result. Batching can simultaneously change stopping counts, switching probabilities, and terminal operating losses.

At $H=3,650$, expanded P changes from

$$
FI-TI=-4,022
\quad\text{to}\quad
-17,454
$$

between $b=4$ and $b=16$.

The observed difference of $-13,432$ requires attribution.

**Required fix — existing-ledger reanalysis.** Decompose the difference at each batch size into fitting expenditure, incremental inspection expenditure, and terminal operating cost, following the excellent decomposition already supplied for primary B in §7.2.

Until that decomposition is available, describe the batching result as an observed association consistent with the identity.

---

### P0.5 — A new Panel D sampling-cost discrepancy

**Locations:** §5.3, line 425; EC.4.2, line 1180.

The corrected terminal-loss arithmetic is valid:

$$
499(1024)/512=998,
\qquad
561(1024)/512=1122.
$$

The twelve active certified cells also reconcile completely.

However, the newly disclosed sampling expenditures expose a further problem.

Using the stated binary barriers $(u,l)=(12,31)$, the manuscript’s own Wald formula gives

$$
e_\mu=\frac{t^{31}-t^{43}}{1-t^{43}},
\qquad
m_\mu=\frac{12-43e_\mu}{\mu},
\qquad
t=\frac{1-\mu}{1+\mu}.
$$

| True gap | Expected visits per correctly fitted site |
| --- | --- |
| 0.05 | 212.6147 |
| 0.20 | 59.9993 |

With 32 sites of each type and the registered 665-block fit, expected clean sampling expenditure is at least

$$
0.04[665+32(212.6147+59.9993)]
=\boxed{375.546}.
$$

The manuscript reports **342.65**.

This discrepancy is approximately **14.5 standard errors** under the stated binary design. An independent exit-time Chernoff calculation gives a lower-tail probability below $4\times10^{-51}$ for the reported rounded mean under that design.

There is a particularly informative diagnostic.

| Hypothesized true-gap configuration | Expected clean sampling cost |
| --- | --- |
| 32 sites at 0.05, 32 at 0.20 | 375.546 |
| 32 sites at 0.05, 32 at **0.35** | **342.633** |
| Manuscript | **342.650** |

The second configuration would also preserve the portfolio-average gap of 0.20. This is a compelling lead for checking the frozen configuration, although it does not establish which configuration was actually run.

**Required fix — existing-ledger verification.** Recover the actual gap vector, exception-mask law, fitting count, stopping barriers, and stage-specific paid observations. Recompute the loss decomposition directly from root-level records.

Also qualify the 64.50% analytical family false-change probability as conditional on 32 correctly fitted weak coordinates. With one weak-coordinate mismatch, the corresponding probability across the remaining 31 is approximately 63.33%.

**Do not rerun locked simulations unless the records reveal an actual implementation defect.** A manuscript-level gap-label error could explain the discrepancy entirely.

---

## 3. Remaining high-leverage revisions

### A. Manuscript-only corrections

| Priority | Location | Required correction |
| --- | --- | --- |
| P1 | Theorem 3, lines 272–278 | Restrict the conditional miss guarantee to executions that actually enter Stage 2. The zero-sampling branch can retain a mismatch with probability one. |
| P1 | EC.3.4, Theorem EC.2, lines 1065–1069 | Trigger fallback when another test is required after $Q$ tests. An error-free aligned traversal can legitimately finish on test $Q$. |
| P1 | EC.2.2, line 953 | Replace $I_{i0}+P_{i0}=T_i$ with $I_{i0}+P_{i0}=T_i^{\mathrm{inc}}\le T_i^{(a)}$, consistent with incumbent initialization and the raised buffer target. |
| P1 | §1.1, §6.4 | Separate screened abstention from observed zero switches among actively inspected sites. The planning ceiling alone cannot explain all realized zero patches. |

The Theorem 3 qualification is substantive. For example, with opposite prototypes, $M=5,r=1,\Delta=0.2,x=26,\alpha_F=0.05$, the construction gives $y=1.04$ and $U_{\mathrm{tilt}}=27.778>x$. Zero sampling is selected, while the advertised miss bound is $b=0.48077$.

The minimax and economic risk results survive this correction.

### B. Existing-ledger analysis without new simulations

The highest-value addition is a compact EC table reporting the following quantities for expanded B, E, and P.

| Quantity | Purpose |
| --- | --- |
| $C_f$ | Isolate fitting expenditure |
| Incremental inspection expenditure | Identify the sampling mechanism |
| Incremental terminal operating cost | Identify the decision-quality mechanism |
| $FI-TI$ and $F-T$ | Measure inspected and static refitting value |
| $J$ with paired uncertainty | Quantify substitution |
| $b=4$ versus $b=16$ | Explain the batching result |

The existing primary-B decomposition provides the template. This addition would substantially strengthen Theorem 4’s empirical relevance without consuming significant main-text space.

### C. Future simulation studies

Only one future experiment would materially change my assessment of the contribution ceiling.

**Prospective validation of the residual-value decision criterion across independently generated catalogs.**

Estimate Theorem 4’s inputs using development information, freeze the resulting decision to transfer or refit, and evaluate that decision on independent catalogs against jointly tuned alternatives that include zero fitting.

This would establish whether the identity supports an actionable prospective decision.

I would **not** require this experiment for a carefully scoped minimax and economic-decomposition paper. I would require it before endorsing a general prescriptive methodology for selecting when to refit.

---

## 4. Final editorial recommendation

### **MAJOR REVISION**

The manuscript has crossed an important threshold since the previous review.

The known-gap minimax theory, exact coordinatewise benchmark, support-bounded certification analysis, and residual-value identity now constitute a coherent potential *Operations Research* contribution. The negative experimental outcomes are intellectually defensible within that contribution.

The outstanding concern is the distinction between possessing an exact accounting identity and demonstrating an economic decision principle. Section 7.3 currently overstates what the identity establishes, and Panel D still contains a serious reproducibility discrepancy.

**The single revision that would move this manuscript closest to Minor Revision is to complete the conditional economic interpretation of Theorem 4 and validate its component-level mechanisms using the existing ledgers.**

Once that is accomplished, the Panel D discrepancy is resolved, and the narrow proof qualifications are corrected, I would regard **Minor Revision as a realistic next-round recommendation without requiring additional locked confirmation experiments**.

The paper no longer needs a winning algorithm to justify publication. It needs an impeccably correct and empirically supported explanation of when paying for structural learning creates economic value.
