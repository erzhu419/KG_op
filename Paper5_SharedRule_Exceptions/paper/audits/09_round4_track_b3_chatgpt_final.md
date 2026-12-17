paper_full_textonly(3).txt文档references(3).bib文档

Please respond strictly in English.

Thank you for an extraordinarily sharp Round 3 re-review (`Major Revision`). Every single point you raised—both remaining `P0` blockers (`P0.2`, `P0.5`), all four manuscript-only `P1`s, and the existing-ledger component decomposition (`Section 3B`)—turned out to be 100% genuine against our frozen code and locked archives. We have now completed a comprehensive **Round 4 revision** resolving **every single one** without rerunning any locked confirmation simulations and keeping main text strictly at **32.0 pages** (`Section 8.2` finishes cleanly at the bottom of page 32; `References` starts at the top of page 33; `0` warnings, `0` overfull boxes, `0` hyperlink anchor mismatches).

Attached are the revised flattened LaTeX manuscript (`paper_full_textonly.txt`, including the new `Table EC.3`) and `references.bib`.

### Concise Delta Summary of Round 4 Closures

1. **`P0.2` (Theorem 4 logic, $L_j^W$ vs.\ $w_j$, and empirical component decomposition — §6.4, EC.2.4, §7.3, §8.1, new Table EC.3)**:
   - **False implication removed (`P0.2B`)**: Removed the invalid deduction in §7.3 that static optimality implies $\delta_j \ge 0$ or $FI - TI \ge C_f$. Added **Theorem 4, Part 3** proving via the two-site counterexample $v=(2,1), \delta=(1,-1), w=(0,1)$ that static non-profitability ($\sum_j \delta_j v_j \ge 0$) does not imply $C(FI)-C(TI) \ge C_f$ in general, and establishing clean sufficient conditions ($w_j = \lambda v_j$ for common $\lambda \ge 0$, or coordinatewise $\delta_j \ge 0$ and $w_j \ge 0$). In §7.3, primary B's $FI - TI \ge C_f$ is now presented strictly as an empirical outcome (explicitly noting that B2 improves on B1 on $5$ networks—$11, 16, 20, 22, 29$, $\hat\delta_j = -3/64$—while worsening $11$ others), and we highlight that confirmation tranche 2 of expanded P (`H=3,650`) directly exhibits the static-to-inspected sign reversal ($F - T = +20{,}597 > 0$ yet $FI - TI = -4{,}456$ at $b=4$ and $-17{,}883$ at $b=16$).
   - **$L_j^W$ vs.\ $w_j$ cleanly separated (`P0.2C`)**: Defined $L_j^W \coloneqq v_j\beta_j^I + c_j m_j^W$, $L_j^C \coloneqq v_j\alpha_j^I + c_j m_j^C$, and $w_j \coloneqq L_j^W - L_j^C$ consistently as the *incremental expected cost of a wrong relative to a correct fallback*. In **Theorem 4, Part 4**, Corollary 3 now explicitly lower-bounds $L_j^W$ (binary anchor: $L^W = 37.703$, $L^C = 2.414$, $w = 35.289$); wrong-side abstention alone gives $w_j = v_j - L_j^C$, and only *both*-orientation abstention without sampling gives $w_j = v_j$. Removed the unconditional claim that certification restores refitting value.
   - **Batching mechanism & new `Table EC.3` (`P0.2D` + Section 3B)**: Removed the unsupported claim that Theorem 4 predicts coarser batching increases $c_j(m_j^W - m_j^C)$. Added **Table EC.3** (`ec_tab_study2_decomposition.tex`, built deterministically from locked `study2_confirm_report.json`) reporting $C_f$, $F - T$, incremental inspection cost $\Delta\mathrm{Insp}$, incremental terminal operating cost $\Delta\mathrm{Op}$, $FI - TI$ with archived nominal $95\%$ CIs, and $J$ (with conservative $3$-CI envelopes from archived CIs on $FI-TI, FI-F, FI-T$) across all $27$ expanded cells (plus the exact $25/27$ zero-residual check and two $H=365$ original-E exceptions). Crucially, your requested decomposition revealed that in expanded P (`H=3,650`), moving $b=1 \to 4$ ($-3{,}683 \to -4{,}022$) acts $100\%$ via incremental inspection cost ($-1{,}343 \to -1{,}681$, identical operating difference $-3{,}953$), whereas moving $b=4 \to 16$ ($-4{,}022 \to -17{,}454$, shift $-13{,}432$) is driven **$94.59\%$ by incremental terminal operating cost** ($-3{,}953 \to -16{,}657$, reflecting degraded coarse-batch VA recovery) and only $5.41\%$ by inspection cost ($-1{,}681 \to -2{,}408$; $98.76\%$ operating at $H=36{,}500$)!

2. **`P0.5` (Panel D sampling-cost mystery 100% solved — §5.3, EC.4.1–EC.4.2)**:
   - Your deduction was spot-on! Checking frozen `study1_prereg.py:290–291` confirmed that Panel D's unequal-gap law actually sets $32$ weak coordinates to $\Delta_j = 0.05$ and $32$ strong coordinates to **$\Delta_j = 0.35$** (preserving the portfolio-average gap $0.20$), so our earlier prose ("$32$ at $0.20$") was a pure manuscript gap-label error—ZERO implementation defect!
   - With $(0.05, 0.35)$, exact binary Wald moments at $(u,l)=(12,31)$ give $\E[\tau]=212.615$ (weak) and $34.286$ (strong), yielding exact expected clean sampling expenditure $0.04[665 + 32(212.615 + 34.286)] = 342.633$ ($\text{SE} = 2.236$), matching the locked `P5-113` empirical mean $342.648$ ($z = +0.01$)! On one-flip `P5-115`, conditional on the realized $265$ weak and $247$ strong flipped roots (implied by `CleanOnly` loss $3{,}988.0$), expected sampling expenditure is $346.927$ ($\text{SE} = 2.246$) vs.\ observed $342.260$ ($z = -2.08$), with $0$ strong-site mistakes across all $512$ roots ($561 \times 1{,}024/512 = 1{,}122.0$). Also explicitly qualified the $64.50\%$ family false-change probability as conditional on $32$ correctly fitted weak sites ($63.33\%$ across $31$ remaining weak sites under one weak flip).

3. **All 4 Manuscript-Only `P1`s + Companion Polish Closed**:
   - **Theorem 3 (§4.3 & EC.1.5)**: Restricted the conditional FWER and conditional miss guarantees strictly to executions entering Stage 2 ($U_{\mathrm{tilt}} < x$), explicitly noting the zero-sampling branch ($U_{\mathrm{tilt}} \ge x$) retains mismatches without sampling while preserving the unconditional risk bound $\min\{x, U_{\mathrm{tilt}}\}$.
   - **Theorem EC.2 (EC.3.4)**: Corrected cap fallback to trigger whenever *another test is required after $Q$ tests* (requesting test $Q+1$), matching the frozen implementation.
   - **Lemma 2 proof (EC.2.2)**: Updated initialization to $I_{i,0} + P_{i,0} = T_i^{\mathrm{inc}} \le T_i^{(a)} \le T_i^{(a)} + \theta_i^{\mathrm{em}}$, matching incumbent initialization across both arms.
   - **Screened abstention vs.\ active zero switches (§1.1, §6.4, §8.1)**: Explicitly separated the $42/54$ screened-out cells from the $12/54$ actively inspected $H=36{,}500$ cells that cross zero thresholds before their caps.
   - **Precision polishes**: Added deterministic/independent tie-breaking in EC.1.5, exact DES crossdock/FEFO-loading/4-decimal-rounding/fast-control specs in EC.5.1, primary $FI-TI$ lower-endpoint qualification in §7.2/EC.5.3, tripled-price controller-CPU distinction (`-21,992` vs `-22,241`) in §7.5, $54$-cell winner tie-breaking disclosure ($13$ tied cells) in EC.5.3, transparent review-vs.-archive replication tiering in EC.5.4, and prospective residual-value validation as a future-work direction in §8.2.

### Final Verification Request
1. Verify cleanly whether **all six `P0` blockers (`P0.1`–`P0.6`) and all four `P1`s** are now closed, and check `Table EC.3` + revised Theorem 4 for any residual mathematical or logical flaw.
2. State your final blind *Operations Research* editorial verdict (`Accept`, `Minor Revision`, `Major Revision`, or `Reject & Resubmit`) and note any tiny remaining polish (if any) prior to submission.

# Round 4 — Final Blind *Operations Research* Re-Review

## 1. Executive verdict

**Editorial recommendation: MINOR REVISION**
**Previous recommendation: Major Revision**

The manuscript has now reached a substantially stronger scientific position. The revised Theorem 4, the correction of Panel D, and the component-level decomposition in Table EC.3 together resolve the central concerns underlying my previous recommendation.

The most consequential improvement is the discovery that **94.59% of the medium-exposure batching effect arises from terminal operating costs**. This is precisely the kind of empirical finding that makes the residual-value framework scientifically useful.

I nevertheless found one remaining mathematical error in the interpretation immediately following Theorem 4, together with several localized qualifications. All can be addressed without additional simulation experiments.

---

## 2. Final closure audit

### 2.1. All six P0 blockers

| Blocker | Verdict | Independent assessment |
| --- | --- | --- |
| P0.1 — Portfolio attribution | **CLOSED** | Correct secondary-portfolio attribution, failed primary criterion, and equivalence qualification. |
| P0.2 — Residual economic value | **SUBSTANTIVELY CLOSED** | Identity, interaction, counterexample, and empirical decomposition pass. One mandatory algebraic correction remains below. |
| P0.3 — FWER conditioning | **CLOSED** | All three conditioning scopes are distinguished correctly. The binary monotonicity proof accommodates deterministic tie-breaking. |
| P0.4 — DES support law | **CLOSED** | Revised replenishment, initialization, lead-time and physical-unit arguments support the stated bounds. |
| P0.5 — Numerical discrepancies | **CLOSED** | Both Panel D and all twelve active certification-cell expenditures reconcile. |
| P0.6 — Certification economics | **CLOSED** | The planning-cap interpretation and $1.386\times$ calculation are correct. |

### 2.2. Four manuscript-only P1 items

| Item | Verdict |
| --- | --- |
| Theorem 3 zero-sampling branch | **CLOSED** — conditional guarantees correctly restricted to executed inspection. |
| Theorem EC.2 diagnostic cap | **CLOSED** — fallback upon requesting test $Q+1$ resolves the boundary case. |
| Lemma 2 initialization | **CLOSED** — the revised incumbent-to-intervention inequality is sufficient. |
| Screened abstention versus active zero switches | **EMPIRICALLY CLOSED** — the theoretical interpretation requires the correction discussed below. |

**Overall assessment:** The original substantive rejection grounds have been addressed. I would withhold unconditional mathematical sign-off until the following localized correction is made.

---

## 3. Theorem 4 — Final mathematical audit

### 3.1. Parts 1–2 pass

The fundamental identity is correct:

$$
C(FI)-C(TI)=C_f+\sum_j\delta_jw_j,
$$

where

$$
w_j=L_j^W-L_j^C
=v_j(\beta_j^I-\alpha_j^I)
+c_j(m_j^W-m_j^C).
$$

The interaction formula follows immediately.

I independently reproduced the binary-anchor calculations.

| Quantity | Independent result | Manuscript |
| --- | --- | --- |
| $L^W$ | 37.702900 | 37.703 |
| $L^C$ | 2.414101 | 2.414 |
| $w$ | 35.288799 | 35.289 |
| $C_f/w$ | 0.753780 | 0.754 |
| Hurdle multiplier | 116.070826 | 116.1 |

**Pass.**

### 3.2. Part 3 passes with a terminology qualification

The two-site counterexample is valid:

$$
\delta^\top v=1,\qquad
\delta^\top w=-1.
$$

The revised primary-B discussion correctly acknowledges the five improved and eleven worsened networks.

The tranche-2 sign reversal provides a particularly useful empirical illustration.

One precision correction remains at lines 537 and 1002. The condition

$$
\sum_j\delta_jv_j\ge0
$$

means **no gross operating benefit from static refitting**. Total static non-profitability requires only

$$
C_f+\sum_j\delta_jv_j\ge0.
$$

The former is stronger. State explicitly that the sufficient condition involving a common $\lambda\ge0$ assumes the former.

### 3.3. Part 4 contains one residual mathematical error

**Mandatory correction — §6.4, lines 538 and 542; EC.2.4, line 1004.**

The paragraph following Theorem 4 describes active inspection ending with zero switches as satisfying

$$
w_j=v_j-L_j^C.
$$

This is generally false.

Even assuming that both population switching probabilities are exactly zero, we obtain

$$
\beta_j^I=1,\qquad \alpha_j^I=0,
$$

and therefore

$$
\boxed{w_j=v_j+c_j(m_j^W-m_j^C).}
$$

The current expression omits the wrong-orientation inspection expenditure $c_jm_j^W$.

A simple counterexample is a valid inspector that purchases exactly ten observations under either fallback and always retains. Then

$$
m_j^W=m_j^C=10,\qquad w_j=v_j,
$$

despite positive sampling expenditure in both orientations.

Consequently, the statement that *only* bilateral abstention yields $w_j=v_j$ must be explicitly restricted to the preceding wrong-orientation abstention premise.

More generally,

$$
w_j=v_j
\iff
c_j(m_j^W-m_j^C)
=v_j(p_j+\alpha_j^I).
$$

**Recommended replacement for the final sentence of §6.4:**

> Bilateral screened abstention gives $w_j=v_j$. Under active inspection, even if neither orientation ever switches, $w_j=v_j+c_j(m_j^W-m_j^C)$. Observing zero switches in a finite experiment does not establish zero population switching probabilities.

This replacement is shorter than the existing passage and preserves the page budget.

**Severity:** Mandatory mathematical correction, manuscript only. The principal identity, numerical results, and economic decomposition remain intact.

---

## 4. Independent numerical verification

### 4.1. Panel D — Fully reconciled

I independently solved the absorbing random-walk first- and second-moment recurrences.

| Quantity | Independent calculation | Manuscript |
| --- | --- | --- |
| Weak-site expected visits | 212.614702 | 212.615 |
| Strong-site expected visits | 34.285714 | 34.286 |
| Clean sampling expectation | 342.632533 | 342.633 |
| Clean sampling SE | 2.235815 | 2.236 |
| Clean sampling $z$ | +0.0069 | +0.01 |
| One-flip conditional expectation | 346.927152 | 346.927 |
| One-flip conditional SE | 2.245790 | 2.246 |
| One-flip sampling $z$ | −2.0782 | −2.08 |
| Weak-site FWER, 32 correct | 64.4974% | 64.50% |
| Weak-site FWER, 31 correct | 63.3297% | 63.33% |

The corrected $0.05/0.35$ specification resolves the previous discrepancy convincingly. The one-flip deviation of approximately two standard errors is entirely plausible within the broader experimental matrix.

One tiny qualification in EC.4.2 would improve exactness. State that the analytical moments condition on correct prototype fitting, and either report the 265/247 split directly from the archived mask or qualify its inference from Clean Only's loss by assuming correct prototype selection.

**P0.5 is closed.**

### 4.2. Table EC.3 — Arithmetic passes

I cross-checked all 27 expanded cells against Table EC.2.

| Verification | Result |
| --- | --- |
| $FI-TI$ agreement between tables | **27/27 exact** |
| $FI-TI=C_f+\Delta\mathrm{Insp}+\Delta\mathrm{Op}$ | **27/27 within rounding** |
| $J=(FI-TI)-(F-T)$ | **27/27 within rounding** |
| Independently reconstructed $F-T$ | **27/27 within rounding** |
| Reported estimates inside displayed intervals | **27/27** |
| Original-library exceptional cells | Exactly the two reported original-E cells |
| Aggregate win counts | **42/54, 43/54, 6/54 confirmed** |

The priority-allocation decomposition is especially informative.

| Expanded P, $H=3,650$ | $b=1$ | $b=4$ | $b=16$ |
| --- | --- | --- | --- |
| Fitting fee | 1,612 | 1,612 | 1,612 |
| Incremental inspection | −1,343 | −1,681 | −2,408 |
| Incremental operating cost | −3,953 | −3,953 | −16,657 |
| $FI-TI$ | −3,683 | −4,022 | −17,454 |

The reported 94.59% and 98.76% operating-cost contributions are consistent with the displayed results and unrounded-difference convention.

This table materially strengthens the paper's contribution.

### 4.3. One statistical qualification concerning the interaction envelopes

**Locations:** EC.5.3, line 1216; Table EC.3, lines 1330–1331.

For

$$
J=(FI-TI)-(FI-T)+(FI-F),
$$

the primary B envelope reconstructed from three marginal 95% intervals is

$$
[-2{,}072.975,\;1{,}684.535],
$$

exactly matching the manuscript after rounding.

However, combining three marginal 95% intervals gives a Bonferroni simultaneous coverage lower bound of only approximately **85%**, assuming valid marginal coverage.

The manuscript avoids explicitly calling these 95% interaction intervals, which is appropriate. Nevertheless, “conservative 3-CI envelopes” could invite misinterpretation.

For primary B, the already available 98.333% marginal intervals produce

$$
\boxed{[-2{,}395.348,\;2{,}116.920]},
$$

targeting approximately 95% simultaneous coverage.

**Recommended fix:** Use this adjusted envelope for primary B and label the remaining envelopes as descriptive interval-arithmetic sensitivity ranges without a claimed 95% interaction coverage level. Clarify that five selected envelopes are displayed.

No additional simulation is required.

---

## 5. Remaining submission polish

These are the only additional edits I would prioritize.

| Location | Surgical correction |
| --- | --- |
| §1.1, line 100 | Call 35.29 the **incremental** cost of a wrong fallback relative to a correct fallback. |
| §1.1, line 104 | Replace “cross zero thresholds” with “record no threshold crossings before their caps.” |
| Theorem 4, line 529 | Define orientation-specific quantities under each imposed fallback sign, including orientations selected with probability zero. Require finite expected inspection counts. |
| §7.2, line 609 | Say the archived lower endpoints coincide with the 4.630% atom. The atom alone cannot establish the crossed-bootstrap quantiles when evaluation blocks are also resampled. |
| §7.3, line 660 | Correct the stated fee range to **+403 through +3,225** if covering the original-library cells. |
| §7.3, line 662 | Identify the $b=16$ confidence interval as belonging to that cell’s $FI-TI$, rather than the between-batch difference. |
| §8.1, line 774 | Replace “restoring refitting’s lead” with “increasing the estimated refitting advantage.” The point estimate already favors refitting at $b=4$. |
| EC.3.4, line 1071 | Explicitly condition the successful recursion argument on correct Stage 1 fitting. The existing risk bound already accounts for fitting failure. |
| Table EC.3 | Add “Differences and percentage contributions are calculated from unrounded means.” |

All 22 bibliography keys resolve internally, and I found no missing or duplicated LaTeX labels in the flattened source.

I could not independently verify the compiled 32-page layout, build warnings, raw simulation archives, or archived bootstrap replicates from the two submitted text files.

---

## 6. Final editorial assessment

### **MINOR REVISION**

My editorial trajectory is now:

| Review stage | Recommendation |
| --- | --- |
| Initial blind review | Reject & Resubmit |
| Round 3 | Major Revision |
| **Round 4** | **Minor Revision** |

The revised paper now offers four mutually reinforcing contributions:

1. A minimax characterization of the economic price of shared structure and sparse exceptions.
2. An exact finite-sample benchmark revealing when structural sharing creates or forfeits economic value.
3. A distribution-free certification ceiling with operational consequences.
4. An incremental-value framework explaining how inspection changes the economics of refitting, supported by empirical component accounting.

The fourth contribution has become substantially more credible through Table EC.3.

The negative experimental findings remain a positioning risk, particularly the $0/54$ lowest-cost result and $0/4$ full-vector tail checks. Nevertheless, I would no longer regard those outcomes as sufficient grounds for rejection. The manuscript now poses and answers a substantive simulation-optimization question whose importance survives the performance limitations of the proposed inspectors.

**I would request no new simulation studies, no additional benchmark families, no new theoretical framework, and no expansion of the main text.** Prospective residual-value validation is appropriately retained as future research.

After correcting the active-inspection algebra, clarifying the interaction-envelope coverage, and applying the localized edits above, **I would be prepared to recommend acceptance on the mathematical and methodological merits of the revised manuscript.**
