paper_flat_r1.txt文档references_r1.txt文档
We have completed the full upgraded **Operations Research** flagship manuscript (`paper_flat_r1.txt`, 29-page Main + 18-page Electronic Companion, with all 17 tables inlined) and bibliography (`references_r1.txt`), built strictly on our sealed 3,072-evaluation confirmation cohort (`0` additional cluster compute).

Do **NOT** write a polite or balanced review. Act as the **most hostile, technically ruthless Operations Research Optimization Area Editor / Referee #2** trying to **reject** this paper:

1. **The Single Strongest 200-Word Rejection Paragraph (Kill-Argument)**: Write the single sharpest, hardest-to-rebut ~200-word rejection paragraph an OR Area Editor would write to kill this submission—attacking any tautology in Theorem 1, circularity in assumptions, gap between ex-ante theory and the frozen selector, weakness in the ten-graph empirical design (e.g., pre-recovery disclosure, single calibration archive, zero-tolerance ULP artifact vs. practical solver engineering, negative primary endpoint, small `n_target=32`), or novelty overlap with closest prior works.
2. **Load-Bearing Technical & Theoretical Attack List (P0 / P1 / P2)**: Stress-test Theorems 1–5, EC Propositions EC.1–EC.3, the delivery-contract proofs, the primary/secondary economic decompositions, the 37/37 ULP-inversion forensics interpretation, and the positioning claims. For every attack, specify:
   - Exact section / theorem / equation / table anchor;
   - Severity (`P0` fatal flaw, `P1` serious vulnerability an OR referee will exploit, `P2` minor hardening point);
   - Concrete falsification or counterexample (if math/logic) or exact textual/structural fix (remember: zero additional cluster solver experiments are permitted—only theoretical sharpening, honest reframing, or read-only analysis of existing sealed summaries).
3. **Verdict & Convergence Block**: End with:

```
P0_COUNT: <int>
P1_COUNT: <int>
P2_COUNT: <int>
NEW_DIRECTION_PROPOSED: <yes|no>
DISAGREEMENT_STATUS: <aligned|minor_tension|major_disagreement>
GOAL_ACHIEVED: <yes|no>
VERDICT: <accept|minor_revision|major_revision|reject>
```

# Operations Research — Optimization Area

## Referee #2 · R1 rejection report

**Recommendation: REJECT**

**P0 = 1 · P1 = 11 · P2 = 5**

I reviewed the supplied manuscript, bibliography, relevant frozen implementation and earlier sealed audit summaries. I also checked the closest literature and independently recomputed the principal numerical and mathematical examples. No solver experiments were performed.

The previous CODE_STAGE_COMPLETE decision stands. **The manuscript has not earned PAPER_STAGE_COMPLETE.**

---

## 1. The single strongest rejection paragraph

> I recommend rejection because the manuscript never identifies the decision its title promises to solve. Theorem 1 fixes the online protocol and makes future service draws conditionally independent of acquired evidence. Under those assumptions, continuation simply randomizes over fixed conditional service means. If the stopping action minimizes cost among actions already available, the only possible gain comes from unlocking previously inadmissible actions. The paper neither prices that expansion sharply for its implemented policy nor uses the theorem to decide whether to enter the trial. The primary comparison then eliminates the very outcome variation that might have tested the theory. All ten graphs select the same service arm on both sides, so every possible realization of the target scores gives the same loss. Approximately 96% of that loss is traceable to the incremental cost of the authors’ validation exercise. No scenario purchases new calibration references. The headline ranking reversal instead concerns a different, fixed-arm comparison and hinges on numerical certificate rejections. Meanwhile, prior partial-verification work already gives adaptive coverage, exact rank stopping, and amortized acquisition accounting. A paper about the economic value of evidence must identify when evidence changes a feasible decision profitably. This one measures what an expensive search for such a decision cost.

---

# 2. Load-bearing technical attack list

Line numbers below refer to paper_flat_r1.txt.

## P0 — Fatal contribution deficiency

### P0-01. Theorem 1 does not answer the title question

**Anchors:** Title, abstract L65, §3.3 L164–177, §4.1 L191–234, EC.1.1 L621–648, §5.2 L350, §7 L593.

Under the manuscript's conditional independence assumptions, define

$$
\mu_m=\mathbb E[Y(m,\omega_0;\xi)\mid\mathcal H_t],
\qquad
p_m=\Pr(m_\sigma=m\mid\mathcal H_t).
$$

The exact continuing-value identity is

$$
V_\sigma
=N\sum_m p_m(\mu_{m_0}-\mu_m)
-\mathbb E[C_\sigma\mid\mathcal H_t].
$$

If the stopping action already minimizes conditional expected service over all available actions, every continuation has nonpositive value.

The model has excluded learning about future relative service performance through its independence assumption. Positive information value can arise through expanded admissibility or a deficient stopping comparator.

Theorem 1(i) then replaces unknown service improvement with a trivial upper bound.

**Counterexample to its decision-making sufficiency.** Set $\mu_0=1$, change probability one, acquisition cost zero and service floor zero.

| Changed action | Net value |
| --- | --- |
| Successful delivery in 0.1 seconds | $+0.9N$ |
| Always uncertified | $-29N$ |

Every input to the theorem's upper bound is identical.

The theorem is mathematically valid under its assumptions. Its claimed operational contribution remains unestablished.

**Required repair.** Develop the theory around the acquisition-induced expansion of the admissible action menu $\mathcal A(E_\tau)$. Establish conditions under which the optimal terminal continuation has value

$$
N\mathbb E\!\left[
\mu_{\rm stop}
-\min_{a\in\mathcal A(E_\tau)}\mu_a
\mid\mathcal H_t
\right]
-\mathbb E[C_\sigma\mid\mathcal H_t].
$$

Then derive a computable pre-purchase certificate using attainable menus and observable bounds.

Otherwise, narrow the title and central claim to the economics of certifying search restrictions.

---

## P1 — Serious referee vulnerabilities

### P1-01. The closest literature is substantially closer than §2 acknowledges

**Anchors:** L85–110, Theorem 5, EC Proposition EC.2.

This is the most dangerous originality finding.

| Prior work | Existing result that threatens the manuscript |
| --- | --- |
| Cauchois et al. | Their weak-supervision construction already produces the ideal binary retention score when the weak set consists of near-optimal solutions. [jmlr.org](https://jmlr.org/papers/volume25/23-0253/23-0253.pdf?utm_source=chatgpt.com) |
| Yu et al. | Their Theorem 1 and Proposition 1 already establish exact rank stopping and simultaneous coverage throughout adaptive acquisition. [arxiv.org](https://arxiv.org/abs/2610.10829?utm_source=chatgpt.com) |
| Anonymous CVF | Public author responses already discuss label-generation expenses and payback horizons around 5,500–20,000 solves. [acceptodds](https://acceptodds.com/papers/iclr2027-45523?utm_source=chatgpt.com) |
| Felli and Hazen | Information value decomposed through decision-change probability and conditional improvement. [users.iems.northwestern.edu](https://users.iems.northwestern.edu/~hazen/JavelinDiagramsAcceptedVersion.pdf?utm_source=chatgpt.com) |
| Allen et al. | The cumulative-cost-plus-next-query-price interleaving rule already appears in their modified round-robin algorithm. [cs.umd.edu](https://www.cs.umd.edu/projects/reucaar/monotonednf.pdf?utm_source=chatgpt.com) |

**Especially damaging:** Yu et al., Appendix C.13, Table 9, already account for setup, calibration and repeated deployment costs. Their 58.93% calibration-only saving falls to 0.088% total saving at one deployment when fitting is charged. [arxiv.org](https://arxiv.org/abs/2610.10829?utm_source=chatgpt.com)

That substantially anticipates the proposed economic narrative.

**Fix.** Replace the literature catalogue with a direct assumption-by-assumption comparison. The defensible distinctions concern inconclusive timed queries, changing downstream service domains, numerical delivery contracts, failure-dependent acquisition costs and the sharper CRC tail result.

The CVF comparison uses a public mirror of the author responses because the official forum presented a verification interstitial. Its claims remain under review.

### P1-02. Theorem 1(ii) contains redundant and potentially noncomputable certificates

**Anchors:** L211–218, EC L632–642.

By construction,

$$
n_{\rm low}+n_{\rm floor}+|S_{\rm elig}|=n.
$$

Consequently,

$$
|S_{\rm elig}|<R_t
\iff n_{\rm floor}\ge h.
$$

Two advertised collapse tests are identical.

More seriously, individual minimum query requirements need not be jointly attainable.

**Counterexample.** Take $n=59,k=57,F=1$, with 55 known zeros, two locked ones, and two eligible rows. A latent bit permits exactly one eligible row to drop.

Both individual minimum costs equal one. The budget equals two. Nevertheless, reaching 57 zeros is impossible.

The corresponding UB-CRC construction uses four unit losses, budget two, two locked rows and two mutually exclusive reductions.

**Fix.** Retain the one-way certificates. Derive computable optimistic query counts from the actual midpoint decision tree. State explicitly that individual reachability does not establish joint reachability.

### P1-03. Theorem 2 excludes the very pricing effects motivating the paper

**Anchors:** L244–261, EC L656, Figure 4, Table EC.7A.

The binomial cliff and KL calculations survive. The sizing objective omits endogenous probe expenditure.

Consider positive sizes $n=19,20,21$, with $h=1$. Each row is independently pinned with probability .15. Otherwise it requires one probe and succeeds. Any pin short-circuits probing.

With unit probe prices, $N=1$, reference cost .08 and fallback penalty one, expected total expense becomes

$$
0.08n+1-.85^n+n(.85)^n.
$$

| $n$ | Expected expense |
| --- | --- |
| 19 | 3.3408 |
| **20** | **3.3364** |
| 21 | 3.3389 |

An interior positive size wins despite monotone service costs.

Moreover, **none of the four empirical prefix sequences changes fallback status**. France exhibits a nonfallback rank shift. R08 remains pinned. Neither identifies a population phase transition.

**Fix.** Restrict tooth-edge optimality to the stated separable surrogate. Remove empirical claims of supercriticality and sample-size optimality.

### P1-04. Theorem 3(i) can predict the wrong wall-clock ordering

**Anchors:** L268–271, EC L662.

This is the strongest concrete mathematical attack.

Take $m=2,r=1,D=4$. Rows independently fail with probability $1/4$, otherwise hitting at depth one.

Conditional on collapse,

$$
a=6/7,\qquad b=3/7,\qquad a/b=2.
$$

Set hit-class prices to .10. Price misses at .40 when exactly one row fails, and .04 when both fail.

Every potential miss has marginal expected price .31 conditional on its own failure. The ratio $3.1>2$ predicts the advertised reversal.

But the actual conditional clock difference is

$$
\mathbb E[T_P-T_W\mid f\ge r]
=\frac{3(-.30)+3(.10)+.12}{7}
=-\frac{.48}{7}<0.
$$

Partial remains faster. Its additional misses happen on cheap paths.

**Fix.** Require common mean prices conditional on the reply array, visitation and price class. If this stronger condition was intended, state it formally. Under that interpretation the reversal inequality follows immediately from accounting, leaving the count derivation as the substantive result.

Theorem 3(ii)'s fixed-reply dominance and 236/228/230 example survive.

### P1-05. Theorem 4’s online sharpness construction is incomplete

**Anchors:** L279–296, EC L717–734.

The leave-maximum-out argument appears correct. The reported $1/3,1/15,1/20$ bounds reproduce.

However, EC L734 establishes attainability of the latent excess event without constructing the online incumbent needed for equality of the delivery event.

At $s=.01$, a restricted ratio of 1.021 exceeds the latent threshold. Delivering its exact restricted optimum does not exceed the online threshold of approximately 1.030099.

**Fix.** Uniformly permute all extremal tasks, use exact observable envelopes and construct mutually exclusive feasible alternatives with costs

$$
1,\quad r,\quad dr,
\qquad r=1.01+e,\quad e>s.
$$

Exclude the unit-cost alternative from $R_0$. Supply $L_R=r$ and issue $U=dr$ at the first eligible event. This closes online attainability within the abstract arithmetic model.

This sharper tail theorem is the paper's most promising independent mathematical contribution beyond standard CRC. [arxiv.org](https://arxiv.org/abs/2208.02814?utm_source=chatgpt.com)

### P1-06. Theorem 5 is an inheritance corollary with an easily misunderstood conditioning boundary

**Anchors:** L300–306, EC L737–751.

Pathwise domination of a common benchmark makes the selection conclusion immediate.

It does not establish archive-conditional or purchase-conditional validity.

**Counterexample.** Let exact i.i.d. indices equal one with probability .20. Deploy cutoff zero only when all 59 observed calibration scores are zero. Otherwise return $F$.

Conditional on deployment at zero, the next miss probability is .20. The marginal guarantee survives.

The cross-sample-size counterexamples independently reproduce:

- Discrete miss probability $0.051678014573$.
- Continuous miss probability $3,559,597/62,739,600=0.056736048684$.

**Fix.** Demote the binary selection result to a corollary, retain the common-envelope distinction for CRC, and change “breaks” to “can break.”

### P1-07. Exact rational gap comparisons do not establish valid solver dual bounds

**Anchors:** §3.2 L140–154, Algorithm EC.2, EC L868.

Take

$$
z^\star=100,\quad U=103,\quad L=101.
$$

The numerical global predicate passes, although the true solution gap is 3%.

The mathematical implication assumes a valid lower bound. Exact rational comparison cannot establish that premise.

The [frozen LP routine](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/optionc_loose_lp_families.py#L789) returns a numerical objective at optimal status. The manuscript must restore the explicit numerical-bound assumption.

Neither a generic one-ULP decrement nor clamping $L$ to $U$ proves validity. Rigorous safe bounding requires additional numerical arguments. [Optimization Online](https://optimization-online.org/2002/06/494/?utm_source=chatgpt.com)

The full report also supplies a counterexample showing why upward-rounded primal costs justify GOOD classifications but require more care when interpreting BAD as a mathematical statement about the exact repaired solution.

### P1-08. The 37/37 ULP finding establishes a rejection mechanism, not a counterfactual rescue

**Anchors:** Abstract, L91, §6.2 L474–485, Figure 2, EC Table EC.9.

The inventory reconciles to 34 HiGHS and three SCIP evaluations. Only ten enter the focal Screened-Whole comparison.

The terminal inversions establish that the recorded terminal pairs violate the ordering predicate. They do not independently establish what would have happened under a modified numerical protocol.

**The ranking is exceptionally fragile.**

| Diagnostic | Result |
| --- | --- |
| Observed SW minus Cold score | +0.7482 s/job |
| Additional penalty contribution | +1.03125 |
| Remaining timing contribution | −0.28305 |
| Penalty-only crossover | **8.23 seconds** |

Holding execution and labels fixed, the penalty sensitivity is

$$
D(P)\approx-.28305+\frac{11P}{320}.
$$

Under a separate hypothetical valid-delivery calculation, seven rescued Screened-Whole observations cannot reverse the ranking. Eight would reverse it at the disclosed return-time scale.

**Fix.** Retain every frozen score. Add this sensitivity analysis. Replace “solely due to” with the narrower statement that all 37 terminal pairs violated the ordering check. Distinguish the cumulative decision pair from the raw terminal pair.

### P1-09. Approximately 95.8% of the primary loss comes from incremental validation expenditure

**Anchors:** §5.2, §6.1 and Table EC.7B L1105–1114.

This is the most damaging new empirical decomposition.

Summing the displayed out-of-fold simulation and outside costs gives

$$
\sum_g(C_{\rm OOF,sim}-C_{\rm OOF,out})
=15,075.2\text{ s}.
$$

Therefore,

$$
\frac{15,075.2}{10(200)}
=7.5376\text{ s/job}.
$$

| Loss component | Seconds/job |
| --- | --- |
| Incremental validation expenditure | 7.5376 |
| Remaining differential preparation | ≈0.3308 |
| Total | 7.8684 |

The [frozen validation implementation](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/first_delivery_runner.py#L546) evaluates six arms, including the two CRC arms even when pricing the binary trial.

The simulated calibration archive also resamples 59 observations from 20, giving only 19.03 expected distinct records.

**Fix.** Explicitly identify the cost of the particular six-arm validation design. Do not present it as the minimum necessary price of learning. Once all ten abstentions and fees were sealed, even the exact magnitude of the primary loss was independent of subsequent target outcomes.

### P1-10. The manuscript conflates three distinct economic questions

**Anchors:** L350, L424, Table 4, L541–543.

The all-in price frontier differs from the frozen incremental purchase gate.

For France at $N=1000$, estimated gross service gain is approximately

$$
1.4553-.4915=.9638.
$$

Deducting the estimated calibration price leaves

$$
.9638-.763705=.2001<.25
$$

before further probe costs.

This explains the purchase refusal through the actual gate. The reported $655.81$-second price frontier answers a separate all-in question.

More importantly, the manuscript underemphasizes the **direct incremental value of probing**.

Using the earlier sealed summary, ten-graph HiGHS Grid averages 6.3188 seconds against Screened-Whole's 6.3196.

At the 200-job horizon, their matched fixed-arm incremental net is approximately

$$
6.3188-6.3196-\frac{28.2376}{2000}
=\boxed{-0.0149\text{ s/job}}.
$$

This belongs in the main results. It isolates the acquisition question far more directly than the −7.8684 selector comparison.

### P1-11. The conclusion exceeds the empirical identification boundary

**Anchors:** §5.3, L424, §6.3, L593–595.

The claim that learning “rarely pays back” cannot follow from ten micro-informed fixed topology families, one calibration archive each and four repriced horizons.

Additional problems:

- The 0.1455 figure assumes France remains the sole switch with its observed gain. Coverage of 10% alone permits a gross portfolio gain as high as 3 seconds/job.
- Even under illustrative independent Bernoulli sampling, zero failures in 32 observations gives a one-sided 95% upper endpoint of 8.94%.
- France's +0.9058 result at 1,000 jobs would disappear if just one mean-or-faster GOOD observation hypothetically became non-GOOD. The resulting penalty increase would be at least 0.9238 seconds/job.
- R05's predicted fixing fraction of 12.7% falls below the 15% gate. The frozen strategy never deployed it.
- Excluding R05 changes the four-graph mean DiD from −0.0476 to approximately +0.8129.

**Fix.** Restrict every economic conclusion to the observed families, ownership assumptions, action map and horizons. Restore the SNDlib and Sioux instance-generation transformations. Identify the reported LP gap as a reference-based proxy.

---

## P2 — Five mandatory hardening edits

| ID | Anchor | Required correction |
| --- | --- | --- |
| P2-01 | EC Propositions EC.1–EC.3, L669–696 | Require equal completion depth on every path, specify free reuse and virtual histories, distinguish algorithmic search cursors from true retention lower bounds. A timeout cannot prove $m^\star>m$. |
| P2-02 | L353, Algorithm EC.2, Table EC.8 | Supply the CS path-score construction, third-smallest threshold, infinity/zero conventions and post-audit deadline check. Identify the 128-unit implementation as an adaptation of Clarke–Stellato's 200-unit architecture. [arxiv.org](https://arxiv.org/html/2602.01476v2?utm_source=chatgpt.com) |
| P2-03 | L423, Table 4 note | Strictly profitable integer horizon is $\lfloor F/g\rfloor+1$. The observed 378/388 survive. The required 32.90% reduction concerns incremental expense, equivalent to approximately 23.64% of gross selector setup. |
| P2-04 | L340, L776 | Replace “matched it statistically” with “no difference was detected.” $p=.442$ establishes no equivalence. |
| P2-05 | EC.5, availability statement | Distinguish raw from repaired outsourcing. Clarify receipt verification versus regeneration. The supplied source contains 15 table environments and two algorithm environments. |

---

## 3. Editorial convergence decision

The weakest strategy would be adding more qualifications to the current 29-page manuscript while preserving its existing contribution hierarchy.

The revision should instead:

1. **Rebuild Theorem 1** around economically valuable expansion of certified actions.
2. **Elevate Theorem 4's sharper tail result** and complete its online equality construction.
3. **Demote elementary inheritance and accounting results** to supporting propositions or corollaries.
4. **Make the six-arm validation-cost decomposition and matched Grid comparison central.**
5. **Treat the ULP reversal as a numerical-contract sensitivity finding**, retaining all preregistered scores.

If the authors cannot supply an actionable trial-entry result, my preferred narrower title is:

**The Cost of Certifying Search Restrictions in Repeated Mixed-Integer Optimization**

No additional cluster experiment is justified by this review. All proposed repairs concern proofs, positioning, numerical semantics and read-only analysis.

The difficulty is now establishing an original OR contribution capable of surviving the closest-prior-art comparison.

纯文本

`P0_COUNT: 1
P1_COUNT: 11
P2_COUNT: 5
NEW_DIRECTION_PROPOSED: no
DISAGREEMENT_STATUS: major_disagreement
GOAL_ACHIEVED: no
VERDICT: reject`

Paper2_OR_R1_Referee_Report.md文档打开文件
