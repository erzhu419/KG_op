# Operations Research · Optimization | Round 2 convergence audit

*The Cost of Certifying Search Restrictions in Repeated Mixed-Integer Optimization*

**Major revision. Hold submission. Keep CODE_STAGE_COMPLETE.** I find no surviving P0. Three P1 corrections remain in the manuscript. They affect the novelty comparison, the universe of plans covered by Theorem 1, and the reproducibility of the CS-Warm comparator. None requires another solve or a changed score.

The Round 1 rejection hinged on an unfulfilled promise to decide trial entry. The new title, L249, the same-arm identity at L391 and the prospective qualification at L565 remove that promise. The remaining editorial risk is that an ordinary conditional-expectation identity, a conformal rank argument and a costly validation trial are being counted as three independent advances. The most defensible contribution is the exact loss-budget-to-delivery guarantee with an attainable constant, paired with a measurement of how much the implemented validation and probing steps actually cost.

**Scope.** Line numbers refer to the supplied flattened R2 source, with the first line numbered 1. I checked its 47 unique citation keys against all 47 bibliography keys, the Round 1 report, the earlier results audit and the relevant [frozen source](https://github.com/erzhu419/KG_op/tree/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner). I recomputed the finite examples, table arithmetic and selected solver-free logic. No solver, training, retiming, relabeling or new inference entered this review. I did not receive a rendered R2 PDF, individual forensic receipts, the full-precision economics ledger or the anonymous replication package as part of the two R2 files. Page geometry, byte regeneration and the last digits of case-level summaries therefore remain author-reported.

## A. Disposition of every Round 1 item

CLOSED means the original objection is resolved on its substance. PARTIAL means a named part still needs correction. The final counts refer to **current findings** A–C and D1–D7, each counted once. They do not re-count the historical severities.

| R1 | Status | R2 anchor and decision |
|---|---|---|
| P0-01 | CLOSED | L62, 80, 185–196, 215–224, 249, 351, 391, 565. Cost analysis replaces the promise of an optimal Stage-0 rule. Equations (7) and (8) are separate. The policy is not presented as a prospective implementation of Theorem 1. |
| P1-01 | PARTIAL | §2.2 Table 1, L106, 117–126 and §2.3 L131. Yu and CVF already address parts of the claimed distinction. See A. |
| P1-02 | PARTIAL | Theorem 1(ii)–(iii), L226–240, EC L622–634. The recurrence and integer equivalence work. The plan class must be restricted in the statement. See B. |
| P1-03 | CLOSED | Theorem 2(ii), L270, 549, 646, 743. Reference-only scope and the interior optimum survive. Clarify the example's probability and policy in D1. |
| P1-04 | CLOSED | Theorem 3(i), L283, 652, 744. Conditional means repair the sign calculation. The word “essential” is too strong. See D2. |
| P1-05 | CLOSED | Theorem 4, (12)–(13), L293–309, 692–724. Both the latent and issued events attain the bound at each fixed excess in the exchangeable exact-arithmetic model. |
| P1-06 | PARTIAL | Proposition 1, L314–319, 728, 741. Simultaneous domination and cross-size examples hold. The event in the 20% example is post-archive deployment. See D3. |
| P1-07 | CLOSED | §3.2 L159–173, L339, 859. The numerical assumption and conservative BAD semantics are explicit. Narrow the introductory language in D4. |
| P1-08 | CLOSED | §6.2 Table 3, L416, 452–476, EC L1180–1208. The forensic inventory and the hypothetical rescoring are separated. The sign transition checks out. See D4 for the evidence limit. |
| P1-09 | CLOSED | L342, 351, 391–409, 1102–1111. The primary loss is determined before targets. Incremental validation explains 95.80% of this trial's loss. |
| P1-10 | CLOSED | L411, 502–503, 530–536, 868. Marginal probing, the forecast threshold and the retrospective all-in frontier now have different baselines and costs. |
| P1-11 | CLOSED | L345–351, 394, 409, 416, 534–549, 563–565 and EC.4. The population claim is removed. Single-archive reuse, selection and sensitivity are disclosed. See D5 for remaining shorthand. |
| P2-01 | PARTIAL | EC Propositions EC.1–EC.3, L659–686. EC.1 and EC.3 survive. EC.2 needs the same restriction on early exits. See D2. |
| P2-02 | PARTIAL | L345, 844–850, 859–862, 1146. One mismatch changes a score and can change the threshold. Elevated to current P1, finding C. |
| P2-03 | CLOSED | L409, 530, 534. Correct strict break-even formula and two cost denominators. |
| P2-04 | PARTIAL | L332–333, 767–769, 773. The equivalence claim is gone. Causality and the testing family still need editing. See D6. |
| P2-05 | PARTIAL | L473, 1030, 1180, 1242–1245. Raw outsourcing and repairs are distinct. The output inventory still conflates fragments and numbered tables. See D7. |

**Total** — 10 closed, 7 partial, 0 untouched.

## B. Three submission-blocking P1 findings

### A · Close the actual overlap with Yu and CVF

**§2.2, L106, Table 1 L118–121, §2.3 L131, EC Proposition EC.2 L674.**

[Yu et al., Appendix A.1, immediately after (18)](https://arxiv.org/abs/2610.10829) explicitly allow verified subsets that leave acceptable candidates undiscovered even after observation is complete. Their coverage proof needs upper scores that dominate latent scores. Their minimum-cost prefix certificate uses a stronger exact oracle. R2 still assigns the exact oracle to the entire paper. A timed miss with no false positive fits their upper-score validity argument. It can break their exact-identification argument because the lower cursor no longer logically excludes a candidate. EC.2 competes with the cheaper of two given orders, a different comparator from a minimum certificate.

Yu's Appendix C.13 Table 9 concerns TabRepo consensus. The 58.93% to 0.088% comparison is in **query counts**. Their recorded training-time counterparts are 52.12% to 0.162%. L106 should name the unit. Mixing these in a paper about the divergence of calls and seconds invites an immediate objection.

The anonymous CVF authors' [public response to 1Wm9, part 2, reproduced by a mirror](https://acceptodds.com/papers/iclr2027-45523) discusses feasible-point score upper bounds, conservative calibration from lower bounds, multiple starting thresholds, uncertified timeouts and label-only amortization. The [official forum](https://openreview.net/forum?id=bkePv4IVoc) returned a verification interstitial. Attribute these statements to the response and avoid implying that all were implemented conservatively in the reported experiments. Remove “partial witnesses” as a differentiator.

**Replacement text**

> Conservative score bounds support validity under incomplete verification in prior work. We study the cost of timed MILP probes when unsuccessful calls cannot exclude a domain, and the resulting cutoff changes the optimization problem served online. We measure the incremental cost of the trial and of probing separately. Our tail result identifies the exact worst-case probability for the same add-one loss budget and constructs a first eligible restricted delivery that attains it.

[Cauchois et al., Algorithm 1 and Theorem 9](https://jmlr.org/papers/volume25/23-0253/23-0253.pdf) cover the ideal weak-set score. The generic decision-change argument belongs with [Felli and Hazen](https://doi.org/10.1177/0272989X9801800117), priced function evaluation with [Charikar et al.](https://research.google/pubs/query-strategies-for-priced-information/), and the scheduling device with [Allen et al., Algorithm 1](https://www.cs.umd.edu/projects/reucaar/monotonednf.pdf). The revised attributions suffice. Replace “Direct benchmark” at L120 with “Adapted CS-Warm comparator.” [Clarke and Stellato, §5](https://arxiv.org/html/2602.01476v2) describe two 200-unit LSTM layers and two 200-unit feedforward hidden layers. R2 uses a local 128-unit adaptation.

**A second proof an opposing referee can give.** Theorem 4's upper count can be obtained by ordinary split-conformal ranks. Write $t=n+1$, $a=t\alpha\ge1$ and let $K$ be the numerator of (13). For $0<b<1$, set $q_i=\min\{m:L_i(m)\le b\}$. If $K<t$, the calibration budget allows at most $K-1$ true losses above $b$. Consequently $\hat m\ge q_{(t-K)}$ on the calibration rows, giving test exceedance at most $K/t$ by exchangeability. At $b\ge1$ use $q_i=\min\{m:L_i(m)<1\}$ to count saturated losses. The case $K=t$ is trivial. [Angelopoulos et al.](https://arxiv.org/pdf/2208.02814) already relate quantile control to indicator losses. What survives is the precise budget conversion for the existing rule, simultaneous applicability to both events and the attaining MILP construction. Make this distinction explicit. I found no basis to claim priority for a general rank principle.

### B · Theorem 1 needs one admissibility convention across parts

**§4.1 L210, 226, 228, 236–240, (10), EC L622, 634.**

Part (ii) imposes $m_\sigma\ge u_{(k)}^{(\tau_\sigma)}$. Part (iii) defines immutable observable endpoints and assumes a cost floor for a plan. Its proof uses the observed-rank restriction again. Proposition 1 only requires domination of the **ideal** rank. A reader who takes a contract-admissible plan to mean any rule satisfying the marginal contract gets a false Stage-1 bound.

Take $n=19,\delta=.05,h=1,F=1$. All ideal indices equal zero by structural dominance, but the stored loose-bracket procedure leaves all observable upper endpoints at 1 forever. Thus $p=1$. An admissible rule allowed to rely on a separate structural proof can choose zero safely at fee $c$ without changing those endpoints. With $\mu_1=2,\mu_0=1$ and $0<c<N$, its value is $N-c>0$. Equation (10) would give $V\le-c$. This counterexample is excluded by the intended rank menu. State that menu.

The tree calculation also needs the registered transitions, rather than just a requirement for a counted query. At $n=59,k=57$, take 56 certified zeros, two frozen ones and one eligible interval $[0,15]$. Then $m_0=1,R_t=1$ and the registered tree needs at least four steps. An oracle returning a feasible witness at the first midpoint whose actual index is zero can lower the last upper endpoint directly to zero if remapping is allowed. That single paid call beats four. L826 forbids this stronger update in the experiment. State the same restriction in the theorem.

**Paste into the hypotheses**

> In (ii)–(iii) every compared binary plan returns a cutoff at least as large as the observed terminal upper rank, with full fallback for zero allowance. For the midpoint bound, each counted query acts on one row and its only update is the hit or miss transition of Algorithm EC.1, without revisits. For the final class-wide claim in (iii), the conditional expected cost floor holds uniformly over all compared plans at each size.

For each eligible row the optimistic value even has the closed form
$$
c^{\rm tree}(l,u;m_0)=
\left\lceil\log_2\frac{u-l+2}{m_0-l+1}\right\rceil.
$$
A miss at a midpoint at or above $m_0$ locks the row. A hit reduces width $w=u-l+1$ to $\lfloor w/2\rfloor$. The first $q$ with $\lfloor w/2^q\rfloor\le m_0-l$ yields the formula. I checked all 680 eligible triples on the 16-level grid. The original recursion is fine. The locked-row equivalence in (9), the separate bounds in (7)–(8), and the independence-free minimum are correct. L65 and L561 should say “binary midpoint-tree bound and UB-CRC row-deficit bound.” L249's 6,000-second observation assumes $h\ge1$.

### C · The published CS-Warm score disagrees with the frozen function

**§5.2 L345, EC Algorithm EC.2 L844–850, L859–862, EC Table EC.9 L1146.**

L862 stops the prefix only when the reference proves safety. The [frozen scorer](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/stalactite/or_upgrade.py#L1058) freezes at the first safe tick using **either** the independent reference lower bound **or** the running full-domain lower bound. It continues validating all logged ticks.

I executed the solver-free scoring function with $z^\star=100$, reference $[99,101]$, a single timely full-domain tick $(U,L_{\rm best},\hat g)=(101,100,.005)$. The reference fails since $10100>10098$. The running dual passes since $10100\le10200$. The actual score was .005. L862 gives zero. Appending an invalid worsening upper value 102 changed the code score to zero. With three copies of the first trace and 56 larger scores, the third order statistic is .005 under the code and zero under R2. This is a reproducible difference between procedures. It does not establish that any observed threshold changed.

**Replacement text**

> Validate the entire logged full-domain trajectory. Freeze the minimum eligible prediction through the first tick satisfying either $100U\le102L_{\rm ref}$ or $100U\le102L_{\rm best}$ with a valid ordered bracket. Assign zero to invalid or unresolved traces, and positive infinity to a proven-safe prefix with no eligible prediction. The potential score is computed with statistical interruption disabled. Under conditional exchangeability of these potential paths, including reference evidence and clocks, and agreement up to stopping, unsafe statistical issuance implies a test score strictly below the third calibration order statistic. Its joint probability is at most $3/60$.

The [event loop](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/solver_backends.py#L402) records the warm-completion incumbent before the native solve, accepts bound-only updates without inventing a new primal, evaluates exact predicates and the monitor, then reads the decision clock. Give the deterministic certificate priority. L848 reads the clock too early. An event at 29.999 s with 2 ms of checking left cannot issue. L1146's [diagnostic](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/experiments/run_or_upgrade_suite.py#L447) counts traces with at least one recorded prediction. Do not promote it to a complete-path validity check. Preserve the observed 0/320 triggers and −0.0988 s/job.

## C. Seven P2 corrections and mathematical checks

### D1 · Keep the sizing counterexample inside its stated model

**Theorem 2(ii), L260, 270, 646, 743.** Exact rational evaluation of the prescribed all-unpinned schedule gives:

| Size | 19 | 20 | 21 | 22 | 23 | 39 |
|---|---:|---:|---:|---:|---:|---:|
| Expected expense | 3.34079007 | 3.33643109 | 3.33891203 | 3.34807899 | 3.36367033 | 4.63722828 |

Enumeration through 41 plus the lower bound $0.08n\ge3.36$ for $n\ge42$ proves the unique global minimum at 20 for that schedule. Accepting cutoff 1 at size 19 without any probe would cost only 2.52. Do not call 20 jointly optimal over schedules. L743 assigns .15 to a pin **at 1** while L260 defines $p$ as mass at $F=2$. Here $p_F=0$. Rename the .15 probability $\rho$ and allow the endpoint zero for the sizing part only. Alternatively, give each row an independent probability $10^{-8}$ of being a frozen full row. With $n\le41$, the expected perturbation per size is at most $41(20+41)10^{-8}=0.00002501$, too small to erase the 0.00248094 runner-up gap. The original bound still excludes $n\ge42$.

The Chernoff example also checks. At 38 rows the probability, naive asymptotic substitution and finite bound are .03730536, .00363454 and .09822815. State $n\ge1$ for (11) and treat zero separately. L549 correctly declines to infer a population transition from the prefix table.

### D2 · Separate sufficient pricing assumptions from necessary ones and exclude voids

**Theorem 3, L281–284, 652–654, 660, 674–678, 744, 826.** In the two-row example, conditional weights are $3/7,3/7,1/7$. The corresponding clock differences are $-.30,+.10,+.12$. They give $a=6/7$, $b=3/7$ and $\mathbb E[T_P-T_W\mid f\ge r]=-12/175=-.48/7$. The marginal miss price .31 fails. Conditioning on the full array suffices. It is stronger than necessary. Common expected prices on each visited step given schedule, collapse and class already suffice by linearity. Rename L744 “Marginal class prices can reverse the predicted ordering.”

EC.1 explicitly rules out schedule-voiding evidence. Apply the same convention to Theorem 3 and to the **head start** in EC.2. Otherwise the proof that $T\ge F_{\rm lead}$ misses a third termination mode. With seven full rows, $k=5,h=3,D=4$, the prescribed lead is five. Whole spends four calls finishing its first row. The first query on row 2 returns $U<L_i$ and voids the schedule. Partial would see that contradiction on call two. The head start spends five while $2T-H=4$ for an empty Partial prefix. This trace is impossible under valid calibration duals and feasible incumbents, but the operational algorithm expressly allows that early exit. Say the comparison is in the nonvoiding, rank-only model. Ordinary virtual-time interleaving remains valid.

EC.1's count and extreme ratios hold with balanced full-width rows. EC.3 correctly concerns verifiability of the algorithmic rank, including boundary cutoffs. I reproduced the 57 Phase-1 and 236 total DeferDF calls on the noncollapse witness. The 228 and 230 alternatives follow from the row and layer counts.

### D3 · Separate purchases by their information set and qualify “never”

**L184, 299, 319, 342, 601–602, 728, 740–741, 868.** If $A$ is a positive-probability Stage-1 purchase event measurable with respect to $\mathcal H_{\rm trn}$ and $\Pr(E\mid\mathcal H_{\rm trn})\le\delta$ almost surely, then
$$
\Pr(E\mid A)=\frac{\mathbb E[1_A\Pr(E\mid\mathcal H_{\rm trn})]}{\Pr(A)}\le\delta.
$$
The all-zero archive example has conditional miss rate .20 on an event of probability $.8^{59}$. This is a post-archive deployment or probe decision. Replace unqualified “purchase-conditional” with “conditional on an archive-dependent purchase, deployment or issuance.” Likewise the experiment's calibration-dependent target-count gate is not a new conditioning guarantee.

The two cross-size rates reproduce exactly. For a test value $j>0$ and upper-tail mass $v_j$, count scores at least $j$ in the first 59 and next 40 as $X,Z$. The failure event is $X\le2$ or $X+Z\le4$. Averaging the union over the specified discrete law gives .05167801457316. The continuous version gives
$$
\frac{3}{60}+\sum_{i=3}^4\sum_{j=0}^{4-i}
\frac{\binom{59}{i}\binom{40}{j}}{100\binom{99}{i+j}}
=\frac{3559597}{62739600}.
$$

EC Table EC.1's “never” is false. At $n=19,\alpha=.05$ the add-one budget is zero. Let $s\downarrow0$ in (13) to get $\Pr(e_{\hat m}>0)\le1/20$. For smaller sizes the rule falls back to full scope. Write “no general binary guarantee, as shown at $n=59$.” At the registered 59 rows, .03 per calibration loss does fit the budget and the 100% binary-failure example works.

**Sharpness check.** At $a=1$ one high task survives. For $0<b<1$ the other $K-1$ high tasks can be assigned loss just above $b$ since $(K-1)b<a-1$ whenever $K>1$. For $b\ge1$ only saturation is needed. The construction at L724 picks the correct high-task frequency, uniformly permutes all tasks and attains $101U=102L_R$ at the first eligible event. Thus the tail numerators at $n=59$ are 20, 4 and 3 for the displayed excesses. Equality is pointwise in the excess and over exchangeable laws. The construction does not claim joint attainment by one i.i.d. law at every excess.

### D4 · State exactly what was verified numerically

**L78, 145, 159–173, 416, 465–476, 813, 847, 1180–1208.** A valid restricted dual remains a deterministic bound on the restricted optimum. Transferring that quality claim to the original problem can require a statistical statement. For generic MILPs define an infeasible restriction to have optimum $+\infty$, clipped loss one and no issuance. The network feasibility proof needs any mask-compatible $y$, as in L813. The all-zero vector at L145 fails a mask fixing an arc to one.

The terminal inequalities $L_R>U_{\rm ver}\ge z_R^\star$ rule out mathematical validity of those 37 raw duals on the stated objective scale. Their rejection is consistent with a premise about bounds **used** for calibration, issuance and separate grading. Impose that premise almost surely. Conditioning a probability theorem on the random event “the solver was correct” requires an additional argument. If $D$ is any failure of a necessary numerical premise, a safe alternative bounds joint false issuance by $\delta+\Pr(D\mid\mathcal H_{\rm trn})$ and bounded expected loss by $\alpha+\Pr(D\mid\mathcal H_{\rm trn})$. No error probability is estimated here. Retain the asymmetry of BAD and GOOD. The [primal verifier](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/solver_backends.py#L251) adds fixed cost to the larger of nonnegative raw and repaired variable costs before rounding upward.

The margins alone do not identify the overtime table. If $x$ late returns were issued, the on-time unissued count would be $37+x$. Cite the independent 37-case receipt census as the extra observation fixing $x=0$. A decision can precede a late solver return.

The count table sums to 2,196/43/321 for HiGHS and 478/18/16 for SCIP, in GOOD/AMBIGUOUS/UNCERTIFIED order. The 37-case inventory sums to 34 plus 3. Fourteen unique backend–graph–target keys, six repairs, all exact timestamps and the directed maximum time are receipt-level assertions. They cannot be regenerated from grouped counts alone. Do not extend “no inversion” at L474 beyond the inspected cases.

The penalty term $30(11)/320=1.03125$ and the score gap .7482 imply a GOOD-time contribution near −.28305. For $k$ hypothetical GOOD rescues at their recorded return times the new difference is
$$
D_k=D_0-\frac{30k-\sum_{i\in S_k}t_i}{320}.
$$
Using rounding to nearest, $D_7\ge.74815-210/320=.09190>0$ and $D_8\le.74825-240/320+.46915/320<-.0002839$. Thus seven never suffice and eight always do, even without the order statistics. All ten give about −.188, consistent with 5.3835 versus 5.5714. From rounded .7482, $P^\star$ lies between 8.2327 and 8.2357 seconds. The reported 8.24 is possible at full precision. Use unrounded $D_0$ and the sums of the $k$ smallest and largest times in the offline check for the exact ranges. This calculation implies no remedy, actual GOOD issue or change to the primary result.

### D5 · Keep costs, clocks and comparisons explicit

**L65, 89–91, 102, 342–351, 403–411, 534–543, 563, 844, 868.** Change the abstract's “requires” to “can incur.” Grid itself uses no probing. Restore the France ownership decisions known before recovery and the assumption $D_{\rm Sioux}\ge0$ alongside nonnegative downstream fees, per the [pre-recovery disclosure](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/experiments/OR_UPGRADE_PREREGISTRATION.md#L204). Distinguish repeated bootstrap requests charged at their replayed prices from the measured six-arm simulation wall clock with a within-fit cache.

| Verification | Result and interpretation |
|---|---|
| Primary identity | L375–384 average to −7.86838. The pre-recovery upper bound is $3-7996.552/2000=-.998276$. All ten final actions match. |
| Bridge | $(21238.48-6163.24)/2000=7.53762$. The share is 95.796% and the residual .33078 at printed precision. |
| Cost ceiling | $5.5296-7.8684=-2.3388$. Clearing the strict practical threshold requires a reduction exceeding 2.5888 at displayed precision, about 32.90% incremental or 23.64% gross. |
| Matched probing | $6.3188-6.3196-28.2376/2000=-.0149188$. France's printed values give $.7976-.4377-.004764=.355136$, consistent with .3552 using unrounded means. Common mapping cancels under the [fixed-arm ledger](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/experiments/run_or_upgrade_suite.py#L576). |
| France gate | $1.8826-1.2794+.3606-.004682-.763705=.195413$. The signed margin relative to .25 is **−.054587**. Substituting the implied realized reference price alone gives .536624. This is arithmetic with forecasts held fixed. |
| France frontier | $S_{\rm inc}=549.498\approx536.776+12.722$ includes the incremental trial. The two strict integer crossings are 378 and 388. The frontier near 655.81 includes sunk trial fees and targets .25 per job. No incremental calibration references were actually bought. |
| France fragility | $(30-.4377)/32=.923821875>.9058$. The one-sided i.i.d. illustration gives $1-.05^{1/32}=.0893682$. Neither calculation estimates marginal contract performance over new archives. |
| Solver comparison | R05 fixing 12.7% is below 15%. Mean DiD −.047625 turns into +.812933 without it. R05's service ratio never became a selector outcome. |

The 4.77× and 4.57× France ratios compare Screened-Whole with Cold on the respective solvers. The 42.5% is $.9058/2.1321$ against **paid HiGHS Retrieval**. Keep these denominators next to the figures. Describe ten HiGHS and four reused SCIP families. [The paired runner](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/first_delivery_runner.py#L291) reuses masks, hints, applicable LP features and charges the shared preprocessing duration. Fixed-design LP completion uses HiGHS 1.15.1 in the SCIP environment versus 1.16.0 for the primary arm. The DiD is a paired pipeline contrast. The SCIP slice supplies no separate selector deployment account. The reference forecast, actual ownership contrast and fixed-price frontier should remain visibly separate.

### D6 · Correct the historical hypothesis labels

**§5.1 L332–333, EC.2 L767–769.** Replace “because” with a separate sentence about the 48 diagnostic instances. The exploratory pooled ID comparison with $p=.442$ is inconclusive. It does not establish equivalence or identify an LP mechanism. Write that none of the three Study 1 prespecified superiority tests rejected its null. For Study 2 name the four Holm tests as consolidation service, discovery/stopping, removal of arc identifiers and the cross-regime interaction. The within-general-network directional conclusions and single-witness contrast are secondary, as in the [archived baseline](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/paper/sections/06_results_and_mechanisms.tex#L17). Keep the eight-block distinction between 79 versus 40 collapse calls and 123 versus 127 overall. L773 correctly avoids inferring joint robustness from two separate perturbations.

### D7 · Reconcile the reproducibility statement and symbols

**L317, 473, 674, 692, 805, 823, 1030, 1180, 1242–1245.** The source contains 17 generated row fragments feeding 12 confirmation-cohort tables. There are 16 numbered table environments overall, four main and twelve EC, plus two algorithms and four figure references. Change L1245 accordingly. State that the 37-case extract retains the timestamp fields used for the subset calculations if that is what the package actually contains. A compact audit keyed by anonymous target and arm is sufficient. Distinguish the reported zero raw outsourcing from the six repairs. Give repaired outsourcing if retained, or say that it cannot be inferred. The earlier audit records 41 unresolved first-delivery severity upper endpoints and 41 terminal ones. The physical ledger reconciles to $38,739+47,585=86,324$ core-seconds. No operational rerun follows from any of these points.

The source reuses $\mathcal K$ for contracts and commodities, $T$ for the service deadline and a query race, and $L_i$ for a dual alongside $L_i(m)$ for a loss curve defined only in the proof. Rename commodities $\mathcal D$, race cost $T_{\min}$, and curves $\ell_i(m)$. The remaining operations paragraph can be shortened to “18 launches, 33 prerequisite waits, no scientific retries, all six stage charges reconciled,” retaining the manual settlement disclosure.

## D. Editorial disposition

**Major revision, manuscript only.** The remaining problem is the precision of the claimed contribution and of the rules the reader would implement. The negative primary endpoint is valid descriptive evidence of the bill for a specified trial. Its value was fixed before any target was observed. The target data support the separate fixed-arm and delivery comparisons. They cannot establish an empirical return to new reference purchases or validate a better policy after the fact.

Close A–C and apply the local corrections above. The strongest submission would lead with the sharp contractual consequence and the two distinct economic contrasts, compress the menu identity, and retain the negative primary endpoint before discussing France. Do not reopen the cohort to improve the result. The next decision should concern whether the revised text faithfully states this existing contribution.

```
P0_COUNT: 0
P1_COUNT: 3
P2_COUNT: 7
NEW_DIRECTION_PROPOSED: no
DISAGREEMENT_STATUS: minor
GOAL_ACHIEVED: no
VERDICT: major_revision
```
