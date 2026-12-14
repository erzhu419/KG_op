# When Is a Simulation Archive Worth Acquiring?

**Round 2 • Independent pre-submission review • Operations Research, Simulation**

## Area Editor decision — Minor revision

All three Round 1 scientific blockers close. The new proposition answers the central purchase question against both direct policy classes. Its primary inequalities, the three-use payback, and the two first-win brackets withstand scrutiny. The new capacity calculation also gives the claimed direction and margin. The printed proof needs a controlled numerical bound and one directional rounding repair.

I would withhold the present file from upload. There is **one new P0**, a mandatory disclosure correction, and **five P1 revision requests**. These are local revisions. No experiment needs to be reopened. Keep the 390 confirmation templates excluded. The additional proof at the end of this review is optional and plays no role in the verdict.

**Scope.** I treated the 1,701-line attached R2 text as authoritative. Its SHA-256 is `240c58488aa8b02aecc7222c85e4b0d9c28e048137b017bd87e3a112a743c323`. Line numbers include file separators. For frozen experiments I used selected implementations, protocols and results at the [Round 1 code release](https://github.com/erzhu419/KG_op/commit/2e27f5d3d84ced4edcfccc96272a8b588fdf2318). No separate R2 code pin was supplied. The review includes independent numerical checks and targeted reconstruction of Study 1 from the original block specifications. It does not attest to an unchanged working tree, a complete rerun, an anonymous deposit, or rendered pages, figures or compilation warnings. The source contains nine table environments, five main and four EC, including the inline literature table at L975. There are eight separate table files. All 38 bibliography keys are cited, and the 95 labels are unique with no unresolved source references found. I checked source consistency and selected citations. I did not independently verify every bibliographic entry.

## Disposition of the 14 Round 1 requests

“Closed” means the original substantive objection is resolved. Small new errors in the revised wording are listed separately. Each R2 request is counted once.

| R1 | Disposition | Evidence and remaining action |
|---|---|---|
| P0-01 | **Closed** | L177, 537–544, 1090–1106 and 1270 separate actual from assumed scale information, identify the reference and distinguish the two target experiments. Check 6 changes the middle depth only. Revise the empirical generalization under R2-03. |
| P0-02 | **Closed** | L283–287, 510–516, 810 and 1247 separate equal-capacity information value, registered matching, and the 50 finite-horizon comparisons. The word “optimized” in L515 still needs correction. |
| P0-03 | **Closed** | L555–577, 960, 1122–1141 and 1263–1285 now identify the purchase, transfer procedure, estimands, timed comparison and stopping decision. R2-04 corrects two implementation descriptions. |
| P1-01 | **Closed** | Proposition 4 and EC.2 supply the stronger direct-class comparison. R2-01 concerns the newly added capacity refinement. |
| P1-02 | **Partial** | L464–488 restore the hierarchy. L949–954 define posterior scores but omit elements of the pairing, greedy order and exposure chronology. |
| P1-03 | **Closed in the theory** | L289 gives the seven depth factors in prose. Remark 1, Corollary 1 and L761 give the rank, conditioning and rare-design qualifications. L596 still converts a sufficient result into a prescription. |
| P1-04 | **Partial** | L539–544 restore the loss exception, lattice selection criterion, FPCA comparison and single-task design. L537, 549, 956–957 and 1161 retain incompatible wording. |
| P1-05 | **Partial** | L396–449 now distinguish the three statistical experiments, including the uniform-replicate example. L451, 577 and 1008 still need to respect the conditions of Proposition 3. |
| P1-06 | **Closed in substance** | L179, 204, 208–238 and 287 distinguish the inheritance coin, fresh sign, direct infimum, common budgets and no sharing. Illustrate the actual information restriction in L114 and 208. |
| P1-07 | **Closed in substance** | L555–577 and Table EC.3 identify dependence, separate timed arms, selection of depth, check 17, and reuse of sunk-budget draws. Clarify calibration costs and the component sensitivity. |
| P1-08 | **Partial** | The two research questions, new references and decision order help. L69 and 123–135 still carry too much notation for the intended audience. |
| P2-01 | **Partial** | The main exception is the upward-rounded lower bound at L501. Approximation signs are still needed for several numerical equalities. |
| P2-02 | **Partial** | Cross-references and study order improved. Captions and notes still restate conclusions. Table 5 has six empty metric cells by construction. |
| P2-03 | **Partial and superseded** | L88 needs a new disclosure because R2 adopted an analytical argument from the earlier AI-assisted review. L91 promises a future supplement without giving access instructions. |

## P0 — Required before upload

### R2-P0-01 · Acknowledgments, L87–88

The statement limits AI assistance to numerical verification scripts and editing. The Round 1 exchange supplied the adaptive KL and Paley arguments now used in Proposition 4. The statement also omits the tool name. [INFORMS Policy 13.8, p. 38](https://www.informs.org/content/download/425687/4763331/file/Section-13-%20Publications.pdf#page=38) calls for the tool and the nature of the assistance in the acknowledgments. The [journal’s author ethics guidance](https://pubsonline.informs.org/page/opre/guidelines-for-ethical-behavior-in-publishing) places responsibility for verification and originality on the authors.

The following wording assumes the stated independent checks were performed.

> We used OpenAI’s ChatGPT to help develop the change-of-measure and orthogonal-probe arguments in Proposition 4, prepare numerical verification scripts, and edit the manuscript. The authors independently verified the proofs, code and reported results and take responsibility for the work.

Name any additional tools actually used and adjust the attribution of tasks accordingly. Retain the independent-verification sentence only if accurate. The assistance is permissible. The issue is the completeness of the description.

## Referee 1 — Theory and methodology

### R2-01 · Make the new certificate reproducible and correct the direction of rounding

**Verdict on Proposition 4.** The main comparison at 224 calls is valid as written for the fixed archive. So are (a) and (c). Part (b) is mathematically sound after the two small repairs below. All risks here are in units of the high–low CVaR gap.

| Source | Numerical approximation | Interpretation |
|---|---:|---|
| EC.2 L818–826 | 0.33089997156224 | Lower bound on optimal menu risk at 224 calls |
| L829–842 | 0.05959400534257 | Upper bound for one feasible cube policy |
| L815 and (12) | 0.10894593364648 | Fixed archive at the primary setting, to shown precision |
| L848 | 0.46183408819091 | Lower bound on optimal delayed menu risk at 32 calls |
| L848 | 0.05286092865121 | Upper bound on the negative-sign conditional error averaged over uniform target support |
| L848 | 0.52643046432560 | Upper bound on each admissible menu policy’s unconditional risk |
| L501, 849 | 0.11488360554898 | Basic exact-entropy Fano lower bound at 80 calls |
| L849–853 | 0.13507201494094 | Lower bound at 80 calls using 0.037 nats per observation |
| L854 | 0.06973877193216 and 0.06767035702680 | Menu lower bound at 1,149 calls and cube lower bound at 95 calls |

**Menu argument.** The direction of the divergence is correct. Under the artificial null the expected counts sum to at most the budget. Data processing and joint convexity apply to the selected group, including randomized actions and early stopping. The support is marginally uniform for each inheritance weight. The reference to [Kaufmann, Cappé and Garivier, Lemma 1](https://www.jmlr.org/papers/v17/kaufman16a.html) is appropriate. The non-inverted check at 0.34 also passes.

**Cube argument.** All 128 columns are balanced. I checked all 8,128 pair counts. The diagonal correction has the right sign. The realization uses disjoint Walsh pairs, and the receiving menu group is determined by the decoded column. The agreement and disagreement sums are independent for each fixed rival, which suffices for the union bound. No independence between different rivals is needed. The finite Gamma sum is correct. The table reports numerical approximations, with directed inequalities stated separately. At L838 write “has the reflected distribution” to avoid implying a pathwise coupling. The lower bounds on the two fixed-policy margins are approximately 0.221954 and 0.049352 when rounded to six places.

**Delayed access.** Reversing the sign turns selection of the special group into the error event. The reverse-direction divergence is 0.1246644821. The upper error bound is uniform in the policy, after averaging over the random hidden group. It need not hold for each fixed group. At unit normalized price, twice the largest possible gain is below one, and three times the smallest possible gain exceeds one. This proves exact three-use payback even for a comparison against any particular admissible menu rule. The original registered interval in Table EC.2 should remain intact.

**Repair 1, L501 and L849.** The calculation with the 0.04 rate cap gives 0.114883605548976…, which is below 0.114884. Replace the displayed directed inequality by $d^\star_{\rm cube}(80)\ge 0.11488360$. In EC.2 write $p_{\min}/2>0.11488360$. The stronger bound separately establishes the desired comparison. A large error probability beyond the increasing branch of the entropy expression already meets the lower bound.

**Repair 2, L849–853.** Define $\theta=\Pr(\chi_{J'}(x)=+1\mid\mathcal H_{t-1},X_t=x,\sigma=+1)$. The mixture identity is exact for every history. Independent integration gives 0.0361201247060913 and 0.0361311763155861. The phrase “Direct integration gives” leaves the numerical error undocumented for a strict theorem. The following compact replacement needs only thirteen intervals and handles the infinite tail explicitly.

Let $s=\pm1$, $w_+=0.45$, $w_-=0.55$, $Z\sim N(0,1)$ and

$$
f_s(t)=-\log\!\left[w_s+(1-w_s)\exp\{sb-(e^{2sb}-1)t/2\}\right].
$$

Under $P_s$, write $Y=e^{sb/2}Z$. Then $D(P_s\Vert Q)=E f_s(Z^2)$. The function $f_s$ is concave as the negative logarithm of a sum of exponentials of affine functions. Partition $|Z|$ at $0,1/4,\ldots,3,\infty$. For each interval $[l,u)$ set

$$
p=2[\Phi(u)-\Phi(l)],\qquad
\bar t=1+2[l\phi(l)-u\phi(u)]/p,
$$

using $u\phi(u)=0$ at infinity. Conditional Jensen gives $D(P_s\Vert Q)\le\sum p f_s(\bar t)$. The two upper sums are below **0.036799** and **0.036331**, respectively. Hence the per-call information is uniformly below 0.037. At 80 calls the exact Fano inversion gives $d^\star_{\rm cube}(80)>0.135072$. The difference from the larger archive upper bound 0.109239 exceeds 0.02583.

The companion script encloses the finite normal probabilities by integrating the exponential series through term 79 and bounding the alternating tail by the first omitted term. Both the manuscript’s independent numerical values and the Jensen inequalities are retained as separate checks.

**Brackets.** At full inheritance, 11 uses give 1,149 calls, 64 give 224 and 193 give 95. Monotonicity proves the stated intervals for the *first winning horizon*. The same 0.037 cap at 103 calls gives a lower bound above 0.06685016, so a modest optional refinement is $[65,171]$ since $C_{171}=103$. The existing $[65,193]$ is valid. No change to the registered bounds is necessary.

**Other theory.** I found no blocking proof error in Theorems 1–5, Remark 1, Corollary 1, Lemma 1 or Propositions 1–3. The useful bridge is L289. Depth eight minimizes the displayed error bound among informative divisors. Several depths already make the bound negligible at 48 tasks. A unique economic optimum does not follow. L169 should specify conditional independence given the shared support. At L314 it is averaging over the fair sign that makes the likelihood even in the amplitude. At L419 attribute strict negative limiting bias to the Gamma-ratio model. A noncanonical link by itself does not prove that sign.

## Referee 2 — Empirical rigor and coherence

### R2-02 · Preserve policy classes and sampling details in Study 3

The 3 → 1 → 2 order now works. The first experiment answers the purchase question, the next examines a statistical input, and the last tests a different procedure. The [protocol](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/docs/study3_preregistration.md) and [frozen report](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/study3_results/study3_report.md) support the revised primary and sensitivity labels. All 29 error proportions and outward intervals, 163,053,568 calls, nine selected delayed rows, and the 48/77/115 counts check out. The half-width before rounding is 0.0146743783683.

| Lines | What to change |
|---|---|
| 114, 208 | Simultaneous commitments can still allow sharing simulated histories. Use “Each region can sample adaptively but cannot exchange simulation results with other regions before all decisions are final.” |
| 126, 150 | The public feature products change with the grouping. Say “holding the number of actions at 128.” Credit Proposition 4 for the off-menu reversal. |
| 485–488 | Say “lowest estimated risk” and “the other cube rule.” Simultaneous coverage does not rank the two cube rules with confidence. Mark the raw-squares recalculation as an additional analytical sensitivity. |
| 506 | The raw-squares rule at L488 already narrows the gap to the same direct frontier. Replace the parenthesis by “Proposition 4 evaluates the specified archive policy and does not determine the optimal archive risk.” See the optional result below. |
| 514 | At 48 tasks and eight groups, all five 256-use cells remain unresolved. The reported sunk gains at inheritance of at least one half concern the named policies on the tested grid. There is no identified first crossover from this mixed comparison. |
| 515 | Replace “an optimized direct rule” with “a feasible equal-allocation rule using raw sums of squares.” A strictly better feasible rule is given below. |
| 594–595 | Write “the first winning horizon lies between 65 and 193 uses.” Restrict the 89-use illustration to delayed menu probing with 48 tasks, 128 groups and the stated price. It is a sufficient post-study example at 10% inheritance, outside the registered grid. Compare total gain $HG$ with total price. |
| 952–954 | State the actual within-draw pairing, sorted-prefix summation, and unchanged schedule after preliminary exposure. Restrict the matched bound to budgets of at least 32 calls. |

**Counterexample at L515.** For two groups, spend all 32 calls on group 1. Choose it if $S=\sum Y_t^2<\tau=32b/\sinh b$ and group 2 otherwise. The fair prior makes this the likelihood-ratio decision for that fixed design. With $F$ the chi-square CDF with 32 degrees of freedom, the risk is

$$
\tfrac12\{F(\tau e^{-b})+1-F(\tau e^b)\}
=0.0565131310\ldots<0.0599425027\ldots.
$$

This preserves the 50 finite and ten sunk comparisons. The improvement at equal capacity is available even without buying the archive. Calling the balanced test optimal would be false. This example makes no optimality claim for the one-group design.

**EC.5 repair.** The log likelihoods and terminal posterior probability are correct. Write the greedy running sum over the first $i$ entries of the sorted permutation, with the frozen order as secondary key. At $L=D$, identify each support with its public group or explicitly apply $g$. The analytical upper bound takes the better of the 32-call matched test and the balanced test when the latter is feasible. The balanced test alone need not attain the minimum.

> Within each budget and group-count combination, policies shared the hidden state, menu and tie order for each draw. Menu policies shared the observation sequence for each group, indexed by visit number. Cube policies shared the observation innovation at each step and used independent probe randomness. Preliminary runs exposed 32 outcomes per risk and 256 decoder outcomes per archive size on an earlier set of streams. The evaluation schedule remained unchanged. The final run used separate streams that had not been inspected.

Retain the numerical utility limitation once, scoped to the supplied software. Replace “all numerical certifications in this manuscript” at L954 by “the registered numerical calculations in the Study 3 software.” Proposition 4 uses additional calculations.

### R2-03 · Keep the Study 1 and statistical interpretations within the observed evidence

Table 3 now identifies the source-scale regimes correctly. The 16-by-2 RMSE and 14-by-4 VaR comparisons are disentangled. The ten allocation rows, the DCT and empirical-basis results, and the six winning depths in Table 1 agree with the independent checks. The following interpretation is supportable.

> At 128 calls and depth eight, the invariant decoder and the correctly specified reference each recovered the active pair in all 32 blocks. The decoder that assumed unit scales on variable-scale data recovered it in six. At 64 calls, observed invariant recovery was highest at depth four, with 15 hits, compared with 14 at depth eight, where the theoretical affinity coefficient was largest. At depth 16, the invariant rule recovered 11 pairs and the reference recovered 20.

Use this at L537. The reference has the stronger information set in expectation under the model. An observed ordering in every cell does not follow. At 64 calls and depth four, the reference even trails the invariant estimate by one hit. The difference between 15 and 14 is a net difference. It is not a count of discordant blocks.

At L549 and L1161, replace “tracks” and “collapses” with the 128-call result at depth eight. L1106 should explain that the [top-eight screen](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_var/archive.py#L106-L142) ranks standardized signed and off-diagonal energy scores separately from the [MAP decoder](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_var/phase05.py#L157-L174). This explains how top-eight recall can be zero while MAP recovers three of 32 pairs at 64 calls and depth 32. Label the two theoretical coefficients as deterministic and the RMSE as pooled. The current note incorrectly says every cell is an average over blocks.

The main-text lattice and spectral discussion is now appropriately restricted. The EC should agree. Delete “mechanism retirement” and “Fixed-frequency spectral transfer” at L956–957. Write “We also evaluated truncated cosine and empirical principal-component bases in a single-task experiment without an archive.” Identify all three lattice intervals as pointwise and distinguish the protected predictor from the formal 16-mask decision. L539 can end after the two observed VaR numbers.

At L596, replace “shift deeper only when” with “For a balanced orthogonal pair, deeper replication improves weak-signal separation. For typical random designs, the conditional rate increases across fixed depths. Neither comparison selects the best finite-budget depth for the full dictionary.” At L1008 delete “which direct tail draws resolve.” Proposition 3(b) demonstrates insufficiency of moments. It gives no guarantee of correct ranking from finite tail samples.

### R2-04 · Correct the scheduling design and finish the reproducibility description

**What now checks out.** L560–565 agree with the [paired scoring implementation](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/controls.py#L18-L45), including the identical-choice convention. The conservative contrast is at least the ordinary contrast because the comparator is minimized within each panel while the primary quantiles are exchanged. The difference is a penalty for estimating the primary quantile on a separate panel. It does not diagnose policy overfitting. Both actions are chosen before evaluation.

All **51 of 51** upper limits in Table EC.3 match the [frozen development report](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/mmlib_dev_report.md#L29-L63) after rounding upward. The direction of check 17’s bootstrap exception is correct. The paid racing and nominal gaps of +0.07708 and +0.03623 refer to ordinary differences. The separate timed gap is +0.07464. Those values support the stopping decision. No population dominance conclusion is warranted.

**Two factual corrections.**

1. EC.5 L960 states “3,328 off-menu sites.” The pool contains only 2,048 candidates. The [target sampler and full-budget controls](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/dev_gate.py#L284-L365) use 896 distinct sites at depth four. Replace the clause with “Each direct regression used four replications at 64 menu and 832 off-menu sites, for 256 and 3,328 fitting calls respectively, followed by 512 finalist calls.”
2. L558 calls the implementation a “serial schedule generator.” The [C99 scheduler](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/scheduler_c.c#L20-L138) scans feasible ready jobs and advances to the next completion. In [scheduling terminology, §4.1](https://link.springer.com/article/10.1007/s10479-023-05784-7), that is time-based generation. Write “The event-driven C99 scheduler starts feasible jobs in descending order of nominal remaining path length, breaking ties by job identifier.”

**Replace duplicated EC.5 material with the missing simulator law.** For the selected activity mode, let $w_i$ be the first renewable resource’s share of the sum of the two capacity-normalized requirements, using one half when both vanish. The [parser](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/parser.py#L81-L82) and scheduler give

$$
G_i=0.11Z_0+0.18[w_iZ_1+(1-w_i)Z_2]+0.12\epsilon_i,
\qquad D_i=d_i\exp\{\zeta(2w_i-1)+G_i-\mathrm{Var}(G_i)/2\}(1+1.5w_iJ).
$$

Here $d_i$ is nominal duration. The standard normals and the Bernoulli$(p)$ indicator are independent, with $Z_0,Z_1,Z_2,J$ shared by activities and $\epsilon_i$ activity-specific. Give the three target regimes as in L558. This tells readers what a source–target shift actually changes.

**Inference and costs.** The 30-class screen and eight-component sensitivity use different weights. The 78-class calculation is the primary confirmation plan, and 25 components provide a dependence sensitivity. In EC.5, specify the planning alternative 0.010 below each margin, one-sided noncentral $t$ power and the union bound on joint power. State the value under the observed means separately if used. The [timing report](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/mmlib_dev_report.md#L158-L165) lists 5,529,600 timing calibration calls and 614,400 warmup calls, separate from the 1,612,800 tuning calls and from the per-decision budget. Preserve these distinctions.

**Location-shift inference.** At L451, specify that the invariance holds when means, folds and weights are fixed and the same constant enters every fold and the final prediction. In Study 2 the [paired expert fits](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/categorical_transfer.py#L457-L465) share evidence weights, and the [decision code](https://github.com/erzhu419/KG_op/blob/2e27f5d3d84ced4edcfccc96272a8b588fdf2318/MetaPrior_FourPillars/src/metaprior_mmlib/dev_gate.py#L324-L353) shares the means and finalist design. At L577 say “With the same means, folds, weights and paired finalist draws, a common shift alone would leave all scores unchanged in exact arithmetic. The observed difference is consistent with shifts that vary across sites or folds.” The observed gap does not identify the size of any such shift.

## Referee 3 — Editorial readiness

### R2-05 · Rewrite the opening for the journal and remove residual procedural language

Keep the title. The abstract passes the length test at 192 whitespace-separated tokens. Its third sentence compresses two asymptotic regimes, the observation model, noncommutation, and the conditioning exception into one sentence. The later attribution also lets readers credit simulation with universal dominance. The [journal’s submission guidelines](https://pubsonline.informs.org/page/opre/submission-guidelines) prefer a text-only abstract, ask for an introduction without equations or mathematical notation, and emphasize accessibility to readers outside the specialty. My Round 1 abstract suggestion retained radicals. I would replace them now.

**Proposed text-only abstract using R2 evidence alone**

> A planner can spend simulation calls testing current alternatives or building an archive for future decisions. We study when the archive repays its cost if deployments cannot share simulation outcomes. Historical tasks share a variance interaction whose direction changes independently on each task. In a model with 128 actions, direct simulation beats every archive policy at one use. With full inheritance of the interaction, a fixed archive beats every direct policy at 256 uses. At 64 uses and a 90 percent chance of inheritance, preregistered simulations favor the archive when probes are restricted to candidate actions. Allowing other probes reverses the ranking. Subsequent analysis proves both comparisons against the respective optimal direct policies. We also study how to divide historical calls between sites and replications. With uniform random designs and weak signals, the replication depth that best separates pairs of interactions grows with the square root of the budget. Using variance proportions to remove unknown task scales reduces the leading depth by about 42 percent. At fixed signal, the best depth for the average error exponent remains bounded. On 150 project scheduling templates, a separate transfer procedure trailed direct racing and the nominal schedule.

**Proposed replacement for the contribution inventory and roadmap, L123–135**

> Two questions determine whether an archive is worth buying. What could the planner learn by spending the same calls directly? How should the planner divide the historical budget between configurations and replications?
>
> We construct a decision problem in which reuse changes the answer to the first question. With only one deployment, direct simulation beats even an archive that identifies the relevant interaction perfectly. At an intermediate horizon, the preferred policy depends on what the simulator accepts as input. A probe outside the candidate menu can test many interactions at once. With only two variance groups, learning the interaction adds no decision value at equal online capacity because its direction must still be learned afresh.
>
> For the second question, the uncertainty that matters is whether the sampled configurations distinguish the candidate interactions. With weak signals, removing an unknown baseline scale makes additional configurations more valuable. With a fixed signal, a small share of poorly separating designs can dominate average error. We examine these predictions in a controlled simulation experiment and then assess a separate transfer procedure for project scheduling, where direct racing had lower average loss.

At L112 replace “only the unsigned … support … transfers safely” with “Historical signs do not predict the new sign. The archive can still indicate which interaction to test.” A noncopied support may be uninformative. Keep the budget formula in §3.3 and give Figure 1 a verbal caption in §1.

**Remaining copyedits.** These examples address register and readability. They do not establish authorship.

| Source | Current wording | Replacement |
|---|---|---|
| L123 | “Our contributions organize around these two pillars” | Delete. State the two questions directly. |
| L165 | “We begin from the buyer's economic decision.” | “A planner buys an archive before observing the signs of the target interactions.” |
| L289 | Three consecutive lists of seven numbers | Give the minimizing depth and the three nearly equivalent choices in prose. Put the seven-row comparison in EC.2. |
| L468 | “All $29$ stochastic risks were executed once” | “We estimated 29 risks using 16,384 paired draws per setting.” |
| L491 | “and clearly distinguished from the pre-registered evaluation above” | “After the study, we derived bounds for both classes of direct policies.” |
| L506 | “illustrates Proposition …’s opportunity-cost logic vividly” | “The two archive sizes displace different numbers of direct calls.” |
| L526, 553 | “Scheduling Negative Boundary” | “When direct racing wins in project scheduling” |
| L532 | “128 shards” | Omit the parallel execution detail from the article. |
| L565 | “Below we narrate measured performance gaps” | “We report ordinary differences and use conservative differences for the stopping decision.” |
| L573, 601, 960 | “per custody records” | State once in EC.5 that graph preprocessing covered all 540 templates and that the 390 reserved templates were neither uploaded to the evaluation cluster nor evaluated for outcomes. |
| L577 | “Four empirical diagnostics clarify this negative boundary without overstating causality” | Start with the finding on menu exposure and separate timing from the statistical diagnostics. |
| L601 | “automating the proposal, adversarial falsification, and iterative refinement of broader structural meta-priors” | End with the practical question of whether the result changes when simulation runs take minutes. |
| L935, 937 | “Extended Empirical Ledgers and Verification Protocols” | “Study designs and supplementary results” |
| L956, 959 | “mechanism retirement” and “custody, archive specification, and confirmation closure” | “Study 1. Model selection” and “Study 2. Sampling and stopping rule” |
| L963, 973 | “Prior-Art Differentiation Matrix” and “without asserting priority” | “Related results and scope.” Delete the priority disclaimer. |
| L1157–1167 | Three study-specific metric columns with six empty cells | Use one outcome column containing the unit for each study. Keep the current row order. |

**Submission preparation.** The reported 30 main and 20 companion pages meet the stated length rules if confirmed in the final PDF. The detailed Tables instruction asks for tables grouped after the references, though the general outline also mentions tables in the main sections. Follow the specific instruction for main tables, keep figures near their discussion, and continue counting main tables against the limit. The source currently embeds them. Recompile after the changes. Condensing L123–135, 289, 542, 572–577 and 601 gives the best route to a page of headroom. Avoid reducing type size.

At L91 provide an actual route to the code, data and README. If using the journal’s anonymous ZIP option, a suitable statement *once the files are supplied* is “The anonymous replication ZIP submitted with this manuscript contains the study protocols, analysis code, input-data instructions and scripts for reproducing the tables and figures. Its README lists the required software and execution order.” Include the numerical verification of the post-study theorem. No packaging claim is verified in this text-only review. The repository links here are for the authors and should stay outside the blind files.

## Optional reviewer result — Resolving the question at L506

**This is new analysis, separate from R2 and the preregistration.** The editorial decision stands without this result. It resolves a stronger question than the one asked in Proposition 4. At the primary point, an unrestricted direct policy can beat **every** archive-assisted rule with 32 target calls by more than the materiality threshold, even if archive-assisted probes are unrestricted. The argument uses only the model in §3.4. It does not generalize to correlated target signs, transferable past target histories or a different query experiment.

Let $a^\star_{\rm cube}$ and $a^\star_{\rm menu}$ denote the infima over archive-assisted rules with 32 target calls under the two probe restrictions. Keep the same archive, copy probability 0.9 and direct budget 224. Then

$$
d^\star_{\rm cube}(224)<0.052389
<0.074134<a^\star_{\rm cube}
\le a^\star_{\rm menu}\le r_A(0.9)<0.108946
<0.330899<d^\star_{\rm menu}(224).
$$

Thus the gain from unrestricted direct probing over even the best unrestricted archive rule exceeds **0.021745**. This is a lower bound on a difference of risks. Neither optimal risk is evaluated exactly. Two independent calculations of the integer recursion below agreed. The accompanying code checks the bounds without drawing any random numbers. If the authors adopt this extension, expand the acknowledgment to cover the additional assistance.

### 1. Improve the same feasible 224-call Paley bound

Keep the original probe matrix, score and threshold 52 from EC.2. The proof there bounds a positive-sign rival by $fS_{56}(52)$. Retain how far the disagreement sum falls below zero. Define $R(x)=\Pr(-W_{56}\ge x)$ by exchanging the two Gamma rates in L833. Partition $-D_j\ge0$ at $x_i=i/2$, $i=0,\ldots,32$, including the tail from 16. A rival with $-D_j\in[x_i,x_{i+1})$ and $T_{\rm true}=U_j+D_j\ge52$ must have $U_j\ge52+x_i$. The independent agreement and disagreement sums give the following bound for a single rival on the event that the true score is at least 52.

$$
B=\sum_{i=0}^{31}[R(x_i)-R(x_{i+1})]S_{56}(52+x_i)
 +R(16)S_{56}(68)
 <0.000456630.
$$

The negative-sign argument is unchanged. Substituting the unrounded sum gives

$$
d^\star_{\rm cube}(224)\le
\frac{1-S_{112}(52)+127B+F_{56,56}(e^{-0.8})}{2}
<0.05238851.
$$

The refinement uses the same policy. It requires neither independence across rivals nor new data.

### 2. Give the archive purchaser the copy indicator

Giving the purchaser extra information can only weakly decrease the infimum risk. Reveal the independent Bernoulli copy indicator and, on a copy, the true target support. On a redraw, the archive and source support are independent of the target support, which is still uniform. This is conditioning on the random draw mechanism, **including accidental matches**. Conditioning on unequal supports would be wrong. The sign remains fresh and fair in either branch. Pad early stops with ignored observations.

#### Redraw branch

Condition on the positive sign and write $p_+,p_-$ for the two one-call Gaussian densities. Under a reference experiment use $q=(p_++p_-)/2$ at every probe with identical policy kernels, regardless of history. This reference has equal weights, distinct from the 0.45/0.55 reference in R2. For either response density $p_s$,

$$
\int p_s^2/q
=1+\tfrac12\int\frac{(p_+-p_-)^2}{p_++p_-}
\le 1+\int(\sqrt{p_+}-\sqrt{p_-})^2
=3-2/\sqrt{\cosh b}=:u .
$$

For each support $j$ the transcript likelihood ratio $L_j$ satisfies $E_Q L_j^2\le u^{32}$ by conditional iteration. The final events $A_j$ of choosing group $g(j)$ partition the sample space since $L=D=128$. Cauchy–Schwarz gives

$$
\Pr(\text{correct}\mid+,\text{redraw})
=\frac1{128}\sum_j E_Q[L_j\mathbf1_{A_j}]
\le\frac{u^{16}}{128}\sum_j\sqrt{Q(A_j)}
\le\frac{u^{16}}{\sqrt{128}}.
$$

Dropping the error contribution from the other sign gives a redraw risk of at least $(1-u^{16}/\sqrt{128})/2>0.35635462$. The argument is valid for adaptive randomized policies after conditioning on any independent archive information.

#### Copy branch

With the support revealed, choosing the special group declares the positive sign and any other choice declares the negative sign. The probability of error equals normalized regret. Conditional on the archive, support and independent policy randomization, let $P_+,P_-$ now denote the two transcript laws. Each step has affinity $\cosh(b)^{-1/2}$ for **either** selected character. Under the normalized geometric mean of the path densities, denoted here by $Q_{\rm tilt}$, the observations have conditional law $N(0,\operatorname{sech} b)$. Let $Z_t$ be the corresponding independent standard normals. With $s_t\in\{\pm1\}$ the predictably selected character and $v=\tanh b$, the log likelihood ratio is

$$
L_{32}=\sum_{t=1}^{32}s_tX_t,\qquad X_t=v Z_t^2-b.
$$

The optimal terminal decision for any such policy has error

$$
\tfrac12\int\min(dP_+,dP_-)
=\tfrac12\cosh(b)^{-16} E_{Q_{\rm tilt}} e^{-|L_{32}|/2}.
$$

For a lower bound uniform over policies, round each $X_t$ to the nearest multiple of $\delta=1/160$. Keep the same predictable signs on each original path. If $J_{32}$ is the signed sum of rounded **integer indices**, $|L_{32}-\delta J_{32}|\le16\delta$. Thus the exponential loss is at least $e^{-8\delta}$ times its rounded counterpart.

Set $K=1600$, $N=10^8$, and for $|k|,|j|\le K$ define

$$
P_k=\lfloor N\Pr(\operatorname{round}(X_t/\delta)=k)\rfloor,
\qquad V_0(j)=\lfloor N e^{-|j|\delta/2}\rfloor.
$$

Extend weights and values outside the grid by zero. For 32 steps apply

$$
V_{m+1}(j)=\left\lfloor
\frac1N\min_{s=\pm1}\sum_{k=-K}^{K}P_kV_m(j+sk)
\right\rfloor ,\qquad |j|\le K .
$$

At each true history the sign is chosen before the fresh $X_t$. Conditioning and induction therefore lower-bound the remaining rounded expected loss by $V_m(j)/N$ even if the policy uses the full unrounded history. Dropping paths that leave the grid and rounding nonnegative weights and values downward only decrease the bound. No normalization of truncated probabilities is permitted.

The CDF at $x\ge-b$ is $\operatorname{erf}\sqrt{(x+b)/(2v)}$ and zero below. Interval calculation gives $\sum_kP_k=99{,}999{,}174$ and the exact integer recursion gives $V_{32}(0)=31{,}305{,}900$. Consequently,

$$
r_{\rm copy}\ge\tfrac12\cosh(b)^{-16} e^{-8\delta} V_{32}(0)/N
>0.04277649.
$$

Combining the two conditional lower bounds yields

$$
a^\star_{\rm cube}
\ge 0.9\,r_{\rm copy}^{\rm LB}+0.1\,r_{\rm redraw}^{\rm LB}
>0.07413430.
$$

Using the unrounded quantities gives a lower bound on the difference of approximately 0.021745804. The two strict decimal bounds in the opening display already imply a gap above 0.02.

**Shorter alternative if only strict ordering is desired.** Under the same tilted law, set $m_0=0$ and $m_{t+1}=\sqrt{(m_t+b-v)^2+2v^2}$. The centered increment $s_t v(Z_t^2-1)$ has conditional mean zero and variance $2v^2$. The triangle inequality on the predictable term bounds $\|L_t\|_2\le m_t$. Jensen gives a copy risk of at least $\cosh(b)^{-16}e^{-m_{32}/2}/2>0.02532968$. Even the basic 0.04-cap Fano calculation at 32 calls gives redraw risk above 0.29915654. Together they give an all-archive lower bound above 0.05271236, enough against 0.05238851 for a strict comparison. This shorter proof does not establish the materiality margin. There is no editorial requirement to adopt either extension.

**Reproducibility.** Run `python Paper4_R2_Bounds.py` with Python 3.10 or newer and mpmath 1.3.0. The script checks the R2 bounds first and the optional results separately. The finite CDF computation uses a positive incomplete-Gamma series with a geometric tail bound. Integer convolution packs coefficients in base $2^{64}$, with no carries since every coefficient is at most $N^2<2^{64}$. A separate calculation used alternating error-function series and direct integer-array convolution. These numerical checks are reproducible. They do not amount to formal verification of the arithmetic library.

## Final disposition

The optional result is separate from the revision requests. With the disclosure corrected, the five local revisions completed and the actual anonymous submission files checked, I would consider the manuscript ready for submission review. The endpoint below refers to the R2 source as received.

```text
VERDICT: minor_revision
P0_COUNT: 1
P1_COUNT: 5
```
