# Operations Research · Optimization | Referee report on manuscript R1

**Recommendation: Reject**  
*When Is It Worth Paying to Learn Where to Search in Repeated Mixed-Integer Optimization?*

## 1. Area editor’s rejection paragraph

I recommend rejection because the manuscript never identifies the decision its title promises to solve. Theorem 1 fixes the online protocol and makes future service draws conditionally independent of acquired evidence. Under those assumptions, continuation simply randomizes over fixed conditional service means. If the stopping action minimizes cost among actions already available, the only possible gain comes from unlocking previously inadmissible actions. The paper neither prices that expansion sharply for its implemented policy nor uses the theorem to decide whether to enter the trial. The primary comparison then eliminates the very outcome variation that might have tested the theory. All ten graphs select the same service arm on both sides, so every possible realization of the target scores gives the same loss. Approximately 96% of that loss is traceable to the incremental cost of the authors’ validation exercise. No scenario purchases new calibration references. The headline ranking reversal instead concerns a different, fixed-arm comparison and hinges on numerical certificate rejections. Meanwhile, prior partial-verification work already gives adaptive coverage, exact rank stopping, and amortized acquisition accounting. A paper about the economic value of evidence must identify when evidence changes a feasible decision profitably. This one measures what an expensive search for such a decision cost.

## 2. Audit scope

I read the supplied flattened manuscript and bibliography. L numbers below identify lines of *paper_flat_r1.txt*. Table numbers follow the order of the captions. I compared the methods with the prior frozen [966bc6a9 experiment](https://github.com/erzhu419/KG_op/tree/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner) and its earlier summary audit. I recomputed the key score, pricing, tail and rank examples. No solver was run, no target was changed and no new hypothesis test was performed.

The manuscript source contains **5 main tables, 10 EC tables, 2 algorithms and 4 figure references**. It does not contain 17 numbered tables. The figure PDFs, typeset pages, per-event logs and anonymous replication package were not included in this review packet. I cannot certify page counts, plot fidelity, the individual 37 histories or the replication statement from these two files. The rejection concerns the manuscript. It does not reopen the completed compute campaign.

## 3. P0 — fatal to the submission’s central claim

### P0-01 · No identified trial-entry decision

**Anchors** — Title, abstract L65, §3.3 L164–177, §4.1 Theorem 1(i),(iii),(iv) L191–234, EC.1.1 L621–648, §5.2 L350, §6.1 Table 2, §7 L593.

Write $\mu_m=E[Y(m,\omega_0;\xi)\mid H_t]$ and $p_m=P(m_\sigma=m\mid H_t)$. The stated conditional independence gives the exact identity

$$
V_\sigma=N\sum_m p_m(\mu_{m_0}-\mu_m)-E[C_\sigma\mid H_t].
$$

If $m_0$ minimizes conditional mean service over every action available after purchase, every continuation has nonpositive value. Information about the future relative performance of those actions has been excluded by assumption. Positive value requires either a deficient initial comparator or an expansion of what is admissible under the contract. The paper has no optimization result for the actual Stage-0 choice. Theorem 1(i) drops the unknown changed-action service term to a floor. This is a valid upper bound, but it does not rank profitable plans.

**Falsification of sufficiency.** Set $\mu_0=1$, change probability one, cost zero and service floor zero. A changed arm taking 0.1 seconds yields $+0.9N$. A changed arm always failing yields $-29N$. Every input of the displayed bound is identical. Further, if all cutoffs stay at $F$, Warm-Full costs 1, Cold costs 2 and switching costs $0.1N$, the service protocol switch alone creates $0.9N$ of value. The theorem excludes the switch. The empirical outside rule makes precisely the distinction between protocols material.

**Required reconstruction.** Either restrict the paper to the cost of obtaining evidence that permits a different action, or explicitly model Stage 0. For a fixed acquisition policy, define the menu $\mathcal A(E_\tau)$ of terminal procedures that are jointly safe under the common pathwise envelope, including all legally available stopping alternatives. Under the stated independence and finite measurable menus, the best terminal continuation has value

$$
N E\!\left[\mu_{\rm stop}-\min_{a\in\mathcal A(E_\tau)}\mu_a\mid H_t\right]-E[C_\sigma\mid H_t].
$$

This identity is a starting point. Prove an implementable bound using attainable menus and inputs available before paying. If terminal choices must satisfy a global policy constraint, prove the pointwise minimizer is admissible first. Distinguish unknown conditional means from measurable and computable bounds. Compare the pre-training decision against a feasible direct-service option. Do not backdate the reconstructed theory as the experimental rule. No new solver data are required to narrow the claim.

## 4. P1 — serious vulnerabilities

### P1-01 · Closest prior work already contains much of the claimed contribution

**Anchors** — §1 L85–91, §2.2 L106, §2.3 L110, Theorem 5, EC Proposition EC.2.

- [Cauchois et al., Algorithm 1 and Theorem 9](https://jmlr.org/papers/volume25/23-0253/23-0253.pdf). Take the weak set to be the near-optimal solutions and the individual score to be the first domain containing a solution. Minimizing the score over that set gives the paper's ideal binary rank exactly.
- [Yu et al., Theorem 1, Proposition 1 and Appendix C.13, Table 9](https://arxiv.org/abs/2610.10829). They already supply lower/upper rank stopping, simultaneous coverage during adaptive acquisition, and a setup–calibration–deployment ledger. On TabRepo, 58.93% calibration-only savings become 0.088% total savings at one deployment with ranking fit. The distinction here is that a timed miss is inconclusive, different service domains may result, and further restriction can damage audited delivery. Comparing EC.2 to the cheaper of two schedules is a weaker benchmark than an optimal certificate comparison.
- [Conformal Variable Fixing, public author response reproduced by a mirror](https://acceptodds.com/papers/iclr2027-45523). This under-review submission already describes near-optimal retention and reports label-only payback horizons around 5,500–20,000 solves. The official forum presented a verification interstitial. Treat these as public author claims, not peer-reviewed findings. Distinguish full trial accounting, partial evidence and inexact delivery.
- [Felli and Hazen](https://users.iems.northwestern.edu/~hazen/JavelinDiagramsAcceptedVersion.pdf) already relate information value to change probability times conditional improvement. [Allen et al., Algorithm 1](https://www.cs.umd.edu/projects/reucaar/monotonednf.pdf) already compare cumulative cost plus the next query price to interleave two processes. Attribute the generic device and isolate what the rank-specific head start contributes. Contrast [Charikar et al.](https://research.google/pubs/query-strategies-for-priced-information/) on exact function recovery with the different object certified here.
- [Angelopoulos et al.](https://arxiv.org/abs/2208.02814) supply the expected-risk machinery. Concentrate the novelty claim on the leave-maximum-out tail count, its delivery mapping, and the consequences of incomplete evidence. Do not claim priority for that sharper result without a separate priority check.

**Fix.** Replace the literature catalogue with a comparison table listing oracle reply, target of certification, comparator, pricing unit, horizon and deployment objective. Give each claimed extension a counterexample showing which predecessor assumption fails. Delete the blanket characterization of all query models at L110.

### P1-02 · Theorem 1’s “observable” reachability can require the answer to the search problem

**Anchors** — Theorem 1(ii)–(iv) L211–230, Lemma 1 L241, EC.1.1 L632–647, Algorithm EC.1 L834–842.

The row partition gives $n_{\rm low}+n_{\rm floor}+|S_{\rm elig}|=n$. Consequently $|S_{\rm elig}|<R_t$ is exactly $n_{\rm floor}\ge h$. This is one obstruction stated twice. Minimizing query count over all possible successful continuations to define $c_i^{\rm drop}$ may require unavailable reply support. The sum of row minima need not be jointly attainable.

**Counterexample.** At $n=59,k=57,F=1$, take 55 known zeros, two locked ones and two eligible rows. A latent bit makes exactly one eligible row able to drop. Both individual minima are one, $Q=2=C_{\min}$, and only two rows are locked. No policy can reach 57 zeros. The UB version has four unit entries at the previous column, budget two and two mutually exclusive unit reductions. Neither example contradicts the one-way proof. Both defeat a characterization of when to continue.

**Fix.** State necessary conditions, identify which costs are known, and show a computable sufficient stopping certificate. For the registered midpoint and no revisits, minimize over **both** reply branches. A direct recursion on the finite interval is sufficient. At a midpoint below $m_0$, allow an immediate optimistic hit. Otherwise add one to the smaller successor count. Use infinity when $l_i\ge m_0$ or a row is frozen above threshold. Report this lower bound separately from true attainable cost.

In part (iii), require a plan-uniform immutable floor and a lower bound on its probability. Three *initial* full rows can include a row that re-probing resolves, exactly as L647 illustrates. With only $\underline p=0$ and $h\ge1$, the coarsest $NT$ certificate at the primary horizon needs a cost floor of 6,000 seconds. Report the range where the bound actually decides something. Independence is stronger than exchangeability. With a fair common bit $Z$, $Y_0=TZ$, $B=\{Z=1\}$ and changed service zero, gross value per job is $T/2$, not $T/4$. Without independence use $N\min(\mu_0,T P(B\mid H_t))-E[C\mid H_t]$ as a valid weaker bound.

### P1-03 · Theorem 2 does not optimize the paper’s priced acquisition objective

**Anchors** — §4.2 L244–261, EC.1.2 L656, §6.4 L579, Figure 4, Table EC.7A L1082–1089.

The binomial calculation and its KL correction hold for a common i.i.d. row law. Between rank jumps the order statistic moves weakly upward even pathwise on a fixed prefix. At a jump the rank stays fixed and the cutoff can move downward. France’s 12–11–12–11 is therefore an illustration of order statistics. **No graph changes fallback status at any of the eight prefixes.** No supercritical population or optimal sample size is identified.

**Counterexample to extending the minimizer claim.** Consider the choice among positive sizes 19, 20, 21 with $h=1$. Each row is independently pinned with probability .15. With no pins, all rows require one unit probe and hit. A single pin short-circuits. Set $N=1$, reference price .08 and fallback service penalty one. With monotone service the total expected costs are

$$
.08 n+1-.85^n+n(.85)^n \simeq 3.3408,\ 3.3364,\ 3.3389.
$$

The interior positive size wins. If zero is allowed with cost one, abstaining wins this example. Even the original surrogate can have a strict interior optimum including zero with nonmonotone costs. Set $b=2^{-1/20}$, $F=2$, CDF values $b^2,b,1$, costs $(1,0,1)$ and zero reference price. The objective is $.75+(b^n-.5)^2$, uniquely minimized at 20 on this tooth, while abstention costs one.

**Fix.** Label the result a sizing rule for a separable surrogate. Require the same latent row law across sizes. Include probe costs in the objective before claiming an operational optimum. Replace “enumeration is required” with “edge-only search is no longer guaranteed.” Replace “supercritical” with “pinned at all observed prefixes.”

### P1-04 · Theorem 3(i) can predict the wrong clock ordering under marginal prices

**Anchors** — §4.3 L268–271, EC.1.3 L662–664, Tables 5 and EC.2.

Let $m=2,r=1,D=4$. Rows independently fail with probability $1/4$ and otherwise hit at depth one. Conditional on collapse, the two mixed orders and the two-failure outcome have probabilities $3/7,3/7,1/7$. Then $a=6/7$, $b=3/7$, so $a/b=2$. Price hit-class steps at .10. Price a miss at .40 if only one row fails and .04 if both fail. The marginal miss price given its own failure is .31 for every potential miss. The ratio 3.1 exceeds two. But

$$
E[T_P-T_W\mid f\ge r]=[3(-.30)+3(.10)+.12]/7=-.48/7<0.
$$

Partial is faster. The extra misses occur on the cheap paths.

**Fix.** Require a common conditional mean given the reply array and visitation for each price class, or give the exact expected difference as a sum of signed visitation indicators times random prices. If schedule-conditional means were intended, say so. Then the stated price test is an accounting identity and the substantive result is the count derivation. Label the expressions involving $h_f$ as conditional expectations. The common-depth inclusion proof and 236/228/230 noncollapse example survive. The historical five collapse blocks alone have **more** Partial calls, 79 versus 40. The aggregate eight-block reversal mixes regimes and does not validate the conditional model.

### P1-05 · Theorem 4 proves two upper bounds but exhibits equality for only one event

**Anchors** — §4.4 L279–296, EC.1 L701–735, Table EC.1.

The symmetric leave-maximum-out proof works. It removes at most one exceeding value. For $0<b<1$, the others each consume strictly more than $b$. For $b\ge1$, count saturated losses, without assuming exchangeability of the hidden unclipped excesses. At $n=59$ the three tabulated bounds $1/3,1/15,1/20$ check out.

L734 specifies the latent excesses and a uniform test index. It leaves the observable curves, permutation of the other observations and the issued incumbent unspecified. For instance, at $s=.01$, a restricted ratio 1.021 exceeds the latent cutoff. Issuing its exact restricted optimum does not exceed the online threshold of approximately 1.030099. Event containment cannot establish equal sharpness.

**Fix.** For $a\ge1$, uniformly permute all tasks, take exact observable curves, and use the stated extremal counts. Construct each high task with three mutually exclusive alternatives of cost $1,r,dr$, where $r=1.01+e$ for the chosen excess $e>s$. Let $R_0$ exclude the unit alternative. Reveal a valid bound $L_R=r$ and issue $U=dr$ at the first eligible event. Then $101U=102L_R$ and $U>1.02+ds$. Give low tasks $r=1.01$ and no excess. For $a<1$ equality at zero is trivial. This is sharpness in the abstract exact-arithmetic model, not a claim about the floating-point implementation or i.i.d. sharpness. In L87 the comparison to capped Markov is weak everywhere and strict on the stated examples. At $b=.01$ with $a=3,T_{\rm ex}=60$, both caps are one.

### P1-06 · Theorem 5 inherits a guarantee. It cannot condition that guarantee on the selected archive

**Anchors** — §3.2 L145–158, Theorem 5 L300–306, EC.1 L737–739, EC.2 L751 and §5.3 L360.

The result follows from simultaneous pathwise domination of the same benchmark. This assumption does real work. Independent validity of each member is insufficient. If two procedures each fail on disjoint events of probability .05 and a selector can observe those events, choosing the failing procedure yields .10. The theorem also supplies no conditional-on-purchase protection.

**Deployment counterexample.** Let i.i.d. exact scores equal one with probability .20 and zero otherwise. Use $n=59,k=57$. Deploy the zero cutoff only if all 59 archived scores are zero, otherwise return $F$. Conditional on this purchase event the next miss probability is .20. The unconditional guarantee survives. The observed archive, trial gate, solver issuance and graph-specific risk are distinct conditioning events.

**Fix.** State the precise probability space and the role of the freeze. Retain the binary inheritance result as a corollary. For CRC, require simultaneous domination almost surely for the entire selectable family and distinguish $m^\circ$ from $m^\dagger$. Change “breaks” to “can break.” In EC.2 explicitly set $\bar m_i=m_i^\star$ and use the same law for the test. For test score $j>0$, count calibration scores at least $j$ in the first 59 and next 40, denoted $X,Z$. A miss occurs if $X\le2$ or $X+Z\le4$. Summing gives **0.051678014573** discrete. Integrating the binomial tails over the continuous test percentile gives **3,559,597/62,739,600 = 0.056736048684**. Those numerical counterexamples survive.

### P1-07 · The solver supplies a premise that rational arithmetic cannot verify

**Anchors** — §1 L78, §3.2 L140–154, Algorithm EC.2 L855–862, EC.3.3 L868, §7 L595.

The implication $101U\le102L_R\Rightarrow U\le(102/101)z_R^\star$ requires $L_R\le z_R^\star$. Exact comparison and $L_R\le U$ do not establish that premise. Take $z^\star=100,U=103,L=101$. The full-domain numerical test passes, but the true gap is 3%. This is a counterexample to claiming the test verifies its own dual, not to the theorem assuming a valid dual. The [feature LP routine](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/optionc_loose_lp_families.py#L789) returns the numerical objective at optimal status. It does not reconstruct a rigorous dual proof. The same issue applies to target references.

**Fix.** Restore the registered numerical-bound assumption in the abstract-level claims, statistical score construction, and reference grading. Distinguish a deterministic implication conditional on valid bounds from a machine-verifiable global proof. A restricted dual remains a bound on a different optimization problem. Statistical retention is a separate statement. Cite [safe LP/MIP bounding](https://optimization-online.org/2002/06/494/). Neither a one-ULP decrement nor forcing $L=\min(L,U)$ supplies validity. A rigorous global LP lower bound might also be too weak to certify within the deadline.

A second asymmetry affects BAD. The [primal verifier](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/solver_backends.py#L255) rounds a conservative upper cost upward and may retain the larger of two costs. Upper costs suffice for GOOD. They cannot prove the exact repaired solution is BAD. With objective $1+cy$, $c$ the binary64 value 0.019999999999999997, restricted $y=1$, $z^\star=L_{\rm ref}=U_{\rm ref}=1$ and $L_R=1.015625$, the exact objective is below 1.02. Its upward-rounded bound is $1.02000000000000001776\ldots$ and passes the restricted check but triggers BAD. Keep the registered grade. Call it a classification of the reported cost bound. A mathematical lower bound on actual error requires a lower endpoint for the delivered objective. No new-cohort BAD count changes.

### P1-08 · Thirty-seven terminal inversions do not identify 37 counterfactual deliveries

**Anchors** — Abstract L65, §1 L91, §6.2 L429–485, Table 3, Figure 2, EC.5 Table EC.9, L1224.

The inventory sums to 34 HiGHS and 3 SCIP cases. **Only ten** enter the focal HiGHS Screened-Whole contrast. Abilene contributes 28 evaluations across four arms, not 28 independent draws. A recorded terminal $L_R>U_{\rm ver}$ excludes that pair. It does not establish an earlier valid certificate, an otherwise identical trajectory under an altered rule, or the sufficiency of a proposed numerical change. Terminal $[0,0]$ uses a separate reference unavailable online. The [live implementation](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/solver_backends.py#L410) uses running best bounds. A terminal snapshot need not be the decision pair.

**Fix.** Replace “solely due to” with “all 37 recorded terminal pairs violated the ordering check.” If the saved fields permit, tabulate the exact running pair, raw terminal pair, hexadecimal or ordered-bit difference, mask, other predicate flags, decision time and distinct target IDs. With 300 overtime returns and 337 unissued, subtraction requires zero overtime issued. Explicitly report the implied cross-tabulation, 300 late unissued, 37 in-budget unissued, 0 late issued, 2,735 in-budget issued, after checking the intersection. If unavailable, label it as inferred from the case inventory. A maximum printed to three decimals is not an exact upper bound without directed rounding.

**Sealed arithmetic.** The fixed-arm score difference is $+.7482$. Its penalty term is $30(11)/320=1.03125$ and the remaining term approximately $-.28305$. Varying the penalty alone, holding the 30-second experiment and all labels fixed, the ordering flips near **8.23 seconds**. In a separate hypothetical calculation, if $k$ of the ten had admissible GOOD delivery at return, the difference would be $.7482-\sum(30-t_i)/320$. Seven cannot reverse it. Eight would reverse it if $t_i\le .059$ seconds, consistent with Table EC.9. All ten imply about $-.188$. These are fragility checks only. No repaired delivery was observed. The primary same-arm loss is invariant.

### P1-09 · The primary endpoint mostly measures the cost of running the authors’ validation protocol

**Anchors** — §3.3 L179, §5.2 L350, §5.3 L363–367, Table 2, EC.3.3 L870–874, Table EC.7B L1105–1114.

The ten displayed rows imply

$$
\sum_g (\mathrm{OOF\ Sim}_g-\mathrm{OOF\ Out}_g)=15{,}075.2\ \mathrm{s},\qquad
\frac{15{,}075.2}{10(200)}=7.5376\ \mathrm{s/job}.
$$

That is **95.8%** of 7.8684. Roughly .3308 seconds/job remains for differential final preparation. The [frozen trial](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/first_delivery_runner.py#L546) evaluates all six validation arms, including both CRC arms for the binary scenario. It fits on 30 rows, resamples 59 rows with replacement from 20 per validation job, evaluates on ten held-out jobs per fold, and uses a within-fold probe cache. Expected distinct resampled rows are $20[1-(19/20)^{59}]=19.03$. Repeated requests are economically billed in simulated schedules while the trial is charged at measured wall time. The overlap is material to both predicted prices and collapse forecasts.

**Fix.** Add a setup bridge from the paid outside bill through incremental validation and final fitting to downstream spend. Keep the full original charge. It is the price of this implemented trial. Neither necessary single-contract expense nor a lower bound on what learning must cost has been measured. The recovery disclosure is appropriately retained. By the time all ten decisions and fees were fixed, **even the magnitude** of the primary loss was determined independently of target scores. Amend L367. Targets identify secondary fixed-arm, availability and service results, and the ex-post opportunity ceiling.

### P1-10 · Total payback, the actual purchase gate and the value of an extra probe are different contrasts

**Anchors** — §5.2 L350, §6.1 L419–424, §6.3 Table 4 and L541–543, Tables EC.4 and EC.7B.

[The outside rule](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/experiments/run_or_upgrade_suite.py#L393) compares forecast service alone after common preparation, with ties to Cold. The formula at L350 agrees only if the remaining fees are equal. [The stage gate](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/stalactite/or_upgrade.py#L998) credits estimated probe improvement net of its own price only when it strictly exceeds .25. It then tests the remaining calibration purchase with sunk trial fees excluded. Give both inequalities and report actual signed margins. The cited EC.7B lacks the Retrieval forecast error and probe bill.

France at $N=1000$ has estimated service gain about $1.4553-.4915=.9638$. Deducting the estimated reference bill gives $.9638-.763705=.2001$ before any further probe cost, already below .25 for the probed branch. The $655.81$ ceiling is a different, all-in fixed-action calculation. The implied $422.494$ is inferred from the ownership contrast, not a purchase made by the policy.

**Missing economic contrast.** Add the already measured comparison with witness-only Grid. On France, about $.7976-.4377=.3599$ seconds of the 1.4553 service advantage over Retrieval separates probed from unprobed localization. With 4.764 seconds of extra acquisition this is about $.3551$ per job at 1,000. Across all ten graphs the earlier sealed audit (§5.3) reports Grid 6.3188 and Screened-Whole 6.3196. Their equal-weight incremental net at $N=200$ is about $6.3188-6.3196-28.2376/2000=-.0149$ seconds/job. Common fit, mapping and loading cancel under fixed deployment. Label these descriptive, fixed-arm contrasts. The 4.77-fold multiple belongs to France relative to Cold.

### P1-11 · The selected portfolio cannot support the conclusion’s frequency or necessity claims

**Anchors** — §5.1–5.3 L343–357, §6.1 L423–424, §6.3 L496–550, §7 L593–595, Tables EC.3–EC.7.

The estimand is descriptive on ten fixed, micro-informed topology-derived families. [SNDlib](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/public_or_topologies.py#L221) was bidirected, rescaled and truncated to at most 36 demands. Sioux has generated OD pairs and hop-scaled capacities. The LP diagnostic uses $(U_{\rm ref}-z_{\rm LP})/U_{\rm ref}$ on valid training records. It is a proxy, not a known integrality gap. Restore these definitions and replace “independent public graphs” with “fixed public-topology-derived families.” Preserve Easy/Medium/Hard as the registered strata. The labels “tight” and “consolidatable” need separate definitions.

The unit counts are 320 target draws, with 128 of them reused on SCIP, and 3,072 correlated arm evaluations. The 24 scenarios reprice the same services. None and Train have identical differences because both policies bear the same unowned training archive bill. No scenario incurred incremental calibration-reference purchases. There is no observed distribution of returns to purchasing new references.

- The $.1455$ and $.1413$ values retain France’s identity, its observed gain and all chosen actions. A single switching graph saving three seconds would already give $.30$. The only coverage-only bound here is $pT=3$ for $p=.1$. Every-finite-horizon loss requires unchanged same-arm actions. The implemented policy depends on $N$.
- A zero-failure cell of 32, even under an illustrative i.i.d. Bernoulli model, would allow a one-sided 95% upper endpoint of $1-.05^{1/32}=8.94\%$. This is a resolution diagnostic, not a proposed confidence interval for the single-archive marginal guarantee. No new confirmatory test is warranted.
- On France at least one Screened-Whole GOOD time is at most its mean .4377. Replacing just that observation with a hypothetical non-GOOD costs at least $(30-.4377)/32=.9238$ seconds/job. That exceeds the entire $.9058$ fixed-action net benefit at 1,000 jobs. This is fragility arithmetic, not evidence of an observed failure.
- R05’s 12.7% predicted fixing lies below the 15% gate. It was never chosen. The four-graph DiD is $-.0476$ and becomes $+.8129$ without R05. SCIP reuses masks, hints, preprocessing timing and grading references, with a different LP-completion version. Its slice has no binary Grid. The large R05 ratio is chiefly a Cold-baseline effect. No second-backend deployment bill was established.

**Replacement for L593.** “On these ten fixed families the paid trial failed at all 24 priced settings. In the primary setting both rules used the same service arm on every graph. With previously owned references, the rule changed service only on France and recovered its incremental cost at the two longer tested horizons. These observations do not estimate how often a new deployment should pay for calibration.”

## 5. P2 — targeted corrections

### P2-01 · EC Propositions EC.1–EC.3 need exact model conventions

**Anchors** — EC.1 L669–696, Algorithm EC.1 L834–839.

- **EC.1.** Require every path to use $D$ steps on full completion and exclude schedule-voiding contradictions. If $D$ means maximum depth, take $F=2,n=k=2$ with a first row hitting zero and a second missing twice. Whole uses three calls, not four. The registered 16-level grid satisfies the balanced convention. The displayed bounds hold in that model.
- **EC.2.** Require fixed replies, common known prices, free reuse and policies advancing on their own virtual histories. Define $H$ on actual logical prefixes or explicitly complete the ties at $T$ in the proof. For tightness set $n=2,k=1$, opposite first records, values 0 and 1, prices 1 and $1-\varepsilon$. The minimum resolves after finding zero. The interleaving pays $2-\varepsilon$. The head-start argument requires initial $[0,u_i]$ after stripping fixed maxima.
- **EC.3.** The erasure counts hold for $0\le e\le n$ under the stated interval model. Rename the output $m_{\rm alg}$ to avoid confusion with $m^\star(C)$. A timed miss is a cursor update. With 18 zeros and one timed miss at zero on a two-level grid, $n=k=19$, the algorithm may certify cutoff one even if every ideal index is zero. State the no-revisit convention. A contradiction returning $F$ from a lower current cutoff is outside Theorem 1’s monotonicity premise. In L838 count pre-existing pins or use $h-v$ remaining failures.

### P2-02 · CS-Warm and the deadline require executable definitions

**Anchors** — §5.2 L347–353, EC.3 L855–868, Table EC.8.

Specify [the calibration score](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/stalactite/or_upgrade.py#L1058). Use the minimum eligible prediction through the first reference-proven safe tick, inclusive. Map invalid or unresolved paths to zero and a proved safe prefix with no eligible tick to infinity. Use the third smallest score of 59, strict comparison and deterministic priority. Unsafe issuance implies the test path score is strictly below that order statistic, provided the counterfactual monitored prefixes agree and are exchangeable. State the corresponding rank argument or explicitly treat this monitor as a separate comparator. Seven positive thresholds produced zero statistical certificates. Report eligible and preempted ticks if retained. Zero calibration runs missing a prediction means a recorded prediction somewhere, not a complete trajectory.

The local hidden width is 128 versus 200 in [Clarke and Stellato, §5](https://arxiv.org/html/2602.01476v2). Identify this as an adaptation. In Algorithm EC.2 explicitly update cumulative best bounds, re-read the clock after prediction and audit, and check the deadline before issuing. A callback at 29.999 seconds with 5 ms of verification is too late. The [frozen implementation](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/solver_backends.py#L422) already rechecks.

### P2-03 · Payback thresholds and the denominator of the required fee cut

**Anchors** — §6.1 L423–424, Table 4 note L537, L541.

For $g>0$ the first integer giving strict positive net is $\lfloor F/g\rfloor+1$. The ceiling gives first nonnegative net. They disagree when $F/g$ is an integer. The observed 378 and 388 do not change. The 32.90% required reduction applies to incremental $D$. Against gross selector setup $16.4796-5.5296=10.9500$, the same required saving of about 2.5888 per job is about 23.64%. Define $pg=0$ when nobody switches.

### P2-04 · Historical comparisons overstate equivalence and mechanism

**Anchors** — §5.1 L340–341, EC.2 L776–782 and Table EC.2.

Change “matched it statistically” to “the study did not detect a difference ($p=.442$).” The 48-instance LP diagnostic cannot establish the causal explanation. Use “reference objective” unless exact optimality was documented. Keep all three historical BAD classifications tied to one target. Retain the joint-counterfactual caveat at L782. Separate rejection of null hypotheses from confirmation of superiority and keep the original testing family explicit.

### P2-05 · Replication inventory and numerical semantics

**Anchors** — §6.2 L482–489, availability L604, EC.5 L1159–1224.

Report raw and repaired outsourcing separately. The [stored raw total](https://github.com/erzhu419/KG_op/blob/966bc6a92fd6b9446f4857086036b4f7d9ee5f66/Bidirectional_Meta_Pruner/src/benchmarks/solver_backends.py#L269) can be zero when repair adds outsourcing. One unit of demand, raw flow $1-2^{-40}$ and raw outsourcing zero already suffice. Preserve the count of undefined severity endpoints alongside finite maxima. Distinguish arm evaluations, unique targets, backend-target receipts, and per-graph witnesses on one node. Replace “regenerates receipts” with “checks the supplied receipt fields and regenerates derived summaries” unless the package really contains the underlying evidence. Reconcile the 15 table environments and two algorithm environments with the handoff inventory. The billing table sums to 38,739 + 47,585 = 86,324 core-seconds and the settlement exception is disclosed. Neither is a ground for another cluster run.

## 6. Minimum defensible revision under the freeze

1. Narrow the title to *The Cost of Certifying Search Restrictions in Repeated Mixed-Integer Optimization*. Retain the original title only if the paper supplies an actionable pre-entry result.
2. Put the acquired-action menu and the new tail count at the center. Move algebraic inheritance and elementary ceilings to corollaries. Make the price conditioning explicit.
3. Replace the opening benchmark hierarchy with a cost bridge and the matched Grid contrast. Preserve the full negative endpoint. Distinguish a locked cutoff from a failed service and a restricted proof from its statistical bridge.
4. Use one descriptive sensitivity panel for fee share, ranking fragility and the France one-observation calculation. Retain the frozen scores and original sample size. A new policy, alternate tolerance or new archive cannot be retrospectively validated on this cohort.

**Convergence convention.** The rejection is a major disagreement with manuscript readiness. The experiment stays closed. The requested reconstruction concerns the existing decision question and requires no new research direction.

```
P0_COUNT: 1
P1_COUNT: 11
P2_COUNT: 5
NEW_DIRECTION_PROPOSED: no
DISAGREEMENT_STATUS: major_disagreement
GOAL_ACHIEVED: no
VERDICT: reject
```
